# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Publish one Blender snapshot as a checked, relocatable rigid asset."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import warnings

from ..._blender_runtime import _run_blender_job
from ._delivery import (
    PACKAGE_NAME,
    _new_destination,
    _usd_dependencies,
    export_asset_revision,
)

__all__: list[str] = []


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _source(path: Path) -> Path:
    path = path.expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in {".blend", ".glb"}:
        raise ValueError("Expected a .blend project or a self-contained .glb file.")
    if path.suffix.lower() == ".glb":
        from ._generation import _validate_glb

        _validate_glb(path)
    return path


def _list_objects(source: Path) -> dict[str, Any]:
    return _run_blender_job("export_asset", {"source": str(_source(source))})


def _check_measurement_mesh(path: Path, info: dict[str, Any]) -> None:
    import numpy as np
    import trimesh

    mesh = trimesh.load_scene(path, process=False, allow_remote=False)
    if mesh.is_empty or mesh.bounds is None:
        raise ValueError("Empty Blender measurement GLB.")
    # Blender exports glTF (x, z, -y) and USD (x, y, z).
    bounds = mesh.bounds[:, [0, 2, 1]] * [1, -1, 1]
    if not np.allclose(np.sort(bounds, axis=0), info["bounds_m"], atol=1e-6):
        raise ValueError("Measurement GLB does not match the selected Blender bounds.")


def _prepare_usd(
    path: Path,
    *,
    mesh_count: int,
    bounds_m: list[list[float]],
    collision: str,
    mass_kg: float | None,
    friction: float,
    restitution: float,
) -> list[str]:
    import numpy as np
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    meshes = [prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh)]
    if (
        not root
        or root.GetPath() != "/Asset"
        or UsdGeom.GetStageUpAxis(stage) != "Z"
        or UsdGeom.GetStageMetersPerUnit(stage) != 1
        or len(meshes) != mesh_count
        or not meshes
    ):
        raise ValueError(
            "Blender must export all selected meshes under /Asset in Z-up meters."
        )
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    bounds = cache.ComputeWorldBound(root).ComputeAlignedRange()
    if not np.allclose([bounds.GetMin(), bounds.GetMax()], bounds_m, atol=1e-6):
        raise ValueError("USD does not match the selected Blender bounds.")

    # Blender can emit an empty Material for shader graphs with no USD Preview
    # equivalent. Keep the original bindings, including material subsets.
    fallback = []
    materials = [p for p in stage.Traverse() if p.IsA(UsdShade.Material)]
    for prim in materials:
        surface = UsdShade.Material(prim)
        if surface.ComputeSurfaceSource()[0]:
            continue
        shader = UsdShade.Shader.Define(stage, prim.GetPath().AppendChild("Fallback"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            (0.5, 0.5, 0.5)
        )
        surface.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface"
        )
        fallback.append(str(prim.GetPath()))

    # DexSim groups an assembly of static child meshes at this boundary.
    root.CreateAttribute("MeshObject", Sdf.ValueTypeNames.Token)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    if mass_kg is not None:
        UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(mass_kg)
    material = UsdShade.Material.Define(stage, "/Asset/PhysicsMaterial")
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(friction)
    api.CreateDynamicFrictionAttr(friction)
    api.CreateRestitutionAttr(restitution)
    approximation = {"triangle_mesh": "none", "convex_hull": "convexHull"}[collision]
    for mesh in meshes:
        if collision == "convex_hull":
            points = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get(), dtype=float)
            if len(points) < 4 or np.linalg.matrix_rank(points - points[0]) < 3:
                raise ValueError(f"Convex collision requires volume: {mesh.GetPath()}")
        UsdPhysics.CollisionAPI.Apply(mesh).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr(approximation)
        UsdShade.MaterialBindingAPI.Apply(mesh).Bind(
            material, materialPurpose="physics"
        )
    stage.GetRootLayer().Save()
    return fallback


def _audit(
    path: Path, mesh_count: int, *, mass_kg: float | None, collision: str
) -> dict[str, Any]:
    from dexsim.kit.simready import audit_and_parse_usd

    _usd_dependencies(path)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", UserWarning)
        report, scene = audit_and_parse_usd(path)
    if not report.ready or scene is None:
        raise ValueError(
            "DexSim SimReady audit failed: "
            + "; ".join(d.message for d in report.diagnostics)
        )
    if (
        len(scene.mesh_objects) != 1
        or not scene.mesh_objects[0].renders
        or len(scene.mesh_objects[0].collisions) != mesh_count
    ):
        raise ValueError("Expected one visible DexSim object with a collider per mesh.")
    obj = scene.mesh_objects[0]
    mode = "STATIC" if mass_kg is None else "DYNAMIC"
    if obj.physics is None or obj.physics.actor_type.name != mode:
        raise ValueError(f"DexSim did not import a {mode} body.")
    if mass_kg is not None and not math.isclose(
        obj.physics.mass or 0, mass_kg, rel_tol=1e-6
    ):
        raise ValueError("Imported mass differs from --mass-kg.")
    expected = "none" if collision == "triangle_mesh" else "convexHull"
    if any(
        not c.enable_collision
        or c.approximation is None
        or c.approximation.value != expected
        for c in obj.collisions
    ):
        raise ValueError("DexSim did not preserve the selected collision mode.")
    return {
        **report.to_dict(),
        "source": "usd/asset.usda",
        "parser_warnings": list(dict.fromkeys(str(w.message) for w in captured)),
    }


def _convert(
    source: Path,
    output: Path,
    *,
    names: list[str],
    origin: str,
    scale: float,
    body: str,
    mass_kg: float | None,
    collision: str | None,
    friction: float,
    restitution: float,
    package: bool,
    packed_only: bool = False,
) -> Path:
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("--scale must be positive and finite.")
    if not math.isfinite(friction) or friction < 0 or not 0 <= restitution <= 1:
        raise ValueError("Expected finite --friction >= 0 and --restitution in [0, 1].")
    if body == "dynamic":
        if mass_kg is None or not math.isfinite(mass_kg) or mass_kg <= 0:
            raise ValueError("Dynamic assets require a positive finite --mass-kg.")
        if collision == "triangle_mesh":
            raise ValueError("Triangle mesh collision requires a static body.")
    elif mass_kg is not None:
        raise ValueError("--mass-kg is only available for dynamic assets.")
    collision = collision or ("convex_hull" if body == "dynamic" else "triangle_mesh")
    source = _source(source)
    output = output.expanduser().absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    output = _new_destination(output)
    source_hash = _digest(source)

    with TemporaryDirectory(dir=output.parent, prefix=".blender-asset-") as tmp:
        stage = Path(tmp) / "asset"
        (stage / "usd").mkdir(parents=True)
        info = _run_blender_job(
            "export_asset",
            dict(
                source=str(source),
                output=str(stage),
                names=names,
                origin=origin,
                scale=scale,
                packed_only=packed_only,
            ),
        )
        if _digest(source) != source_hash:
            raise ValueError("Input changed during Blender export.")
        path = stage / "usd/asset.usda"
        physics = dict(
            collision=collision,
            mass_kg=mass_kg,
            friction=friction,
            restitution=restitution,
        )
        _check_measurement_mesh(stage / "asset.glb", info)
        info["fallback_surfaces"] = _prepare_usd(
            path, mesh_count=info["mesh_count"], bounds_m=info["bounds_m"], **physics
        )
        audit = _audit(path, info["mesh_count"], mass_kg=mass_kg, collision=collision)
        if (
            info["fallback_surfaces"]
            or info["default_material_objects"]
            or audit["parser_warnings"]
        ):
            warnings.warn(
                "Blender conversion used default materials or emitted parser warnings. Review manifest.json and audit.json.",
                stacklevel=2,
            )
        (stage / "audit.json").write_text(
            json.dumps(audit, indent=2, allow_nan=False) + "\n"
        )
        if package:
            export_asset_revision(path, stage / PACKAGE_NAME)
        manifest = {
            "schema_version": "embodichain.blender-asset/v1",
            "source": {"name": source.name, "sha256": source_hash},
            "selection": info,
            "origin": origin,
            "scale": scale,
            "physics": {"body": body, **physics},
            "coordinates": {
                "editable_frame": "Y-up",
                "runtime_frame": "Z-up",
                "units": "m",
            },
            "usd": "usd/asset.usda",
            "mesh": "asset.glb",
            "prim": "/Asset",
            "artifacts": {
                p.relative_to(stage).as_posix(): _digest(p)
                for p in sorted(stage.rglob("*"))
                if p.is_file()
            },
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        stage.rename(_new_destination(output))
    return output / "usd/asset.usda"
