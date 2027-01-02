# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Snapshot evaluated meshes in the isolated Blender worker. No host imports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import bpy
from mathutils import Matrix
import numpy as np

__all__: list[str] = []


def _open_scene(path: Path) -> None:
    if path.suffix.lower() == ".blend":
        result = bpy.ops.wm.open_mainfile(
            filepath=str(path), load_ui=False, use_scripts=False
        )
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        result = bpy.ops.import_scene.gltf(filepath=str(path))
    if "FINISHED" not in result:
        raise ValueError(f"Unable to open {path}")


def _export_asset(
    source: str,
    output: str | None = None,
    names: list[str] | None = None,
    origin: str = "center",
    scale: float = 1.0,
    packed_only: bool = False,
) -> dict[str, Any]:
    _open_scene(Path(source))
    if (
        packed_only
        and Path(source).suffix.lower() == ".blend"
        and (bpy.data.libraries or bpy.utils.blend_paths(absolute=True, packed=False))
    ):
        raise ValueError(
            "Scene jobs require a packed .blend without linked dependencies."
        )
    scene = bpy.context.scene
    units = scene.unit_settings
    meters = units.scale_length if units.system != "NONE" else 1.0
    graph = bpy.context.evaluated_depsgraph_get()
    requested = set(names or ())
    available: set[str] = set()
    parts = []
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    # Copy the evaluated result before changing the scene or dependency graph.
    for instance in graph.object_instances:
        obj = instance.object
        owner = instance.parent if instance.is_instance else obj
        if (
            obj.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META"}
            or not instance.show_self
            or obj.hide_render
            or owner.hide_render
            or not owner.original.visible_get()
        ):
            continue
        name = owner.original.name
        available.add(name)
        if output is None or (requested and name not in requested):
            continue
        mesh = bpy.data.meshes.new_from_object(obj, depsgraph=graph)
        if not mesh.polygons:
            continue
        for i, slot in enumerate(obj.material_slots):
            if i < len(mesh.materials) and slot.link == "OBJECT":
                mesh.materials[i] = slot.material
        transform = Matrix.Scale(meters * scale, 4) @ instance.matrix_world
        mesh.transform(transform)
        if transform.to_3x3().determinant() < 0:
            mesh.flip_normals()
        xyz = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", xyz)
        xyz = xyz.reshape(-1, 3)
        if not np.isfinite(xyz).all():
            raise ValueError(f"Non-finite geometry in {name!r}")
        low = np.minimum(low, xyz.min(axis=0))
        high = np.maximum(high, xyz.max(axis=0))
        parts.append((name, mesh))

    info = dict(
        blender=bpy.app.version_string,
        frame=scene.frame_current,
        meters_per_unit=meters,
    )
    if output is None:
        return dict(**info, objects=sorted(available))
    selected = {name for name, _ in parts}
    if missing := requested - selected:
        raise ValueError(f"Missing, hidden or empty objects: {sorted(missing)}")
    if not parts:
        raise ValueError("No visible mesh faces to export")
    pivot = (low + high) / 2 if origin == "center" else np.zeros(3)
    # Fresh objects have no parenting, drivers, modifiers, or animation. Both
    # exporters consume exactly this one metric snapshot.
    clean = bpy.data.scenes.new("Asset")
    bpy.context.window.scene = clean
    fallback = bpy.data.materials.new("DefaultSurface")
    fallback.use_nodes = True
    defaulted = set()
    for name, mesh in parts:
        mesh.transform(Matrix.Translation(-pivot))
        if not mesh.materials:
            mesh.materials.append(fallback)
            defaulted.add(name)
        for i, material in enumerate(mesh.materials):
            if material is None:
                mesh.materials[i] = fallback
                defaulted.add(name)
        clean.collection.objects.link(bpy.data.objects.new(name, mesh))
    bpy.context.view_layer.update()

    root = Path(output)
    result = bpy.ops.wm.usd_export(
        filepath=str(root / "usd/asset.usda"),
        root_prim_path="/Asset",
        export_textures=True,
        relative_paths=True,
        convert_world_material=False,
        export_custom_properties=False,
        triangulate_meshes=True,
    )
    if "FINISHED" not in result:
        raise RuntimeError("USD export failed")
    result = bpy.ops.export_scene.gltf(
        filepath=str(root / "asset.glb"),
        export_format="GLB",
        use_active_scene=True,
        export_yup=True,
        export_materials="NONE",
        export_animations=False,
    )
    if "FINISHED" not in result:
        raise RuntimeError("Measurement GLB export failed")
    return dict(
        **info,
        objects=sorted(selected),
        mesh_count=len(parts),
        default_material_objects=sorted(defaulted),
        pivot_m=pivot.tolist(),
        size_m=(high - low).tolist(),
        bounds_m=[(low - pivot).tolist(), (high - pivot).tolist()],
    )
