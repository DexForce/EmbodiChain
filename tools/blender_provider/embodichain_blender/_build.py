# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Compose checked metric USDs, retaining independent local measurement GLBs."""

from __future__ import annotations

from pathlib import Path
import json
import os
import math
import shutil
import subprocess
import tempfile
from typing import Any

from ._recipe import _checked_file, digest, fingerprint, lock, read, write

__all__: list[str] = []


def _generate(root: Path, spec: dict, store: Path) -> Path:
    """Run a trusted Adapter Protocol v1 sample wrapper in its own process."""
    cfg = spec["profile"]
    options = spec["options"]
    key = fingerprint(
        [
            spec.get(k)
            for k in ("image_sha256", "requirements_sha256", "task_spec_sha256")
        ]
        + [
            options.get(k)
            for k in ("recipe_sha256", "converter_profile_sha256", "seed")
        ]
    )
    target = store / key
    with lock(store / (key + ".lock")):
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=store) as tmp:
                work = Path(tmp)
                output = work / "output"
                output.mkdir()
                result = output / "adapter-result.json"
                payload = {
                    "requirements": read(root / "requirements.json"),
                    "recipe": spec["recipe"],
                    "seed": options.get("seed", 0),
                    "delivery": "Export the named objects in a self-contained scene.glb.",
                }
                reference = work / spec["image_name"]
                shutil.copyfile(root / spec["image_name"], reference)
                reference.chmod(0o444)
                job = work / "job.json"
                write(
                    job,
                    {
                        "schema_version": 1,
                        "stage": "sample",
                        "input": {
                            "backend": "blender",
                            "reference": str(reference),
                            "task_prompt": json.dumps(payload, ensure_ascii=False),
                        },
                        "settings": {"models": {}, "runtime": {}},
                        "output_dir": str(output),
                        "result_file": str(result),
                    },
                )
                # The configured executable is a trusted sandbox/service launcher.
                # No command or Python source is ever taken from a returned artifact.
                with subprocess.Popen(
                    [*cfg["command"], "--job", str(job)],
                    cwd=work,
                    env={
                        k: os.environ[k]
                        for k in ("PATH", "LANG", "LC_ALL")
                        if k in os.environ
                    },
                    stdin=subprocess.DEVNULL,
                ) as proc:
                    try:
                        code = proc.wait(timeout=cfg.get("timeout_s", 600))
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                    if code:
                        raise RuntimeError(
                            f"Generator adapter exited with status {code}"
                        )
                if digest(reference) != spec["image_sha256"]:
                    raise ValueError("Generator changed its input image")
                receipt = read(_checked_file(output, result.name))
                rel = Path(receipt["artifact"]).relative_to(output) / "scene.glb"
                source = _checked_file(output, str(rel))
                if source.stat().st_size > cfg.get("max_bytes", 512 * 1024 * 1024):
                    raise ValueError("Generated GLB exceeds worker byte limit")
                bundle = work / "bundle"
                bundle.mkdir()
                shutil.copyfile(source, bundle / "scene.glb")
                write(
                    bundle / "receipt.json",
                    {
                        "sha256": digest(bundle / "scene.glb"),
                        "revision": cfg["generator_revision"],
                        "model": receipt.get("model"),
                        "harness": receipt.get("harness"),
                    },
                )
                bundle.rename(target)
        if digest(target / "scene.glb") != read(target / "receipt.json")["sha256"]:
            raise ValueError("Cached generation changed")
    return target / "scene.glb"


def _asset(
    source: Path, row: dict, store: Path, profile_hash: str
) -> tuple[Path, dict]:
    from embodichain.gen_sim.asset_engine.pipeline._blender import _convert

    args = dict(
        names=row["members"],
        origin="center",
        scale=1.0,
        body=row["body"],
        mass_kg=row.get("mass_kg"),
        collision=row.get("collision"),
        friction=row.get("friction", 0.5),
        restitution=row.get("restitution", 0.0),
        package=False,
        packed_only=True,
    )
    sha = digest(source)
    key = fingerprint([profile_hash, sha, args])
    directory = store / key
    with lock(store / (key + ".lock")):
        if not directory.exists():
            _convert(source, directory, **args)
        info = read(directory / "manifest.json")
        if (
            info["source"]["sha256"] != sha
            or not read(directory / "audit.json")["ready"]
        ):
            raise ValueError("Invalid converted asset")
        for name, expected in info["artifacts"].items():
            if digest(_checked_file(directory, name)) != expected:
                raise ValueError(f"Corrupt cached asset {name}")
    return directory, info


def build(root: Path, spec: dict, dst: Path, checkpoint: Any) -> None:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils
    from embodichain.gen_sim.workflow import load_generated_scene
    from dexsim.kit.simready import parse_ready_usd

    store = root.parent / "cache"
    store.mkdir(exist_ok=True)
    opts = spec["options"]
    recipe = spec["recipe"]
    checkpoint("sources")
    paths = {name: root / "sources" / file for file, name in spec["files"].items()}
    if opts["mode"] == "generator":
        generated = _generate(root, spec, store)
        paths = {k: generated for k in recipe["sources"]}
    elif (
        fingerprint({k: digest(p) for k, p in paths.items()})
        != opts["source_bundle_sha256"]
    ):
        raise ValueError("Source snapshot changed")
    dst.mkdir()
    (dst / "meshes").mkdir()
    stage = Usd.Stage.CreateNew(str(dst.parent / "scene.usda"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Scene").GetPrim())
    objects = []
    provenance = {}
    for item in recipe["objects"]:
        uid = item["uid"]
        checkpoint("convert:" + uid)
        asset, info = _asset(
            paths[item["source"]], item, store, opts["converter_profile_sha256"]
        )
        position = item.get("position_m", info["selection"]["pivot_m"])
        rotation = item.get("rotation_euler_xyz_degrees", [0, 0, 0])
        path = "/Scene/" + uid
        owner = UsdGeom.Xform.Define(stage, path)
        owner.GetPrim().GetReferences().AddReference(str(asset / info["usd"]), "/Asset")
        owner.AddTranslateOp().Set(Gf.Vec3d(*position))
        # Binding uses intrinsic XYZ. USD's rotateZYX applies Z first.
        if any(rotation):
            owner.AddRotateZYXOp().Set(Gf.Vec3f(*rotation))
        glb = f"meshes/{uid}.glb"
        shutil.copyfile(asset / info["mesh"], dst / glb)
        physics = {"body_type": item["body"]}
        if item["body"] == "dynamic":
            physics["attrs"] = {"mass_props": {"mass": item["mass_kg"]}}
        obj = dict(
            uid=uid,
            kind="rigid",
            name=uid,
            description=item.get("description", uid),
            category=item.get("category", uid),
            source_prim_path=path,
            mesh_path=glb,
            mesh_sha256=digest(dst / glb),
            pose=dict(
                position=position, rotation_euler_xyz_degrees=rotation, scale=[1, 1, 1]
            ),
            physics=physics,
        )
        if "affordances" in item:
            obj["affordances"] = item["affordances"]
        objects.append(obj)
        provenance[uid] = {
            "source": item["source"],
            "selection": info["selection"],
            "physics": info["physics"],
            "asset_sha256": info["artifacts"][info["usd"]],
            "source_sha256": info["source"]["sha256"],
            "parser_warnings": read(asset / "audit.json")["parser_warnings"],
        }
    checkpoint("compose")
    flat = dst.parent / "packed.usdc"
    stage.Flatten().Export(str(flat))
    package = dst / "scene.usdz"
    if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(flat)), str(package)):
        raise ValueError("Failed to package scene")
    layers, assets, missing = UsdUtils.ComputeAllDependencies(
        Sdf.AssetPath(str(package))
    )
    if missing or any(
        str(p) != str(package) and not str(p).startswith(str(package) + "[")
        for p in [*(l.realPath for l in layers), *assets]
    ):
        raise ValueError("Scene package is not self-contained")
    parsed = parse_ready_usd(package)
    actors = {m.usd.prim_path: m for m in parsed.mesh_objects}
    if set(actors) != {o["source_prim_path"] for o in objects}:
        raise ValueError("USDZ objects differ from recipe")
    for item in objects:
        actor = actors[item["source_prim_path"]]
        phys = provenance[item["uid"]]["physics"]
        if (
            not actor.renders
            or not actor.collisions
            or actor.physics.actor_type.name.lower() != phys["body"]
            or (
                phys["body"] == "dynamic"
                and not math.isclose(actor.physics.mass, phys["mass_kg"], rel_tol=1e-6)
            )
        ):
            raise ValueError(f"Missing or changed physics for {item['uid']}")
    lineage = {
        "objects": provenance,
        "options": opts,
        "requirements_sha256": spec["requirements_sha256"],
    }
    if opts["mode"] == "generator":
        lineage["generator"] = read(generated.parent / "receipt.json")
    write(dst / "provenance.json", lineage)
    inventory = {
        p.relative_to(dst).as_posix(): digest(p)
        for p in sorted(dst.rglob("*"))
        if p.is_file()
    }
    manifest = dict(
        schema_version="embodichain.generated-scene/v1",
        scene_id=root.name,
        coordinates={"editable_frame": "Y-up", "runtime_frame": "Z-up", "units": "m"},
        source={
            "provider": "blender",
            "request_hash": spec["request_hash"],
            "image_sha256": spec["image_sha256"],
        },
        requirements_sha256=spec["requirements_sha256"],
        artifacts=inventory,
        runtime_asset={"path": "scene.usdz", "sha256": inventory["scene.usdz"]},
        objects=objects,
        graph=dict(
            nodes=[dict(object_id=o["uid"], parent_id=None) for o in objects],
            relations=[],
        ),
    )
    for field in ("parent_candidate_id", "feedback_sha256", "attempt_id"):
        if field in opts:
            manifest[field] = opts[field]
    write(dst / "generated_scene.json", manifest)
    load_generated_scene(dst)
