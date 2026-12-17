# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Discover a classified DexTrove download and check its single-rigid-body imports."""

from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from ._objects import _MissingPhysicsVariant, _simready_source

__all__ = ["dextrove_objects"]


def _classified_packages(download_root: Path) -> list[tuple[str, str, Path]]:
    """Validate the complete category view before opening individual USD files."""
    root = download_root.expanduser().resolve(strict=True)
    categories = root if root.name == "categories" else root / "categories"
    if not categories.is_dir():
        raise ValueError(f"Expected the DexTrove categories directory at {categories}")

    seen = {}
    packages = []
    for category in sorted(categories.iterdir()):
        if category.name.startswith("."):
            continue
        if not category.is_dir():
            raise ValueError(f"Expected a DexTrove category directory: {category}")
        for entry in sorted(category.iterdir()):
            if entry.name.startswith("."):
                continue
            try:
                uid = str(UUID(entry.name))
            except ValueError as exc:
                raise ValueError(f"Expected a DexTrove asset UUID at {entry}") from exc
            if uid != entry.name:
                raise ValueError(f"Expected a canonical DexTrove asset UUID at {entry}")
            if uid in seen:
                raise ValueError(
                    f"Duplicate DexTrove UUID {uid} in {seen[uid]} and {category.name}"
                )
            if not entry.is_dir():
                raise ValueError(f"Missing or broken DexTrove package: {entry}")
            wrapper = entry / f"{uid}.usda"
            if not wrapper.is_file():
                raise ValueError(f"Missing DexTrove USD entry point: {wrapper}")
            seen[uid] = category.name
            packages.append((uid, category.name, entry.resolve(strict=True)))
    if not packages:
        raise ValueError(f"No classified DexTrove objects in {categories}")
    return packages


def _visual_rigid_source(path: Path, directory: Path) -> dict:
    """Compose one visual prop as a rigid body without editing its USD package."""
    from pxr import Sdf, Usd, UsdPhysics

    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.subLayerPaths = [str(path)]
    original = Sdf.Layer.FindOrOpen(str(path))
    for key in ("defaultPrim", "upAxis", "metersPerUnit", "kilogramsPerUnit"):
        if original.pseudoRoot.HasInfo(key):
            layer.pseudoRoot.SetInfo(key, original.pseudoRoot.GetInfo(key))
    stage = Usd.Stage.Open(layer)
    root = stage.GetDefaultPrim()
    if not root:
        raise ValueError("Expected a default prim for the DexTrove visual target")

    # PrimRange skips instance descendants. Expand one level at a time in
    # the overlay so nested bodies and joints participate in connectivity.
    while instances := [p for p in Usd.PrimRange(root) if p.IsInstance()]:
        for instance in instances:
            if not instance.SetInstanceable(False):
                raise ValueError(f"Cannot expand USD instance {instance.GetPath()}")

    # Keep the authored assembly pose. Independent props in one file must
    # never be welded together just because they share a package.
    prims = list(Usd.PrimRange(root))
    bodies = {p.GetPath() for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    joints = [UsdPhysics.Joint(p) for p in prims if p.IsA(UsdPhysics.Joint)]
    if len(bodies) > 1:
        connected = {body: set() for body in bodies}
        for joint in joints:
            ends = []
            for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
                for target in rel.GetForwardedTargets():
                    # SimReady joints can target a mesh below its rigid owner.
                    owners = [p for p in target.GetPrefixes() if p in bodies]
                    if owners:
                        ends.append(owners[-1])
            if len(ends) == 2:
                a, b = ends
                connected[a].add(b)
                connected[b].add(a)
        pending = [next(iter(bodies))]
        seen = set()
        while pending:
            body = pending.pop()
            if body not in seen:
                seen.add(body)
                pending.extend(connected[body] - seen)
        if seen != bodies:
            raise ValueError(
                f"Expected one connected prop, found {len(bodies)} bodies in disjoint groups"
            )

    for joint in joints:
        joint.GetPrim().SetActive(False)
    for prim in list(Usd.PrimRange(root)):
        for api in (
            UsdPhysics.RigidBodyAPI,
            UsdPhysics.ArticulationRootAPI,
            UsdPhysics.MassAPI,
            UsdPhysics.MaterialAPI,
            UsdPhysics.CollisionAPI,
            UsdPhysics.MeshCollisionAPI,
        ):
            if prim.HasAPI(api):
                prim.RemoveAPI(api)
    UsdPhysics.RigidBodyAPI.Apply(root)

    # The case fingerprint hashes this wrapper. Include the original entry
    # layer's digest so changing the source at the same path invalidates resume.
    layer.customLayerData = {
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
    }
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / path.name
    with TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp) / path.name
        if not layer.Export(str(staged)):
            raise OSError(f"Cannot write DexTrove visual layer {dest}")
        staged.replace(dest)
    return {"file_path": str(dest.resolve())}


def dextrove_objects(
    download_root: Path, *, physics: str, rigid: dict, output: Path
) -> tuple[list[dict], list[dict]]:
    """Return executable suite objects and one import decision per downloaded UUID.

    The download's ``categories/`` view defines the population and the category
    of each object. DexUni cooks the validated visual mesh in the worker.
    Only PhysX requires a compatible authored physics variant and colliders.

    Args:
        download_root: Download destination or its ``categories/`` directory.
        physics: Benchmark backend, ``default`` (PhysX) or ``newton`` (DexUni).
        rigid: Shared rigid-object settings for the selected USD sources.
        output: Benchmark output directory for derived DexUni USD layers.

    Returns:
        Accepted suite object definitions and the complete per-object inventory.

    Raises:
        ValueError: The view is malformed, ambiguous or empty, or the backend
            or supplied rigid settings are invalid.
    """
    from embodichain.lab.sim.cfg import RigidObjectCfg
    from embodichain.lab.sim.spawn.usd import rigid_desc_from_usd
    from ._dexuni_collision import dexuni_collision_mesh

    if physics not in {"default", "newton"}:
        raise ValueError(f"Unsupported DexTrove benchmark backend: {physics!r}")
    solver = "dexuni" if physics == "newton" else None
    objects = []
    inventory = []
    for uid, category, package in _classified_packages(download_root):
        row = {"id": uid, "category": category}
        inventory.append(row)
        try:
            if solver == "dexuni":
                source = _visual_rigid_source(
                    package / f"{uid}.usda", output / "dextrove_visual"
                )
            else:
                source = _simready_source(package, physics)
        except ValueError as exc:
            if solver is None and not isinstance(exc, _MissingPhysicsVariant):
                raise
            row.update(status="excluded", reason=str(exc))
            continue

        settings = {**rigid, "source": source}
        cfg = RigidObjectCfg.from_dict({**settings, "uid": "target"})
        try:
            desc, _ = rigid_desc_from_usd(cfg, newton_solver_type=solver)
            if solver == "dexuni":
                dexuni_collision_mesh(desc, cfg)
            elif not any(
                shape.enable_collision is not False for shape in desc.collisions
            ):
                raise ValueError("No enabled collision shapes")
        except (ValueError, NotImplementedError) as exc:
            row.update(status="excluded", reason=str(exc))
            continue
        row["status"] = "ready"
        objects.append({"id": uid, "category": category, "rigid": settings})
    return objects, inventory
