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

"""Cook the grasp benchmark's DexUni target as one VisACD decomposition."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import fields, replace
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from dexsim.spawn import ArticulationDesc, CollisionDesc, ObjectDesc
    from embodichain.lab.sim.cfg import RigidObjectCfg

__all__ = [
    "MAX_HULLS",
    "dexuni_collision_mesh",
    "prepare_dexuni_collision",
    "prepare_dexuni_hand_collision",
]

MAX_HULLS = 16


def _has_active_collision(shapes: Sequence[CollisionDesc]) -> bool:
    return any(
        shape.enable_collision is not False
        and (shape.newton is None or shape.newton.collision_group != 0)
        for shape in shapes
    )


def _configure_collision(
    shape: CollisionDesc,
    *,
    group: int | None = None,
    solref: tuple[float, float] | None = None,
    condim: int | None = None,
    mu_torsional: float | None = None,
) -> None:
    from dexsim.spawn import NewtonCollisionDesc

    overrides = {
        "collision_group": group,
        "solref": solref,
        "condim": condim,
        "mu_torsional": mu_torsional,
    }
    updates = {key: value for key, value in overrides.items() if value is not None}
    if shape.enable_collision is False or not updates:
        return
    material = shape.newton
    if material is None:
        # Leave all other properties to the SDK's normal inheritance rules.
        material = NewtonCollisionDesc(
            **dict.fromkeys(f.name for f in fields(NewtonCollisionDesc))
        )
    if material.collision_group == 0:
        return
    shape.newton = replace(material, **updates)


def prepare_dexuni_hand_collision(
    descriptor: ArticulationDesc,
    pad_links: Sequence[str] = (),
    *,
    pad_solref: tuple[float, float] | None = None,
    pad_condim: int | None = None,
    pad_mu_torsional: float | None = None,
    finger_mass_kg: float | None = None,
    recompute_finger_inertia: bool = True,
    link_masses_kg: Mapping[str, float] | None = None,
    collision_link_mass_scale: float = 1.0,
) -> None:
    """Prepare the resolved hand's shapes for a DexUni grasp trial.

    Args:
        descriptor: The source-resolved hand in the template arena.
        pad_links: URDF links used for the benchmark's finger-pad observations.
        pad_solref: Optional MuJoCo contact response for those links.
        pad_condim: Optional MuJoCo contact dimension for the pad shapes.
        pad_mu_torsional: Optional torsional friction coefficient in metres.
        finger_mass_kg: Mass of each pad link, overriding the hand-wide scale.
        recompute_finger_inertia: With a finger mass set, derive the pad COM
            and inertia from collision geometry at the effective mass.
        link_masses_kg: Exact URDF link masses take precedence over both
            defaults. Links outside the recomputation policy scale their
            source inertia about the original COM when a tensor is available.
        collision_link_mass_scale: Scale the source mass and inertia of hand
            links with active colliders. An exact link mass takes precedence.
    """
    from dexsim.spawn import RigidBodyPhysicsDesc

    masses = {}
    if collision_link_mass_scale != 1.0:
        for link in descriptor.links:
            body = link.rigid_body
            if (
                body is not None
                and body.mass is not None
                and body.mass > 0
                and _has_active_collision(link.collisions)
            ):
                masses[link.name] = body.mass * collision_link_mass_scale
    if finger_mass_kg is not None:
        masses.update(dict.fromkeys(pad_links, finger_mass_kg))
    masses.update(link_masses_kg or {})
    for name, mass in masses.items():
        link = descriptor.get_link_desc(name)
        if (
            finger_mass_kg is not None
            and recompute_finger_inertia
            and name in pad_links
        ):
            if not _has_active_collision(link.collisions):
                raise ValueError(
                    f"Cannot derive inertia for finger {name!r} without active colliders."
                )
            descriptor.set_link_properties(
                name,
                rigid_body=RigidBodyPhysicsDesc.dynamic(mass=mass),
                replace_inertial=True,
            )
            # DexSim clears the tensor but merges an omitted COM from the URDF.
            # Clear both so Newton integrates the shapes about their own COM.
            link.rigid_body.com_position = None
            continue
        body = link.rigid_body
        if body is None:
            raise ValueError(
                f"Cannot set grasp link mass for {name!r} without rigid-body properties."
            )
        inertia = body.inertia
        if inertia is not None:
            if body.mass is None or not np.isfinite(body.mass) or body.mass <= 0:
                raise ValueError(
                    f"Cannot rescale the inertia of grasp link {name!r} without a positive source mass."
                )
            inertia = np.asarray(inertia) * (mass / body.mass)
        descriptor.set_link_properties(
            name,
            rigid_body=replace(body, mass=mass, density=None, inertia=inertia),
            replace_inertial=True,
        )
    # Shapes in the same negative group ignore one another but contact the
    # target and support. Avoid expanding a compound hand into O(n²) pairs.
    group = None if descriptor.enable_self_collision else -1
    for link in descriptor.links:
        is_pad = link.name in pad_links
        for shape in link.collisions:
            _configure_collision(
                shape,
                group=group,
                solref=pad_solref if is_pad else None,
                condim=pad_condim if is_pad else None,
                mu_torsional=pad_mu_torsional if is_pad else None,
            )
    descriptor.enable_self_collision = True


def dexuni_collision_mesh(
    descriptor: ObjectDesc, cfg: RigidObjectCfg
) -> tuple[np.ndarray, np.ndarray] | None:
    """Read the complete object-local surface before scaling or convex cooking.

    USD render descriptors already select the active variants and rigid owner.
    Procedural analytic shapes retain their native collision representation.
    """
    from dexsim.spawn import GeometryType
    from dexsim.spawn.adapters.common import generated_mesh
    from dexsim.types import ActorType
    from embodichain.lab.sim.shapes import CompoundShapeCfg, MeshCfg
    from embodichain.lab.sim.spawn._visuals import _semantic_mesh_arrays

    if descriptor.physics is None or descriptor.physics.actor_type != ActorType.DYNAMIC:
        raise ValueError("DexUni grasp target must be a dynamic rigid body.")
    if not cfg.attrs.enable_collision:
        raise ValueError("DexUni grasp target collisions are explicitly disabled.")
    if cfg.source is None and descriptor.usd is None:
        if not isinstance(cfg.shape, (MeshCfg, CompoundShapeCfg)):
            return None
        surface = cfg.semantic_shape or cfg.shape
    else:
        surface = cfg.semantic_shape

    if surface is not None:
        vertices, faces = _semantic_mesh_arrays(surface)
    else:
        vertices_by_part, faces_by_part = [], []
        vertex_offset = 0
        for render in descriptor.renders:
            if render.geometry_type == GeometryType.GAUSSIAN_SPLAT:
                continue
            if render.file_path and render.vertices is None:
                import trimesh
                from embodichain.lab.sim.cfg.visuals import _resolve_visual_path

                mesh = trimesh.load(
                    _resolve_visual_path(render.file_path), force="mesh", process=False
                )
                transform = render.local_transform
                points = mesh.vertices @ transform[:3, :3].T + transform[:3, 3]
                triangles = np.asarray(mesh.faces)
            else:
                points, triangles, _, _ = generated_mesh(render)
            vertices_by_part.append(points)
            faces_by_part.append(triangles + vertex_offset)
            vertex_offset += len(points)
        if not vertices_by_part:
            raise ValueError("DexUni VisACD requires a visual or semantic target mesh.")
        vertices = np.concatenate(vertices_by_part)
        faces = np.concatenate(faces_by_part)

    vertices = np.ascontiguousarray(vertices, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not len(vertices)
        or not np.isfinite(vertices).all()
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError(
            "DexUni VisACD requires a finite, nonempty target triangle mesh."
        )
    return vertices, faces


def _read_hulls(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    from dexsim.kit.meshproc.convex_cache import load_obj_as_convex_parts

    parts = load_obj_as_convex_parts(str(path))
    if not parts:
        raise ValueError("VisACD produced no convex hulls.")
    if len(parts) <= MAX_HULLS:
        return parts

    # VisACD can return more disconnected pieces than requested. Group nearby
    # pieces and re-hull their union so the cap never drops part of the target.
    from scipy.cluster.hierarchy import cut_tree, linkage
    from trimesh.convex import convex_hull

    centers = [points.mean(axis=0) for points, _ in parts]
    groups = cut_tree(linkage(centers, method="ward"), n_clusters=MAX_HULLS).ravel()
    merged = []
    for group in range(MAX_HULLS):
        indices = np.flatnonzero(groups == group)
        if len(indices) == 1:
            merged.append(parts[indices[0]])
            continue
        hull = convex_hull(np.concatenate([parts[i][0] for i in indices]))
        merged.append(
            (
                np.asarray(hull.vertices, dtype=np.float32),
                np.asarray(hull.faces, dtype=np.int32),
            )
        )
    return merged


def _visacd_parts(
    vertices: np.ndarray, faces: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    from dexsim.kit.meshproc.convex_cache import convex_decomposition_to_obj
    from filelock import FileLock

    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    cache = cache / "embodichain" / "grasp_pose_generator" / "visacd"
    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        f"{version('dexsim-engine')}:{MAX_HULLS}:{vertices.shape}:{faces.shape}".encode()
    )
    digest.update(vertices)
    digest.update(faces)
    path = cache / (digest.hexdigest() + ".obj")
    # The SDK writes its OBJ directly. Serialize this mesh across workers and
    # publish a complete, validated file so a killed worker can be retried.
    with FileLock(path.with_suffix(".lock")):
        if path.is_file():
            return _read_hulls(path)
        with TemporaryDirectory(dir=cache) as staging:
            cooked = convex_decomposition_to_obj(
                vertices,
                faces,
                algorithm="visacd",
                max_convex_hulls=MAX_HULLS,
                cache_dir=staging,
            )
            parts = _read_hulls(Path(cooked))
            os.replace(cooked, path)
        return parts


def prepare_dexuni_collision(descriptor: ObjectDesc, cfg: RigidObjectCfg) -> None:
    """Replace the target colliders with up to 16 hulls of its source surface."""
    from dexsim.spawn import CollisionDesc
    from embodichain.lab.sim.spawn.descriptors import (
        _apply_newton_gap_default,
        _compile_newton_collision,
        _resolve_rigid_physics,
    )

    mesh = dexuni_collision_mesh(descriptor, cfg)
    if mesh is None:
        for shape in descriptor.collisions:
            _configure_collision(shape, group=1)
        return
    vertices, faces = mesh
    # The Newton spawner applies body_scale to all shapes at materialization.
    # Cook in metres, then express the resulting hulls in unscaled body space.
    scale = np.asarray(descriptor.body_scale, dtype=np.float32)
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("DexUni VisACD requires a finite positive target body_scale.")
    parts = _visacd_parts(vertices * scale, faces)

    source = next(
        (c for c in descriptor.collisions if c.enable_collision is not False), None
    )
    if source is None:
        physics = _resolve_rigid_physics(cfg.attrs, newton_solver_type="dexuni")
        material = _compile_newton_collision(physics, newton_solver_type="dexuni")
    else:
        material = source.newton
    if material is not None:
        material = replace(
            material,
            force_sdf=False,
            is_hydroelastic=False,
            convert_to_heightfield=False,
            heightfield_resolution=None,
            sdf_narrow_band_range=None,
            sdf_max_resolution=None,
            sdf_target_voxel_size=None,
            sdf_texture_format=None,
            sdf_padding=None,
            max_hull_vertices=None,
            preserve_mesh_transform=False,
            use_native_mesh_loader=False,
        )
    collisions = []
    for index, (points, triangles) in enumerate(parts):
        hull = CollisionDesc.mesh(
            vertices=points / scale,
            triangles=triangles,
            segment_name=f"visacd_{index}",
        )
        hull.newton = material
        _configure_collision(hull, group=1)
        collisions.append(hull)
    _apply_newton_gap_default(collisions, "dexuni")
    descriptor.collisions = collisions
