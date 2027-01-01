# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Calibrated SceneBundle ingestion into SimulationManager with R1–R4 guardrails."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from gs_world.gaussian_types import GaussianTarget
from gs_world.scene import (
    ScaleStatus,
    SceneBundle,
    apply_calibration_to_pose,
    compute_file_sha256,
)

if TYPE_CHECKING:
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.objects import VisualObject

__all__ = ["LoadedSceneBundle", "load_scene_bundle"]


@dataclass(frozen=True)
class LoadedSceneBundle:
    """Managed EmbodiChain handles spawned from one calibrated SceneBundle."""

    bundle_id: str
    scale_status: ScaleStatus
    background_targets: tuple[GaussianTarget, ...]
    movable_targets: tuple[GaussianTarget, ...]
    collider_uids: tuple[str, ...]
    visual_objects: Mapping[str, VisualObject]
    rigid_objects: Mapping[str, Any]
    approximate_physics_allowed: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "visual_objects", MappingProxyType(dict(self.visual_objects))
        )
        object.__setattr__(
            self, "rigid_objects", MappingProxyType(dict(self.rigid_objects))
        )

    @property
    def visual_targets(self) -> tuple[GaussianTarget, ...]:
        """All physics-free Gaussian targets ready for ``create_gaussian_renderer``."""
        return self.background_targets + self.movable_targets


def _resolve_bundle_file(path: Path, root_dir: Path, expected_sha256: str) -> Path:
    resolved = path if path.is_absolute() else (root_dir / path)
    actual_sha256 = compute_file_sha256(resolved)
    if actual_sha256 != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 digest mismatch for {resolved}: "
            f"expected {expected_sha256.lower()}, got {actual_sha256}"
        )
    return resolved


def _resolve_env_ids(sim: Any, env_ids: Sequence[int] | None) -> tuple[int, ...]:
    num_envs = int(getattr(sim, "num_envs", 1))
    if num_envs < 1:
        raise ValueError(f"SimulationManager num_envs must be >= 1, got {num_envs}")
    if env_ids is None:
        return tuple(range(num_envs))
    resolved = tuple(env_ids)
    if (
        not resolved
        or any(type(env_id) is not int or env_id < 0 for env_id in resolved)
        or len(set(resolved)) != len(resolved)
    ):
        raise ValueError(
            "env_ids must be a nonempty sequence of distinct nonnegative ints"
        )
    if any(env_id >= num_envs for env_id in resolved):
        raise ValueError(
            f"env_ids {resolved} out of range for simulation with num_envs={num_envs}"
        )
    return resolved


def _import_sim_cfgs() -> tuple[Any, ...]:
    from embodichain.lab.sim.cfg import (
        GaussianSplatCfg,
        MassPropertiesCfg,
        MeshCfg,
        RigidBodyMaterialCfg,
        RigidBodyPhysicsCfg,
        RigidObjectCfg,
        VisualObjectCfg,
    )

    return (
        VisualObjectCfg,
        GaussianSplatCfg,
        RigidObjectCfg,
        MeshCfg,
        RigidBodyPhysicsCfg,
        MassPropertiesCfg,
        RigidBodyMaterialCfg,
    )


def load_scene_bundle(
    sim: SimulationManager,
    bundle: SceneBundle,
    *,
    env_ids: Sequence[int] | None = None,
    load_colliders: bool = True,
    allow_approximate_physics: bool = False,
) -> LoadedSceneBundle:
    """Ingest a calibrated :class:`~gs_world.scene.SceneBundle` into ``sim``.

    Enforces the R1–R4 scene ingestion guards before spawning assets:

    1. **R1 frame & scale guardrail**: requires ``target_convention == "z_up_right_handed"``
       and refuses to spawn colliders or movable physical objects from an
       ``arbitrary_up_to_scale`` bundle unless ``allow_approximate_physics=True``.
    2. **Integrity verification**: verifies SHA-256 digests of every referenced
       3DGS PLY layer and collision mesh before spawning.
    3. **Atomic calibration**: applies ``bundle.calibration`` (uniform scale and
       rigid rotation/translation) identically across static background 3DGS
       layers, optional static kinematic collision meshes, and movable objects.

    Args:
        sim: Target :class:`~embodichain.lab.sim.SimulationManager`.
        bundle: Immutable :class:`~gs_world.scene.SceneBundle` to load.
        env_ids: Optional subset of environment indices for returned
            :class:`~gs_world.gaussian_types.GaussianTarget` handles. Defaults
            to all environments ``0..sim.num_envs - 1``.
        load_colliders: Whether to spawn static background collision meshes and
            per-object collision meshes.
        allow_approximate_physics: Explicitly opt in to loading an
            ``arbitrary_up_to_scale`` bundle with colliders or movable objects.

    Returns:
        :class:`LoadedSceneBundle` containing spawned handles and
        :class:`~gs_world.gaussian_types.GaussianTarget` tuples ready for
        :meth:`~embodichain.lab.sim.SimulationManager.create_gaussian_renderer`.
    """
    if not isinstance(bundle, SceneBundle):
        raise TypeError("bundle must be a gs_world.scene.SceneBundle")
    if not isinstance(load_colliders, bool):
        raise TypeError("load_colliders must be a bool")
    if not isinstance(allow_approximate_physics, bool):
        raise TypeError("allow_approximate_physics must be a bool")

    cal = bundle.calibration
    if cal.target_convention != "z_up_right_handed":
        raise ValueError(
            "EmbodiChain requires a SceneBundle calibrated to 'z_up_right_handed', "
            f"got {cal.target_convention!r}"
        )

    resolved_env_ids = _resolve_env_ids(sim, env_ids)

    has_physics_elements = bool(
        (load_colliders and bundle.colliders) or bundle.movable_objects
    )
    if (
        has_physics_elements
        and cal.scale_status == "arbitrary_up_to_scale"
        and not allow_approximate_physics
    ):
        raise ValueError(
            "Refusing to load uncalibrated arbitrary_up_to_scale SceneBundle into "
            "physics simulation; calibrate first or pass allow_approximate_physics=True"
        )

    # Verify all referenced artifact digests before mutating SimulationManager.
    layer_paths: list[tuple[Any, Path]] = [
        (layer, _resolve_bundle_file(layer.ply_path, bundle.root_dir, layer.sha256))
        for layer in bundle.layers
    ]
    collider_paths: list[tuple[Any, Path]] = (
        [
            (
                collider,
                _resolve_bundle_file(
                    collider.mesh_path, bundle.root_dir, collider.sha256
                ),
            )
            for collider in bundle.colliders
        ]
        if load_colliders
        else []
    )
    movable_specs: list[tuple[Any, Path, Path | None]] = []
    for obj in bundle.movable_objects:
        obj_ply = _resolve_bundle_file(
            obj.layer.ply_path, bundle.root_dir, obj.layer.sha256
        )
        obj_mesh = (
            _resolve_bundle_file(
                obj.collider.mesh_path, bundle.root_dir, obj.collider.sha256
            )
            if load_colliders and obj.collider is not None
            else None
        )
        movable_specs.append((obj, obj_ply, obj_mesh))

    # Validate UID uniqueness across layers and movable objects before spawning.
    used_uids: set[str] = set()
    for layer, _ in layer_paths:
        if layer.layer_id in used_uids:
            raise ValueError(f"Duplicate scene UID {layer.layer_id!r} in SceneBundle")
        used_uids.add(layer.layer_id)
    for obj, _, _ in movable_specs:
        if obj.object_uid in used_uids:
            raise ValueError(
                f"Movable object UID {obj.object_uid!r} collides with a layer UID"
            )
        used_uids.add(obj.object_uid)

    (
        VisualObjectCfg,
        GaussianSplatCfg,
        RigidObjectCfg,
        MeshCfg,
        RigidBodyPhysicsCfg,
        MassPropertiesCfg,
        RigidBodyMaterialCfg,
    ) = _import_sim_cfgs()

    scale = float(cal.uniform_scale)
    body_scale = (scale, scale, scale)
    cal_rigid_pose = np.eye(4, dtype=np.float32)
    cal_rigid_pose[:3, :3] = cal.rotation_matrix().astype(np.float32)
    cal_rigid_pose[:3, 3] = cal.translation_vector().astype(np.float32)

    visual_objects: dict[str, VisualObject] = {}
    rigid_objects: dict[str, Any] = {}
    background_targets: list[GaussianTarget] = []
    movable_targets: list[GaussianTarget] = []
    collider_uids: list[str] = []

    for layer, ply_path in layer_paths:
        uid = layer.layer_id
        visual_cfg = VisualObjectCfg(
            uid=uid,
            init_local_pose=cal_rigid_pose.copy(),
            body_scale=body_scale,
            visuals=GaussianSplatCfg(file_path=str(ply_path)),
        )
        visual_objects[uid] = sim.add_visual_object(visual_cfg)
        for env_id in resolved_env_ids:
            background_targets.append(GaussianTarget(uid, env_id))

    for collider, mesh_path in collider_paths:
        collider_uid = (
            collider.collider_id
            if collider.collider_id not in used_uids
            else f"{bundle.bundle_id}__collider__{collider.collider_id}"
        )
        if collider_uid in used_uids:
            raise ValueError(
                f"Collider UID {collider_uid!r} collides with an existing asset UID"
            )
        used_uids.add(collider_uid)
        collider_cfg = RigidObjectCfg(
            uid=collider_uid,
            init_local_pose=cal_rigid_pose.copy(),
            body_scale=body_scale,
            body_type="kinematic",
            shape=MeshCfg(fpath=str(mesh_path)),
            render_enabled=False,
        )
        rigid_objects[collider_uid] = sim.add_rigid_object(collider_cfg)
        collider_uids.append(collider_uid)

    for obj, obj_ply, obj_mesh in movable_specs:
        base_pose = (
            np.eye(4, dtype=np.float64)
            if obj.initial_pose_4x4 is None
            else np.asarray(obj.initial_pose_4x4, dtype=np.float64)
        )
        calibrated_pose = np.asarray(
            apply_calibration_to_pose(base_pose, cal), dtype=np.float32
        )
        if obj_mesh is not None:
            mass_props = (
                MassPropertiesCfg(mass=float(obj.mass_kg))
                if obj.mass_kg is not None
                else None
            )
            material_props = (
                RigidBodyMaterialCfg(
                    static_friction=float(obj.friction),
                    dynamic_friction=float(obj.friction),
                )
                if obj.friction is not None
                else None
            )
            attrs = RigidBodyPhysicsCfg(
                mass_props=mass_props,
                material_props=material_props,
            )
            rigid_cfg = RigidObjectCfg(
                uid=obj.object_uid,
                init_local_pose=calibrated_pose,
                body_scale=body_scale,
                body_type="dynamic",
                shape=MeshCfg(fpath=str(obj_mesh)),
                visuals=GaussianSplatCfg(file_path=str(obj_ply)),
                attrs=attrs,
            )
            rigid_objects[obj.object_uid] = sim.add_rigid_object(rigid_cfg)
        else:
            visual_cfg = VisualObjectCfg(
                uid=obj.object_uid,
                init_local_pose=calibrated_pose,
                body_scale=body_scale,
                visuals=GaussianSplatCfg(file_path=str(obj_ply)),
            )
            visual_objects[obj.object_uid] = sim.add_visual_object(visual_cfg)
            for env_id in resolved_env_ids:
                movable_targets.append(GaussianTarget(obj.object_uid, env_id))

    return LoadedSceneBundle(
        bundle_id=bundle.bundle_id,
        scale_status=cal.scale_status,
        background_targets=tuple(background_targets),
        movable_targets=tuple(movable_targets),
        collider_uids=tuple(collider_uids),
        visual_objects=visual_objects,
        rigid_objects=rigid_objects,
        approximate_physics_allowed=bool(
            has_physics_elements
            and cal.scale_status == "arbitrary_up_to_scale"
            and allow_approximate_physics
        ),
    )
