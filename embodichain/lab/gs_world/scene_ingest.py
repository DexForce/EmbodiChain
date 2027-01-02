# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Calibrated SceneBundle ingestion and WorldState export for SimulationManager."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from gs_world.rendering.gaussian_types import GaussianTarget
from gs_world.protocols import StateFrame
from gs_world.scene import (
    ScaleStatus,
    SceneBundle,
    apply_calibration_to_pose,
    compute_file_sha256,
)
from gs_world.physics.state import (
    ArticulationState,
    DeformableEntityState,
    RigidBodyState,
    WorldState,
)

if TYPE_CHECKING:
    import torch
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.objects import VisualObject

__all__ = ["LoadedSceneBundle", "load_scene_bundle", "export_world_state"]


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
    visual_mesh_uids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "visual_objects", MappingProxyType(dict(self.visual_objects))
        )
        object.__setattr__(
            self, "rigid_objects", MappingProxyType(dict(self.rigid_objects))
        )
        object.__setattr__(self, "visual_mesh_uids", tuple(self.visual_mesh_uids))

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
        VisualElementCfg,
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
        VisualElementCfg,
    )


def _safe_element_id(candidate: str, fallback: str) -> str:
    if isinstance(candidate, str) and candidate and "/" not in candidate:
        return candidate
    return fallback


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
       and refuses to spawn colliders, movable physical objects, or deformable
       assets from an ``arbitrary_up_to_scale`` bundle unless
       ``allow_approximate_physics=True``.
    2. **Integrity verification**: verifies SHA-256 digests of every referenced
       3DGS PLY layer, visual mesh, and collision mesh before mutating ``sim``.
    3. **Atomic calibration**: applies ``bundle.calibration`` (uniform scale and
       rigid rotation/translation) identically across static background 3DGS
       layers, static PBR visual meshes, optional static kinematic collision
       meshes, and multi-modal movable objects (3DGS-only, Mesh-only, or
       3DGS+Mesh).

    Args:
        sim: Target :class:`~embodichain.lab.sim.SimulationManager`.
        bundle: Immutable :class:`~gs_world.scene.SceneBundle` to load.
        env_ids: Optional subset of environment indices for returned
            :class:`~gs_world.rendering.gaussian_types.GaussianTarget` handles. Defaults
            to all environments ``0..sim.num_envs - 1``.
        load_colliders: Whether to spawn static background collision meshes and
            per-object collision meshes.
        allow_approximate_physics: Explicitly opt in to loading an
            ``arbitrary_up_to_scale`` bundle with colliders, movable objects, or
            deformable assets.

    Returns:
        :class:`LoadedSceneBundle` containing spawned handles,
        ``visual_mesh_uids``, and :class:`~gs_world.rendering.gaussian_types.GaussianTarget`
        tuples ready for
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

    has_deformable = (
        any(layer.dynamic_class == "deformable" for layer in bundle.layers)
        or any(mesh.dynamic_class == "deformable" for mesh in bundle.visual_meshes)
        or any(
            obj.dynamic_class == "deformable"
            or (obj.layer is not None and obj.layer.dynamic_class == "deformable")
            or (
                obj.visual_mesh is not None
                and obj.visual_mesh.dynamic_class == "deformable"
            )
            for obj in bundle.movable_objects
        )
    )
    has_physics_elements = bool(
        (load_colliders and bundle.colliders)
        or bundle.movable_objects
        or has_deformable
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
    visual_mesh_paths: list[tuple[Any, Path]] = [
        (mesh, _resolve_bundle_file(mesh.mesh_path, bundle.root_dir, mesh.sha256))
        for mesh in bundle.visual_meshes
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
    movable_specs: list[tuple[Any, Path | None, Path | None, Path | None]] = []
    for obj in bundle.movable_objects:
        obj_ply = (
            _resolve_bundle_file(obj.layer.ply_path, bundle.root_dir, obj.layer.sha256)
            if obj.layer is not None
            else None
        )
        obj_visual_mesh = (
            _resolve_bundle_file(
                obj.visual_mesh.mesh_path,
                bundle.root_dir,
                obj.visual_mesh.sha256,
            )
            if obj.visual_mesh is not None
            else None
        )
        obj_collider = (
            _resolve_bundle_file(
                obj.collider.mesh_path, bundle.root_dir, obj.collider.sha256
            )
            if load_colliders and obj.collider is not None
            else None
        )
        movable_specs.append((obj, obj_ply, obj_visual_mesh, obj_collider))

    # Validate UID uniqueness across layers and movable objects before spawning.
    used_uids: set[str] = set()
    for layer, _ in layer_paths:
        if layer.layer_id in used_uids:
            raise ValueError(f"Duplicate scene UID {layer.layer_id!r} in SceneBundle")
        used_uids.add(layer.layer_id)
    for obj, _, _, _ in movable_specs:
        if obj.object_uid in used_uids:
            raise ValueError(
                f"Movable object UID {obj.object_uid!r} collides with a layer UID"
            )
        used_uids.add(obj.object_uid)

    sim_cfgs = _import_sim_cfgs()
    (
        VisualObjectCfg,
        GaussianSplatCfg,
        RigidObjectCfg,
        MeshCfg,
        RigidBodyPhysicsCfg,
        MassPropertiesCfg,
        RigidBodyMaterialCfg,
    ) = sim_cfgs[:7]
    VisualElementCfg = sim_cfgs[7] if len(sim_cfgs) > 7 else None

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
    visual_mesh_uids: list[str] = []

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

    for mesh, mesh_path in visual_mesh_paths:
        if mesh.mesh_id in used_uids:
            continue
        used_uids.add(mesh.mesh_id)
        visual_cfg = VisualObjectCfg(
            uid=mesh.mesh_id,
            init_local_pose=cal_rigid_pose.copy(),
            body_scale=body_scale,
            shape=MeshCfg(fpath=str(mesh_path)),
        )
        visual_objects[mesh.mesh_id] = sim.add_visual_object(visual_cfg)
        visual_mesh_uids.append(mesh.mesh_id)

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

    for obj, obj_ply, obj_visual_mesh, obj_collider in movable_specs:
        base_pose = (
            np.eye(4, dtype=np.float64)
            if obj.initial_pose_4x4 is None
            else np.asarray(obj.initial_pose_4x4, dtype=np.float64)
        )
        calibrated_pose = np.asarray(
            apply_calibration_to_pose(base_pose, cal), dtype=np.float32
        )
        if obj_collider is not None:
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
            rigid_visuals: Any = None
            if obj_ply is not None and obj_visual_mesh is not None:
                if VisualElementCfg is not None:
                    gs_id = _safe_element_id(obj.layer.layer_id, "gaussian")
                    mesh_id = _safe_element_id(obj.visual_mesh.mesh_id, "mesh")
                    if mesh_id == gs_id:
                        mesh_id = f"{mesh_id}_mesh"
                    rigid_visuals = [
                        VisualElementCfg(
                            id=gs_id,
                            representation=GaussianSplatCfg(file_path=str(obj_ply)),
                        ),
                        VisualElementCfg(
                            id=mesh_id,
                            representation=MeshCfg(fpath=str(obj_visual_mesh)),
                        ),
                    ]
                else:
                    rigid_visuals = GaussianSplatCfg(file_path=str(obj_ply))
            elif obj_ply is not None:
                rigid_visuals = GaussianSplatCfg(file_path=str(obj_ply))
            elif obj_visual_mesh is not None and obj_visual_mesh != obj_collider:
                if VisualElementCfg is not None:
                    mesh_id = _safe_element_id(obj.visual_mesh.mesh_id, "mesh")
                    rigid_visuals = [
                        VisualElementCfg(
                            id=mesh_id,
                            representation=MeshCfg(fpath=str(obj_visual_mesh)),
                        )
                    ]
                else:
                    rigid_visuals = MeshCfg(fpath=str(obj_visual_mesh))
            rigid_cfg = RigidObjectCfg(
                uid=obj.object_uid,
                init_local_pose=calibrated_pose,
                body_scale=body_scale,
                body_type="dynamic",
                shape=MeshCfg(fpath=str(obj_collider)),
                visuals=rigid_visuals,
                attrs=attrs,
            )
            rigid_objects[obj.object_uid] = sim.add_rigid_object(rigid_cfg)
        elif obj_ply is not None and obj_visual_mesh is not None:
            if VisualElementCfg is not None:
                gs_id = _safe_element_id(obj.layer.layer_id, "gaussian")
                mesh_id = _safe_element_id(obj.visual_mesh.mesh_id, "mesh")
                if mesh_id == gs_id:
                    mesh_id = f"{mesh_id}_mesh"
                vis_elems: Any = [
                    VisualElementCfg(
                        id=gs_id,
                        representation=GaussianSplatCfg(file_path=str(obj_ply)),
                    ),
                    VisualElementCfg(
                        id=mesh_id,
                        representation=MeshCfg(fpath=str(obj_visual_mesh)),
                    ),
                ]
            else:
                vis_elems = GaussianSplatCfg(file_path=str(obj_ply))
            visual_cfg = VisualObjectCfg(
                uid=obj.object_uid,
                init_local_pose=calibrated_pose,
                body_scale=body_scale,
                visuals=vis_elems,
            )
            visual_objects[obj.object_uid] = sim.add_visual_object(visual_cfg)
            visual_mesh_uids.append(obj.object_uid)
            for env_id in resolved_env_ids:
                movable_targets.append(GaussianTarget(obj.object_uid, env_id))
        elif obj_ply is not None:
            visual_cfg = VisualObjectCfg(
                uid=obj.object_uid,
                init_local_pose=calibrated_pose,
                body_scale=body_scale,
                visuals=GaussianSplatCfg(file_path=str(obj_ply)),
            )
            visual_objects[obj.object_uid] = sim.add_visual_object(visual_cfg)
            for env_id in resolved_env_ids:
                movable_targets.append(GaussianTarget(obj.object_uid, env_id))
        elif obj_visual_mesh is not None:
            visual_cfg = VisualObjectCfg(
                uid=obj.object_uid,
                init_local_pose=calibrated_pose,
                body_scale=body_scale,
                shape=MeshCfg(fpath=str(obj_visual_mesh)),
            )
            visual_objects[obj.object_uid] = sim.add_visual_object(visual_cfg)
            visual_mesh_uids.append(obj.object_uid)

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
        visual_mesh_uids=tuple(visual_mesh_uids),
    )


def _normalize_uids(uids: Sequence[str], *, name: str) -> tuple[str, ...]:
    if isinstance(uids, (str, bytes)) or not isinstance(uids, Iterable):
        raise TypeError(f"{name} must be a sequence of nonempty strings")
    result = tuple(uids)
    if any(not isinstance(uid, str) or not uid for uid in result):
        raise ValueError(f"Every entry in {name} must be a nonempty string")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must contain distinct UIDs")
    return result


def _select_batched_tensor(
    raw: Any,
    env_ids: tuple[int, ...],
    *,
    trailing_dims: int,
    name: str,
) -> torch.Tensor:
    import torch

    if isinstance(raw, torch.Tensor):
        tensor = raw if raw.is_floating_point() else raw.to(dtype=torch.float32)
    else:
        tensor = torch.as_tensor(raw, dtype=torch.float32)

    if tensor.ndim == trailing_dims and len(env_ids) == 1:
        return tensor.unsqueeze(0)
    if tensor.ndim != trailing_dims + 1:
        raise ValueError(
            f"{name} must have {trailing_dims + 1} dimensions "
            f"(or {trailing_dims} for a single environment), got shape "
            f"{tuple(tensor.shape)}"
        )
    max_env = max(env_ids)
    if tensor.shape[0] <= max_env:
        raise ValueError(
            f"{name} batch size {tensor.shape[0]} is too small for requested "
            f"env_id {max_env}"
        )
    if env_ids == tuple(range(tensor.shape[0])):
        return tensor
    index = torch.tensor(env_ids, dtype=torch.long, device=tensor.device)
    return tensor.index_select(0, index)


def _lookup_rigid(sim: Any, uid: str) -> Any:
    getter = getattr(sim, "get_rigid_object", None)
    obj = getter(uid) if callable(getter) else None
    if obj is None:
        obj = getattr(sim, "_rigid_objects", {}).get(uid)
    if obj is None:
        raise KeyError(f"Rigid object {uid!r} not found in SimulationManager")
    return obj


def _lookup_articulation(sim: Any, uid: str) -> Any:
    for method_name in ("get_articulation", "get_robot"):
        getter = getattr(sim, method_name, None)
        if callable(getter):
            obj = getter(uid)
            if obj is not None:
                return obj
    for attr_name in ("_articulations", "_robots"):
        mapping = getattr(sim, attr_name, None)
        if isinstance(mapping, Mapping) and uid in mapping:
            return mapping[uid]
    raise KeyError(f"Articulation or robot {uid!r} not found in SimulationManager")


def _lookup_deformable(sim: Any, uid: str) -> Any:
    for method_name in (
        "get_deformable_object",
        "get_soft_object",
        "get_cloth_object",
    ):
        getter = getattr(sim, method_name, None)
        if callable(getter):
            obj = getter(uid)
            if obj is not None:
                return obj
    mapping = getattr(sim, "_deformable_objects", None)
    if isinstance(mapping, Mapping) and uid in mapping:
        return mapping[uid]
    raise KeyError(f"Deformable object {uid!r} not found in SimulationManager")


def export_world_state(
    sim: SimulationManager,
    *,
    rigid_uids: Sequence[str] = (),
    articulation_uids: Sequence[str] = (),
    deformable_uids: Sequence[str] = (),
    env_ids: Sequence[int] | None = None,
    stream: str = "embodichain",
    step: int = 0,
    time_s: float = 0.0,
) -> StateFrame[WorldState]:
    """Read simulator handles into a canonical :class:`~gs_world.physics.state.WorldState` frame.

    This bridge is strictly read-only and never advances or mutates ``sim``.

    Args:
        sim: Source :class:`~embodichain.lab.sim.SimulationManager` (or
            compatible read-only facade exposing ``get_rigid_object``,
            ``get_articulation``/``get_robot``, and ``get_deformable_object``).
        rigid_uids: Rigid body UIDs to export into
            :class:`~gs_world.physics.state.RigidBodyState` via
            ``get_local_pose(to_matrix=True)`` or ``get_pose(to_matrix=True)``.
        articulation_uids: Articulation or robot UIDs to export into
            :class:`~gs_world.physics.state.ArticulationState` via ``get_qpos()`` and
            optional ``get_qvel()``.
        deformable_uids: Deformable object UIDs to export into
            :class:`~gs_world.physics.state.DeformableEntityState` via ``get_vertices()``,
            ``get_surface_vertices()``, or particle position/velocity getters.
        env_ids: Optional environment indices to select. Defaults to all
            environments ``0..sim.num_envs - 1``.
        stream: Frame stream identifier.
        step: Zero-based committed step index.
        time_s: Elapsed physical seconds in the stream.

    Returns:
        :class:`~gs_world.protocols.StateFrame` wrapping a canonical
        :class:`~gs_world.physics.state.WorldState`.
    """
    import torch

    resolved_env_ids = _resolve_env_ids(sim, env_ids)
    rigid_id_tuple = _normalize_uids(rigid_uids, name="rigid_uids")
    art_id_tuple = _normalize_uids(articulation_uids, name="articulation_uids")
    deform_id_tuple = _normalize_uids(deformable_uids, name="deformable_uids")

    rigids: RigidBodyState | None = None
    if rigid_id_tuple:
        pose_tensors: list[torch.Tensor] = []
        for uid in rigid_id_tuple:
            obj = _lookup_rigid(sim, uid)
            if callable(getattr(obj, "get_local_pose", None)):
                raw_pose = obj.get_local_pose(to_matrix=True)
            elif callable(getattr(obj, "get_pose", None)):
                raw_pose = obj.get_pose(to_matrix=True)
            else:
                raise AttributeError(
                    f"Rigid object {uid!r} does not expose get_local_pose or get_pose"
                )
            pose_tensors.append(
                _select_batched_tensor(
                    raw_pose,
                    resolved_env_ids,
                    trailing_dims=2,
                    name=f"{uid}.pose",
                )
            )
        rigids = RigidBodyState(
            entity_ids=rigid_id_tuple,
            poses=torch.stack(pose_tensors, dim=1),
            env_ids=resolved_env_ids,
        )

    articulations: ArticulationState | None = None
    if art_id_tuple:
        qpos_tensors: list[torch.Tensor] = []
        qvel_tensors: list[torch.Tensor | None] = []
        for uid in art_id_tuple:
            art = _lookup_articulation(sim, uid)
            if not callable(getattr(art, "get_qpos", None)):
                raise AttributeError(f"Articulation {uid!r} does not expose get_qpos")
            qpos_tensors.append(
                _select_batched_tensor(
                    art.get_qpos(),
                    resolved_env_ids,
                    trailing_dims=1,
                    name=f"{uid}.qpos",
                )
            )
            qvel_getter = getattr(art, "get_qvel", None)
            raw_qvel = qvel_getter() if callable(qvel_getter) else None
            if raw_qvel is not None:
                qvel_tensors.append(
                    _select_batched_tensor(
                        raw_qvel,
                        resolved_env_ids,
                        trailing_dims=1,
                        name=f"{uid}.qvel",
                    )
                )
            else:
                qvel_tensors.append(None)
        qpos_cat = torch.cat(qpos_tensors, dim=-1)
        qvel_cat = (
            torch.cat([t for t in qvel_tensors if t is not None], dim=-1)
            if all(t is not None for t in qvel_tensors)
            else None
        )
        articulations = ArticulationState(
            robot_ids=art_id_tuple,
            qpos=qpos_cat,
            qvel=qvel_cat,
            env_ids=resolved_env_ids,
        )

    deformables: dict[str, DeformableEntityState] = {}
    for uid in deform_id_tuple:
        obj = _lookup_deformable(sim, uid)
        mesh_vertices: torch.Tensor | None = None
        if callable(getattr(obj, "get_vertices", None)):
            raw_verts = obj.get_vertices()
            if raw_verts is not None:
                mesh_vertices = _select_batched_tensor(
                    raw_verts,
                    resolved_env_ids,
                    trailing_dims=2,
                    name=f"{uid}.vertices",
                )
        elif callable(getattr(obj, "get_surface_vertices", None)):
            raw_verts = obj.get_surface_vertices()
            if raw_verts is not None:
                mesh_vertices = _select_batched_tensor(
                    raw_verts,
                    resolved_env_ids,
                    trailing_dims=2,
                    name=f"{uid}.surface_vertices",
                )

        particle_positions: torch.Tensor | None = None
        particle_velocities: torch.Tensor | None = None
        if callable(getattr(obj, "get_particle_positions", None)):
            raw_pts = obj.get_particle_positions()
            if raw_pts is not None:
                particle_positions = _select_batched_tensor(
                    raw_pts,
                    resolved_env_ids,
                    trailing_dims=2,
                    name=f"{uid}.particle_positions",
                )
        elif callable(getattr(obj, "get_particles", None)):
            raw_pts = obj.get_particles()
            if raw_pts is not None:
                particle_positions = _select_batched_tensor(
                    raw_pts,
                    resolved_env_ids,
                    trailing_dims=2,
                    name=f"{uid}.particles",
                )
        elif (
            getattr(obj, "data", None) is not None
            and getattr(obj.data, "nodal_pos_w", None) is not None
        ):
            particle_positions = _select_batched_tensor(
                obj.data.nodal_pos_w,
                resolved_env_ids,
                trailing_dims=2,
                name=f"{uid}.nodal_pos_w",
            )
            if getattr(obj.data, "nodal_vel_w", None) is not None:
                particle_velocities = _select_batched_tensor(
                    obj.data.nodal_vel_w,
                    resolved_env_ids,
                    trailing_dims=2,
                    name=f"{uid}.nodal_vel_w",
                )

        if particle_positions is not None and particle_velocities is None:
            if callable(getattr(obj, "get_particle_velocities", None)):
                raw_vel = obj.get_particle_velocities()
                if raw_vel is not None:
                    particle_velocities = _select_batched_tensor(
                        raw_vel,
                        resolved_env_ids,
                        trailing_dims=2,
                        name=f"{uid}.particle_velocities",
                    )

        if mesh_vertices is None and particle_positions is None:
            raise AttributeError(
                f"Deformable object {uid!r} does not expose vertices or particle "
                "positions"
            )
        deformables[uid] = DeformableEntityState(
            entity_id=uid,
            mesh_vertices=mesh_vertices,
            particle_positions=particle_positions,
            particle_velocities=particle_velocities,
            env_ids=resolved_env_ids,
        )

    return StateFrame(
        stream=stream,
        step=step,
        time_s=time_s,
        value=WorldState(
            rigids=rigids,
            articulations=articulations,
            deformables=deformables,
        ),
    )
