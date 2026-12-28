# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Dense swept MorphIt self-collision and unified SceneSpec SDF evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch

from .contracts import MeshObstacle, PrimitiveObstacle, SceneSpec
from .robots import BenchmarkRobotKinematics, quat_to_rotmat

__all__ = [
    "TrajectoryCollisionResult",
    "evaluate_config_clearances",
    "evaluate_trajectory_collisions",
    "primitive_signed_distance",
    "sweep_segments_collision_free",
]

_LARGE_CLEARANCE_M = 10.0
_CLEARANCE_CHUNK_SIZE = 4096
_DEFAULT_SWEEP_MAX_STEP_RAD = 0.025


@dataclass(frozen=True)
class TrajectoryCollisionResult:
    """Per-row minimum signed clearances [m] across subdivided trajectory sweeps."""

    min_self_clearance_m: torch.Tensor  # (B,)
    min_env_clearance_m: torch.Tensor | None  # (B,) or None if no scene obstacles


def primitive_signed_distance(
    points_m: torch.Tensor,
    obstacle: PrimitiveObstacle,
) -> torch.Tensor:
    """Exact signed distance [m] from ``(..., 3)`` points to an oriented ``PrimitiveObstacle``."""
    dev, dt = points_m.device, points_m.dtype
    obs_pos = torch.tensor(obstacle.position_m, dtype=dt, device=dev)
    obs_rot = quat_to_rotmat(
        torch.tensor(obstacle.quaternion_xyzw, dtype=dt, device=dev)
    )
    local = torch.matmul(points_m - obs_pos, obs_rot)

    if obstacle.kind == "sphere":
        return torch.linalg.vector_norm(local, dim=-1) - float(obstacle.dimensions_m[0])

    if obstacle.kind == "box":
        half = torch.tensor(
            [0.5 * d for d in obstacle.dimensions_m], dtype=dt, device=dev
        )
        q = local.abs() - half
        return torch.linalg.vector_norm(q.clamp_min(0.0), dim=-1) + q.amax(
            dim=-1
        ).clamp_max(0.0)

    if obstacle.kind == "cylinder":
        radial = torch.hypot(local[..., 0], local[..., 1]) - float(
            obstacle.dimensions_m[0]
        )
        axial = local[..., 2].abs() - 0.5 * float(obstacle.dimensions_m[1])
        d = torch.stack((radial, axial), dim=-1)
        return torch.linalg.vector_norm(d.clamp_min(0.0), dim=-1) + d.amax(
            dim=-1
        ).clamp_max(0.0)

    raise ValueError(f"Unsupported primitive kind: {obstacle.kind!r}")


@lru_cache(maxsize=32)
def _cached_mesh_raycasting_scene(
    mesh_path: str,
    scale: tuple[float, float, float],
) -> object:
    import numpy as np
    import open3d as o3d
    import trimesh

    loaded = trimesh.load(mesh_path, force="mesh")
    verts = np.asarray(loaded.vertices, dtype=np.float32) * np.asarray(
        scale, dtype=np.float32
    )
    faces = np.asarray(loaded.faces, dtype=np.uint32)
    t_mesh = o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(verts, dtype=o3d.core.Dtype.Float32),
        o3d.core.Tensor(faces, dtype=o3d.core.Dtype.UInt32),
    )
    rc_scene = o3d.t.geometry.RaycastingScene()
    rc_scene.add_triangles(t_mesh)
    return rc_scene


def _mesh_signed_distance(
    points_m: torch.Tensor,
    obstacle: MeshObstacle,
) -> torch.Tensor:
    import open3d as o3d

    dev, dt = points_m.device, points_m.dtype
    obs_pos = torch.tensor(obstacle.position_m, dtype=dt, device=dev)
    obs_rot = quat_to_rotmat(
        torch.tensor(obstacle.quaternion_xyzw, dtype=dt, device=dev)
    )
    local = torch.matmul(points_m - obs_pos, obs_rot)
    rc_scene: Any = _cached_mesh_raycasting_scene(obstacle.mesh_path, obstacle.scale)
    flat_np = (
        local.detach().to(device="cpu", dtype=torch.float32).reshape(-1, 3).numpy()
    )
    sdf_np = rc_scene.compute_signed_distance(
        o3d.core.Tensor(flat_np, dtype=o3d.core.Dtype.Float32)
    ).numpy()
    return (
        torch.from_numpy(sdf_np).to(device=dev, dtype=dt).reshape(points_m.shape[:-1])
    )


def evaluate_config_clearances(
    kin: BenchmarkRobotKinematics,
    joint_positions: torch.Tensor,
    *,
    scene: SceneSpec | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute ``(self_clearance_m, env_clearance_m)`` for ``(N, D)`` configurations."""
    if joint_positions.ndim != 2:
        raise ValueError("joint_positions must have shape (N, D)")
    if scene is not None and scene.esdf_path is not None:
        raise ValueError(
            f"SceneSpec {scene.scene_id!r} specifies external esdf_path={scene.esdf_path!r}, "
            "which is not supported; provide primitive or mesh obstacles."
        )
    n = joint_positions.shape[0]
    fk = kin.forward(joint_positions)

    num_spheres = kin.sphere_radius.numel()
    if num_spheres > 0:
        f_pos = fk.frame_positions.index_select(1, kin.sphere_frame)
        f_rot = fk.frame_rotations.index_select(1, kin.sphere_frame)
        world_centers = f_pos + torch.einsum("nmij,mj->nmi", f_rot, kin.sphere_center)
        radii = kin.sphere_radius
    else:
        world_centers = joint_positions.new_empty((n, 0, 3))
        radii = joint_positions.new_empty((0,))

    if kin.pair_idx_a.numel() > 0:
        ca = world_centers.index_select(1, kin.pair_idx_a)
        cb = world_centers.index_select(1, kin.pair_idx_b)
        pair_clear = torch.linalg.vector_norm(
            ca - cb, dim=-1
        ) - kin.pair_radii_sum.unsqueeze(0)
        min_self = pair_clear.amin(dim=-1)
    else:
        min_self = torch.full(
            (n,), _LARGE_CLEARANCE_M, dtype=kin.dtype, device=kin.device
        )

    if scene is None or (not scene.primitives and not scene.meshes):
        return min_self, None

    all_centers = [world_centers] if num_spheres > 0 else []
    all_radii = [radii] if num_spheres > 0 else []
    if scene.attached_spheres:
        att_c_list = []
        att_r_list = []
        for att in scene.attached_spheres:
            loc = torch.tensor(att.center_local_m, dtype=kin.dtype, device=kin.device)
            if att.frame_index == -1:
                c_w = fk.tcp_position + torch.matmul(fk.tcp_matrix[:, :3, :3], loc)
            else:
                c_w = fk.frame_positions[:, att.frame_index] + torch.matmul(
                    fk.frame_rotations[:, att.frame_index], loc
                )
            att_c_list.append(c_w.unsqueeze(1))
            att_r_list.append(att.radius_m)
        all_centers.append(torch.cat(att_c_list, dim=1))
        all_radii.append(torch.tensor(att_r_list, dtype=kin.dtype, device=kin.device))

    if not all_centers:
        return min_self, torch.full(
            (n,), _LARGE_CLEARANCE_M, dtype=kin.dtype, device=kin.device
        )

    env_centers = torch.cat(all_centers, dim=1)
    env_radii = torch.cat(all_radii, dim=0).unsqueeze(0)
    min_env = torch.full((n,), _LARGE_CLEARANCE_M, dtype=kin.dtype, device=kin.device)
    for prim in scene.primitives:
        sdf = primitive_signed_distance(env_centers, prim) - env_radii
        min_env = torch.minimum(min_env, sdf.amin(dim=-1))
    for mesh_obs in scene.meshes:
        sdf = _mesh_signed_distance(env_centers, mesh_obs) - env_radii
        min_env = torch.minimum(min_env, sdf.amin(dim=-1))

    return min_self, min_env


def _chunked_clearances(
    kin: BenchmarkRobotKinematics,
    flat_q: torch.Tensor,
    *,
    scene: SceneSpec | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    self_chunks: list[torch.Tensor] = []
    env_chunks: list[torch.Tensor] = []
    for start in range(0, flat_q.shape[0], _CLEARANCE_CHUNK_SIZE):
        sc, ec = evaluate_config_clearances(
            kin, flat_q[start : start + _CLEARANCE_CHUNK_SIZE], scene=scene
        )
        self_chunks.append(sc)
        if ec is not None:
            env_chunks.append(ec)
    return torch.cat(self_chunks, dim=0), (
        torch.cat(env_chunks, dim=0) if env_chunks else None
    )


def _subdivide_segments(
    q0: torch.Tensor,
    q1: torch.Tensor,
    max_step_rad: float,
    *,
    include_end: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized adaptive subdivision for ``(M, D)`` segments ``q0 -> q1``.

    Returns ``(flat_samples, seg_ids)`` with adjacent samples ``<= max_step_rad`` apart.
    """
    step = max_step_rad if max_step_rad > 0.0 else _DEFAULT_SWEEP_MAX_STEP_RAD
    delta = q1 - q0
    subs = torch.ceil(delta.abs().amax(dim=-1) / step).to(torch.int64).clamp(1, 8192)
    counts = subs + 1 if include_end else subs
    total = int(counts.sum().item())
    seg_ids = torch.repeat_interleave(
        torch.arange(q0.shape[0], device=q0.device, dtype=torch.int64), counts
    )
    starts = torch.cumsum(counts, dim=0) - counts
    local_idx = torch.arange(
        total, device=q0.device, dtype=torch.int64
    ) - starts.index_select(0, seg_ids)
    alphas = (
        local_idx.to(q0.dtype) / subs.index_select(0, seg_ids).to(q0.dtype)
    ).unsqueeze(-1)
    samples = q0.index_select(0, seg_ids) + alphas * delta.index_select(0, seg_ids)
    return samples, seg_ids


def evaluate_trajectory_collisions(
    kin: BenchmarkRobotKinematics,
    positions: torch.Tensor,
    valid_steps: torch.Tensor,
    *,
    scene: SceneSpec | None = None,
    subdivide_max_step_rad: float = _DEFAULT_SWEEP_MAX_STEP_RAD,
) -> TrajectoryCollisionResult:
    """Audit minimum self and scene clearances along each row's active swept path."""
    if positions.ndim != 3:
        raise ValueError("positions must have shape (B, T, D)")
    if scene is not None and scene.esdf_path is not None:
        raise ValueError(
            f"SceneSpec {scene.scene_id!r} specifies external esdf_path={scene.esdf_path!r}, "
            "which is not supported; provide primitive or mesh obstacles."
        )
    b, max_t, dof = positions.shape
    pos = positions.to(device=kin.device, dtype=kin.dtype)
    min_self_rows = torch.full(
        (b,), _LARGE_CLEARANCE_M, dtype=kin.dtype, device=kin.device
    )
    has_env = scene is not None and bool(scene.primitives or scene.meshes)
    min_env_rows = (
        torch.full((b,), _LARGE_CLEARANCE_M, dtype=kin.dtype, device=kin.device)
        if has_env
        else None
    )

    lengths_dev = valid_steps.to(device=kin.device, dtype=torch.int64).clamp(1, max_t)
    t_idx = torch.arange(max_t, dtype=torch.int64, device=kin.device).unsqueeze(0)
    row_finite_dev = (
        torch.isfinite(pos).all(dim=-1) | (t_idx >= lengths_dev.unsqueeze(1))
    ).all(dim=-1)

    lengths_list = [int(v) for v in lengths_dev.detach().cpu().tolist()]
    finite_list = [bool(v) for v in row_finite_dev.detach().cpu().tolist()]

    samples_per_row: list[torch.Tensor] = []
    counts: list[int] = []
    for row in range(b):
        if not finite_list[row]:
            samples_per_row.append(pos.new_empty((0, dof)))
            counts.append(0)
            min_self_rows[row] = float("nan")
            if min_env_rows is not None:
                min_env_rows[row] = float("nan")
            continue

        row_q = pos[row, : lengths_list[row]]
        if row_q.shape[0] <= 1 or subdivide_max_step_rad <= 0.0:
            dense = row_q
        elif (
            float((row_q[1:] - row_q[:-1]).abs().amax().item())
            <= subdivide_max_step_rad
        ):
            dense = row_q
        else:
            interp, _ = _subdivide_segments(
                row_q[:-1], row_q[1:], subdivide_max_step_rad, include_end=False
            )
            dense = torch.cat((interp, row_q[-1:]), dim=0)
        samples_per_row.append(dense)
        counts.append(dense.shape[0])

    if sum(counts) > 0:
        flat_q = torch.cat([s for s in samples_per_row if s.numel() > 0], dim=0)
        all_self, all_env = _chunked_clearances(kin, flat_q, scene=scene)
        offset = 0
        for row, cnt in enumerate(counts):
            if cnt == 0:
                continue
            min_self_rows[row] = all_self[offset : offset + cnt].amin()
            if min_env_rows is not None and all_env is not None:
                min_env_rows[row] = all_env[offset : offset + cnt].amin()
            offset += cnt

    return TrajectoryCollisionResult(
        min_self_clearance_m=min_self_rows,
        min_env_clearance_m=min_env_rows,
    )


def sweep_segments_collision_free(
    kin: BenchmarkRobotKinematics,
    q_from: torch.Tensor,
    q_to: torch.Tensor,
    *,
    scene: SceneSpec | None = None,
    min_clearance_m: float = 0.005,
    max_step_rad: float = _DEFAULT_SWEEP_MAX_STEP_RAD,
) -> torch.Tensor:
    """Batched segment clearance check without per-row Python subdivision loops."""
    if q_from.ndim != 2 or q_to.shape != q_from.shape:
        raise ValueError("q_from and q_to must have matching shape (N, D)")
    if scene is not None and scene.esdf_path is not None:
        raise ValueError(
            f"SceneSpec {scene.scene_id!r} specifies external esdf_path={scene.esdf_path!r}, "
            "which is not supported; provide primitive or mesh obstacles."
        )
    n = q_from.shape[0]
    if n == 0:
        return torch.ones((0,), dtype=torch.bool, device=kin.device)
    a = q_from.to(device=kin.device, dtype=kin.dtype)
    b = q_to.to(device=kin.device, dtype=kin.dtype)
    flat_q, seg_ids = _subdivide_segments(a, b, max_step_rad, include_end=True)
    all_self, all_env = _chunked_clearances(kin, flat_q, scene=scene)
    min_self = torch.full((n,), _LARGE_CLEARANCE_M, dtype=kin.dtype, device=kin.device)
    min_self.scatter_reduce_(0, seg_ids, all_self, reduce="amin", include_self=True)
    ok = min_self >= min_clearance_m
    if all_env is not None:
        min_env = torch.full(
            (n,), _LARGE_CLEARANCE_M, dtype=kin.dtype, device=kin.device
        )
        min_env.scatter_reduce_(0, seg_ids, all_env, reduce="amin", include_self=True)
        ok = ok & (min_env >= min_clearance_m)
    return ok
