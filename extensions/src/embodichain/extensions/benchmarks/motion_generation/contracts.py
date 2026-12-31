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

"""Core simulator-independent contracts for Motion Generation Benchmark."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import MISSING, asdict, dataclass, field, replace
import math
import os
from typing import Any, Literal

import torch

from embodichain.utils.configclass import (
    _validate as _configclass_validate,
    configclass,
)

GoalModality = Literal["joint", "position", "orientation", "pose"]
ExecutionMode = Literal["offline", "online"]
AlgorithmRole = Literal["candidate", "baseline", "diagnostic"]
PrimitiveKind = Literal["box", "sphere", "cylinder"]

VALID_MODALITIES: tuple[GoalModality, ...] = (
    "joint",
    "position",
    "orientation",
    "pose",
)

__all__ = [
    "AlgorithmRole",
    "AttachedSphere",
    "BenchmarkReport",
    "CaseOutcome",
    "ExecutionMode",
    "GoalModality",
    "MeshObstacle",
    "MethodSummary",
    "MotionCase",
    "MotionLimitSpec",
    "OfflinePlanOutput",
    "OnlineRolloutTrace",
    "OnlineStepCommand",
    "OnlineTarget",
    "PrimitiveKind",
    "PrimitiveObstacle",
    "SceneSpec",
    "ToleranceSpec",
    "VALID_MODALITIES",
    "json_safe_value",
]


def json_safe_value(value: Any) -> Any:
    """Recursively normalize arbitrary parameter payloads (including ``Path``) into JSON-safe types."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, os.PathLike):
        return str(os.fspath(value))
    if isinstance(value, Mapping):
        return {str(k): json_safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe_value(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [json_safe_value(v) for v in sorted(value, key=str)]
    if isinstance(value, torch.Tensor):
        return json_safe_value(value.detach().cpu().tolist())
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        try:
            return json_safe_value(item_fn())
        except Exception:
            pass
    return str(value)


def _check_finite_tuple(
    values: tuple[float, ...] | list[float],
    name: str,
    *,
    positive: bool = False,
    length: int | None = None,
) -> tuple[float, ...]:
    out = tuple(float(v) for v in values)
    if length is not None and len(out) != length:
        raise ValueError(f"{name} requires {length} components (got {len(out)})")
    if not out or any(not math.isfinite(v) for v in out):
        raise ValueError(f"{name} must contain finite numbers")
    if positive and any(v <= 0.0 for v in out):
        raise ValueError(f"{name} must contain strictly positive numbers")
    return out


def _check_unit_quat(
    values: tuple[float, ...] | list[float], name: str
) -> tuple[float, float, float, float]:
    q = _check_finite_tuple(values, name, length=4)
    norm = math.hypot(*q)
    if not math.isclose(norm, 1.0, abs_tol=1e-4):
        raise ValueError(f"{name} must be a unit xyzw quaternion (norm={norm:.6f})")
    return (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm)


@dataclass(frozen=True)
class MotionLimitSpec:
    """Per-joint velocity, acceleration, and optional jerk budget."""

    velocity_rad_s: tuple[float, ...]
    acceleration_rad_s2: tuple[float, ...]
    jerk_rad_s3: tuple[float, ...] | None = None
    scale_tag: str = "nominal"

    def __post_init__(self) -> None:
        vel = _check_finite_tuple(self.velocity_rad_s, "velocity_rad_s", positive=True)
        acc = _check_finite_tuple(
            self.acceleration_rad_s2,
            "acceleration_rad_s2",
            positive=True,
            length=len(vel),
        )
        object.__setattr__(self, "velocity_rad_s", vel)
        object.__setattr__(self, "acceleration_rad_s2", acc)
        if self.jerk_rad_s3 is not None:
            jerk = _check_finite_tuple(
                self.jerk_rad_s3, "jerk_rad_s3", positive=True, length=len(vel)
            )
            object.__setattr__(self, "jerk_rad_s3", jerk)
        if not self.scale_tag or not isinstance(self.scale_tag, str):
            raise ValueError("scale_tag must be a non-empty string")

    @property
    def dof(self) -> int:
        return len(self.velocity_rad_s)

    def scaled(
        self,
        factor: float,
        *,
        tag: str,
        joint_index: int | None = None,
    ) -> MotionLimitSpec:
        """Scale all joints (or a single bottleneck joint) by ``factor``."""
        if not math.isfinite(factor) or factor <= 0.0:
            raise ValueError("Limit scale factor must be positive and finite")
        if joint_index is None:
            vel = tuple(v * factor for v in self.velocity_rad_s)
            acc = tuple(a * factor for a in self.acceleration_rad_s2)
        else:
            if not 0 <= joint_index < self.dof:
                raise ValueError(
                    f"joint_index {joint_index} out of range [0, {self.dof})"
                )
            vel = tuple(
                v * factor if i == joint_index else v
                for i, v in enumerate(self.velocity_rad_s)
            )
            acc = tuple(
                a * factor if i == joint_index else a
                for i, a in enumerate(self.acceleration_rad_s2)
            )
        return MotionLimitSpec(
            velocity_rad_s=vel,
            acceleration_rad_s2=acc,
            jerk_rad_s3=(
                None
                if self.jerk_rad_s3 is None
                else tuple(j * factor for j in self.jerk_rad_s3)
            ),
            scale_tag=tag,
        )


@configclass
class ToleranceSpec:
    """Goal arrival (docking vs pass-through), rest, and clearance thresholds."""

    joint_rad: float = 0.01
    position_m: float = 0.005
    orientation_rad: float = 0.05
    stop_velocity_rad_s: float = 0.025
    pass_through_joint_rad: float = 0.02
    pass_through_position_m: float = 0.010
    pass_through_orientation_rad: float = 0.10
    min_self_clearance_m: float = 0.0
    min_env_clearance_m: float = 0.0
    limit_rel_tol: float = 5e-3

    def _check_invariants(self) -> None:
        for name in (
            "joint_rad",
            "position_m",
            "orientation_rad",
            "stop_velocity_rad_s",
            "pass_through_joint_rad",
            "pass_through_position_m",
            "pass_through_orientation_rad",
        ):
            val = getattr(self, name)
            if (
                not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val <= 0.0
            ):
                raise ValueError(f"{name} must be positive and finite")
        for name in ("min_self_clearance_m", "min_env_clearance_m", "limit_rel_tol"):
            val = getattr(self, name)
            if not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} must be finite")

    def __post_init__(self) -> None:
        if any(
            getattr(self, name) is MISSING
            for name in (
                "joint_rad",
                "position_m",
                "orientation_rad",
                "stop_velocity_rad_s",
                "pass_through_joint_rad",
                "pass_through_position_m",
                "pass_through_orientation_rad",
                "min_self_clearance_m",
                "min_env_clearance_m",
                "limit_rel_tol",
            )
        ):
            return
        self._check_invariants()

    def validate(self) -> None:
        _configclass_validate(self)
        self._check_invariants()


@dataclass(frozen=True)
class PrimitiveObstacle:
    """Analytic scene obstacle in the robot policy reference frame.

    Dimensions:
      - ``box``: ``(size_x_m, size_y_m, size_z_m)`` full side lengths.
      - ``sphere``: ``(radius_m,)``.
      - ``cylinder``: ``(radius_m, height_m)`` aligned with local Z.
    """

    id: str
    kind: PrimitiveKind
    position_m: tuple[float, float, float]
    dimensions_m: tuple[float, ...]
    quaternion_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("Obstacle id must be non-empty")
        pos = _check_finite_tuple(self.position_m, "position_m", length=3)
        quat = _check_unit_quat(self.quaternion_xyzw, "quaternion_xyzw")
        expected = {"box": 3, "sphere": 1, "cylinder": 2}.get(self.kind)
        if expected is None:
            raise ValueError(f"Unsupported primitive kind {self.kind!r}")
        dims = _check_finite_tuple(
            self.dimensions_m, "dimensions_m", positive=True, length=expected
        )
        object.__setattr__(self, "position_m", (pos[0], pos[1], pos[2]))
        object.__setattr__(self, "quaternion_xyzw", quat)
        object.__setattr__(self, "dimensions_m", dims)


@dataclass(frozen=True)
class MeshObstacle:
    """Triangle-mesh obstacle in the robot policy reference frame."""

    id: str
    mesh_path: str
    position_m: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        if not self.id or not self.mesh_path:
            raise ValueError("MeshObstacle requires non-empty id and mesh_path")
        pos = _check_finite_tuple(self.position_m, "position_m", length=3)
        quat = _check_unit_quat(self.quaternion_xyzw, "quaternion_xyzw")
        sc = _check_finite_tuple(self.scale, "scale", positive=True, length=3)
        object.__setattr__(self, "position_m", (pos[0], pos[1], pos[2]))
        object.__setattr__(self, "quaternion_xyzw", quat)
        object.__setattr__(self, "scale", (sc[0], sc[1], sc[2]))


@dataclass(frozen=True)
class AttachedSphere:
    """Payload sphere rigidly attached to a serial-chain frame (or ``-1`` for TCP)."""

    frame_index: int
    center_local_m: tuple[float, float, float]
    radius_m: float

    def __post_init__(self) -> None:
        if self.frame_index < -1:
            raise ValueError("frame_index must be -1 (TCP) or >= 0")
        c = _check_finite_tuple(self.center_local_m, "center_local_m", length=3)
        if not math.isfinite(self.radius_m) or self.radius_m <= 0.0:
            raise ValueError("AttachedSphere radius_m must be positive and finite")
        object.__setattr__(self, "center_local_m", (c[0], c[1], c[2]))


@configclass
class SceneSpec:
    """Unified extrinsic obstacle & payload description (table + objects together)."""

    scene_id: str = MISSING  # type: ignore[assignment]
    primitives: tuple[PrimitiveObstacle, ...] = ()
    meshes: tuple[MeshObstacle, ...] = ()
    attached_spheres: tuple[AttachedSphere, ...] = ()
    esdf_path: str | None = None

    def _check_invariants(self) -> None:
        if not self.scene_id or not isinstance(self.scene_id, str):
            raise ValueError("scene_id must be non-empty")
        self.primitives = tuple(self.primitives)
        self.meshes = tuple(self.meshes)
        self.attached_spheres = tuple(self.attached_spheres)
        ids = [p.id for p in self.primitives] + [m.id for m in self.meshes]
        if len(ids) != len(set(ids)):
            raise ValueError("Scene obstacle IDs must be unique")

    def __post_init__(self) -> None:
        if self.scene_id is MISSING:
            return
        self._check_invariants()

    def validate(self) -> None:
        _configclass_validate(self)
        self._check_invariants()

    @property
    def has_obstacles(self) -> bool:
        return bool(self.primitives or self.meshes or self.esdf_path)


@dataclass(frozen=True)
class MotionCase:
    """One frozen, batched motion-generation problem independent of any simulator."""

    case_id: str
    robot_id: str
    track: str
    stratum: str
    seed: int
    batch_size: int
    num_goals: int
    start_qpos: torch.Tensor  # (B, D)
    start_qvel: torch.Tensor  # (B, D)
    goal_modalities: tuple[GoalModality, ...]  # len K
    goal_qpos: torch.Tensor  # (B, K, D)
    goal_position: torch.Tensor  # (B, K, 3)
    goal_quaternion: torch.Tensor  # (B, K, 4) xyzw
    goal_stop_required: tuple[bool, ...]  # len K
    reachable: torch.Tensor  # (B,) bool
    limits: MotionLimitSpec
    tolerances: ToleranceSpec = field(default_factory=ToleranceSpec)
    hold_duration_s: float = 0.0
    switch_step: int | None = None
    scene: SceneSpec | None = None

    def __post_init__(self) -> None:
        b, k, d = self.batch_size, self.num_goals, self.limits.dof
        if b < 1 or k < 1:
            raise ValueError("batch_size and num_goals must be >= 1")
        if self.start_qpos.shape != (b, d) or self.start_qvel.shape != (b, d):
            raise ValueError(f"start_qpos/start_qvel must have shape ({b}, {d})")
        if len(self.goal_modalities) != k or any(
            m not in VALID_MODALITIES for m in self.goal_modalities
        ):
            raise ValueError(f"goal_modalities must be {k} valid GoalModality entries")
        if self.goal_qpos.shape != (b, k, d):
            raise ValueError(f"goal_qpos must have shape ({b}, {k}, {d})")
        if self.goal_position.shape != (b, k, 3):
            raise ValueError(f"goal_position must have shape ({b}, {k}, 3)")
        if self.goal_quaternion.shape != (b, k, 4):
            raise ValueError(f"goal_quaternion must have shape ({b}, {k}, 4)")
        if len(self.goal_stop_required) != k:
            raise ValueError(f"goal_stop_required must have length {k}")
        if self.reachable.shape != (b,) or self.reachable.dtype != torch.bool:
            raise ValueError(f"reachable must be a boolean tensor of shape ({b},)")
        if self.hold_duration_s < 0.0 or not math.isfinite(self.hold_duration_s):
            raise ValueError("hold_duration_s must be finite and >= 0")
        if self.switch_step is not None and (self.switch_step < 1 or k < 2):
            raise ValueError("switch_step requires >= 1 and num_goals >= 2")

    @property
    def dof(self) -> int:
        return self.limits.dof

    def to(
        self,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> MotionCase:
        dev = torch.device(device)
        return replace(
            self,
            start_qpos=self.start_qpos.to(device=dev, dtype=dtype),
            start_qvel=self.start_qvel.to(device=dev, dtype=dtype),
            goal_qpos=self.goal_qpos.to(device=dev, dtype=dtype),
            goal_position=self.goal_position.to(device=dev, dtype=dtype),
            goal_quaternion=self.goal_quaternion.to(device=dev, dtype=dtype),
            reachable=self.reachable.to(device=dev),
        )


@dataclass(frozen=True)
class OfflinePlanOutput:
    """Timed joint trajectory batch returned by an ``OfflinePlanner``."""

    positions: torch.Tensor  # (B, T, D)
    time_deltas: torch.Tensor  # (B, T), column 0 == 0
    valid_steps: torch.Tensor  # (B,) int64 in [1, T]
    reported_success: torch.Tensor  # (B,) bool
    velocities: torch.Tensor | None = None  # (B, T, D)
    accelerations: torch.Tensor | None = None  # (B, T, D)
    plan_wall_time_ms: float = 0.0
    timing_is_solved: bool = True
    reported_unreachable: torch.Tensor | None = None  # (B,) bool


@dataclass(frozen=True)
class OnlineTarget:
    """Current active goal (and optional 1-step lookahead) presented to an ``OnlineController``."""

    modality_position_required: torch.Tensor  # (B,) bool
    modality_orientation_required: torch.Tensor  # (B,) bool
    modality_joint_required: torch.Tensor  # (B,) bool
    stop_required: torch.Tensor  # (B,) bool
    valid: torch.Tensor  # (B,) bool
    target_qpos: torch.Tensor  # (B, D)
    target_position: torch.Tensor  # (B, 3)
    target_quaternion: torch.Tensor  # (B, 4) xyzw
    next_valid: torch.Tensor | None = None  # (B,) bool
    next_modality_position_required: torch.Tensor | None = None  # (B,) bool
    next_modality_orientation_required: torch.Tensor | None = None  # (B,) bool
    next_modality_joint_required: torch.Tensor | None = None  # (B,) bool
    next_stop_required: torch.Tensor | None = None  # (B,) bool
    next_target_qpos: torch.Tensor | None = None  # (B, D)
    next_target_position: torch.Tensor | None = None  # (B, 3)
    next_target_quaternion: torch.Tensor | None = None  # (B, 4) xyzw


@dataclass(frozen=True)
class OnlineStepCommand:
    """Single control-period command returned by an ``OnlineController.step()``."""

    position: torch.Tensor  # (B, D) or (B, S, D)
    velocity: torch.Tensor  # (B, D) or (B, S, D)
    acceleration: torch.Tensor | None = None
    kinodynamically_feasible: torch.Tensor | None = None  # (B,) bool
    unreachable: torch.Tensor | None = None  # (B,) bool


@dataclass(frozen=True)
class OnlineRolloutTrace:
    """Closed-loop trajectory recorded by running an ``OnlineController``."""

    positions: torch.Tensor  # (B, T, D) including t=0
    velocities: torch.Tensor  # (B, T, D) including t=0
    time_deltas: torch.Tensor  # (B, T)
    valid_steps: torch.Tensor  # (B,) int64
    reported_success: torch.Tensor  # (B,) bool
    reported_unreachable: torch.Tensor  # (B,) bool
    first_completion_step: torch.Tensor  # (B,) int64, -1 if never completed
    step_latencies_ms: tuple[float, ...]
    switch_sample_index: int | None = None


@dataclass(frozen=True)
class CaseOutcome:
    """Flat, JSON-serializable evaluation record for one environment row."""

    case_id: str
    row_index: int
    robot_id: str
    track: str
    stratum: str
    mode: ExecutionMode
    method_id: str
    num_goals: int
    limit_scale: str
    reachable_target: bool
    success: bool
    failure_reason: str | None
    reported_success: bool
    goals_reached: bool
    completed_goal_ratio: float
    terminal_held: bool
    final_pos_err_mm: float | None
    final_rot_err_deg: float | None
    final_joint_err_rad: float | None
    max_waypoint_pos_err_mm: float | None
    max_waypoint_rot_err_deg: float | None
    final_speed_rad_s: float
    hold_checked: bool
    hold_stable: bool | None
    hold_max_speed_rad_s: float | None
    hold_max_pos_drift_mm: float | None
    tcp_excursion_mm: float
    joint_bounds_satisfied: bool
    velocity_satisfied: bool | None
    acceleration_satisfied: bool | None
    limits_satisfied: bool | None
    max_vel_ratio: float | None
    max_acc_ratio: float | None
    jerk_rms_rad_s3: float | None
    self_collision_free: bool
    min_self_clearance_mm: float
    env_collision_free: bool
    min_env_clearance_mm: float | None
    trajectory_duration_s: float | None
    path_length_rad: float
    num_steps: int
    plan_latency_ms: float | None = None
    step_p50_ms: float | None = None
    step_p99_ms: float | None = None
    timing_is_solved: bool = True
    reported_unreachable: bool = False
    env_collision_checked: bool = False
    # Peak absolute target errors, distinct from drift relative to the hold start.
    hold_duration_covered: bool = False
    hold_max_pos_err_mm: float | None = None
    hold_max_rot_err_deg: float | None = None
    hold_max_joint_err_rad: float | None = None

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        for k, v in list(raw.items()):
            if isinstance(v, float) and not math.isfinite(v):
                raw[k] = None
        return raw


@dataclass(frozen=True)
class MethodSummary:
    """Aggregated summary metrics for one ``(suite, method_id, mode)`` slice."""

    suite_name: str
    robot_id: str
    method_id: str
    mode: ExecutionMode
    role: AlgorithmRole
    available: bool
    unavailable_reason: str | None
    num_rows: int
    success_rate: float
    reachable_goal_rate: float
    limits_satisfied_rate: float | None
    self_collision_free_rate: float
    env_collision_free_rate: float | None
    hold_stable_rate: float | None
    unreachable_rejection_rate: float | None
    mean_final_pos_err_mm: float | None
    mean_final_rot_err_deg: float | None
    mean_duration_s: float | None
    mean_path_length_rad: float | None
    min_self_clearance_mm: float | None
    min_env_clearance_mm: float | None
    mean_plan_latency_ms: float | None
    mean_step_p50_ms: float | None
    mean_step_p99_ms: float | None
    by_track: dict[str, dict[str, Any]] = field(default_factory=dict)
    by_limit_scale: dict[str, dict[str, Any]] = field(default_factory=dict)
    evaluated_cases_sha256: str | None = None
    corpus_sha256: str | None = None
    execution_protocol_sha256: str | None = None
    execution_protocol: dict[str, Any] | None = None
    params: dict[str, Any] = field(default_factory=dict)
    env_checked_rows: int = 0
    median_final_pos_err_mm: float | None = None
    p95_final_pos_err_mm: float | None = None
    median_final_rot_err_deg: float | None = None
    p95_final_rot_err_deg: float | None = None
    tier_10mm_rate: float | None = None
    tier_5mm_rate: float | None = None
    tier_2mm_rate: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", json_safe_value(dict(self.params)))
        if self.execution_protocol is not None:
            object.__setattr__(
                self,
                "execution_protocol",
                json_safe_value(dict(self.execution_protocol)),
            )

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["params"] = json_safe_value(raw.get("params", {}))
        if raw.get("execution_protocol") is not None:
            raw["execution_protocol"] = json_safe_value(raw["execution_protocol"])
        return raw


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete execution result for one or more suites."""

    schema_version: int
    suite_names: tuple[str, ...]
    device: str
    corpus_digests: dict[str, str]
    summaries: tuple[MethodSummary, ...]
    outcomes: tuple[CaseOutcome, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "suite_names": list(self.suite_names),
            "device": self.device,
            "corpus_digests": dict(self.corpus_digests),
            "summaries": [s.to_dict() for s in self.summaries],
            "total_outcomes": len(self.outcomes),
        }
