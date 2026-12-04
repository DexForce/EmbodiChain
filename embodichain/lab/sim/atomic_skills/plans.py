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

"""Side-effect-free plans produced by atomic skills."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field, fields, is_dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import torch

from embodichain.lab.sim.motion.planners.utils import (
    RejectedMotionCandidate,
    normalize_success_mask,
)

from .continuation import PlanContinuation
from .effects import StateDelta
from .policies import RecoveryPolicy
from .runtime_commands import TimedCommandSequence
from .state import PlanningContext
from .tracking import (
    FeedbackTerminalAcceptance,
    TimedTrackingSequence,
    TrackingPolicy,
)


def _validate_optional_trajectory_field(
    value: torch.Tensor | None,
    positions: torch.Tensor,
    name: str,
) -> None:
    """Validate an optional velocity or acceleration tensor."""
    if value is None:
        return
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor or None.")
    if value.shape != positions.shape:
        raise ValueError(f"{name} must match positions shape.")
    if value.device != positions.device:
        raise ValueError(f"{name} must share the positions device.")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values.")


@dataclass(frozen=True, slots=True, eq=False)
class TimedTrajectory:
    """Full-robot joint trajectory with per-environment timing metadata."""

    positions: torch.Tensor
    velocities: torch.Tensor | None
    accelerations: torch.Tensor | None
    dt: torch.Tensor
    """Per-waypoint arrival intervals; the first sample normally has zero dt."""
    env_ids: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.positions, torch.Tensor):
            raise TypeError("positions must be a torch.Tensor.")
        if self.positions.dim() != 3:
            raise ValueError("positions must have shape (batch, waypoint, robot_dof).")
        if self.positions.shape[0] == 0 or self.positions.shape[2] == 0:
            raise ValueError(
                "positions batch and robot_dof dimensions must be non-zero."
            )
        if not torch.isfinite(self.positions).all():
            raise ValueError("positions must contain only finite values.")
        _validate_optional_trajectory_field(
            self.velocities, self.positions, "velocities"
        )
        _validate_optional_trajectory_field(
            self.accelerations, self.positions, "accelerations"
        )
        batch_size, waypoint_count, _ = self.positions.shape
        if not isinstance(self.dt, torch.Tensor) or self.dt.shape != (
            batch_size,
            waypoint_count,
        ):
            raise ValueError(f"dt must have shape ({batch_size}, {waypoint_count}).")
        if self.dt.device != self.positions.device:
            raise ValueError("dt must share the positions device.")
        if not torch.isfinite(self.dt).all() or (self.dt < 0).any():
            raise ValueError("dt must contain finite non-negative values.")
        if not isinstance(self.env_ids, torch.Tensor):
            raise TypeError("env_ids must be a torch.Tensor.")
        if self.env_ids.dtype != torch.long or self.env_ids.shape != (batch_size,):
            raise ValueError(f"env_ids must be int64 with shape ({batch_size},).")
        if self.env_ids.device != self.positions.device:
            raise ValueError("env_ids must share the positions device.")
        if torch.unique(self.env_ids).numel() != batch_size:
            raise ValueError("env_ids must contain unique values.")
        object.__setattr__(self, "positions", self.positions.detach().clone())
        object.__setattr__(
            self,
            "velocities",
            None if self.velocities is None else self.velocities.detach().clone(),
        )
        object.__setattr__(
            self,
            "accelerations",
            (
                None
                if self.accelerations is None
                else self.accelerations.detach().clone()
            ),
        )
        object.__setattr__(self, "dt", self.dt.detach().clone())
        object.__setattr__(self, "env_ids", self.env_ids.detach().clone())

    @property
    def batch_size(self) -> int:
        """Number of environment rows."""
        return int(self.positions.shape[0])

    @property
    def waypoint_count(self) -> int:
        """Number of trajectory samples."""
        return int(self.positions.shape[1])

    @property
    def robot_dof(self) -> int:
        """Number of full-robot command columns."""
        return int(self.positions.shape[2])

    @property
    def duration(self) -> torch.Tensor:
        """Per-environment trajectory duration derived from waypoint intervals."""
        return self.dt.sum(dim=1)

    def snapshot(self) -> TimedTrajectory:
        """Return an independently owned copy of this trajectory.

        Returns:
            A trajectory whose tensor storage can be mutated without changing
            the source trajectory.
        """
        return TimedTrajectory(
            positions=self.positions.clone(),
            velocities=(None if self.velocities is None else self.velocities.clone()),
            accelerations=(
                None if self.accelerations is None else self.accelerations.clone()
            ),
            dt=self.dt.clone(),
            env_ids=self.env_ids.clone(),
        )

    @classmethod
    def from_positions(
        cls,
        positions: torch.Tensor,
        *,
        env_ids: torch.Tensor,
        dt: torch.Tensor,
        velocities: torch.Tensor | None = None,
        accelerations: torch.Tensor | None = None,
    ) -> TimedTrajectory:
        """Build a trajectory from positions and explicit per-sample timing.

        Args:
            positions: Full-robot positions, shape ``(B, N, D)``.
            env_ids: Environment identifiers, shape ``(B,)``.
            dt: Per-sample arrival intervals, shape ``(B, N)``.
            velocities: Optional joint velocities.
            accelerations: Optional joint accelerations.

        Returns:
            Validated timed trajectory.
        """
        if not isinstance(positions, torch.Tensor) or positions.dim() != 3:
            raise ValueError("positions must have shape (B, N, D).")
        if not isinstance(dt, torch.Tensor):
            raise TypeError("dt must be a torch.Tensor.")
        return cls(
            positions=positions,
            velocities=velocities,
            accelerations=accelerations,
            dt=dt.to(device=positions.device, dtype=torch.float32),
            env_ids=env_ids,
        )

    @classmethod
    def from_uniform_step(
        cls,
        positions: torch.Tensor,
        *,
        env_ids: torch.Tensor,
        step_dt: float,
        velocities: torch.Tensor | None = None,
        accelerations: torch.Tensor | None = None,
    ) -> TimedTrajectory:
        """Build an explicitly uniform-time trajectory.

        The first waypoint has zero arrival time; every following waypoint uses
        ``step_dt``. This factory is intended for interpolation algorithms whose
        cadence is selected by the caller, not for repairing untimed plans.

        Args:
            positions: Full-robot positions, shape ``(B, N, D)``.
            env_ids: Environment identifiers, shape ``(B,)``.
            step_dt: Explicit interval between consecutive waypoints.
            velocities: Optional joint velocities.
            accelerations: Optional joint accelerations.

        Returns:
            Validated uniformly timed trajectory.
        """
        if isinstance(step_dt, bool) or not isinstance(step_dt, (int, float)):
            raise TypeError("step_dt must be a real number.")
        if not math.isfinite(step_dt) or step_dt <= 0.0:
            raise ValueError("step_dt must be finite and greater than zero.")
        if not isinstance(positions, torch.Tensor) or positions.dim() != 3:
            raise ValueError("positions must have shape (B, N, D).")
        batch_size, waypoint_count, _ = positions.shape
        dt = torch.zeros(
            (batch_size, waypoint_count),
            dtype=torch.float32,
            device=positions.device,
        )
        if waypoint_count > 1:
            dt[:, 1:] = float(step_dt)
        return cls.from_positions(
            positions,
            env_ids=env_ids,
            dt=dt,
            velocities=velocities,
            accelerations=accelerations,
        )

    @classmethod
    def empty(
        cls,
        *,
        batch_size: int,
        robot_dof: int,
        device: torch.device | str,
        env_ids: torch.Tensor,
    ) -> TimedTrajectory:
        """Create an empty trajectory with explicit batch and DoF dimensions."""
        resolved = torch.device(device)
        return cls(
            positions=torch.empty(
                (batch_size, 0, robot_dof), dtype=torch.float32, device=resolved
            ),
            velocities=None,
            accelerations=None,
            dt=torch.empty((batch_size, 0), dtype=torch.float32, device=resolved),
            env_ids=env_ids,
        )

    def hold_rows(
        self,
        active_mask: torch.Tensor,
        hold_qpos: torch.Tensor,
    ) -> TimedTrajectory:
        """Replace inactive rows with a fixed hold command.

        Args:
            active_mask: Rows allowed to execute this trajectory.
            hold_qpos: Hold positions, shape ``(B, D)``.

        Returns:
            New trajectory with inactive rows frozen and derivatives zeroed.
        """
        if active_mask.dtype != torch.bool or active_mask.shape != (self.batch_size,):
            raise ValueError("active_mask must be bool with shape (batch_size,).")
        if hold_qpos.shape != (self.batch_size, self.robot_dof):
            raise ValueError("hold_qpos must have shape (batch_size, robot_dof).")
        active_mask = active_mask.to(self.positions.device)
        held = (
            hold_qpos.to(
                device=self.positions.device,
                dtype=self.positions.dtype,
            )
            .unsqueeze(1)
            .expand_as(self.positions)
        )
        positions = torch.where(active_mask[:, None, None], self.positions, held)

        def mask_derivative(value: torch.Tensor | None) -> torch.Tensor | None:
            if value is None:
                return None
            return torch.where(
                active_mask[:, None, None], value, torch.zeros_like(value)
            )

        return TimedTrajectory(
            positions=positions,
            velocities=mask_derivative(self.velocities),
            accelerations=mask_derivative(self.accelerations),
            dt=self.dt,
            env_ids=self.env_ids,
        )

    @classmethod
    def concatenate(
        cls,
        trajectories: Sequence[TimedTrajectory],
        *,
        empty_like: PlanningContext | None = None,
    ) -> TimedTrajectory:
        """Concatenate trajectories along their waypoint dimension.

        Args:
            trajectories: Compatible trajectories in execution order.
            empty_like: Context used only when ``trajectories`` is empty.

        Returns:
            Concatenated full-robot trajectory.
        """
        if not trajectories:
            if empty_like is None:
                raise ValueError("empty_like is required for an empty concatenation.")
            return cls.empty(
                batch_size=empty_like.batch_size,
                robot_dof=empty_like.robot.robot_dof,
                device=empty_like.robot.qpos.device,
                env_ids=empty_like.env_ids,
            )
        first = trajectories[0]
        for trajectory in trajectories[1:]:
            if trajectory.batch_size != first.batch_size:
                raise ValueError("All trajectories must share a batch size.")
            if trajectory.robot_dof != first.robot_dof:
                raise ValueError("All trajectories must share robot_dof.")
            if not torch.equal(trajectory.env_ids, first.env_ids):
                raise ValueError("All trajectories must share env_ids.")
            if trajectory.positions.device != first.positions.device:
                raise ValueError("All trajectories must share a device.")

        def concatenate_optional(name: str) -> torch.Tensor | None:
            values = [getattr(item, name) for item in trajectories]
            if any(value is None for value in values):
                return None
            return torch.cat(values, dim=1)  # type: ignore[arg-type]

        dt = torch.cat([item.dt for item in trajectories], dim=1)
        return cls(
            positions=torch.cat([item.positions for item in trajectories], dim=1),
            velocities=concatenate_optional("velocities"),
            accelerations=concatenate_optional("accelerations"),
            dt=dt,
            env_ids=first.env_ids,
        )


@dataclass(frozen=True, slots=True)
class PlanningFailure:
    """Stable planning-failure classification used by recovery policy.

    Args:
        code: Exact machine-readable failure code.
        retryable: Whether action-level recovery may replan failed rows.
    """

    code: str
    retryable: bool = True

    def __post_init__(self) -> None:
        if (
            type(self.code) is not str
            or not self.code
            or self.code != self.code.strip()
        ):
            raise ValueError(
                "PlanningFailure.code must be a non-empty string without outer "
                "whitespace."
            )
        if type(self.retryable) is not bool:
            raise TypeError("PlanningFailure.retryable must be a bool.")


@dataclass(frozen=True, slots=True)
class PlannerDiagnostics:
    """Planner metadata retained for debugging and recovery decisions."""

    backend: str
    messages: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    failure: PlanningFailure | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str) or not self.backend:
            raise ValueError("PlannerDiagnostics.backend must be non-empty.")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("PlannerDiagnostics.metadata must be a mapping.")
        messages = tuple(self.messages)
        if not all(type(message) is str for message in messages):
            raise TypeError("PlannerDiagnostics.messages must contain strings.")
        if self.failure is not None and type(self.failure) is not PlanningFailure:
            raise TypeError(
                "PlannerDiagnostics.failure must be PlanningFailure or None."
            )
        object.__setattr__(self, "messages", messages)
        object.__setattr__(
            self,
            "metadata",
            MappingProxyType(deepcopy(dict(self.metadata))),
        )
        if self.failure is not None:
            object.__setattr__(
                self,
                "failure",
                PlanningFailure(self.failure.code, self.failure.retryable),
            )


@dataclass(frozen=True, slots=True, eq=False)
class PlanQualification:
    """Read-only final-plan qualification that may only reject planning rows.

    Args:
        valid_mask: Boolean ``(B,)`` mask on the plan device. The engine intersects
            it with existing success; a true value cannot revive a failed row.
        diagnostics: Optional qualification diagnostics. They never replace the
            plan's trajectory, timing, goals, commands or symbolic effects.
    """

    valid_mask: torch.Tensor
    diagnostics: PlannerDiagnostics | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.valid_mask, torch.Tensor)
            or self.valid_mask.dtype != torch.bool
            or self.valid_mask.ndim != 1
        ):
            raise ValueError("Qualification valid_mask must be a boolean (B,) tensor.")
        if self.diagnostics is not None and not isinstance(
            self.diagnostics, PlannerDiagnostics
        ):
            raise TypeError("Qualification diagnostics must be PlannerDiagnostics.")
        object.__setattr__(self, "valid_mask", self.valid_mask.detach().clone())


@dataclass(frozen=True, slots=True)
class EffectVerificationRequirement:
    """Explicit physical-effect verification independent of symbolic state.

    Presence of this value on an :class:`SkillPlan` forces a terminal effect
    boundary even when the plan declares no :class:`StateDelta`. The open
    ``kind`` identifier lets an external runtime select an appropriate
    verifier without placing backend-specific callbacks in the core plan.

    Args:
        kind: Stable, non-empty discriminator for the physical effect.
    """

    kind: str

    def __post_init__(self) -> None:
        if (
            type(self.kind) is not str
            or not self.kind
            or self.kind != self.kind.strip()
        ):
            raise ValueError(
                "kind must be a non-empty string without outer whitespace."
            )

    def snapshot(self) -> EffectVerificationRequirement:
        """Return an independently owned requirement value."""
        return EffectVerificationRequirement(kind=self.kind)


@dataclass(frozen=True, slots=True)
class TrajectorySegment:
    """Named half-open waypoint range inside an action trajectory.

    Segments describe semantic structure for inspection, visualization, and
    execution tracing. They do not create independent planning or recovery
    boundaries; recovery continues to operate on the enclosing action plan.
    """

    name: str
    start: int
    stop: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("TrajectorySegment.name must be non-empty.")
        if isinstance(self.start, bool) or not isinstance(self.start, int):
            raise TypeError("TrajectorySegment.start must be an integer.")
        if isinstance(self.stop, bool) or not isinstance(self.stop, int):
            raise TypeError("TrajectorySegment.stop must be an integer.")
        if self.start < 0:
            raise ValueError("TrajectorySegment.start must be non-negative.")
        if self.stop <= self.start:
            raise ValueError("TrajectorySegment.stop must be greater than start.")

    @property
    def waypoint_count(self) -> int:
        """Number of waypoints in this segment."""
        return self.stop - self.start

    def contains(self, waypoint_index: int) -> bool:
        """Return whether ``waypoint_index`` belongs to this segment."""
        return self.start <= waypoint_index < self.stop


def _require_immutable_recovery_value(value: object) -> None:
    """Reject live objects and mutable containers in a planning proposal."""
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is tuple:
        for item in value:
            _require_immutable_recovery_value(item)
        return
    if is_dataclass(value) and not isinstance(value, type):
        if not value.__dataclass_params__.frozen:
            raise TypeError("Planning recovery outcomes require immutable values.")
        for item in fields(value):
            _require_immutable_recovery_value(getattr(value, item.name))
        return
    raise TypeError("Planning recovery outcomes require immutable finite data values.")


@dataclass(frozen=True, slots=True)
class PlanningRecoveryOutcome:
    """Immutable logical-planning proposal, never physical-effect evidence.

    Args:
        skill_id: Exact skill producing this proposal.
        invocation_id: Exact invocation whose planning attempt produced it.
        invocation_revision: Revision of that invocation.
        plan_id: Fresh opaque identity for this particular planning attempt.

    Host integrations explicitly commit supported outcomes after a real planning
    attempt, including a failed plan when its skill contract requires that.
    Inspecting or snapshotting a plan never commits the proposal. Concrete
    outcomes own their operation/episode/environment scope and compare-and-set
    cursor version; no live cursor or callback belongs in this value.
    """

    skill_id: str
    invocation_id: str
    invocation_revision: int
    plan_id: str

    def __post_init__(self) -> None:
        for name in ("skill_id", "invocation_id", "plan_id"):
            value = getattr(self, name)
            if type(value) is not str or not value or value != value.strip():
                raise ValueError(f"{name} must be an exact non-empty identifier.")
        if type(self.invocation_revision) is not int or self.invocation_revision < 0:
            raise ValueError("invocation_revision must be a non-negative integer.")
        _require_immutable_recovery_value(self)

    def snapshot(self) -> PlanningRecoveryOutcome:
        """Return an independently owned proposal without committing it.

        Returns:
            Detached immutable proposal retaining its exact invocation identity.
        """
        return deepcopy(self)


@dataclass(frozen=True, slots=True, eq=False)
class SkillPlan:
    """Scene-bound planning result for one grounded atomic skill invocation.

    An action owns one timed command sequence and one recovery boundary. Named
    :class:`TrajectorySegment` values describe semantic structure within that
    sequence without implying independent planning or recovery boundaries.

    Attributes:
        expected_effects: Terminal symbolic state changes committed only after
            physical-effect verification succeeds.
        effect_candidates: Nonterminal attachment baselines available to phase
            gates and in-flight guards without being committed to task state.
        scene_dependency_monitor_until: Optional exclusive waypoint-index upper
            bounds for individual ``scene_dependencies``. An entity is monitored
            while the current waypoint index is smaller than its bound; ``0``
            disables monitoring immediately, while an omitted entity remains
            monitored for the action's full execution. Once the bound is reached,
            all pose changes for that entity are ignored, regardless of whether
            they were caused by the action or by an external disturbance.
        scene_dependency_end_segment: Optional last segment during which scene
            motion may invalidate and replan the action for every dependency.
    """

    skill_id: str
    plan_success: torch.Tensor
    commands: TimedCommandSequence
    recovery_policy: RecoveryPolicy
    tracking_policy: TrackingPolicy
    planned_scene_version: int
    planned_collision_world_revision: tuple[int, ...]
    diagnostics: PlannerDiagnostics
    tracking: TimedTrackingSequence | None = None
    joint_trajectory: TimedTrajectory | None = None
    segments: tuple[TrajectorySegment, ...] = ()
    scene_dependencies: tuple[str, ...] = ()
    scene_dependency_monitor_until: Mapping[str, int] = field(default_factory=dict)
    scene_dependency_end_segment: str | None = None
    collision_world_sensitive: bool = False
    collision_ignored_entities: tuple[str, ...] = field(default=(), kw_only=True)
    """Collision entities this plan left out; their motion does not invalidate it."""
    replannable: bool = True
    expected_effects: StateDelta = field(default_factory=StateDelta)
    effect_candidates: StateDelta = field(default_factory=StateDelta)
    effect_verification: EffectVerificationRequirement | None = None
    invocation_id: str | None = None
    invocation_revision: int = 0
    rejected_candidate: RejectedMotionCandidate | None = field(
        default=None, kw_only=True
    )
    """Owned original full-robot samples for rows rejected from this exact plan.

    The batch, device, full robot columns and time grid match joint_trajectory.
    Rejected rows cannot become successful; this value records planned evidence
    and is never an executable replacement or physical-effect certificate.
    """
    planning_recovery_outcome: PlanningRecoveryOutcome | None = field(
        default=None, kw_only=True
    )
    """Optional typed proposal for explicit host-owned planning-state commit.

    A failed plan may still carry a logical selection outcome. Preview callers
    discard it or commit only to an independently owned preview cursor.
    """

    continuation: PlanContinuation | None = field(default=None, kw_only=True)
    """Next observed chunk in the same invocation and recovery scope."""

    def __post_init__(self) -> None:
        if self.continuation is not None:
            cursor = self.continuation
            if not isinstance(cursor, PlanContinuation):
                raise TypeError("continuation must implement PlanContinuation.")
            if (
                type(cursor.position) is not int
                or type(cursor.limit) is not int
                or not 0 < cursor.position <= cursor.limit <= 256
            ):
                raise ValueError("Continuation progress must be positive and bounded.")
            if not cursor.phase_name or not isinstance(cursor.phase_name, str):
                raise ValueError("Continuation phases require audit names.")
            if (
                not self.expected_effects.is_empty
                or self.effect_verification is not None
            ):
                raise ValueError("Intermediate chunks cannot commit terminal effects.")
            object.__setattr__(self, "continuation", cursor.snapshot())
        if not isinstance(self.skill_id, str) or not self.skill_id:
            raise ValueError("SkillPlan.skill_id must be non-empty.")
        outcome = self.planning_recovery_outcome
        if outcome is not None:
            if not isinstance(outcome, PlanningRecoveryOutcome):
                raise TypeError("planning_recovery_outcome must be typed or None.")
            if not isinstance(self.recovery_policy, RecoveryPolicy):
                raise TypeError("recovery_policy must be a RecoveryPolicy.")
            self.recovery_policy.validate_skill(self.skill_id)
            if (
                outcome.skill_id != self.skill_id
                or outcome.invocation_id != self.invocation_id
                or outcome.invocation_revision != self.invocation_revision
            ):
                raise ValueError(
                    "Planning recovery outcome does not identify this plan."
                )
            if self.recovery_policy.planning_recovery is None:
                raise ValueError("Planning recovery outcome requires a selected rule.")
            object.__setattr__(self, "planning_recovery_outcome", outcome.snapshot())
        if (
            not isinstance(self.invocation_revision, int)
            or self.invocation_revision < 0
        ):
            raise ValueError("invocation_revision must be a non-negative integer.")
        if not isinstance(self.plan_success, torch.Tensor):
            raise TypeError("plan_success must be a torch.Tensor.")
        if self.plan_success.dtype != torch.bool or self.plan_success.dim() != 1:
            raise ValueError("plan_success must be a 1D bool tensor.")
        if not isinstance(self.commands, TimedCommandSequence):
            raise TypeError("commands must be a TimedCommandSequence.")
        if self.commands.batch_size != self.plan_success.shape[0]:
            raise ValueError("plan_success batch must match the command sequence.")
        if self.commands.device != self.plan_success.device:
            raise ValueError("plan_success and commands must share a device.")
        if not isinstance(self.tracking_policy, TrackingPolicy):
            raise TypeError("tracking_policy must be a TrackingPolicy.")
        expected_target_types: dict[tuple[str, str], type[object]] | None = None
        expected_target_fingerprints: dict[tuple[str, str], object] | None = None
        for frame_index, frame in enumerate(self.commands.frames):
            target_types = {
                command.destination_key: type(command.target)
                for command in frame.commands
            }
            target_fingerprints = {
                command.destination_key: command.target.address_fingerprint
                for command in frame.commands
            }
            if expected_target_types is None:
                expected_target_types = target_types
                expected_target_fingerprints = target_fingerprints
                continue
            if target_types.keys() != expected_target_types.keys():
                raise ValueError(
                    "SkillPlan command frames must preserve the same destination "
                    f"set; frame {frame_index} differs from frame 0."
                )
            mismatched_types = sorted(
                destination
                for destination, target_type in target_types.items()
                if target_type is not expected_target_types[destination]
            )
            if mismatched_types:
                raise ValueError(
                    "SkillPlan command frames must preserve the exact target type "
                    f"for each destination; frame {frame_index} differs at "
                    f"{mismatched_types}."
                )
            assert expected_target_fingerprints is not None
            mismatched_fingerprints = sorted(
                destination
                for destination, fingerprint in target_fingerprints.items()
                if fingerprint != expected_target_fingerprints[destination]
            )
            if mismatched_fingerprints:
                raise ValueError(
                    "SkillPlan command frames must preserve the target address "
                    f"fingerprint for each destination; frame {frame_index} "
                    f"differs at {mismatched_fingerprints}."
                )
        if self.joint_trajectory is not None:
            if not isinstance(self.joint_trajectory, TimedTrajectory):
                raise TypeError("joint_trajectory must be a TimedTrajectory or None.")
            if self.joint_trajectory.batch_size != self.commands.batch_size:
                raise ValueError(
                    "joint_trajectory batch must match the command sequence."
                )
            if self.joint_trajectory.waypoint_count != self.commands.frame_count:
                raise ValueError(
                    "joint_trajectory waypoints must match command sequence frames."
                )
            if not torch.equal(self.joint_trajectory.env_ids, self.commands.env_ids):
                raise ValueError(
                    "joint_trajectory env_ids must match the command sequence."
                )
            if self.joint_trajectory.positions.device != self.commands.device:
                raise ValueError("joint_trajectory and commands must share a device.")
        rejected = self.rejected_candidate
        if rejected is not None:
            trajectory = self.joint_trajectory
            if not isinstance(rejected, RejectedMotionCandidate):
                raise TypeError(
                    "rejected_candidate must be RejectedMotionCandidate or None."
                )
            if (
                trajectory is None
                or rejected.positions.shape != trajectory.positions.shape
                or rejected.positions.dtype != trajectory.positions.dtype
                or rejected.positions.device != trajectory.positions.device
                or rejected.dt.dtype != trajectory.dt.dtype
                or not torch.equal(rejected.dt, trajectory.dt)
            ):
                raise ValueError(
                    "Rejected full-robot candidate must match this plan's batch, device, DOF and time grid."
                )
            if (rejected.env_mask & self.plan_success).any():
                raise ValueError(
                    "A rejected candidate row cannot be a successful plan row."
                )
            if any(
                (rejected.env_mask & frame.active_mask).any()
                for frame in self.commands.frames
            ):
                raise ValueError(
                    "Rejected candidate rows cannot contain active commands."
                )
            object.__setattr__(
                self,
                "rejected_candidate",
                RejectedMotionCandidate(
                    rejected.positions, rejected.dt, rejected.env_mask
                ),
            )
        required_channels = {
            metric.channel_id
            for metric in (
                ()
                if self.tracking_policy.in_flight is None
                else self.tracking_policy.in_flight.metrics
            )
        }
        if isinstance(
            self.tracking_policy.terminal,
            FeedbackTerminalAcceptance,
        ):
            required_channels.update(
                metric.channel_id for metric in self.tracking_policy.terminal.metrics
            )
        if self.tracking is None:
            if required_channels:
                raise ValueError(
                    "Feedback tracking policies require an owned tracking sequence."
                )
        else:
            if not isinstance(self.tracking, TimedTrackingSequence):
                raise TypeError("tracking must be a TimedTrackingSequence or None.")
            if self.tracking.batch_size != self.commands.batch_size:
                raise ValueError("tracking batch must match the command sequence.")
            if self.tracking.frame_count != self.commands.frame_count:
                raise ValueError("tracking frames must match command sequence frames.")
            if not torch.equal(self.tracking.env_ids, self.commands.env_ids):
                raise ValueError("tracking env_ids must match the command sequence.")
            if self.tracking.device != self.commands.device:
                raise ValueError("tracking and commands must share a device.")
            if not required_channels:
                raise ValueError(
                    "A tracking sequence requires an in-flight or terminal "
                    "feedback metric."
                )
            if bool(self.plan_success.any().item()) and not self.tracking.frames:
                raise ValueError(
                    "Feedback tracking requires command frames when any "
                    "environment planned successfully."
                )
            expected_setpoint_keys: set[tuple[str, str, str]] | None = None
            expected_setpoint_routes: (
                dict[
                    tuple[str, str, str],
                    tuple[object, str, str],
                ]
                | None
            ) = None
            for frame_index, frame in enumerate(self.tracking.frames):
                frame_keys = {setpoint.key for setpoint in frame.setpoints}
                frame_routes = {
                    setpoint.key: (
                        setpoint.binding.source.source_fingerprint,
                        setpoint.binding.projector.projector_id,
                        setpoint.binding.projector.revision,
                    )
                    for setpoint in frame.setpoints
                }
                frame_channels = {
                    setpoint.binding.channel_id for setpoint in frame.setpoints
                }
                if frame_channels != required_channels:
                    raise ValueError(
                        "Every tracking frame must cover exactly the configured "
                        f"feedback channels; frame {frame_index} has "
                        f"{sorted(frame_channels)}, expected "
                        f"{sorted(required_channels)}."
                    )
                if expected_setpoint_keys is None:
                    expected_setpoint_keys = frame_keys
                    expected_setpoint_routes = frame_routes
                elif frame_keys != expected_setpoint_keys:
                    raise ValueError(
                        "Tracking frames must preserve the same endpoint/channel "
                        f"set; frame {frame_index} differs from frame 0."
                    )
                elif frame_routes != expected_setpoint_routes:
                    raise ValueError(
                        "Tracking frames must preserve each endpoint/channel "
                        "source fingerprint and projector route; "
                        f"frame {frame_index} differs from frame 0."
                    )
        if not isinstance(self.recovery_policy, RecoveryPolicy):
            raise TypeError("recovery_policy must be a RecoveryPolicy.")
        if self.planned_scene_version < 0:
            raise ValueError("planned_scene_version must be non-negative.")
        revisions = tuple(self.planned_collision_world_revision)
        if len(revisions) != self.commands.batch_size:
            raise ValueError(
                "planned_collision_world_revision must contain one value per "
                "command-sequence environment."
            )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in revisions
        ):
            raise ValueError(
                "planned_collision_world_revision must contain non-negative "
                "integers."
            )
        if not isinstance(self.diagnostics, PlannerDiagnostics):
            raise TypeError("diagnostics must be PlannerDiagnostics.")
        planning_failed = bool((~self.plan_success).any().item())
        diagnostics = self.diagnostics
        if planning_failed and diagnostics.failure is None:
            raise ValueError(
                "PlannerDiagnostics.failure is required when any planning row "
                "failed."
            )
        elif not planning_failed and diagnostics.failure is not None:
            raise ValueError(
                "PlannerDiagnostics.failure requires at least one failed planning "
                "row."
            )
        dependencies = tuple(self.scene_dependencies)
        if len(set(dependencies)) != len(dependencies) or not all(
            isinstance(entity_id, str) and entity_id for entity_id in dependencies
        ):
            raise ValueError(
                "scene_dependencies must contain unique non-empty entity ids."
            )
        waypoint_count = self.commands.frame_count
        monitor_until = dict(self.scene_dependency_monitor_until)
        if not set(monitor_until).issubset(dependencies):
            raise ValueError(
                "scene_dependency_monitor_until keys must be scene dependencies."
            )
        for entity_id, waypoint_index in monitor_until.items():
            if (
                type(entity_id) is not str
                or not entity_id
                or type(waypoint_index) is not int
                or not 0 <= waypoint_index <= waypoint_count
            ):
                raise ValueError(
                    "scene_dependency_monitor_until must map non-empty entity IDs "
                    "to waypoint indices within the command sequence."
                )
        if not isinstance(self.collision_world_sensitive, bool):
            raise TypeError("collision_world_sensitive must be a bool.")
        if not isinstance(self.replannable, bool):
            raise TypeError("replannable must be a bool.")
        if not isinstance(self.expected_effects, StateDelta):
            raise TypeError("expected_effects must be a StateDelta.")
        if not isinstance(self.effect_candidates, StateDelta):
            raise TypeError("effect_candidates must be a StateDelta.")
        if (
            self.effect_candidates.coordinated_held_object_updates
            or self.effect_candidates.articulation_joint_updates
            or any(
                candidate is None
                for candidate in self.effect_candidates.held_object_updates.values()
            )
        ):
            raise ValueError(
                "effect_candidates may contain only attached held-object states."
            )
        if (
            self.effect_verification is not None
            and type(self.effect_verification) is not EffectVerificationRequirement
        ):
            raise TypeError(
                "effect_verification must be exactly "
                "EffectVerificationRequirement or None."
            )
        segments = tuple(self.segments)
        if not all(isinstance(segment, TrajectorySegment) for segment in segments):
            raise TypeError("segments must contain only TrajectorySegment values.")
        if not segments and waypoint_count > 0:
            segments = (TrajectorySegment(self.skill_id, 0, waypoint_count),)
        names = [segment.name for segment in segments]
        if len(set(names)) != len(names):
            raise ValueError("SkillPlan segment names must be unique.")
        if waypoint_count == 0:
            if segments:
                raise ValueError("An empty command sequence cannot contain segments.")
        elif (
            not segments
            or segments[0].start != 0
            or segments[-1].stop != waypoint_count
            or any(
                previous.stop != current.start
                for previous, current in zip(segments, segments[1:])
            )
        ):
            raise ValueError(
                "SkillPlan segments must cover the command sequence exactly without "
                "gaps or overlaps."
            )
        dependency_end = self.scene_dependency_end_segment
        if dependency_end is not None:
            if not isinstance(dependency_end, str) or not dependency_end:
                raise ValueError(
                    "scene_dependency_end_segment must be a non-empty segment "
                    "name or None."
                )
            if dependency_end not in names:
                raise ValueError(
                    "scene_dependency_end_segment must name an SkillPlan segment."
                )
            if not dependencies:
                raise ValueError(
                    "scene_dependency_end_segment requires scene_dependencies."
                )
        object.__setattr__(self, "plan_success", self.plan_success.clone())
        object.__setattr__(self, "commands", self.commands.snapshot())
        object.__setattr__(
            self,
            "tracking_policy",
            self.tracking_policy.snapshot(),
        )
        object.__setattr__(
            self,
            "tracking",
            None if self.tracking is None else self.tracking.snapshot(),
        )
        object.__setattr__(
            self,
            "joint_trajectory",
            (
                None
                if self.joint_trajectory is None
                else self.joint_trajectory.snapshot()
            ),
        )
        object.__setattr__(self, "planned_collision_world_revision", revisions)
        object.__setattr__(
            self,
            "diagnostics",
            PlannerDiagnostics(
                backend=diagnostics.backend,
                messages=diagnostics.messages,
                metadata=diagnostics.metadata,
                failure=diagnostics.failure,
            ),
        )
        object.__setattr__(self, "scene_dependencies", dependencies)
        object.__setattr__(
            self,
            "scene_dependency_monitor_until",
            MappingProxyType(monitor_until),
        )
        object.__setattr__(self, "segments", segments)
        object.__setattr__(
            self,
            "effect_candidates",
            self.effect_candidates.snapshot(),
        )
        object.__setattr__(
            self,
            "effect_verification",
            (
                None
                if self.effect_verification is None
                else self.effect_verification.snapshot()
            ),
        )

    @property
    def success_all(self) -> bool:
        """Whether every environment row planned successfully."""
        return bool(self.plan_success.all().item())

    def snapshot(self) -> SkillPlan:
        """Return an independently owned inspection snapshot of this plan.

        Runtime tracing and visualization need access to the exact plan that
        reached an execution boundary without being able to mutate the live
        session.  Reconstructing the value through the public constructor also
        re-applies every plan invariant and snapshots all tensor-owning nested
        contracts.

        Returns:
            A validated plan with independently owned tensor storage.
        """
        return SkillPlan(
            skill_id=self.skill_id,
            continuation=self.continuation,
            plan_success=self.plan_success,
            commands=self.commands,
            recovery_policy=self.recovery_policy,
            tracking_policy=self.tracking_policy,
            planned_scene_version=self.planned_scene_version,
            planned_collision_world_revision=self.planned_collision_world_revision,
            diagnostics=self.diagnostics,
            tracking=self.tracking,
            joint_trajectory=self.joint_trajectory,
            segments=self.segments,
            scene_dependencies=self.scene_dependencies,
            scene_dependency_monitor_until=self.scene_dependency_monitor_until,
            scene_dependency_end_segment=self.scene_dependency_end_segment,
            collision_world_sensitive=self.collision_world_sensitive,
            collision_ignored_entities=self.collision_ignored_entities,
            replannable=self.replannable,
            expected_effects=self.expected_effects.snapshot(),
            effect_candidates=self.effect_candidates,
            effect_verification=self.effect_verification,
            invocation_id=self.invocation_id,
            invocation_revision=self.invocation_revision,
            rejected_candidate=self.rejected_candidate,
            planning_recovery_outcome=self.planning_recovery_outcome,
        )

    @property
    def requires_effect_verification(self) -> bool:
        """Whether execution must verify a terminal physical effect."""
        return (
            self.effect_verification is not None or not self.expected_effects.is_empty
        )

    def segment(self, name: str) -> TrajectorySegment:
        """Return a named trajectory segment.

        Args:
            name: Exact segment name.

        Returns:
            Matching segment metadata.

        Raises:
            KeyError: If the plan has no segment with that name.
        """
        for segment in self.segments:
            if segment.name == name:
                return segment
        raise KeyError(f"Action plan {self.skill_id!r} has no segment {name!r}.")

    def segment_at(self, waypoint_index: int) -> TrajectorySegment:
        """Return the segment containing a global action waypoint index."""
        if waypoint_index < 0 or waypoint_index >= self.commands.frame_count:
            raise IndexError(
                f"waypoint_index {waypoint_index} is outside the action command "
                "sequence."
            )
        for segment in self.segments:
            if segment.contains(waypoint_index):
                return segment
        raise RuntimeError("Validated action plan has no segment for waypoint index.")


@dataclass(frozen=True, slots=True, eq=False)
class CompiledTrajectory:
    """Offline compilation result for a sequence of action invocations."""

    plan_success: torch.Tensor
    trajectory: TimedTrajectory
    skill_plans: tuple[SkillPlan, ...]
    projected_context: PlanningContext

    def __post_init__(self) -> None:
        if self.plan_success.dtype != torch.bool or self.plan_success.shape != (
            self.trajectory.batch_size,
        ):
            raise ValueError("Compiled plan_success must be bool with shape (batch,).")
        if self.plan_success.device != self.trajectory.positions.device:
            raise ValueError(
                "Compiled plan_success and trajectory must share a device."
            )
        object.__setattr__(self, "plan_success", self.plan_success.clone())
        object.__setattr__(self, "skill_plans", tuple(self.skill_plans))

    def skill_waypoint_offset(self, skill_index: int) -> int:
        """Return the global waypoint offset of one compiled action."""
        if skill_index < 0 or skill_index >= len(self.skill_plans):
            raise IndexError(
                f"skill_index {skill_index} is outside the compiled sequence."
            )
        return sum(
            (
                0
                if plan.joint_trajectory is None
                else plan.joint_trajectory.waypoint_count
            )
            for plan in self.skill_plans[:skill_index]
        )

    def segment(self, skill_index: int, name: str) -> TrajectorySegment:
        """Return action segment metadata shifted into compiled coordinates."""
        offset = self.skill_waypoint_offset(skill_index)
        local = self.skill_plans[skill_index].segment(name)
        return TrajectorySegment(
            name=local.name,
            start=offset + local.start,
            stop=offset + local.stop,
        )


__all__ = [
    "SkillPlan",
    "CompiledTrajectory",
    "EffectVerificationRequirement",
    "PlannerDiagnostics",
    "PlanQualification",
    "PlanningFailure",
    "PlanningRecoveryOutcome",
    "TimedTrajectory",
    "TrajectorySegment",
    "normalize_success_mask",
]
