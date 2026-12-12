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

"""Pick-up-and-handover atomic skill implementation."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Literal

import torch

from embodichain.lab.sim.affordance.grasp.cache import (
    _is_grasp_cache,
    validated_label_provider,
)
from embodichain.lab.sim.affordance.grasp.config import (
    DEFAULT_TCP_APPROACH_TOLERANCE_DEG,
)

from embodichain.utils import logger
from embodichain.utils.math import pose_inv

from embodichain.lab.sim.atomic_skills._grasp_selection import (
    alternate_grasp_sample,
    tcp_approach_alignment,
    external_label_direction,
    grasp_commands,
    merge_grasp_motion,
    plan_grasp_motion,
    validated_alternate_rows,
    handover_adjustment,
    offset_pose,
    reachable_path,
    select_ranked_grasp,
)
from embodichain.lab.sim.affordance.interactions import AntipodalAffordance
from embodichain.lab.sim.affordance.sampling import (
    AffordanceSample,
)
from embodichain.lab.sim.atomic_skills.bindings import (
    EndpointBinding,
    JointPositionTarget,
)
from embodichain.lab.sim.atomic_skills.control import (
    GRASP_COMMAND,
    OPEN_COMMAND,
    JointPositionCommand,
)
from embodichain.lab.sim.atomic_skills.core import AtomicSkill
from embodichain.lab.sim.atomic_skills.effects import StateDelta
from embodichain.lab.sim.atomic_skills.goals import (
    ObjectSkillGoal,
    PoseGoalValue,
    _resolve_object_pose,
    resolve_pose_goal,
    validate_pose_goal,
)
from embodichain.lab.sim.atomic_skills.invocation import (
    SkillOptions,
    ResolvedSkillRequest,
)
from embodichain.lab.sim.atomic_skills.plans import (
    SkillPlan,
    PlannerDiagnostics,
    TimedTrajectory,
    normalize_success_mask,
)
from embodichain.lab.sim.atomic_skills.primitives._binding_contracts import (
    make_manipulation_slot,
)
from embodichain.lab.sim.atomic_skills.primitives._helpers import (
    find_symmetric_nearest_xpos,
    assemble_full_robot_trajectory,
    pad_trajectory_to_length,
    plan_named_arm_trajectory,
    plan_named_arm_trajectories,
    repeat_qpos,
    require_shared_task_state_key,
    resolve_batched_pose,
)
from embodichain.lab.sim.atomic_skills.requirements import (
    CARTESIAN_POSE_CAPABILITY,
    DisjointResourceSlots,
    FORWARD_KINEMATICS_CAPABILITY,
    SkillBindingContract,
)
from embodichain.lab.sim.atomic_skills.state import HeldObjectState, PlanningContext
from embodichain.lab.sim.atomic_skills.trajectory_ops import (
    interpolate_hand_qpos,
    pose_line_keyframes,
    translate_pose_world,
)

_EXCHANGE_TOWARD_ARM_ROOT_FRACTIONS = (0.25, 0.5, 0.75)
"""Fractions of the horizontal way from an exchange to the arm-root midpoint."""


@dataclass(frozen=True, slots=True, eq=False)
class HandOverGoal(ObjectSkillGoal):
    """Object to pick and hand over, plus its final object pose."""

    target_pose: PoseGoalValue
    """Final object pose after the receiving arm lowers and releases it."""

    def __post_init__(self) -> None:
        ObjectSkillGoal.__post_init__(self)
        validate_pose_goal(self.target_pose, "target_pose", allow_waypoints=False)


@dataclass(frozen=True, slots=True, eq=False)
class HandOverOptions(SkillOptions):
    """Per-invocation pick-up, handover, and placement behavior."""

    pre_grasp_distance: float = 0.10
    """Distance from each grasp pose to its approach pose, in metres."""

    grasp_retract_distance: float = field(default=0.0, kw_only=True)
    """Back off sampled grasp TCPs along their approach axis, in metres."""

    pickup_approach_tolerance_deg: float | None = field(
        default=None, kw_only=True, metadata={"omit_none_from_provenance": True}
    )
    """Maximum source TCP +Z deviation from the requested approach in degrees (default 20)."""

    receive_approach_tolerance_deg: float | None = field(
        default=None, kw_only=True, metadata={"omit_none_from_provenance": True}
    )
    """Maximum receiving TCP +Z deviation from the requested approach in degrees (default 20)."""

    lift_height: float = 0.10
    """World-Z distance used to lift the object after the first grasp."""

    hand_interp_steps: int = 10
    """Waypoints used by every gripper open/close interpolation."""

    hold_steps: int = 4
    """Closed-hand waypoints used to settle a receiving grasp."""

    retreat_steps: int = 20
    """Waypoints used while the source hand retreats after release."""

    retreat_distance: float = 0.10
    """Distance retraced opposite the source TCP approach before lifting."""

    receive_pick_object_part: Literal["center", "top", "bottom"] = "bottom"
    """Object end selected by the receiving gripper for an existing hold."""

    release_at_target: bool = True
    """Whether the receiving hand places and releases after the transfer.

    When false, execution ends after the source hand opens and the receiving
    resource remains the verified holder. This supports a semantic handover
    followed by a later Place call without moving that workflow into Task Engine.
    """

    pickup_prefer_least_joint_motion_within_pair: bool = field(
        default=False, kw_only=True
    )
    """Choose the source hand's side by joint travel within a validated grasp pair.

    Applies when the source picks up the object. An existing hold keeps its
    attachment. Grasp groups retain their cache quality order.
    """

    receive_prefer_least_joint_motion: bool = field(default=False, kw_only=True)
    """Choose the receiving grasp by joint travel among the first 32 reachable validated grasps.

    The receiving arm's joint travel (sum of ``|dq|``) from its current posture to the
    pre-grasp and on to the grasp ranks the candidates, as
    ``PickUpOptions.prefer_least_joint_motion`` does for a pick. By default a paired
    cache prefers the first reachable grasp within 90 degrees of local-Z twist.
    """

    receive_prefer_least_joint_motion_within_pair: bool = field(
        default=False, kw_only=True
    )
    """Choose a validated receiving grasp's side by pre-grasp and grasp joint travel.

    The cache's grasp quality order is preserved unless
    ``receive_prefer_least_joint_motion`` is enabled.
    """

    approach_waypoints: int = field(
        default=0, kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Intermediate poses on each empty hand's straight line to its pre-grasp.

    The line runs from the hand's start TCP pose to its pre-grasp pose, and
    the motion policy plans through the poses in the same call. This keeps
    the open hand near that line instead of letting a free-space approach
    sweep the object or its support. ``0`` plans each pre-grasp pose directly.
    """

    arm_selection: Literal["nearest", "bound"] = "nearest"
    """How the transfer participant is selected.

    ``"nearest"`` preserves the low-level Atomic Skill default for direct
    callers.  Semantic Task Program bindings should select ``"bound"`` so the
    explicit ``source`` and ``destination`` resource slots are authoritative.
    """

    source_hand_hold: Literal["observed", "grasp"] = field(
        default="observed",
        kw_only=True,
        metadata={"omit_default_from_provenance": True},
    )
    """Source-hand command while an existing hold is transferred.

    ``"observed"`` holds the measured finger positions. A position-driven
    gripper then stops squeezing, because its command equals its position.
    ``"grasp"`` keeps commanding the configured grasp setpoint, as PickUp does
    while lifting, so the source keeps its grip until it releases.
    """

    screen_downstream_targets: bool = field(
        default=False, kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Let a task program fill ``downstream_object_target_poses``.

    The receiving arm then takes the object only with a grasp that also
    reaches the calls that follow the handover, such as a placement.
    """

    downstream_object_target_poses: tuple[PoseGoalValue, ...] = field(
        default=(), kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Object poses the receiving hand must reach after an existing-hold handover."""

    exchange_toward_arm_roots: bool = field(
        default=False, kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Move an existing-hold exchange that an arm cannot take part in toward the arms.

    An existing hold is exchanged where the lifted object is, moved along the
    separation of the two arm roots to their midpoint. ``True`` checks that the
    source hold reaches that exchange and every pose of the retreat planned
    after the release, including its final rise, and that the receiving arm has
    a reachable validated grasp there. When either fails, the
    exchange is moved 1/4, 1/2 and then 3/4 of the horizontal way from it to the
    midpoint of the two arm roots, at the same height and orientation, and the
    first one where both succeed is used. If none succeeds, the original exchange
    is kept. A pickup that screens the following handover
    (``PickUpOptions.handover_exchange``) then accepts a grasp whose hold reaches
    any of these exchanges.
    """

    def __post_init__(self) -> None:
        if type(self.screen_downstream_targets) is not bool:
            raise TypeError("screen_downstream_targets must be boolean.")
        if type(self.exchange_toward_arm_roots) is not bool:
            raise TypeError("exchange_toward_arm_roots must be boolean.")
        targets = []
        for pose in self.downstream_object_target_poses:
            validate_pose_goal(
                pose, "downstream_object_target_poses", allow_waypoints=False
            )
            targets.append(
                pose.clone() if isinstance(pose, torch.Tensor) else pose.snapshot()
            )
        object.__setattr__(self, "downstream_object_target_poses", tuple(targets))
        for name in (
            "pre_grasp_distance",
            "lift_height",
            "retreat_distance",
            "grasp_retract_distance",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        for name in ("pickup_approach_tolerance_deg", "receive_approach_tolerance_deg"):
            angle = getattr(self, name)
            if angle is not None and (isinstance(angle, bool) or not 0 <= angle <= 180):
                raise ValueError(f"{name} must be in [0, 180] degrees.")
        if self.hand_interp_steps < 1:
            raise ValueError("hand_interp_steps must be at least 1.")
        for name in ("hold_steps", "retreat_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.retreat_steps < 2:
            raise ValueError("retreat_steps must be at least 2.")
        if type(self.approach_waypoints) is not int or self.approach_waypoints < 0:
            raise ValueError("approach_waypoints must be a non-negative integer.")
        if self.receive_pick_object_part not in ("center", "top", "bottom"):
            raise ValueError(
                "receive_pick_object_part must be exactly 'center', 'top', or "
                "'bottom'."
            )
        if type(self.release_at_target) is not bool:
            raise TypeError("release_at_target must be a bool.")
        for name in (
            "pickup_prefer_least_joint_motion_within_pair",
            "receive_prefer_least_joint_motion_within_pair",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean.")
        if self.arm_selection not in ("nearest", "bound"):
            raise ValueError("arm_selection must be exactly 'nearest' or 'bound'.")
        if self.source_hand_hold not in ("observed", "grasp"):
            raise ValueError("source_hand_hold must be exactly 'observed' or 'grasp'.")


@dataclass(frozen=True, slots=True, eq=False)
class _Participant:
    """One candidate arm, its hand, and resolved semantic hand commands."""

    task_state_key: str
    arm: JointPositionTarget
    hand: JointPositionTarget
    hand_open_qpos: torch.Tensor
    hand_grasp_qpos: torch.Tensor


@dataclass(frozen=True, slots=True, eq=False)
class _HandOverResources:
    """The two invocation-bound candidate participants."""

    first: _Participant
    second: _Participant


@dataclass(frozen=True, slots=True, eq=False)
class _DirectionalPlan:
    """One fixed handover-arm/receiving-arm assignment."""

    success: torch.Tensor
    trajectory: torch.Tensor
    segment_lengths: dict[str, int]
    handover_object_to_eef: torch.Tensor
    handover_grasp_xpos: torch.Tensor
    receive_object_to_eef: torch.Tensor
    receive_grasp_xpos: torch.Tensor
    affordance_samples: dict[str, dict[str, object]]
    policy_batching: dict[str, object] | None = None


def arm_root_link_pose(
    robot: Any,
    control_part: str,
    env_ids: torch.Tensor,
    *,
    num_envs: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Read the root-link pose configured for one arm control part.

    A handover places its exchange between the root links of its two arms.
    """
    robot_cfg = getattr(robot, "cfg", None)
    solver_cfg = getattr(robot_cfg, "solver_cfg", None)
    if not isinstance(solver_cfg, Mapping) or control_part not in solver_cfg:
        raise ValueError(
            "HandOver requires " f"solver_cfg[{control_part!r}].root_link_name."
        )
    root_link_name = getattr(solver_cfg[control_part], "root_link_name", None)
    if not isinstance(root_link_name, str) or not root_link_name:
        raise ValueError(
            f"HandOver requires a root_link_name for arm {control_part!r}."
        )
    pose = robot.get_link_pose(
        link_name=root_link_name,
        env_ids=env_ids.tolist(),
        to_matrix=True,
    )
    return resolve_batched_pose(
        pose,
        num_envs=num_envs,
        device=device,
        name=f"{control_part} root-link pose",
    )


class HandOver(AtomicSkill[HandOverGoal, HandOverOptions]):
    """Pick an object with the nearer arm and transfer it to the other arm.

    For each environment, the action chooses the arm whose root link is closer
    to the observed object pose. It samples at most 1000 mesh-surface points and
    applies SVD in the current object pose to find ``obj_longest_axis``. When
    that axis is closer to world Z than to the horizontal plane, both grasp
    the pickup approaches diagonally downward. Otherwise pickup is world-Z
    downward. The receiver approaches diagonally from its own TCP side when
    horizontal separation is available, keeping its wrist outside the source
    hand's vertical envelope.

    For a free object, the first arm grasps the projected end of
    ``obj_longest_axis`` nearest its current TCP.  For an existing hold, that
    source grasp is inherited from the preceding action and the receiving arm
    uses the configured center, top, or bottom region at the predicted middle
    object pose.  A center request is filtered to the object's middle third;
    top and bottom requests let Semantic Call look-ahead reserve the opposite
    source end.

    After each grasp waypoint, subsequent EEF waypoints preserve that grasp
    rotation and change translation only.  The released source TCP first
    retraces its grasp approach; transfer-only execution additionally lifts it.
    With
    ``release_at_target=True``, the receiving arm additionally moves
    horizontally at handover height, lowers to the final target pose, and
    releases and withdraws the open receiver before settling. Transfer-only
    mode stops with the receiving arm recorded as the
    verified holder for a later Semantic Call.
    """

    skill_id: ClassVar[str] = "hand_over"
    GoalType: ClassVar[type] = HandOverGoal
    OptionsType: ClassVar[type] = HandOverOptions
    open_loop: ClassVar[bool] = True
    _SURFACE_POINT_COUNT: ClassVar[int] = 1000
    _VERTICAL_MODE_MIN_ABS_Z: ClassVar[float] = math.sqrt(0.5)
    binding_contract: ClassVar[SkillBindingContract] = SkillBindingContract(
        slots=(
            make_manipulation_slot(
                "source",
                motion_capabilities=frozenset(
                    {
                        CARTESIAN_POSE_CAPABILITY,
                        FORWARD_KINEMATICS_CAPABILITY,
                    }
                ),
                grasp_commands={
                    OPEN_COMMAND: JointPositionCommand,
                    GRASP_COMMAND: JointPositionCommand,
                },
            ),
            make_manipulation_slot(
                "destination",
                motion_capabilities=frozenset(
                    {
                        CARTESIAN_POSE_CAPABILITY,
                        FORWARD_KINEMATICS_CAPABILITY,
                    }
                ),
                grasp_commands={
                    OPEN_COMMAND: JointPositionCommand,
                    GRASP_COMMAND: JointPositionCommand,
                },
            ),
        ),
        constraints=(DisjointResourceSlots(("source", "destination")),),
    )

    def _scene_dependencies(
        self,
        request: ResolvedSkillRequest[HandOverGoal, HandOverOptions],
    ) -> tuple[str, ...]:
        """Track both the initial object and any late-bound final target."""
        dependencies = set(super()._scene_dependencies(request))
        entity_id = request.goal.semantics.entity_id
        if entity_id is not None:
            dependencies.add(entity_id)
        return tuple(sorted(dependencies))

    def _resolve_resources(
        self,
        request: ResolvedSkillRequest[HandOverGoal, HandOverOptions],
    ) -> _HandOverResources:
        """Resolve the two bound candidate arm/hand pairs."""
        binding = request.binding
        first_motion = binding.endpoint("source", "motion")
        second_motion = binding.endpoint("destination", "motion")
        first_grasp = binding.endpoint("source", "grasp")
        second_grasp = binding.endpoint("destination", "grasp")
        first_arm = first_motion.require_target(JointPositionTarget)
        second_arm = second_motion.require_target(JointPositionTarget)
        first_hand = first_grasp.require_target(JointPositionTarget)
        second_hand = second_grasp.require_target(JointPositionTarget)
        if first_arm.control_part == second_arm.control_part:
            raise ValueError("HandOver requires two different manipulator parts.")
        if first_hand.control_part == second_hand.control_part:
            raise ValueError("HandOver requires two different end-effector parts.")

        def participant(
            arm: JointPositionTarget,
            hand: JointPositionTarget,
            motion_endpoint: EndpointBinding,
            grasp_endpoint: EndpointBinding,
            participant_name: str,
        ) -> _Participant:
            opened, closed = grasp_commands(
                grasp_endpoint,
                num_envs=self.num_envs,
                device=self.device,
                dtype=torch.float32,
            )
            return _Participant(
                task_state_key=require_shared_task_state_key(
                    motion_endpoint,
                    grasp_endpoint,
                    participant=participant_name,
                ),
                arm=arm,
                hand=hand,
                hand_open_qpos=opened,
                hand_grasp_qpos=closed,
            )

        return _HandOverResources(
            first=participant(
                first_arm,
                first_hand,
                first_motion,
                first_grasp,
                "HandOver source participant",
            ),
            second=participant(
                second_arm,
                second_hand,
                second_motion,
                second_grasp,
                "HandOver destination participant",
            ),
        )

    def _plan(
        self,
        request: ResolvedSkillRequest[HandOverGoal, HandOverOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        """Plan pickup and transfer, with optional placement and release."""
        goal = self.require_goal(request)
        options = request.skill_options
        resources = self._resolve_resources(request)
        # Each segment plans one explicitly named arm. The task layer merges
        # their trajectories; this does not require a coupled dual-arm solver.
        if not isinstance(goal.semantics.affordance, AntipodalAffordance):
            raise ValueError("HandOver requires an AntipodalAffordance.")
        goal.semantics.affordance.require_whole_object_mesh()

        # A semantic handover is also the continuation point after an explicit
        # Pick call.  In that case the source attachment is already verified by
        # TaskState and the action must transfer that attachment rather than
        # silently attempting a second pickup.  Keep the legacy unified route
        # below for direct low-level callers that start with two free arms.
        source_held = context.task.get_held_object(resources.first.task_state_key)
        source_mask = context.task.held_object_mask(resources.first.task_state_key)
        if source_held is not None and source_mask.any():
            if self._same_object(goal.semantics, source_held):
                if options.release_at_target:
                    raise ValueError(
                        "HandOver cannot place an already-held object in the same "
                        "invocation; use a following Place call."
                    )
                return self._plan_existing_hold(
                    request, context, resources, source_held
                )

        object_pose = _resolve_object_pose(
            goal.semantics,
            context,
            name="handover_object_pose",
        )
        obj_longest_axis = goal.semantics.affordance.get_object_longest_axis(
            object_pose,
            max_points=self._SURFACE_POINT_COUNT,
        )
        final_object_pose = resolve_batched_pose(
            resolve_pose_goal(
                goal.target_pose,
                context,
                name="handover_target_pose",
            ),
            num_envs=self.num_envs,
            device=self.device,
            name="handover_target_pose",
        )
        first_root_pose = self._root_link_pose(resources.first.arm, context.env_ids)
        second_root_pose = self._root_link_pose(resources.second.arm, context.env_ids)
        first_is_handover = self._source_rows(
            options, object_pose, first_root_pose, second_root_pose
        )

        # This unified action starts before pickup. Rows where either bound arm
        # already holds an object are therefore ineligible and remain at the
        # observed robot state.
        eligible = ~context.task.held_object_mask(
            resources.first.task_state_key
        ) & ~context.task.held_object_mask(resources.second.task_state_key)
        self._report_waypoint_failure(
            context,
            "candidate_arms_unoccupied",
            ~eligible,
            "one or both candidate arms already hold an object",
        )
        if not eligible.any():
            return self.failed_plan(
                request,
                context,
                message="HandOver requires both candidate arms to start unoccupied.",
            )

        segment_lengths = self._compute_segment_lengths(
            request.motion_policy.sample_count,
            options,
        )
        packed_groups = []
        if first_is_handover.all():
            selected = self._plan_direction(
                context,
                request,
                goal.semantics.affordance,
                object_pose,
                obj_longest_axis,
                final_object_pose,
                first_root_pose,
                second_root_pose,
                resources.first,
                resources.second,
                dict(segment_lengths),
                eligible,
            )
            segment_lengths = selected.segment_lengths
            success = selected.success & eligible
            full = selected.trajectory
            first_object_to_eef = selected.handover_object_to_eef
            first_grasp_xpos = selected.handover_grasp_xpos
            second_object_to_eef = selected.receive_object_to_eef
            second_grasp_xpos = selected.receive_grasp_xpos
            affordance_samples = selected.affordance_samples
            if selected.policy_batching is not None:
                packed_groups.append(selected.policy_batching)
        elif (~first_is_handover).all():
            selected = self._plan_direction(
                context,
                request,
                goal.semantics.affordance,
                object_pose,
                obj_longest_axis,
                final_object_pose,
                second_root_pose,
                first_root_pose,
                resources.second,
                resources.first,
                dict(segment_lengths),
                eligible,
            )
            segment_lengths = selected.segment_lengths
            success = selected.success & eligible
            full = selected.trajectory
            first_object_to_eef = selected.receive_object_to_eef
            first_grasp_xpos = selected.receive_grasp_xpos
            second_object_to_eef = selected.handover_object_to_eef
            second_grasp_xpos = selected.handover_grasp_xpos
            affordance_samples = selected.affordance_samples
            if selected.policy_batching is not None:
                packed_groups.append(selected.policy_batching)
        else:
            first_to_second = self._plan_direction(
                context,
                request,
                goal.semantics.affordance,
                object_pose,
                obj_longest_axis,
                final_object_pose,
                first_root_pose,
                second_root_pose,
                resources.first,
                resources.second,
                dict(segment_lengths),
                first_is_handover & eligible,
            )
            second_to_first = self._plan_direction(
                context,
                request,
                goal.semantics.affordance,
                object_pose,
                obj_longest_axis,
                final_object_pose,
                second_root_pose,
                first_root_pose,
                resources.second,
                resources.first,
                dict(segment_lengths),
                ~first_is_handover & eligible,
            )
            packed_groups.extend(
                plan.policy_batching
                for plan in (first_to_second, second_to_first)
                if plan.policy_batching is not None
            )
            selected = self._merge_direction_rows(
                first_is_handover,
                first_to_second,
                second_to_first,
                reverse_second_roles=True,
            )
            segment_lengths = selected.segment_lengths
            success = selected.success & eligible
            full = selected.trajectory
            first_object_to_eef = selected.handover_object_to_eef
            first_grasp_xpos = selected.handover_grasp_xpos
            second_object_to_eef = selected.receive_object_to_eef
            second_grasp_xpos = selected.receive_grasp_xpos
            affordance_samples = selected.affordance_samples

        first_candidate = HeldObjectState(
            semantics=goal.semantics,
            object_to_eef=first_object_to_eef,
            grasp_xpos=first_grasp_xpos,
            env_mask=(None if options.release_at_target else ~first_is_handover),
        )
        second_candidate = HeldObjectState(
            semantics=goal.semantics,
            object_to_eef=second_object_to_eef,
            grasp_xpos=second_grasp_xpos,
            env_mask=(None if options.release_at_target else first_is_handover),
        )
        first_effect_candidate = HeldObjectState(
            semantics=goal.semantics,
            object_to_eef=first_object_to_eef,
            grasp_xpos=first_grasp_xpos,
            env_mask=eligible,
        )
        second_effect_candidate = HeldObjectState(
            semantics=goal.semantics,
            object_to_eef=second_object_to_eef,
            grasp_xpos=second_grasp_xpos,
            env_mask=eligible,
        )
        if options.release_at_target:
            terminal_updates = {
                resources.first.task_state_key: None,
                resources.second.task_state_key: None,
            }
        elif options.arm_selection == "bound":
            terminal_updates = {
                resources.first.task_state_key: None,
                resources.second.task_state_key: second_effect_candidate,
            }
        else:
            terminal_updates = {
                resources.first.task_state_key: first_candidate,
                resources.second.task_state_key: second_candidate,
            }

        return self.build_plan(
            request,
            context,
            success=success,
            trajectory=TimedTrajectory.from_uniform_step(
                full,
                env_ids=context.env_ids,
                step_dt=context.require_control_dt(),
            ),
            expected_effects=StateDelta(
                held_object_updates=terminal_updates,
            ),
            effect_candidates=StateDelta(
                held_object_updates={
                    resources.first.task_state_key: first_effect_candidate,
                    resources.second.task_state_key: second_effect_candidate,
                },
            ),
            diagnostics=PlannerDiagnostics(
                backend=self.planning_services.planner_name,
                metadata={
                    "affordance_sample": affordance_samples,
                    **(
                        {"packed_motion_groups": packed_groups} if packed_groups else {}
                    ),
                },
            ),
            segment_lengths=segment_lengths,
            # The object may move from contact as soon as the pickup gripper
            # starts closing.  Keep dynamic-target monitoring active through
            # the approach, but do not classify expected pickup motion as an
            # external scene revision.
            scene_dependency_monitor_until=(
                {}
                if goal.semantics.entity_id is None
                else {
                    goal.semantics.entity_id: segment_lengths["pickup_approach"]
                    + segment_lengths["pickup_reach"]
                }
            ),
        )

    def _plan_existing_hold(
        self,
        request: ResolvedSkillRequest[HandOverGoal, HandOverOptions],
        context: PlanningContext,
        resources: _HandOverResources,
        held: HeldObjectState,
    ) -> SkillPlan:
        """Transfer a verified source attachment to the destination hand.

        This is the canonical continuation used by ``Pick -> HandOver``.  It
        deliberately lives in the Atomic Skill so Task Engine never owns
        grasp poses, hand timing, or a second physical execution loop.
        """
        goal = self.require_goal(request)
        options = request.skill_options
        source_mask = context.task.exclusive_held_object_mask(
            resources.first.task_state_key
        )
        destination_mask = context.task.held_object_mask(
            resources.second.task_state_key
        )
        eligible = source_mask & ~destination_mask
        self._report_waypoint_failure(
            context,
            "existing_source_attachment",
            ~source_mask,
            "source participant does not own the requested object",
        )
        self._report_waypoint_failure(
            context,
            "destination_unoccupied",
            destination_mask,
            "destination participant already holds an object",
        )
        if not eligible.any():
            return self.failed_plan(
                request,
                context,
                message=(
                    "HandOver requires an exclusive source attachment and an "
                    "unoccupied destination."
                ),
            )

        source_start_qpos = context.last_qpos[:, list(resources.first.arm.joint_ids)]
        destination_start_qpos = context.last_qpos[
            :, list(resources.second.arm.joint_ids)
        ]
        source_object_to_eef = held.object_to_eef.to(
            device=self.device, dtype=torch.float32
        )
        if source_object_to_eef.dim() == 2:
            source_object_to_eef = source_object_to_eef.unsqueeze(0).expand(
                self.num_envs, -1, -1
            )
        source_eef = self.robot.compute_fk(
            qpos=source_start_qpos,
            name=resources.first.arm.control_part,
            to_matrix=True,
            env_ids=context.env_ids,
        )
        current_object_pose = torch.bmm(source_eef, pose_inv(source_object_to_eef))

        source_root = self._root_link_pose(resources.first.arm, context.env_ids)
        destination_root = self._root_link_pose(
            resources.second.arm,
            context.env_ids,
        )
        # A continuation transfer derives its shared-workspace coordinate from
        # the two bound arm roots, just like the unified free-arm route.  The
        # configured final target supplies only a safe absolute height because
        # this mode deliberately leaves the destination holding the object.
        # This keeps both transfer directions reachable without task-owned arm
        # poses or direction-specific provider constants.
        exchange_pose = current_object_pose.clone()
        target_pose = resolve_batched_pose(
            resolve_pose_goal(
                goal.target_pose,
                context,
                name="handover_exchange_pose",
            ),
            num_envs=self.num_envs,
            device=self.device,
            name="handover_exchange_pose",
        )
        exchange_pose[:, 2, 3] = torch.maximum(
            current_object_pose[:, 2, 3],
            target_pose[:, 2, 3],
        )
        exchange_pose = self._middle_object_pose(
            exchange_pose,
            source_root,
            destination_root,
        )
        exchange_pose[:, :3, :3] = current_object_pose[:, :3, :3]

        destination_eef = self.robot.compute_fk(
            qpos=destination_start_qpos,
            name=resources.second.arm.control_part,
            to_matrix=True,
            env_ids=context.env_ids,
        )
        # Approach diagonally from the receiver's side of the embodiment.  A
        # top-down receiver places two bulky parallel grippers in the same
        # vertical envelope and can squeeze the object out while the source
        # opens.  Root-to-root direction is stable, robot-generic role geometry
        # and reproduces the successful inward approach for either transfer
        # direction without embedding left/right names.
        approach_direction, approach_direction_valid = (
            self._downward_diagonal_approach_direction(
                destination_root[:, :3, 3],
                source_root[:, :3, 3],
            )
        )

        affordance = goal.semantics.affordance
        assert isinstance(affordance, AntipodalAffordance)
        longest_axis = affordance.get_object_longest_axis(
            exchange_pose,
            max_points=self._SURFACE_POINT_COUNT,
        )
        receive_center_axis: torch.Tensor | None = None
        if options.receive_pick_object_part != "center":
            local_axis = exchange_pose.new_tensor([0.0, 0.0, 1.0])
            receive_axis: torch.Tensor | None = torch.matmul(
                exchange_pose[:, :3, :3], local_axis
            )
            receive_positive = torch.full(
                (self.num_envs,),
                options.receive_pick_object_part == "top",
                dtype=torch.bool,
                device=self.device,
            )
        else:
            # Ask the grasp service for all collision-free candidates, then
            # retain only candidates through the object's middle third.  The
            # grasp-service axis selector can choose only one outer end, so it
            # cannot represent a true center grasp by itself.
            receive_axis = None
            receive_center_axis = longest_axis
            receive_positive = torch.ones(
                self.num_envs, dtype=torch.bool, device=self.device
            )
        follow_targets = tuple(
            resolve_batched_pose(
                resolve_pose_goal(
                    target, context, name=f"handover_downstream_target[{index}]"
                ),
                num_envs=self.num_envs,
                device=self.device,
                name=f"handover_downstream_target[{index}]",
            ).to(exchange_pose)
            for index, target in enumerate(options.downstream_object_target_poses)
        )

        def resolve_receive(exchange: torch.Tensor) -> AffordanceSample:
            return self._resolve_grasp(
                affordance,
                exchange,
                approach_direction,
                resources.second.hand.target_id,
                hand_commands=(
                    resources.second.hand_open_qpos,
                    resources.second.hand_grasp_qpos,
                ),
                obj_longest_axis=receive_axis,
                is_positive_part=receive_positive,
                center_axis=receive_center_axis,
                arm=resources.second.arm,
                start_eef=destination_eef,
                tcp_tolerance_deg=options.receive_approach_tolerance_deg,
                retract=options.grasp_retract_distance,
                pre_grasp_distance=options.pre_grasp_distance,
                follow_targets=follow_targets,
                on_support=False,
                context=context,
                sample_key=(request.invocation_id or self.skill_id) + ":receive_grasp",
                least_motion=options.receive_prefer_least_joint_motion,
                least_motion_within_pair=(
                    options.receive_prefer_least_joint_motion_within_pair
                ),
            )

        destination_sample = resolve_receive(exchange_pose)
        if options.exchange_toward_arm_roots:
            exchange_pose, destination_sample = self._exchange_toward_arm_roots(
                exchange_pose,
                destination_sample,
                resolve_receive,
                source_root=source_root,
                destination_root=destination_root,
                source_object_to_eef=source_object_to_eef,
                source_arm=resources.first.arm,
                source_start_qpos=source_start_qpos,
                retreat_distance=options.retreat_distance,
                lift_height=options.lift_height,
                active=eligible & approach_direction_valid,
                context=context,
            )
        source_exchange_eef = torch.bmm(exchange_pose, source_object_to_eef)
        original_grasp = None
        if "validated_cache" not in destination_sample.metadata:
            sampled_grasp = destination_sample.poses
            original_grasp = sampled_grasp
            if options.grasp_retract_distance:
                original_grasp = translate_pose_world(
                    original_grasp,
                    -original_grasp[:, :3, 2] * options.grasp_retract_distance,
                )
            grasp = find_symmetric_nearest_xpos(original_grasp, destination_eef)
            destination_sample = replace(destination_sample, poses=grasp)
        self._report_waypoint_failure(
            context,
            "receive_approach_direction",
            eligible & ~approach_direction_valid,
            "source and destination roots have no horizontal separation",
        )
        self._report_waypoint_failure(
            context,
            "receive_grasp",
            eligible & ~destination_sample.success,
            "no finite receiving grasp was found",
        )

        packed_groups = []

        def plan_motion(
            grasp: torch.Tensor,
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            success, phases, batching = self._existing_hold_motion(
                request,
                context,
                resources,
                source_start_qpos,
                destination_start_qpos,
                source_eef,
                source_exchange_eef,
                destination_eef,
                grasp,
            )
            if original_grasp is not None and follow_targets:
                # A geometric provider has no physical-label IK screen. Check
                # the actual wrist (including the retry) from the receiving hold.
                arm = resources.second.arm
                seed = phases["handover_release"][:, -1, list(arm.joint_ids)]
                local = pose_inv(exchange_pose) @ grasp
                downstream = reachable_path(
                    self.robot,
                    arm.control_part,
                    seed,
                    context.env_ids,
                    [(target @ local)[:, None] for target in follow_targets],
                    collision_checker=self.screening_checker,
                )
                success = success & downstream.reshape_as(success)
            if batching is not None:
                packed_groups.append({"stages": ["transfer", "approach"], **batching})
            return success, phases

        active = eligible & approach_direction_valid
        planning = (
            active if context.planning_mask is None else active & context.planning_mask
        )
        destination_sample, success, phases = plan_grasp_motion(
            destination_sample,
            plan_motion,
            active=planning,
        )
        if original_grasp is not None:
            selected = destination_sample.poses
            flipped = (selected[:, :3, :2] != original_grasp[:, :3, :2]).any(dim=(1, 2))
            retry = planning & destination_sample.success & ~success & flipped
            if retry.any():
                fallback = torch.where(retry[:, None, None], original_grasp, selected)
                fallback_ok, fallback_phases = plan_motion(fallback)
                restored = retry & fallback_ok.reshape_as(retry)
                if restored.any():
                    phases = merge_grasp_motion(phases, fallback_phases, restored)
                    selected = torch.where(
                        restored[:, None, None], original_grasp, selected
                    )
                    success |= restored
            metadata = dict(
                destination_sample.metadata,
                selected_poses=selected.detach().cpu().tolist(),
            )
            if matched := metadata.get("matched_preferred_local_pose"):
                # Compare to the sampled pose, before wrist roll and retraction.
                unchanged = (selected == sampled_grasp).all(dim=(1, 2))
                metadata["matched_preferred_local_pose"] = [
                    m and same
                    for m, same in zip(matched, unchanged.tolist(), strict=True)
                ]
            destination_sample = replace(
                destination_sample, poses=selected, metadata=metadata
            )
        success &= active
        trajectory = torch.cat(tuple(phases.values()), dim=1)
        received = HeldObjectState(
            semantics=held.semantics,
            object_to_eef=pose_inv(exchange_pose) @ destination_sample.poses,
            grasp_xpos=destination_sample.poses,
            env_mask=eligible,
        )
        return self.build_plan(
            request,
            context,
            success=success,
            trajectory=TimedTrajectory.from_uniform_step(
                trajectory,
                env_ids=context.env_ids,
                step_dt=context.require_control_dt(),
            ),
            expected_effects=StateDelta(
                held_object_updates={
                    resources.first.task_state_key: None,
                    resources.second.task_state_key: received,
                }
            ),
            effect_candidates=StateDelta(
                held_object_updates={
                    resources.first.task_state_key: held,
                    resources.second.task_state_key: received,
                }
            ),
            diagnostics=PlannerDiagnostics(
                backend=self.planning_services.planner_name,
                metadata={
                    "affordance_sample": {
                        "receive_grasp": {
                            **destination_sample.metadata,
                            "control_parts": [resources.second.arm.control_part]
                            * self.num_envs,
                        }
                    },
                    **(
                        {"packed_motion_groups": packed_groups} if packed_groups else {}
                    ),
                },
            ),
            segment_lengths={name: value.shape[1] for name, value in phases.items()},
            scene_dependency_monitor_until={
                entity_id: 0
                for entity_id in self._scene_dependencies(request)
                if entity_id == goal.semantics.entity_id
            },
        )

    def _exchange_toward_arm_roots(
        self,
        exchange_pose: torch.Tensor,
        sample: AffordanceSample,
        resolve_receive: Callable[[torch.Tensor], AffordanceSample],
        *,
        source_root: torch.Tensor,
        destination_root: torch.Tensor,
        source_object_to_eef: torch.Tensor,
        source_arm: JointPositionTarget,
        source_start_qpos: torch.Tensor,
        retreat_distance: float,
        lift_height: float,
        active: torch.Tensor,
        context: PlanningContext,
    ) -> tuple[torch.Tensor, AffordanceSample]:
        """Return an exchange both arms take part in, and its receiving grasp.

        A row keeps ``exchange_pose`` when its source hold reaches the exchange
        and every pose of the retreat planned after the release, and ``sample``
        holds a receiving grasp there.
        Otherwise it takes the first exchange from :meth:`_exchange_candidates`
        where both succeed, or keeps ``exchange_pose`` when none does.

        Args:
            exchange_pose: Object exchange poses, shape ``(B, 4, 4)``.
            sample: Receiving grasp resolved at ``exchange_pose``.
            resolve_receive: Resolves the receiving grasp at given exchanges.
            source_root: Source arm root link poses, shape ``(B, 4, 4)``.
            destination_root: Receiving arm root link poses, shape ``(B, 4, 4)``.
            source_object_to_eef: Source hold, object to TCP, shape ``(B, 4, 4)``.
            source_arm: Source arm target.
            source_start_qpos: Source arm joint positions, shape ``(B, dof)``.
            retreat_distance: Distance the source TCP retraces after release [m].
            lift_height: World-Z distance the source TCP then rises [m].
            active: Rows that are planned.
            context: Planning context.

        Returns:
            The exchange poses and the receiving grasp resolved at them.
        """

        def source_reaches(exchange: torch.Tensor) -> torch.Tensor:
            eef = torch.bmm(exchange, source_object_to_eef)
            # The TCP z-axis of a proper rotation never vanishes, so the
            # destination-based fallback direction of the retreat is never used.
            retreat = self._source_retreat_waypoints(
                eef,
                eef,
                source_fallback=eef,
                destination_fallback=eef,
                retreat_distance=retreat_distance,
                lift_height=lift_height,
            )
            return reachable_path(
                self.robot,
                source_arm.control_part,
                source_start_qpos,
                context.env_ids,
                [eef[:, None], *retreat[:, :, None].unbind(1)],
                collision_checker=self.screening_checker,
            )[:, 0]

        found = ~active | (sample.success & source_reaches(exchange_pose))
        chosen = exchange_pose
        moved = torch.zeros_like(found)
        for candidate in self._exchange_candidates(
            exchange_pose, source_root, destination_root
        ):
            pending = ~found
            if not pending.any():
                break
            trial = torch.where(pending[:, None, None], candidate, chosen)
            reached = pending & resolve_receive(trial).success & source_reaches(trial)
            chosen = torch.where(reached[:, None, None], trial, chosen)
            found |= reached
            moved |= reached
        if not moved.any():
            return exchange_pose, sample
        shift = torch.linalg.vector_norm(
            chosen[:, :2, 3] - exchange_pose[:, :2, 3], dim=1
        )
        rows = moved.nonzero().flatten().tolist()
        logger.log_info(
            f"HandOver exchanges the object {shift[moved].tolist()} m closer to the "
            f"arm roots in rows {rows}: an arm could not take part at the exchange "
            "between them."
        )
        return chosen, resolve_receive(chosen)

    @staticmethod
    def _exchange_candidates(
        exchange_pose: torch.Tensor,
        handover_root_pose: torch.Tensor,
        receive_root_pose: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Return ``exchange_pose`` moved horizontally toward the arm roots.

        The exchanges lie 1/4, 1/2 and 3/4 of the horizontal way from
        ``exchange_pose`` to the midpoint of the two arm roots, at its height and
        in its orientation. Rows with coincident roots keep ``exchange_pose``, as
        :meth:`_middle_object_pose` does.

        Args:
            exchange_pose: Object exchange poses, shape ``(B, 4, 4)``.
            handover_root_pose: Source arm root link poses, shape ``(B, 4, 4)``.
            receive_root_pose: Receiving arm root link poses, shape ``(B, 4, 4)``.

        Returns:
            One ``(B, 4, 4)`` tensor per fraction, nearest to ``exchange_pose`` first.
        """
        handover_root = handover_root_pose[:, :3, 3]
        receive_root = receive_root_pose[:, :3, 3]
        separated = (
            torch.linalg.vector_norm(handover_root - receive_root, dim=1) > 1.0e-6
        )
        offset = 0.5 * (handover_root + receive_root)[:, :2] - exchange_pose[:, :2, 3]
        offset = torch.where(separated[:, None], offset, torch.zeros_like(offset))
        candidates = []
        for fraction in _EXCHANGE_TOWARD_ARM_ROOT_FRACTIONS:
            candidate = exchange_pose.clone()
            candidate[:, :2, 3] += fraction * offset
            candidates.append(candidate)
        return tuple(candidates)

    def _existing_hold_motion(
        self,
        request: ResolvedSkillRequest[HandOverGoal, HandOverOptions],
        context: PlanningContext,
        resources: _HandOverResources,
        source_start_qpos: torch.Tensor,
        destination_start_qpos: torch.Tensor,
        source_eef: torch.Tensor,
        source_exchange_eef: torch.Tensor,
        destination_eef: torch.Tensor,
        destination_grasp: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, object] | None]:
        """Plan transfer, receiving approach, release and retreat from the measured hold."""
        options = request.skill_options
        destination_pre_grasp = translate_pose_world(
            destination_grasp,
            -destination_grasp[:, :3, 2] * options.pre_grasp_distance,
        )
        source_retreat_waypoints = self._source_retreat_waypoints(
            source_exchange_eef,
            destination_grasp,
            source_fallback=source_eef,
            destination_fallback=destination_eef,
            retreat_distance=options.retreat_distance,
            lift_height=options.lift_height,
        )

        lengths = self._compute_existing_hold_segment_lengths(
            request.motion_policy.sample_count,
            options,
        )
        paired_transfer = None
        policy_batching = None
        destination_targets = torch.cat(
            (
                self._approach_keyframes(
                    destination_eef, destination_pre_grasp, options
                ),
                destination_grasp[:, None],
            ),
            dim=1,
        )
        if request.motion_policy.strategy == "motion_gen":
            # The requests are independent even for a backend that executes
            # them sequentially through the multi-part facade.
            paired_transfer, policy_batching = plan_named_arm_trajectories(
                self.motion_generator,
                {
                    resources.first.arm.control_part: (
                        source_start_qpos,
                        source_exchange_eef.unsqueeze(1),
                        lengths["transfer"],
                    ),
                    resources.second.arm.control_part: (
                        destination_start_qpos,
                        destination_targets,
                        lengths["approach"],
                    ),
                },
                request.motion_policy,
                context.control_dt,
            )
            phase_success, source_transfer = paired_transfer[
                resources.first.arm.control_part
            ]
        else:
            phase_success, source_transfer = plan_named_arm_trajectory(
                self.motion_generator,
                resources.first.arm.control_part,
                source_start_qpos,
                source_exchange_eef.unsqueeze(1),
                lengths["transfer"],
                request.motion_policy,
                context.control_dt,
            )
        success = normalize_success_mask(
            phase_success,
            num_envs=self.num_envs,
            device=self.device,
            name="HandOver existing-hold source transfer success",
        )
        lengths["transfer"] = source_transfer.shape[1]
        source_hold_qpos = source_transfer[:, -1]
        if paired_transfer is not None:
            phase_success, destination_approach = paired_transfer[
                resources.second.arm.control_part
            ]
        else:
            phase_success, destination_approach = plan_named_arm_trajectory(
                self.motion_generator,
                resources.second.arm.control_part,
                destination_start_qpos,
                destination_targets,
                lengths["approach"],
                request.motion_policy,
                context.control_dt,
            )
        success &= normalize_success_mask(
            phase_success,
            num_envs=self.num_envs,
            device=self.device,
            name="HandOver existing-hold destination approach success",
        )
        lengths["approach"] = destination_approach.shape[1]
        destination_hold_qpos = destination_approach[:, -1]
        phase_success, source_retreat = plan_named_arm_trajectory(
            self.motion_generator,
            resources.first.arm.control_part,
            source_hold_qpos,
            source_retreat_waypoints,
            lengths["retreat"],
            request.motion_policy,
            context.control_dt,
        )
        success &= normalize_success_mask(
            phase_success,
            num_envs=self.num_envs,
            device=self.device,
            name="HandOver existing-hold source retreat success",
        )
        lengths["retreat"] = source_retreat.shape[1]

        # An existing hold is already physically established.  By default,
        # preserve the observed source-hand closure until the release phase
        # instead of commanding a configured grasp setpoint that may be tighter
        # than the contact-supported pose.
        if options.source_hand_hold == "grasp":
            source_hand_qpos = resources.first.hand_grasp_qpos
        else:
            source_hand_qpos = context.last_qpos[
                :, list(resources.first.hand.joint_ids)
            ]
        destination_hand_qpos = context.last_qpos[
            :, list(resources.second.hand.joint_ids)
        ]

        segment_values: list[tuple[str, torch.Tensor]] = [
            (
                "transfer",
                self._assemble_segment(
                    context,
                    source_transfer,
                    repeat_qpos(destination_start_qpos, lengths["transfer"]),
                    repeat_qpos(source_hand_qpos, lengths["transfer"]),
                    interpolate_hand_qpos(
                        destination_hand_qpos,
                        resources.second.hand_open_qpos,
                        n_waypoints=lengths["transfer"],
                    ),
                    resources.first,
                    resources.second,
                ),
            ),
            (
                "receive_approach",
                self._assemble_segment(
                    context,
                    repeat_qpos(source_hold_qpos, lengths["approach"]),
                    destination_approach,
                    repeat_qpos(source_hand_qpos, lengths["approach"]),
                    repeat_qpos(resources.second.hand_open_qpos, lengths["approach"]),
                    resources.first,
                    resources.second,
                ),
            ),
            (
                "receive_close",
                self._assemble_segment(
                    context,
                    repeat_qpos(source_hold_qpos, lengths["close"]),
                    repeat_qpos(destination_hold_qpos, lengths["close"]),
                    repeat_qpos(source_hand_qpos, lengths["close"]),
                    interpolate_hand_qpos(
                        resources.second.hand_open_qpos,
                        resources.second.hand_grasp_qpos,
                        n_waypoints=lengths["close"],
                    ),
                    resources.first,
                    resources.second,
                ),
            ),
        ]
        if lengths["hold"]:
            segment_values.append(
                (
                    "receive_hold",
                    self._assemble_segment(
                        context,
                        repeat_qpos(source_hold_qpos, lengths["hold"]),
                        repeat_qpos(destination_hold_qpos, lengths["hold"]),
                        repeat_qpos(source_hand_qpos, lengths["hold"]),
                        repeat_qpos(resources.second.hand_grasp_qpos, lengths["hold"]),
                        resources.first,
                        resources.second,
                    ),
                )
            )
        segment_values.extend(
            (
                (
                    "handover_release",
                    self._assemble_segment(
                        context,
                        repeat_qpos(source_hold_qpos, lengths["release"]),
                        repeat_qpos(destination_hold_qpos, lengths["release"]),
                        interpolate_hand_qpos(
                            source_hand_qpos,
                            resources.first.hand_open_qpos,
                            n_waypoints=lengths["release"],
                        ),
                        repeat_qpos(
                            resources.second.hand_grasp_qpos, lengths["release"]
                        ),
                        resources.first,
                        resources.second,
                    ),
                ),
                (
                    "source_retreat",
                    self._assemble_segment(
                        context,
                        source_retreat,
                        repeat_qpos(destination_hold_qpos, lengths["retreat"]),
                        repeat_qpos(resources.first.hand_open_qpos, lengths["retreat"]),
                        repeat_qpos(
                            resources.second.hand_grasp_qpos, lengths["retreat"]
                        ),
                        resources.first,
                        resources.second,
                    ),
                ),
            )
        )
        return success, dict(segment_values), policy_batching

    @staticmethod
    def _source_retreat_waypoints(
        source_exchange_eef: torch.Tensor,
        destination_grasp: torch.Tensor,
        *,
        source_fallback: torch.Tensor,
        destination_fallback: torch.Tensor,
        retreat_distance: float,
        lift_height: float,
    ) -> torch.Tensor:
        """Retrace the source grasp approach before lifting its open TCP.

        Moving along the line between the two TCP origins is not generally a
        valid withdrawal direction: for a top grasp it sweeps the open source
        fingers sideways through the transferred object.  TCP ``-z`` is the
        inverse of the source grasp approach, so intermediate Cartesian
        waypoints on that ray clear the fingers before adding world-up
        clearance.  Root separation remains only a degenerate-pose fallback.
        """
        if source_exchange_eef.shape != destination_grasp.shape:
            raise ValueError(
                "Source exchange and destination grasp poses must have matching "
                "shapes."
            )
        if source_fallback.shape != source_exchange_eef.shape:
            raise ValueError("Source fallback poses must match exchange poses.")
        if destination_fallback.shape != destination_grasp.shape:
            raise ValueError("Destination fallback poses must match grasp poses.")

        direction = -source_exchange_eef[:, :3, 2]
        fallback = source_fallback[:, :3, 3] - destination_fallback[:, :3, 3]
        fallback[:, 2] = 0.0
        direction_norm = torch.linalg.vector_norm(direction, dim=1, keepdim=True)
        fallback_norm = torch.linalg.vector_norm(fallback, dim=1, keepdim=True)
        direction = torch.where(
            direction_norm > 1.0e-6,
            direction,
            torch.where(
                fallback_norm > 1.0e-6,
                fallback,
                direction.new_tensor([1.0, 0.0, 0.0]).expand_as(direction),
            ),
        )
        direction = direction / torch.linalg.vector_norm(
            direction, dim=1, keepdim=True
        ).clamp_min(1.0e-6)

        retreat_fractions = source_exchange_eef.new_tensor([1.0 / 3.0, 2.0 / 3.0, 1.0])
        retreat = source_exchange_eef[:, None].repeat(1, 3, 1, 1)
        retreat[:, :, :3, 3] += (
            direction[:, None] * retreat_fractions[None, :, None] * retreat_distance
        )
        lifted = retreat[:, -1:].repeat(1, 2, 1, 1)
        lifted[:, :, 2, 3] += lifted.new_tensor([0.5, 1.0])[None] * lift_height
        return torch.cat((retreat, lifted), dim=1)

    @staticmethod
    def _same_object(
        requested: object,
        held: HeldObjectState,
    ) -> bool:
        """Return whether semantic object identity matches a held relation."""
        requested_entity_id = getattr(requested, "entity_id", None)
        held_entity_id = held.semantics.entity_id
        if requested_entity_id is not None and held_entity_id is not None:
            return requested_entity_id == held_entity_id
        requested_entity = getattr(requested, "entity", None)
        held_entity = held.semantics.entity
        if requested_entity is not None and held_entity is not None:
            return requested_entity is held_entity
        requested_label = getattr(requested, "label", None)
        return bool(requested_label) and requested_label == held.semantics.label

    @staticmethod
    def _compute_existing_hold_segment_lengths(
        sample_count: int,
        options: HandOverOptions,
    ) -> dict[str, int]:
        """Split one existing-hold transfer into motion and hand phases."""
        close = max(2, options.hand_interp_steps)
        release = max(2, options.hand_interp_steps)
        hold = options.hold_steps
        retreat = max(2, options.retreat_steps)
        reserved = close + release + retreat
        remaining = sample_count - reserved
        if remaining < 4:
            raise ValueError(
                "Not enough HandOver waypoints for an existing held-object "
                "transfer; increase sample_count or reduce hand phases."
            )
        transfer = max(2, remaining // 2)
        approach = remaining - transfer
        if approach < 2:
            raise ValueError(
                "Not enough HandOver waypoints for the receiving approach."
            )
        return {
            "transfer": transfer,
            "approach": approach,
            "close": close,
            "hold": hold,
            "release": release,
            "retreat": retreat,
        }

    def _plan_direction(
        self,
        context: PlanningContext,
        request: ResolvedSkillRequest[HandOverGoal, HandOverOptions],
        affordance: AntipodalAffordance,
        object_pose: torch.Tensor,
        obj_longest_axis: torch.Tensor,
        final_object_pose: torch.Tensor,
        handover_root_pose: torch.Tensor,
        receive_root_pose: torch.Tensor,
        handover: _Participant,
        receive: _Participant,
        segment_lengths: dict[str, int],
        active_mask: torch.Tensor,
        *,
        selected_grasps: tuple[AffordanceSample, AffordanceSample] | None = None,
    ) -> _DirectionalPlan:
        """Plan one concrete handover-arm to receiving-arm assignment.

        The pickup grasp is sampled on the observed object pose, whereas the
        receiving grasp is sampled on the predicted pose after lift and middle
        transfer. Pickup is diagonal in vertical mode and downward in horizontal
        mode; receiving approaches from its TCP side. The two grasps use opposite
        ends of the SVD-derived longest object axis.
        """
        requested_lengths = segment_lengths
        segment_lengths = dict(requested_lengths)
        options = request.skill_options
        state = context
        start_qpos = state.last_qpos.to(device=self.device, dtype=torch.float32)
        handover_start_qpos = start_qpos[:, list(handover.arm.joint_ids)]
        handover_start_eef = self.robot.compute_fk(
            qpos=handover_start_qpos,
            name=handover.arm.control_part,
            to_matrix=True,
            env_ids=context.env_ids,
        )
        receive_start_qpos = start_qpos[:, list(receive.arm.joint_ids)]
        receive_start_eef = self.robot.compute_fk(
            qpos=receive_start_qpos,
            name=receive.arm.control_part,
            to_matrix=True,
            env_ids=context.env_ids,
        )

        # SVD axes have arbitrary sign. Selecting the sign whose projected end
        # points toward the pickup TCP makes the physical choice sign-invariant;
        # the receiving arm always takes the opposite projected end.
        handover_is_positive_part = (
            torch.sum(
                (handover_start_eef[:, :3, 3] - object_pose[:, :3, 3])
                * obj_longest_axis,
                dim=1,
            )
            >= 0.0
        )
        lifted_object_pose = object_pose.clone()
        lifted_object_pose[:, 2, 3] += options.lift_height
        middle_object_pose = self._middle_object_pose(
            lifted_object_pose,
            handover_root_pose,
            receive_root_pose,
        )
        (handover_direction, handover_direction_valid), (
            receive_direction,
            receive_direction_valid,
        ) = self._grasp_approaches(
            options,
            obj_longest_axis,
            object_pose,
            middle_object_pose,
            handover_root_pose,
            handover_start_eef,
            receive_start_eef,
        )
        handover_sample = (
            selected_grasps[0]
            if selected_grasps is not None
            else self._resolve_grasp(
                affordance,
                object_pose,
                handover_direction,
                handover.hand.target_id,
                hand_commands=(handover.hand_open_qpos, handover.hand_grasp_qpos),
                obj_longest_axis=obj_longest_axis,
                is_positive_part=handover_is_positive_part,
                arm=handover.arm,
                start_eef=handover_start_eef,
                tcp_tolerance_deg=options.pickup_approach_tolerance_deg,
                retract=options.grasp_retract_distance,
                pre_grasp_distance=options.pre_grasp_distance,
                follow_targets=(lifted_object_pose, middle_object_pose),
                context=context,
                sample_key=(request.invocation_id or self.skill_id) + ":pickup_grasp",
                least_motion_within_pair=options.pickup_prefer_least_joint_motion_within_pair,
            )
        )
        handover_grasp_success = handover_sample.success
        handover_grasp = handover_sample.poses
        if "validated_cache" not in handover_sample.metadata:
            handover_grasp = find_symmetric_nearest_xpos(
                handover_grasp, handover_start_eef
            )
            if options.grasp_retract_distance:
                handover_grasp = translate_pose_world(
                    handover_grasp,
                    -handover_grasp[:, :3, 2] * options.grasp_retract_distance,
                )
        handover_pre_grasp = translate_pose_world(
            handover_grasp,
            -handover_grasp[:, :3, 2] * options.pre_grasp_distance,
        )
        handover_object_to_eef = torch.bmm(pose_inv(object_pose), handover_grasp)

        handover_lift_eef = torch.bmm(
            lifted_object_pose,
            handover_object_to_eef,
        )
        handover_middle_eef = torch.bmm(
            middle_object_pose,
            handover_object_to_eef,
        )
        # From the grasp waypoint through lift and transfer, only translation
        # may change. Pinning the rotations explicitly also avoids numerical
        # drift from the object/EFF transform multiplications.
        handover_lift_eef[:, :3, :3] = handover_grasp[:, :3, :3]
        handover_middle_eef[:, :3, :3] = handover_grasp[:, :3, :3]

        receive_targets = ()
        if options.release_at_target:
            placed = final_object_pose.clone()
            placed[:, :3, :3] = middle_object_pose[:, :3, :3]
            above = placed.clone()
            above[:, 2, 3] = middle_object_pose[:, 2, 3]
            receive_targets = (above, placed)
        receive_sample = (
            selected_grasps[1]
            if selected_grasps is not None
            else self._resolve_grasp(
                affordance,
                middle_object_pose,
                receive_direction,
                receive.hand.target_id,
                hand_commands=(receive.hand_open_qpos, receive.hand_grasp_qpos),
                obj_longest_axis=obj_longest_axis,
                is_positive_part=~handover_is_positive_part,
                arm=receive.arm,
                start_eef=receive_start_eef,
                tcp_tolerance_deg=options.receive_approach_tolerance_deg,
                retract=options.grasp_retract_distance,
                pre_grasp_distance=options.pre_grasp_distance,
                follow_targets=receive_targets,
                on_support=False,
                context=context,
                sample_key=(request.invocation_id or self.skill_id) + ":receive_grasp",
                least_motion=options.receive_prefer_least_joint_motion,
                least_motion_within_pair=options.receive_prefer_least_joint_motion_within_pair,
            )
        )
        receive_grasp_success = receive_sample.success
        receive_grasp = receive_sample.poses
        if "validated_cache" not in receive_sample.metadata:
            receive_grasp = find_symmetric_nearest_xpos(
                receive_grasp, receive_start_eef
            )
            if options.grasp_retract_distance:
                receive_grasp = translate_pose_world(
                    receive_grasp,
                    -receive_grasp[:, :3, 2] * options.grasp_retract_distance,
                )

        receive_pre_grasp = translate_pose_world(
            receive_grasp,
            -receive_grasp[:, :3, 2] * options.pre_grasp_distance,
        )
        receive_object_to_eef = torch.bmm(
            pose_inv(middle_object_pose),
            receive_grasp,
        )
        lowering_direction_valid = torch.ones(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )
        receive_above_eef: torch.Tensor | None = None
        receive_final_eef: torch.Tensor | None = None
        if options.release_at_target:
            above_object_pose, placed_object_pose = receive_targets
            lowering_direction_valid = (
                above_object_pose[:, 2, 3] - placed_object_pose[:, 2, 3] > 1.0e-6
            )
            receive_above_eef = torch.bmm(above_object_pose, receive_object_to_eef)
            receive_final_eef = torch.bmm(placed_object_pose, receive_object_to_eef)
            # Likewise, receiving-grasp through final lowering reuses the same EEF
            # rotation and changes translation only.
            receive_above_eef[:, :3, :3] = receive_grasp[:, :3, :3]
            receive_final_eef[:, :3, :3] = receive_grasp[:, :3, :3]
        self._report_waypoint_failure(
            context,
            "pickup_grasp",
            active_mask & ~handover_grasp_success,
            "no finite grasp candidate on the pickup-side object end for arm "
            f"{handover.arm.control_part!r}",
        )
        self._report_waypoint_failure(
            context,
            "pickup_approach_direction",
            active_mask & ~handover_direction_valid,
            "source approach origin and observed object position have no horizontal "
            f"separation for arm {handover.arm.control_part!r}",
        )
        self._report_waypoint_failure(
            context,
            "receive_approach_direction",
            active_mask & ~receive_direction_valid,
            "receive TCP and predicted object position have no horizontal "
            f"separation for arm {receive.arm.control_part!r}",
        )
        self._report_waypoint_failure(
            context,
            "receive_grasp",
            active_mask & ~receive_grasp_success,
            "no finite grasp candidate on the opposite object end for arm "
            f"{receive.arm.control_part!r}",
        )
        if options.release_at_target:
            self._report_waypoint_failure(
                context,
                "target_final",
                active_mask & ~lowering_direction_valid,
                "final target is not below the horizontal-transfer height",
            )

        success = (
            handover_direction_valid
            & handover_grasp_success
            & receive_direction_valid
            & receive_grasp_success
            & lowering_direction_valid
        )
        # Export the pre-grasp as an explicit phase boundary. Spatial
        # expansion may vary the empty-hand approach, while the final reach
        # and every subsequent grasp/held-object motion stay exact.
        pickup_approach_targets = self._approach_keyframes(
            handover_start_eef, handover_pre_grasp, options
        )
        phase_success, pickup_approach = plan_named_arm_trajectory(
            self.motion_generator,
            handover.arm.control_part,
            handover_start_qpos,
            pickup_approach_targets,
            segment_lengths["pickup_approach"],
            request.motion_policy,
            context.control_dt,
        )
        pickup_approach_success = normalize_success_mask(
            phase_success,
            num_envs=self.num_envs,
            device=self.device,
            name="HandOver pickup-approach success",
        )
        self._report_phase_failure(
            context,
            phase_name="pickup_approach",
            waypoint_names=("pickup_pre_grasp",),
            target_poses=handover_pre_grasp[:, None],
            start_qpos=handover_start_qpos,
            arm=handover.arm,
            failed_mask=active_mask & ~pickup_approach_success,
        )
        success &= pickup_approach_success
        segment_lengths["pickup_approach"] = pickup_approach.shape[1]
        phase_success, pickup_reach = plan_named_arm_trajectory(
            self.motion_generator,
            handover.arm.control_part,
            pickup_approach[:, -1],
            handover_grasp[:, None],
            segment_lengths["pickup_reach"] + 1,
            request.motion_policy,
            context.control_dt,
        )
        pickup_reach_success = normalize_success_mask(
            phase_success,
            num_envs=self.num_envs,
            device=self.device,
            name="HandOver pickup-reach success",
        )
        self._report_phase_failure(
            context,
            phase_name="pickup_reach",
            waypoint_names=("pickup_grasp",),
            target_poses=handover_grasp[:, None],
            start_qpos=pickup_approach[:, -1],
            arm=handover.arm,
            failed_mask=active_mask & ~pickup_reach_success,
        )
        success &= pickup_reach_success
        # The pre-grasp sample already belongs to pickup_approach. Removing
        # this duplicate retains the configured total sample budget.
        pickup_reach = pickup_reach[:, 1:]
        segment_lengths["pickup_reach"] = pickup_reach.shape[1]
        handover_grasp_qpos = pickup_reach[:, -1]

        pickup_transport_targets = torch.stack(
            [handover_lift_eef, handover_middle_eef], dim=1
        )
        receive_approach_targets = torch.cat(
            [
                self._approach_keyframes(receive_start_eef, receive_pre_grasp, options),
                receive_grasp[:, None],
            ],
            dim=1,
        )
        paired_transfer = None
        policy_batching = None
        if request.motion_policy.strategy == "motion_gen":
            # Both requests are ready: the receiving target is derived from the
            # requested exchange pose, not the source planner's output. Their
            # execution stages below remain ordered transfer then approach.
            paired_transfer, policy_batching = plan_named_arm_trajectories(
                self.motion_generator,
                {
                    handover.arm.control_part: (
                        handover_grasp_qpos,
                        pickup_transport_targets,
                        segment_lengths["pickup_transport"],
                    ),
                    receive.arm.control_part: (
                        receive_start_qpos,
                        receive_approach_targets,
                        segment_lengths["receive_approach"],
                    ),
                },
                request.motion_policy,
                context.control_dt,
            )
            phase_success, pickup_transport = paired_transfer[handover.arm.control_part]
        else:
            phase_success, pickup_transport = plan_named_arm_trajectory(
                self.motion_generator,
                handover.arm.control_part,
                handover_grasp_qpos,
                pickup_transport_targets,
                segment_lengths["pickup_transport"],
                request.motion_policy,
                context.control_dt,
            )
        pickup_transport_success = normalize_success_mask(
            phase_success,
            num_envs=self.num_envs,
            device=self.device,
            name="HandOver pickup-transport success",
        )
        self._report_phase_failure(
            context,
            phase_name="pickup_transport",
            waypoint_names=("pickup_lift", "handover_middle"),
            target_poses=pickup_transport_targets,
            start_qpos=handover_grasp_qpos,
            arm=handover.arm,
            failed_mask=active_mask & ~pickup_transport_success,
        )
        success &= pickup_transport_success
        segment_lengths["pickup_transport"] = pickup_transport.shape[1]
        handover_middle_qpos = pickup_transport[:, -1]

        if paired_transfer is not None:
            phase_success, receive_approach = paired_transfer[receive.arm.control_part]
        else:
            phase_success, receive_approach = plan_named_arm_trajectory(
                self.motion_generator,
                receive.arm.control_part,
                receive_start_qpos,
                receive_approach_targets,
                segment_lengths["receive_approach"],
                request.motion_policy,
                context.control_dt,
            )
        receive_approach_success = normalize_success_mask(
            phase_success,
            num_envs=self.num_envs,
            device=self.device,
            name="HandOver receive-approach success",
        )
        self._report_phase_failure(
            context,
            phase_name="receive_approach",
            waypoint_names=("receive_pre_grasp", "receive_grasp"),
            target_poses=receive_approach_targets[:, -2:],
            start_qpos=receive_start_qpos,
            arm=receive.arm,
            failed_mask=active_mask & ~receive_approach_success,
        )
        success &= receive_approach_success
        segment_lengths["receive_approach"] = receive_approach.shape[1]
        receive_grasp_qpos = receive_approach[:, -1]

        source_retreat_waypoints = self._source_retreat_waypoints(
            handover_middle_eef,
            receive_grasp,
            source_fallback=handover_middle_eef,
            destination_fallback=receive_grasp,
            retreat_distance=options.retreat_distance,
            lift_height=options.lift_height,
        )
        if options.release_at_target:
            # Withdrawal clears the source fingers before placement. A second
            # world-up lift is unnecessary here and can exceed arm reach.
            source_retreat_waypoints = source_retreat_waypoints[:, :3]
        phase_success, source_retreat = plan_named_arm_trajectory(
            self.motion_generator,
            handover.arm.control_part,
            handover_middle_qpos,
            source_retreat_waypoints,
            segment_lengths["source_retreat"],
            request.motion_policy,
            context.control_dt,
        )
        source_retreat_success = normalize_success_mask(
            phase_success,
            num_envs=self.num_envs,
            device=self.device,
            name="HandOver source-retreat success",
        )
        self._report_phase_failure(
            context,
            phase_name="source_retreat",
            waypoint_names=(
                (
                    "source_withdraw_1",
                    "source_withdraw_2",
                    "source_withdraw_3",
                )
                if options.release_at_target
                else (
                    "source_withdraw_1",
                    "source_withdraw_2",
                    "source_withdraw_3",
                    "source_lift_1",
                    "source_lift_2",
                )
            ),
            target_poses=source_retreat_waypoints,
            start_qpos=handover_middle_qpos,
            arm=handover.arm,
            failed_mask=active_mask & ~source_retreat_success,
        )
        success &= source_retreat_success
        segment_lengths["source_retreat"] = source_retreat.shape[1]

        receive_place: torch.Tensor | None = None
        receive_final_qpos: torch.Tensor | None = None
        if options.release_at_target:
            assert receive_above_eef is not None and receive_final_eef is not None
            placement_targets = torch.stack(
                [receive_above_eef, receive_final_eef], dim=1
            )
            phase_success, receive_place = plan_named_arm_trajectory(
                self.motion_generator,
                receive.arm.control_part,
                receive_grasp_qpos,
                placement_targets,
                segment_lengths["place"],
                request.motion_policy,
                context.control_dt,
            )
            placement_success = normalize_success_mask(
                phase_success,
                num_envs=self.num_envs,
                device=self.device,
                name="HandOver placement success",
            )
            self._report_phase_failure(
                context,
                phase_name="place",
                waypoint_names=("target_above", "target_final"),
                target_poses=placement_targets,
                start_qpos=receive_grasp_qpos,
                arm=receive.arm,
                failed_mask=active_mask & ~placement_success,
            )
            success &= placement_success
            segment_lengths["place"] = receive_place.shape[1]
            receive_final_qpos = receive_place[:, -1]
            release_clearance = translate_pose_world(
                receive_final_eef,
                -receive_final_eef[:, :3, 2] * options.retreat_distance,
            )
            clear_success, receive_retreat = plan_named_arm_trajectory(
                self.motion_generator,
                receive.arm.control_part,
                receive_final_qpos,
                release_clearance[:, None],
                segment_lengths["receive_retreat"],
                request.motion_policy,
                context.control_dt,
            )
            success &= normalize_success_mask(
                clear_success,
                num_envs=self.num_envs,
                device=self.device,
                name="HandOver release-clearance success",
            )
            segment_lengths["receive_retreat"] = receive_retreat.shape[1]

        handover_start_hand = state.last_qpos[:, list(handover.hand.joint_ids)]
        receive_start_hand = state.last_qpos[:, list(receive.hand.joint_ids)]
        segments = [
            self._assemble_segment(
                state,
                pickup_approach,
                repeat_qpos(receive_start_qpos, segment_lengths["pickup_approach"]),
                interpolate_hand_qpos(
                    handover_start_hand,
                    handover.hand_open_qpos,
                    n_waypoints=segment_lengths["pickup_approach"],
                ),
                interpolate_hand_qpos(
                    receive_start_hand,
                    receive.hand_open_qpos,
                    n_waypoints=segment_lengths["pickup_approach"],
                ),
                handover,
                receive,
            ),
            self._assemble_segment(
                state,
                pickup_reach,
                repeat_qpos(receive_start_qpos, segment_lengths["pickup_reach"]),
                repeat_qpos(handover.hand_open_qpos, segment_lengths["pickup_reach"]),
                repeat_qpos(receive.hand_open_qpos, segment_lengths["pickup_reach"]),
                handover,
                receive,
            ),
            self._assemble_segment(
                state,
                repeat_qpos(handover_grasp_qpos, segment_lengths["pickup_close"]),
                repeat_qpos(receive_start_qpos, segment_lengths["pickup_close"]),
                interpolate_hand_qpos(
                    handover.hand_open_qpos,
                    handover.hand_grasp_qpos,
                    n_waypoints=segment_lengths["pickup_close"],
                ),
                repeat_qpos(receive.hand_open_qpos, segment_lengths["pickup_close"]),
                handover,
                receive,
            ),
            self._assemble_segment(
                state,
                pickup_transport,
                repeat_qpos(receive_start_qpos, segment_lengths["pickup_transport"]),
                repeat_qpos(
                    handover.hand_grasp_qpos,
                    segment_lengths["pickup_transport"],
                ),
                repeat_qpos(
                    receive.hand_open_qpos, segment_lengths["pickup_transport"]
                ),
                handover,
                receive,
            ),
            self._assemble_segment(
                state,
                repeat_qpos(handover_middle_qpos, segment_lengths["receive_approach"]),
                receive_approach,
                repeat_qpos(
                    handover.hand_grasp_qpos,
                    segment_lengths["receive_approach"],
                ),
                repeat_qpos(
                    receive.hand_open_qpos, segment_lengths["receive_approach"]
                ),
                handover,
                receive,
            ),
            self._assemble_segment(
                state,
                repeat_qpos(handover_middle_qpos, segment_lengths["receive_close"]),
                repeat_qpos(receive_grasp_qpos, segment_lengths["receive_close"]),
                repeat_qpos(handover.hand_grasp_qpos, segment_lengths["receive_close"]),
                interpolate_hand_qpos(
                    receive.hand_open_qpos,
                    receive.hand_grasp_qpos,
                    n_waypoints=segment_lengths["receive_close"],
                ),
                handover,
                receive,
            ),
            self._assemble_segment(
                state,
                repeat_qpos(handover_middle_qpos, segment_lengths["receive_hold"]),
                repeat_qpos(receive_grasp_qpos, segment_lengths["receive_hold"]),
                repeat_qpos(handover.hand_grasp_qpos, segment_lengths["receive_hold"]),
                repeat_qpos(receive.hand_grasp_qpos, segment_lengths["receive_hold"]),
                handover,
                receive,
            ),
            self._assemble_segment(
                state,
                repeat_qpos(handover_middle_qpos, segment_lengths["handover_release"]),
                repeat_qpos(receive_grasp_qpos, segment_lengths["handover_release"]),
                interpolate_hand_qpos(
                    handover.hand_grasp_qpos,
                    handover.hand_open_qpos,
                    n_waypoints=segment_lengths["handover_release"],
                ),
                repeat_qpos(
                    receive.hand_grasp_qpos,
                    segment_lengths["handover_release"],
                ),
                handover,
                receive,
            ),
        ]
        segments.append(
            self._assemble_segment(
                state,
                source_retreat,
                repeat_qpos(receive_grasp_qpos, segment_lengths["source_retreat"]),
                repeat_qpos(handover.hand_open_qpos, segment_lengths["source_retreat"]),
                repeat_qpos(receive.hand_grasp_qpos, segment_lengths["source_retreat"]),
                handover,
                receive,
            )
        )
        if options.release_at_target:
            assert receive_place is not None and receive_final_qpos is not None
            segments.extend(
                (
                    self._assemble_segment(
                        state,
                        repeat_qpos(source_retreat[:, -1], segment_lengths["place"]),
                        receive_place,
                        repeat_qpos(handover.hand_open_qpos, segment_lengths["place"]),
                        repeat_qpos(receive.hand_grasp_qpos, segment_lengths["place"]),
                        handover,
                        receive,
                    ),
                    self._assemble_segment(
                        state,
                        repeat_qpos(
                            source_retreat[:, -1],
                            segment_lengths["receive_release"],
                        ),
                        repeat_qpos(
                            receive_final_qpos,
                            segment_lengths["receive_release"],
                        ),
                        repeat_qpos(
                            handover.hand_open_qpos,
                            segment_lengths["receive_release"],
                        ),
                        interpolate_hand_qpos(
                            receive.hand_grasp_qpos,
                            receive.hand_open_qpos,
                            n_waypoints=segment_lengths["receive_release"],
                        ),
                        handover,
                        receive,
                    ),
                )
            )
        if options.release_at_target:
            segments.append(
                self._assemble_segment(
                    state,
                    repeat_qpos(
                        source_retreat[:, -1], segment_lengths["receive_retreat"]
                    ),
                    receive_retreat,
                    repeat_qpos(
                        handover.hand_open_qpos, segment_lengths["receive_retreat"]
                    ),
                    repeat_qpos(
                        receive.hand_open_qpos, segment_lengths["receive_retreat"]
                    ),
                    handover,
                    receive,
                )
            )
        trajectory = torch.cat(segments, dim=1)
        actual_lengths = {
            name: segment.shape[1]
            for name, segment in zip(segment_lengths, segments, strict=True)
        }
        if actual_lengths != segment_lengths:
            logger.log_warning(
                "HandOver planner returned segment lengths that differ from the request."
            )
        planned = _DirectionalPlan(
            success=success,
            trajectory=trajectory,
            segment_lengths=actual_lengths,
            handover_object_to_eef=handover_object_to_eef,
            handover_grasp_xpos=handover_grasp,
            receive_object_to_eef=receive_object_to_eef,
            receive_grasp_xpos=receive_grasp,
            affordance_samples={
                "pickup_grasp": {
                    **handover_sample.metadata,
                    "control_parts": [handover.arm.control_part] * self.num_envs,
                },
                "receive_grasp": {
                    **receive_sample.metadata,
                    "control_parts": [receive.arm.control_part] * self.num_envs,
                },
            },
            policy_batching=(
                {"stages": ["pickup_transport", "receive_approach"], **policy_batching}
                if policy_batching is not None
                else None
            ),
        )

        if selected_grasps is not None:
            return planned
        eligible = active_mask & handover_grasp_success & receive_grasp_success
        if context.planning_mask is not None:
            eligible &= context.planning_mask
        eligible &= (
            handover_direction_valid
            & receive_direction_valid
            & lowering_direction_valid
        )
        if not (eligible & ~planned.success).any():
            return planned
        source_alternate = validated_alternate_rows(handover_sample)
        receive_alternate = validated_alternate_rows(receive_sample)
        # Evaluate each remaining combination once on the rows that still need it.
        for switch_source, switch_receiver in (
            (True, False),
            (False, True),
            (True, True),
        ):
            retry_rows = eligible & ~planned.success
            if switch_source:
                retry_rows &= source_alternate
            if switch_receiver:
                retry_rows &= receive_alternate
            if not retry_rows.any():
                continue
            source = (
                alternate_grasp_sample(handover_sample, retry_rows)
                if switch_source
                else handover_sample
            )
            receiver = (
                alternate_grasp_sample(receive_sample, retry_rows)
                if switch_receiver
                else receive_sample
            )
            assert source is not None and receiver is not None
            retried = self._plan_direction(
                context,
                request,
                affordance,
                object_pose,
                obj_longest_axis,
                final_object_pose,
                handover_root_pose,
                receive_root_pose,
                handover,
                receive,
                requested_lengths,
                retry_rows,
                selected_grasps=(source, receiver),
            )
            restored = retried.success & retry_rows
            if restored.any():
                planned = self._merge_direction_rows(~restored, planned, retried)
        return planned

    @classmethod
    def _merge_direction_rows(
        cls,
        choose_first: torch.Tensor,
        first: _DirectionalPlan,
        second: _DirectionalPlan,
        *,
        reverse_second_roles: bool = False,
    ) -> _DirectionalPlan:
        """Adopt complete per-row motions, attachments and metadata at matching boundaries."""
        if tuple(first.segment_lengths) != tuple(second.segment_lengths):
            raise ValueError("Both HandOver plans must produce matching segment names.")
        lengths = {
            name: max(n, second.segment_lengths[name])
            for name, n in first.segment_lengths.items()
        }
        mask = choose_first[:, None, None]
        second_source_relation, second_source_grasp = (
            second.handover_object_to_eef,
            second.handover_grasp_xpos,
        )
        second_receive_relation, second_receive_grasp = (
            second.receive_object_to_eef,
            second.receive_grasp_xpos,
        )
        if reverse_second_roles:
            second_source_relation, second_receive_relation = (
                second_receive_relation,
                second_source_relation,
            )
            second_source_grasp, second_receive_grasp = (
                second_receive_grasp,
                second_source_grasp,
            )
        affordance_samples = {}
        assignment = choose_first.cpu().tolist()
        for name, first_metadata in first.affordance_samples.items():
            second_metadata = second.affordance_samples[name]
            selected_rows = [
                first_metadata if use_first else second_metadata
                for use_first in assignment
            ]
            metadata = {}
            for field in first_metadata | second_metadata:
                first_value = first_metadata.get(field)
                second_value = second_metadata.get(field)
                if not isinstance(first_value, list) and first_value == second_value:
                    metadata[field] = first_value
                    continue
                values = [source.get(field) for source in selected_rows]
                metadata[field] = [
                    value[row] if isinstance(value, list) else value
                    for row, value in enumerate(values)
                ]
            affordance_samples[name] = metadata

        return _DirectionalPlan(
            success=torch.where(choose_first, first.success, second.success),
            trajectory=torch.where(
                mask,
                cls._pad_directional_trajectory(first, lengths),
                cls._pad_directional_trajectory(second, lengths),
            ),
            segment_lengths=lengths,
            handover_object_to_eef=torch.where(
                mask, first.handover_object_to_eef, second_source_relation
            ),
            handover_grasp_xpos=torch.where(
                mask, first.handover_grasp_xpos, second_source_grasp
            ),
            receive_object_to_eef=torch.where(
                mask, first.receive_object_to_eef, second_receive_relation
            ),
            receive_grasp_xpos=torch.where(
                mask, first.receive_grasp_xpos, second_receive_grasp
            ),
            affordance_samples=affordance_samples,
            policy_batching=first.policy_batching,
        )

    @staticmethod
    def _report_waypoint_failure(
        context: PlanningContext,
        waypoint_name: str,
        failed_mask: torch.Tensor,
        reason: str,
    ) -> None:
        """Log one semantic waypoint failure with affected environment IDs."""
        if not failed_mask.any():
            return
        env_ids = context.env_ids.to(failed_mask.device)[failed_mask]
        logger.log_warning(
            f"HandOver waypoint '{waypoint_name}' failed for "
            f"env_ids={env_ids.detach().cpu().tolist()}: {reason}."
        )

    @staticmethod
    def _approach_keyframes(
        start_eef: torch.Tensor,
        pre_grasp: torch.Tensor,
        options: HandOverOptions,
    ) -> torch.Tensor:
        """Return the empty-hand approach targets ending at the pre-grasp pose."""
        if not options.approach_waypoints:
            return pre_grasp[:, None]
        return pose_line_keyframes(
            start_eef.to(pre_grasp),
            pre_grasp,
            n_waypoints=options.approach_waypoints + 1,
        )

    def _report_phase_failure(
        self,
        context: PlanningContext,
        *,
        phase_name: str,
        waypoint_names: tuple[str, ...],
        target_poses: torch.Tensor,
        start_qpos: torch.Tensor,
        arm: JointPositionTarget,
        failed_mask: torch.Tensor,
    ) -> None:
        """Identify failed waypoint IK, or report a path/collision failure."""
        if not failed_mask.any():
            return
        identified = torch.zeros_like(failed_mask)
        joint_seed = start_qpos
        try:
            for waypoint_index, waypoint_name in enumerate(waypoint_names):
                ik_success, waypoint_qpos = self.robot.compute_ik(
                    pose=target_poses[:, waypoint_index],
                    name=arm.control_part,
                    joint_seed=joint_seed,
                    env_ids=context.env_ids,
                )
                ik_success = normalize_success_mask(
                    ik_success,
                    num_envs=self.num_envs,
                    device=self.device,
                    name=f"HandOver diagnostic IK for {waypoint_name}",
                )
                waypoint_qpos = torch.as_tensor(
                    waypoint_qpos,
                    dtype=joint_seed.dtype,
                    device=self.device,
                )
                if waypoint_qpos.shape != joint_seed.shape:
                    raise ValueError(
                        "diagnostic IK returned qpos with shape "
                        f"{tuple(waypoint_qpos.shape)}, expected "
                        f"{tuple(joint_seed.shape)}"
                    )
                waypoint_failed = failed_mask & ~ik_success
                self._report_waypoint_failure(
                    context,
                    waypoint_name,
                    waypoint_failed,
                    f"IK failed for arm {arm.control_part!r}",
                )
                identified |= waypoint_failed
                joint_seed = torch.where(ik_success[:, None], waypoint_qpos, joint_seed)
        except Exception as exc:
            env_ids = context.env_ids.to(failed_mask.device)[failed_mask]
            logger.log_warning(
                f"HandOver phase '{phase_name}' failed for "
                f"arm {arm.control_part!r}, "
                f"env_ids={env_ids.detach().cpu().tolist()}, "
                "but waypoint IK "
                f"diagnostics could not run: {exc}."
            )
            return

        unresolved = failed_mask & ~identified
        if unresolved.any():
            env_ids = context.env_ids.to(unresolved.device)[unresolved]
            logger.log_warning(
                f"HandOver phase '{phase_name}' failed between waypoints "
                f"{list(waypoint_names)} for "
                f"arm {arm.control_part!r}, "
                f"env_ids={env_ids.detach().cpu().tolist()}; "
                "individual "
                "waypoint IK succeeded, so the likely cause is path or "
                "collision planning."
            )

    def _root_link_pose(
        self,
        arm: JointPositionTarget,
        env_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Read the root-link pose configured for ``arm``."""
        return arm_root_link_pose(
            self.robot,
            arm.control_part,
            env_ids,
            num_envs=self.num_envs,
            device=self.device,
        )

    def _resolve_grasp(
        self,
        affordance: AntipodalAffordance,
        object_pose: torch.Tensor,
        approach_direction: torch.Tensor,
        grasp_target_id: str,
        *,
        hand_commands: tuple[torch.Tensor, torch.Tensor],
        obj_longest_axis: torch.Tensor | None,
        is_positive_part: torch.Tensor,
        center_axis: torch.Tensor | None = None,
        middle_gap: float = 0.20,
        arm: JointPositionTarget,
        start_eef: torch.Tensor,
        pre_grasp_distance: float,
        retract: float = 0.0,
        tcp_tolerance_deg: float | None = None,
        follow_targets: tuple[torch.Tensor, ...] = (),
        on_support: bool = True,
        context: PlanningContext,
        sample_key: str,
        least_motion: bool = False,
        least_motion_within_pair: bool = False,
    ) -> AffordanceSample:
        """Sample one grasp after applying the requested object-region filter.

        End regions exclude the central ``middle_gap`` fraction of the partition-axis span.
        With ``least_motion`` the validated grasps are ranked by the arm's joint travel to the
        pre-grasp and grasp (see ``HandOverOptions.receive_prefer_least_joint_motion``).
        """
        if object_pose.shape != (self.num_envs, 4, 4):
            raise ValueError(
                "HandOver grasp object_pose must have shape "
                f"({self.num_envs}, 4, 4)."
            )
        if approach_direction.shape != (self.num_envs, 3):
            raise ValueError(
                "HandOver grasp approach_direction must have shape "
                f"({self.num_envs}, 3)."
            )
        if obj_longest_axis is not None and obj_longest_axis.shape != (
            self.num_envs,
            3,
        ):
            raise ValueError(
                f"HandOver obj_longest_axis must have shape ({self.num_envs}, 3)."
            )
        if center_axis is not None and center_axis.shape != (self.num_envs, 3):
            raise ValueError(
                f"HandOver center_axis must have shape ({self.num_envs}, 3)."
            )
        if is_positive_part.dtype != torch.bool or is_positive_part.shape != (
            self.num_envs,
        ):
            raise ValueError(
                "HandOver is_positive_part must be a bool tensor with shape "
                f"({self.num_envs},)."
            )

        generator = self.planning_services.grasp_pose_generator(grasp_target_id)
        if tcp_tolerance_deg is None:
            tcp_tolerance_deg = DEFAULT_TCP_APPROACH_TOLERANCE_DEG
        labels = validated_label_provider(generator, hand_commands, group_variants=True)
        if labels is not None:
            # Older callbacks already accept axis, positive and middle_only.
            # Some native callables do not expose a Python signature.
            supports_gap = _is_grasp_cache(labels)
            if not supports_gap:
                try:
                    inspect.signature(labels).bind_partial(middle_gap=middle_gap)
                except (TypeError, ValueError):
                    pass
                else:
                    supports_gap = True
            pool = labels(
                affordance.mesh_vertices,
                affordance.mesh_triangles,
                affordance.validation_attrs,
                object_pose,
                approach_direction,
                axis=center_axis if center_axis is not None else obj_longest_axis,
                positive=is_positive_part,
                middle_only=center_axis is not None,
                **({"middle_gap": middle_gap} if supports_gap else {}),
                tcp_tolerance_deg=tcp_tolerance_deg,
                on_support=on_support,
                pose_adjustment=handover_adjustment(retract),
            )
            if (
                not supports_gap
                and obj_longest_axis is not None
                and center_axis is None
            ):
                local, order, key = pool
                if len(local) and order.numel():
                    centers = local[order.flatten(1).clamp_min(0), :3, 3].to(
                        object_pose
                    )
                    centers = (
                        centers @ object_pose[:, :3, :3].mT
                        + object_pose[:, None, :3, 3]
                    )
                    inside = self._grasp_region_mask(
                        affordance,
                        object_pose,
                        obj_longest_axis,
                        centers,
                        positive=is_positive_part,
                        middle_only=False,
                        middle_gap=middle_gap,
                    )
                    pool = local, order.masked_fill(~inside.reshape_as(order), -1), key
            seed = context.last_qpos[:, list(arm.joint_ids)]
            motions = [target @ pose_inv(object_pose) for target in follow_targets]

            measure = least_motion or least_motion_within_pair

            def feasible(
                poses: torch.Tensor,
            ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
                approach = offset_pose(poses, -pre_grasp_distance * poses[..., :3, 2])
                result = reachable_path(
                    self.robot,
                    arm.control_part,
                    seed,
                    context.env_ids,
                    [approach, poses, *(m[:, None] @ poses for m in motions)],
                    collision_checker=self.screening_checker,
                    **({"return_joints": True} if measure else {}),
                )
                if not measure:
                    return result
                # Reuse the screening's pre-grasp and grasp solutions as ``travel``
                # would solve them.
                ok, (pre_qpos, grasp_qpos, *_) = result
                start = seed[:, None, :].to(pre_qpos)
                cost = (pre_qpos - start).abs().sum(-1) + (
                    grasp_qpos - pre_qpos
                ).abs().sum(-1)
                return ok, torch.where(ok, cost, torch.full_like(cost, torch.inf))

            def travel(poses: torch.Tensor) -> torch.Tensor:
                count = poses.shape[1]
                env_kwargs = (
                    {"env_ids": context.env_ids} if context.env_ids is not None else {}
                )
                approach = offset_pose(poses, -pre_grasp_distance * poses[..., :3, 2])
                start = seed[:, None, :].expand(-1, count, -1)
                pre_ok, pre_qpos = self.robot.compute_batch_ik(
                    pose=approach,
                    name=arm.control_part,
                    joint_seed=start,
                    **env_kwargs,
                )
                pre_qpos = pre_qpos.reshape(start.shape).to(start)
                grasp_ok, grasp_qpos = self.robot.compute_batch_ik(
                    pose=poses,
                    name=arm.control_part,
                    joint_seed=pre_qpos,
                    **env_kwargs,
                )
                grasp_qpos = grasp_qpos.reshape(start.shape).to(start)
                cost = (pre_qpos - start).abs().sum(-1) + (
                    grasp_qpos - pre_qpos
                ).abs().sum(-1)
                ok = (pre_ok & grasp_ok).reshape(cost.shape).to(cost.device)
                return torch.where(ok, cost, torch.full_like(cost, torch.inf))

            return select_ranked_grasp(
                pool,
                object_pose,
                context.env_ids,
                sample_key,
                feasible,
                sampling=context.affordance_sampling,
                approach_direction=external_label_direction(labels, approach_direction),
                tcp_tolerance_deg=tcp_tolerance_deg,
                reference_pose=lambda: start_eef,
                tie_break_cost=travel,
                side_motion_cost=travel if least_motion_within_pair else None,
                **({"motion_cost": travel} if least_motion else {}),
            )
        candidates = affordance.get_grasp_candidates(
            generator,
            object_pose,
            approach_direction,
            obj_longest_axis=obj_longest_axis,
            is_positive_part=is_positive_part,
        )
        region_axis = center_axis if center_axis is not None else obj_longest_axis
        if region_axis is not None:
            inside = self._grasp_region_mask(
                affordance,
                object_pose,
                region_axis,
                candidates.poses[..., :3, 3],
                positive=is_positive_part,
                middle_only=center_axis is not None,
                middle_gap=middle_gap,
            )
            candidates = replace(candidates, valid=candidates.valid & inside)
        aligned = tcp_approach_alignment(
            candidates.poses, approach_direction
        ) >= math.cos(math.radians(tcp_tolerance_deg))
        return affordance.sample_candidates(
            replace(candidates, valid=candidates.valid & aligned),
            sampling=context.affordance_sampling,
            env_ids=context.env_ids,
            key=sample_key,
            reference_poses=object_pose,
        )

    def _grasp_region_mask(
        self,
        affordance: AntipodalAffordance,
        object_pose: torch.Tensor,
        region_axis: torch.Tensor,
        centers: torch.Tensor,
        *,
        positive: torch.Tensor,
        middle_only: bool,
        middle_gap: float,
    ) -> torch.Tensor:
        """Keep grasp centers in the requested end region or the middle third."""
        vertices = affordance.mesh_vertices
        if vertices is None:
            raise ValueError("HandOver grasp selection requires mesh vertices.")
        axis = region_axis.to(device=self.device, dtype=torch.float32)
        axis_norm = torch.linalg.vector_norm(axis, dim=1, keepdim=True)
        if not torch.isfinite(axis).all() or (axis_norm <= 1.0e-8).any():
            raise ValueError("HandOver region axis must be finite and non-zero.")
        axis = axis / axis_norm
        vertices = vertices.to(device=self.device, dtype=torch.float32)
        world_vertices = (
            torch.matmul(vertices[None], object_pose[:, :3, :3].transpose(1, 2))
            + object_pose[:, None, :3, 3]
        )
        projections = torch.sum(world_vertices * axis[:, None], dim=2)
        low, high = torch.aminmax(projections, dim=1, keepdim=True)
        span = high - low
        if not torch.isfinite(span).all() or (span <= 1.0e-8).any():
            raise ValueError("HandOver grasp selection requires finite extent.")
        positions = torch.sum(centers * axis[:, None], dim=2)
        if middle_only:
            inside = (positions >= low + span / 3) & (positions <= high - span / 3)
        else:
            offset = positions - (low + high) / 2
            inside = (
                torch.where(positive[:, None], offset, -offset) > span * middle_gap / 2
            )
        return inside

    @staticmethod
    def _source_rows(
        options: HandOverOptions,
        object_pose: torch.Tensor,
        first_root_pose: torch.Tensor,
        second_root_pose: torch.Tensor,
    ) -> torch.Tensor:
        if options.arm_selection == "bound":
            # Semantic bindings are authoritative: ``source`` acquires and
            # ``destination`` receives.  Do not silently invert an explicit
            # request merely because the object starts nearer the other arm.
            return torch.ones(
                len(object_pose),
                dtype=torch.bool,
                device=object_pose.device,
            )
        first_distance = torch.linalg.vector_norm(
            object_pose[:, :3, 3] - first_root_pose[:, :3, 3], dim=1
        )
        second_distance = torch.linalg.vector_norm(
            object_pose[:, :3, 3] - second_root_pose[:, :3, 3], dim=1
        )
        return first_distance <= second_distance

    def _grasp_approaches(
        self,
        options: HandOverOptions,
        obj_longest_axis: torch.Tensor,
        object_pose: torch.Tensor,
        middle_object_pose: torch.Tensor,
        handover_root_pose: torch.Tensor,
        handover_start_eef: torch.Tensor,
        receive_start_eef: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        """Resolve pickup and receiver approach vectors and their validity masks."""
        vertical_mode = (
            torch.abs(obj_longest_axis[:, 2]) >= self._VERTICAL_MODE_MIN_ABS_Z
        )
        vertical_down = torch.tensor(
            [0.0, 0.0, -1.0],
            dtype=torch.float32,
            device=self.device,
        ).expand(self.num_envs, -1)

        # A dropped object can be almost directly underneath the source TCP.
        # Inside the pre-grasp clearance, use the farther arm root to keep the
        # approach on the source side instead of following the small XY offset.
        tcp_position = handover_start_eef[:, :3, 3]
        root_position = handover_root_pose[:, :3, 3]
        object_position = object_pose[:, :3, 3]
        tcp_distance = torch.linalg.vector_norm(
            tcp_position[:, :2] - object_position[:, :2], dim=1
        )
        root_distance = torch.linalg.vector_norm(
            root_position[:, :2] - object_position[:, :2], dim=1
        )
        use_root = (tcp_distance < options.pre_grasp_distance) & (
            root_distance > tcp_distance
        )
        approach_origin = torch.where(use_root[:, None], root_position, tcp_position)
        handover_diagonal, handover_diagonal_valid = (
            self._downward_diagonal_approach_direction(approach_origin, object_position)
        )
        handover_direction = torch.where(
            vertical_mode[:, None], handover_diagonal, vertical_down
        )
        handover_direction_valid = ~vertical_mode | handover_diagonal_valid

        # Apply the same mode to receiving. The object rotation is unchanged by
        # lift and middle transfer, so its world-space longest axis is unchanged.
        receive_diagonal, receive_diagonal_valid = (
            self._downward_diagonal_approach_direction(
                receive_start_eef[:, :3, 3], middle_object_pose[:, :3, 3]
            )
        )
        # Keep the receiver wrist outside the source hand's vertical envelope,
        # including for horizontal objects such as a bar or a lying can.
        receive_direction = torch.where(
            receive_diagonal_valid[:, None], receive_diagonal, vertical_down
        )
        receive_direction_valid = ~vertical_mode | receive_diagonal_valid
        return (handover_direction, handover_direction_valid), (
            receive_direction,
            receive_direction_valid,
        )

    def _preview_grasp_approaches(
        self,
        request: ResolvedSkillRequest[HandOverGoal, HandOverOptions],
        context: PlanningContext,
        *,
        from_held: bool,
    ) -> dict[str, tuple[torch.Tensor, float | None]]:
        """Resolve each hand's approach in a single deployment discovery arena."""
        options = request.skill_options
        resources = self._resolve_resources(request)
        source, receiver = resources.first, resources.second
        source_root = self._root_link_pose(source.arm, context.env_ids)
        receiver_root = self._root_link_pose(receiver.arm, context.env_ids)
        if from_held:
            direction, valid = self._downward_diagonal_approach_direction(
                receiver_root[:, :3, 3], source_root[:, :3, 3]
            )
            return {
                receiver.hand.target_id: (
                    direction[valid],
                    options.receive_approach_tolerance_deg,
                )
            }

        pose = _resolve_object_pose(
            request.goal.semantics, context, name="handover_object_pose"
        )
        if not self._source_rows(options, pose, source_root, receiver_root).item():
            source, receiver = receiver, source
            source_root, receiver_root = receiver_root, source_root
        axis = request.goal.semantics.affordance.get_object_longest_axis(
            pose, max_points=self._SURFACE_POINT_COUNT
        )
        lifted = pose.clone()
        lifted[:, 2, 3] += options.lift_height
        middle = self._middle_object_pose(lifted, source_root, receiver_root)
        start = context.last_qpos.to(device=self.device, dtype=torch.float32)
        tcp = [
            self.robot.compute_fk(
                qpos=start[:, list(arm.joint_ids)],
                name=arm.control_part,
                to_matrix=True,
                env_ids=context.env_ids,
            )
            for arm in (source.arm, receiver.arm)
        ]
        (pickup, pickup_valid), (receive, receive_valid) = self._grasp_approaches(
            options, axis, pose, middle, source_root, *tcp
        )
        return {
            source.hand.target_id: (
                pickup[pickup_valid],
                options.pickup_approach_tolerance_deg,
            ),
            receiver.hand.target_id: (
                receive[receive_valid],
                options.receive_approach_tolerance_deg,
            ),
        }

    @staticmethod
    def _downward_diagonal_approach_direction(
        start_position: torch.Tensor,
        target_position: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return horizontal approach directions tilted down by 30 degrees.

        The direction is valid only when the origin and target have nonzero
        horizontal separation; callers report the corresponding semantic
        approach waypoint when that construction is undefined.
        """
        horizontal_delta = target_position[:, :2] - start_position[:, :2]
        horizontal_norm = torch.linalg.vector_norm(horizontal_delta, dim=1)
        valid = horizontal_norm > 1.0e-6
        horizontal_unit = horizontal_delta / horizontal_norm.clamp_min(
            1.0e-6
        ).unsqueeze(1)
        direction = torch.zeros(
            (start_position.shape[0], 3),
            dtype=start_position.dtype,
            device=start_position.device,
        )
        horizontal_component = math.sin(math.pi / 3)
        vertical_component = math.sin(math.pi / 6)
        direction[:, :2] = horizontal_unit * horizontal_component
        direction[:, 2] = -vertical_component
        return direction, valid

    @staticmethod
    def _middle_object_pose(
        lifted_object_pose: torch.Tensor,
        handover_root_pose: torch.Tensor,
        receive_root_pose: torch.Tensor,
    ) -> torch.Tensor:
        """Use the root midpoint only when the two roots define a separation.

        Some humanoid assets locate both arm-chain roots at the torso origin.
        Their lifted object pose already has to lie in the shared workspace;
        choosing an arbitrary axis for coincident roots would pull it into the
        torso instead.
        """
        handover_root_position = handover_root_pose[:, :3, 3]
        receive_root_position = receive_root_pose[:, :3, 3]
        separation = torch.abs(handover_root_position - receive_root_position)
        dominant_axis = torch.argmax(separation, dim=1)
        separated = torch.linalg.vector_norm(separation, dim=1) > 1.0e-6
        root_midpoint = 0.5 * (handover_root_position + receive_root_position)
        middle = lifted_object_pose.clone()
        middle_position = middle[:, :3, 3]
        selected_midpoint = root_midpoint.gather(1, dominant_axis[:, None])
        selected_position = middle_position.gather(1, dominant_axis[:, None])
        middle_position.scatter_(
            1,
            dominant_axis[:, None],
            torch.where(separated[:, None], selected_midpoint, selected_position),
        )
        return middle

    @staticmethod
    def _pad_directional_trajectory(
        plan: _DirectionalPlan,
        segment_lengths: Mapping[str, int],
    ) -> torch.Tensor:
        """Pad corresponding phases without shifting handover boundaries."""
        if tuple(plan.segment_lengths) != tuple(segment_lengths):
            raise ValueError(
                "Both HandOver arm assignments must produce matching segment names."
            )
        offset = 0
        segments: list[torch.Tensor] = []
        for name, source_length in plan.segment_lengths.items():
            stop = offset + source_length
            segment = plan.trajectory[:, offset:stop]
            if source_length == 0:
                if segment_lengths[name] != 0:
                    raise ValueError(
                        "HandOver cannot expand an empty directional phase."
                    )
                offset = stop
                continue
            segments.append(pad_trajectory_to_length(segment, segment_lengths[name]))
            offset = stop
        if offset != plan.trajectory.shape[1]:
            raise ValueError(
                "HandOver directional segment lengths do not cover the trajectory."
            )
        return torch.cat(segments, dim=1)

    @staticmethod
    def _compute_segment_lengths(
        sample_count: int,
        options: HandOverOptions,
    ) -> dict[str, int]:
        """Split the sample budget, then add the required receive-side hold."""
        hand_count = options.hand_interp_steps
        hand_phase_count = 4 if options.release_at_target else 3
        motion_phase_count = 6 if options.release_at_target else 4
        motion_budget = sample_count - hand_phase_count * hand_count
        # Pickup needs start, pre-grasp and grasp samples; each of the other
        # motion phases needs at least its two endpoints.
        if motion_budget < 2 * motion_phase_count + 1:
            raise ValueError(
                "Not enough HandOver waypoints. Increase sample_count or decrease "
                "hand_interp_steps."
            )
        motion_counts = [motion_budget // motion_phase_count] * motion_phase_count
        for index in range(motion_budget % motion_phase_count):
            motion_counts[index] += 1
        approach_count = (motion_counts[0] + 1) // 2
        result = {
            "pickup_approach": approach_count,
            "pickup_reach": motion_counts[0] - approach_count,
            "pickup_close": hand_count,
            "pickup_transport": motion_counts[1],
            "receive_approach": motion_counts[2],
            "receive_close": hand_count,
            "receive_hold": options.hold_steps,
            "handover_release": hand_count,
        }
        result["source_retreat"] = motion_counts[3]
        if options.release_at_target:
            result.update(
                {
                    "place": motion_counts[4],
                    "receive_release": hand_count,
                    "receive_retreat": motion_counts[5],
                }
            )
        return result

    @staticmethod
    def _assemble_segment(
        state: PlanningContext,
        handover_arm_trajectory: torch.Tensor,
        receive_arm_trajectory: torch.Tensor,
        handover_hand_trajectory: torch.Tensor,
        receive_hand_trajectory: torch.Tensor,
        handover: _Participant,
        receive: _Participant,
    ) -> torch.Tensor:
        """Embed both arm and hand paths in the full robot joint order."""
        return assemble_full_robot_trajectory(
            state.last_qpos,
            (
                (handover.arm.joint_ids, handover_arm_trajectory),
                (receive.arm.joint_ids, receive_arm_trajectory),
                (handover.hand.joint_ids, handover_hand_trajectory),
                (receive.hand.joint_ids, receive_hand_trajectory),
            ),
        )


__all__ = ["HandOver", "HandOverGoal", "HandOverOptions"]
