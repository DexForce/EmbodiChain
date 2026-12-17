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

"""MoveHeldObject atomic skill implementation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import ClassVar

import torch

from embodichain.lab.sim.atomic_skills.primitives._helpers import (
    arm_qpos_from_state,
    require_shared_task_state_key,
)
from embodichain.lab.sim.atomic_skills.bindings import JointPositionTarget
from embodichain.lab.sim.atomic_skills.control import (
    GRASP_COMMAND,
    JointPositionCommand,
)
from embodichain.lab.sim.atomic_skills.core import AtomicSkill
from embodichain.lab.sim.atomic_skills.effects import StateDelta
from embodichain.lab.sim.atomic_skills.goals import (
    PoseGoalValue,
    resolve_pose_goal,
    validate_pose_goal,
)
from embodichain.lab.sim.atomic_skills.invocation import (
    SkillOptions,
    ResolvedSkillRequest,
)
from embodichain.lab.sim.atomic_skills.nominal import NominalMotionSource
from embodichain.lab.sim.atomic_skills.plans import SkillPlan, PlannerDiagnostics
from embodichain.lab.sim.motion.planners.utils import PlanResult
from embodichain.lab.sim.atomic_skills.requirements import (
    CARTESIAN_POSE_CAPABILITY,
    FORWARD_KINEMATICS_CAPABILITY,
    SkillBindingContract,
)
from embodichain.lab.sim.atomic_skills.state import PlanningContext, held_grasp_qpos
from embodichain.lab.sim.atomic_skills.trajectory_ops import (
    build_pose_plan_states,
    resolve_pose_target,
    to_full_robot_trajectory,
)
from embodichain.lab.sim.atomic_skills.primitives._binding_contracts import (
    make_manipulation_slot,
)


@dataclass(frozen=True, slots=True, eq=False)
class HeldObjectPoseGoal:
    """Desired pose for the object held by this action's control part."""

    object_target_pose: PoseGoalValue
    """Object target pose or ordered waypoints.

    Accepts ``(4, 4)``, ``(num_envs, 4, 4)`` or
    ``(num_envs, n_waypoint, 4, 4)``; every waypoint retains the held grasp.
    """

    world_yaw_free: bool = False
    """Permit world-Z yaw changes at the final waypoint, retaining its position.

    Intermediate waypoints remain exact. Planning tries the nominal heading
    first, then seven 45-degree heading alternatives; each complete path must
    pass the motion generator's normal checks. This is not an exhaustive search.
    """

    object_id: str | None = field(default=None, kw_only=True)
    """Optional exact held-object identity and retained-attachment effect.

    Named goals reject another held object before planning and request terminal
    effect verification without changing its verified attachment transform.
    Omission retains the existing effectless transport contract.
    """

    def __post_init__(self) -> None:
        if type(self.world_yaw_free) is not bool:
            raise TypeError("world_yaw_free must be a boolean.")
        if self.object_id is not None and (
            type(self.object_id) is not str
            or not self.object_id
            or self.object_id != self.object_id.strip()
        ):
            raise ValueError("object_id must be an exact non-empty identifier or None.")
        validate_pose_goal(
            self.object_target_pose,
            "object_target_pose",
            allow_waypoints=True,
        )


@dataclass(frozen=True, slots=True, eq=False)
class MoveHeldObjectOptions(SkillOptions):
    """Per-invocation held-object transport behavior."""

    verified_terminal_object_to_eef: torch.Tensor | None = None
    """Optional measured terminal relation for a demonstrated in-hand pivot."""

    def __post_init__(self) -> None:
        pose = self.verified_terminal_object_to_eef
        if pose is not None:
            validate_pose_goal(
                pose, "verified_terminal_object_to_eef", allow_waypoints=False
            )
            if not isinstance(pose, torch.Tensor) or pose.shape != (4, 4):
                raise ValueError("verified terminal relation must be one SE(3) tensor")
            object.__setattr__(self, "verified_terminal_object_to_eef", pose.clone())


class MoveHeldObject(AtomicSkill[HeldObjectPoseGoal, MoveHeldObjectOptions]):
    """Move the held object through exact target poses with a closed hand.

    Requested orientations are exact unless final world yaw is explicitly free.
    Callers that need a
    transport orientation must encode it in :class:`HeldObjectPoseGoal`; this
    action never substitutes an implicit end-effector orientation.
    """

    skill_id: ClassVar[str] = "move_held_object"
    GoalType: ClassVar[type] = HeldObjectPoseGoal
    OptionsType: ClassVar[type] = MoveHeldObjectOptions
    binding_contract: ClassVar[SkillBindingContract] = SkillBindingContract(
        slots=(
            make_manipulation_slot(
                "primary",
                motion_capabilities=frozenset(
                    {
                        CARTESIAN_POSE_CAPABILITY,
                        FORWARD_KINEMATICS_CAPABILITY,
                    }
                ),
                grasp_commands={GRASP_COMMAND: JointPositionCommand},
            ),
        ),
    )

    def _plan_from_nominal(
        self,
        request: ResolvedSkillRequest[HeldObjectPoseGoal, MoveHeldObjectOptions],
        context: PlanningContext,
        nominal_source: NominalMotionSource,
    ) -> SkillPlan:
        """Assemble externally supplied held-object transport."""
        target = self.require_goal(request)
        self._validate_named_hold(request, context)
        motion = self._validate_nominal_motion(
            request, context, nominal_source, segments=("transport",)
        )
        if not motion.success.any():
            return self.failed_plan(
                request, context, message="External transport motion failed."
            )
        arm = request.binding.endpoint("primary", "motion")
        hand = request.binding.endpoint("primary", "grasp")
        endpoint = arm.require_target(JointPositionTarget)
        hand_target = hand.require_target(JointPositionTarget)
        key = require_shared_task_state_key(
            arm, hand, participant="MoveHeldObject primary participant"
        )
        held = context.get_held_object(key)
        if held is None:
            raise ValueError("external transport requires a held object")
        eligible = context.task.exclusive_held_object_mask(key)
        if not eligible.all():
            return self.failed_plan(
                request,
                context,
                message="Held object is not exclusive to the control part.",
            )
        goal = resolve_pose_target(
            resolve_pose_goal(
                target.object_target_pose, context, name="object_target_pose"
            ),
            num_envs=context.batch_size,
            device=self.device,
        )
        if goal.ndim == 4:
            if goal.shape[1] != 1:
                raise ValueError(
                    "external transport requires a single target pose; "
                    "ordered waypoints are unsupported"
                )
            goal = goal[:, 0]
        relation = held.object_to_eef.to(goal)
        if relation.ndim == 2:
            relation = relation.unsqueeze(0)
        self._validate_nominal_anchor(
            motion.trajectory,
            index=motion.trajectory.waypoint_count - 1,
            endpoint=endpoint,
            target=goal @ relation,
        )
        grasp_command = hand.joint_positions(
            GRASP_COMMAND,
            num_envs=context.batch_size,
            device=self.device,
            dtype=context.robot.qpos.dtype,
        )
        grasp_command = held_grasp_qpos(held, hand_target.joint_ids, grasp_command)
        hand_path = motion.trajectory.positions[:, :, list(hand_target.joint_ids)]
        if not torch.allclose(
            hand_path, grasp_command[:, None, :].expand_as(hand_path), atol=1e-5, rtol=0
        ):
            raise ValueError(
                "external transport must preserve the configured grasp command"
            )
        return self.build_plan(
            request,
            context,
            success=motion.success & eligible,
            trajectory=motion.trajectory,
            expected_effects=(
                StateDelta(held_object_updates={key: held})
                if target.object_id is not None
                else None
            ),
            segment_lengths=dict(motion.segment_lengths),
            replannable=False,
            diagnostics=PlannerDiagnostics(
                backend="external_nominal", metadata=motion.provenance()
            ),
        )

    def _plan(
        self,
        request: ResolvedSkillRequest[HeldObjectPoseGoal, MoveHeldObjectOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        """Plan exact object-space transport without changing the attachment."""
        target = request.goal
        self._validate_named_hold(request, context)
        options = request.skill_options
        binding = request.binding
        motion = binding.endpoint("primary", "motion")
        grasp = binding.endpoint("primary", "grasp")
        motion_target = motion.require_target(JointPositionTarget)
        grasp_target = grasp.require_target(JointPositionTarget)
        task_state_key = require_shared_task_state_key(
            motion,
            grasp,
            participant="MoveHeldObject primary participant",
        )
        control_part = motion_target.control_part
        arm_joint_ids = list(motion_target.joint_ids)
        hand_joint_ids = list(grasp_target.joint_ids)
        state = context
        held_object = state.get_held_object(task_state_key)
        if held_object is None:
            raise ValueError(
                "MoveHeldObject requires an object held by task-state resource "
                f"{task_state_key!r} - run PickUp first."
            )
        eligible = context.task.exclusive_held_object_mask(task_state_key)
        if not eligible.any():
            return self.failed_plan(
                request,
                context,
                message="Held object is not exclusive to the control part.",
            )
        object_target_pose = resolve_pose_target(
            resolve_pose_goal(
                target.object_target_pose,
                context,
                name="object_target_pose",
            ),
            num_envs=self.num_envs,
            device=self.device,
        )
        start_arm_qpos = arm_qpos_from_state(state, arm_joint_ids)
        object_to_eef = held_object.object_to_eef.to(
            device=self.device, dtype=torch.float32
        )
        if object_to_eef.shape == (4, 4):
            object_to_eef = object_to_eef.unsqueeze(0).repeat(self.num_envs, 1, 1)
        if object_target_pose.ndim == 4:
            object_to_eef = object_to_eef.unsqueeze(1)
        motion_options = request.motion_policy.to_motion_gen_options(
            start_qpos=start_arm_qpos,
            control_part=control_part,
            interpolation_dt=context.control_dt,
        )

        def plan_target(poses: torch.Tensor) -> PlanResult:
            return self.motion_generator.generate(
                build_pose_plan_states(torch.matmul(poses, object_to_eef)),
                options=motion_options,
            )

        result = plan_target(object_target_pose)
        assert isinstance(result.success, torch.Tensor)
        selected_yaws = start_arm_qpos.new_zeros(self.num_envs)
        attempts = 1
        if target.world_yaw_free:
            for fraction in (0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 1.0):
                missing = eligible & ~result.success
                if not missing.any():
                    break
                angle = math.pi * fraction
                cosine, sine = math.cos(angle), math.sin(angle)
                yaw = object_target_pose.new_tensor(
                    [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
                )
                poses = object_target_pose.clone()
                final_pose = poses[:, -1] if poses.ndim == 4 else poses
                final_pose[:, :3, :3] = yaw @ final_pose[:, :3, :3]
                candidate = plan_target(poses)
                attempts += 1
                accepted = missing & candidate.success
                if accepted.any():
                    result = _merge_yaw_paths(result, candidate, accepted)
                    selected_yaws[accepted] = angle
        if result.positions is None:
            return self.failed_plan(
                request, context, message="No feasible held-object transport path."
            )
        success = result.success & eligible

        base_qpos = state.last_qpos.clone()
        # Preserve the configured closing effort, not the contact-blocked
        # measured position, throughout held-object transport.
        fallback = grasp.joint_positions(
            GRASP_COMMAND,
            num_envs=context.batch_size,
            device=self.device,
            dtype=context.robot.qpos.dtype,
        )
        base_qpos[:, hand_joint_ids] = held_grasp_qpos(
            held_object, hand_joint_ids, fallback
        )
        _, timed = to_full_robot_trajectory(
            result,
            base_qpos=base_qpos,
            joint_ids=arm_joint_ids,
            env_ids=context.env_ids,
            control_dt=context.require_control_dt(),
        )

        terminal_held = held_object
        terminal_relation = options.verified_terminal_object_to_eef
        if terminal_relation is not None:
            terminal_held = replace(
                held_object,
                object_to_eef=terminal_relation.to(start_arm_qpos)
                .unsqueeze(0)
                .expand(context.batch_size, -1, -1)
                .clone(),
            )
        return self.build_plan(
            request,
            context,
            success=success,
            trajectory=timed,
            expected_effects=(
                StateDelta(held_object_updates={task_state_key: terminal_held})
                if target.object_id is not None
                else None
            ),
            diagnostics=(
                PlannerDiagnostics(
                    backend=self.planning_services.planner_name,
                    metadata={
                        "world_yaw_offsets_rad": selected_yaws.tolist(),
                        "yaw_plan_attempts": attempts,
                    },
                )
                if target.world_yaw_free
                else None
            ),
            segment_lengths={"transport": timed.waypoint_count},
        )

    def _validate_named_hold(
        self,
        request: ResolvedSkillRequest[HeldObjectPoseGoal, MoveHeldObjectOptions],
        context: PlanningContext,
    ) -> None:
        """Validate named input ownership before native or nominal motion planning."""
        expected = request.goal.object_id
        if expected is None:
            return
        key = require_shared_task_state_key(
            request.binding.endpoint("primary", "motion"),
            request.binding.endpoint("primary", "grasp"),
            participant="MoveHeldObject primary participant",
        )
        held = context.get_held_object(key)
        if held is None or held.semantics.entity_id != expected:
            raise ValueError(
                f"MoveHeldObject requires object {expected!r} held under resource {key!r}."
            )


def _merge_yaw_paths(
    previous: PlanResult, candidate: PlanResult, rows: torch.Tensor
) -> PlanResult:
    """Retain accepted rows while selecting newly feasible, independently timed paths."""
    assert candidate.positions is not None and candidate.dt is not None
    if previous.positions is None:
        return candidate
    assert previous.dt is not None
    count = max(previous.positions.shape[1], candidate.positions.shape[1])

    def pad_positions(value: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [value, value[:, -1:].expand(-1, count - value.shape[1], -1)], dim=1
        )

    # Zero-time terminal padding preserves each row's duration. The action
    # recomputes derivatives on the control grid in to_full_robot_trajectory.
    return PlanResult(
        success=torch.where(rows, candidate.success, previous.success),
        waypoint_indices=(
            torch.where(
                rows[:, None], candidate.waypoint_indices, previous.waypoint_indices
            )
            if candidate.waypoint_indices is not None
            and previous.waypoint_indices is not None
            else None
        ),
        positions=torch.where(
            rows[:, None, None],
            pad_positions(candidate.positions),
            pad_positions(previous.positions),
        ),
        dt=torch.where(
            rows[:, None],
            torch.nn.functional.pad(candidate.dt, (0, count - candidate.dt.shape[1])),
            torch.nn.functional.pad(previous.dt, (0, count - previous.dt.shape[1])),
        ),
    )


__all__ = [
    "HeldObjectPoseGoal",
    "MoveHeldObject",
    "MoveHeldObjectOptions",
]
