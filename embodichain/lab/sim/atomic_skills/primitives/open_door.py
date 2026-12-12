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

"""OpenDoor atomic skill implementation.

The ``examples/sim/atomic_skill/open_door.py`` example loads
``Microwave/microwave.urdf`` and resolves the ``handle_link`` target through
``door_handle_fixed_joint`` to ``door_hinge``. Its invocation requests
``MotionPolicy.sample_count=300``, ``hand_interp_steps=30``, and
``door_waypoint_count=50`` as tutorial-specific sampling overrides. The
tutorial host performs 240 final-pose updates after replay, with two physics
steps per update.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from numbers import Real
from typing import ClassVar

import torch

from embodichain.lab.sim.atomic_skills._grasp_selection import (
    grasp_commands,
    merge_grasp_trajectories,
    offset_pose,
    plan_grasp_trajectory,
    pre_grasp_pose,
    reachable_path,
    sample_link_grasp,
)
from embodichain.lab.sim.affordance.interactions import OpenDoorAffordance
from embodichain.lab.sim.motion._left_out_obstacles import (
    _collect_candidate_left_out_obstacles,
    _left_out_rows,
    _merge_left_out_rows,
    _note_kept_left_out_obstacles,
)
from embodichain.lab.sim.affordance.sampling import AffordancePoseCandidates
from embodichain.lab.sim.atomic_skills.bindings import JointPositionTarget
from embodichain.lab.sim.atomic_skills.control import (
    GRASP_COMMAND,
    OPEN_COMMAND,
    JointPositionCommand,
)
from embodichain.lab.sim.atomic_skills.core import AtomicSkill, ObjectSemantics
from embodichain.lab.sim.atomic_skills.effects import StateDelta
from embodichain.lab.sim.atomic_skills.goals import (
    ObjectSkillGoal,
    PoseGoalValue,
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
    arm_qpos_from_state,
    hold_inactive_cartesian_rows,
    plan_named_arm_joint_trajectory,
    plan_named_arm_trajectory,
)
from embodichain.lab.sim.atomic_skills.requirements import (
    CARTESIAN_POSE_CAPABILITY,
    SkillBindingContract,
)
from embodichain.lab.sim.atomic_skills.state import (
    ObservedArticulationJointState,
    PlanningContext,
)
from embodichain.lab.sim.atomic_skills.trajectory_ops import (
    axis_translation_keyframes,
    interpolate_hand_qpos,
    resolve_pose_target,
    translate_pose_world,
)
from embodichain.compute.geometry import rotate_rigid_grasp

# Approach postures are scored on a path sampled this many times more densely
# than planned: a branch jump keeps its size there while a smooth path's
# largest step shrinks.
_POSTURE_SCORE_REFINEMENT = 4


@dataclass(frozen=True, slots=True, eq=False)
class OpenDoorGoal(ObjectSkillGoal):
    """Door handle and desired absolute opening state, reached in either direction."""

    target_pose: PoseGoalValue
    """Handle-link pose snapshot or late-bound scene-entity reference."""

    open_fraction: float | torch.Tensor
    """Desired hinge position normalized from its closed to open legal endpoint."""

    def __post_init__(self) -> None:
        ObjectSkillGoal.__post_init__(self)
        validate_pose_goal(self.target_pose, "target_pose", allow_waypoints=False)
        if isinstance(self.open_fraction, bool) or not isinstance(
            self.open_fraction,
            (Real, torch.Tensor),
        ):
            raise TypeError("open_fraction must be a real number or torch.Tensor.")
        if isinstance(self.open_fraction, torch.Tensor):
            if self.open_fraction.dim() > 1 or self.open_fraction.numel() == 0:
                raise ValueError(
                    "open_fraction tensor must be scalar or have shape (B,)."
                )
            if not self.open_fraction.is_floating_point():
                raise TypeError("open_fraction tensor must be floating point.")
            object.__setattr__(self, "open_fraction", self.open_fraction.clone())
        else:
            object.__setattr__(self, "open_fraction", float(self.open_fraction))


# How far past a joint limit a resting hinge may read (rad).
_LIMIT_OVERSHOOT_RAD = 0.02


@dataclass(frozen=True, slots=True, eq=False)
class OpenDoorOptions(SkillOptions):
    """Per-invocation approach, interpolation, release, and retract behavior."""

    hand_interp_steps: int = 5
    """Number of waypoints used for each close/open hand segment."""

    door_waypoint_count: int = 20
    """Number of Cartesian keyframes along the handle's circular arc."""

    approach_distance: float = 0.1
    """Distance from pre-grasp to grasp along the selected TCP's +Z axis."""

    retract_distance: float = 0.1
    """Post-release retreat distance opposite the rotated approach axis."""

    joint_position_tolerance: float = 1.0e-4
    """Tolerance for legal-limit and already-satisfied comparisons in radians."""

    handle_grasp_poses: torch.Tensor | None = field(
        default=None, kw_only=True, metadata={"omit_none_from_provenance": True}
    )
    """Ordered TCP transforms in the handle link frame, shaped ``(K, 4, 4)``.

    Supply known grasps for a mounted handle whose constraints differ from
    those of a free object. Each candidate is checked against the observed
    hinge path. Omit to sample with the installed grasp generator.
    """

    approach_ik_seeds: int = field(
        default=0, kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Extra approach postures tried, spread over the last arm joint's range.

    The approach posture fixes the IK branch that the straight reach, the hinge
    arc and the retreat must then follow continuously; near a singular posture
    that path can jump between branches however densely it is sampled. ``0``
    keeps the posture solved from the start state. Otherwise that posture and
    one per seed, each solved with the last arm joint held at an evenly spaced
    value within its limits, are scored by the largest joint step of the
    continuous path through those three phases at four times the planned
    sample density. Each environment keeps the posture with the smallest step,
    the start-state posture on ties, and plans its approach to it in joint
    space. This option requires continuous batch IK support. A posture whose
    path fails IK is never selected.
    """

    def __post_init__(self) -> None:
        if self.handle_grasp_poses is not None:
            from .pick_up import _validate_single_se3

            poses = self.handle_grasp_poses
            if (
                not isinstance(poses, torch.Tensor)
                or poses.ndim != 3
                or poses.shape[1:] != (4, 4)
                or not len(poses)
            ):
                raise ValueError(
                    "handle_grasp_poses must have shape (K, 4, 4) with K > 0."
                )
            for transform in poses:
                _validate_single_se3(transform, "handle_grasp_poses")
            object.__setattr__(self, "handle_grasp_poses", poses.clone())
        if self.hand_interp_steps < 1:
            raise ValueError("hand_interp_steps must be at least 1.")
        if type(self.approach_ik_seeds) is not int or self.approach_ik_seeds < 0:
            raise ValueError("approach_ik_seeds must be a non-negative integer.")
        if self.door_waypoint_count < 1:
            raise ValueError("door_waypoint_count must be at least 1.")
        if not math.isfinite(self.approach_distance):
            raise ValueError("approach_distance must be finite.")
        if self.approach_distance < 0.0:
            raise ValueError("approach_distance must be non-negative.")
        if not math.isfinite(self.retract_distance):
            raise ValueError("retract_distance must be finite.")
        if self.retract_distance < 0.0:
            raise ValueError("retract_distance must be non-negative.")
        if not math.isfinite(self.joint_position_tolerance):
            raise ValueError("joint_position_tolerance must be finite.")
        if self.joint_position_tolerance < 0.0:
            raise ValueError("joint_position_tolerance must be non-negative.")


class OpenDoor(AtomicSkill[OpenDoorGoal, OpenDoorOptions]):
    """Approach, grasp, rotate a door about its hinge, release, and retract."""

    skill_id: ClassVar[str] = "open_door"
    GoalType: ClassVar[type] = OpenDoorGoal
    OptionsType: ClassVar[type] = OpenDoorOptions
    open_loop: ClassVar[bool] = True
    binding_contract: ClassVar[SkillBindingContract] = SkillBindingContract(
        slots=(
            make_manipulation_slot(
                "primary",
                motion_capabilities=frozenset({CARTESIAN_POSE_CAPABILITY}),
                grasp_commands={
                    OPEN_COMMAND: JointPositionCommand,
                    GRASP_COMMAND: JointPositionCommand,
                },
            ),
        ),
    )

    def _on_bind(self) -> None:
        """Resolve dimensions owned by the engine's robot."""
        self.num_envs = self.robot.get_qpos().shape[0]
        self.robot_dof = self.robot.dof

    def _plan(
        self,
        request: ResolvedSkillRequest[OpenDoorGoal, OpenDoorOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        """Plan the complete six-stage hinge motion without side effects."""
        if request.motion_policy.strategy != "ik_interp":
            raise ValueError(
                "OpenDoor requires strategy='ik_interp' because reach, hinge, "
                "and retract phases must preserve every Cartesian path sample."
            )
        target = self.require_goal(request)
        affordance = self._require_open_door_affordance(target.semantics)
        options = request.skill_options
        interpolation_dt = context.require_control_dt()
        binding = request.binding
        motion_target = binding.endpoint("primary", "motion").require_target(
            JointPositionTarget
        )
        grasp = binding.endpoint("primary", "grasp")
        grasp_target = grasp.require_target(JointPositionTarget)
        control_part = motion_target.control_part
        arm_joint_ids = list(motion_target.joint_ids)
        start_arm_qpos = arm_qpos_from_state(context, arm_joint_ids)

        n_approach, n_reach, n_open, n_retract = self._motion_segment_lengths(
            request.motion_policy.sample_count,
            options.hand_interp_steps,
            options.door_waypoint_count,
        )
        segment_lengths = {
            "approach": n_approach,
            "reach": n_reach,
            "close": options.hand_interp_steps,
            "open": n_open,
            "release": options.hand_interp_steps,
            "retract": n_retract,
        }
        hinge_state, hinge_error = self._resolve_hinge_state(
            context,
            affordance.joint_name,
        )
        if hinge_state is None:
            return self.failed_plan(request, context, message=hinge_error)
        hinge_rotation, active, already_open, semantic_valid = (
            self._resolve_hinge_rotation(
                target.open_fraction,
                hinge_state.position,
                hinge_state.valid_mask,
                affordance.joint_limits,
                affordance.opening_direction,
                context,
                tolerance=options.joint_position_tolerance,
            )
        )
        if not active.any():
            message = None
            if not semantic_valid.all():
                message = (
                    "OpenDoor target or observed hinge state is invalid for one or "
                    "more environments."
                )
            return self._hold_plan(
                request,
                context,
                success=already_open,
                segment_lengths=segment_lengths,
                diagnostics_message=message,
            )

        hand_open_qpos, hand_grasp_qpos = grasp_commands(
            grasp,
            num_envs=context.batch_size,
            device=self.device,
            dtype=context.robot.qpos.dtype,
        )

        link_pose = resolve_pose_target(
            resolve_pose_goal(target.target_pose, context, name="target_pose"),
            num_envs=self.num_envs,
            device=self.device,
        )
        approach_direction_local = self._approach_direction_local(affordance)

        def feasible(poses: torch.Tensor) -> torch.Tensor:
            # Apply the handle's hinge motion to every candidate in the same world frame.
            opened, _ = self._opened_link_and_eef_poses_at_fractions(
                link_pose,
                link_pose,
                affordance.rotation_axis,
                affordance.axis_origin,
                hinge_rotation,
                poses.new_tensor([0.5, 1.0]),
            )
            relative = torch.linalg.solve(link_pose[:, None], poses)
            final = opened[:, -1, None] @ relative
            retract_axis = opened[:, -1, :3, :3] @ approach_direction_local
            route = (
                pre_grasp_pose(poses, options.approach_distance),
                poses,
                opened[:, 0, None] @ relative,
                final,
                offset_pose(final, -options.retract_distance * retract_axis[:, None]),
            )
            return reachable_path(
                self.robot,
                control_part,
                start_arm_qpos,
                context.env_ids,
                route,
                collision_checker=self.screening_checker,
            )

        hand_commands = (hand_open_qpos, hand_grasp_qpos)
        retry_active = (
            active if context.planning_mask is None else active & context.planning_mask
        )
        # The last planned selection: poses, success, trajectory and lengths.
        checked: tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]] | None
        checked = None
        # The obstacles each row of that selection was planned without.
        checked_left_out: dict[str, torch.Tensor] = {}

        def check_selection(
            poses: torch.Tensor, selected: torch.Tensor
        ) -> torch.Tensor:
            # The IK screen samples the hinge path at two points, so a label
            # can pass it and still fail along the arc, for instance where a
            # wrist joint reaches its limit and the IK switches branch. Plan
            # each selected label as it will execute; a label whose motion
            # fails gives way to the next ranked one, as in PickUp.
            nonlocal checked, checked_left_out
            poses = poses.to(device=self.device, dtype=torch.float32)
            selected = selected.to(device=active.device) & active
            keep = torch.zeros_like(selected)
            if checked is not None:
                # Keep a row's accepted plan while another row reselects.
                keep = selected & checked[1] & (checked[0] == poses).all((-2, -1))
            if checked is None or not torch.equal(keep, selected):
                # A label whose motion fails is discarded with its plan, so
                # what that plan left out stays with its rows.
                with _collect_candidate_left_out_obstacles() as planned_without:
                    success, full, lengths = self._plan_grasp_trajectory(
                        request,
                        context,
                        poses,
                        link_pose,
                        hinge_rotation,
                        selected & ~keep,
                        affordance,
                        start_arm_qpos,
                        hand_commands,
                    )
                clear = selected & success
                left_out = _left_out_rows(planned_without, clear & ~keep)
                if checked is not None and keep.any():
                    clear = torch.where(keep, checked[1], clear)
                    full, lengths = merge_grasp_trajectories(
                        (full, lengths), (checked[2], checked[3]), keep
                    )
                    left_out = _merge_left_out_rows(left_out, checked_left_out, keep)
                checked = (poses, clear, full, lengths)
                checked_left_out = left_out
            # Only in-scope failures may drive selection of another label.
            return (checked[1] | ~retry_active).to(selected.device)

        sample_key = (request.invocation_id or self.skill_id) + ":grasp"
        if options.handle_grasp_poses is not None:
            local = options.handle_grasp_poses.to(link_pose)
            poses = link_pose[:, None] @ local
            costs = torch.arange(len(local), device=poses.device, dtype=poses.dtype)
            grasp_sample = affordance.sample_candidates(
                AffordancePoseCandidates(
                    poses, costs.expand(len(link_pose), -1), feasible(poses)
                ),
                sampling=context.affordance_sampling,
                env_ids=context.env_ids,
                key=sample_key,
                reference_poses=link_pose,
            )
        else:
            grasp_sample = sample_link_grasp(
                affordance,
                self.planning_services.grasp_pose_generator(grasp_target.target_id),
                link_pose,
                link_pose[:, :3, :3] @ approach_direction_local,
                context,
                (request.invocation_id or self.skill_id) + ":grasp",
                feasible,
                hand_commands,
                reference_pose=lambda: self.robot.compute_fk(
                    qpos=start_arm_qpos,
                    name=control_part,
                    env_ids=context.env_ids,
                    to_matrix=True,
                ),
                check_selection=check_selection,
            )
        grasp_success = grasp_sample.success
        grasp_success = normalize_success_mask(
            grasp_success,
            num_envs=self.num_envs,
            device=self.device,
            name="OpenDoor grasp-pose success",
        )
        actionable_grasp = active & grasp_success
        if not actionable_grasp.any():
            return self._hold_plan(
                request,
                context,
                success=already_open,
                segment_lengths=segment_lengths,
                diagnostics_message="Failed to resolve a door-handle grasp pose.",
                affordance_sample=grasp_sample.metadata,
            )

        def motion(
            poses: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
            poses = poses.to(device=self.device, dtype=torch.float32)
            if checked is not None and torch.equal(checked[0], poses):
                # The selection already planned every selected label; its
                # record comes along with the plans it reuses.
                _note_kept_left_out_obstacles(checked_left_out, checked[1])
                return checked[1], checked[2], checked[3]
            return self._plan_grasp_trajectory(
                request,
                context,
                poses,
                link_pose,
                hinge_rotation,
                actionable_grasp,
                affordance,
                start_arm_qpos,
                hand_commands,
            )

        grasp_sample, planned_success, full, segment_lengths = plan_grasp_trajectory(
            grasp_sample, motion, active=retry_active
        )
        success = already_open | planned_success
        full[already_open] = context.last_qpos[already_open].unsqueeze(1)

        return self.build_plan(
            request,
            context,
            success=success,
            trajectory=TimedTrajectory.from_uniform_step(
                full,
                env_ids=context.env_ids,
                step_dt=interpolation_dt,
            ),
            expected_effects=StateDelta(),
            diagnostics=self._semantic_diagnostics(
                semantic_valid,
                affordance_sample=grasp_sample.metadata,
            ),
            segment_lengths=segment_lengths,
            scene_dependency_end_segment=(
                "reach" if self._scene_dependencies(request) else None
            ),
        )

    def _plan_grasp_trajectory(
        self,
        request: ResolvedSkillRequest[OpenDoorGoal, OpenDoorOptions],
        context: PlanningContext,
        grasp_xpos: torch.Tensor,
        link_pose: torch.Tensor,
        hinge_rotation: torch.Tensor,
        actionable_grasp: torch.Tensor,
        affordance: OpenDoorAffordance,
        start_arm_qpos: torch.Tensor,
        hand_commands: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
        """Plan the commanded reach, hinge arc and retract for this exact TCP."""
        options = request.skill_options
        interpolation_dt = context.require_control_dt()
        motion_target = request.binding.endpoint("primary", "motion").require_target(
            JointPositionTarget
        )
        hand_target = request.binding.endpoint("primary", "grasp").require_target(
            JointPositionTarget
        )
        control_part = motion_target.control_part
        arm_joint_ids = list(motion_target.joint_ids)
        hand_joint_ids = list(hand_target.joint_ids)
        hand_open_qpos, hand_grasp_qpos = hand_commands
        grasp_xpos = grasp_xpos.to(device=self.device, dtype=torch.float32)
        n_approach, n_reach, n_open, n_retract = self._motion_segment_lengths(
            request.motion_policy.sample_count,
            options.hand_interp_steps,
            options.door_waypoint_count,
        )
        approach_direction_local = self._approach_direction_local(affordance)
        approach_xpos = pre_grasp_pose(grasp_xpos, options.approach_distance)
        opened_link_poses, opened_grasp_xpos = self._opened_link_and_eef_poses(
            link_pose,
            grasp_xpos,
            affordance.rotation_axis,
            affordance.axis_origin,
            hinge_rotation,
            n_open - 1,
        )

        rotated_approach_direction = torch.matmul(
            opened_link_poses[:, -1, :3, :3],
            approach_direction_local,
        )
        retract_xpos = translate_pose_world(
            opened_grasp_xpos[:, -1],
            -rotated_approach_direction * options.retract_distance,
        )

        if options.approach_ik_seeds:
            approach_qpos, approach_found = self._select_approach_posture(
                approach_xpos,
                start_arm_qpos,
                control_part,
                self._contact_path_poses(
                    approach_xpos,
                    grasp_xpos,
                    grasp_xpos[:, :3, 2],
                    link_pose,
                    affordance,
                    hinge_rotation,
                    retract_xpos,
                    rotated_approach_direction,
                    counts=(
                        _POSTURE_SCORE_REFINEMENT * n_reach,
                        _POSTURE_SCORE_REFINEMENT * n_open,
                        _POSTURE_SCORE_REFINEMENT * n_retract,
                    ),
                ),
                options.approach_ik_seeds,
            )
            approach_success, approach_arm = plan_named_arm_joint_trajectory(
                self.motion_generator,
                control_part,
                start_arm_qpos,
                approach_qpos,
                n_approach,
                request.motion_policy,
                interpolation_dt,
            )
            approach_success = approach_success & approach_found
        else:
            approach_success, approach_arm = self._plan_pose_segment(
                approach_xpos,
                start_arm_qpos,
                control_part,
                request,
                n_approach,
                interpolation_dt=interpolation_dt,
            )
        # Reach and retract remain explicit straight-line Cartesian samples.
        linear_contact = True
        reach_keyframes = (
            axis_translation_keyframes(
                approach_xpos,
                grasp_xpos,
                grasp_xpos[:, :3, 2],
                n_waypoints=n_reach - 1,
            )
            if linear_contact
            else grasp_xpos
        )
        reach_active = actionable_grasp & approach_success
        reach_hold_pose = self.robot.compute_fk(
            qpos=approach_arm[:, -1],
            name=control_part,
            to_matrix=True,
            env_ids=context.env_ids,
        ).to(reach_keyframes)
        reach_keyframes = hold_inactive_cartesian_rows(
            reach_keyframes,
            active_mask=reach_active,
            hold_pose=reach_hold_pose,
        )
        reach_success, reach_arm = self._plan_pose_segment(
            reach_keyframes,
            approach_arm[:, -1],
            control_part,
            request,
            n_reach,
            interpolation_dt=interpolation_dt,
            cartesian_linear=linear_contact,
        )
        open_active = reach_active & reach_success
        open_hold_pose = self.robot.compute_fk(
            qpos=reach_arm[:, -1],
            name=control_part,
            to_matrix=True,
            env_ids=context.env_ids,
        ).to(opened_grasp_xpos)
        open_keyframes = hold_inactive_cartesian_rows(
            opened_grasp_xpos,
            active_mask=open_active,
            hold_pose=open_hold_pose,
        )

        def sample_open_path(progress: torch.Tensor) -> torch.Tensor:
            sampled = self._opened_link_and_eef_poses_at_fractions(
                link_pose,
                grasp_xpos,
                affordance.rotation_axis,
                affordance.axis_origin,
                hinge_rotation,
                progress,
            )[1]
            return hold_inactive_cartesian_rows(
                sampled,
                active_mask=open_active,
                hold_pose=open_hold_pose,
            )

        open_success, open_arm = self._plan_pose_segment(
            open_keyframes,
            reach_arm[:, -1],
            control_part,
            request,
            n_open,
            interpolation_dt=interpolation_dt,
            cartesian_linear=True,
            cartesian_path_sampler=sample_open_path,
        )
        retract_keyframes = (
            axis_translation_keyframes(
                opened_grasp_xpos[:, -1],
                retract_xpos,
                rotated_approach_direction,
                n_waypoints=n_retract - 1,
            )
            if linear_contact
            else retract_xpos
        )
        retract_active = open_active & open_success
        retract_hold_pose = self.robot.compute_fk(
            qpos=open_arm[:, -1],
            name=control_part,
            to_matrix=True,
            env_ids=context.env_ids,
        ).to(retract_keyframes)
        retract_keyframes = hold_inactive_cartesian_rows(
            retract_keyframes,
            active_mask=retract_active,
            hold_pose=retract_hold_pose,
        )
        retract_success, retract_arm = self._plan_pose_segment(
            retract_keyframes,
            open_arm[:, -1],
            control_part,
            request,
            n_retract,
            interpolation_dt=interpolation_dt,
            cartesian_linear=linear_contact,
        )
        planned_success = (
            actionable_grasp
            & approach_success
            & reach_success
            & open_success
            & retract_success
        )

        hand_close = interpolate_hand_qpos(
            hand_open_qpos,
            hand_grasp_qpos,
            n_waypoints=options.hand_interp_steps,
        )
        hand_open = interpolate_hand_qpos(
            hand_grasp_qpos,
            hand_open_qpos,
            n_waypoints=options.hand_interp_steps,
        )
        segment_lengths = {
            "approach": approach_arm.shape[1],
            "reach": reach_arm.shape[1],
            "close": hand_close.shape[1],
            "open": open_arm.shape[1],
            "release": hand_open.shape[1],
            "retract": retract_arm.shape[1],
        }
        full = torch.empty(
            (self.num_envs, sum(segment_lengths.values()), self.robot_dof),
            dtype=context.robot.qpos.dtype,
            device=self.device,
        )
        full[:] = context.last_qpos.unsqueeze(1)
        offset = 0
        for index, arm in enumerate((approach_arm, reach_arm)):
            stop = offset + arm.shape[1]
            full[:, offset:stop, arm_joint_ids] = arm
            full[:, offset:stop, hand_joint_ids] = (
                interpolate_hand_qpos(
                    context.last_qpos[:, hand_joint_ids],
                    hand_open_qpos,
                    n_waypoints=arm.shape[1],
                )
                if index == 0
                else hand_open_qpos.unsqueeze(1)
            )
            offset = stop
        stop = offset + hand_close.shape[1]
        full[:, offset:stop, arm_joint_ids] = reach_arm[:, -1].unsqueeze(1)
        full[:, offset:stop, hand_joint_ids] = hand_close
        offset = stop
        stop = offset + open_arm.shape[1]
        full[:, offset:stop, arm_joint_ids] = open_arm
        full[:, offset:stop, hand_joint_ids] = hand_grasp_qpos.unsqueeze(1)
        offset = stop
        stop = offset + hand_open.shape[1]
        full[:, offset:stop, arm_joint_ids] = open_arm[:, -1].unsqueeze(1)
        full[:, offset:stop, hand_joint_ids] = hand_open
        offset = stop
        full[:, offset:, arm_joint_ids] = retract_arm
        full[:, offset:, hand_joint_ids] = hand_open_qpos.unsqueeze(1)
        return planned_success, full, segment_lengths

    @staticmethod
    def _require_open_door_affordance(
        semantics: ObjectSemantics,
    ) -> OpenDoorAffordance:
        affordance = semantics.affordance
        if not isinstance(affordance, OpenDoorAffordance):
            raise ValueError("OpenDoor requires an OpenDoorAffordance.")
        return affordance

    @staticmethod
    def _approach_direction_local(
        affordance: OpenDoorAffordance,
    ) -> torch.Tensor:
        """Infer approach opposite the positive hinge-opening tangent."""
        axis = affordance.rotation_axis.to(dtype=torch.float32)
        axis = axis / torch.linalg.vector_norm(axis)
        origin = torch.tensor(
            affordance.axis_origin,
            device=axis.device,
            dtype=torch.float32,
        )
        assert affordance.mesh_vertices is not None
        handle_center = affordance.mesh_vertices.to(
            device=axis.device,
            dtype=torch.float32,
        ).mean(dim=0)
        radial = handle_center - origin
        radial = radial - torch.dot(radial, axis) * axis
        if torch.linalg.vector_norm(radial) <= 1.0e-6:
            raise ValueError(
                "Door-handle center must not lie on the resolved hinge axis."
            )
        opening_tangent = torch.linalg.cross(axis, radial)
        opening_tangent = opening_tangent / torch.linalg.vector_norm(opening_tangent)
        return -affordance.opening_direction * opening_tangent

    @staticmethod
    def _resolve_hinge_state(
        context: PlanningContext,
        joint_name: str,
    ) -> tuple[ObservedArticulationJointState | None, str | None]:
        """Resolve one live hinge observation by its affordance-owned joint name."""
        matches = [
            state
            for (
                _,
                observed_joint_name,
            ), state in context.scene.articulation_joints.items()
            if observed_joint_name == joint_name
        ]
        if not matches:
            return None, f"No observed articulation joint named {joint_name!r}."
        if len(matches) > 1:
            return (
                None,
                f"Observed articulation joint name {joint_name!r} is ambiguous.",
            )
        return matches[0], None

    def _resolve_hinge_rotation(
        self,
        open_fraction: float | torch.Tensor,
        observed_position: torch.Tensor,
        observed_valid_mask: torch.Tensor | None,
        joint_limits: tuple[float, float] | None,
        opening_direction: int,
        context: PlanningContext,
        *,
        tolerance: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Resolve a signed row-local delta from an absolute opening fraction."""
        if joint_limits is None:
            invalid = torch.zeros(
                context.batch_size,
                dtype=torch.bool,
                device=self.device,
            )
            return (
                torch.zeros_like(invalid, dtype=torch.float32),
                invalid,
                invalid,
                invalid,
            )
        lower, upper = joint_limits
        if not math.isfinite(lower) or not math.isfinite(upper) or upper <= lower:
            invalid = torch.zeros(
                context.batch_size,
                dtype=torch.bool,
                device=self.device,
            )
            return (
                torch.zeros_like(invalid, dtype=torch.float32),
                invalid,
                invalid,
                invalid,
            )

        fractions = torch.as_tensor(
            open_fraction,
            dtype=torch.float32,
            device=self.device,
        )
        if fractions.dim() == 0 or fractions.shape == (1,):
            fractions = fractions.reshape(1).expand(context.batch_size)
        elif fractions.shape != (context.batch_size,):
            raise ValueError(
                "OpenDoorGoal.open_fraction must be scalar or match the planning "
                f"batch size ({context.batch_size},)."
            )

        position = observed_position.to(device=self.device, dtype=torch.float32)
        if position.shape == (1,):
            position = position.expand(context.batch_size)
        elif position.shape == (context.batch_size, 1):
            position = position[:, 0]
        else:
            raise ValueError(
                "OpenDoor hinge observation must have shape (1,) or (B, 1)."
            )
        if observed_valid_mask is None:
            observation_valid = torch.ones(
                context.batch_size,
                dtype=torch.bool,
                device=self.device,
            )
        else:
            observation_valid = observed_valid_mask.to(device=self.device)

        closed_position = lower if opening_direction > 0 else upper
        open_position = upper if opening_direction > 0 else lower
        target_position = closed_position + fractions * (
            open_position - closed_position
        )
        fraction_valid = (
            torch.isfinite(fractions) & (fractions >= 0.0) & (fractions <= 1.0)
        )
        # A simulated hinge rests slightly past a limit under load, such as a
        # lid pressed onto its closed stop by gravity. Such a reading is the
        # limit itself, not an invalid observation.
        overshoot = max(tolerance, _LIMIT_OVERSHOOT_RAD)
        position_valid = (
            observation_valid
            & torch.isfinite(position)
            & (position >= lower - overshoot)
            & (position <= upper + overshoot)
        )
        position = position.clamp(lower, upper)
        rotation = target_position - position
        semantic_valid = fraction_valid & position_valid
        already_open = semantic_valid & (rotation.abs() <= tolerance)
        active = semantic_valid & (rotation.abs() > tolerance)
        safe_rotation = torch.where(active, rotation, torch.zeros_like(rotation))
        return safe_rotation, active, already_open, semantic_valid

    def _hold_plan(
        self,
        request: ResolvedSkillRequest[OpenDoorGoal, OpenDoorOptions],
        context: PlanningContext,
        *,
        success: torch.Tensor,
        segment_lengths: dict[str, int],
        diagnostics_message: str | None,
        affordance_sample: dict[str, object] | None = None,
    ) -> SkillPlan:
        """Return a segmented full-robot hold for reached and failed rows."""
        frame_count = sum(segment_lengths.values())
        positions = context.last_qpos.unsqueeze(1).expand(-1, frame_count, -1).clone()
        diagnostics = PlannerDiagnostics(
            backend=self.planning_services.planner_name,
            messages=(() if diagnostics_message is None else (diagnostics_message,)),
            metadata=(
                {}
                if affordance_sample is None
                else {"affordance_sample": {"grasp": affordance_sample}}
            ),
        )
        return self.build_plan(
            request,
            context,
            success=success,
            trajectory=TimedTrajectory.from_uniform_step(
                positions,
                env_ids=context.env_ids,
                step_dt=context.require_control_dt(),
            ),
            diagnostics=diagnostics,
            segment_lengths=segment_lengths,
            scene_dependency_end_segment=(
                "reach" if self._scene_dependencies(request) else None
            ),
        )

    def _semantic_diagnostics(
        self,
        semantic_valid: torch.Tensor,
        *,
        affordance_sample: dict[str, object] | None = None,
    ) -> PlannerDiagnostics:
        """Describe row-local semantic rejection without changing success masking."""
        messages = ()
        if not semantic_valid.all():
            messages = (
                "OpenDoor target or observed hinge state is invalid for one or "
                "more environments.",
            )
        return PlannerDiagnostics(
            backend=self.planning_services.planner_name,
            messages=messages,
            metadata=(
                {}
                if affordance_sample is None
                else {"affordance_sample": {"grasp": affordance_sample}}
            ),
        )

    @staticmethod
    def _motion_segment_lengths(
        sample_count: int,
        hand_interp_steps: int,
        door_waypoint_count: int,
    ) -> tuple[int, int, int, int]:
        minimum_sample_count = 2 * hand_interp_steps + door_waypoint_count + 7
        if sample_count < minimum_sample_count:
            raise ValueError(
                "Not enough waypoints for OpenDoor: sample_count must be at "
                f"least {minimum_sample_count} for hand_interp_steps="
                f"{hand_interp_steps} and door_waypoint_count="
                f"{door_waypoint_count}."
            )
        motion_count = sample_count - 2 * hand_interp_steps
        base, remainder = divmod(motion_count, 4)
        values = [base + (index < remainder) for index in range(4)]
        minimum_open_count = door_waypoint_count + 1
        if values[2] >= minimum_open_count:
            return values[0], values[1], values[2], values[3]

        remaining_count = motion_count - minimum_open_count
        other_base, other_remainder = divmod(remaining_count, 3)
        other_values = [other_base + (index < other_remainder) for index in range(3)]
        return (
            other_values[0],
            other_values[1],
            minimum_open_count,
            other_values[2],
        )

    def _plan_pose_segment(
        self,
        target_pose: torch.Tensor,
        start_qpos: torch.Tensor,
        control_part: str,
        request: ResolvedSkillRequest[OpenDoorGoal, OpenDoorOptions],
        sample_count: int,
        *,
        interpolation_dt: float,
        cartesian_linear: bool = False,
        cartesian_path_sampler: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return plan_named_arm_trajectory(
            self.motion_generator,
            control_part,
            start_qpos,
            target_pose,
            sample_count,
            request.motion_policy,
            interpolation_dt,
            cartesian_linear=cartesian_linear,
            cartesian_path_sampler=cartesian_path_sampler,
        )

    def _contact_path_poses(
        self,
        approach_xpos: torch.Tensor,
        grasp_xpos: torch.Tensor,
        approach_direction: torch.Tensor,
        link_pose: torch.Tensor,
        affordance: OpenDoorAffordance,
        hinge_rotation: torch.Tensor,
        retract_xpos: torch.Tensor,
        retract_direction: torch.Tensor,
        *,
        counts: tuple[int, int, int],
    ) -> torch.Tensor:
        """Sample the reach line, hinge arc and retreat line after the approach.

        Args:
            approach_xpos: Approach poses shaped ``(B, 4, 4)``.
            grasp_xpos: Handle grasp poses shaped ``(B, 4, 4)``.
            approach_direction: World approach axes shaped ``(B, 3)``.
            link_pose: Handle-link poses shaped ``(B, 4, 4)``.
            affordance: Hinge semantics of the handle.
            hinge_rotation: Signed hinge rotations shaped ``(B,)``.
            retract_xpos: Retreat poses shaped ``(B, 4, 4)``.
            retract_direction: World retreat axes shaped ``(B, 3)``.
            counts: Reach, arc and retreat sample counts.

        Returns:
            End-effector poses shaped ``(B, N, 4, 4)``, from the first reach
            sample after the approach pose to the retreat pose.
        """
        n_reach, n_open, n_retract = counts
        reach = axis_translation_keyframes(
            approach_xpos, grasp_xpos, approach_direction, n_waypoints=n_reach - 1
        )
        arc = self._opened_link_and_eef_poses_at_fractions(
            link_pose,
            grasp_xpos,
            affordance.rotation_axis,
            affordance.axis_origin,
            hinge_rotation,
            torch.linspace(0.0, 1.0, n_open, device=self.device)[1:],
        )[1]
        retract = axis_translation_keyframes(
            arc[:, -1], retract_xpos, retract_direction, n_waypoints=n_retract - 1
        )
        return torch.cat((reach, arc.to(reach), retract), dim=1)

    def _select_approach_posture(
        self,
        approach_xpos: torch.Tensor,
        start_qpos: torch.Tensor,
        control_part: str,
        path_poses: torch.Tensor,
        seed_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Choose each row's approach posture by its continuous contact path.

        Args:
            approach_xpos: Approach poses shaped ``(B, 4, 4)``.
            start_qpos: Arm start states shaped ``(B, D)``.
            control_part: Arm control part.
            path_poses: Contact path after the approach, ``(B, N, 4, 4)``.
            seed_count: Number of postures tried besides the start-state one.

        Returns:
            Selected arm postures shaped ``(B, D)`` and their IK success shaped
            ``(B,)``. A row whose every path fails IK at this density keeps the
            start-state posture, and the planned phases decide its success.
        """
        env_ids = self.planning_services.env_ids
        ik_kwargs = {} if env_ids is None else {"env_ids": env_ids}
        limits = self.robot.get_qpos_limits(name=control_part, **ik_kwargs)
        limits = limits.to(device=start_qpos.device, dtype=start_qpos.dtype)
        held = torch.linspace(0.0, 1.0, seed_count + 2, device=start_qpos.device)[1:-1]
        seeds = [start_qpos]
        for fraction in held:
            seed = start_qpos.clone()
            seed[:, -1] = torch.lerp(limits[:, -1, 0], limits[:, -1, 1], fraction)
            seeds.append(seed)
        postures, solved, scores = [], [], []
        for seed in seeds:
            # A single pose keeps the seed's last joint, as the planner does.
            found, posture = self.robot.compute_batch_ik(
                pose=approach_xpos[:, None],
                joint_seed=seed,
                name=control_part,
                continuous=True,
                **ik_kwargs,
            )
            posture = posture[:, 0].to(start_qpos)
            reached, path = self.robot.compute_batch_ik(
                pose=path_poses,
                joint_seed=posture,
                name=control_part,
                continuous=True,
                **ik_kwargs,
            )
            steps = torch.cat((posture[:, None], path.to(posture)), dim=1).diff(dim=1)
            score = steps.abs().amax(dim=(1, 2))
            valid = found[:, 0] & reached.all(dim=1) & torch.isfinite(score)
            postures.append(posture)
            solved.append(found[:, 0])
            scores.append(torch.where(valid, score, torch.full_like(score, math.inf)))
        scores = torch.stack(scores, dim=1)
        # argmin keeps the first, start-state posture on ties, including rows
        # where no path is valid.
        best = scores.argmin(dim=1)
        rows = torch.arange(start_qpos.shape[0], device=start_qpos.device)
        selected = torch.stack(postures, dim=1)[rows, best]
        return selected, torch.stack(solved, dim=1)[rows, best]

    def _opened_link_and_eef_poses(
        self,
        link_pose: torch.Tensor,
        grasp_xpos: torch.Tensor,
        rotation_axis: torch.Tensor,
        axis_origin: tuple[float, float, float],
        hinge_rotation: torch.Tensor,
        waypoint_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate link poses about the hinge and recover corresponding EEF poses."""
        fractions = torch.linspace(
            1.0 / waypoint_count,
            1.0,
            waypoint_count,
            dtype=torch.float32,
            device=self.device,
        )
        return self._opened_link_and_eef_poses_at_fractions(
            link_pose,
            grasp_xpos,
            rotation_axis,
            axis_origin,
            hinge_rotation,
            fractions,
        )

    def _opened_link_and_eef_poses_at_fractions(
        self,
        link_pose: torch.Tensor,
        grasp_xpos: torch.Tensor,
        rotation_axis: torch.Tensor,
        axis_origin: tuple[float, float, float],
        hinge_rotation: torch.Tensor,
        fractions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample the rigid handle path at normalized hinge-angle fractions."""
        angles = (
            hinge_rotation.to(device=self.device, dtype=torch.float32)[:, None]
            * fractions.to(device=self.device, dtype=torch.float32)[None]
        )
        return rotate_rigid_grasp(
            link_pose, grasp_xpos, rotation_axis, axis_origin, angles
        )


__all__ = ["OpenDoor", "OpenDoorGoal", "OpenDoorOptions"]
