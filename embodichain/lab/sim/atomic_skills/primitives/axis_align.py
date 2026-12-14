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

"""AxisAlign atomic skill implementation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import ClassVar

import torch

from embodichain.lab.sim.affordance.grasp.cache import validated_label_provider

from embodichain.utils import logger
from embodichain.utils.math import (
    axis_angle_from_quat,
    axis_angle_to_rotation_matrix,
    pose_inv,
    quat_from_matrix,
)

from embodichain.lab.sim.atomic_skills._grasp_selection import (
    tcp_approach_alignment,
    external_label_direction,
    grasp_commands,
    offset_pose,
    plan_grasp_trajectory,
    pre_grasp_pose,
    reachable_path,
    select_ranked_grasp,
)
from embodichain.lab.sim.affordance.interactions import AxisAlignAffordance
from embodichain.lab.sim.affordance.sampling import (
    AffordancePoseCandidates,
    AffordanceSample,
)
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
    _resolve_object_pose,
    resolve_pose_goal,
    validate_pose_goal,
)
from embodichain.lab.sim.atomic_skills.invocation import ResolvedSkillRequest
from embodichain.lab.sim.atomic_skills.plans import (
    SkillPlan,
    PlannerDiagnostics,
    TimedTrajectory,
)
from embodichain.lab.sim.atomic_skills.primitives._binding_contracts import (
    make_manipulation_slot,
)
from embodichain.lab.sim.atomic_skills.primitives._helpers import (
    find_symmetric_nearest_xpos,
    arm_qpos_from_state,
    plan_named_arm_trajectory,
    require_shared_task_state_key,
)
from embodichain.lab.sim.atomic_skills.primitives.pick_up import PickUpOptions
from embodichain.lab.sim.atomic_skills.requirements import (
    CARTESIAN_POSE_CAPABILITY,
    FORWARD_KINEMATICS_CAPABILITY,
    SkillBindingContract,
)
from embodichain.lab.sim.atomic_skills.state import HeldObjectState, PlanningContext
from embodichain.lab.sim.atomic_skills.trajectory_ops import (
    axis_translation_keyframes,
    interpolate_hand_qpos,
    resolve_pose_target,
)


@dataclass(frozen=True, slots=True, eq=False)
class AxisAlignGoal(ObjectSkillGoal):
    """Object whose local axis should be aligned after an antipodal grasp."""

    grasp_xpos: PoseGoalValue | None = None
    """Optional explicit end-effector grasp pose; omitted poses are sampled."""

    target_axis: torch.Tensor | None = field(
        default=None, kw_only=True, metadata={"omit_none_from_provenance": True}
    )
    """Optional world-frame direction of this request, ``(3,)`` or ``(B, 3)``.

    ``None`` uses :attr:`AxisAlignOptions.target_axis`. One policy preset can
    then serve calls that align to different directions.
    """

    def __post_init__(self) -> None:
        ObjectSkillGoal.__post_init__(self)
        if self.grasp_xpos is not None:
            validate_pose_goal(self.grasp_xpos, "grasp_xpos", allow_waypoints=False)
        if self.target_axis is not None:
            if (
                not isinstance(self.target_axis, torch.Tensor)
                or self.target_axis.dim() not in (1, 2)
                or self.target_axis.shape[-1] != 3
                or not torch.isfinite(self.target_axis).all()
            ):
                raise ValueError("target_axis must be a finite (3,) or (B, 3) tensor.")
            if torch.any(torch.linalg.vector_norm(self.target_axis, dim=-1) <= 1.0e-6):
                raise ValueError("target_axis must be non-zero.")
            object.__setattr__(self, "target_axis", self.target_axis.clone())


@dataclass(frozen=True, slots=True, eq=False)
class AxisAlignOptions(PickUpOptions):
    """Per-invocation grasp-and-axis-alignment behavior."""

    target_axis: torch.Tensor = torch.tensor([0.0, 0.0, 1.0])
    """Desired world-frame axis, shape ``(3,)`` or ``(B, 3)``."""

    alignment_offset_m: torch.Tensor = torch.zeros(3)
    """World translation from the lifted object centre, ``(3,)`` or ``(B,3)``.

    This freezes a position realisation without changing the directed axis.
    Zero retains the original fixed-centre behavior.
    """

    alignment_twist_rad: float | torch.Tensor = 0.0
    """Rotation about the aligned world target axis after the shortest arc.

    A scalar applies to every row; a tensor may be scalar or shaped ``(B,)``.
    This chooses the otherwise free object heading without changing its directed
    axis goal. Zero preserves the shortest-arc realisation.
    """

    alignment_waypoints: int = field(
        default=0, kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Intermediate held-object poses between the lift and aligned poses.

    Each pose applies an even fraction of the alignment rotation, twist and
    offset to the lifted object. The motion policy plans through them in the
    same call, which keeps the object near its lifted position instead of
    letting a free-space reorientation sweep it into the support. ``0`` plans
    only the lift and aligned poses.
    """

    def __post_init__(self) -> None:
        PickUpOptions.__post_init__(self)
        if self.initial_lift_height > 0.0:
            raise ValueError("initial_lift_height is supported only by PickUp.")
        if self.reach_waypoints:
            raise ValueError("reach_waypoints is supported only by PickUp.")
        if self.check_open_hand_reach:
            raise ValueError("check_open_hand_reach is supported only by PickUp.")
        if type(self.alignment_waypoints) is not int or self.alignment_waypoints < 0:
            raise ValueError("alignment_waypoints must be a non-negative integer.")
        if (
            not isinstance(self.target_axis, torch.Tensor)
            or self.target_axis.dim() not in (1, 2)
            or self.target_axis.shape[-1] != 3
            or not torch.isfinite(self.target_axis).all()
        ):
            raise ValueError("target_axis must be a finite (3,) or (B, 3) tensor.")
        if torch.any(torch.linalg.vector_norm(self.target_axis, dim=-1) <= 1.0e-6):
            raise ValueError("target_axis must be non-zero.")
        object.__setattr__(self, "target_axis", self.target_axis.clone())
        offset = self.alignment_offset_m
        if (
            not isinstance(offset, torch.Tensor)
            or offset.ndim not in (1, 2)
            or offset.shape[-1] != 3
            or not torch.isfinite(offset).all()
        ):
            raise ValueError(
                "alignment_offset_m must be a finite (3,) or (B,3) tensor."
            )
        object.__setattr__(self, "alignment_offset_m", offset.clone())
        twist = self.alignment_twist_rad
        if isinstance(twist, torch.Tensor):
            if twist.ndim > 1 or not twist.numel() or not torch.isfinite(twist).all():
                raise ValueError(
                    "alignment_twist_rad must be finite and scalar or (B,)."
                )
            object.__setattr__(self, "alignment_twist_rad", twist.clone())
        elif type(twist) not in (int, float) or not math.isfinite(twist):
            raise ValueError("alignment_twist_rad must be finite and scalar or (B,).")


class AxisAlign(AtomicSkill[AxisAlignGoal, AxisAlignOptions]):
    """Grasp an object and align its local axis to a world axis."""

    skill_id: ClassVar[str] = "axis_align"
    GoalType: ClassVar[type] = AxisAlignGoal
    OptionsType: ClassVar[type] = AxisAlignOptions
    open_loop: ClassVar[bool] = True
    _UPRIGHT_HORIZONTAL_MAX_ABS_Z: ClassVar[float] = 0.5
    _UPRIGHT_TARGET_MIN_Z: ClassVar[float] = math.cos(math.pi / 6.0)
    _UPRIGHT_GRASP_PRE_ROTATION: ClassVar[float] = math.pi / 4.0
    _LEVEL_MIN_HORIZONTAL: ClassVar[float] = 0.5
    """Horizontal component both axes must exceed to turn about the vertical.

    Axes within 60 degrees of horizontal turn about world Z until their headings
    agree and then tilt by the rest, so an object standing on a support turns
    where it stands instead of rolling over.
    """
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
                grasp_commands={
                    OPEN_COMMAND: JointPositionCommand,
                    GRASP_COMMAND: JointPositionCommand,
                },
            ),
        ),
    )

    def _scene_dependencies(
        self,
        request: ResolvedSkillRequest[AxisAlignGoal, AxisAlignOptions],
    ) -> tuple[str, ...]:
        """Include the semantic object when it has a stable scene identity."""
        dependencies = set(super()._scene_dependencies(request))
        entity_id = request.goal.semantics.entity_id
        if entity_id is not None:
            dependencies.add(entity_id)
        return tuple(sorted(dependencies))

    def _plan(
        self,
        request: ResolvedSkillRequest[AxisAlignGoal, AxisAlignOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        """Plan grasp, lift, and alignment in two arm-planning phases."""
        target = request.goal
        options = request.skill_options
        affordance = self._require_axis_align_affordance(target.semantics)
        target_axis_request = (
            options.target_axis if target.target_axis is None else target.target_axis
        )
        motion_endpoint = request.binding.endpoint("primary", "motion")
        grasp_endpoint = request.binding.endpoint("primary", "grasp")
        manipulator = motion_endpoint.require_target(JointPositionTarget)
        end_effector = grasp_endpoint.require_target(JointPositionTarget)
        task_state_key = require_shared_task_state_key(
            motion_endpoint,
            grasp_endpoint,
            participant="AxisAlign primary participant",
        )
        arm_joint_ids = list(manipulator.joint_ids)
        hand_joint_ids = list(end_effector.joint_ids)
        start_arm_qpos = arm_qpos_from_state(context, arm_joint_ids)
        hand_open_qpos, hand_grasp_qpos = grasp_commands(
            grasp_endpoint,
            num_envs=context.batch_size,
            device=self.device,
            dtype=context.robot.qpos.dtype,
        )
        approach_direction = options.approach_direction.to(
            device=self.device, dtype=torch.float32
        )
        if (
            approach_direction.ndim == 2
            and approach_direction.shape[0] != self.num_envs
        ):
            raise ValueError("approach_direction must match the planning batch.")
        approach_direction = approach_direction / torch.linalg.vector_norm(
            approach_direction, dim=-1, keepdim=True
        )
        object_pose = _resolve_object_pose(
            target.semantics,
            context,
            name="axis_align_object_pose",
        )

        # Resolve the shortest object rotation before selecting a grasp.  The
        # source axis is ``object_rotation @ internal_axis`` in world space;
        # ``rotation_axis`` is the normalized cross product from that source to
        # the requested world-space target.  For opposite axes the helper picks
        # a deterministic perpendicular axis instead of dividing by a near-zero
        # cross product.
        source_axis, target_axis, rotation_axis, rotation_angle = (
            self._axis_alignment_parameters(
                object_pose,
                affordance.internal_axis,
                target_axis_request,
            )
        )

        upright_mask = (
            source_axis[:, 2].abs() <= self._UPRIGHT_HORIZONTAL_MAX_ABS_Z
        ) & (target_axis[:, 2] >= self._UPRIGHT_TARGET_MIN_Z)
        # The lifted and aligned object pose is the same for both grasp sides.
        lift = object_pose.new_tensor([0, 0, options.lift_height])
        align_targets = (
            self._axis_alignment_eef_keyframes(
                offset_pose(object_pose, lift),
                torch.eye(4).to(object_pose).expand_as(object_pose),
                affordance.internal_axis,
                target_axis_request,
                waypoint_count=options.alignment_waypoints + 1,
                alignment_twist_rad=options.alignment_twist_rad,
                alignment_offset_m=options.alignment_offset_m,
            )
            @ pose_inv(object_pose)[:, None]
        )
        align_motion = align_targets[:, -1]
        grasp_sample = self._resolve_grasp_pose(
            target,
            affordance,
            object_pose,
            context,
            approach_direction,
            rotation_axis,
            rotation_angle,
            upright_mask,
            end_effector.target_id,
            manipulator=manipulator,
            options=options,
            start_qpos=start_arm_qpos,
            align_motion=align_motion,
            object_part=options.pick_object_part,
            hand_commands=(hand_open_qpos, hand_grasp_qpos),
            sample_key=(request.invocation_id or self.skill_id) + ":grasp",
        )
        if not grasp_sample.success.any():
            logger.log_warning("AxisAlign failed to resolve a grasp pose.")
            return self.failed_plan(
                request, context, message="Failed to resolve a grasp pose."
            )

        if "validated_cache" not in grasp_sample.metadata:
            grasp_xpos = find_symmetric_nearest_xpos(
                grasp_sample.poses,
                reference_xpos=self.robot.compute_fk(
                    qpos=start_arm_qpos,
                    name=manipulator.control_part,
                    to_matrix=True,
                ),
            )
            # Bias a horizontal-to-upright geometric grasp 45° against the
            # alignment axis to reduce the arm's sweep near the table.
            grasp_sample = replace(
                grasp_sample,
                poses=self._apply_upright_grasp_pre_rotation(
                    grasp_xpos, rotation_axis, upright_mask
                ),
            )

        n_approach, n_reach, n_lift, n_align = self._motion_segment_lengths(
            request.motion_policy.sample_count,
            options.hand_interp_steps,
        )
        interpolation_dt = context.require_control_dt()
        hand_close = interpolate_hand_qpos(
            hand_open_qpos,
            hand_grasp_qpos,
            n_waypoints=options.hand_interp_steps,
        )

        def plan_trajectory(
            grasp: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
            # Each gripper state has one continuous arm plan.
            pre_grasp = pre_grasp_pose(grasp, options.pre_grasp_distance)
            approach = (
                axis_translation_keyframes(
                    pre_grasp,
                    grasp,
                    grasp[:, :3, 2],
                    n_waypoints=options.approach_intervals,
                )
                if options.approach_intervals > 1
                else grasp[:, None]
            )
            pre_ok, pre_arm = self._plan_pose_phase(
                torch.cat((pre_grasp[:, None], approach), dim=1),
                start_arm_qpos,
                manipulator,
                request,
                n_approach + n_reach,
                interpolation_dt,
            )
            lifted = offset_pose(grasp, lift)
            rising = (
                axis_translation_keyframes(
                    grasp,
                    lifted,
                    grasp.new_tensor([0.0, 0.0, 1.0]),
                    n_waypoints=options.lift_waypoints + 1,
                )
                if options.lift_waypoints
                else lifted[:, None]
            )
            post_ok, post_arm = self._plan_pose_phase(
                torch.cat((rising, align_targets @ grasp[:, None]), dim=1),
                pre_arm[:, -1],
                manipulator,
                request,
                n_lift + n_align,
                interpolation_dt,
            )
            lengths = {
                "approach": pre_arm.shape[1],
                "close": hand_close.shape[1],
                "manipulate": post_arm.shape[1],
            }
            full = (
                context.last_qpos[:, None].expand(-1, sum(lengths.values()), -1).clone()
            )
            approach_end = lengths["approach"]
            close_end = approach_end + lengths["close"]
            full[:, :approach_end, arm_joint_ids] = pre_arm
            full[:, :approach_end, hand_joint_ids] = interpolate_hand_qpos(
                context.last_qpos[:, hand_joint_ids],
                hand_open_qpos,
                n_waypoints=approach_end,
            )
            full[:, approach_end:close_end, arm_joint_ids] = pre_arm[:, -1:]
            full[:, approach_end:close_end, hand_joint_ids] = hand_close
            full[:, close_end:, arm_joint_ids] = post_arm
            full[:, close_end:, hand_joint_ids] = hand_grasp_qpos[:, None]
            return pre_ok & post_ok, full, lengths

        grasp_sample, success, full, segment_lengths = plan_grasp_trajectory(
            grasp_sample, plan_trajectory, active=context.planning_mask
        )

        held_object = HeldObjectState(
            semantics=target.semantics,
            object_to_eef=pose_inv(object_pose) @ grasp_sample.poses,
            grasp_xpos=align_motion @ grasp_sample.poses,
        )
        coordinated_updates = {
            key: None
            for key in context.task.coordinated_held_objects
            if task_state_key in key
        }

        return self.build_plan(
            request,
            context,
            success=success,
            trajectory=TimedTrajectory.from_uniform_step(
                full,
                env_ids=context.env_ids,
                step_dt=interpolation_dt,
            ),
            expected_effects=StateDelta(
                held_object_updates={task_state_key: held_object},
                coordinated_held_object_updates=coordinated_updates,
            ),
            diagnostics=PlannerDiagnostics(
                backend=self.planning_services.planner_name,
                metadata=(
                    {}
                    if target.grasp_xpos is not None
                    else {"affordance_sample": {"grasp": grasp_sample.metadata}}
                ),
            ),
            segment_lengths=segment_lengths,
            # Contact during close/manipulate intentionally moves the aligned
            # semantic object.  Independent scene-referenced grasp targets
            # remain monitored for the full action.
            scene_dependency_monitor_until={
                entity_id: max(
                    1,
                    math.ceil(
                        segment_lengths["approach"] * options.grasp_commit_fraction
                    ),
                )
                for entity_id in self._scene_dependencies(request)
                if entity_id == request.goal.semantics.entity_id
            },
        )

    def _resolve_grasp_pose(
        self,
        goal: AxisAlignGoal,
        affordance: AxisAlignAffordance,
        object_pose: torch.Tensor,
        context: PlanningContext,
        approach_direction: torch.Tensor,
        rotation_axis: torch.Tensor,
        rotation_angle: torch.Tensor,
        upright_mask: torch.Tensor,
        grasp_target_id: str,
        *,
        hand_commands: tuple[torch.Tensor, torch.Tensor],
        manipulator: JointPositionTarget,
        options: AxisAlignOptions,
        start_qpos: torch.Tensor,
        align_motion: torch.Tensor,
        object_part: str,
        sample_key: str,
    ) -> AffordanceSample:
        """Resolve an explicit grasp or select the lowest-cost eligible grasp."""
        if goal.grasp_xpos is not None:
            grasp_xpos = resolve_pose_target(
                resolve_pose_goal(goal.grasp_xpos, context, name="grasp_xpos"),
                num_envs=self.num_envs,
                device=self.device,
            )
            return AffordanceSample(
                success=torch.ones(self.num_envs, dtype=torch.bool, device=self.device),
                poses=grasp_xpos,
                metadata={"source": "explicit"},
            )

        obj_longest_axis = None
        is_positive_part = True
        if object_part != "center":
            obj_longest_axis = torch.tensor(
                [0.0, 0.0, 1.0],
                dtype=torch.float32,
                device=self.device,
            )
            is_positive_part = object_part == "top"
        generator = self.planning_services.grasp_pose_generator(grasp_target_id)
        max_angle = options.approach_alignment_max_angle
        tcp_tolerance_deg = math.degrees(max_angle)
        labels = validated_label_provider(
            generator,
            hand_commands,
            group_variants=True,
            tcp_tolerance_deg=tcp_tolerance_deg,
        )
        if labels is not None:
            pool = labels(
                affordance.mesh_vertices,
                affordance.mesh_triangles,
                affordance.validation_attrs,
                object_pose,
                approach_direction,
                object_part,
            )
            lift = object_pose.new_tensor([0, 0, options.lift_height])

            def feasible(poses: torch.Tensor) -> torch.Tensor:
                return reachable_path(
                    self.robot,
                    manipulator.control_part,
                    start_qpos,
                    context.env_ids,
                    (
                        pre_grasp_pose(poses, options.pre_grasp_distance),
                        poses,
                        offset_pose(poses, lift),
                        align_motion[:, None] @ poses,
                    ),
                    collision_checker=self.screening_checker,
                )

            return select_ranked_grasp(
                pool,
                object_pose,
                context.env_ids,
                sample_key,
                feasible,
                sampling=context.affordance_sampling,
                approach_direction=external_label_direction(labels, approach_direction),
                tcp_tolerance_deg=tcp_tolerance_deg,
                reference_pose=lambda: self.robot.compute_fk(
                    qpos=start_qpos,
                    name=manipulator.control_part,
                    env_ids=context.env_ids,
                    to_matrix=True,
                ),
            )
        candidates = affordance.get_grasp_candidates(
            generator,
            object_pose,
            approach_direction,
            obj_longest_axis=obj_longest_axis,
            is_positive_part=is_positive_part,
        )
        # The optional upright bias rotates the final TCP in world space.
        # The parallel-jaw half turn leaves its local +Z unchanged.
        final_poses = self._apply_upright_grasp_pre_rotation(
            candidates.poses, rotation_axis, upright_mask
        )
        valid = (
            candidates.valid
            & torch.isfinite(candidates.costs)
            & (
                tcp_approach_alignment(final_poses, approach_direction)
                >= math.cos(max_angle)
            )
        )
        for env_index in range(len(object_pose)):
            if rotation_angle[env_index] <= 1.0e-6 or not valid[env_index].any():
                continue
            grasp_y_axis = torch.nn.functional.normalize(
                candidates.poses[env_index, :, :3, 1], dim=1
            )
            perpendicularity_error = torch.abs(
                torch.matmul(grasp_y_axis, rotation_axis[env_index])
            )
            best_error = perpendicularity_error[valid[env_index]].min()
            valid[env_index] &= torch.isclose(
                perpendicularity_error,
                best_error,
                atol=1.0e-6,
                rtol=1.0e-5,
            )
        return affordance.sample_candidates(
            AffordancePoseCandidates(
                poses=candidates.poses,
                costs=candidates.costs,
                valid=valid,
            ),
            sampling=context.affordance_sampling,
            env_ids=context.env_ids,
            key=sample_key,
            reference_poses=object_pose,
        )

    def _plan_pose_phase(
        self,
        target_pose: torch.Tensor,
        start_qpos: torch.Tensor,
        manipulator: JointPositionTarget,
        request: ResolvedSkillRequest[AxisAlignGoal, AxisAlignOptions],
        sample_count: int,
        interpolation_dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Plan one continuous arm phase with a fixed gripper command."""
        return plan_named_arm_trajectory(
            self.motion_generator,
            manipulator.control_part,
            start_qpos,
            target_pose,
            sample_count,
            request.motion_policy,
            interpolation_dt,
        )

    def _axis_alignment_eef_keyframes(
        self,
        object_pose: torch.Tensor,
        object_to_eef: torch.Tensor,
        internal_axis: torch.Tensor,
        target_axis: torch.Tensor,
        *,
        waypoint_count: int,
        alignment_twist_rad: float | torch.Tensor = 0.0,
        alignment_offset_m: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Align the directed object axis and apply the specified free twist."""
        _, target, axis, angle = self._axis_alignment_parameters(
            object_pose,
            internal_axis,
            target_axis,
        )

        fractions = torch.linspace(
            1.0 / waypoint_count,
            1.0,
            waypoint_count,
            dtype=torch.float32,
            device=self.device,
        )
        rotation_vectors = (
            axis[:, None, :] * angle[:, None, None] * fractions[None, :, None]
        )
        delta_rotation = axis_angle_to_rotation_matrix(rotation_vectors)
        twists = torch.as_tensor(
            alignment_twist_rad, dtype=object_pose.dtype, device=self.device
        ).reshape(-1)
        if (
            twists.numel() not in (1, object_pose.shape[0])
            or not torch.isfinite(twists).all()
        ):
            raise ValueError(
                "alignment_twist_rad must be scalar or match the object batch."
            )
        twists = twists.expand(object_pose.shape[0])
        twist_rotation = axis_angle_to_rotation_matrix(
            target[:, None, :] * twists[:, None, None] * fractions[None, :, None]
        )
        delta_rotation = torch.matmul(twist_rotation, delta_rotation)
        object_keyframes = object_pose[:, None].repeat(1, waypoint_count, 1, 1)
        object_keyframes[:, :, :3, :3] = torch.matmul(
            delta_rotation, object_pose[:, None, :3, :3]
        )
        if alignment_offset_m is not None:
            offset = alignment_offset_m.to(
                device=object_pose.device, dtype=object_pose.dtype
            )
            if offset.shape == (3,):
                offset = offset.expand(object_pose.shape[0], -1)
            if (
                offset.shape != (object_pose.shape[0], 3)
                or not torch.isfinite(offset).all()
            ):
                raise ValueError("alignment_offset_m must match the object batch.")
            object_keyframes[:, :, :3, 3] += offset[:, None] * fractions[None, :, None]
        return torch.matmul(object_keyframes, object_to_eef[:, None])

    def _axis_alignment_parameters(
        self,
        object_pose: torch.Tensor,
        internal_axis: torch.Tensor,
        target_axis: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return normalized source/target axes and the alignment rotation.

        The rotation is the shortest one, except when both axes lie within 60
        degrees of horizontal: then it turns about world Z until their headings
        agree and tilts by the remaining angle.
        """
        internal = internal_axis.to(device=self.device, dtype=torch.float32)
        internal = internal / torch.linalg.vector_norm(internal)
        source = torch.matmul(object_pose[:, :3, :3], internal)
        source = torch.nn.functional.normalize(source, dim=1)
        target = target_axis.to(device=self.device, dtype=torch.float32)
        if target.shape == (3,):
            target = target.unsqueeze(0).expand(self.num_envs, -1)
        elif target.shape != (self.num_envs, 3):
            raise ValueError(
                f"target_axis must have shape (3,) or ({self.num_envs}, 3)."
            )
        target = torch.nn.functional.normalize(target, dim=1)

        cross = torch.linalg.cross(source, target, dim=1)
        sin_angle = torch.linalg.vector_norm(cross, dim=1)
        cos_angle = torch.sum(source * target, dim=1).clamp(-1.0, 1.0)
        axis = cross / sin_angle.clamp_min(1.0e-8).unsqueeze(1)
        basis = torch.eye(3, dtype=torch.float32, device=self.device)
        reference = basis[torch.argmin(torch.abs(source), dim=1)]
        fallback_axis = torch.nn.functional.normalize(
            torch.linalg.cross(source, reference, dim=1), dim=1
        )
        # A half turn of a horizontal axis is about world Z: the object turns
        # around where it stands instead of rolling over. A vertical source
        # keeps the basis fallback above.
        up = basis[2].expand_as(source)
        vertical = up - torch.sum(up * source, dim=1, keepdim=True) * source
        upright = torch.linalg.vector_norm(vertical, dim=1) > 1.0e-3
        fallback_axis = torch.where(
            upright.unsqueeze(1),
            torch.nn.functional.normalize(vertical, dim=1),
            fallback_axis,
        )
        degenerate = sin_angle <= 1.0e-6
        axis = torch.where(degenerate.unsqueeze(1), fallback_axis, axis)
        angle = torch.atan2(sin_angle, cos_angle)
        opposite = degenerate & (cos_angle < 0.0)
        angle = torch.where(opposite, torch.full_like(angle, torch.pi), angle)

        # Axes near horizontal turn about world Z until their headings agree,
        # then tilt by the rest. For nearly opposite headings the shortest
        # rotation's axis follows the small vertical components and can roll
        # the object over instead of turning it around.
        source_heading = source[:, :2]
        target_heading = target[:, :2]
        level = (
            torch.linalg.vector_norm(source_heading, dim=1) > self._LEVEL_MIN_HORIZONTAL
        ) & (
            torch.linalg.vector_norm(target_heading, dim=1) > self._LEVEL_MIN_HORIZONTAL
        )
        if level.any():
            yaw = torch.atan2(
                source_heading[:, 0] * target_heading[:, 1]
                - source_heading[:, 1] * target_heading[:, 0],
                torch.sum(source_heading * target_heading, dim=1),
            )
            turn = axis_angle_to_rotation_matrix(basis[2] * yaw.unsqueeze(1))
            turned = torch.matmul(turn, source.unsqueeze(2)).squeeze(2)
            tilt_cross = torch.linalg.cross(turned, target, dim=1)
            tilt_sin = torch.linalg.vector_norm(tilt_cross, dim=1)
            tilt_angle = torch.atan2(
                tilt_sin, torch.sum(turned * target, dim=1).clamp(-1.0, 1.0)
            )
            tilt = axis_angle_to_rotation_matrix(
                tilt_cross
                / tilt_sin.clamp_min(1.0e-8).unsqueeze(1)
                * tilt_angle.unsqueeze(1)
            )
            rotation = axis_angle_from_quat(quat_from_matrix(torch.bmm(tilt, turn)))
            level_angle = torch.linalg.vector_norm(rotation, dim=1)
            level_axis = torch.where(
                (level_angle > 1.0e-6).unsqueeze(1),
                rotation / level_angle.clamp_min(1.0e-6).unsqueeze(1),
                axis,
            )
            axis = torch.where(level.unsqueeze(1), level_axis, axis)
            angle = torch.where(level, level_angle, angle)
        return source, target, axis, angle

    def _apply_upright_grasp_pre_rotation(
        self,
        grasp_xpos: torch.Tensor,
        rotation_axis: torch.Tensor,
        upright_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pre-rotate upright grasps to reduce the arm's table-side sweep."""
        if not upright_mask.any():
            return grasp_xpos
        delta = axis_angle_to_rotation_matrix(
            -rotation_axis * self._UPRIGHT_GRASP_PRE_ROTATION
        )
        if grasp_xpos.ndim == 4:
            delta = delta[:, None]
            upright_mask = upright_mask[:, None]
        rotated = grasp_xpos.clone()
        rotated[..., :3, :3] = delta @ grasp_xpos[..., :3, :3]
        return torch.where(upright_mask[..., None, None], rotated, grasp_xpos)

    @staticmethod
    def _motion_segment_lengths(
        sample_count: int,
        hand_interp_steps: int,
    ) -> tuple[int, int, int, int]:
        motion_count = sample_count - hand_interp_steps
        if motion_count < 4:
            raise ValueError(
                "Not enough waypoints for AxisAlign. Increase sample_count or "
                "decrease hand_interp_steps."
            )
        base, remainder = divmod(motion_count, 4)
        values = [base + (index < remainder) for index in range(4)]
        return values[0], values[1], values[2], values[3]

    @staticmethod
    def _require_axis_align_affordance(
        semantics: ObjectSemantics,
    ) -> AxisAlignAffordance:
        affordance = semantics.affordance
        if not isinstance(affordance, AxisAlignAffordance):
            raise ValueError("AxisAlign requires an AxisAlignAffordance.")
        return affordance


__all__ = ["AxisAlign", "AxisAlignGoal", "AxisAlignOptions"]
