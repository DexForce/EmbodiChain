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

"""Slide atomic skill implementation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real
from typing import ClassVar, Literal

import torch

from embodichain.lab.sim.affordance.sampling import AffordanceSample
from embodichain.lab.sim.atomic_skills._grasp_selection import (
    grasp_close_qpos,
    grasp_commands,
    offset_pose,
    plan_grasp_trajectory,
    pre_grasp_pose,
    reachable_path,
    sample_link_grasp,
)
from embodichain.lab.sim.affordance.interactions import SlideAffordance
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
    pad_trajectory_to_length,
    plan_named_arm_trajectory,
)
from embodichain.lab.sim.atomic_skills.requirements import (
    CARTESIAN_POSE_CAPABILITY,
    SkillBindingContract,
)
from embodichain.lab.sim.atomic_skills.state import PlanningContext
from embodichain.lab.sim.atomic_skills.trajectory_ops import (
    axis_translation_keyframes,
    interpolate_hand_qpos,
    resolve_pose_target,
    translate_pose_world,
)


@dataclass(frozen=True, slots=True)
class SlideJointTarget:
    """Absolute prismatic coordinate, in metres, with a calibrated axis sign.

    Args:
        articulation_id: Canonical articulation identity in the scene snapshot.
        joint_name: Exact observed prismatic joint name.
        position: Requested absolute joint position in metres.
        axis_sign: Maps increasing joint position to the affordance axis (+1/-1).
        tolerance: Position tolerance for an already-satisfied planning row.
    """

    articulation_id: str
    joint_name: str
    position: float
    axis_sign: int = field(kw_only=True)
    tolerance: float = 1.0e-4

    def __post_init__(self) -> None:
        for name in ("articulation_id", "joint_name"):
            value = getattr(self, name)
            if type(value) is not str or not value or value != value.strip():
                raise ValueError(f"{name} must be an exact non-empty identifier.")
        for name in ("position", "tolerance"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite real number.")
            object.__setattr__(self, name, float(value))
        if (
            self.tolerance <= 0
            or type(self.axis_sign) is not int
            or self.axis_sign not in (-1, 1)
        ):
            raise ValueError(
                "Slide joint targets require positive tolerance and axis_sign +/-1."
            )


@dataclass(frozen=True, slots=True, eq=False)
class SlideMotionGoal:
    """World TCP and rail direction for effect-free native Slide motion.

    Args:
        grasp_xpos: Explicit world grasp TCP transform.
        translation_axis: World rail direction; Options owns push/pull sign.
    """

    goal_kind: ClassVar[str] = "slide_motion"
    grasp_xpos: PoseGoalValue
    translation_axis: torch.Tensor

    def __post_init__(self) -> None:
        validate_pose_goal(self.grasp_xpos, "grasp_xpos", allow_waypoints=False)
        axis = self.translation_axis
        if axis.shape != (3,) or not torch.isfinite(axis).all() or axis.norm() < 1e-8:
            raise ValueError("translation_axis must be a finite nonzero world vector.")
        object.__setattr__(self, "translation_axis", axis.clone())


@dataclass(frozen=True, slots=True, eq=False)
class SlideGoal(ObjectSkillGoal):
    """Translating articulation link described by a slide affordance."""

    target_pose: PoseGoalValue
    """Link pose snapshot or late-bound stable scene-entity reference."""

    joint_target: SlideJointTarget | None = field(default=None, kw_only=True)
    """Optional absolute joint intent; otherwise preserve fixed-distance Options.

    Joint-target mode resolves fresh row-local distances and the pull/push
    direction during planning. Active rows must share one direction; already
    satisfied rows hold their observed pose. This does not verify physical effect.
    """

    def __post_init__(self) -> None:
        ObjectSkillGoal.__post_init__(self)
        validate_pose_goal(self.target_pose, "target_pose", allow_waypoints=False)
        if (
            self.joint_target is not None
            and type(self.joint_target) is not SlideJointTarget
        ):
            raise TypeError("joint_target must be exactly SlideJointTarget or None.")


@dataclass(frozen=True, slots=True, eq=False)
class SlideOptions(SkillOptions):
    """Per-invocation sliding behavior for a translating articulation link."""

    direction: Literal["pull", "push"] = "pull"
    """Whether to pull the part open or push it closed."""

    hand_interp_steps: int = 5
    """Number of waypoints used for each close/open hand segment."""

    approach_distance: float = 0.1
    """Distance from pre-grasp to grasp along the approach axis."""

    translation_distance: float = 0.15
    """Distance traveled along the pull or push direction."""

    preshape_fraction: float = 0.0
    """Fraction from the bound open to grasp command during approach and reach."""

    approach_along_grasp_axis: bool = False
    """Use TCP +Z for the push return and explicit motion-goal approach.

    Sampled grasps always approach along TCP +Z. Explicit slide motions
    default to the rail axis, independent of the recorded TCP orientation.
    """

    release_retreat_distance: float = 0.0
    """Distance opposite grasp Z while opening; zero holds the arm still."""

    push_approach_offset: tuple[float, float, float] | None = None
    """World XYZ offset (m) from the pre-grasp pose for an extra push waypoint."""

    def __post_init__(self) -> None:
        if self.push_approach_offset is not None:
            if len(self.push_approach_offset) != 3 or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in self.push_approach_offset
            ):
                raise ValueError(
                    "push_approach_offset must contain three finite numbers."
                )
            object.__setattr__(
                self, "push_approach_offset", tuple(self.push_approach_offset)
            )
        if self.direction not in ("pull", "push"):
            raise ValueError("direction must be either 'pull' or 'push'.")
        if self.hand_interp_steps < 1:
            raise ValueError("hand_interp_steps must be at least 1.")
        if not math.isfinite(self.approach_distance):
            raise ValueError("approach_distance must be finite.")
        if self.approach_distance < 0.0:
            raise ValueError("approach_distance must be non-negative.")
        if not math.isfinite(self.translation_distance):
            raise ValueError("translation_distance must be finite.")
        if self.translation_distance <= 0.0:
            raise ValueError("translation_distance must be positive.")
        for name in ("preshape_fraction", "release_retreat_distance"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number.")
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if self.preshape_fraction > 1.0:
            raise ValueError("preshape_fraction must not exceed one.")
        if type(self.approach_along_grasp_axis) is not bool:
            raise TypeError("approach_along_grasp_axis must be a boolean.")
        if self.release_retreat_distance > 0.0 and self.hand_interp_steps < 2:
            raise ValueError("Release retreat requires hand_interp_steps >= 2.")


class Slide(AtomicSkill[SlideGoal | SlideMotionGoal, SlideOptions]):
    """Open-loop approach, grasp, and axis-constrained sliding motion."""

    skill_id: ClassVar[str] = "slide"
    GoalType: ClassVar[tuple[type, ...]] = (SlideGoal, SlideMotionGoal)
    OptionsType: ClassVar[type] = SlideOptions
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
        request: ResolvedSkillRequest[
            SlideGoal | SlideMotionGoal,
            SlideOptions,
        ],
        context: PlanningContext,
    ) -> SkillPlan:
        """Plan the complete pull/push sequence without stepping simulation."""
        if request.motion_policy.strategy != "ik_interp":
            raise ValueError(
                "Slide requires strategy='ik_interp' because its contact path "
                "must preserve every Cartesian sample."
            )
        target = self.require_goal(request)
        affordance = (
            None
            if isinstance(target, SlideMotionGoal)
            else self._require_slide_affordance(target.semantics)
        )
        joint_target = target.joint_target if isinstance(target, SlideGoal) else None
        options = request.skill_options
        interpolation_dt = context.require_control_dt()
        # Resolve late-bound scene targets before any already-satisfied fast
        # path so invalid or low-confidence references fail at the goal
        # boundary instead of being reported as a successful hold.
        resolved_link_pose = (
            resolve_pose_goal(target.target_pose, context, name="target_pose")
            if isinstance(target, SlideGoal)
            else None
        )
        direction = options.direction
        displacement = None
        joint_valid = torch.ones(
            context.batch_size, dtype=torch.bool, device=self.device
        )
        reached = torch.zeros_like(joint_valid)
        diagnostics: PlannerDiagnostics | None = None
        if joint_target is not None:
            displacement, joint_valid, reached = self._joint_displacement(
                joint_target, affordance, context
            )
            active = joint_valid & ~reached
            diagnostics = PlannerDiagnostics(
                backend=self.planning_services.planner_name,
                metadata={
                    "joint_target": {
                        "articulation_id": joint_target.articulation_id,
                        "joint_name": joint_target.joint_name,
                        "position": joint_target.position,
                        "already_satisfied": reached.detach().cpu().tolist(),
                    }
                },
            )
            if not active.any():
                return self.build_plan(
                    request,
                    context,
                    success=reached,
                    trajectory=TimedTrajectory.from_uniform_step(
                        context.robot.qpos[:, None],
                        env_ids=context.env_ids,
                        step_dt=interpolation_dt,
                    ),
                    segment_lengths={"already_satisfied": 1},
                    diagnostics=diagnostics,
                )
            positive = displacement[active] > 0
            if positive.any() and not positive.all():
                raise ValueError(
                    "One Slide invocation requires the same direction for active joint-target rows."
                )
            direction = "push" if positive.all() else "pull"
        binding = request.binding
        motion_target = binding.endpoint("primary", "motion").require_target(
            JointPositionTarget
        )
        grasp = binding.endpoint("primary", "grasp")
        grasp_target = grasp.require_target(JointPositionTarget)
        control_part = motion_target.control_part
        arm_joint_ids = list(motion_target.joint_ids)
        start_arm_qpos = arm_qpos_from_state(context, arm_joint_ids)
        hand_open_qpos, hand_grasp_qpos = grasp_commands(
            grasp,
            num_envs=context.batch_size,
            device=self.device,
            dtype=context.robot.qpos.dtype,
        )

        if isinstance(target, SlideMotionGoal):
            grasp_xpos = resolve_pose_target(
                resolve_pose_goal(target.grasp_xpos, context, name="grasp_xpos"),
                num_envs=self.num_envs,
                device=self.device,
            )
            axis = target.translation_axis.to(grasp_xpos)
            translation_axis_world = (axis / axis.norm()).expand(self.num_envs, 3)
            grasp_success = torch.ones(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            grasp_metadata = {
                "grounding": "explicit_tcp",
                "physical_success": "unknown",
            }
            grasp_sample = AffordanceSample(grasp_success, grasp_xpos, grasp_metadata)
        else:
            link_pose = resolve_pose_target(
                resolved_link_pose,
                num_envs=self.num_envs,
                device=self.device,
            )
            translation_axis = affordance.translation_axis.to(
                device=self.device, dtype=torch.float32
            )
            translation_axis = translation_axis / torch.linalg.vector_norm(
                translation_axis
            )
            translation_axis_world = torch.matmul(
                link_pose[:, :3, :3], translation_axis
            )
            grasp_generator = self.planning_services.grasp_pose_generator(
                grasp_target.target_id
            )

            def feasible(poses: torch.Tensor) -> torch.Tensor:
                approach = pre_grasp_pose(poses, options.approach_distance)
                distance = (
                    displacement[:, None]
                    if displacement is not None
                    else (
                        -options.translation_distance
                        if direction == "pull"
                        else options.translation_distance
                    )
                )
                translated = offset_pose(
                    poses, (translation_axis_world * distance)[:, None]
                )
                route = [approach, poses, translated]
                if direction == "push" and options.push_approach_offset is not None:
                    route.insert(
                        0,
                        offset_pose(
                            approach, poses.new_tensor(options.push_approach_offset)
                        ),
                    )
                if options.release_retreat_distance:
                    route.append(
                        offset_pose(
                            translated,
                            -options.release_retreat_distance * poses[..., :3, 2],
                        )
                    )
                if direction == "push":
                    route.append(
                        self._push_return_pose(
                            poses, approach, translation_axis_world[:, None], options
                        )
                    )
                return reachable_path(
                    self.robot, control_part, start_arm_qpos, context.env_ids, route
                )

            grasp_sample = sample_link_grasp(
                affordance,
                grasp_generator,
                link_pose,
                translation_axis_world,
                context,
                (request.invocation_id or self.skill_id) + ":grasp",
                feasible,
                (hand_open_qpos, hand_grasp_qpos),
                fixed_grasp=GRASP_COMMAND in grasp.overridden_commands,
                reference_pose=lambda: self.robot.compute_fk(
                    qpos=start_arm_qpos,
                    name=control_part,
                    env_ids=context.env_ids,
                    to_matrix=True,
                ),
            )
            grasp_success = grasp_sample.success
        grasp_success = normalize_success_mask(
            grasp_success,
            num_envs=self.num_envs,
            device=self.device,
            name="Slide grasp-pose success",
        )
        if not grasp_success.any():
            if joint_target is not None and reached.any():
                return self.build_plan(
                    request,
                    context,
                    success=reached,
                    trajectory=TimedTrajectory.from_uniform_step(
                        context.robot.qpos[:, None],
                        env_ids=context.env_ids,
                        step_dt=interpolation_dt,
                    ),
                    segment_lengths={"already_satisfied": 1},
                    diagnostics=diagnostics,
                )
            return self.failed_plan(
                request,
                context,
                message="Failed to resolve an articulated-part grasp pose.",
            )

        def motion(
            selected: AffordanceSample,
        ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
            return self._plan_grasp_trajectory(
                request,
                context,
                selected.poses,
                translation_axis_world,
                direction,
                displacement,
                start_arm_qpos,
                (hand_open_qpos, grasp_close_qpos(selected, hand_grasp_qpos)),
            )

        active = joint_valid & ~reached
        if context.planning_mask is not None:
            active &= context.planning_mask
        grasp_sample, success, full, segment_lengths = plan_grasp_trajectory(
            grasp_sample, motion, active=active
        )
        if joint_target is not None:
            full[reached] = context.robot.qpos[reached, None]
            success = (success & joint_valid) | reached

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
            diagnostics=PlannerDiagnostics(
                backend=self.planning_services.planner_name,
                metadata={
                    **(diagnostics.metadata if diagnostics is not None else {}),
                    "affordance_sample": {"grasp": grasp_sample.metadata},
                    **(
                        grasp_sample.metadata
                        if isinstance(target, SlideMotionGoal)
                        else {}
                    ),
                },
            ),
            segment_lengths=segment_lengths,
            # Once reach completes, contact or the commanded slide may move the
            # articulated target. That self-induced motion must not recover.
            scene_dependency_end_segment=(
                "reach" if self._scene_dependencies(request) else None
            ),
        )

    def _plan_grasp_trajectory(
        self,
        request: ResolvedSkillRequest[SlideGoal | SlideMotionGoal, SlideOptions],
        context: PlanningContext,
        grasp_xpos: torch.Tensor,
        translation_axis_world: torch.Tensor,
        direction: str,
        displacement: torch.Tensor | None,
        start_arm_qpos: torch.Tensor,
        hand_commands: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
        """Plan the complete approach, slide, release, and optional return for one TCP."""
        options = request.skill_options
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
        interpolation_dt = context.require_control_dt()
        grasp_xpos = grasp_xpos.to(device=self.device, dtype=torch.float32)
        approach_axis = (
            translation_axis_world
            if isinstance(request.goal, SlideMotionGoal)
            and not options.approach_along_grasp_axis
            else grasp_xpos[:, :3, 2]
        )
        approach_xpos = offset_pose(
            grasp_xpos, -options.approach_distance * approach_axis
        )
        translation_sign = -1.0 if direction == "pull" else 1.0
        translated_xpos = translate_pose_world(
            grasp_xpos,
            translation_axis_world
            * (
                translation_sign * options.translation_distance
                if displacement is None
                else displacement[:, None]
            ),
        )

        motion_lengths = self._motion_segment_lengths(
            request.motion_policy.sample_count,
            options.hand_interp_steps,
            direction=direction,
        )
        approach_target = approach_xpos
        if direction == "push" and options.push_approach_offset is not None:
            clearance_pose = translate_pose_world(
                approach_xpos, approach_xpos.new_tensor(options.push_approach_offset)
            )
            approach_target = torch.stack((clearance_pose, approach_xpos), dim=1)
        approach_success, approach_arm = self._plan_pose_segment(
            approach_target,
            start_arm_qpos,
            control_part,
            request,
            motion_lengths[0],
            interpolation_dt=interpolation_dt,
        )
        reach_keyframes = axis_translation_keyframes(
            approach_xpos,
            grasp_xpos,
            approach_axis,
            n_waypoints=motion_lengths[1] - 1,
        )
        reach_success, reach_arm = self._plan_pose_segment(
            reach_keyframes,
            approach_arm[:, -1],
            control_part,
            request,
            motion_lengths[1],
            interpolation_dt=interpolation_dt,
            cartesian_linear=True,
        )
        translate_keyframes = axis_translation_keyframes(
            grasp_xpos,
            translated_xpos,
            translation_axis_world,
            n_waypoints=motion_lengths[2] - 1,
        )
        translate_success, translate_arm = self._plan_pose_segment(
            translate_keyframes,
            reach_arm[:, -1],
            control_part,
            request,
            motion_lengths[2],
            interpolation_dt=interpolation_dt,
            cartesian_linear=True,
        )
        success = approach_success & reach_success & translate_success

        release_arm: torch.Tensor | None = None
        released_xpos = translated_xpos
        if options.release_retreat_distance > 0.0:
            release_axis = -grasp_xpos[:, :3, 2]
            released_xpos = translate_pose_world(
                translated_xpos, release_axis * options.release_retreat_distance
            )
            release_keyframes = axis_translation_keyframes(
                translated_xpos,
                released_xpos,
                release_axis,
                n_waypoints=options.hand_interp_steps - 1,
            )
            release_success, release_arm = self._plan_pose_segment(
                release_keyframes,
                translate_arm[:, -1],
                control_part,
                request,
                options.hand_interp_steps,
                interpolation_dt=interpolation_dt,
                cartesian_linear=True,
            )
            success = success & release_success

        return_arm: torch.Tensor | None = None
        if direction == "push":
            return_target = self._push_return_pose(
                grasp_xpos, approach_xpos, translation_axis_world, options
            )
            return_axis = return_target[:, :3, 3] - released_xpos[:, :3, 3]
            return_axis = torch.where(
                torch.linalg.vector_norm(return_axis, dim=-1, keepdim=True) > 1.0e-6,
                return_axis,
                translation_axis_world,
            )
            return_keyframes = axis_translation_keyframes(
                released_xpos,
                return_target,
                return_axis,
                n_waypoints=motion_lengths[3] - 1,
            )
            return_success, return_arm = self._plan_pose_segment(
                return_keyframes,
                (translate_arm if release_arm is None else release_arm)[:, -1],
                control_part,
                request,
                motion_lengths[3],
                interpolation_dt=interpolation_dt,
                cartesian_linear=True,
            )
            success = success & return_success

        hand_preshape_qpos = torch.lerp(
            hand_open_qpos, hand_grasp_qpos, options.preshape_fraction
        )
        hand_close = interpolate_hand_qpos(
            hand_preshape_qpos,
            hand_grasp_qpos,
            n_waypoints=options.hand_interp_steps,
        )
        hand_open = interpolate_hand_qpos(
            hand_grasp_qpos,
            hand_open_qpos,
            n_waypoints=options.hand_interp_steps,
        )
        release_length = max(
            hand_open.shape[1],
            0 if release_arm is None else release_arm.shape[1],
        )
        hand_open = pad_trajectory_to_length(hand_open, release_length)
        release_arm_phase = (
            translate_arm[:, -1:].expand(-1, release_length, -1)
            if release_arm is None
            else pad_trajectory_to_length(release_arm, release_length)
        )
        named_parts: list[tuple[str, torch.Tensor]] = [
            ("approach", approach_arm),
            ("reach", reach_arm),
            ("close", hand_close),
            (direction, translate_arm),
            ("open", hand_open),
        ]
        if return_arm is not None:
            named_parts.append(("return", return_arm))

        segment_lengths = {name: part.shape[1] for name, part in named_parts}
        full = torch.empty(
            (self.num_envs, sum(segment_lengths.values()), self.robot_dof),
            dtype=context.robot.qpos.dtype,
            device=self.device,
        )
        full[:] = context.last_qpos.unsqueeze(1)
        offset = 0

        for arm in (approach_arm, reach_arm):
            stop = offset + arm.shape[1]
            full[:, offset:stop, arm_joint_ids] = arm
            full[:, offset:stop, hand_joint_ids] = hand_preshape_qpos.unsqueeze(1)
            offset = stop

        full[:, : approach_arm.shape[1], hand_joint_ids] = interpolate_hand_qpos(
            context.last_qpos[:, hand_joint_ids],
            hand_preshape_qpos,
            n_waypoints=approach_arm.shape[1],
        )

        stop = offset + hand_close.shape[1]
        full[:, offset:stop, arm_joint_ids] = reach_arm[:, -1].unsqueeze(1)
        full[:, offset:stop, hand_joint_ids] = hand_close
        offset = stop

        stop = offset + translate_arm.shape[1]
        full[:, offset:stop, arm_joint_ids] = translate_arm
        full[:, offset:stop, hand_joint_ids] = hand_grasp_qpos.unsqueeze(1)
        offset = stop

        stop = offset + hand_open.shape[1]
        full[:, offset:stop, arm_joint_ids] = release_arm_phase
        full[:, offset:stop, hand_joint_ids] = hand_open
        offset = stop

        if return_arm is not None:
            full[:, offset:, arm_joint_ids] = return_arm
            full[:, offset:, hand_joint_ids] = hand_open_qpos.unsqueeze(1)

        return success, full, segment_lengths

    @staticmethod
    def _push_return_pose(
        grasp: torch.Tensor,
        pre_grasp: torch.Tensor,
        rail_axis: torch.Tensor,
        options: SlideOptions,
    ) -> torch.Tensor:
        """Resolve the post-release endpoint for candidate or selected grasps."""
        if options.approach_along_grasp_axis:
            return pre_grasp
        return offset_pose(grasp, -options.approach_distance * rail_axis)

    @staticmethod
    def _joint_displacement(
        target: SlideJointTarget, affordance: SlideAffordance, context: PlanningContext
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not math.isclose(
            context.scene.timestamp, context.robot.timestamp, abs_tol=1e-9, rel_tol=0
        ):
            raise ValueError(
                "Slide joint and robot observations must share a timestamp."
            )
        limits = affordance.joint_limits
        if affordance.joint_name != target.joint_name or limits is None:
            raise ValueError(
                "Slide joint target requires matching named affordance limits."
            )
        if not limits[0] <= target.position <= limits[1]:
            raise ValueError("Slide joint target is outside its declared limits.")
        state = context.scene.articulation_joints.get(
            (target.articulation_id, target.joint_name)
        )
        if state is None:
            raise ValueError(
                "The exact Slide articulation joint observation is absent."
            )
        position = state.position
        if position.shape == (1,):
            position = position.reshape(1, 1).expand(context.batch_size, 1)
        if (
            position.shape != (context.batch_size, 1)
            or position.device != context.robot.qpos.device
        ):
            raise ValueError(
                "Slide joint observations must have shape (B, 1) on the planning device."
            )
        position = position[:, 0]
        valid = (
            torch.isfinite(position)
            & (position >= limits[0] - target.tolerance)
            & (position <= limits[1] + target.tolerance)
        )
        if state.valid_mask is not None:
            valid &= state.valid_mask
        delta = (target.position - position) * target.axis_sign
        reached = valid & (delta.abs() <= target.tolerance)
        return (
            torch.where(valid & ~reached, delta, torch.zeros_like(delta)),
            valid,
            reached,
        )

    @staticmethod
    def _require_slide_affordance(
        semantics: ObjectSemantics,
    ) -> SlideAffordance:
        affordance = semantics.affordance
        if not isinstance(affordance, SlideAffordance):
            raise ValueError("Slide requires a SlideAffordance.")
        return affordance

    @staticmethod
    def _motion_segment_lengths(
        sample_count: int,
        hand_interp_steps: int,
        *,
        direction: Literal["pull", "push"],
    ) -> tuple[int, ...]:
        motion_segment_count = 3 if direction == "pull" else 4
        motion_count = sample_count - 2 * hand_interp_steps
        if motion_count < 2 * motion_segment_count:
            raise ValueError(
                "Not enough waypoints for Slide. Increase "
                "sample_count or decrease hand_interp_steps."
            )
        base, remainder = divmod(motion_count, motion_segment_count)
        return tuple(
            base + (index < remainder) for index in range(motion_segment_count)
        )

    def _plan_pose_segment(
        self,
        target_pose: torch.Tensor,
        start_qpos: torch.Tensor,
        control_part: str,
        request: ResolvedSkillRequest[
            SlideGoal | SlideMotionGoal,
            SlideOptions,
        ],
        sample_count: int,
        *,
        interpolation_dt: float,
        cartesian_linear: bool = False,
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
        )


__all__ = [
    "SlideMotionGoal",
    "Slide",
    "SlideGoal",
    "SlideJointTarget",
    "SlideOptions",
]
