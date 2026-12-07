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

"""Tests for dynamic goals and closed-loop execution recovery."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import ClassVar
from unittest.mock import Mock

import pytest
import torch

from embodichain.lab.sim.atomic_skills import (
    SkillBinding,
    SkillInvocation,
    SkillOptions,
    SkillPlan,
    Affordance,
    AtomicSkill,
    AtomicSkillEngine,
    DynamicCollisionMode,
    EndEffectorPoseGoal,
    EndpointBinding,
    EndpointCommand,
    EndpointTrackingChannelBinding,
    EndpointTrackingFeedbackAddress,
    EntityState,
    EffectExpectationResult,
    ExecutionEventKind,
    ExecutionSession,
    ExecutionStatus,
    ExecutionTick,
    EffectVerificationRequirement,
    EffectVerificationResult,
    GraspGoal,
    HeldObjectGuardRequest,
    HeldObjectGuardResult,
    HeldObjectState,
    JointPositionPayload,
    JointPositionTarget,
    MotionPolicy,
    ObjectSemantics,
    PlannerDiagnostics,
    PlanningFailure,
    PlanningContext,
    PhaseEffectGateRequest,
    PhaseEffectGateRequirement,
    PhaseEffectGateResult,
    RecoveryPolicy,
    ResolvedSkillRequest,
    RobotObservation,
    RuntimeCommandFrame,
    SceneEntityPose,
    SceneSnapshot,
    SkillBindingContract,
    SkillEndpointRequirement,
    SkillResourceSlot,
    StateDelta,
    TaskState,
    TimedCommandSequence,
    TimedTrackingSequence,
    TimedTrajectory,
    TrackingFeedbackSourceRef,
    TrackingFrame,
    TrackingPolicy,
    TrackingProjectorRef,
    TrackingSetpoint,
    TrajectorySegment,
)
from embodichain.lab.sim.atomic_skills.goals import resolve_pose_goal
from embodichain.lab.sim.motion.planners import PlanOptions

CONTROL_DT = 0.02


def _effect_result(
    verification_id: int,
    success_mask: torch.Tensor,
    failure_mask: torch.Tensor,
    *,
    invalidation_mask: torch.Tensor | None = None,
    retry_mask: torch.Tensor | None = None,
    expectation_results: tuple[EffectExpectationResult, ...] = (),
) -> EffectVerificationResult:
    """Build an explicit terminal decision that retries failed rows by default."""
    return EffectVerificationResult(
        verification_id=verification_id,
        success_mask=success_mask,
        failure_mask=failure_mask,
        invalidation_mask=(
            torch.zeros_like(failure_mask)
            if invalidation_mask is None
            else invalidation_mask
        ),
        retry_mask=failure_mask if retry_mask is None else retry_mask,
        expectation_results=expectation_results,
    )


class DynamicAction(AtomicSkill[EndEffectorPoseGoal, SkillOptions]):
    """Test action whose terminal joint command follows a scene entity x pose."""

    skill_id: ClassVar[str] = "dynamic"
    GoalType: ClassVar[type] = EndEffectorPoseGoal
    binding_contract: ClassVar[SkillBindingContract] = SkillBindingContract(
        slots=(
            SkillResourceSlot(
                slot_id="primary",
                endpoints=(SkillEndpointRequirement(endpoint_id="motion"),),
            ),
        )
    )

    def __init__(self) -> None:
        super().__init__()
        self.plan_count = 0
        self.requests: list[ResolvedSkillRequest] = []

    def _plan(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        goal = self.require_goal(request)
        self.plan_count += 1
        self.requests.append(request)
        pose = resolve_pose_goal(goal.xpos, context, name="xpos")
        target = pose[:, 0, 3].unsqueeze(1).expand_as(context.robot.qpos)
        trajectory = TimedTrajectory.from_uniform_step(
            torch.stack([context.robot.qpos, target], dim=1),
            env_ids=context.env_ids,
            step_dt=0.1,
        )
        return self.build_plan(
            request,
            context,
            success=True,
            trajectory=trajectory,
        )


class PhaseGateAction(DynamicAction):
    """Three-frame action with one gate before its terminal segment."""

    skill_id: ClassVar[str] = "phase_gate"
    binding_contract: ClassVar[SkillBindingContract] = DynamicAction.binding_contract

    def _plan(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        goal = self.require_goal(request)
        self.plan_count += 1
        self.requests.append(request)
        pose = resolve_pose_goal(goal.xpos, context, name="xpos")
        target = pose[:, 0, 3].unsqueeze(1).expand_as(context.robot.qpos)
        midpoint = torch.lerp(context.robot.qpos, target, 0.5)
        trajectory = TimedTrajectory.from_uniform_step(
            torch.stack([context.robot.qpos, midpoint, target], dim=1),
            env_ids=context.env_ids,
            step_dt=0.1,
        )
        return self.build_plan(
            request,
            context,
            success=True,
            trajectory=trajectory,
            segment_lengths={"prepare": 2, "commit": 1},
        )


class ReleaseGateAction(DynamicAction):
    """Approach, release, and retract frames with a gate before the retract."""

    skill_id: ClassVar[str] = "release_gate"
    binding_contract: ClassVar[SkillBindingContract] = DynamicAction.binding_contract

    def _plan(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        goal = self.require_goal(request)
        self.plan_count += 1
        self.requests.append(request)
        pose = resolve_pose_goal(goal.xpos, context, name="xpos")
        target = pose[:, 0, 3].unsqueeze(1).expand_as(context.robot.qpos)
        frames = [torch.lerp(context.robot.qpos, target, k / 3.0) for k in range(4)]
        trajectory = TimedTrajectory.from_uniform_step(
            torch.stack(frames, dim=1),
            env_ids=context.env_ids,
            step_dt=0.1,
        )
        return self.build_plan(
            request,
            context,
            success=True,
            trajectory=trajectory,
            segment_lengths={"approach": 2, "release": 1, "retract": 1},
        )


class FailedPhaseGateAction(PhaseGateAction):
    """Fully failed planning attempt that never reaches a gated segment."""

    skill_id: ClassVar[str] = "failed_phase_gate"
    binding_contract: ClassVar[SkillBindingContract] = DynamicAction.binding_contract

    def _plan(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        return self.failed_plan(
            request,
            context,
            message="No feasible grasp was found.",
        )


class EffectAction(DynamicAction):
    """Dynamic test action that declares an attachment effect."""

    skill_id: ClassVar[str] = "effect"
    binding_contract: ClassVar[SkillBindingContract] = DynamicAction.binding_contract

    def _plan(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        goal = self.require_goal(request)
        pose = resolve_pose_goal(goal.xpos, context, name="xpos")
        target = pose[:, 0, 3].unsqueeze(1).expand_as(context.robot.qpos)
        semantics = ObjectSemantics(
            affordance=Affordance(),
            geometry={},
            entity_id="object",
            label="object",
        )
        held = HeldObjectState(
            semantics=semantics,
            object_to_eef=torch.eye(4),
            grasp_xpos=torch.eye(4),
        )
        trajectory = TimedTrajectory.from_uniform_step(
            torch.stack([context.robot.qpos, target], dim=1),
            env_ids=context.env_ids,
            step_dt=0.1,
        )
        return self.build_plan(
            request,
            context,
            success=True,
            trajectory=trajectory,
            expected_effects=StateDelta(held_object_updates={"arm": held}),
        )


class CandidateEffectAction(DynamicAction):
    """Dynamic action that owns an uncommitted attachment baseline."""

    skill_id: ClassVar[str] = "candidate_effect"
    binding_contract: ClassVar[SkillBindingContract] = DynamicAction.binding_contract

    def _plan(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        plan = super()._plan(request, context)
        held = HeldObjectState(
            semantics=ObjectSemantics(
                affordance=Affordance(),
                geometry={},
                label="object",
                entity_id="object",
            ),
            object_to_eef=torch.eye(4),
            grasp_xpos=torch.eye(4),
        )
        return replace(
            plan,
            effect_candidates=StateDelta(held_object_updates={"arm": held}),
        )


class StagedDynamicAction(DynamicAction):
    """Monitor its scene target only during a pre-contact segment."""

    skill_id: ClassVar[str] = "staged_dynamic"
    binding_contract: ClassVar[SkillBindingContract] = DynamicAction.binding_contract

    def _plan(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        plan = super()._plan(request, context)
        return replace(
            plan,
            segments=(
                TrajectorySegment("approach", 0, 1),
                TrajectorySegment("manipulate", 1, 2),
            ),
            scene_dependency_end_segment="approach",
        )


class VerificationOnlyAction(DynamicAction):
    """Dynamic action requiring a physical check without symbolic effects."""

    skill_id: ClassVar[str] = "verification_only"
    binding_contract: ClassVar[SkillBindingContract] = DynamicAction.binding_contract

    def _plan(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        goal = self.require_goal(request)
        pose = resolve_pose_goal(goal.xpos, context, name="xpos")
        target = pose[:, 0, 3].unsqueeze(1).expand_as(context.robot.qpos)
        return self.build_plan(
            request,
            context,
            success=True,
            trajectory=TimedTrajectory.from_uniform_step(
                torch.stack([context.robot.qpos, target], dim=1),
                env_ids=context.env_ids,
                step_dt=0.1,
            ),
            effect_verification=EffectVerificationRequirement(
                kind="physical.test_completion"
            ),
        )


class FailedEffectAction(EffectAction):
    """Effect-declaring action whose planner fails for every environment."""

    skill_id: ClassVar[str] = "failed_effect"
    binding_contract: ClassVar[SkillBindingContract] = DynamicAction.binding_contract

    def _plan(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        plan = super()._plan(request, context)
        return replace(
            plan,
            plan_success=torch.zeros_like(plan.plan_success),
            diagnostics=PlannerDiagnostics(
                backend="test",
                failure=PlanningFailure("planning_failed", retryable=True),
            ),
        )


class NonRetryablePlanningFailureAction(DynamicAction):
    """Reject one invalid goal without consuming action-retry budget."""

    skill_id: ClassVar[str] = "non_retryable_failure"
    binding_contract: ClassVar[SkillBindingContract] = DynamicAction.binding_contract

    def _plan(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        self.plan_count += 1
        return self.failed_plan(
            request,
            context,
            message="The grounded target violates the action contract.",
            failure_code="invalid_goal",
            retryable=False,
        )


class DiagnosticAction(DynamicAction):
    """Dynamic action exposing its installed plan for snapshot isolation tests."""

    skill_id: ClassVar[str] = "diagnostic"
    binding_contract: ClassVar[SkillBindingContract] = DynamicAction.binding_contract

    def __init__(self) -> None:
        super().__init__()
        self.metadata = {"solver": {"iterations": [3, 5]}}
        self.returned_plans: list[SkillPlan] = []

    def _plan(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        plan = super()._plan(request, context)
        plan = replace(
            plan,
            diagnostics=PlannerDiagnostics(
                backend="diagnostic",
                metadata=self.metadata,
            ),
        )
        self.returned_plans.append(plan)
        return plan


class WindowedDependencyAction(DynamicAction):
    """Stop monitoring a goal pose once its first command was issued."""

    skill_id: ClassVar[str] = "windowed_dependency"
    binding_contract: ClassVar[SkillBindingContract] = DynamicAction.binding_contract

    def _plan(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        plan = super()._plan(request, context)
        return replace(
            plan,
            scene_dependency_monitor_until={"target": 1},
        )


class MultiDependencyAction(DynamicAction):
    """Track the goal plus one auxiliary scene dependency."""

    skill_id: ClassVar[str] = "multi_dependency"
    binding_contract: ClassVar[SkillBindingContract] = DynamicAction.binding_contract

    def _scene_dependencies(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
    ) -> tuple[str, ...]:
        return tuple(sorted((*super()._scene_dependencies(request), "obstacle")))


class MixedEffectAction(EffectAction):
    """Effect action whose final environment row always fails planning."""

    skill_id: ClassVar[str] = "mixed_effect"
    binding_contract: ClassVar[SkillBindingContract] = DynamicAction.binding_contract

    def _plan(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        plan = super()._plan(request, context)
        plan_success = torch.ones_like(plan.plan_success)
        plan_success[-1] = False
        return replace(
            plan,
            plan_success=plan_success,
            diagnostics=PlannerDiagnostics(
                backend="test",
                failure=PlanningFailure("planning_failed", retryable=True),
            ),
        )


class NonuniformTimingAction(DynamicAction):
    """Test action with explicit nonuniform waypoint arrival intervals."""

    skill_id: ClassVar[str] = "nonuniform_timing"
    binding_contract: ClassVar[SkillBindingContract] = DynamicAction.binding_contract

    def _plan(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        goal = self.require_goal(request)
        pose = resolve_pose_goal(goal.xpos, context, name="xpos")
        target = pose[:, 0, 3].unsqueeze(1).expand_as(context.robot.qpos)
        positions = torch.stack(
            [context.robot.qpos, torch.lerp(context.robot.qpos, target, 0.5), target],
            dim=1,
        )
        dt = torch.tensor(
            [0.0, 0.1, 0.3], dtype=torch.float32, device=positions.device
        ).expand(context.batch_size, -1)
        trajectory = TimedTrajectory.from_positions(
            positions,
            env_ids=context.env_ids,
            dt=dt,
        )
        return self.build_plan(
            request,
            context,
            success=True,
            trajectory=trajectory,
        )


class DestinationSequenceAction(AtomicSkill[EndEffectorPoseGoal, SkillOptions]):
    """Emit a configured destination sequence across recovery plans."""

    skill_id: ClassVar[str] = "destination_sequence"
    GoalType: ClassVar[type] = EndEffectorPoseGoal
    binding_contract: ClassVar[SkillBindingContract] = SkillBindingContract(
        slots=(
            SkillResourceSlot(
                slot_id="primary",
                endpoints=(
                    SkillEndpointRequirement(endpoint_id="first"),
                    SkillEndpointRequirement(endpoint_id="second"),
                ),
            ),
        )
    )

    def __init__(
        self,
        destinations: tuple[str | None, ...],
        tracking_provider_revisions: tuple[str | None, ...] | None = None,
    ) -> None:
        super().__init__()
        self.destinations = destinations
        self.tracking_provider_revisions = tracking_provider_revisions
        self.plan_count = 0

    def _plan(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        self.require_goal(request)
        index = min(self.plan_count, len(self.destinations) - 1)
        endpoint_id = self.destinations[index]
        self.plan_count += 1
        if endpoint_id is None:
            commands = TimedCommandSequence(frames=(), env_ids=context.env_ids)
            return self.build_command_plan(
                request,
                context,
                success=False,
                commands=commands,
            )

        target = request.binding.endpoint("primary", endpoint_id).require_target(
            JointPositionTarget
        )
        joint_ids = list(target.joint_ids)
        frame = RuntimeCommandFrame(
            commands=(
                EndpointCommand(
                    target=target,
                    payload=JointPositionPayload(
                        positions=context.robot.qpos[:, joint_ids]
                    ),
                ),
            ),
            active_mask=torch.ones(
                context.batch_size,
                dtype=torch.bool,
                device=context.robot.qpos.device,
            ),
            env_ids=context.env_ids,
            hold_duration=torch.zeros(
                context.batch_size,
                dtype=torch.float32,
                device=context.robot.qpos.device,
            ),
        )
        plan = self.build_command_plan(
            request,
            context,
            success=True,
            commands=TimedCommandSequence(
                frames=(frame,),
                env_ids=context.env_ids,
            ),
        )
        if self.tracking_provider_revisions is None:
            return plan
        provider_revision = self.tracking_provider_revisions[index]
        if provider_revision is None or plan.tracking is None:
            return plan
        original = plan.tracking.frames[0].setpoints[0]
        changed = TrackingSetpoint(
            endpoint_key=original.endpoint_key,
            binding=EndpointTrackingChannelBinding(
                channel_id=original.binding.channel_id,
                source=TrackingFeedbackSourceRef(
                    provider_id=original.binding.source.provider_id,
                    revision=provider_revision,
                    address=original.binding.source.address,
                ),
                projector=TrackingProjectorRef(
                    projector_id=original.binding.projector.projector_id,
                    revision=original.binding.projector.revision,
                ),
            ),
            desired=original.desired,
        )
        return replace(
            plan,
            tracking=TimedTrackingSequence(
                plan.tracking.env_ids,
                (TrackingFrame((changed,)),),
            ),
        )


def _engine(batch_size: int = 1) -> tuple[AtomicSkillEngine, DynamicAction]:
    robot = Mock()
    robot.device = torch.device("cpu")
    robot.dof = 2
    robot.control_parts = {"arm": object()}
    robot.get_qpos.return_value = torch.zeros(batch_size, 2)
    robot.get_qvel.return_value = torch.zeros(batch_size, 2)
    robot.get_joint_ids.return_value = [0, 1]
    generator = Mock()
    generator.robot = robot
    generator.device = torch.device("cpu")
    generator.planner.cfg.planner_type = "stub"
    generator.supports_dynamic_collision_world = False
    engine = AtomicSkillEngine(generator, load_builtins=False)
    action = DynamicAction()
    engine.register(action)
    return engine, action


def _destination_engine(
    destinations: tuple[str | None, ...],
    tracking_provider_revisions: tuple[str | None, ...] | None = None,
) -> tuple[AtomicSkillEngine, DestinationSequenceAction]:
    robot = Mock()
    robot.device = torch.device("cpu")
    robot.dof = 2
    robot.control_parts = {"arm_a": object(), "arm_b": object()}
    robot.get_qpos.return_value = torch.zeros(1, 2)
    robot.get_qvel.return_value = torch.zeros(1, 2)
    robot.get_joint_ids.side_effect = lambda *, name: {
        "arm_a": [0],
        "arm_b": [1],
    }[name]
    generator = Mock()
    generator.robot = robot
    generator.device = torch.device("cpu")
    generator.planner.cfg.planner_type = "stub"
    generator.supports_dynamic_collision_world = False
    engine = AtomicSkillEngine(generator, load_builtins=False)
    action = DestinationSequenceAction(destinations, tracking_provider_revisions)
    engine.register(action)
    return engine, action


def _context(
    timestamp: float,
    qpos: float | tuple[float, ...],
    entity_x: float | tuple[float, ...],
    version: int,
    *,
    control_dt: float | None = None,
) -> PlanningContext:
    qpos_values = torch.as_tensor(qpos, dtype=torch.float32).reshape(-1)
    entity_x_values = torch.as_tensor(entity_x, dtype=torch.float32).reshape(-1)
    if qpos_values.shape != entity_x_values.shape:
        raise ValueError("qpos and entity_x must describe the same batch.")
    batch_size = int(qpos_values.shape[0])
    positions = qpos_values[:, None].expand(-1, 2).clone()
    pose = torch.eye(4).repeat(batch_size, 1, 1)
    pose[:, 0, 3] = entity_x_values
    return PlanningContext(
        robot=RobotObservation(
            timestamp=timestamp,
            qpos=positions,
            qvel=torch.zeros_like(positions),
        ),
        task=TaskState.empty(batch_size=batch_size, device="cpu"),
        scene=SceneSnapshot(
            timestamp=timestamp,
            version=version,
            entities={"target": EntityState(pose)},
        ),
        env_ids=torch.arange(batch_size, dtype=torch.long),
        control_dt=control_dt,
    )


def _with_held_object(
    context: PlanningContext,
    *,
    env_mask: torch.Tensor | None = None,
) -> PlanningContext:
    """Attach one verified test object to the logical arm resource."""
    semantics = ObjectSemantics(
        affordance=Affordance(),
        geometry={},
        label="object",
        entity_id="object",
    )
    held = HeldObjectState(
        semantics=semantics,
        object_to_eef=torch.eye(4),
        grasp_xpos=torch.eye(4),
        env_mask=env_mask,
    )
    return replace(
        context,
        task=TaskState(
            batch_size=context.batch_size,
            device=context.robot.qpos.device,
            held_objects={"arm": held},
        ),
    )


def _held_object_loss_result(
    request: HeldObjectGuardRequest,
    *,
    failure_mask: torch.Tensor,
    retry_mask: torch.Tensor,
) -> HeldObjectGuardResult:
    """Build a loss result exactly correlated with one guard request."""
    return HeldObjectGuardResult(
        verification_id=request.verification_id,
        object_id="object",
        attempt_generation=request.attempt_generation,
        invocation_index=request.invocation_index,
        next_waypoint_index=request.next_waypoint_index,
        failure_mask=failure_mask,
        state_invalidation=StateDelta(held_object_updates={"arm": None}),
        retry_mask=retry_mask,
        message="Observed object-to-endpoint slip.",
    )


def _phase_gate_result(
    request: PhaseEffectGateRequest,
    *,
    success_mask: torch.Tensor,
    failure_mask: torch.Tensor,
    retry_mask: torch.Tensor | None = None,
) -> PhaseEffectGateResult:
    """Build one result exactly correlated with a pending segment-entry gate."""
    return PhaseEffectGateResult(
        verification_id=request.verification_id,
        gate_id=request.gate_id,
        attempt_generation=request.attempt_generation,
        invocation_index=request.invocation_index,
        next_waypoint_index=request.next_waypoint_index,
        success_mask=success_mask,
        failure_mask=failure_mask,
        retry_mask=(failure_mask.clone() if retry_mask is None else retry_mask),
    )


def _multi_dependency_context(
    timestamp: float,
    *,
    target_x: float,
    obstacle_x: float | None,
    version: int,
    target_yaw: float = 0.0,
) -> PlanningContext:
    """Build one-row context with an optional auxiliary dependency."""
    context = _context(timestamp, 0.0, target_x, version)
    entities = dict(context.scene.entities)
    target_pose = entities["target"].pose
    cosine = math.cos(target_yaw)
    sine = math.sin(target_yaw)
    target_pose[:, 0, 0] = cosine
    target_pose[:, 0, 1] = -sine
    target_pose[:, 1, 0] = sine
    target_pose[:, 1, 1] = cosine
    entities["target"] = EntityState(target_pose)
    if obstacle_x is not None:
        obstacle_pose = torch.eye(4).unsqueeze(0)
        obstacle_pose[:, 0, 3] = obstacle_x
        entities["obstacle"] = EntityState(obstacle_pose)
    return PlanningContext(
        robot=context.robot,
        task=context.task,
        scene=SceneSnapshot(
            timestamp=timestamp,
            version=version,
            entities=entities,
        ),
        env_ids=context.env_ids,
    )


def _collision_context(
    timestamp: float,
    qpos: torch.Tensor,
    obstacle_x: torch.Tensor,
    collision_revision: int | tuple[int, ...],
) -> PlanningContext:
    """Build a scene whose obstacle is independent from the action goal."""
    batch_size = int(qpos.shape[0])
    target_pose = torch.eye(4).repeat(batch_size, 1, 1)
    target_pose[:, 0, 3] = 0.2
    obstacle_pose = torch.eye(4).repeat(batch_size, 1, 1)
    obstacle_pose[:, 0, 3] = obstacle_x
    return PlanningContext(
        robot=RobotObservation(
            timestamp=timestamp,
            qpos=qpos,
            qvel=torch.zeros_like(qpos),
        ),
        task=TaskState.empty(batch_size=batch_size, device="cpu"),
        scene=SceneSnapshot(
            timestamp=timestamp,
            version=int(timestamp > 0.0),
            entities={
                "target": EntityState(target_pose),
                "obstacle": EntityState(obstacle_pose),
            },
            collision_world_revision=collision_revision,
            collision_entity_ids=("obstacle",),
        ),
        env_ids=torch.arange(batch_size, dtype=torch.long),
    )


def _invocation(
    engine: AtomicSkillEngine,
    *,
    skill_id: str = "dynamic",
    max_replans: int = 2,
    max_skill_retries: int = 2,
    skill_timeout: float = 30.0,
    strategy: str = "ik_interp",
    dynamic_collision_mode: DynamicCollisionMode = DynamicCollisionMode.AUTO,
) -> SkillInvocation[EndEffectorPoseGoal]:
    return SkillInvocation(
        skill_id=skill_id,
        goal=EndEffectorPoseGoal(SceneEntityPose("target")),
        binding=engine.planning_services.bind_control_parts(
            DynamicAction.binding_contract,
            {"primary": {"motion": "arm"}},
        ),
        motion_policy=MotionPolicy(
            sample_count=2,
            strategy=strategy,
            dynamic_collision_mode=dynamic_collision_mode,
        ),
        recovery_policy=RecoveryPolicy(
            max_replans=max_replans,
            max_skill_retries=max_skill_retries,
            goal_translation_threshold=0.02,
            skill_timeout=skill_timeout,
        ),
        invocation_id="dynamic-call",
    )


def _destination_invocation(
    engine: AtomicSkillEngine,
) -> SkillInvocation[EndEffectorPoseGoal]:
    return SkillInvocation(
        skill_id=DestinationSequenceAction.skill_id,
        goal=EndEffectorPoseGoal(SceneEntityPose("target")),
        binding=engine.bind_control_parts(
            DestinationSequenceAction.skill_id,
            {
                "primary": {
                    "first": "arm_a",
                    "second": "arm_b",
                }
            },
        ),
        recovery_policy=RecoveryPolicy(
            max_replans=2,
            max_skill_retries=1,
            goal_translation_threshold=0.02,
        ),
        invocation_id="destination-call",
    )


def _phase_gate_invocation(
    engine: AtomicSkillEngine,
    *,
    skill_id: str = PhaseGateAction.skill_id,
    segment_name: str = "commit",
    max_skill_retries: int = 2,
) -> SkillInvocation[EndEffectorPoseGoal]:
    """Build a test invocation whose core owns one named segment gate."""
    base = _invocation(
        engine,
        skill_id=skill_id,
        max_skill_retries=max_skill_retries,
    )
    return replace(
        base,
        phase_effect_gates=(
            PhaseEffectGateRequirement(
                gate_id="physical_ready",
                segment_name=segment_name,
            ),
        ),
    )


def _effect_session(
    *,
    batch_size: int = 1,
    max_skill_retries: int = 2,
    skill_timeout: float = 30.0,
    eligible_mask: torch.Tensor | None = None,
    action: DynamicAction | None = None,
    task_state: TaskState | None = None,
) -> tuple[ExecutionSession, ExecutionTick]:
    """Advance a test effect action to its verification boundary."""
    engine, _ = _engine(batch_size=batch_size)
    selected_action = EffectAction() if action is None else action
    engine.register(selected_action)
    base = _invocation(
        engine,
        max_skill_retries=max_skill_retries,
        skill_timeout=skill_timeout,
    )
    invocation = SkillInvocation(
        skill_id=selected_action.skill_id,
        goal=base.goal,
        binding=base.binding,
        motion_policy=base.motion_policy,
        recovery_policy=base.recovery_policy,
    )
    qpos = tuple(0.0 for _ in range(batch_size))
    target = tuple(0.2 for _ in range(batch_size))
    initial_context = _context(0.0, qpos, target, 0)
    if task_state is not None:
        initial_context = replace(initial_context, task=task_state)
    session = engine.start(
        (invocation,),
        initial_context,
        eligible_mask=eligible_mask,
    )
    session.tick(_context(0.0, qpos, target, 0))
    session.tick(_context(0.1, qpos, target, 0))
    waiting = session.tick(_context(0.2, target, target, 0))
    assert waiting.pending_effect is not None
    return session, waiting


def _joint_positions(command: RuntimeCommandFrame | None) -> torch.Tensor:
    """Return the only joint-position payload emitted by the test action."""
    assert command is not None
    assert len(command.commands) == 1
    payload = command.commands[0].payload
    assert isinstance(payload, JointPositionPayload)
    return payload.positions


def test_session_completes_incremental_command_sequence() -> None:
    engine, _ = _engine()
    session = engine.start((_invocation(engine),), _context(0.0, 0.0, 0.2, 0))

    first = session.tick(_context(0.0, 0.0, 0.2, 0))
    second = session.tick(_context(0.1, 0.0, 0.2, 0))
    final = session.tick(_context(0.2, 0.2, 0.2, 0))

    assert torch.all(_joint_positions(first.command) == 0.0)
    assert all(event.invocation_id == "dynamic-call" for event in first.events)
    assert torch.all(_joint_positions(second.command) == 0.2)
    assert final.status is ExecutionStatus.COMPLETED
    assert final.eligible_mask.tolist() == [True]


@pytest.mark.parametrize(
    ("segment_name", "message"),
    (("missing", "missing segment"), ("prepare", "first trajectory segment")),
)
def test_phase_effect_gate_requires_a_noninitial_named_segment(
    segment_name: str,
    message: str,
) -> None:
    engine, _ = _engine()
    engine.register(PhaseGateAction())

    with pytest.raises(ValueError, match=message):
        engine.start(
            (_phase_gate_invocation(engine, segment_name=segment_name),),
            _context(0.0, 0.0, 0.2, 0),
        )


def test_fully_failed_plan_preserves_diagnostics_before_phase_gate_validation() -> None:
    engine, _ = _engine()
    action = FailedPhaseGateAction()
    engine.register(action)

    session = engine.start(
        (
            _phase_gate_invocation(
                engine,
                skill_id=FailedPhaseGateAction.skill_id,
            ),
        ),
        _context(0.0, 0.0, 0.2, 0),
    )

    assert not session.active_plan.plan_success.any()
    assert session.active_plan.diagnostics.failure == PlanningFailure(
        "planning_failed",
        retryable=True,
    )


def test_unresolved_phase_effect_gate_replays_preceding_command_for_full_cohort() -> (
    None
):
    engine, _ = _engine(batch_size=2)
    action = PhaseGateAction()
    engine.register(action)
    initial = _context(0.0, (0.0, 0.0), (0.2, 0.4), 0)
    session = engine.start((_phase_gate_invocation(engine),), initial)

    first = session.tick(initial)
    assert session.last_commanded_plan_sample[1] == 0
    boundary = session.tick(_context(0.1, (0.0, 0.0), (0.2, 0.4), 0))
    assert session.last_commanded_plan_sample[1] == 1
    request = boundary.pending_phase_effect_gate
    assert request is not None
    assert request.gate_id == "physical_ready"
    assert request.segment_name == "commit"
    assert request.next_waypoint_index == 2
    assert request.env_mask.tolist() == [True, True]
    assert torch.allclose(_joint_positions(first.command), torch.zeros(2, 2))
    predecessor = _joint_positions(boundary.command)
    assert torch.allclose(predecessor, torch.tensor([[0.1, 0.1], [0.2, 0.2]]))

    unresolved = session.tick(
        _context(0.2, (0.1, 0.2), (0.2, 0.4), 0),
        phase_effect_gate_result=_phase_gate_result(
            request,
            success_mask=torch.tensor([True, False]),
            failure_mask=torch.tensor([False, False]),
        ),
    )

    assert unresolved.status is ExecutionStatus.RUNNING
    assert session.last_commanded_plan_sample[1] == 1
    assert unresolved.pending_phase_effect_gate is not None
    assert unresolved.pending_phase_effect_gate.verification_id == (
        request.verification_id + 1
    )
    assert unresolved.pending_phase_effect_gate.next_waypoint_index == 2
    assert torch.equal(_joint_positions(unresolved.command), predecessor)
    assert unresolved.command is not None
    assert unresolved.command.active_mask.tolist() == [True, True]
    assert unresolved.task_state.held_objects == {}
    kinds = [event.kind for event in (*boundary.events, *unresolved.events)]
    assert kinds.count(ExecutionEventKind.PHASE_EFFECT_GATE_REQUIRED) == 1
    assert ExecutionEventKind.PHASE_EFFECT_GATE_SATISFIED not in kinds
    assert action.plan_count == 1


def test_phase_effect_gate_success_unlocks_segment_without_committing_task_state() -> (
    None
):
    engine, _ = _engine(batch_size=2)
    engine.register(PhaseGateAction())
    initial = _context(0.0, (0.0, 0.0), (0.2, 0.4), 0)
    session = engine.start((_phase_gate_invocation(engine),), initial)
    session.tick(initial)
    boundary = session.tick(_context(0.1, (0.0, 0.0), (0.2, 0.4), 0))
    request = boundary.pending_phase_effect_gate
    assert request is not None

    released = session.tick(
        _context(0.2, (0.1, 0.2), (0.2, 0.4), 0),
        phase_effect_gate_result=_phase_gate_result(
            request,
            success_mask=torch.tensor([True, True]),
            failure_mask=torch.tensor([False, False]),
        ),
    )

    assert released.pending_phase_effect_gate is None
    assert torch.allclose(
        _joint_positions(released.command),
        torch.tensor([[0.2, 0.2], [0.4, 0.4]]),
    )
    assert released.task_state.held_objects == {}
    satisfied = next(
        event
        for event in released.events
        if event.kind is ExecutionEventKind.PHASE_EFFECT_GATE_SATISFIED
    )
    assert satisfied.env_mask.tolist() == [True, True]


def test_phase_effect_gate_contradiction_retries_action_without_state_mutation() -> (
    None
):
    engine, _ = _engine(batch_size=2)
    action = PhaseGateAction()
    engine.register(action)
    initial = _context(0.0, (0.0, 0.0), (0.2, 0.4), 0)
    session = engine.start(
        (_phase_gate_invocation(engine, max_skill_retries=1),),
        initial,
    )
    session.tick(initial)
    boundary = session.tick(_context(0.1, (0.0, 0.0), (0.2, 0.4), 0))
    request = boundary.pending_phase_effect_gate
    assert request is not None

    retried = session.tick(
        _context(0.2, (0.1, 0.2), (0.2, 0.4), 0),
        phase_effect_gate_result=_phase_gate_result(
            request,
            success_mask=torch.tensor([False, True]),
            failure_mask=torch.tensor([True, False]),
            retry_mask=torch.tensor([True, False]),
        ),
    )

    assert retried.status is ExecutionStatus.RUNNING
    assert retried.pending_phase_effect_gate is None
    assert retried.command is not None
    assert retried.command.active_mask.tolist() == [True, True]
    assert action.plan_count == 2
    assert session.plan_attempts[-1].attempt_generation == 1
    assert session.plan_attempts[-1].skill_retry_counts == (1, 0)
    assert retried.task_state.held_objects == {}
    kinds = [event.kind for event in retried.events]
    assert ExecutionEventKind.PHASE_EFFECT_GATE_FAILED in kinds
    assert ExecutionEventKind.SKILL_RETRY in kinds


def test_stale_phase_effect_gate_result_is_rejected_after_unresolved_poll() -> None:
    engine, _ = _engine()
    engine.register(PhaseGateAction())
    initial = _context(0.0, 0.0, 0.2, 0)
    session = engine.start((_phase_gate_invocation(engine),), initial)
    session.tick(initial)
    boundary = session.tick(_context(0.1, 0.0, 0.2, 0))
    request = boundary.pending_phase_effect_gate
    assert request is not None
    unresolved = session.tick(
        _context(0.2, 0.1, 0.2, 0),
        phase_effect_gate_result=_phase_gate_result(
            request,
            success_mask=torch.tensor([False]),
            failure_mask=torch.tensor([False]),
        ),
    )
    assert unresolved.pending_phase_effect_gate is not None

    with pytest.raises(ValueError, match="verification_id"):
        session.tick(
            _context(0.3, 0.1, 0.2, 0),
            phase_effect_gate_result=_phase_gate_result(
                request,
                success_mask=torch.tensor([True]),
                failure_mask=torch.tensor([False]),
            ),
        )


def test_held_object_loss_retries_only_failed_row_with_reconciled_state() -> None:
    engine, _ = _engine(batch_size=2)
    initial = _with_held_object(
        _context(
            0.0,
            (0.0, 0.0),
            (0.2, 0.2),
            0,
            control_dt=CONTROL_DT,
        )
    )
    session = engine.start(
        (_invocation(engine, max_skill_retries=1),),
        initial,
    )
    request = session.held_object_guard_request
    assert request is not None
    assert request.attempt_generation == 0
    assert request.invocation_index == 0
    assert request.next_waypoint_index == 0
    assert request.segment_name == "dynamic"
    assert request.env_mask.tolist() == [True, True]
    assert request.allowed_held_object_relations == (("arm", "object"),)
    assert request.allowed_coordinated_held_object_relations == ()

    retried = session.tick(
        initial,
        held_object_guard_result=_held_object_loss_result(
            request,
            failure_mask=torch.tensor([True, False]),
            retry_mask=torch.tensor([True, False]),
        ),
    )

    assert retried.status is ExecutionStatus.RUNNING
    assert retried.command is not None
    assert retried.command.active_mask.tolist() == [True, True]
    held = retried.task_state.get_held_object("arm")
    assert held is not None and held.env_mask is not None
    assert held.env_mask.tolist() == [False, True]
    lost = next(
        event
        for event in retried.events
        if event.kind is ExecutionEventKind.HELD_OBJECT_LOST
    )
    retry = next(
        event
        for event in retried.events
        if event.kind is ExecutionEventKind.SKILL_RETRY
    )
    assert lost.env_mask.tolist() == [True, False]
    assert retry.env_mask.tolist() == [True, False]
    assert session.plan_attempts[-1].skill_retry_counts == (1, 0)
    assert session.latest_context.control_dt == pytest.approx(CONTROL_DT)


def test_held_object_loss_result_requires_state_invalidation() -> None:
    with pytest.raises(ValueError, match="must contain relation removals"):
        HeldObjectGuardResult(
            verification_id=0,
            object_id="object",
            attempt_generation=0,
            invocation_index=0,
            next_waypoint_index=0,
            failure_mask=torch.tensor([True]),
            state_invalidation=StateDelta(),
            retry_mask=torch.tensor([False]),
        )


def test_held_object_guard_authorizes_action_owned_effect_candidate() -> None:
    engine, _ = _engine()
    engine.register(CandidateEffectAction())
    initial = _context(0.0, 0.0, 0.2, 0)
    session = engine.start(
        (_invocation(engine, skill_id=CandidateEffectAction.skill_id),),
        initial,
    )
    request = session.held_object_guard_request
    assert request is not None
    assert request.allowed_held_object_relations == (("arm", "object"),)

    result = HeldObjectGuardResult(
        verification_id=request.verification_id,
        object_id="object",
        attempt_generation=request.attempt_generation,
        invocation_index=request.invocation_index,
        next_waypoint_index=request.next_waypoint_index,
        failure_mask=torch.tensor([True]),
        state_invalidation=StateDelta(held_object_updates={"arm": None}),
        retry_mask=torch.tensor([False]),
    )

    tick = session.tick(initial, held_object_guard_result=result)

    assert tick.status is ExecutionStatus.FAILED
    assert any(
        event.kind is ExecutionEventKind.HELD_OBJECT_LOST for event in tick.events
    )


def test_held_object_guard_rejects_unauthorized_state_invalidation() -> None:
    engine, _ = _engine()
    initial = _with_held_object(_context(0.0, 0.0, 0.2, 0))
    session = engine.start((_invocation(engine),), initial)
    request = session.held_object_guard_request
    assert request is not None

    result = HeldObjectGuardResult(
        verification_id=request.verification_id,
        object_id="object",
        attempt_generation=request.attempt_generation,
        invocation_index=request.invocation_index,
        next_waypoint_index=request.next_waypoint_index,
        failure_mask=torch.tensor([True]),
        state_invalidation=StateDelta(held_object_updates={"unrelated_resource": None}),
        retry_mask=torch.tensor([False]),
    )
    with pytest.raises(ValueError, match="authorized relation set"):
        session.tick(initial, held_object_guard_result=result)


def test_held_object_guard_rejects_wrong_object_identity_on_authorized_key() -> None:
    engine, _ = _engine()
    initial = _with_held_object(_context(0.0, 0.0, 0.2, 0))
    session = engine.start((_invocation(engine),), initial)
    request = session.held_object_guard_request
    assert request is not None

    result = HeldObjectGuardResult(
        verification_id=request.verification_id,
        object_id="another_object",
        attempt_generation=request.attempt_generation,
        invocation_index=request.invocation_index,
        next_waypoint_index=request.next_waypoint_index,
        failure_mask=torch.tensor([True]),
        state_invalidation=StateDelta(held_object_updates={"arm": None}),
        retry_mask=torch.tensor([False]),
    )
    with pytest.raises(ValueError, match="key/object identity"):
        session.tick(initial, held_object_guard_result=result)


def test_stale_held_object_guard_result_is_rejected_within_same_attempt() -> None:
    engine, _ = _engine()
    initial = _with_held_object(_context(0.0, 0.0, 0.2, 0))
    session = engine.start((_invocation(engine),), initial)
    first_request = session.held_object_guard_request
    assert first_request is not None

    session.tick(initial)
    current_request = session.held_object_guard_request
    assert current_request is not None
    assert current_request.verification_id == first_request.verification_id + 1

    stale = HeldObjectGuardResult(
        verification_id=first_request.verification_id,
        object_id="object",
        attempt_generation=current_request.attempt_generation,
        invocation_index=current_request.invocation_index,
        next_waypoint_index=current_request.next_waypoint_index,
        failure_mask=torch.tensor([False]),
        state_invalidation=StateDelta(),
        retry_mask=torch.tensor([False]),
    )
    with pytest.raises(ValueError, match="verification_id"):
        session.tick(initial, held_object_guard_result=stale)


def test_nonretry_held_object_loss_fails_row_while_peer_continues() -> None:
    engine, _ = _engine(batch_size=2)
    initial = _with_held_object(_context(0.0, (0.0, 0.0), (0.2, 0.2), 0))
    session = engine.start((_invocation(engine),), initial)
    request = session.held_object_guard_request
    assert request is not None

    partial = session.tick(
        initial,
        held_object_guard_result=_held_object_loss_result(
            request,
            failure_mask=torch.tensor([True, False]),
            retry_mask=torch.tensor([False, False]),
        ),
    )

    assert partial.status is ExecutionStatus.RUNNING
    assert partial.eligible_mask.tolist() == [False, True]
    assert partial.command is not None
    assert partial.command.active_mask.tolist() == [False, True]
    held = partial.task_state.get_held_object("arm")
    assert held is not None and held.env_mask is not None
    assert held.env_mask.tolist() == [False, True]
    event_masks = {
        event.kind: event.env_mask.tolist()
        for event in partial.events
        if event.kind
        in {
            ExecutionEventKind.HELD_OBJECT_LOST,
            ExecutionEventKind.RECOVERY_REQUIRED,
        }
    }
    assert event_masks == {
        ExecutionEventKind.HELD_OBJECT_LOST: [True, False],
        ExecutionEventKind.RECOVERY_REQUIRED: [True, False],
    }
    assert len(session.plan_attempts) == 1
    assert session.plan_attempts[0].skill_retry_counts == (0, 0)


def test_missing_or_out_of_phase_held_object_guard_result_preserves_state() -> None:
    engine, _ = _engine()
    action = EffectAction()
    engine.register(action)
    initial = _with_held_object(_context(0.0, 0.0, 0.2, 0))
    base = _invocation(engine)
    invocation = SkillInvocation(
        skill_id=action.skill_id,
        goal=base.goal,
        binding=base.binding,
        motion_policy=base.motion_policy,
        recovery_policy=base.recovery_policy,
    )
    session = engine.start((invocation,), initial)

    first = session.tick(initial)
    assert first.task_state.get_held_object("arm") is not None
    session.tick(_with_held_object(_context(0.1, 0.0, 0.2, 0)))
    pending = session.tick(_with_held_object(_context(0.2, 0.2, 0.2, 0)))

    assert pending.pending_effect is not None
    assert session.held_object_guard_request is None
    preserved = session.tick(_with_held_object(_context(0.21, 0.2, 0.2, 0)))
    held = preserved.task_state.get_held_object("arm")
    assert held is not None and held.env_mask is not None
    assert held.env_mask.tolist() == [True]


def test_initial_eligibility_is_owned_and_masks_commands() -> None:
    engine, _ = _engine(batch_size=2)
    initial = _context(0.0, (0.0, 0.0), (0.2, 0.4), 0)
    eligible_mask = torch.tensor([True, False])

    session = engine.start(
        (_invocation(engine),),
        initial,
        eligible_mask=eligible_mask,
    )
    eligible_mask.fill_(False)
    observed_mask = session.eligible_mask
    observed_mask.fill_(False)
    tick = session.tick(initial)

    assert session.eligible_mask.tolist() == [True, False]
    assert tick.command is not None
    assert tick.command.active_mask.tolist() == [True, False]


def test_all_rows_planning_failure_skips_inactive_command_frames() -> None:
    engine, _ = _engine()
    action = FailedEffectAction()
    engine.register(action)
    base = _invocation(engine, max_skill_retries=0)
    invocation = SkillInvocation(
        skill_id=action.skill_id,
        goal=base.goal,
        binding=base.binding,
        motion_policy=base.motion_policy,
        recovery_policy=base.recovery_policy,
    )
    session = engine.start((invocation,), _context(0.0, 0.0, 0.2, 0))

    failed = session.tick(_context(0.0, 0.0, 0.2, 0))

    assert failed.command is None
    assert failed.status is ExecutionStatus.FAILED
    assert failed.eligible_mask.tolist() == [False]
    assert any(
        event.kind is ExecutionEventKind.SKILL_PLANNING_FAILED
        for event in failed.events
    )


def test_non_retryable_planning_failure_fails_without_spending_retry_budget() -> None:
    engine, _ = _engine()
    action = NonRetryablePlanningFailureAction()
    engine.register(action)
    invocation = _invocation(
        engine,
        skill_id=action.skill_id,
        max_skill_retries=5,
    )

    session = engine.start((invocation,), _context(0.0, 0.0, 0.2, 0))
    failed = session.tick(_context(0.0, 0.0, 0.2, 0))

    assert failed.status is ExecutionStatus.FAILED
    assert action.plan_count == 1
    assert len(session.plan_attempts) == 1
    assert not any(
        event.kind is ExecutionEventKind.SKILL_RETRY for event in failed.events
    )
    planning_event = next(
        event
        for event in failed.events
        if event.kind is ExecutionEventKind.SKILL_PLANNING_FAILED
    )
    assert planning_event.failure_code == "invalid_goal"
    assert planning_event.retryable is False
    failure = session.plan_attempts[0].plan.diagnostics.failure
    assert failure is not None
    assert failure.code == "invalid_goal"
    assert not failure.retryable


def test_execution_events_report_named_trajectory_segment_entries() -> None:
    engine, _ = _engine()
    action = PhaseGateAction()
    engine.register(action)
    invocation = _invocation(engine, skill_id=action.skill_id)
    session = engine.start((invocation,), _context(0.0, 0.0, 0.2, 0))

    ticks = (
        session.tick(_context(0.0, 0.0, 0.2, 0)),
        session.tick(_context(0.1, 0.0, 0.2, 0)),
        session.tick(_context(0.2, 0.1, 0.2, 0)),
    )
    entries = [
        event
        for tick in ticks
        for event in tick.events
        if event.kind is ExecutionEventKind.TRAJECTORY_SEGMENT_ENTERED
    ]

    assert [event.segment_name for event in entries] == ["prepare", "commit"]
    assert [event.env_mask.tolist() for event in entries] == [[True], [True]]


def test_plan_attempt_records_snapshot_nested_metadata_at_installation() -> None:
    engine, _ = _engine()
    action = DiagnosticAction()
    engine.register(action)
    base = _invocation(engine)
    invocation = SkillInvocation(
        skill_id=action.skill_id,
        goal=base.goal,
        binding=base.binding,
        motion_policy=base.motion_policy,
        recovery_policy=base.recovery_policy,
    )
    session = engine.start((invocation,), _context(0.0, 0.0, 0.2, 0))

    action.metadata["solver"]["iterations"][0] = 99
    action.returned_plans[0].diagnostics.metadata["solver"]["iterations"][1] = 77
    first_read = session.plan_attempts[0]
    first_read.plan.diagnostics.metadata["solver"]["iterations"][0] = 42
    second_read = session.plan_attempts[0]

    assert second_read.plan.diagnostics.metadata["solver"]["iterations"] == [3, 5]


def test_scene_dependency_window_ignores_expected_self_motion() -> None:
    engine, _ = _engine()
    action = WindowedDependencyAction()
    engine.register(action)
    base = _invocation(engine)
    invocation = SkillInvocation(
        skill_id=action.skill_id,
        goal=base.goal,
        binding=base.binding,
        motion_policy=base.motion_policy,
        recovery_policy=base.recovery_policy,
    )
    session = engine.start((invocation,), _context(0.0, 0.0, 0.2, 0))

    first = session.tick(_context(0.0, 0.0, 0.2, 0))
    moved = session.tick(_context(0.1, 0.0, 0.8, 1))

    assert first.command is not None
    assert moved.command is not None
    assert action.plan_count == 1
    assert not any(
        event.kind is ExecutionEventKind.DYNAMIC_GOAL_CHANGED for event in moved.events
    )


def test_scene_dependency_window_reports_motion_before_cutoff() -> None:
    engine, _ = _engine()
    action = WindowedDependencyAction()
    engine.register(action)
    base = _invocation(engine)
    invocation = SkillInvocation(
        skill_id=action.skill_id,
        goal=base.goal,
        binding=base.binding,
        motion_policy=base.motion_policy,
        recovery_policy=base.recovery_policy,
    )
    session = engine.start((invocation,), _context(0.0, 0.0, 0.2, 0))

    moved = session.tick(_context(0.1, 0.0, 0.8, 1))

    changed = next(
        event
        for event in moved.events
        if event.kind is ExecutionEventKind.DYNAMIC_GOAL_CHANGED
    )
    assert changed.message == (
        "Scene dependency invalidated the active plan at waypoint_index=0: "
        "entity_id='target', monitor_cutoff=1, max_translation=0.600000, "
        "translation_threshold=0.020000, max_rotation=0.000000, "
        "rotation_threshold=0.087266."
    )
    assert action.plan_count == 2


def test_initial_eligibility_is_sticky_across_invocation_barriers() -> None:
    engine, _ = _engine(batch_size=2)
    invocation = _invocation(engine)
    supplied_mask = torch.tensor([True, False])
    session = engine.start(
        (invocation, invocation),
        _context(0.0, (0.0, 0.0), (0.2, 0.2), 0),
        eligible_mask=supplied_mask,
    )
    supplied_mask.fill_(True)

    first = session.tick(_context(0.0, (0.0, 0.0), (0.2, 0.2), 0))
    session.tick(_context(0.1, (0.0, 0.0), (0.2, 0.2), 0))
    barrier = session.tick(_context(0.2, (0.2, 7.0), (0.2, 0.2), 0))
    second_action = session.tick(_context(0.3, (0.2, 7.0), (0.2, 0.2), 0))

    assert first.command is not None
    assert first.command.active_mask.tolist() == [True, False]
    assert barrier.status is ExecutionStatus.RUNNING
    assert second_action.command is not None
    assert second_action.command.active_mask.tolist() == [True, False]
    assert second_action.eligible_mask.tolist() == [True, False]


def test_empty_initial_eligibility_fails_without_planning() -> None:
    engine, action = _engine(batch_size=2)
    initial = _context(0.0, (0.0, 0.0), (0.2, 0.4), 0)

    session = engine.start(
        (_invocation(engine),),
        initial,
        eligible_mask=torch.tensor([False, False]),
    )
    tick = session.tick(initial)

    assert action.plan_count == 0
    assert tick.status is ExecutionStatus.FAILED
    assert tick.command is None
    assert tick.eligible_mask.tolist() == [False, False]
    assert any(event.kind is ExecutionEventKind.SESSION_FAILED for event in tick.events)


@pytest.mark.parametrize(
    ("eligible_mask", "exception", "message"),
    [
        ([True], TypeError, "torch.Tensor"),
        (torch.tensor([1, 0]), ValueError, "bool with shape"),
        (torch.tensor([True]), ValueError, "bool with shape"),
    ],
)
def test_initial_eligibility_is_validated(
    eligible_mask: object,
    exception: type[Exception],
    message: str,
) -> None:
    engine, _ = _engine(batch_size=2)

    with pytest.raises(exception, match=message):
        engine.start(
            (_invocation(engine),),
            _context(0.0, (0.0, 0.0), (0.2, 0.4), 0),
            eligible_mask=eligible_mask,  # type: ignore[arg-type]
        )


def test_deactivate_rows_is_sticky_and_masks_the_next_command() -> None:
    engine, _ = _engine(batch_size=2)
    initial = _context(0.0, (0.0, 0.0), (0.2, 0.2), 0)
    session = engine.start((_invocation(engine),), initial)
    session.tick(initial)

    changed = session.deactivate_rows(
        torch.tensor([False, True]),
        reason="environment terminated",
    )
    unchanged = session.deactivate_rows(
        torch.tensor([False, True]),
        reason="duplicate termination",
    )
    tick = session.tick(_context(0.1, (0.0, 0.0), (0.2, 0.2), 0))

    assert changed.tolist() == [False, True]
    assert unchanged.tolist() == [False, False]
    assert tick.command is not None
    assert tick.command.active_mask.tolist() == [True, False]
    assert tick.eligible_mask.tolist() == [True, False]
    deactivated = [
        event
        for event in tick.events
        if event.kind is ExecutionEventKind.ROWS_DEACTIVATED
    ]
    assert len(deactivated) == 1
    assert deactivated[0].env_mask.tolist() == [False, True]
    assert deactivated[0].message == "environment terminated"


def test_session_commands_schedule_arrivals_and_final_settling() -> None:
    engine, _ = _engine()
    engine.register(NonuniformTimingAction())
    session = engine.start(
        (_invocation(engine, skill_id="nonuniform_timing"),),
        _context(0.0, 0.0, 0.2, 0),
    )

    first = session.tick(_context(0.0, 0.0, 0.2, 0))
    second = session.tick(_context(0.0, 0.0, 0.2, 0))
    third = session.tick(_context(0.1, 0.1, 0.2, 0))

    assert first.command is not None
    assert second.command is not None
    assert third.command is not None
    command_durations = torch.stack(
        [
            first.command.hold_duration,
            second.command.hold_duration,
            third.command.hold_duration,
        ],
        dim=1,
    )
    assert torch.allclose(command_durations, torch.tensor([[0.1, 0.3, 0.3]]))
    assert torch.allclose(command_durations[:, :-1].sum(dim=1), torch.tensor([0.4]))


def test_request_snapshot_preserves_stable_entity_identity() -> None:
    grasp_xpos = torch.eye(4).unsqueeze(0)
    geometry_extent = torch.tensor([0.1, 0.2, 0.3])
    semantics = ObjectSemantics(
        affordance=Affordance(),
        geometry={"extent": geometry_extent},
        label="object",
        entity_id="object",
    )
    goal = GraspGoal(semantics=semantics, grasp_xpos=grasp_xpos)

    request = ResolvedSkillRequest(
        skill_id="pick_up",
        goal=goal,
        binding=SkillBinding(owner_id="snapshot-test"),
        motion_policy=MotionPolicy(),
        tracking_policy=TrackingPolicy.timed(),
        recovery_policy=RecoveryPolicy(),
        skill_options=SkillOptions(),
    )
    grasp_xpos.fill_(9.0)
    geometry_extent.fill_(9.0)

    assert request.goal is not goal
    assert request.goal.semantics is not semantics
    assert request.goal.semantics.entity_id == "object"
    assert torch.equal(request.goal.grasp_xpos, torch.eye(4).unsqueeze(0))
    assert torch.equal(
        request.goal.semantics.geometry["extent"],
        torch.tensor([0.1, 0.2, 0.3]),
    )


def test_scene_motion_replans_late_bound_goal() -> None:
    engine, action = _engine()
    session = engine.start((_invocation(engine),), _context(0.0, 0.0, 0.1, 0))
    session.tick(_context(0.0, 0.0, 0.1, 0))

    tick = session.tick(_context(0.1, 0.0, 0.3, 1))

    kinds = {event.kind for event in tick.events}
    changed = next(
        event
        for event in tick.events
        if event.kind is ExecutionEventKind.DYNAMIC_GOAL_CHANGED
    )
    assert ExecutionEventKind.DYNAMIC_GOAL_CHANGED in kinds
    assert ExecutionEventKind.REPLANNED in kinds
    assert changed.message == (
        "Scene dependency invalidated the active plan at waypoint_index=1: "
        "entity_id='target', monitor_cutoff=none, max_translation=0.200000, "
        "translation_threshold=0.020000, max_rotation=0.000000, "
        "rotation_threshold=0.087266."
    )
    assert action.plan_count == 2
    assert action.requests[0] is action.requests[1]
    assert tick.command is not None


def test_execution_session_applies_call_scoped_plan_transform() -> None:
    engine, _ = _engine()
    calls: list[int] = []

    def transform(request, context, plan):
        del context
        calls.append(request.revision)
        return replace(
            plan,
            diagnostics=replace(
                plan.diagnostics,
                metadata={**plan.diagnostics.metadata, "generation_test": True},
            ),
        )

    session = engine.start(
        (_invocation(engine),),
        _context(0.0, 0.0, 0.1, 0),
        plan_transform=transform,
    )

    assert calls == [0]
    assert session.active_plan.diagnostics.metadata["generation_test"] is True


def test_execution_session_reuses_transform_for_replan() -> None:
    engine, _ = _engine()
    calls: list[int] = []

    def transform(request, context, plan):
        del context
        calls.append(request.revision)
        return plan

    initial = _context(0.0, 0.0, 0.1, 0)
    session = engine.start(
        (_invocation(engine),),
        initial,
        plan_transform=transform,
    )
    session.tick(initial)
    session.tick(_context(0.1, 0.0, 0.3, 1))

    assert calls == [0, 0]


def test_execution_session_without_transform_is_unchanged() -> None:
    engine, _ = _engine()

    session = engine.start(
        (_invocation(engine),),
        _context(0.0, 0.0, 0.1, 0),
    )

    assert "generation_test" not in session.active_plan.diagnostics.metadata


def test_scene_motion_is_ignored_after_dependency_segment_is_dispatched() -> None:
    engine, _ = _engine()
    action = StagedDynamicAction()
    engine.register(action)
    initial = _context(0.0, 0.0, 0.1, 0)
    session = engine.start(
        (_invocation(engine, skill_id=StagedDynamicAction.skill_id),),
        initial,
    )

    approach = session.tick(initial)
    after_contact = session.tick(_context(0.1, 0.0, 0.4, 1))

    assert approach.command is not None
    assert after_contact.command is not None
    assert ExecutionEventKind.DYNAMIC_GOAL_CHANGED not in {
        event.kind for event in after_contact.events
    }
    assert action.plan_count == 1


def test_scene_motion_diagnostic_orders_multiple_changed_entities() -> None:
    engine, _ = _engine()
    action = MultiDependencyAction()
    engine.register(action)
    initial = _multi_dependency_context(
        0.0,
        target_x=0.1,
        obstacle_x=0.4,
        version=0,
    )
    session = engine.start(
        (_invocation(engine, skill_id=action.skill_id),),
        initial,
    )
    session.tick(initial)

    tick = session.tick(
        _multi_dependency_context(
            0.1,
            target_x=0.4,
            obstacle_x=0.8,
            version=1,
            target_yaw=0.2,
        )
    )

    changed = next(
        event
        for event in tick.events
        if event.kind is ExecutionEventKind.DYNAMIC_GOAL_CHANGED
    )
    assert changed.message == (
        "Scene dependency invalidated the active plan at waypoint_index=1: "
        "entity_id='obstacle', monitor_cutoff=none, max_translation=0.400000, "
        "translation_threshold=0.020000, max_rotation=0.000000, "
        "rotation_threshold=0.087266 | "
        "entity_id='target', monitor_cutoff=none, max_translation=0.300000, "
        "translation_threshold=0.020000, max_rotation=0.200000, "
        "rotation_threshold=0.087266."
    )


def test_scene_motion_diagnostic_identifies_missing_entity() -> None:
    engine, _ = _engine()
    action = MultiDependencyAction()
    engine.register(action)
    initial = _multi_dependency_context(
        0.0,
        target_x=0.1,
        obstacle_x=0.4,
        version=0,
    )
    session = engine.start(
        (_invocation(engine, skill_id=action.skill_id),),
        initial,
    )
    session.tick(initial)

    tick = session.tick(
        _multi_dependency_context(
            0.1,
            target_x=0.1,
            obstacle_x=None,
            version=1,
        )
    )

    changed = next(
        event
        for event in tick.events
        if event.kind is ExecutionEventKind.DYNAMIC_GOAL_CHANGED
    )
    assert changed.message == (
        "Scene dependency invalidated the active plan at waypoint_index=1: "
        "entity_id='obstacle', monitor_cutoff=none, missing=current_scene, "
        "max_translation=unavailable, translation_threshold=0.020000, "
        "max_rotation=unavailable, rotation_threshold=0.087266."
    )


def test_recovery_replan_rejects_runtime_destination_change() -> None:
    engine, action = _destination_engine(("first", "second"))
    invocation = _destination_invocation(engine)
    initial = _context(0.0, 0.0, 0.1, 0)
    session = engine.start((invocation,), initial)

    activated = session.tick(initial)
    assert activated.command is not None
    assert activated.command.commands[0].target.target_id == "arm_a"

    with pytest.raises(
        ValueError,
        match="Recovery replans must preserve the active runtime destination set",
    ) as exc_info:
        session.tick(_context(0.1, 0.0, 0.3, 1))

    assert "arm_a" in str(exc_info.value)
    assert "arm_b" in str(exc_info.value)
    assert action.plan_count == 2


def test_empty_failed_replan_preserves_destination_for_same_target_retry() -> None:
    engine, action = _destination_engine(("first", None, "first"))
    invocation = _destination_invocation(engine)
    initial = _context(0.0, 0.0, 0.1, 0)
    session = engine.start((invocation,), initial)

    activated = session.tick(initial)
    assert activated.command is not None
    assert activated.command.commands[0].target.target_id == "arm_a"

    recovered = session.tick(_context(0.1, 0.0, 0.3, 1))

    kinds = [event.kind for event in recovered.events]
    assert ExecutionEventKind.DYNAMIC_GOAL_CHANGED in kinds
    assert ExecutionEventKind.SKILL_RETRY in kinds
    assert kinds.count(ExecutionEventKind.REPLANNED) == 2
    assert action.plan_count == 3
    assert recovered.command is None
    assert [target.target_id for target in recovered.hold_targets] == ["arm_a"]

    resumed = session.tick(_context(0.2, 0.0, 0.3, 1))
    assert resumed.command is not None
    assert resumed.command.commands[0].target.target_id == "arm_a"


def test_empty_failed_replan_does_not_erase_active_tracking_route() -> None:
    engine, action = _destination_engine(
        ("first", None, "first"),
        tracking_provider_revisions=("1", None, "alternate"),
    )
    invocation = _destination_invocation(engine)
    initial = _context(0.0, 0.0, 0.1, 0)
    session = engine.start((invocation,), initial)

    session.tick(initial)

    with pytest.raises(ValueError, match="tracking source fingerprints"):
        session.tick(_context(0.1, 0.0, 0.3, 1))

    assert action.plan_count == 3


def test_collision_world_change_replans_with_latest_obstacle_pose() -> None:
    engine, action = _engine()
    generator = engine.motion_generator
    generator.supports_dynamic_collision_world = True
    generator.bind_collision_world.side_effect = (
        lambda options, *, obstacle_poses: options or PlanOptions()
    )
    initial_qpos = torch.zeros(1, 2)
    initial = _collision_context(
        0.0,
        initial_qpos,
        torch.tensor([0.4]),
        (0,),
    )
    session = engine.start(
        (_invocation(engine, strategy="motion_gen"),),
        initial,
    )
    session.tick(initial)

    changed = _collision_context(
        0.1,
        initial_qpos,
        torch.tensor([0.6]),
        (1,),
    )
    tick = session.tick(changed)

    kinds = {event.kind for event in tick.events}
    assert ExecutionEventKind.COLLISION_WORLD_CHANGED in kinds
    assert ExecutionEventKind.REPLANNED in kinds
    assert action.plan_count == 2
    latest_obstacles = generator.bind_collision_world.call_args.kwargs["obstacle_poses"]
    assert latest_obstacles["obstacle"][0, 0, 3] == pytest.approx(0.6)
    assert tick.command is not None
    attempts = session.plan_attempts
    assert [attempt.attempt_generation for attempt in attempts] == [0, 1]
    assert [attempt.event_kind for attempt in attempts] == [
        ExecutionEventKind.SKILL_PLANNED,
        ExecutionEventKind.REPLANNED,
    ]
    assert [attempt.plan.planned_scene_version for attempt in attempts] == [0, 1]
    assert [attempt.plan.planned_collision_world_revision for attempt in attempts] == [
        (0,),
        (1,),
    ]
    assert [attempt.replan_counts for attempt in attempts] == [(0,), (1,)]


def test_collision_world_change_names_the_obstacles_that_moved() -> None:
    engine, _ = _engine()
    generator = engine.motion_generator
    generator.supports_dynamic_collision_world = True
    generator.bind_collision_world.side_effect = (
        lambda options, *, obstacle_poses: options or PlanOptions()
    )
    qpos = torch.zeros(1, 2)

    def context(timestamp: float, moved: int) -> PlanningContext:
        base = _collision_context(timestamp, qpos, torch.tensor([0.4]), (moved,))
        return replace(
            base,
            scene=SceneSnapshot(
                timestamp=timestamp,
                version=moved,
                entities={
                    **base.scene.entities,
                    "still": EntityState(torch.eye(4).unsqueeze(0)),
                },
                collision_world_revision=(moved,),
                collision_entity_ids=("obstacle", "still"),
                collision_entity_revisions={"obstacle": (moved,), "still": (0,)},
            ),
        )

    session = engine.start(
        (_invocation(engine, strategy="motion_gen"),),
        context(0.0, 0),
    )
    session.tick(context(0.0, 0))
    tick = session.tick(context(0.1, 1))

    event = next(
        event
        for event in tick.events
        if event.kind is ExecutionEventKind.COLLISION_WORLD_CHANGED
    )
    assert event.message.endswith("Moved: obstacle.")


def test_collision_world_exhaustion_only_disables_changed_environment() -> None:
    engine, _ = _engine(batch_size=2)
    generator = engine.motion_generator
    generator.supports_dynamic_collision_world = True
    generator.bind_collision_world.side_effect = (
        lambda options, *, obstacle_poses: options or PlanOptions()
    )
    qpos = torch.zeros(2, 2)
    initial = _collision_context(
        0.0,
        qpos,
        torch.tensor([0.4, 0.4]),
        (0, 0),
    )
    session = engine.start(
        (
            _invocation(
                engine,
                max_replans=0,
                strategy="motion_gen",
            ),
        ),
        initial,
    )
    session.tick(initial)

    changed = _collision_context(
        0.1,
        qpos,
        torch.tensor([0.4, 0.6]),
        (0, 1),
    )
    tick = session.tick(changed)

    collision_event = next(
        event
        for event in tick.events
        if event.kind is ExecutionEventKind.COLLISION_WORLD_CHANGED
    )
    exhausted_event = next(
        event
        for event in tick.events
        if event.kind is ExecutionEventKind.RECOVERY_EXHAUSTED
    )
    assert collision_event.env_mask.tolist() == [False, True]
    assert exhausted_event.env_mask.tolist() == [False, True]
    assert tick.status is ExecutionStatus.RUNNING
    assert tick.eligible_mask.tolist() == [True, False]
    assert tick.command is not None
    assert tick.command.active_mask.tolist() == [True, False]


def test_collision_world_change_after_a_released_gate_does_not_restart_the_action() -> (
    None
):
    engine, _ = _engine()
    generator = engine.motion_generator
    generator.supports_dynamic_collision_world = True
    generator.bind_collision_world.side_effect = (
        lambda options, *, obstacle_poses: options or PlanOptions()
    )
    action = PhaseGateAction()
    engine.register(action)
    invocation = replace(
        _invocation(engine, skill_id=PhaseGateAction.skill_id, strategy="motion_gen"),
        phase_effect_gates=(
            PhaseEffectGateRequirement(gate_id="physical_ready", segment_name="commit"),
        ),
    )
    qpos = torch.zeros(1, 2)
    initial = _collision_context(0.0, qpos, torch.tensor([0.4]), (0,))
    session = engine.start((invocation,), initial)
    session.tick(initial)
    boundary = session.tick(_collision_context(0.1, qpos, torch.tensor([0.4]), (0,)))
    request = boundary.pending_phase_effect_gate
    assert request is not None
    session.tick(
        _collision_context(0.2, torch.full((1, 2), 0.1), torch.tensor([0.4]), (0,)),
        phase_effect_gate_result=_phase_gate_result(
            request,
            success_mask=torch.tensor([True]),
            failure_mask=torch.tensor([False]),
        ),
    )

    moved = session.tick(
        _collision_context(0.3, torch.full((1, 2), 0.2), torch.tensor([0.6]), (1,))
    )

    kinds = {event.kind for event in moved.events}
    assert ExecutionEventKind.COLLISION_WORLD_CHANGED not in kinds
    assert ExecutionEventKind.REPLANNED not in kinds
    assert action.plan_count == 1
    assert moved.status is ExecutionStatus.COMPLETED


def _release_gate_session() -> tuple[ExecutionSession, ReleaseGateAction]:
    """Start a collision-aware approach/release/retract action gated at retract."""
    engine, _ = _engine()
    generator = engine.motion_generator
    generator.supports_dynamic_collision_world = True
    generator.bind_collision_world.side_effect = (
        lambda options, *, obstacle_poses: options or PlanOptions()
    )
    action = ReleaseGateAction()
    engine.register(action)
    invocation = replace(
        _invocation(engine, skill_id=ReleaseGateAction.skill_id, strategy="motion_gen"),
        phase_effect_gates=(
            PhaseEffectGateRequirement(gate_id="released", segment_name="retract"),
        ),
    )
    initial = _collision_context(0.0, torch.zeros(1, 2), torch.tensor([0.4]), (0,))
    session = engine.start((invocation,), initial)
    session.tick(initial)
    return session, action


def test_collision_world_change_replans_a_gated_action_during_its_approach() -> None:
    session, action = _release_gate_session()

    moved = session.tick(
        _collision_context(0.1, torch.zeros(1, 2), torch.tensor([0.6]), (1,))
    )

    kinds = {event.kind for event in moved.events}
    assert ExecutionEventKind.COLLISION_WORLD_CHANGED in kinds
    assert ExecutionEventKind.REPLANNED in kinds
    assert action.plan_count == 2


def test_collision_world_change_does_not_restart_the_segment_producing_a_gated_effect() -> (
    None
):
    session, action = _release_gate_session()
    session.tick(_collision_context(0.1, torch.zeros(1, 2), torch.tensor([0.4]), (0,)))

    moved = session.tick(
        _collision_context(
            0.2, torch.full((1, 2), 0.2 / 3.0), torch.tensor([0.6]), (1,)
        )
    )

    kinds = {event.kind for event in moved.events}
    assert ExecutionEventKind.COLLISION_WORLD_CHANGED not in kinds
    assert ExecutionEventKind.REPLANNED not in kinds
    assert action.plan_count == 1
    assert moved.eligible_mask.tolist() == [True]


def test_dynamic_collision_off_skips_binding_and_revision_recovery() -> None:
    engine, action = _engine()
    generator = engine.motion_generator
    generator.supports_dynamic_collision_world = True
    initial_qpos = torch.zeros(1, 2)
    initial = _collision_context(
        0.0,
        initial_qpos,
        torch.tensor([0.4]),
        (0,),
    )
    session = engine.start(
        (
            _invocation(
                engine,
                strategy="motion_gen",
                dynamic_collision_mode=DynamicCollisionMode.OFF,
            ),
        ),
        initial,
    )
    session.tick(initial)

    changed = _collision_context(
        0.1,
        initial_qpos,
        torch.tensor([0.6]),
        (1,),
    )
    tick = session.tick(changed)

    assert ExecutionEventKind.COLLISION_WORLD_CHANGED not in {
        event.kind for event in tick.events
    }
    assert action.plan_count == 1
    generator.bind_collision_world.assert_not_called()


def test_required_dynamic_collision_rejects_incompatible_strategy() -> None:
    engine, _ = _engine()
    engine.motion_generator.supports_dynamic_collision_world = True

    with pytest.raises(ValueError, match="strategy='motion_gen'"):
        engine.plan(
            _invocation(
                engine,
                dynamic_collision_mode=DynamicCollisionMode.REQUIRED,
            ),
            _collision_context(
                0.0,
                torch.zeros(1, 2),
                torch.tensor([0.4]),
                (0,),
            ),
        )


def test_required_dynamic_collision_rejects_missing_scene_entities() -> None:
    engine, _ = _engine()
    engine.motion_generator.supports_dynamic_collision_world = True

    with pytest.raises(ValueError, match="scene collision entities"):
        engine.plan(
            _invocation(
                engine,
                strategy="motion_gen",
                dynamic_collision_mode=DynamicCollisionMode.REQUIRED,
            ),
            _context(0.0, 0.0, 0.2, 0),
        )


def test_required_dynamic_collision_rejects_unsupported_planner() -> None:
    engine, _ = _engine()

    with pytest.raises(ValueError, match="dynamic collision-world support"):
        engine.plan(
            _invocation(
                engine,
                strategy="motion_gen",
                dynamic_collision_mode=DynamicCollisionMode.REQUIRED,
            ),
            _collision_context(
                0.0,
                torch.zeros(1, 2),
                torch.tensor([0.4]),
                (0,),
            ),
        )


def test_required_dynamic_collision_binds_supported_scene() -> None:
    engine, _ = _engine()
    generator = engine.motion_generator
    generator.supports_dynamic_collision_world = True
    generator.bind_collision_world.side_effect = (
        lambda options, *, obstacle_poses: options or PlanOptions()
    )

    plan = engine.plan(
        _invocation(
            engine,
            strategy="motion_gen",
            dynamic_collision_mode=DynamicCollisionMode.REQUIRED,
        ),
        _collision_context(
            0.0,
            torch.zeros(1, 2),
            torch.tensor([0.4]),
            (0,),
        ),
    )

    assert plan.collision_world_sensitive is True
    generator.bind_collision_world.assert_called_once()


def test_resolved_goal_snapshot_is_reused_during_recovery() -> None:
    engine, action = _engine()
    target = torch.eye(4).unsqueeze(0)
    target[:, 0, 3] = 0.2
    base = _invocation(engine)
    invocation = SkillInvocation(
        skill_id=base.skill_id,
        goal=EndEffectorPoseGoal(target),
        binding=base.binding,
        motion_policy=base.motion_policy,
        recovery_policy=base.recovery_policy,
        invocation_id=base.invocation_id,
    )
    session = engine.start((invocation,), _context(0.0, 0.0, 0.0, 0))
    target[:, 0, 3] = 0.8
    session.tick(_context(0.0, 0.0, 0.0, 0))

    session.tick(_context(0.1, 1.0, 0.0, 0))

    assert action.plan_count == 2
    assert action.requests[0] is action.requests[1]
    snapshot = action.requests[1].goal.xpos
    assert isinstance(snapshot, torch.Tensor)
    assert torch.equal(snapshot[:, 0, 3], torch.tensor([0.2]))


def test_subset_replan_restarts_synchronized_active_cohort() -> None:
    engine, action = _engine(batch_size=2)
    session = engine.start(
        (_invocation(engine),),
        _context(0.0, (0.0, 0.0), (0.1, 0.2), 0),
    )
    session.tick(_context(0.0, (0.0, 0.0), (0.1, 0.2), 0))

    replanned = session.tick(_context(0.1, (0.0, 0.0), (0.4, 0.2), 1))
    next_command = session.tick(_context(0.2, (0.0, 0.0), (0.4, 0.2), 1))

    changed = next(
        event
        for event in replanned.events
        if event.kind is ExecutionEventKind.DYNAMIC_GOAL_CHANGED
    )
    cohort = next(
        event
        for event in replanned.events
        if event.kind is ExecutionEventKind.REPLANNED
    )
    assert changed.env_mask.tolist() == [True, False]
    assert cohort.env_mask.tolist() == [True, True]
    assert replanned.eligible_mask.tolist() == [True, True]
    assert torch.all(_joint_positions(replanned.command) == 0.0)
    assert torch.equal(
        _joint_positions(next_command.command)[:, 0],
        torch.tensor([0.4, 0.2]),
    )
    assert action.plan_count == 2


def test_replan_exhaustion_disables_only_triggering_row() -> None:
    engine, _ = _engine(batch_size=2)
    session = engine.start(
        (_invocation(engine, max_replans=1),),
        _context(0.0, (0.0, 0.0), (0.1, 0.2), 0),
    )
    session.tick(_context(0.0, (0.0, 0.0), (0.1, 0.2), 0))
    session.tick(_context(0.1, (0.0, 0.0), (0.4, 0.2), 1))

    exhausted = session.tick(_context(0.2, (0.0, 0.0), (0.6, 0.2), 2))

    event = next(
        event
        for event in exhausted.events
        if event.kind is ExecutionEventKind.RECOVERY_EXHAUSTED
    )
    assert event.env_mask.tolist() == [True, False]
    assert exhausted.eligible_mask.tolist() == [False, True]
    assert exhausted.status is ExecutionStatus.RUNNING
    assert exhausted.command is not None
    assert exhausted.command.active_mask.tolist() == [False, True]


def test_action_retry_resets_replan_budget_only_for_allowed_rows() -> None:
    engine, _ = _engine(batch_size=2)
    session = engine.start(
        (
            _invocation(
                engine,
                max_replans=1,
                max_skill_retries=1,
            ),
        ),
        _context(0.0, (0.0, 0.0), (0.1, 0.2), 0),
    )
    session.tick(_context(0.0, (0.0, 0.0), (0.1, 0.2), 0))

    row_b_replan = session.tick(_context(0.1, (0.0, 0.0), (0.1, 0.4), 1))
    changed = next(
        event
        for event in row_b_replan.events
        if event.kind is ExecutionEventKind.DYNAMIC_GOAL_CHANGED
    )
    assert changed.env_mask.tolist() == [False, True]

    retry_events = session._attempt_action_retry(
        torch.tensor([True, False]),
        ExecutionEventKind.SKILL_TIMEOUT,
        "Row A starts a new action attempt.",
    )
    retried = next(
        event for event in retry_events if event.kind is ExecutionEventKind.SKILL_RETRY
    )
    assert retried.env_mask.tolist() == [True, False]

    row_b_exhausted = session.tick(_context(0.2, (0.0, 0.0), (0.1, 0.6), 2))
    exhausted = next(
        event
        for event in row_b_exhausted.events
        if event.kind is ExecutionEventKind.RECOVERY_EXHAUSTED
    )
    assert exhausted.env_mask.tolist() == [False, True]
    assert row_b_exhausted.eligible_mask.tolist() == [True, False]


def test_session_revision_replans_from_latest_context() -> None:
    engine, action = _engine()
    original = _invocation(engine)
    session = engine.start((original,), _context(0.0, 0.0, 0.1, 0))
    revised_pose = torch.eye(4).unsqueeze(0)
    revised_pose[:, 0, 3] = 0.8
    revised = SkillInvocation(
        skill_id=original.skill_id,
        goal=EndEffectorPoseGoal(revised_pose),
        binding=original.binding,
        motion_policy=original.motion_policy,
        recovery_policy=original.recovery_policy,
        invocation_id=original.invocation_id,
        revision=1,
    )

    session.revise_current(revised)
    first = session.tick(_context(0.0, 0.0, 0.1, 0))
    second = session.tick(_context(0.1, 0.0, 0.1, 0))
    attempts = session.plan_attempts

    assert action.plan_count == 2
    assert action.requests[0] is not action.requests[1]
    assert [request.revision for request in action.requests] == [0, 1]
    assert [attempt.request.revision for attempt in attempts] == [0, 1]
    assert attempts[0].request is not attempts[1].request
    assert attempts[1].request.motion_policy == revised.motion_policy
    assert attempts[1].request.recovery_policy == revised.recovery_policy
    assert any(
        event.kind is ExecutionEventKind.INVOCATION_REVISED
        and event.invocation_revision == 1
        for event in first.events
    )
    assert torch.all(_joint_positions(second.command) == 0.8)


def test_session_revision_must_advance_same_invocation() -> None:
    engine, _ = _engine()
    original = _invocation(engine)
    session = engine.start((original,), _context(0.0, 0.0, 0.1, 0))

    with pytest.raises(ValueError, match="must advance"):
        session.revise_current(original)

    with pytest.raises(ValueError, match="invocation_id"):
        session.revise_current(
            SkillInvocation(
                skill_id=original.skill_id,
                goal=original.goal,
                binding=original.binding,
                motion_policy=original.motion_policy,
                recovery_policy=original.recovery_policy,
                invocation_id="another-call",
                revision=1,
            )
        )


def test_session_revision_rejects_runtime_destination_change() -> None:
    engine, action = _destination_engine(("first", "second"))
    invocation = _destination_invocation(engine)
    initial = _context(0.0, 0.0, 0.1, 0)
    session = engine.start((invocation,), initial)

    with pytest.raises(
        ValueError,
        match="Invocation revisions must preserve the active runtime destination set",
    ) as exc_info:
        session.revise_current(replace(invocation, revision=1))

    assert "Start a new invocation" in str(exc_info.value)
    assert "arm_a" in str(exc_info.value)
    assert "arm_b" in str(exc_info.value)
    assert action.plan_count == 2

    active = session.tick(initial)
    assert active.command is not None
    assert active.command.commands[0].target.target_id == "arm_a"


def test_session_revision_rejects_empty_target_plan() -> None:
    engine, action = _destination_engine(("first", None))
    invocation = _destination_invocation(engine)
    initial = _context(0.0, 0.0, 0.1, 0)
    session = engine.start((invocation,), initial)

    with pytest.raises(ValueError, match="empty replacement plan"):
        session.revise_current(replace(invocation, revision=1))

    assert action.plan_count == 2
    active = session.tick(initial)
    assert active.command is not None
    assert active.command.commands[0].target.target_id == "arm_a"


def test_session_revision_rejects_changed_target_address_fingerprint() -> None:
    engine, action = _engine()
    invocation = _invocation(engine)
    initial = _context(0.0, 0.0, 0.1, 0)
    session = engine.start((invocation,), initial)
    endpoint = invocation.binding.endpoint("primary", "motion")
    changed_endpoint = EndpointBinding(
        slot_id=endpoint.slot_id,
        endpoint_id=endpoint.endpoint_id,
        resource_id=endpoint.resource_id,
        adapter_id=endpoint.adapter_id,
        target=JointPositionTarget(control_part="arm", joint_ids=(0,)),
        capabilities=endpoint.capabilities,
        commands=endpoint.commands,
        claim_tokens=endpoint.claim_tokens,
        joint_ids=(0,),
    )
    revised = replace(
        invocation,
        binding=SkillBinding(
            owner_id=invocation.binding.owner_id,
            endpoints=(changed_endpoint,),
        ),
        tracking_policy=TrackingPolicy.timed(),
        revision=1,
    )

    with pytest.raises(ValueError, match="address fingerprint"):
        session.revise_current(revised)

    assert action.plan_count == 2
    active = session.tick(initial)
    assert active.command is not None
    target = active.command.commands[0].target
    assert isinstance(target, JointPositionTarget)
    assert target.joint_ids == (0, 1)


def test_tracking_continuity_rejection_leaves_revision_state_transactional(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _ = _engine()
    invocation = _invocation(engine)
    initial = _context(0.0, 0.0, 0.1, 0)
    replacement_context = _context(0.5, 0.2, 0.1, 0)
    session = engine.start((invocation,), initial)
    revised = replace(invocation, revision=1)
    attempt_count = len(session.plan_attempts)

    with monkeypatch.context() as scoped:
        scoped.setattr(
            session,
            "_validate_tracking_continuity",
            Mock(side_effect=ValueError("tracking route changed")),
        )
        with pytest.raises(ValueError, match="tracking route changed"):
            session.revise_current(revised, context=replacement_context)

    assert len(session.plan_attempts) == attempt_count
    assert session.active_plan.invocation_revision == 0
    assert session.latest_context.robot.timestamp == pytest.approx(0.0)

    session.revise_current(revised, context=replacement_context)

    assert session.active_plan.invocation_revision == 1
    assert session.latest_context.robot.timestamp == pytest.approx(0.5)


def test_tracking_error_fails_when_replan_budget_is_zero() -> None:
    engine, _ = _engine()
    session = engine.start(
        (_invocation(engine, max_replans=0),),
        _context(0.0, 0.0, 0.2, 0),
    )
    session.tick(_context(0.0, 0.0, 0.2, 0))

    tick = session.tick(_context(0.1, 1.0, 0.2, 0))

    kinds = {event.kind for event in tick.events}
    assert ExecutionEventKind.TRACKING_DIVERGED in kinds
    assert ExecutionEventKind.RECOVERY_EXHAUSTED in kinds
    assert tick.status is ExecutionStatus.FAILED
    assert tick.eligible_mask.tolist() == [False]


def test_action_timeout_retry_budget_is_bounded() -> None:
    engine, action = _engine()
    session = engine.start(
        (
            _invocation(
                engine,
                max_skill_retries=1,
                skill_timeout=0.05,
            ),
        ),
        _context(0.0, 0.0, 0.2, 0),
    )
    session.tick(_context(0.0, 0.0, 0.2, 0))

    retry = session.tick(_context(0.1, 0.0, 0.2, 0))
    exhausted = session.tick(_context(0.2, 0.0, 0.2, 0))

    retry_kinds = {event.kind for event in retry.events}
    assert ExecutionEventKind.SKILL_TIMEOUT in retry_kinds
    assert ExecutionEventKind.SKILL_RETRY in retry_kinds
    assert ExecutionEventKind.REPLANNED in retry_kinds
    assert action.plan_count == 2
    exhausted_kinds = {event.kind for event in exhausted.events}
    assert ExecutionEventKind.SKILL_TIMEOUT in exhausted_kinds
    assert ExecutionEventKind.RECOVERY_EXHAUSTED in exhausted_kinds
    assert exhausted.status is ExecutionStatus.FAILED
    assert exhausted.eligible_mask.tolist() == [False]


def test_session_rejects_changed_environment_identity() -> None:
    engine, _ = _engine()
    initial = _context(0.0, 0.0, 0.2, 0)
    session = engine.start((_invocation(engine),), initial)
    changed = PlanningContext(
        robot=initial.robot,
        task=initial.task,
        scene=initial.scene,
        env_ids=torch.tensor([7], dtype=torch.long),
    )

    with pytest.raises(ValueError, match="env_ids must remain stable"):
        session.tick(changed)


def test_session_rejects_regressing_scene_snapshot() -> None:
    engine, _ = _engine()
    session = engine.start((_invocation(engine),), _context(1.0, 0.0, 0.2, 2))

    with pytest.raises(ValueError, match="versions must be monotonic"):
        session.tick(_context(1.0, 0.0, 0.2, 1))


def test_session_rejects_regressing_collision_world_revision() -> None:
    engine, _ = _engine()
    qpos = torch.zeros(1, 2)
    initial = _collision_context(0.0, qpos, torch.tensor([0.4]), (2,))
    session = engine.start(
        (_invocation(engine, strategy="motion_gen"),),
        initial,
    )
    regressed = _collision_context(0.1, qpos, torch.tensor([0.4]), (1,))

    with pytest.raises(ValueError, match="Collision-world revisions"):
        session.tick(regressed)


def test_explicit_verification_with_empty_delta_preserves_task_state() -> None:
    session, waiting = _effect_session(action=VerificationOnlyAction())
    request = waiting.pending_effect
    assert request is not None
    assert request.expected_effects.is_empty
    assert request.effect_verification is not None
    assert request.effect_verification.kind == "physical.test_completion"
    initial_task_state = waiting.task_state

    preserved = session.pending_effect
    assert preserved is not None
    assert preserved.effect_verification is not None
    assert preserved.effect_verification is not request.effect_verification
    with pytest.raises(ValueError, match="explicit physical-effect requirement"):
        replace(request, effect_verification=None)

    completed = session.tick(
        _context(0.21, 0.2, 0.2, 0),
        effect_result=_effect_result(
            request.verification_id,
            success_mask=torch.tensor([True]),
            failure_mask=torch.tensor([False]),
        ),
    )

    assert completed.status is ExecutionStatus.COMPLETED
    assert completed.pending_effect is None
    assert completed.task_state is initial_task_state
    assert not completed.task_state.held_objects


def test_explicit_verification_keeps_partial_and_retry_row_lifecycle() -> None:
    session, waiting = _effect_session(
        batch_size=2,
        max_skill_retries=1,
        action=VerificationOnlyAction(),
    )
    first_request = waiting.pending_effect
    assert first_request is not None
    initial_task_state = waiting.task_state

    retry = session.tick(
        _context(0.21, (0.2, 0.2), (0.2, 0.2), 0),
        effect_result=_effect_result(
            first_request.verification_id,
            success_mask=torch.tensor([True, False]),
            failure_mask=torch.tensor([False, True]),
        ),
    )

    assert retry.pending_effect is None
    assert retry.task_state is initial_task_state
    assert any(
        event.kind is ExecutionEventKind.SKILL_RETRY
        and event.env_mask.tolist() == [False, True]
        for event in retry.events
    )

    first_command = session.tick(_context(0.22, (0.2, 0.2), (0.2, 0.2), 0))
    second_command = session.tick(_context(0.23, (0.2, 0.2), (0.2, 0.2), 0))
    second_wait = session.tick(_context(0.24, (0.2, 0.2), (0.2, 0.2), 0))
    assert first_command.command is not None
    assert first_command.command.active_mask.tolist() == [False, True]
    assert second_command.command is not None
    assert second_command.command.active_mask.tolist() == [False, True]
    second_request = second_wait.pending_effect
    assert second_request is not None
    assert second_request.env_mask.tolist() == [False, True]
    assert second_request.verification_id != first_request.verification_id
    assert second_request.deadline > first_request.deadline

    completed = session.tick(
        _context(0.25, (0.2, 0.2), (0.2, 0.2), 0),
        effect_result=_effect_result(
            second_request.verification_id,
            success_mask=torch.tensor([False, True]),
            failure_mask=torch.tensor([False, False]),
        ),
    )

    assert completed.status is ExecutionStatus.COMPLETED
    assert completed.eligible_mask.tolist() == [True, True]
    assert completed.task_state is initial_task_state


def test_explicit_verification_partial_success_shrinks_request_without_state_delta() -> (
    None
):
    session, waiting = _effect_session(
        batch_size=2,
        action=VerificationOnlyAction(),
    )
    first_request = waiting.pending_effect
    assert first_request is not None
    initial_task_state = waiting.task_state

    partial = session.tick(
        _context(0.21, (0.2, 0.2), (0.2, 0.2), 0),
        effect_result=_effect_result(
            first_request.verification_id,
            success_mask=torch.tensor([True, False]),
            failure_mask=torch.tensor([False, False]),
        ),
    )

    second_request = partial.pending_effect
    assert second_request is not None
    assert second_request.env_mask.tolist() == [False, True]
    assert second_request.verification_id != first_request.verification_id
    assert second_request.requested_at == first_request.requested_at
    assert second_request.deadline == first_request.deadline
    assert second_request.effect_verification is not None
    assert second_request.effect_verification.kind == "physical.test_completion"
    assert partial.task_state is initial_task_state

    completed = session.tick(
        _context(0.22, (0.2, 0.2), (0.2, 0.2), 0),
        effect_result=_effect_result(
            second_request.verification_id,
            success_mask=torch.tensor([False, True]),
            failure_mask=torch.tensor([False, False]),
        ),
    )

    assert completed.status is ExecutionStatus.COMPLETED
    assert completed.task_state is initial_task_state


def test_explicit_verification_empty_delta_obeys_action_timeout() -> None:
    session, waiting = _effect_session(
        max_skill_retries=0,
        skill_timeout=0.25,
        action=VerificationOnlyAction(),
    )
    request = waiting.pending_effect
    assert request is not None
    initial_task_state = waiting.task_state

    timed_out = session.tick(_context(0.3, 0.2, 0.2, 0))

    assert timed_out.status is ExecutionStatus.FAILED
    assert timed_out.pending_effect is None
    assert timed_out.task_state is initial_task_state
    assert any(
        event.kind is ExecutionEventKind.EFFECT_VERIFICATION_TIMEOUT
        for event in timed_out.events
    )
    assert any(
        event.kind is ExecutionEventKind.RECOVERY_EXHAUSTED
        for event in timed_out.events
    )


def test_nonempty_effect_is_committed_only_after_external_verification() -> None:
    engine, _ = _engine()
    effect = EffectAction()
    engine.register(effect)
    invocation = _invocation(engine)
    invocation = SkillInvocation(
        skill_id="effect",
        goal=invocation.goal,
        binding=invocation.binding,
        motion_policy=invocation.motion_policy,
        recovery_policy=invocation.recovery_policy,
    )
    session = engine.start((invocation,), _context(0.0, 0.0, 0.2, 0))
    session.tick(_context(0.0, 0.0, 0.2, 0))
    session.tick(_context(0.1, 0.0, 0.2, 0))

    waiting = session.tick(_context(0.2, 0.2, 0.2, 0))
    still_waiting = session.tick(_context(0.25, 0.2, 0.2, 0))
    completed = session.tick(
        _context(0.3, 0.2, 0.2, 0),
        effect_result=_effect_result(
            waiting.pending_effect.verification_id,
            torch.tensor([True]),
            torch.tensor([False]),
        ),
    )

    assert waiting.status is ExecutionStatus.RUNNING
    assert waiting.task_state.get_held_object("arm") is None
    assert waiting.pending_effect is not None
    assert waiting.pending_effect.skill_id == "effect"
    assert waiting.pending_effect.terminal_segment == "effect"
    assert waiting.pending_effect.env_mask.tolist() == [True]
    assert not waiting.pending_effect.expected_effects.is_empty
    assert any(
        event.kind is ExecutionEventKind.EFFECT_VERIFICATION_REQUIRED
        for event in waiting.events
    )
    assert still_waiting.pending_effect is not None
    assert not any(
        event.kind
        in {
            ExecutionEventKind.TRAJECTORY_COMPLETED,
            ExecutionEventKind.EFFECT_VERIFICATION_REQUIRED,
        }
        for event in still_waiting.events
    )
    assert completed.status is ExecutionStatus.COMPLETED
    assert completed.pending_effect is None
    assert completed.task_state.get_held_object("arm") is not None


def test_initially_ineligible_rows_never_receive_effects() -> None:
    session, waiting = _effect_session(
        batch_size=2,
        eligible_mask=torch.tensor([True, False]),
    )
    request = waiting.pending_effect
    assert request is not None
    assert request.env_mask.tolist() == [True, False]

    completed = session.tick(
        _context(0.21, (0.2, 0.2), (0.2, 0.2), 0),
        effect_result=_effect_result(
            request.verification_id,
            success_mask=torch.tensor([True, False]),
            failure_mask=torch.tensor([False, False]),
        ),
    )

    held = completed.task_state.get_held_object("arm")
    assert completed.status is ExecutionStatus.COMPLETED
    assert completed.eligible_mask.tolist() == [True, False]
    assert held is not None and held.env_mask is not None
    assert held.env_mask.tolist() == [True, False]


def test_partial_effect_success_commits_resolved_rows_and_shrinks_request() -> None:
    session, waiting = _effect_session(batch_size=2)
    first_request = waiting.pending_effect
    assert first_request is not None

    no_progress = session.tick(
        _context(0.205, (0.2, 0.2), (0.2, 0.2), 0),
        effect_result=_effect_result(
            first_request.verification_id,
            success_mask=torch.tensor([False, False]),
            failure_mask=torch.tensor([False, False]),
        ),
    )
    assert no_progress.pending_effect is not None
    assert no_progress.pending_effect.verification_id == first_request.verification_id

    partial = session.tick(
        _context(0.21, (0.2, 0.2), (0.2, 0.2), 0),
        effect_result=_effect_result(
            first_request.verification_id,
            success_mask=torch.tensor([True, False]),
            failure_mask=torch.tensor([False, False]),
        ),
    )

    held = partial.task_state.get_held_object("arm")
    assert held is not None and held.env_mask is not None
    assert held.env_mask.tolist() == [True, False]
    assert partial.pending_effect is not None
    assert partial.pending_effect.env_mask.tolist() == [False, True]
    assert partial.pending_effect.verification_id != first_request.verification_id
    assert partial.pending_effect.attempt_generation == first_request.attempt_generation
    assert partial.pending_effect.requested_at == first_request.requested_at
    assert partial.pending_effect.deadline == first_request.deadline
    assert not any(
        event.kind is ExecutionEventKind.SKILL_RETRY for event in partial.events
    )

    with pytest.raises(ValueError, match="verification_id"):
        session.tick(
            _context(0.22, (0.2, 0.2), (0.2, 0.2), 0),
            effect_result=_effect_result(
                first_request.verification_id,
                success_mask=torch.tensor([False, True]),
                failure_mask=torch.tensor([False, False]),
            ),
        )

    current_request = partial.pending_effect
    completed = session.tick(
        _context(0.23, (0.2, 0.2), (0.2, 0.2), 0),
        effect_result=_effect_result(
            current_request.verification_id,
            success_mask=torch.tensor([False, True]),
            failure_mask=torch.tensor([False, False]),
        ),
    )

    completed_held = completed.task_state.get_held_object("arm")
    assert completed.status is ExecutionStatus.COMPLETED
    assert completed_held is not None and completed_held.env_mask is not None
    assert completed_held.env_mask.tolist() == [True, True]


def test_effect_result_masks_are_owned_disjoint_and_request_scoped() -> None:
    success = torch.tensor([True, False])
    failure = torch.tensor([False, True])
    result = _effect_result(0, success, failure)
    success.fill_(False)
    failure.fill_(False)
    assert result.success_mask.tolist() == [True, False]
    assert result.failure_mask.tolist() == [False, True]

    with pytest.raises(ValueError, match="must not overlap"):
        _effect_result(
            0,
            torch.tensor([True, False]),
            torch.tensor([True, False]),
        )
    with pytest.raises(ValueError, match="invalidation_mask must be a subset"):
        _effect_result(
            0,
            torch.tensor([False, False]),
            torch.tensor([True, False]),
            invalidation_mask=torch.tensor([False, True]),
        )
    with pytest.raises(ValueError, match="retry_mask must be a subset"):
        _effect_result(
            0,
            torch.tensor([False, False]),
            torch.tensor([True, False]),
            retry_mask=torch.tensor([False, True]),
        )
    with pytest.raises(ValueError, match="conjunction"):
        _effect_result(
            0,
            torch.tensor([False, False]),
            torch.tensor([False, True]),
            expectation_results=(
                EffectExpectationResult(
                    expectation_id="destination",
                    satisfied_mask=torch.tensor([True, False]),
                    contradicted_mask=torch.tensor([False, True]),
                    inverse_satisfied_mask=torch.tensor([False, False]),
                ),
            ),
        )

    session, waiting = _effect_session(batch_size=2)
    request = waiting.pending_effect
    assert request is not None
    request.env_mask.fill_(False)
    published_effect = request.expected_effects.held_object_updates["arm"]
    assert published_effect is not None
    published_effect.object_to_eef.fill_(9.0)
    published_effect.grasp_xpos.fill_(8.0)
    published_effect.semantics.affordance.set_custom_config("mutated", True)
    preserved = session.pending_effect
    assert preserved is not None
    assert preserved.env_mask.tolist() == [True, True]
    preserved_effect = preserved.expected_effects.held_object_updates["arm"]
    assert preserved_effect is not None
    assert torch.equal(preserved_effect.object_to_eef, torch.eye(4))
    assert torch.equal(preserved_effect.grasp_xpos, torch.eye(4))
    assert preserved_effect.semantics.affordance.get_custom_config("mutated") is None

    partial = session.tick(
        _context(0.21, (0.2, 0.2), (0.2, 0.2), 0),
        effect_result=_effect_result(
            preserved.verification_id,
            success_mask=torch.tensor([True, False]),
            failure_mask=torch.tensor([False, False]),
        ),
    )
    current = partial.pending_effect
    assert current is not None
    held = partial.task_state.get_held_object("arm")
    assert held is not None
    assert torch.equal(held.object_to_eef[0], torch.eye(4))

    with pytest.raises(ValueError, match="subsets"):
        session.tick(
            _context(0.22, (0.2, 0.2), (0.2, 0.2), 0),
            effect_result=_effect_result(
                current.verification_id,
                success_mask=torch.tensor([True, False]),
                failure_mask=torch.tensor([False, False]),
            ),
        )


def test_state_delta_snapshot_owns_effect_data_and_stable_identity() -> None:
    semantics = ObjectSemantics(
        affordance=Affordance(custom_config={"threshold": [1.0]}),
        geometry={"size": torch.ones(3)},
        properties={"mass": torch.tensor(1.0)},
        label="snapshot-object",
        entity_id="snapshot-object",
    )
    held = HeldObjectState(
        semantics=semantics,
        object_to_eef=torch.eye(4),
        grasp_xpos=torch.eye(4),
    )
    delta = StateDelta(held_object_updates={"arm": held})

    snapshot = delta.snapshot()
    copied = snapshot.held_object_updates["arm"]
    assert copied is not None
    assert copied is not held
    assert copied.semantics is not semantics
    assert copied.semantics.entity_id == "snapshot-object"
    assert copied.semantics.affordance is not semantics.affordance
    assert copied.object_to_eef.data_ptr() != held.object_to_eef.data_ptr()
    assert copied.grasp_xpos.data_ptr() != held.grasp_xpos.data_ptr()

    copied.object_to_eef.fill_(7.0)
    copied.semantics.affordance.custom_config["threshold"].append(2.0)
    copied.semantics.geometry["size"].zero_()
    assert torch.equal(held.object_to_eef, torch.eye(4))
    assert semantics.affordance.custom_config["threshold"] == [1.0]
    assert torch.equal(semantics.geometry["size"], torch.ones(3))


def test_partial_effect_failure_waits_for_unresolved_rows_then_retries_failure() -> (
    None
):
    session, waiting = _effect_session(batch_size=2, max_skill_retries=1)
    request = waiting.pending_effect
    assert request is not None

    partial = session.tick(
        _context(0.21, (0.2, 0.2), (0.2, 0.2), 0),
        effect_result=_effect_result(
            request.verification_id,
            success_mask=torch.tensor([False, False]),
            failure_mask=torch.tensor([True, False]),
        ),
    )

    assert partial.pending_effect is not None
    assert partial.pending_effect.env_mask.tolist() == [False, True]
    assert not any(
        event.kind is ExecutionEventKind.SKILL_RETRY for event in partial.events
    )

    unresolved_request = partial.pending_effect
    resolved = session.tick(
        _context(0.22, (0.2, 0.2), (0.2, 0.2), 0),
        effect_result=_effect_result(
            unresolved_request.verification_id,
            success_mask=torch.tensor([False, True]),
            failure_mask=torch.tensor([False, False]),
        ),
    )

    held = resolved.task_state.get_held_object("arm")
    assert held is not None and held.env_mask is not None
    assert held.env_mask.tolist() == [False, True]
    failed_event = next(
        event
        for event in resolved.events
        if event.kind is ExecutionEventKind.EFFECT_VERIFICATION_FAILED
    )
    retry_event = next(
        event
        for event in resolved.events
        if event.kind is ExecutionEventKind.SKILL_RETRY
    )
    assert failed_event.env_mask.tolist() == [True, False]
    assert retry_event.env_mask.tolist() == [True, False]

    retry_command = session.tick(_context(0.23, (0.2, 0.2), (0.2, 0.2), 0))
    assert retry_command.command is not None
    assert retry_command.command.active_mask.tolist() == [True, False]


def test_effect_failure_applies_request_owned_invalidation_before_recovery() -> None:
    initial = _with_held_object(_context(0.0, (0.0, 0.0), (0.2, 0.2), 0)).task
    session, waiting = _effect_session(
        batch_size=2,
        max_skill_retries=1,
        task_state=initial,
    )
    request = waiting.pending_effect
    assert request is not None
    assert request.failure_invalidation.held_object_updates == {"arm": None}

    terminal = session.tick(
        _context(
            0.21,
            (0.2, 0.2),
            (0.2, 0.2),
            0,
            control_dt=CONTROL_DT,
        ),
        effect_result=_effect_result(
            request.verification_id,
            success_mask=torch.tensor([False, True]),
            failure_mask=torch.tensor([True, False]),
            invalidation_mask=torch.tensor([True, False]),
            retry_mask=torch.tensor([False, False]),
        ),
    )

    held = terminal.task_state.get_held_object("arm")
    assert held is not None and held.env_mask is not None
    assert held.env_mask.tolist() == [False, True]
    assert terminal.eligible_mask.tolist() == [False, True]
    assert any(
        event.kind is ExecutionEventKind.RECOVERY_REQUIRED
        and event.env_mask.tolist() == [True, False]
        for event in terminal.events
    )
    assert not any(
        event.kind is ExecutionEventKind.SKILL_RETRY for event in terminal.events
    )
    assert session.latest_context.control_dt == pytest.approx(CONTROL_DT)


def test_inverse_proof_can_preserve_state_while_failure_requires_recovery() -> None:
    initial = _with_held_object(_context(0.0, 0.0, 0.2, 0)).task
    session, waiting = _effect_session(task_state=initial)
    request = waiting.pending_effect
    assert request is not None
    failure = torch.tensor([True])

    terminal = session.tick(
        _context(0.21, 0.2, 0.2, 0),
        effect_result=_effect_result(
            request.verification_id,
            success_mask=torch.tensor([False]),
            failure_mask=failure,
            invalidation_mask=torch.tensor([False]),
            retry_mask=torch.tensor([False]),
            expectation_results=(
                EffectExpectationResult(
                    expectation_id="source",
                    satisfied_mask=torch.tensor([False]),
                    contradicted_mask=failure,
                    inverse_satisfied_mask=failure,
                ),
            ),
        ),
    )

    held = terminal.task_state.get_held_object("arm")
    assert held is not None and held.env_mask is not None and held.env_mask.all()
    assert terminal.status is ExecutionStatus.FAILED
    assert any(
        event.kind is ExecutionEventKind.RECOVERY_REQUIRED for event in terminal.events
    )


def test_unresolved_effect_timeout_invalidates_active_state_fail_closed() -> None:
    initial = _with_held_object(_context(0.0, 0.0, 0.2, 0)).task
    session, waiting = _effect_session(
        skill_timeout=0.25,
        max_skill_retries=1,
        task_state=initial,
    )
    assert waiting.pending_effect is not None

    terminal = session.tick(_context(0.26, 0.2, 0.2, 0))

    assert terminal.status is ExecutionStatus.FAILED
    assert terminal.task_state.get_held_object("arm") is None
    kinds = {event.kind for event in terminal.events}
    assert ExecutionEventKind.EFFECT_VERIFICATION_TIMEOUT in kinds
    assert ExecutionEventKind.RECOVERY_REQUIRED in kinds
    assert ExecutionEventKind.SKILL_RETRY not in kinds


def test_effect_failure_exhaustion_advances_completed_rows_without_empty_request() -> (
    None
):
    session, waiting = _effect_session(batch_size=2, max_skill_retries=0)
    request = waiting.pending_effect
    assert request is not None

    terminal = session.tick(
        _context(0.21, (0.2, 0.2), (0.2, 0.2), 0),
        effect_result=_effect_result(
            request.verification_id,
            success_mask=torch.tensor([True, False]),
            failure_mask=torch.tensor([False, True]),
        ),
    )

    held = terminal.task_state.get_held_object("arm")
    assert terminal.status is ExecutionStatus.COMPLETED
    assert terminal.eligible_mask.tolist() == [True, False]
    assert terminal.pending_effect is None
    assert terminal.command is None
    assert held is not None and held.env_mask is not None
    assert held.env_mask.tolist() == [True, False]
    assert any(
        event.kind is ExecutionEventKind.RECOVERY_EXHAUSTED
        and event.env_mask.tolist() == [False, True]
        for event in terminal.events
    )
    assert any(
        event.kind is ExecutionEventKind.SESSION_COMPLETED for event in terminal.events
    )


def test_deactivating_last_unresolved_effect_row_advances_barrier() -> None:
    session, waiting = _effect_session(batch_size=2)
    request = waiting.pending_effect
    assert request is not None
    partial = session.tick(
        _context(0.21, (0.2, 0.2), (0.2, 0.2), 0),
        effect_result=_effect_result(
            request.verification_id,
            success_mask=torch.tensor([True, False]),
            failure_mask=torch.tensor([False, False]),
        ),
    )
    assert partial.pending_effect is not None

    session.deactivate_rows(
        torch.tensor([False, True]),
        reason="effect observation terminated",
    )
    terminal = session.tick(_context(0.22, (0.2, 0.2), (0.2, 0.2), 0))

    assert terminal.status is ExecutionStatus.COMPLETED
    assert terminal.eligible_mask.tolist() == [True, False]
    assert terminal.pending_effect is None
    assert not any(
        event.kind is ExecutionEventKind.EFFECT_VERIFICATION_REQUIRED
        for event in terminal.events
    )


def test_deactivating_all_effect_rows_is_terminal_and_clears_request() -> None:
    session, _ = _effect_session(batch_size=2)

    changed = session.deactivate_rows(
        torch.tensor([True, True]),
        reason="all environments terminated",
    )
    terminal = session.tick(_context(0.21, (0.2, 0.2), (0.2, 0.2), 0))

    assert changed.tolist() == [True, True]
    assert terminal.status is ExecutionStatus.FAILED
    assert terminal.pending_effect is None
    assert any(
        event.kind is ExecutionEventKind.SESSION_FAILED for event in terminal.events
    )
    assert not any(
        event.kind is ExecutionEventKind.EFFECT_VERIFICATION_REQUIRED
        for event in terminal.events
    )


def test_effect_request_deadline_is_stable_and_accepts_result_at_boundary() -> None:
    session, waiting = _effect_session(skill_timeout=0.25)
    request = waiting.pending_effect
    assert request is not None
    assert request.requested_at == pytest.approx(0.2)
    assert request.deadline == pytest.approx(0.25)

    polled = session.tick(_context(0.24, 0.2, 0.2, 0))
    assert polled.pending_effect is not None
    assert polled.pending_effect.verification_id == request.verification_id
    assert polled.pending_effect.requested_at == request.requested_at
    assert polled.pending_effect.deadline == request.deadline

    completed = session.tick(
        _context(0.25, 0.2, 0.2, 0),
        effect_result=_effect_result(
            request.verification_id,
            success_mask=torch.tensor([True]),
            failure_mask=torch.tensor([False]),
        ),
    )
    assert completed.status is ExecutionStatus.COMPLETED


def test_session_revision_cannot_abandon_pending_effect_verification() -> None:
    engine, _ = _engine()
    engine.register(EffectAction())
    base = _invocation(engine)
    invocation = SkillInvocation(
        skill_id="effect",
        goal=base.goal,
        binding=base.binding,
        motion_policy=base.motion_policy,
        recovery_policy=base.recovery_policy,
    )
    session = engine.start((invocation,), _context(0.0, 0.0, 0.2, 0))
    session.tick(_context(0.0, 0.0, 0.2, 0))
    session.tick(_context(0.1, 0.0, 0.2, 0))
    waiting = session.tick(_context(0.2, 0.2, 0.2, 0))
    assert waiting.pending_effect is not None

    with pytest.raises(RuntimeError, match="physical-effect resolution"):
        session.revise_current(replace(invocation, revision=1))

    assert session.effect_verification_pending is True
    completed = session.tick(
        _context(0.3, 0.2, 0.2, 0),
        effect_result=_effect_result(
            waiting.pending_effect.verification_id,
            torch.tensor([True]),
            torch.tensor([False]),
        ),
    )
    assert completed.status is ExecutionStatus.COMPLETED
    assert completed.task_state.get_held_object("arm") is not None


def test_effect_failure_does_not_commit_and_exhausts_retry_budget() -> None:
    engine, _ = _engine()
    engine.register(EffectAction())
    base = _invocation(engine, max_skill_retries=0)
    invocation = SkillInvocation(
        skill_id="effect",
        goal=base.goal,
        binding=base.binding,
        motion_policy=base.motion_policy,
        recovery_policy=base.recovery_policy,
    )
    session = engine.start((invocation,), _context(0.0, 0.0, 0.2, 0))
    session.tick(_context(0.0, 0.0, 0.2, 0))
    session.tick(_context(0.1, 0.0, 0.2, 0))

    waiting = session.tick(_context(0.2, 0.2, 0.2, 0))
    assert waiting.pending_effect is not None
    failed = session.tick(
        _context(0.3, 0.2, 0.2, 0),
        effect_result=_effect_result(
            waiting.pending_effect.verification_id,
            torch.tensor([False]),
            torch.tensor([True]),
        ),
    )

    assert failed.status is ExecutionStatus.FAILED
    assert failed.task_state.get_held_object("arm") is None
    assert any(
        event.kind is ExecutionEventKind.RECOVERY_EXHAUSTED for event in failed.events
    )


def test_pending_effect_timeout_exhausts_without_committing_late_result() -> None:
    engine, _ = _engine()
    engine.register(EffectAction())
    base = _invocation(
        engine,
        max_skill_retries=0,
        skill_timeout=0.25,
    )
    invocation = SkillInvocation(
        skill_id="effect",
        goal=base.goal,
        binding=base.binding,
        motion_policy=base.motion_policy,
        recovery_policy=base.recovery_policy,
    )
    session = engine.start((invocation,), _context(0.0, 0.0, 0.2, 0))
    session.tick(_context(0.0, 0.0, 0.2, 0))
    session.tick(_context(0.1, 0.0, 0.2, 0))
    waiting = session.tick(_context(0.2, 0.2, 0.2, 0))
    assert waiting.pending_effect is not None

    timed_out = session.tick(
        _context(0.3, 0.2, 0.2, 0),
        effect_result=_effect_result(
            waiting.pending_effect.verification_id,
            torch.tensor([True]),
            torch.tensor([False]),
        ),
    )

    kinds = {event.kind for event in timed_out.events}
    assert ExecutionEventKind.EFFECT_VERIFICATION_TIMEOUT in kinds
    assert ExecutionEventKind.RECOVERY_EXHAUSTED in kinds
    assert timed_out.status is ExecutionStatus.FAILED
    assert timed_out.pending_effect is None
    assert timed_out.task_state.get_held_object("arm") is None


def test_effect_timeout_exhaustion_advances_rows_already_verified() -> None:
    session, waiting = _effect_session(
        batch_size=2,
        max_skill_retries=0,
        skill_timeout=0.25,
    )
    request = waiting.pending_effect
    assert request is not None
    partial = session.tick(
        _context(0.21, (0.2, 0.2), (0.2, 0.2), 0),
        effect_result=_effect_result(
            request.verification_id,
            success_mask=torch.tensor([True, False]),
            failure_mask=torch.tensor([False, False]),
        ),
    )
    assert partial.pending_effect is not None

    terminal = session.tick(_context(0.3, (0.2, 0.2), (0.2, 0.2), 0))

    held = terminal.task_state.get_held_object("arm")
    assert terminal.status is ExecutionStatus.COMPLETED
    assert terminal.eligible_mask.tolist() == [True, False]
    assert terminal.pending_effect is None
    assert held is not None and held.env_mask is not None
    assert held.env_mask.tolist() == [True, False]
    timeout_event = next(
        event
        for event in terminal.events
        if event.kind is ExecutionEventKind.EFFECT_VERIFICATION_TIMEOUT
    )
    assert timeout_event.env_mask.tolist() == [False, True]


def test_effect_timeout_charges_concurrent_planning_failures() -> None:
    session, _ = _effect_session(
        batch_size=2,
        max_skill_retries=1,
        skill_timeout=0.25,
        action=MixedEffectAction(),
    )

    first_retry = session.tick(_context(0.3, (0.2, 0.2), (0.2, 0.2), 0))
    retry_event = next(
        event
        for event in first_retry.events
        if event.kind is ExecutionEventKind.SKILL_RETRY
    )
    planning_event = next(
        event
        for event in first_retry.events
        if event.kind is ExecutionEventKind.SKILL_PLANNING_FAILED
    )
    assert retry_event.env_mask.tolist() == [True, True]
    assert planning_event.env_mask.tolist() == [False, True]

    session.tick(_context(0.4, (0.2, 0.2), (0.2, 0.2), 0))
    second_wait = session.tick(_context(0.5, (0.2, 0.2), (0.2, 0.2), 0))
    assert second_wait.pending_effect is not None
    terminal = session.tick(_context(0.6, (0.2, 0.2), (0.2, 0.2), 0))

    assert terminal.status is ExecutionStatus.FAILED
    assert terminal.eligible_mask.tolist() == [False, False]
    exhausted = next(
        event
        for event in terminal.events
        if event.kind is ExecutionEventKind.RECOVERY_EXHAUSTED
    )
    assert exhausted.env_mask.tolist() == [True, True]


def test_deferred_effect_failure_charges_concurrent_planning_failures() -> None:
    session, waiting = _effect_session(
        batch_size=3,
        max_skill_retries=0,
        action=MixedEffectAction(),
    )
    request = waiting.pending_effect
    assert request is not None
    partial = session.tick(
        _context(0.21, (0.2, 0.2, 0.2), (0.2, 0.2, 0.2), 0),
        effect_result=_effect_result(
            request.verification_id,
            success_mask=torch.tensor([False, False, False]),
            failure_mask=torch.tensor([True, False, False]),
        ),
    )
    assert partial.pending_effect is not None
    assert partial.pending_effect.env_mask.tolist() == [False, True, False]

    session.deactivate_rows(
        torch.tensor([False, True, False]),
        reason="unresolved effect row terminated",
    )
    terminal = session.tick(_context(0.22, (0.2, 0.2, 0.2), (0.2, 0.2, 0.2), 0))

    assert terminal.status is ExecutionStatus.FAILED
    assert terminal.eligible_mask.tolist() == [False, False, False]
    planning_event = next(
        event
        for event in terminal.events
        if event.kind is ExecutionEventKind.SKILL_PLANNING_FAILED
    )
    exhausted = next(
        event
        for event in terminal.events
        if event.kind is ExecutionEventKind.RECOVERY_EXHAUSTED
    )
    assert planning_event.env_mask.tolist() == [False, False, True]
    assert exhausted.env_mask.tolist() == [True, False, True]


def test_effect_retry_invalidates_previous_verification_id() -> None:
    engine, _ = _engine()
    engine.register(EffectAction())
    base = _invocation(
        engine,
        max_skill_retries=1,
        skill_timeout=0.25,
    )
    invocation = SkillInvocation(
        skill_id="effect",
        goal=base.goal,
        binding=base.binding,
        motion_policy=base.motion_policy,
        recovery_policy=base.recovery_policy,
    )
    session = engine.start((invocation,), _context(0.0, 0.0, 0.2, 0))
    session.tick(_context(0.0, 0.0, 0.2, 0))
    session.tick(_context(0.1, 0.0, 0.2, 0))
    first_wait = session.tick(_context(0.2, 0.2, 0.2, 0))
    assert first_wait.pending_effect is not None
    old_id = first_wait.pending_effect.verification_id
    old_deadline = first_wait.pending_effect.deadline
    old_generation = first_wait.pending_effect.attempt_generation

    retry = session.tick(_context(0.3, 0.2, 0.2, 0))
    assert retry.command is not None
    assert any(event.kind is ExecutionEventKind.SKILL_RETRY for event in retry.events)
    session.tick(_context(0.4, 0.2, 0.2, 0))
    second_wait = session.tick(_context(0.5, 0.2, 0.2, 0))
    assert second_wait.pending_effect is not None
    assert second_wait.pending_effect.verification_id != old_id
    assert second_wait.pending_effect.attempt_generation == old_generation + 1
    assert second_wait.pending_effect.deadline > old_deadline

    with pytest.raises(ValueError, match="verification_id"):
        session.tick(
            _context(0.55, 0.2, 0.2, 0),
            effect_result=_effect_result(
                old_id,
                torch.tensor([True]),
                torch.tensor([False]),
            ),
        )


def test_effect_request_generation_advances_after_tracking_replan() -> None:
    engine, _ = _engine()
    effect = EffectAction()
    engine.register(effect)
    base = _invocation(engine)
    invocation = SkillInvocation(
        skill_id=effect.skill_id,
        goal=base.goal,
        binding=base.binding,
        motion_policy=base.motion_policy,
        recovery_policy=base.recovery_policy,
    )
    session = engine.start((invocation,), _context(0.0, 0.0, 0.2, 0))
    session.tick(_context(0.0, 0.0, 0.2, 0))

    replanned = session.tick(_context(0.1, 1.0, 0.2, 0))
    session.tick(_context(0.2, 1.0, 0.2, 0))
    waiting = session.tick(_context(0.3, 0.2, 0.2, 0))

    assert any(event.kind is ExecutionEventKind.REPLANNED for event in replanned.events)
    assert waiting.pending_effect is not None
    assert waiting.pending_effect.attempt_generation == 1


def test_failed_effect_plan_retries_without_requesting_effect_verification() -> None:
    engine, _ = _engine()
    engine.register(FailedEffectAction())
    base = _invocation(engine, max_skill_retries=0)
    invocation = SkillInvocation(
        skill_id="failed_effect",
        goal=base.goal,
        binding=base.binding,
        motion_policy=base.motion_policy,
        recovery_policy=base.recovery_policy,
    )
    session = engine.start((invocation,), _context(0.0, 0.0, 0.2, 0))
    failed = session.tick(_context(0.0, 0.0, 0.2, 0))

    assert failed.status is ExecutionStatus.FAILED
    assert failed.command is None
    assert failed.pending_effect is None
    assert not any(
        event.kind is ExecutionEventKind.EFFECT_VERIFICATION_REQUIRED
        for event in failed.events
    )
    assert any(
        event.kind is ExecutionEventKind.RECOVERY_EXHAUSTED for event in failed.events
    )


def test_boundary_stop_keeps_terminal_target_until_distinct_stable_observations():
    engine, _ = _engine()
    invocation = replace(
        _invocation(engine),
        tracking_policy=replace(TrackingPolicy.timed(), boundary_stop=True),
    )
    session = engine.start((invocation,), _context(0.0, 0.0, 0.2, 0))
    session.tick(_context(0.0, 0.0, 0.2, 0))
    session.tick(_context(0.1, 0.0, 0.2, 0))
    waiting = session.tick(_context(0.2, 0.19, 0.2, 0))
    assert torch.allclose(_joint_positions(waiting.command), torch.full((1, 2), 0.2))
    ready = _context(0.3, 0.2, 0.2, 0)
    assert session.tick(ready).status is ExecutionStatus.RUNNING
    assert session.tick(ready).status is ExecutionStatus.RUNNING
    assert session.tick(_context(0.4, 0.2, 0.2, 0)).status is ExecutionStatus.RUNNING
    assert session.tick(_context(0.5, 0.2, 0.2, 0)).status is ExecutionStatus.COMPLETED


def test_boundary_timeout_does_not_keep_failed_rows_in_timed_hold():
    engine, _ = _engine(batch_size=2)
    invocation = replace(
        _invocation(engine),
        tracking_policy=replace(
            TrackingPolicy.timed(settle_duration=2),
            boundary_stop=True,
            boundary_timeout=0.3,
        ),
    )
    session = engine.start((invocation,), _context(0.0, (0.0, 0.0), (0.2, 0.2), 0))
    session.tick(_context(0.0, (0.0, 0.0), (0.2, 0.2), 0))
    session.tick(_context(0.1, (0.0, 0.0), (0.2, 0.2), 0))
    session.tick(_context(0.2, (0.0, 0.2), (0.2, 0.2), 0))
    session.tick(_context(0.3, (0.0, 0.2), (0.2, 0.2), 0))
    result = session.tick(_context(0.5, (0.0, 0.2), (0.2, 0.2), 0))
    assert result.eligible_mask.tolist() == [False, True]
    assert result.command.active_mask.tolist() == [False, True]


def test_nonfinite_boundary_speed_rejects_only_affected_row():
    engine, _ = _engine(batch_size=2)
    invocation = replace(
        _invocation(engine),
        tracking_policy=replace(TrackingPolicy.timed(), boundary_stop=True),
    )
    session = engine.start((invocation,), _context(0.0, (0.0, 0.0), (0.2, 0.2), 0))
    session.tick(_context(0.0, (0.0, 0.0), (0.2, 0.2), 0))
    session.tick(_context(0.1, (0.0, 0.0), (0.2, 0.2), 0))
    context = _context(0.2, (0.2, 0.2), (0.2, 0.2), 0)
    context = replace(
        context,
        robot=replace(
            context.robot, qvel=torch.tensor([[float("nan"), 0.0], [0.0, 0.0]])
        ),
    )
    result = session.tick(context)
    assert result.eligible_mask.tolist() == [False, True]
    assert result.command.active_mask.tolist() == [False, True]


def test_boundary_stop_leaves_non_motion_command_contract_unchanged():
    engine, _ = _destination_engine(destinations=("first",))
    invocation = replace(
        _destination_invocation(engine),
        tracking_policy=replace(TrackingPolicy.timed(), boundary_stop=True),
    )
    session = engine.start((invocation,), _context(0.0, 0.0, 0.2, 0))
    assert session.tick(_context(0.0, 0.0, 0.2, 0)).command is not None
    assert session.tick(_context(0.1, 0.0, 0.2, 0)).status is ExecutionStatus.COMPLETED


def test_reference_bridge_preserves_phase_and_rebuild_join(monkeypatch):
    from embodichain.lab.sim.atomic_skills._expansion_phases import FREE_PHASES

    engine, action = _engine(batch_size=2)
    monkeypatch.setitem(FREE_PHASES, "dynamic", frozenset({"approach"}))
    engine.robot.get_qvel_limits.return_value = torch.full((2, 2), 0.5)
    engine.robot.get_qpos_limits.return_value = torch.tensor(
        [[[-3.0, 3.0], [-3.0, 3.0]]] * 2
    )

    def plan(request, context):
        points = torch.stack(
            (
                context.robot.qpos,
                context.robot.qpos + 0.00005,
                context.robot.qpos + 0.0001,
            ),
            dim=1,
        )
        return action.build_plan(
            request,
            context,
            success=torch.tensor([True, False]),
            trajectory=TimedTrajectory.from_uniform_step(
                points, env_ids=context.env_ids, step_dt=0.1
            ),
            segment_lengths={"approach": 3},
        )

    monkeypatch.setattr(action, "_plan", plan)
    context = _context(0.0, (0.0, 0.0), (0.0001, 0.0001), 0, control_dt=0.1)
    reference = torch.tensor([[0.01, 0.01], [100.0, 100.0]])
    context = replace(
        context,
        robot=replace(
            context.robot,
            command_qpos=reference,
            command_qvel=torch.tensor([[0.0, 0.0], [10.0, 10.0]]),
        ),
    )
    invocation = replace(
        _invocation(engine),
        tracking_policy=replace(TrackingPolicy.timed(), boundary_reference_bridge=True),
    )
    invocation = replace(
        invocation,
        recovery_policy=replace(
            invocation.recovery_policy, max_replans=0, max_skill_retries=0
        ),
    )
    result = engine.plan(invocation, context)
    join = result.diagnostics.metadata["reference_bridge"]["prefix_samples"]
    assert result.segments[0].name == "approach"
    assert torch.equal(result.joint_trajectory.positions[0, 0], reference[0])
    assert torch.equal(
        result.joint_trajectory.positions[0, join], context.robot.qpos[0]
    )
    assert torch.equal(result.joint_trajectory.velocities[:, join], torch.zeros((2, 2)))
    resolved = engine.resolve(invocation)
    rebuilt = engine.rebuild_plan_from_trajectory(
        resolved, context, result, replace(result.joint_trajectory, velocities=None)
    )
    assert rebuilt.commands.frame_count == result.commands.frame_count
    assert torch.equal(
        rebuilt.joint_trajectory.velocities[:, join], torch.zeros((2, 2))
    )
    changed = result.joint_trajectory.positions.clone()
    changed[0, 0, 0] += 0.001
    with pytest.raises(ValueError, match="reference takeover"):
        engine.rebuild_plan_from_trajectory(
            resolved,
            context,
            result,
            replace(result.joint_trajectory, positions=changed),
        )
    changed_join = result.joint_trajectory.positions.clone()
    changed_join[0, join + 2, 0] += 0.001
    with pytest.raises(ValueError, match="reference takeover"):
        engine.rebuild_plan_from_trajectory(
            resolved,
            context,
            result,
            replace(result.joint_trajectory, positions=changed_join),
        )
    zero_context = replace(
        context, robot=replace(context.robot, command_qpos=torch.zeros((2, 2)))
    )
    already_continuous = engine.plan(invocation, zero_context)
    assert (
        already_continuous.diagnostics.metadata["reference_bridge"]["prefix_samples"]
        == 0
    )
    assert already_continuous.commands.frame_count == 3
    moving = replace(
        context, robot=replace(context.robot, command_qvel=torch.ones((2, 2)))
    )
    moving_plan = engine.plan(invocation, moving)
    assert moving_plan.commands.frame_count == 3
    assert "reference_bridge_unavailable" in moving_plan.diagnostics.metadata
    projected = context.robot.with_qpos(torch.ones((2, 2)))
    assert torch.equal(projected.command_qpos, torch.ones((2, 2)))
    projected.command_qpos.zero_()
    assert torch.equal(context.robot.command_qpos, reference)


def test_reference_bridge_retains_physical_gate_after_shifted_phase(monkeypatch):
    from embodichain.lab.sim.atomic_skills._expansion_phases import FREE_PHASES

    engine, _ = _engine()
    engine.register(PhaseGateAction())
    monkeypatch.setitem(FREE_PHASES, "phase_gate", frozenset({"prepare"}))
    engine.robot.get_qvel_limits.return_value = torch.full((1, 2), 0.5)
    engine.robot.get_qpos_limits.return_value = torch.tensor(
        [[[-3.0, 3.0], [-3.0, 3.0]]]
    )
    context = _context(0.0, 0.0, 0.0001, 0, control_dt=0.1)
    context = replace(
        context,
        robot=replace(
            context.robot,
            command_qpos=torch.full((1, 2), 0.01),
            command_qvel=torch.zeros((1, 2)),
        ),
    )
    invocation = replace(
        _phase_gate_invocation(engine),
        tracking_policy=replace(TrackingPolicy.timed(), boundary_reference_bridge=True),
    )
    invocation = replace(
        invocation,
        recovery_policy=replace(
            invocation.recovery_policy, max_replans=0, max_skill_retries=0
        ),
    )
    session = engine.start((invocation,), context)
    boundary_index = session.active_plan.segments[1].start
    assert boundary_index > 2
    for i in range(boundary_index - 1):
        tick = session.tick(
            replace(context, robot=replace(context.robot, timestamp=i * 0.1))
        )
        assert tick.pending_phase_effect_gate is None
    boundary = session.tick(
        replace(
            context, robot=replace(context.robot, timestamp=(boundary_index - 1) * 0.1)
        )
    )
    request = boundary.pending_phase_effect_gate
    assert request is not None and request.segment_name == "commit"
    assert request.next_waypoint_index == boundary_index
    blocked = session.tick(
        replace(context, robot=replace(context.robot, timestamp=boundary_index * 0.1))
    )
    assert blocked.pending_phase_effect_gate is not None
    assert torch.equal(
        _joint_positions(blocked.command), _joint_positions(boundary.command)
    )


def test_boundary_ready_row_retains_terminal_targets_while_peer_waits():
    engine, _ = _engine(batch_size=2)
    invocation = replace(
        _invocation(engine),
        tracking_policy=replace(TrackingPolicy.timed(), boundary_stop=True),
    )
    session = engine.start((invocation,), _context(0.0, (0.0, 0.0), (0.2, 0.2), 0))
    session.tick(_context(0.0, (0.0, 0.0), (0.2, 0.2), 0))
    session.tick(_context(0.1, (0.0, 0.0), (0.2, 0.2), 0))
    for time in (0.2, 0.3, 0.4):
        waiting = session.tick(_context(time, (0.1995, 0.0), (0.2, 0.2), 0))
    assert waiting.status is ExecutionStatus.RUNNING
    assert waiting.command.active_mask.tolist() == [True, True]
    assert torch.allclose(_joint_positions(waiting.command), torch.full((2, 2), 0.2))
