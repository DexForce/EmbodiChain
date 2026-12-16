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

"""Tests for controller-independent atomic-skill execution scheduling."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import replace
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
    CommandAcknowledgement,
    CommandAckStatus,
    CommandOperation,
    EndEffectorPoseGoal,
    EffectVerificationRequest,
    EffectVerificationResult,
    ExecutionEventKind,
    ExecutionRunner,
    ExecutionRunnerCfg,
    HeldObjectGuardRequest,
    HeldObjectState,
    JOINT_POSITION_CAPABILITY,
    JointPositionPayload,
    JointPositionTrackingMetric,
    JointPositionTarget,
    MotionPolicy,
    ObjectSemantics,
    PhaseEffectGateRequest,
    PhaseEffectGateRequirement,
    PhaseEffectGateResult,
    PhysicalEvidenceBatch,
    PhysicalEvidenceFrame,
    PhysicalEvidenceProvider,
    PhysicalEvidenceRequest,
    PlanningContextTrackingFeedbackProvider,
    PlanningContext,
    RecoveryPolicy,
    ResolvedSkillRequest,
    RobotObservation,
    RuntimeCommandFrame,
    RuntimeEndpointTarget,
    RunnerStatus,
    RunnerStep,
    SceneSnapshot,
    SkillBindingContract,
    SkillEndpointRequirement,
    SkillResourceSlot,
    StateDelta,
    TaskState,
    TimedTrajectory,
    TrackingEvaluation,
    TrackingEvaluatorRegistry,
    TrackingFeedbackBatch,
    TrackingFeedbackProviderRegistry,
    TrackingFeedbackSourceRef,
    TrackingMetricCfg,
    TrackingRuntime,
    TrackingState,
)

BATCH_SIZE = 1
ROBOT_DOF = 2
FIRST_INTERVAL = 0.1
SECOND_INTERVAL = 0.2
MINIMUM_CYCLE_TIME = 0.01
TARGET_POSITION = 1.0


def _effect_result(
    verification_id: int,
    success_mask: torch.Tensor,
    failure_mask: torch.Tensor,
    *,
    invalidation_mask: torch.Tensor | None = None,
    retry_mask: torch.Tensor | None = None,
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
    )


def _phase_gate_result(
    request: PhaseEffectGateRequest,
    *,
    success: bool,
    batch_size: int,
) -> PhaseEffectGateResult:
    """Build one all-row gate decision correlated with a runner request."""
    success_mask = torch.full((batch_size,), success, dtype=torch.bool)
    failure_mask = torch.zeros(batch_size, dtype=torch.bool)
    return PhaseEffectGateResult(
        verification_id=request.verification_id,
        gate_id=request.gate_id,
        attempt_generation=request.attempt_generation,
        invocation_index=request.invocation_index,
        next_waypoint_index=request.next_waypoint_index,
        success_mask=success_mask,
        failure_mask=failure_mask,
        retry_mask=failure_mask,
    )


class FakeClock:
    """Deterministic clock used by non-blocking runner tests."""

    def __init__(self) -> None:
        self.time = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        """Return deterministic time."""
        return self.time

    def sleep(self, duration: float) -> None:
        """Advance deterministic time."""
        self.sleeps.append(duration)
        self.time += duration

    def advance(self, duration: float) -> None:
        """Advance time outside the runner's blocking loop."""
        self.time += duration


class QuantizedFakeClock(FakeClock):
    """Clock that rejects sleeps outside its representable time grid."""

    def __init__(self, sleep_quantum: float) -> None:
        super().__init__()
        self.sleep_quantum = sleep_quantum

    def sleep(self, duration: float) -> None:
        """Advance only by an integer number of clock quanta."""
        ratio = duration / self.sleep_quantum
        if not math.isclose(ratio, round(ratio), rel_tol=1.0e-6, abs_tol=1.0e-9):
            raise ValueError("duration must align to the clock quantum")
        super().sleep(duration)


class FakeObservationProvider:
    """In-memory robot observation provider."""

    def __init__(self, clock: FakeClock, batch_size: int = BATCH_SIZE) -> None:
        self.clock = clock
        self.qpos = torch.zeros(batch_size, ROBOT_DOF)
        self.fail = False

    def observe(self, task_state: TaskState) -> PlanningContext:
        """Return the current in-memory robot state."""
        if self.fail:
            raise RuntimeError("observation unavailable")
        return PlanningContext(
            robot=RobotObservation(
                timestamp=self.clock.now(),
                qpos=self.qpos,
                qvel=torch.zeros_like(self.qpos),
            ),
            task=task_state,
            scene=SceneSnapshot(timestamp=self.clock.now(), version=0),
            env_ids=torch.arange(self.qpos.shape[0], dtype=torch.long),
        )


class FakePhysicalEvidenceProvider:
    """Evidence provider aligned with the in-memory observation provider."""

    def __init__(self) -> None:
        self.requests: list[PhysicalEvidenceRequest] = []

    def collect(
        self,
        context: PlanningContext,
        request: PhysicalEvidenceRequest,
    ) -> PhysicalEvidenceFrame:
        self.requests.append(request.snapshot())
        values = context.robot.qpos[:, :1].clone()
        return PhysicalEvidenceFrame(
            timestamp=request.timestamp,
            observation_revision=request.observation_revision,
            env_ids=request.env_ids,
            batches={
                "arm_qpos": PhysicalEvidenceBatch(
                    evidence_id="arm_qpos",
                    values=values,
                    valid=torch.ones(context.batch_size, dtype=torch.bool),
                    acquisition_errors=(None,) * context.batch_size,
                    timestamp=request.timestamp,
                    env_ids=request.env_ids,
                    observation_revision=request.observation_revision,
                )
            },
        )


class MismatchedPhysicalEvidenceProvider(FakePhysicalEvidenceProvider):
    """Evidence provider that returns one well-formed but unrelated frame."""

    def __init__(self, mismatch: str) -> None:
        super().__init__()
        self.mismatch = mismatch

    def collect(
        self,
        context: PlanningContext,
        request: PhysicalEvidenceRequest,
    ) -> PhysicalEvidenceFrame:
        del context
        self.requests.append(request.snapshot())
        timestamp = (
            request.timestamp + 1.0
            if self.mismatch == "timestamp"
            else request.timestamp
        )
        revision = (
            request.observation_revision + 1
            if self.mismatch == "observation_revision"
            else request.observation_revision
        )
        env_ids = (
            request.env_ids.flip(0) if self.mismatch == "env_ids" else request.env_ids
        )
        return PhysicalEvidenceFrame(
            timestamp=timestamp,
            observation_revision=revision,
            env_ids=env_ids,
        )


class FakeCommandSink:
    """Recording command sink with configurable acknowledgements and tracking."""

    def __init__(self, provider: FakeObservationProvider) -> None:
        self.provider = provider
        self.send_statuses: deque[CommandAckStatus] = deque()
        self.follow_commands: deque[bool] = deque()
        self.sent: list[RuntimeCommandFrame] = []
        self.send_times: list[float] = []
        self.held: list[tuple[tuple[RuntimeEndpointTarget, ...], PlanningContext]] = []
        self.cancelled: list[tuple[RuntimeEndpointTarget, ...]] = []
        self.cancel_count = 0

    def send(
        self,
        command: RuntimeCommandFrame,
        *,
        timeout: float,
    ) -> CommandAcknowledgement:
        """Record an active command and optionally update observed qpos."""
        self.sent.append(command)
        self.send_times.append(self.provider.clock.now())
        status = (
            self.send_statuses.popleft()
            if self.send_statuses
            else CommandAckStatus.ACCEPTED
        )
        follows = self.follow_commands.popleft() if self.follow_commands else True
        if status is CommandAckStatus.ACCEPTED and follows:
            positions = self.provider.qpos.clone()
            for endpoint_command in command.commands:
                target = endpoint_command.target
                payload = endpoint_command.payload
                assert isinstance(target, JointPositionTarget)
                assert isinstance(payload, JointPositionPayload)
                joint_ids = list(target.joint_ids)
                positions[:, joint_ids] = torch.where(
                    command.active_mask[:, None],
                    payload.positions,
                    positions[:, joint_ids],
                )
            self.provider.qpos = positions
        return CommandAcknowledgement(status)

    def hold(
        self,
        targets: tuple[RuntimeEndpointTarget, ...],
        context: PlanningContext,
        *,
        timeout: float,
    ) -> CommandAcknowledgement:
        """Record targets and apply the supplied observed-state hold."""
        self.held.append((tuple(targets), context))
        self.provider.qpos = context.robot.qpos.clone()
        return CommandAcknowledgement.accepted_ack()

    def cancel(
        self,
        targets: tuple[RuntimeEndpointTarget, ...],
        *,
        timeout: float,
    ) -> CommandAcknowledgement:
        """Record controller cancellation."""
        self.cancelled.append(tuple(targets))
        self.cancel_count += 1
        return CommandAcknowledgement.accepted_ack()


class RaisingFeedbackProvider:
    """Built-in-source replacement that simulates a provider failure."""

    provider_id = "planning_context.robot"
    revision = "1"

    def observe(
        self,
        source: TrackingFeedbackSourceRef,
        context: PlanningContext,
    ) -> TrackingFeedbackBatch:
        """Raise instead of returning required feedback."""
        del source, context
        raise RuntimeError("provider unavailable")


class RaisingJointTrackingEvaluator:
    """Joint evaluator replacement that simulates an evaluation failure."""

    metric_id = JointPositionTrackingMetric.metric_id
    revision = JointPositionTrackingMetric.revision
    metric_type = JointPositionTrackingMetric

    def evaluate(
        self,
        desired: TrackingState,
        observed: TrackingState,
        valid_mask: torch.Tensor,
        metric: TrackingMetricCfg,
    ) -> TrackingEvaluation:
        """Raise instead of evaluating required feedback."""
        del desired, observed, valid_mask, metric
        raise RuntimeError("evaluator unavailable")


class MaskedFeedbackProvider(PlanningContextTrackingFeedbackProvider):
    """Context provider exposing a deterministic per-row validity mask."""

    def __init__(self, valid_mask: tuple[bool, ...]) -> None:
        self.valid_mask = valid_mask

    def observe(
        self,
        source: TrackingFeedbackSourceRef,
        context: PlanningContext,
    ) -> TrackingFeedbackBatch:
        """Return built-in feedback with selected rows marked invalid."""
        feedback = super().observe(source, context)
        return TrackingFeedbackBatch(
            source=feedback.source,
            state=feedback.state,
            valid_mask=torch.tensor(
                self.valid_mask,
                dtype=torch.bool,
                device=feedback.state.device,
            ),
            timestamp=feedback.timestamp,
        )


class TimedAction(AtomicSkill[EndEffectorPoseGoal, SkillOptions]):
    """Test action with explicit non-uniform command intervals."""

    skill_id: ClassVar[str] = "timed"
    GoalType: ClassVar[type] = EndEffectorPoseGoal
    binding_contract: ClassVar[SkillBindingContract] = SkillBindingContract(
        slots=(
            SkillResourceSlot(
                slot_id="primary",
                endpoints=(
                    SkillEndpointRequirement(
                        endpoint_id="motion",
                        capabilities=frozenset({JOINT_POSITION_CAPABILITY}),
                    ),
                ),
            ),
        )
    )

    def __init__(
        self,
        *,
        with_effect: bool = False,
        with_phase_gate: bool = False,
        timing_fault: str | None = None,
    ) -> None:
        super().__init__()
        self.with_effect = with_effect
        self.with_phase_gate = with_phase_gate
        self.timing_fault = timing_fault
        self.plan_count = 0

    def _plan(
        self,
        request: ResolvedSkillRequest[EndEffectorPoseGoal, SkillOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        """Plan three samples with intervals 0.1 s and 0.2 s."""
        goal = self.require_goal(request)
        self.plan_count += 1
        assert isinstance(goal.xpos, torch.Tensor)
        target_value = float(goal.xpos[0, 3])
        target = torch.full_like(context.robot.qpos, target_value)
        midpoint = torch.lerp(context.robot.qpos, target, 0.5)
        positions = torch.stack([context.robot.qpos, midpoint, target], dim=1)
        dt = torch.tensor(
            [[0.0, FIRST_INTERVAL, SECOND_INTERVAL]],
            dtype=torch.float32,
        ).repeat(context.batch_size, 1)
        if self.timing_fault == "first_mismatch":
            dt[1, 1] *= 2.0
        elif self.timing_fault == "later_mismatch":
            dt[1, 2] *= 2.0
        elif self.timing_fault == "later_short":
            dt[:, 2] = MINIMUM_CYCLE_TIME / 2.0
        trajectory = TimedTrajectory.from_positions(
            positions,
            env_ids=context.env_ids,
            dt=dt,
        )
        effects = StateDelta()
        if self.with_effect:
            semantics = ObjectSemantics(
                affordance=Affordance(),
                geometry={},
                entity_id="runner-object",
                label="runner-object",
            )
            held = HeldObjectState(
                semantics=semantics,
                object_to_eef=torch.eye(4),
                grasp_xpos=torch.eye(4),
            )
            effects = StateDelta(held_object_updates={"arm": held})
        return self.build_plan(
            request,
            context,
            success=True,
            trajectory=trajectory,
            expected_effects=effects,
            segment_lengths=(
                {"prepare": 2, "commit": 1} if self.with_phase_gate else None
            ),
        )


def _timed_action_binding(action: TimedAction) -> SkillBinding:
    """Bind the timed action's generic motion endpoint to the fake arm."""
    return action.planning_services.bind_control_parts(
        TimedAction.binding_contract,
        {"primary": {"motion": "arm"}},
    )


def _make_runner(
    *,
    with_effect: bool = False,
    with_phase_gate: bool = False,
    batch_size: int = BATCH_SIZE,
    control_joint_ids: tuple[int, ...] | None = None,
    max_skill_retries: int = 2,
    skill_timeout: float = 10.0,
    tracking_runtime: TrackingRuntime | None = None,
    hold_on_completion: bool = True,
    hold_during_effect_verification: bool = True,
    physical_evidence_provider: PhysicalEvidenceProvider | None = None,
    clock: FakeClock | None = None,
    minimum_cycle_time: float = MINIMUM_CYCLE_TIME,
    timing_fault: str | None = None,
    plan_lifecycle=None,
) -> tuple[
    ExecutionRunner,
    FakeClock,
    FakeObservationProvider,
    FakeCommandSink,
    TimedAction,
]:
    active_clock = FakeClock() if clock is None else clock
    provider = FakeObservationProvider(active_clock, batch_size)
    sink = FakeCommandSink(provider)
    robot = Mock()
    robot.device = torch.device("cpu")
    robot.dof = ROBOT_DOF
    robot.control_parts = {"arm": object()}
    robot.get_qpos.return_value = torch.zeros(batch_size, ROBOT_DOF)
    robot.get_joint_ids.return_value = list(
        range(ROBOT_DOF) if control_joint_ids is None else control_joint_ids
    )
    generator = Mock()
    generator.robot = robot
    generator.device = torch.device("cpu")
    generator.planner.cfg.planner_type = "stub"
    action = TimedAction(
        with_effect=with_effect,
        with_phase_gate=with_phase_gate,
        timing_fault=timing_fault,
    )
    engine = AtomicSkillEngine(generator, tracking_runtime=tracking_runtime)
    engine.register(action)
    initial_task = TaskState.empty(batch_size, "cpu")
    initial_context = provider.observe(initial_task)
    goal_pose = torch.eye(4)
    goal_pose[0, 3] = TARGET_POSITION
    invocation = SkillInvocation(
        skill_id="timed",
        goal=EndEffectorPoseGoal(goal_pose),
        binding=_timed_action_binding(action),
        motion_policy=MotionPolicy(sample_count=3),
        recovery_policy=RecoveryPolicy(
            max_replans=2,
            max_skill_retries=max_skill_retries,
            skill_timeout=skill_timeout,
        ),
        phase_effect_gates=(
            (
                PhaseEffectGateRequirement(
                    gate_id="physical_ready",
                    segment_name="commit",
                ),
            )
            if with_phase_gate
            else ()
        ),
    )
    session = engine.start(
        (invocation,), initial_context, plan_lifecycle=plan_lifecycle
    )
    runner = ExecutionRunner(
        session,
        provider,
        sink,
        clock=active_clock,
        cfg=ExecutionRunnerCfg(
            minimum_cycle_time=minimum_cycle_time,
            hold_on_completion=hold_on_completion,
            hold_during_effect_verification=hold_during_effect_verification,
        ),
        physical_evidence_provider=physical_evidence_provider,
    )
    return runner, active_clock, provider, sink, action


def _successful_effect_result(
    context: PlanningContext,
    request: EffectVerificationRequest,
) -> EffectVerificationResult:
    """Correlate a successful result with the pending effect boundary."""
    return _effect_result(
        verification_id=request.verification_id,
        success_mask=torch.ones(
            context.batch_size,
            dtype=torch.bool,
            device=context.robot.qpos.device,
        ),
        failure_mask=torch.zeros(
            context.batch_size,
            dtype=torch.bool,
            device=context.robot.qpos.device,
        ),
    )


def _unresolved_effect_result(
    context: PlanningContext,
    request: EffectVerificationRequest,
) -> EffectVerificationResult:
    """Keep every row pending at the current effect boundary."""
    return _effect_result(
        verification_id=request.verification_id,
        success_mask=torch.zeros(
            context.batch_size,
            dtype=torch.bool,
            device=context.robot.qpos.device,
        ),
        failure_mask=torch.zeros(
            context.batch_size,
            dtype=torch.bool,
            device=context.robot.qpos.device,
        ),
    )


def test_joint_feedback_ignores_motion_outside_bound_endpoint() -> None:
    runner, clock, provider, sink, action = _make_runner(control_joint_ids=(0,))

    runner.step()
    provider.qpos[:, 1] = 42.0
    clock.advance(FIRST_INTERVAL)
    second = runner.step()
    clock.advance(SECOND_INTERVAL)
    runner.step()
    clock.advance(SECOND_INTERVAL)
    completed = runner.step()

    assert action.plan_count == 1
    assert len(sink.sent) == 3
    assert not any(
        event.kind is ExecutionEventKind.TRACKING_DIVERGED
        for step in (second, completed)
        if step.tick is not None
        for event in step.tick.events
    )
    assert completed.status is RunnerStatus.COMPLETED
    assert provider.qpos[0, 1].item() == 42.0


def test_runner_dispatches_only_when_timed_waypoint_is_due() -> None:
    runner, clock, _, sink, _ = _make_runner()

    first = runner.step()
    early = runner.step()
    clock.advance(FIRST_INTERVAL)
    second = runner.step()
    clock.advance(SECOND_INTERVAL)
    third = runner.step()

    assert first.command_count == 1
    assert first.wait_duration == pytest.approx(FIRST_INTERVAL)
    assert early.is_waiting
    assert len(sink.sent) == 3
    assert sink.send_times == pytest.approx(
        [0.0, FIRST_INTERVAL, FIRST_INTERVAL + SECOND_INTERVAL]
    )
    assert second.command_count == 2
    assert second.wait_duration == pytest.approx(SECOND_INTERVAL)
    assert third.command_count == 3
    assert third.wait_duration == pytest.approx(SECOND_INTERVAL)


def test_runner_calls_held_object_guard_with_fresh_command_phase() -> None:
    runner, _, _, sink, _ = _make_runner()
    observed: list[tuple[float, HeldObjectGuardRequest]] = []

    def verifier(
        context: PlanningContext,
        request: HeldObjectGuardRequest,
    ) -> None:
        observed.append((context.robot.timestamp, request))
        return None

    first = runner.step(held_object_guard_verifier=verifier)

    assert first.status is RunnerStatus.RUNNING
    assert len(sink.sent) == 1
    assert len(observed) == 1
    timestamp, request = observed[0]
    assert timestamp == 0.0
    assert request.verification_id == 0
    assert request.segment_name == "timed"
    assert request.attempt_generation == 0
    assert request.invocation_index == 0
    assert request.next_waypoint_index == 0


def test_runner_guard_exception_performs_cancel_then_observed_hold() -> None:
    runner, clock, _, sink, _ = _make_runner()
    runner.step()
    clock.advance(FIRST_INTERVAL)

    def verifier(
        context: PlanningContext,
        request: HeldObjectGuardRequest,
    ) -> None:
        del context, request
        raise RuntimeError("guard evidence unavailable")

    failed = runner.step(held_object_guard_verifier=verifier)

    assert failed.status is RunnerStatus.FAILED
    assert [dispatch.operation for dispatch in failed.dispatches] == [
        CommandOperation.CANCEL,
        CommandOperation.HOLD,
    ]
    assert sink.cancel_count == 1
    assert [target.target_id for target in sink.cancelled[0]] == ["arm"]
    assert failed.message is not None
    assert "guard evidence unavailable" in failed.message


def test_runner_phase_gate_polls_fresh_state_and_replays_preceding_command() -> None:
    runner, clock, _, sink, _ = _make_runner(with_phase_gate=True)
    requests: list[tuple[float, PhaseEffectGateRequest]] = []

    first = runner.step()
    clock.advance(first.wait_duration)
    boundary = runner.step()
    assert boundary.tick is not None
    assert boundary.tick.pending_phase_effect_gate is not None
    clock.advance(boundary.wait_duration)

    def verifier(
        context: PlanningContext,
        request: PhaseEffectGateRequest,
    ) -> PhaseEffectGateResult:
        requests.append((context.robot.timestamp, request))
        return _phase_gate_result(
            request,
            success=len(requests) == 2,
            batch_size=context.batch_size,
        )

    unresolved = runner.step(phase_effect_gate_verifier=verifier)
    assert unresolved.tick is not None
    assert unresolved.tick.pending_phase_effect_gate is not None
    clock.advance(unresolved.wait_duration)
    released = runner.step(phase_effect_gate_verifier=verifier)

    assert released.status is RunnerStatus.RUNNING
    assert released.tick is not None
    assert released.tick.pending_phase_effect_gate is None
    assert [value[1].verification_id for value in requests] == [0, 1]
    assert [value[1].next_waypoint_index for value in requests] == [2, 2]
    assert [value[1].segment_name for value in requests] == ["commit", "commit"]
    assert requests[0][0] < requests[1][0]
    assert len(sink.sent) == 4
    boundary_payload = sink.sent[1].commands[0].payload
    replay_payload = sink.sent[2].commands[0].payload
    released_payload = sink.sent[3].commands[0].payload
    assert isinstance(boundary_payload, JointPositionPayload)
    assert isinstance(replay_payload, JointPositionPayload)
    assert isinstance(released_payload, JointPositionPayload)
    assert torch.equal(replay_payload.positions, boundary_payload.positions)
    assert torch.allclose(
        released_payload.positions,
        torch.full((BATCH_SIZE, ROBOT_DOF), TARGET_POSITION),
    )
    assert any(
        event.kind is ExecutionEventKind.PHASE_EFFECT_GATE_SATISFIED
        for event in released.tick.events
    )


def test_blocking_runner_returns_unverified_phase_gate_boundary() -> None:
    runner, _, _, sink, _ = _make_runner(with_phase_gate=True)

    blocked = runner.run_until_blocked()

    assert blocked.status is RunnerStatus.RUNNING
    assert blocked.tick is not None
    assert blocked.tick.pending_phase_effect_gate is not None
    assert blocked.tick.pending_phase_effect_gate.segment_name == "commit"
    assert len(sink.sent) == 2


def test_runner_phase_gate_verifier_exception_performs_safe_stop() -> None:
    runner, clock, _, sink, _ = _make_runner(with_phase_gate=True)
    first = runner.step()
    clock.advance(first.wait_duration)
    boundary = runner.step()
    clock.advance(boundary.wait_duration)

    def verifier(
        context: PlanningContext,
        request: PhaseEffectGateRequest,
    ) -> PhaseEffectGateResult:
        del context, request
        raise RuntimeError("gate evidence unavailable")

    failed = runner.step(phase_effect_gate_verifier=verifier)

    assert failed.status is RunnerStatus.FAILED
    assert [dispatch.operation for dispatch in failed.dispatches] == [
        CommandOperation.CANCEL,
        CommandOperation.HOLD,
    ]
    assert sink.cancel_count == 1
    assert failed.message is not None
    assert "gate evidence unavailable" in failed.message


def test_nominal_refinement_reaches_sink_only_when_due(monkeypatch) -> None:
    runner, _, _, sink, _ = _make_runner()
    monitor = Mock()
    monkeypatch.setattr(
        type(runner.session), "nominal_motion_monitor", property(lambda self: monitor)
    )

    def refine(context, waypoint, frame):
        (command,) = frame.commands
        payload = replace(command.payload, positions=command.payload.positions + 0.125)
        return replace(frame, commands=(replace(command, payload=payload),))

    monitor.refine_command.side_effect = refine
    first = runner.step()
    assert first.command_count == 1
    assert runner.step().is_waiting
    monitor.refine_command.assert_called_once()
    _, waypoint, original = monitor.refine_command.call_args.args
    assert waypoint == 0
    torch.testing.assert_close(
        sink.sent[0].commands[0].payload.positions,
        original.commands[0].payload.positions + 0.125,
    )


def test_nominal_refinement_cannot_extend_command_duration(monkeypatch) -> None:
    runner, _, _, sink, _ = _make_runner()
    monitor = Mock()
    monkeypatch.setattr(
        type(runner.session), "nominal_motion_monitor", property(lambda self: monitor)
    )
    monitor.refine_command.side_effect = lambda context, waypoint, frame: replace(
        frame, hold_duration=frame.hold_duration + 1.0
    )

    failed = runner.step()
    assert failed.status is RunnerStatus.FAILED
    assert "ownership or timing" in failed.message
    assert not sink.sent


def test_runner_dispatches_transport_neutral_endpoint_frames() -> None:
    runner, _, _, sink, _ = _make_runner()

    runner.step()

    frame = sink.sent[0]
    assert isinstance(frame, RuntimeCommandFrame)
    assert len(frame.commands) == 1
    endpoint_command = frame.commands[0]
    assert isinstance(endpoint_command.target, JointPositionTarget)
    assert endpoint_command.target.transport_id == "robot.joint_position"
    assert endpoint_command.target.target_id == "arm"
    assert endpoint_command.target.joint_ids == (0, 1)
    assert isinstance(endpoint_command.payload, JointPositionPayload)
    assert endpoint_command.payload.transport_id == endpoint_command.target.transport_id


def test_session_active_commands_return_an_owned_endpoint_snapshot() -> None:
    runner, _, _, _, _ = _make_runner()

    commands = runner.session.active_commands
    payload = commands.frames[0].commands[0].payload
    assert isinstance(payload, JointPositionPayload)
    payload.positions.fill_(-1.0)

    current_payload = runner.session.active_commands.frames[0].commands[0].payload
    assert isinstance(current_payload, JointPositionPayload)
    assert torch.all(current_payload.positions >= 0.0)


def test_session_effect_inspection_owns_data_without_copying_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, _, _, _, _ = _make_runner(with_effect=True)
    session = runner.session
    assert session._plan is not None
    session._plan = replace(
        session._plan, effect_candidates=session._plan.expected_effects
    )
    copy_plan = Mock(side_effect=AssertionError("Full trajectory copied"))
    monkeypatch.setattr(type(session._plan), "snapshot", copy_plan)
    effects = session.active_expected_effects
    candidates = session.active_effect_candidates
    effects.held_object_updates["arm"].object_to_eef.fill_(-1.0)
    candidates.held_object_updates["arm"].grasp_xpos.fill_(-1.0)
    assert torch.all(
        session.active_expected_effects.held_object_updates["arm"].object_to_eef >= 0
    )
    assert torch.all(
        session.active_effect_candidates.held_object_updates["arm"].grasp_xpos >= 0
    )
    copy_plan.assert_not_called()
    session._plan = replace(session._plan, expected_effects=StateDelta())
    assert not session.active_expected_effects.held_object_updates
    assert effects.held_object_updates["arm"] is not None


def test_runner_rejects_mismatched_active_batch_intervals_before_dispatch() -> None:
    runner, _, _, sink, _ = _make_runner(
        batch_size=2,
        timing_fault="first_mismatch",
    )

    failed = runner.step()

    assert failed.status is RunnerStatus.FAILED
    assert sink.sent == []
    assert [item.operation for item in failed.dispatches] == [
        CommandOperation.CANCEL,
        CommandOperation.HOLD,
    ]


@pytest.mark.parametrize("timing_fault", ["later_mismatch", "later_short"])
def test_runner_safely_stops_after_later_interval_validation_failure(
    timing_fault: str,
) -> None:
    runner, clock, _, sink, _ = _make_runner(
        batch_size=2,
        timing_fault=timing_fault,
    )

    first = runner.step()
    clock.advance(FIRST_INTERVAL)
    failed = runner.step()
    repeated = runner.step()

    assert first.status is RunnerStatus.RUNNING
    assert failed.status is RunnerStatus.FAILED
    assert failed.command_count == 1
    assert len(sink.sent) == 1
    assert [item.operation for item in failed.dispatches] == [
        CommandOperation.CANCEL,
        CommandOperation.HOLD,
    ]
    assert sink.cancel_count == 1
    assert [target.target_id for target in sink.cancelled[0]] == ["arm"]
    assert [target.target_id for target in sink.held[0][0]] == ["arm"]
    assert repeated.status is RunnerStatus.FAILED
    assert repeated.dispatches == ()
    assert len(sink.sent) == 1


def test_runner_completes_and_holds_after_last_command_settles() -> None:
    runner, clock, _, sink, _ = _make_runner()

    runner.step()
    clock.advance(FIRST_INTERVAL)
    runner.step()
    clock.advance(SECOND_INTERVAL)
    runner.step()
    clock.advance(SECOND_INTERVAL)
    completed = runner.step()

    assert completed.status is RunnerStatus.COMPLETED
    assert completed.command_count == 3
    assert [item.operation for item in completed.dispatches] == [CommandOperation.HOLD]
    assert len(sink.held) == 1
    held_targets, hold_context = sink.held[0]
    assert [(target.transport_id, target.target_id) for target in held_targets] == [
        ("robot.joint_position", "arm")
    ]
    assert torch.equal(hold_context.robot.qpos, sink.provider.qpos)


@pytest.mark.parametrize(
    "status",
    [CommandAckStatus.REJECTED, CommandAckStatus.TIMED_OUT],
)
def test_runner_safely_stops_when_command_is_not_accepted(
    status: CommandAckStatus,
) -> None:
    runner, _, _, sink, _ = _make_runner()
    sink.send_statuses.append(status)

    failed = runner.step()

    assert failed.status is RunnerStatus.FAILED
    assert [item.operation for item in failed.dispatches] == [
        CommandOperation.SEND,
        CommandOperation.CANCEL,
        CommandOperation.HOLD,
    ]
    assert sink.cancel_count == 1
    assert [target.target_id for target in sink.cancelled[0]] == ["arm"]
    assert [target.target_id for target in sink.held[0][0]] == ["arm"]
    assert failed.message is not None and status.value in failed.message


def test_runner_cancel_performs_cancel_then_hold() -> None:
    runner, _, _, sink, _ = _make_runner()

    cancelled = runner.cancel("operator stop")
    repeated = runner.step()

    assert cancelled.status is RunnerStatus.CANCELLED
    assert [item.operation for item in cancelled.dispatches] == [
        CommandOperation.CANCEL,
        CommandOperation.HOLD,
    ]
    assert cancelled.message == "operator stop"
    assert repeated.status is RunnerStatus.CANCELLED
    assert repeated.dispatches == ()
    assert sink.cancel_count == 1
    assert sink.cancelled == [()]
    assert sink.held[0][0] == ()


def test_runner_replans_from_observation_after_tracking_error() -> None:
    runner, clock, _, sink, action = _make_runner()
    sink.follow_commands.extend([True, False, True])

    runner.step()
    clock.advance(FIRST_INTERVAL)
    runner.step()
    clock.advance(SECOND_INTERVAL)
    recovered = runner.step()

    assert action.plan_count == 2
    assert recovered.tick is not None
    event_kinds = {event.kind for event in recovered.tick.events}
    assert ExecutionEventKind.TRACKING_DIVERGED in event_kinds
    assert ExecutionEventKind.REPLANNED in event_kinds
    assert recovered.status is RunnerStatus.RUNNING


@pytest.mark.parametrize("failure_kind", ["provider", "evaluator"])
def test_runner_fails_closed_when_required_tracking_runtime_raises(
    failure_kind: str,
) -> None:
    builtins = TrackingRuntime.with_builtins()
    if failure_kind == "provider":
        tracking_runtime = TrackingRuntime(
            TrackingFeedbackProviderRegistry((RaisingFeedbackProvider(),)),
            builtins.projectors,
            builtins.evaluators,
        )
    else:
        tracking_runtime = TrackingRuntime(
            builtins.providers,
            builtins.projectors,
            TrackingEvaluatorRegistry((RaisingJointTrackingEvaluator(),)),
        )
    runner, clock, _, sink, action = _make_runner(tracking_runtime=tracking_runtime)

    runner.step()
    clock.advance(FIRST_INTERVAL)
    failed = runner.step()

    assert failed.status is RunnerStatus.FAILED
    assert failed.tick is not None
    event_kinds = {event.kind for event in failed.tick.events}
    assert ExecutionEventKind.TRACKING_FEEDBACK_FAILED in event_kinds
    assert ExecutionEventKind.REPLANNED not in event_kinds
    assert action.plan_count == 1
    assert sink.cancel_count == 1


def test_runner_deactivates_only_rows_with_invalid_required_feedback() -> None:
    builtins = TrackingRuntime.with_builtins()
    tracking_runtime = TrackingRuntime(
        TrackingFeedbackProviderRegistry((MaskedFeedbackProvider((True, False)),)),
        builtins.projectors,
        builtins.evaluators,
    )
    runner, clock, _, _, _ = _make_runner(
        batch_size=2,
        tracking_runtime=tracking_runtime,
    )

    runner.step()
    clock.advance(2.0 * FIRST_INTERVAL)
    partial = runner.step()

    assert partial.status is RunnerStatus.RUNNING
    assert partial.tick is not None
    assert partial.tick.command is not None
    assert partial.tick.command.active_mask.tolist() == [True, False]
    feedback_failure = next(
        event
        for event in partial.tick.events
        if event.kind is ExecutionEventKind.TRACKING_FEEDBACK_FAILED
    )
    assert feedback_failure.env_mask.tolist() == [False, True]


def test_runner_maintains_final_target_while_terminal_acceptance_is_pending() -> None:
    runner, clock, _, sink, action = _make_runner()
    sink.follow_commands.extend([True, True, False])

    runner.step()
    clock.advance(FIRST_INTERVAL)
    runner.step()
    clock.advance(SECOND_INTERVAL)
    runner.step()
    final_command = sink.sent[-1]

    clock.advance(SECOND_INTERVAL)
    settling = runner.step()

    assert action.plan_count == 1
    assert settling.status is RunnerStatus.RUNNING
    assert settling.tick is not None
    assert settling.tick.command is not None
    assert len(sink.sent) == 4
    assert sink.sent[-1] is settling.tick.command
    assert torch.equal(sink.sent[-1].active_mask, final_command.active_mask)
    final_payload = final_command.commands[0].payload
    settling_payload = sink.sent[-1].commands[0].payload
    assert isinstance(final_payload, JointPositionPayload)
    assert isinstance(settling_payload, JointPositionPayload)
    assert torch.equal(settling_payload.positions, final_payload.positions)
    event_kinds = {event.kind for event in settling.tick.events}
    assert ExecutionEventKind.TERMINAL_ACCEPTANCE_PENDING in event_kinds
    assert ExecutionEventKind.REPLANNED not in event_kinds


def test_terminal_settle_reemits_final_target_only_for_pending_rows() -> None:
    runner, clock, provider, sink, action = _make_runner(batch_size=2)

    runner.step()
    clock.advance(2.0 * FIRST_INTERVAL)
    runner.step()
    clock.advance(2.0 * SECOND_INTERVAL)
    runner.step()
    provider.qpos[1].zero_()

    clock.advance(2.0 * SECOND_INTERVAL)
    settling = runner.step()

    assert action.plan_count == 1
    assert settling.status is RunnerStatus.RUNNING
    assert settling.tick is not None
    assert settling.tick.command is not None
    assert settling.tick.command.active_mask.tolist() == [False, True]
    pending = next(
        event
        for event in settling.tick.events
        if event.kind is ExecutionEventKind.TERMINAL_ACCEPTANCE_PENDING
    )
    assert pending.env_mask.tolist() == [False, True]
    assert not any(
        event.kind is ExecutionEventKind.REPLANNED for event in settling.tick.events
    )


def test_runner_revision_waits_for_deadline_and_plans_from_fresh_observation() -> None:
    runner, clock, provider, sink, action = _make_runner()
    first = runner.step()
    assert first.wait_duration == pytest.approx(FIRST_INTERVAL)

    revised_pose = torch.eye(4)
    revised_pose[0, 3] = 2.0 * TARGET_POSITION
    revised = SkillInvocation(
        skill_id="timed",
        goal=EndEffectorPoseGoal(revised_pose),
        binding=_timed_action_binding(action),
        motion_policy=MotionPolicy(sample_count=3),
        recovery_policy=RecoveryPolicy(
            max_replans=2,
            skill_timeout=10.0,
        ),
        revision=1,
    )

    runner.revise_current(revised)
    provider.qpos.fill_(0.4)
    waiting = runner.step()

    assert waiting.is_waiting is True
    assert action.plan_count == 1
    assert sink.send_times == [0.0]

    clock.advance(FIRST_INTERVAL)
    result = runner.step()

    assert action.plan_count == 2
    assert result.command_count == 2
    assert sink.send_times == pytest.approx([0.0, FIRST_INTERVAL])
    assert result.tick is not None
    revised_payload = result.tick.command.commands[0].payload
    assert isinstance(revised_payload, JointPositionPayload)
    assert torch.allclose(revised_payload.positions, torch.full((1, 2), 0.4))
    assert any(
        event.kind is ExecutionEventKind.INVOCATION_REVISED
        and event.invocation_revision == 1
        for event in result.tick.events
    )


def test_runner_revision_rejects_pending_effect_verification() -> None:
    runner, _, _, _, action = _make_runner(with_effect=True)
    blocked = runner.run_until_blocked()
    assert blocked.tick is not None
    assert blocked.tick.pending_effect is not None
    assert runner.effect_verification_pending is True

    revised_pose = torch.eye(4)
    revised_pose[0, 3] = 2.0 * TARGET_POSITION
    revised = SkillInvocation(
        skill_id="timed",
        goal=EndEffectorPoseGoal(revised_pose),
        binding=_timed_action_binding(action),
        motion_policy=MotionPolicy(sample_count=3),
        recovery_policy=RecoveryPolicy(
            max_replans=2,
            skill_timeout=10.0,
        ),
        revision=1,
    )

    with pytest.raises(RuntimeError, match="physical-effect resolution"):
        runner.revise_current(revised)

    assert runner.effect_verification_pending is True
    completed = runner.run_until_blocked(
        effect_verifier=_successful_effect_result,
    )
    assert completed.status is RunnerStatus.COMPLETED


def test_runner_fails_safely_when_observation_provider_raises() -> None:
    runner, _, provider, sink, _ = _make_runner()
    provider.fail = True

    failed = runner.step()

    assert failed.status is RunnerStatus.FAILED
    assert [item.operation for item in failed.dispatches] == [
        CommandOperation.CANCEL,
        CommandOperation.HOLD,
    ]
    assert len(sink.held) == 1
    assert sink.cancel_count == 1
    assert sink.cancelled == [()]
    assert sink.held[0][0] == ()
    assert failed.message is not None and "observation unavailable" in failed.message


def test_blocking_runner_uses_clock_and_completes() -> None:
    runner, clock, _, _, _ = _make_runner()

    completed = runner.run_until_blocked()

    assert completed.status is RunnerStatus.COMPLETED
    assert completed.command_count == 3
    assert clock.sleeps == pytest.approx(
        [FIRST_INTERVAL, SECOND_INTERVAL, SECOND_INTERVAL]
    )


def test_blocking_runner_safely_stops_when_the_clock_fails() -> None:
    runner, clock, _, sink, _ = _make_runner()

    def fail_sleep(duration: float) -> None:
        raise RuntimeError("clock backend unavailable")

    clock.sleep = fail_sleep

    failed = runner.run_until_blocked()

    assert failed.status is RunnerStatus.FAILED
    assert [item.operation for item in failed.dispatches[-2:]] == [
        CommandOperation.CANCEL,
        CommandOperation.HOLD,
    ]
    assert sink.cancel_count == 1
    assert failed.message is not None and "clock backend unavailable" in failed.message


def test_blocking_runner_verifies_effect_before_committing_task_state() -> None:
    runner, _, _, _, _ = _make_runner(with_effect=True)

    completed = runner.run_until_blocked(
        effect_verifier=_successful_effect_result,
    )

    assert completed.status is RunnerStatus.COMPLETED
    assert completed.tick is not None
    assert completed.tick.task_state.get_held_object("arm") is not None


def test_blocking_runner_aligns_passive_polling_to_clock_quantum() -> None:
    clock = QuantizedFakeClock(0.01)
    runner, _, _, _, _ = _make_runner(
        with_effect=True,
        clock=clock,
        minimum_cycle_time=0.001,
    )

    completed = runner.run_until_blocked(
        effect_verifier=_successful_effect_result,
    )

    assert completed.status is RunnerStatus.COMPLETED
    assert any(
        math.isclose(duration, 0.01, rel_tol=1.0e-6, abs_tol=1.0e-9)
        for duration in clock.sleeps
    )
    assert all(
        math.isclose(
            duration / clock.sleep_quantum,
            round(duration / clock.sleep_quantum),
            rel_tol=1.0e-6,
            abs_tol=1.0e-9,
        )
        for duration in clock.sleeps
    )


def test_blocking_runner_resumes_a_stored_effect_verification_boundary() -> None:
    runner, _, _, _, _ = _make_runner(with_effect=True)

    blocked = runner.run_until_blocked()

    assert blocked.status is RunnerStatus.RUNNING
    assert blocked.tick is not None
    assert blocked.tick.pending_effect is not None
    assert runner.effect_verification_pending is True

    completed = runner.run_until_blocked(
        effect_verifier=_successful_effect_result,
    )

    assert runner.effect_verification_pending is False
    assert completed.status is RunnerStatus.COMPLETED
    assert completed.tick is not None
    assert completed.tick.task_state.get_held_object("arm") is not None


@pytest.mark.parametrize("resume_boundary", [False, True])
def test_runner_collects_evidence_for_an_effect_aware_verifier(
    resume_boundary: bool,
) -> None:
    evidence_provider = FakePhysicalEvidenceProvider()
    runner, _, _, _, _ = _make_runner(
        with_effect=True,
        physical_evidence_provider=evidence_provider,
    )

    if resume_boundary:
        blocked = runner.run_until_blocked()
        assert blocked.status is RunnerStatus.RUNNING
        assert blocked.evidence is not None
        assert blocked.evidence.get("arm_qpos").values.shape == (1, 1)
        assert evidence_provider.requests

    seen: list[PhysicalEvidenceFrame] = []

    def verify(
        context: PlanningContext,
        frame: PhysicalEvidenceFrame,
        request: EffectVerificationRequest,
    ) -> EffectVerificationResult:
        assert frame.batch_size == context.batch_size
        assert (
            frame.observation_revision
            == evidence_provider.requests[-1].observation_revision
        )
        seen.append(frame.snapshot())
        return _successful_effect_result(context, request)

    completed = runner.run_until_blocked(physical_effect_verifier=verify)

    assert completed.status is RunnerStatus.COMPLETED
    assert seen
    assert seen[0].get("arm_qpos").evidence_id == "arm_qpos"


@pytest.mark.parametrize(
    ("mismatch", "message"),
    [
        ("timestamp", "timestamp"),
        ("observation_revision", "observation_revision"),
        ("env_ids", "env_ids"),
    ],
)
def test_runner_rejects_evidence_from_a_different_observation(
    mismatch: str,
    message: str,
) -> None:
    evidence_provider = MismatchedPhysicalEvidenceProvider(mismatch)
    runner, _, _, sink, _ = _make_runner(
        with_effect=True,
        batch_size=2,
        physical_evidence_provider=evidence_provider,
    )
    verifier = Mock()

    failed = runner.run_until_blocked(physical_effect_verifier=verifier)

    assert failed.status is RunnerStatus.FAILED
    assert failed.message is not None and message in failed.message
    assert verifier.call_count == 0
    assert [dispatch.operation for dispatch in failed.dispatches] == [
        CommandOperation.CANCEL,
        CommandOperation.HOLD,
    ]
    assert sink.cancel_count == 1


def test_blocking_runner_polls_an_evidence_aware_phase_gate_until_ready() -> None:
    runner, _, _, _, _ = _make_runner(
        with_phase_gate=True,
        physical_evidence_provider=FakePhysicalEvidenceProvider(),
    )
    seen: list[PhysicalEvidenceFrame] = []

    def verify(
        context: PlanningContext,
        frame: PhysicalEvidenceFrame,
        request: PhaseEffectGateRequest,
    ) -> PhaseEffectGateResult:
        assert frame.timestamp == context.robot.timestamp
        seen.append(frame.snapshot())
        return _phase_gate_result(
            request, success=len(seen) == 2, batch_size=context.batch_size
        )

    completed = runner.run_until_blocked(physical_phase_effect_gate_verifier=verify)

    assert completed.status is RunnerStatus.COMPLETED
    assert len(seen) == 2
    assert seen[0].observation_revision < seen[1].observation_revision


def test_blocking_runner_checks_physical_hold_evidence_before_each_command() -> None:
    runner, _, _, sink, _ = _make_runner(
        physical_evidence_provider=FakePhysicalEvidenceProvider(),
    )
    seen: list[tuple[int, PhysicalEvidenceFrame]] = []

    def verify(
        context: PlanningContext,
        frame: PhysicalEvidenceFrame,
        request: HeldObjectGuardRequest,
    ) -> None:
        assert frame.timestamp == context.robot.timestamp
        seen.append((len(sink.sent), frame.snapshot()))

    completed = runner.run_until_blocked(physical_held_object_guard_verifier=verify)

    assert completed.status is RunnerStatus.COMPLETED
    assert len(sink.sent) == 3
    # The final feedback cycle may check retention again without sending.
    assert {count for count, _ in seen if count < len(sink.sent)} == set(
        range(len(sink.sent))
    )
    assert [frame.observation_revision for _, frame in seen] == sorted(
        {frame.observation_revision for _, frame in seen}
    )


def test_runner_holds_while_effect_verification_is_pending_by_default() -> None:
    runner, _, _, sink, _ = _make_runner(with_effect=True)

    blocked = runner.run_until_blocked()

    assert blocked.status is RunnerStatus.RUNNING
    assert blocked.tick is not None and blocked.tick.pending_effect is not None
    assert [item.operation for item in blocked.dispatches] == [CommandOperation.HOLD]
    assert len(sink.held) == 1
    assert [target.target_id for target in sink.held[0][0]] == ["arm"]


def test_runner_skips_all_effect_pending_holds_when_disabled() -> None:
    runner, clock, _, sink, _ = _make_runner(
        with_effect=True,
        hold_on_completion=False,
        hold_during_effect_verification=False,
    )

    blocked = runner.run_until_blocked()
    assert blocked.tick is not None and blocked.tick.pending_effect is not None
    assert blocked.dispatches == ()

    polls: list[RunnerStep] = []
    for _ in range(2):
        clock.advance(MINIMUM_CYCLE_TIME)
        polls.append(runner.step(effect_verifier=_unresolved_effect_result))

    assert all(step.status is RunnerStatus.RUNNING for step in polls)
    assert all(
        step.tick is not None and step.tick.pending_effect is not None for step in polls
    )
    assert all(step.dispatches == () for step in polls)
    assert sink.held == []


def test_effect_success_adds_no_hold_when_pending_and_completion_holds_are_disabled() -> (
    None
):
    runner, clock, _, sink, _ = _make_runner(
        with_effect=True,
        hold_on_completion=False,
        hold_during_effect_verification=False,
    )
    blocked = runner.run_until_blocked()
    assert blocked.tick is not None and blocked.tick.pending_effect is not None
    clock.advance(MINIMUM_CYCLE_TIME)

    completed = runner.step(effect_verifier=_successful_effect_result)

    assert completed.status is RunnerStatus.COMPLETED
    assert completed.tick is not None and completed.tick.pending_effect is None
    assert completed.dispatches == ()
    assert sink.held == []


def test_resumed_effect_verifier_uses_a_fresh_observation() -> None:
    runner, clock, _, _, _ = _make_runner(with_effect=True)
    blocked = runner.run_until_blocked()
    assert blocked.context is not None
    blocked_at = blocked.context.robot.timestamp
    clock.advance(0.5)
    resumed_at = clock.now()
    observed_at: list[float] = []

    def record_fresh_context(
        context: PlanningContext,
        request: EffectVerificationRequest,
    ) -> EffectVerificationResult:
        observed_at.append(context.robot.timestamp)
        return _successful_effect_result(context, request)

    completed = runner.run_until_blocked(effect_verifier=record_fresh_context)

    assert completed.status is RunnerStatus.COMPLETED
    assert observed_at and observed_at[0] >= resumed_at
    assert observed_at[0] > blocked_at


def test_due_effect_verifier_consumes_fresh_observation_in_the_same_step() -> None:
    runner, clock, _, _, _ = _make_runner(with_effect=True)
    blocked = runner.run_until_blocked()
    assert blocked.context is not None
    assert blocked.tick is not None and blocked.tick.pending_effect is not None
    blocked_at = blocked.context.robot.timestamp
    clock.advance(MINIMUM_CYCLE_TIME)
    observed_at: list[float] = []

    def verify_fresh_observation(
        context: PlanningContext,
        request: EffectVerificationRequest,
    ) -> EffectVerificationResult:
        observed_at.append(context.robot.timestamp)
        return _successful_effect_result(context, request)

    completed = runner.step(effect_verifier=verify_fresh_observation)

    assert completed.status is RunnerStatus.COMPLETED
    assert completed.tick is not None and completed.tick.pending_effect is None
    assert completed.tick.task_state.get_held_object("arm") is not None
    assert completed.context is not None
    assert observed_at == [completed.context.robot.timestamp]
    assert observed_at[0] > blocked_at


def test_effect_verifier_runs_and_succeeds_at_the_request_deadline() -> None:
    runner, clock, _, _, _ = _make_runner(
        with_effect=True,
        skill_timeout=2.0,
    )
    blocked = runner.run_until_blocked()
    assert blocked.tick is not None and blocked.tick.pending_effect is not None
    request = blocked.tick.pending_effect
    clock.advance(request.deadline - clock.now())
    observed_at: list[float] = []

    def verify_at_deadline(
        context: PlanningContext,
        current_request: EffectVerificationRequest,
    ) -> EffectVerificationResult:
        observed_at.append(context.robot.timestamp)
        return _successful_effect_result(context, current_request)

    completed = runner.step(effect_verifier=verify_at_deadline)

    assert completed.status is RunnerStatus.COMPLETED
    assert observed_at == pytest.approx([request.deadline])


def test_effect_verifier_is_not_called_after_deadline_and_session_retries() -> None:
    runner, clock, _, _, action = _make_runner(
        with_effect=True,
        max_skill_retries=1,
        skill_timeout=2.0,
    )
    blocked = runner.run_until_blocked()
    assert blocked.tick is not None and blocked.tick.pending_effect is not None
    request = blocked.tick.pending_effect
    plan_count = action.plan_count
    clock.advance(request.deadline - clock.now() + MINIMUM_CYCLE_TIME)
    verifier = Mock()

    retry = runner.step(effect_verifier=verifier)

    verifier.assert_not_called()
    assert retry.status is RunnerStatus.RUNNING
    assert retry.tick is not None and retry.tick.command is not None
    assert action.plan_count == plan_count + 1
    assert {
        ExecutionEventKind.EFFECT_VERIFICATION_TIMEOUT,
        ExecutionEventKind.SKILL_RETRY,
        ExecutionEventKind.REPLANNED,
    }.issubset({event.kind for event in retry.tick.events})


def test_effect_result_and_effect_verifier_are_mutually_exclusive() -> None:
    runner, _, _, sink, action = _make_runner(with_effect=True)
    result = _effect_result(
        verification_id=0,
        success_mask=torch.tensor([True]),
        failure_mask=torch.tensor([False]),
    )

    with pytest.raises(ValueError, match="mutually exclusive"):
        runner.step(
            effect_result=result,
            effect_verifier=_successful_effect_result,
        )

    assert action.plan_count == 1
    assert sink.sent == []


def test_explicit_effect_result_cannot_be_combined_with_physical_verifier() -> None:
    runner, _, _, sink, action = _make_runner(with_effect=True)
    result = _effect_result(
        verification_id=0,
        success_mask=torch.tensor([True]),
        failure_mask=torch.tensor([False]),
    )

    with pytest.raises(ValueError, match="effect_result and physical_effect_verifier"):
        runner.step(effect_result=result, physical_effect_verifier=Mock())

    assert action.plan_count == 1
    assert sink.sent == []


def test_explicit_phase_gate_result_cannot_be_combined_with_physical_verifier() -> None:
    runner, _, _, sink, _ = _make_runner(with_phase_gate=True)
    blocked = runner.run_until_blocked()
    assert (
        blocked.tick is not None and blocked.tick.pending_phase_effect_gate is not None
    )
    request = blocked.tick.pending_phase_effect_gate
    result = _phase_gate_result(request, success=True, batch_size=BATCH_SIZE)
    sent_before = list(sink.sent)

    with pytest.raises(
        ValueError,
        match="phase_effect_gate_result and physical_phase_effect_gate_verifier",
    ):
        runner.step(
            phase_effect_gate_result=result,
            physical_phase_effect_gate_verifier=Mock(),
        )

    assert sink.sent == sent_before


@pytest.mark.parametrize(
    "invalid_result",
    [None, True],
    ids=["none", "wrong-type"],
)
def test_effect_verifier_invalid_result_fails_with_cancel_then_hold(
    invalid_result: object | None,
) -> None:
    runner, clock, _, sink, _ = _make_runner(with_effect=True)
    blocked = runner.run_until_blocked()
    assert blocked.tick is not None and blocked.tick.pending_effect is not None
    clock.advance(MINIMUM_CYCLE_TIME)

    def invalid_verifier(
        context: PlanningContext,
        request: EffectVerificationRequest,
    ) -> object | None:
        del context, request
        return invalid_result

    failed = runner.step(effect_verifier=invalid_verifier)

    assert failed.status is RunnerStatus.FAILED
    assert [item.operation for item in failed.dispatches] == [
        CommandOperation.CANCEL,
        CommandOperation.HOLD,
    ]
    assert sink.cancel_count == 1
    assert failed.message is not None
    assert "must return exactly EffectVerificationResult" in failed.message


def test_all_false_effect_updates_keep_polling_the_same_request() -> None:
    runner, clock, _, sink, _ = _make_runner(with_effect=True)
    blocked = runner.run_until_blocked()
    assert blocked.tick is not None and blocked.tick.pending_effect is not None
    initial_request = blocked.tick.pending_effect
    observed_requests: list[tuple[int, int]] = []

    def report_no_progress(
        context: PlanningContext,
        request: EffectVerificationRequest,
    ) -> EffectVerificationResult:
        observed_requests.append((request.verification_id, request.attempt_generation))
        return _effect_result(
            verification_id=request.verification_id,
            success_mask=torch.zeros(context.batch_size, dtype=torch.bool),
            failure_mask=torch.zeros(context.batch_size, dtype=torch.bool),
        )

    clock.advance(MINIMUM_CYCLE_TIME)
    first_poll = runner.step(effect_verifier=report_no_progress)
    clock.advance(MINIMUM_CYCLE_TIME)
    second_poll = runner.step(effect_verifier=report_no_progress)

    assert first_poll.status is RunnerStatus.RUNNING
    assert second_poll.status is RunnerStatus.RUNNING
    assert first_poll.tick is not None and first_poll.tick.pending_effect is not None
    assert second_poll.tick is not None and second_poll.tick.pending_effect is not None
    assert observed_requests == [
        (initial_request.verification_id, initial_request.attempt_generation),
        (initial_request.verification_id, initial_request.attempt_generation),
    ]
    assert sink.cancel_count == 0
    assert second_poll.tick.task_state.get_held_object("arm") is None


def test_partial_effect_verifier_receives_the_committed_task_state() -> None:
    runner, _, _, _, _ = _make_runner(with_effect=True, batch_size=2)
    observations: list[list[bool] | None] = []

    def verify_in_two_updates(
        context: PlanningContext,
        request: EffectVerificationRequest,
    ) -> EffectVerificationResult:
        held = context.task.get_held_object("arm")
        observations.append(
            None if held is None or held.env_mask is None else held.env_mask.tolist()
        )
        if request.env_mask.tolist() == [True, True]:
            return _effect_result(
                verification_id=request.verification_id,
                success_mask=torch.tensor([True, False]),
                failure_mask=torch.tensor([False, False]),
            )
        assert request.env_mask.tolist() == [False, True]
        assert held is not None and held.env_mask is not None
        assert held.env_mask.tolist() == [True, False]
        assert torch.equal(context.task.held_objects["arm"].env_mask, held.env_mask)
        return _effect_result(
            verification_id=request.verification_id,
            success_mask=torch.tensor([False, True]),
            failure_mask=torch.tensor([False, False]),
        )

    completed = runner.run_until_blocked(effect_verifier=verify_in_two_updates)

    assert completed.status is RunnerStatus.COMPLETED
    assert observations == [None, [True, False]]
    assert completed.context is not None and completed.tick is not None
    assert completed.context.task is completed.tick.task_state


def test_runner_effect_timeout_replans_and_invalidates_cached_request() -> None:
    runner, clock, _, _, action = _make_runner(
        with_effect=True,
        max_skill_retries=1,
        skill_timeout=2.0,
    )
    blocked = runner.run_until_blocked()
    assert blocked.tick is not None and blocked.tick.pending_effect is not None
    request = blocked.tick.pending_effect
    plan_count = action.plan_count
    clock.advance(request.deadline - clock.now() + 0.01)

    retry = runner.step()

    assert retry.status is RunnerStatus.RUNNING
    assert retry.tick is not None and retry.tick.command is not None
    assert runner.effect_verification_pending is False
    assert action.plan_count == plan_count + 1
    kinds = {event.kind for event in retry.tick.events}
    assert ExecutionEventKind.EFFECT_VERIFICATION_TIMEOUT in kinds
    assert ExecutionEventKind.SKILL_RETRY in kinds
    assert ExecutionEventKind.REPLANNED in kinds


def test_runner_effect_timeout_exhaustion_cancels_and_holds() -> None:
    runner, clock, _, sink, _ = _make_runner(
        with_effect=True,
        max_skill_retries=0,
        skill_timeout=2.0,
    )
    blocked = runner.run_until_blocked()
    assert blocked.tick is not None and blocked.tick.pending_effect is not None
    request = blocked.tick.pending_effect
    clock.advance(request.deadline - clock.now() + 0.01)

    failed = runner.step()

    assert failed.status is RunnerStatus.FAILED
    assert runner.effect_verification_pending is False
    assert failed.tick is not None and failed.tick.pending_effect is None
    assert failed.tick.task_state.get_held_object("arm") is None
    assert [item.operation for item in failed.dispatches[-2:]] == [
        CommandOperation.CANCEL,
        CommandOperation.HOLD,
    ]
    assert sink.cancel_count == 1


def test_effect_timeout_still_cancels_and_holds_when_pending_holds_are_disabled() -> (
    None
):
    runner, clock, _, sink, _ = _make_runner(
        with_effect=True,
        max_skill_retries=0,
        skill_timeout=2.0,
        hold_on_completion=False,
        hold_during_effect_verification=False,
    )
    blocked = runner.run_until_blocked()
    assert blocked.tick is not None and blocked.tick.pending_effect is not None
    assert sink.held == []
    request = blocked.tick.pending_effect
    clock.advance(request.deadline - clock.now() + MINIMUM_CYCLE_TIME)

    failed = runner.step()

    assert failed.status is RunnerStatus.FAILED
    assert [item.operation for item in failed.dispatches] == [
        CommandOperation.CANCEL,
        CommandOperation.HOLD,
    ]
    assert sink.cancel_count == 1
    assert len(sink.held) == 1
    assert [target.target_id for target in sink.held[0][0]] == ["arm"]


def test_runner_deactivation_refreshes_cached_effect_request() -> None:
    runner, _, _, _, _ = _make_runner(with_effect=True, batch_size=2)
    blocked = runner.run_until_blocked()
    assert blocked.tick is not None and blocked.tick.pending_effect is not None
    old_id = blocked.tick.pending_effect.verification_id
    old_generation = blocked.tick.pending_effect.attempt_generation

    changed = runner.deactivate_rows(
        torch.tensor([False, True]),
        reason="environment terminated",
    )
    refreshed = runner.run_until_blocked()

    assert changed.tolist() == [False, True]
    assert refreshed.tick is not None and refreshed.tick.pending_effect is not None
    assert refreshed.tick.pending_effect.env_mask.tolist() == [True, False]
    assert refreshed.tick.pending_effect.verification_id != old_id
    assert refreshed.tick.pending_effect.attempt_generation == old_generation

    def verify_remaining(
        context: PlanningContext,
        request: EffectVerificationRequest,
    ) -> EffectVerificationResult:
        return _effect_result(
            verification_id=request.verification_id,
            success_mask=torch.tensor([True, False]),
            failure_mask=torch.tensor([False, False]),
        )

    completed = runner.run_until_blocked(effect_verifier=verify_remaining)

    assert completed.status is RunnerStatus.COMPLETED
    assert completed.tick is not None
    assert completed.tick.eligible_mask.tolist() == [True, False]


def test_blocking_runner_fails_safely_for_a_mismatched_effect_result() -> None:
    runner, _, _, sink, _ = _make_runner(with_effect=True)

    def mismatched_effect_result(
        context: PlanningContext,
        request: EffectVerificationRequest,
    ) -> EffectVerificationResult:
        return _effect_result(
            verification_id=request.verification_id + 1,
            success_mask=torch.ones(context.batch_size, dtype=torch.bool),
            failure_mask=torch.zeros(context.batch_size, dtype=torch.bool),
        )

    failed = runner.run_until_blocked(effect_verifier=mismatched_effect_result)

    assert failed.status is RunnerStatus.FAILED
    assert [item.operation for item in failed.dispatches[-2:]] == [
        CommandOperation.CANCEL,
        CommandOperation.HOLD,
    ]
    assert sink.cancel_count == 1
    assert failed.message is not None
    assert "verification_id does not match" in failed.message


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_plan_lifecycle_is_before_dispatch_and_cleanup_follows_safe_stop(cleanup_fails):
    attempts, aborts, sinks = [], [], []

    class Lifecycle:
        def on_plan_installed(self, attempt):
            attempts.append(attempt)
            attempt.plan.joint_trajectory.positions.fill_(99)

        def on_execution_aborted(self, reason):
            assert sinks[0].cancel_count == 1 and len(sinks[0].held) == 1
            aborts.append(reason)
            if cleanup_fails:
                raise RuntimeError("owned resource close failed")

    runner, _, _, sink, _ = _make_runner(plan_lifecycle=Lifecycle())
    sinks.append(sink)
    assert len(attempts) == 1 and not sink.sent
    assert not torch.any(runner.session.active_plan.joint_trajectory.positions == 99)
    stopped = runner.cancel("operator stop")
    assert stopped.status is (
        RunnerStatus.FAILED if cleanup_fails else RunnerStatus.CANCELLED
    )
    assert [item.operation for item in stopped.dispatches] == [
        CommandOperation.CANCEL,
        CommandOperation.HOLD,
    ]
    assert aborts == ["operator stop"]
    assert runner.session.status.value == "failed"
    assert runner.session.tick(runner.session.latest_context).command is None
    if cleanup_fails:
        assert "owned resource close failed" in stopped.message
    runner.cancel("again")
    assert len(aborts) == 1


def test_initial_plan_lifecycle_exception_invalidates_owner_before_any_dispatch():
    aborts = []

    class Lifecycle:
        def on_plan_installed(self, attempt):
            raise ValueError("adoption rejected")

        def on_execution_aborted(self, reason):
            aborts.append(reason)

    with pytest.raises(ValueError, match="adoption rejected"):
        _make_runner(plan_lifecycle=Lifecycle())
    assert aborts == ["adoption rejected"]


def test_rejected_manual_revision_cannot_resume_dispatch_before_safe_stop():
    attempts, aborts, sinks = [], [], []

    class Lifecycle:
        def on_plan_installed(self, attempt):
            attempts.append(attempt)
            if len(attempts) > 1:
                raise ValueError("replacement adoption rejected")

        def on_execution_aborted(self, reason):
            assert sinks[0].cancel_count == 1 and len(sinks[0].held) == 1
            aborts.append(reason)

    runner, _, provider, sink, action = _make_runner(plan_lifecycle=Lifecycle())
    sinks.append(sink)
    pose = torch.eye(4)
    pose[0, 3] = 2 * TARGET_POSITION
    revision = SkillInvocation(
        skill_id="timed",
        goal=EndEffectorPoseGoal(pose),
        binding=_timed_action_binding(action),
        motion_policy=MotionPolicy(sample_count=3),
        recovery_policy=RecoveryPolicy(max_replans=2, skill_timeout=10.0),
        revision=1,
    )
    session = runner.session
    context = provider.observe(session.task_state)
    with pytest.raises(ValueError, match="replacement adoption rejected"):
        session.revise_current(revision, context=context)
    assert not sink.sent and aborts == []
    with pytest.raises(RuntimeError, match="rejected plan installation"):
        session.tick(context)
    with pytest.raises(RuntimeError, match="rejected plan installation"):
        session.revise_current(replace(revision, revision=2), context=context)

    failed = runner.step()
    assert failed.status is RunnerStatus.FAILED and not sink.sent
    assert [item.operation for item in failed.dispatches] == [
        CommandOperation.CANCEL,
        CommandOperation.HOLD,
    ]
    assert len(attempts) == 2 and len(aborts) == 1
    assert session.tick(context).command is None
    runner.cancel("already stopped")
    assert len(aborts) == 1


def test_failed_plan_still_reaches_logical_lifecycle_without_successful_adoption(
    monkeypatch,
):
    attempts, aborts = [], []

    class Lifecycle:
        def on_plan_installed(self, attempt):
            attempts.append(attempt)

        def on_execution_aborted(self, reason):
            aborts.append(reason)

    def failed(self, request, context):
        return self.failed_plan(
            request, context, message="frozen failed candidate", retryable=False
        )

    monkeypatch.setattr(TimedAction, "_plan", failed)
    runner, _, _, sink, _ = _make_runner(plan_lifecycle=Lifecycle())
    assert len(attempts) == 1 and not attempts[0].planned_mask.any()
    assert not attempts[0].plan.plan_success.any()
    result = runner.step()
    assert result.status is RunnerStatus.FAILED and not sink.sent
    assert len(aborts) == 1


def test_replanned_lifecycle_exception_stops_before_new_commands():
    attempts, aborts = [], []

    class Lifecycle:
        def on_plan_installed(self, attempt):
            attempts.append(attempt)
            if len(attempts) > 1:
                raise ValueError("replacement adoption rejected")

        def on_execution_aborted(self, reason):
            aborts.append(reason)

    runner, clock, _, sink, _ = _make_runner(plan_lifecycle=Lifecycle())
    sink.follow_commands.extend([True, False, True])
    runner.step()
    clock.advance(FIRST_INTERVAL)
    runner.step()
    sent_before = len(sink.sent)
    clock.advance(SECOND_INTERVAL)
    failed = runner.step()
    assert (
        len(attempts) == 2 and attempts[-1].event_kind is ExecutionEventKind.REPLANNED
    )
    assert failed.status is RunnerStatus.FAILED
    assert len(sink.sent) == sent_before and sink.cancel_count == 1
    assert [item.operation for item in failed.dispatches] == [
        CommandOperation.CANCEL,
        CommandOperation.HOLD,
    ]
    assert len(aborts) == 1 and "replacement adoption rejected" in aborts[0]
