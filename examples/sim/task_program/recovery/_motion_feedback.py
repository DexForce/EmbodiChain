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

"""Exercise measured motion recovery and row-local parallel cancellation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from importlib.metadata import version
from importlib.resources import files
import json
import os
from pathlib import Path
from typing import Any

import torch

from embodichain.extensions.robots import FrankaPandaCfg
from embodichain.lab.gym.envs.task_program.bridge import (
    BufferedGymCommandSink,
    EnvironmentStepClock,
    GymPlanningObservationProvider,
    RuntimeCommandFrameEncoder,
    TaskProgramDemoBridge,
)
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.atomic_skills import (
    AtomicSkillEngine,
    CommandAcknowledgement,
    ExecutionRunnerCfg,
    MotionPolicy,
    MoveEndEffectorOptions,
    PlanningContext,
    RecoveryPolicy,
    RobotObservation,
    RuntimeEndpointTarget,
    SceneSnapshot,
    TaskState,
)
from embodichain.lab.sim.atomic_skills.tracking import (
    EndpointTrackingFeedbackAddress,
    PlanningContextTrackingFeedbackProvider,
    TrackingFeedbackBatch,
    TrackingFeedbackProviderRegistry,
    TrackingFeedbackSourceRef,
    TrackingPolicy,
    TrackingRuntime,
)
from embodichain.lab.sim.cfg import NewtonPhysicsCfg, RenderCfg
from embodichain.lab.sim.motion.motion_generator import MotionGenerator
from embodichain.lab.sim.objects import Robot
from embodichain.lab.task_program.compiler.program import TaskProgramCompiler
from embodichain.lab.task_program.integrations.simulation.parallel_safety import (
    CuroboParallelSafetyValidatorFactory,
)
from embodichain.lab.task_program.language.decoder import decode_task_program
from embodichain.lab.task_program.runtime.executor import SemanticCallExecutor
from embodichain.lab.task_program.semantics import (
    EffectAssurance,
    EffectEvidenceCollector,
    EffectEvidenceProviderRegistry,
    SceneRegistry,
    SkillPolicyPreset,
)
from embodichain.lab.visualization.cli import (
    add_viser_args_to_parser,
    visualization_cfg_from_args,
)
from embodichain.utils import set_seed
from embodichain.utils.utility import load_config
from examples.sim.atomic_skill.support import create_toppra_motion_generator
from ._dynamic_obstacle import _CALL_ID, _compiler

__all__ = ["main"]

_SEED = 7
_PHYSICS_DT = 0.01
_CONTROL_STEPS = 4
_CONTROL_DT = _CONTROL_STEPS * _PHYSICS_DT
_FAULT_COMMAND = 14
_TRACKING_THRESHOLD = 0.05
_FAULT_OFFSET = 0.26
_MOTION_FAULTS = ("replan", "no-replan", "persistent")
_PARALLEL_MODES = ("parallel", "parallel-baseline")


class _FeedbackDrop(PlanningContextTrackingFeedbackProvider):
    """Mark one acquired endpoint sample unavailable while preserving measured qpos."""

    def __init__(self, joint_id: int) -> None:
        self.joint_id = joint_id
        self.start_time: float | None = None
        self.unavailable_times: list[float] = []

    def observe(
        self, source: TrackingFeedbackSourceRef, context: PlanningContext
    ) -> TrackingFeedbackBatch:
        sample = super().observe(source, context)
        address = source.address
        if (
            self.start_time is None
            or not self.start_time - 1.0e-7 <= sample.timestamp < self.start_time + 0.12
            or not isinstance(address, EndpointTrackingFeedbackAddress)
            or self.joint_id not in address.target.joint_ids
        ):
            return sample
        valid = sample.valid_mask.clone()
        valid[0] = False
        self.unavailable_times.append(sample.timestamp)
        return replace(sample, valid_mask=valid)


class _RecordingSink(BufferedGymCommandSink):
    """Record the acknowledged cancellation and hold at the actual command port."""

    def __init__(
        self, encoder: RuntimeCommandFrameEncoder, clock: EnvironmentStepClock
    ) -> None:
        super().__init__(encoder, clock)
        self.safe_stops: list[dict[str, Any]] = []

    def cancel(
        self, targets: tuple[RuntimeEndpointTarget, ...], *, timeout: float
    ) -> CommandAcknowledgement:
        result = super().cancel(targets, timeout=timeout)
        self.safe_stops.append(
            {
                "operation": "cancel",
                "time_s": self.clock.now(),
                "accepted": result.accepted,
            }
        )
        return result

    def hold(
        self,
        targets: tuple[RuntimeEndpointTarget, ...],
        context: PlanningContext,
        *,
        timeout: float,
    ) -> CommandAcknowledgement:
        result = super().hold(targets, context, timeout=timeout)
        self.safe_stops.append(
            {
                "operation": "hold",
                "time_s": self.clock.now(),
                "accepted": result.accepted,
            }
        )
        return result


def _pose(robot: Robot, part: str) -> torch.Tensor:
    return robot.compute_fk(name=part, qpos=robot.get_qpos(part), to_matrix=True)


def _move(pose: torch.Tensor, resource: str) -> dict[str, Any]:
    return {
        "kind": "invoke",
        "call": {
            "kind": "registered",
            "call_id": _CALL_ID,
            "resources": {"primary": resource},
            "arguments": {"target_pose": pose[0].reshape(-1).cpu().tolist()},
        },
    }


def _dual_robot_and_planner(sim: SimulationManager) -> tuple[Robot, MotionGenerator]:
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.sim.motion.motion_generator import MotionGenCfg
    from embodichain.lab.sim.motion.planners.curobo.curobo_planner import (
        CuroboAutoGenCfg,
        CuroboPlannerCfg,
        CuroboWorldCfg,
    )

    deployment = Path(
        str(
            files("embodichain.extensions.tasks.configs").joinpath(
                "tasks/manipulation/hand_over/task.dual_ur5_robotiq_arg2f_140.yaml"
            )
        )
    )
    config = load_config(deployment)
    del config["task_program"]
    config.update(headless=True, enable_sensor=False, device="cuda:0")
    cfg = config_to_cfg(config, source_path=deployment, _register_env=False)
    robot = sim.add_robot(cfg.robot)
    sim.update(step=10)
    motion = MotionGenerator(
        MotionGenCfg(
            planner_cfg=CuroboPlannerCfg(
                robot_uid=robot.uid,
                auto_gen=CuroboAutoGenCfg(
                    sphere_density=0.3, collision_sphere_buffer=0.0
                ),
                world=CuroboWorldCfg(multi_env=False),
                warmup_iterations=0,
                use_cuda_graph=False,
            )
        )
    )
    return robot, motion


def _execute(
    sim: SimulationManager,
    robot: Robot,
    motion: MotionGenerator,
    mode: str,
    output: Path,
) -> dict[str, Any]:
    parallel = mode in _PARALLEL_MODES
    parts = {"left": "left_arm", "right": "right_arm"} if parallel else {"arm": "arm"}
    primary = next(iter(parts))
    joint_ids = robot.get_joint_ids(parts[primary])
    joint_id = joint_ids[0]
    dropout = _FeedbackDrop(joint_id)
    tracking = TrackingRuntime.with_builtins()
    engine = AtomicSkillEngine(
        motion,
        tracking_runtime=TrackingRuntime(
            TrackingFeedbackProviderRegistry([dropout]),
            tracking.projectors,
            tracking.evaluators,
        ),
    )
    max_replans = int(mode in ("replan", "persistent"))
    runner_cfg = ExecutionRunnerCfg(
        minimum_cycle_time=_CONTROL_DT, hold_on_completion=parallel
    )
    preset = SkillPolicyPreset(
        "measured_motion",
        effect_assurance=EffectAssurance.PROJECTED,
        skill_option_templates={_CALL_ID: MoveEndEffectorOptions()},
        motion_policy=MotionPolicy(
            strategy="ik_interp",
            ik_seed_mode="sequential",
            sample_count=80,
            velocity_limit=0.35,
            velocity_targets="zero",
        ),
        tracking_policy=TrackingPolicy.joint_position(
            in_flight_max_abs_error=_TRACKING_THRESHOLD,
            consecutive_violations=3,
            terminal_max_abs_error=0.025,
            terminal_settle_timeout=1.4,
        ),
        recovery_policy=RecoveryPolicy(max_replans=max_replans, max_skill_retries=0),
        runner_cfg=runner_cfg,
    )
    registry = SceneRegistry()
    compiler = _compiler(registry, engine, preset=preset, control_parts=parts)
    targets = {name: _pose(robot, part).clone() for name, part in parts.items()}
    for name, target in targets.items():
        offset = [0.0, 0.0, 0.14] if parallel else [0.12, 0.22, 0.10]
        target[:, :3, 3] += target.new_tensor(offset)
    motions = [_move(target, name) for name, target in targets.items()]
    first = (
        {
            "kind": "parallel",
            "branches": motions,
            "barrier": {"kind": "barrier", "name": "both_arms", "timeout_steps": 900},
        }
        if parallel
        else motions[0]
    )
    suffix_pose = targets[primary].clone()
    suffix_pose[..., 2, 3] -= 0.08
    suffix = _move(suffix_pose, primary)
    if mode == "feedback-loss":
        first = {"kind": "sequence", "items": [first, suffix]}
    segments_data = [{"kind": "segment", "name": "motion", "steps": first}]
    if parallel:
        segments_data.append({"kind": "segment", "name": "next_move", "steps": suffix})
    program_data = {
        "program_id": "motion_feedback",
        "targets": {},
        "integration": {
            "robot_profile": "example_cartesian_recovery",
            "scene_registry": "empty_workcell",
            "runtime_preset": preset.preset_id,
        },
        "program": {"kind": "sequence", "items": segments_data},
    }
    program = TaskProgramCompiler.from_scene_registry(registry).compile(
        decode_task_program(program_data)
    )
    clock = EnvironmentStepClock(_CONTROL_DT)
    env_ids = torch.arange(sim.num_envs, dtype=torch.long, device=engine.device)

    def capture(state: TaskState) -> PlanningContext:
        now = clock.now()
        return PlanningContext(
            robot=RobotObservation(
                timestamp=now, qpos=robot.get_qpos(), qvel=robot.get_qvel()
            ),
            task=state,
            scene=SceneSnapshot(timestamp=now, version=0),
            env_ids=env_ids,
            control_dt=_CONTROL_DT,
        )

    observer = GymPlanningObservationProvider(capture)
    sink = _RecordingSink(RuntimeCommandFrameEncoder(observer), clock)
    runtime = SemanticCallExecutor(
        compiler,
        observer,
        sink,
        EffectEvidenceCollector(EffectEvidenceProviderRegistry()),
        clock=clock,
    )
    safety = (
        CuroboParallelSafetyValidatorFactory("dual_arm").create(
            simulation=sim, robot=robot, scene_registry=registry, engine=engine
        )
        if parallel
        else None
    )
    bridge = TaskProgramDemoBridge(
        program,
        runtime,
        sink,
        clock,
        runner_cfg=runner_cfg,
        parallel_safety_validator=safety,
    )

    start_time = sim.simulation_time
    timeline: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    commands = 0
    motion_errors = None
    first_replanned_frame = None
    max_inactive_target_delta = 0.0
    minimum_tcp_separation = float("inf")
    for segment in bridge.iter_segments():
        for action in segment.actions:
            time_s = clock.now()
            kind = action.metadata["bridge_action_kind"]
            active = action.metadata.get("active_mask")
            command = kind == "runtime_command"
            if segment.name == "motion" and command:
                commands += 1
            if command and segment.name == "motion" and commands == _FAULT_COMMAND:
                if mode in ("feedback-loss", "parallel"):
                    dropout.start_time = time_s + _CONTROL_DT
            disturbed = (
                mode in _MOTION_FAULTS
                and segment.name == "motion"
                and command
                and commands >= _FAULT_COMMAND
                and (mode == "persistent" or commands < _FAULT_COMMAND + 4)
            )
            target = action.value
            if parallel and command and active == [False, True]:
                max_inactive_target_delta = max(
                    max_inactive_target_delta,
                    float((target[0] - robot.get_qpos()[0]).abs().max()),
                )
            if mode == "replan" and command and first_replanned_frame is None:
                session = runtime._require_runner().session
                if len(session.plan_attempts) == 2:
                    (start,) = session.active_commands.frames[0].commands
                    measured = robot.get_qpos()[0, joint_ids]
                    first_replanned_frame = float(
                        (start.payload.positions[0] - measured).abs().max()
                    )
            if disturbed:
                target = target.clone()
                target[0, joint_id] += _FAULT_OFFSET
            robot.set_qpos(target)
            sim.update(physics_dt=_PHYSICS_DT, step=_CONTROL_STEPS)
            observed = robot.get_qpos()
            if parallel:
                separation = torch.linalg.vector_norm(
                    _pose(robot, "left_arm")[:, :3, 3]
                    - _pose(robot, "right_arm")[:, :3, 3],
                    dim=1,
                )
                minimum_tcp_separation = min(
                    minimum_tcp_separation, float(separation.min())
                )
            timeline.append(
                {
                    "time_s": time_s,
                    "segment": segment.name,
                    "kind": kind,
                    "active_mask": active,
                    "fault_applied": disturbed
                    or (
                        dropout.start_time is not None
                        and dropout.start_time - _CONTROL_DT
                        <= time_s
                        < dropout.start_time + 0.12
                    ),
                    "target_joint_rad": action.value[:, joint_id].cpu().tolist(),
                    "observed_joint_rad": observed[:, joint_id].cpu().tolist(),
                    "max_joint_error_rad": (
                        observed[:, joint_ids] - action.value[:, joint_ids]
                    )
                    .abs()
                    .amax(dim=1)
                    .cpu()
                    .tolist(),
                }
            )
        accepted = segment.validator()
        segments.append(
            {"name": segment.name, "accepted": accepted.tolist(), **segment.metadata}
        )
        (output / "runtime.json").write_text(json.dumps(segments, indent=2) + "\n")
        if segment.name == "motion":
            motion_errors = {
                name: torch.linalg.vector_norm(
                    _pose(robot, part)[:, :3, 3] - targets[name][:, :3, 3], dim=1
                )
                .cpu()
                .tolist()
                for name, part in parts.items()
            }

    completion = bridge.completion_mask.tolist()
    report = {
        "mode": mode,
        "seed": _SEED,
        "dexsim_engine": version("dexsim-engine"),
        "step_dt": _CONTROL_DT,
        "control_steps": clock.step_index,
        "completion_mask": completion,
        "safe_stop_receipts": sink.safe_stops,
        "feedback_unavailable_times_s": dropout.unavailable_times,
        "motion_tcp_errors_m": motion_errors,
        "first_replan_start_error_rad": first_replanned_frame,
        "max_replans": max_replans,
        "fault_time_s": next(
            (row["time_s"] for row in timeline if row["fault_applied"]), None
        ),
        "recording_duration_s": sim.simulation_time - start_time,
    }
    for name, payload in (("program", program_data), ("timeline", timeline)):
        (output / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")

    expected = {
        "baseline": [True],
        "replan": [True],
        "no-replan": [False],
        "persistent": [False],
        "feedback-loss": [False],
        "parallel": [False, True],
        "parallel-baseline": [True, True],
    }[mode]
    if completion != expected:
        raise RuntimeError(f"Unexpected program result {completion}; see runtime.json.")
    motion_trace = segments[0]["runtime"]
    if parallel:
        report["parallel_masks"] = motion_trace["masks"]
        report["minimum_tcp_separation_m"] = minimum_tcp_separation
        report["max_inactive_target_delta_rad"] = max_inactive_target_delta
        report["lanes"] = {
            key: branch["masks"] for key, branch in motion_trace["branches"].items()
        }
        report["suffix_active_masks"] = sorted(
            {
                tuple(row["active_mask"])
                for row in timeline
                if row["segment"] == "next_move" and row["kind"] == "runtime_command"
            }
        )
        if mode == "parallel":
            if (
                report["parallel_masks"]["failure"] != [True, False]
                or not any(
                    lane["cancelled"] == [True, False]
                    for lane in report["lanes"].values()
                )
                or report["suffix_active_masks"] != [(False, True)]
                or not dropout.unavailable_times
                or not any(
                    row["active_mask"] == [False, True]
                    for row in timeline
                    if row["segment"] == "motion"
                )
                or max_inactive_target_delta > 0.02
            ):
                raise RuntimeError(
                    "Could not verify isolation, cancellation, and healthy dispatch."
                )
    else:
        events = motion_trace["calls"][0]["events"]
        report["events"] = [
            {"kind": event["kind"], "time_s": event["timestamp"]}
            for event in events
            if event["kind"]
            in (
                "tracking_diverged",
                "replanned",
                "recovery_exhausted",
                "tracking_feedback_failed",
                "skill_completed",
            )
        ]
        kinds = [event["kind"] for event in report["events"]]
        if mode in _MOTION_FAULTS:
            if (
                "tracking_diverged" not in kinds
                or kinds.count("replanned") != max_replans
            ):
                raise RuntimeError("Expected the configured tracking replan behavior.")
            if mode == "replan" and (
                first_replanned_frame is None or first_replanned_frame > 0.02
            ):
                raise RuntimeError(
                    f"Replacement did not start at the observation: {first_replanned_frame}."
                )
        if mode == "feedback-loss":
            wait_time = (
                dropout.unavailable_times[0] if dropout.unavailable_times else -1.0
            )
            receipts = [
                entry for entry in sink.safe_stops if entry["time_s"] >= wait_time
            ]
            if (
                wait_time < 0.0
                or "tracking_feedback_failed" not in kinds
                or [entry["operation"] for entry in receipts] != ["cancel", "hold"]
                or not all(entry["accepted"] for entry in receipts)
                or any(
                    row["kind"] == "runtime_command" and row["time_s"] >= wait_time
                    for row in timeline
                )
                or len(motion_trace["calls"]) != 1
            ):
                raise RuntimeError(
                    "Unavailable feedback did not produce a verified cancel and hold."
                )
    for name, errors in motion_errors.items():
        if any(
            accepted and error > 0.025
            for accepted, error in zip(expected, errors, strict=True)
        ):
            raise RuntimeError(f"{name} measured TCP error exceeded 25 mm: {errors}.")
    report["success"] = True
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Run one simulation variant and export measured results."""
    parser = argparse.ArgumentParser(
        prog="embodichain run-example sim/task_program/recovery motion-feedback",
        description=__doc__,
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("baseline", *_MOTION_FAULTS, "feedback-loss", *_PARALLEL_MODES),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    add_viser_args_to_parser(parser)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Choose a new or empty output directory.")
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    output.mkdir(parents=True, exist_ok=True)
    set_seed(_SEED)
    parallel = args.mode in _PARALLEL_MODES
    sim = SimulationManager(
        SimulationManagerCfg(
            physics_cfg=NewtonPhysicsCfg(),
            headless=True,
            device="cuda:0",
            num_envs=2 if parallel else 1,
            width=1280,
            height=720,
            physics_dt=_PHYSICS_DT,
            arena_space=2.8,
            render_cfg=RenderCfg(renderer="fast-rt"),
            visualization=visualization_cfg_from_args(args),
        ),
        requires_native_renderer=not args.no_video,
    )
    recording = False
    motion = None
    try:
        if parallel:
            robot, motion = _dual_robot_and_planner(sim)
            offset = sim.arena_offsets[1] - sim.arena_offsets[0]
            view = offset.new_tensor([-offset[1].item(), offset[0].item(), 0.0])
            view = 3.6 * view / torch.linalg.vector_norm(view)
            center = sim.arena_offsets.mean(dim=0) + view.new_tensor([0.52, 0.0, 0.65])
            eye = center + view + view.new_tensor([0.0, 0.0, 3.0])
            look_at = (eye.tolist(), center.tolist(), (0.0, 0.0, 1.0))
        else:
            robot = sim.add_robot(
                FrankaPandaCfg.from_dict({"uid": "Franka", "robot_type": "panda"})
            )
            sim.update(step=10)
            motion = create_toppra_motion_generator(robot, planner="trapezoidal")
            look_at = ((1.35, 0.9, 1.0), (0.28, 0.04, 0.48), (0.0, 0.0, 1.0))
        if not args.no_video:
            recording = sim.start_window_record(
                save_path=str(output / "native.mp4"),
                fps=25,
                max_memory=1300,
                look_at=look_at,
                use_sim_time=True,
            )
            if not recording:
                raise RuntimeError("Could not start the native recorder.")
        report = _execute(sim, robot, motion, args.mode, output)
        if recording:
            sim.update(step=90)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        try:
            if recording:
                sim.stop_window_record()
                sim.wait_window_record_saves()
        finally:
            if motion is not None:
                close = getattr(motion.planner, "close", None)
                if close is not None:
                    close()
            sim.destroy(exit_process=False)
            SimulationManager.flush_cleanup_queue()
    return 0
