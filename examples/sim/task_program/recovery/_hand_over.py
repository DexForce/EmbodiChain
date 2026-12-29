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

"""Drop the can during a configured dual-UR5 HandOver and verify recovery."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from importlib.metadata import version
from importlib.resources import files
import json
import os
from pathlib import Path
from typing import Any, TYPE_CHECKING

from ._grasp_cache import prepare_initial_grasps

if TYPE_CHECKING:
    from embodichain.lab.gym.envs import EmbodiedEnv

__all__ = ["main"]

_SEED = 7
_FAULT_PHASE = "receive_approach"
_FAULT_CONTROL = 3
_MAX_FAULT_CONTROLS = 18
_MIN_DROP_M = 0.035
# Bound first-run labeling for this fixed can without changing the motion,
# loss monitor, recovery budget, or delivery predicate.
_GRASP_SAMPLES = 256
_GRASP_CANDIDATES = 64


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _run_episode(env: EmbodiedEnv, mode: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Inject at the actual source-held, receiver-open boundary."""
    from tensordict import TensorDict

    from embodichain.lab.gym.envs.demo import execute_demo_episode
    from embodichain.lab.gym.envs.types import ControllerAction

    sim = env.sim
    robot = env.robot
    can = sim.get_rigid_object("handover_object")
    if can is None:
        raise RuntimeError("The HandOver scene has no handover_object.")
    left_joint_ids = robot.get_joint_ids("left_eef")
    initial_height = float(can.get_local_pose()[0, 2].item())
    time_start = sim.simulation_time
    original_step = env.step
    last_phase = None
    attempt_index = 0
    phase_controls = 0
    remaining = 0
    injections: list[dict[str, Any]] = []
    steps = []

    def sample_state() -> dict[str, list[float]]:
        return {
            "can_xyz_m": can.get_local_pose()[0, :3].cpu().tolist(),
            "left_eef_qpos": robot.get_qpos("left_eef")[0].cpu().tolist(),
            "right_eef_qpos": robot.get_qpos("right_eef")[0].cpu().tolist(),
        }

    def step_with_drop(action: ControllerAction, **kwargs: Any) -> Any:
        nonlocal last_phase, phase_controls, remaining, attempt_index
        step = len(steps) + 1
        # Read the current phase at the controller boundary. The bridge still
        # owns command acknowledgement and all recovery decisions.
        bridge = env._active_task_program_bridge
        runtime = bridge._runtime if bridge is not None else None
        kind = action.metadata.get("bridge_action_kind")
        recovery = runtime._active_recovery_item if runtime is not None else None
        current_attempt = 0 if recovery is None else recovery.attempt_index
        if current_attempt != attempt_index:
            attempt_index = current_attempt
            remaining = 0
            last_phase = None
            phase_controls = 0
        if kind == "runtime_command" and runtime is not None:
            command_phase = runtime._last_sent_command_phase()
            if command_phase is not None:
                phase = command_phase[0]
                phase_controls = phase_controls + 1 if phase == last_phase else 1
                last_phase = phase

        if (
            (
                mode == "persistent"
                or (mode in ("once", "disabled") and attempt_index == 0)
            )
            and len(injections) == attempt_index
            and last_phase == _FAULT_PHASE
            and kind == "runtime_command"
            and phase_controls >= _FAULT_CONTROL
        ):
            before = sample_state()
            if (
                max(map(abs, before["left_eef_qpos"])) > 0.10
                and max(map(abs, before["right_eef_qpos"])) < 0.05
                and before["can_xyz_m"][2] > initial_height + _MIN_DROP_M
            ):
                injections.append(
                    {
                        "phase": last_phase,
                        "step": step,
                        "time_s": sim.simulation_time - time_start,
                        "attempt_index": attempt_index,
                        "before": before,
                        "max_control_steps": _MAX_FAULT_CONTROLS,
                        "method": "Override only the source gripper target to open.",
                    }
                )
                remaining = _MAX_FAULT_CONTROLS
                print(f"Injecting source grip loss at control step {step}", flush=True)

        forced_open = remaining > 0
        if forced_open:
            value = action.value.clone()
            if isinstance(value, TensorDict):
                value["qpos"][:, left_joint_ids] = 0.0
                if "qvel" in value.keys():
                    value["qvel"][:, left_joint_ids] = 0.0
            else:
                value[:, left_joint_ids] = 0.0
            action = ControllerAction(value, action.metadata)
            remaining -= 1

        result = original_step(action, **kwargs)
        steps.append(
            {
                "step": step,
                "time_s": sim.simulation_time - time_start,
                "phase": last_phase,
                "kind": kind,
                "forced_open": forced_open,
                "attempt_index": attempt_index,
                "workflow_recovery_role": recovery.role.value if recovery else None,
                **sample_state(),
            }
        )
        return result

    env.step = step_with_drop
    try:
        episode = execute_demo_episode(env).to_metadata()
    finally:
        env.step = original_step
    timeline = {
        "seed": _SEED,
        "injection": injections[0] if injections else None,
        "injections": injections,
        "terminal_time_s": sim.simulation_time - time_start,
        "steps": steps,
    }
    return episode, timeline


def _verify_episode(
    episode: dict[str, Any], timeline: dict[str, Any]
) -> dict[str, Any]:
    """Require the measured grip and delivery results of the recovered call."""
    injection = timeline["injection"]
    if injection is None:
        raise RuntimeError("No eligible injection window was reached.")
    (segment,) = episode["segments"]
    metadata = segment["metadata"]
    runtime = metadata["runtime"]
    (original,) = runtime["calls"]
    events = {event["kind"]: event for event in original["events"]}
    if not {"held_object_lost", "recovery_required"} <= events.keys():
        raise RuntimeError("The original HandOver did not report loss to the workflow.")
    if episode["success"] != [True] or segment["validator_accepted"] != [True]:
        raise RuntimeError(
            f"HandOver did not pass delivery acceptance: {runtime['failures']}"
        )

    (recovery,) = runtime["workflow_recoveries"]
    call = recovery["call"]
    if (
        original["status"] != "failed"
        or recovery["role"] != "reacquire"
        or recovery["attempt_index"] != 1
        or recovery["masks"]["completed"] != [True]
        or call["semantic_id"] != "hand_over"
        or call["status"] != "completed"
        or call["invocation_id"] == original["invocation_id"]
    ):
        raise RuntimeError("Expected a separate, successful HandOver recovery call.")

    gates = {}
    for gate, constraint, expected in (
        ("source_acquired", "source.constraint", True),
        ("destination_acquired", "destination.constraint", True),
        ("source_released", "source.constraint", False),
    ):
        for effect in call["effects"]:
            if effect["boundary"].get("gate_id") == gate and effect["decision"][
                "success_mask"
            ] == [True]:
                evidence = effect["evidence"][constraint]
                if evidence["valid_mask"] == [True] and evidence["values"] == [
                    expected
                ]:
                    gates[gate] = effect["timestamp"]
                    break
        if gate not in gates:
            raise RuntimeError(f"Missing measured evidence at recovery gate {gate}.")

    terminal = call["effects"][-1]
    if (
        terminal["boundary"] != {"kind": "terminal"}
        or terminal["decision"]["success_mask"] != [True]
        or set(terminal["evidence"]) != {"source.constraint", "destination.constraint"}
        or any(
            evidence["valid_mask"] != [True] or evidence["values"] != [False]
            for evidence in terminal["evidence"].values()
        )
    ):
        raise RuntimeError("Final release was not verified for both hands.")
    loss_time = events["held_object_lost"]["timestamp"]
    if not (
        injection["time_s"]
        < loss_time
        < gates["source_acquired"]
        < gates["destination_acquired"]
        < gates["source_released"]
        < terminal["timestamp"]
    ):
        raise RuntimeError("Recovery events are out of execution order.")
    first_pickup = next(
        sample
        for sample in timeline["steps"]
        if sample["workflow_recovery_role"] == "reacquire"
        and sample["kind"] == "runtime_command"
    )
    drop_height = injection["before"]["can_xyz_m"][2] - first_pickup["can_xyz_m"][2]
    if drop_height < _MIN_DROP_M:
        raise RuntimeError("The can did not drop before the recovery pickup.")
    (post_policy,) = metadata["post_policies"]
    (validator,) = metadata["validation"]["validators"]
    position = validator["result"]
    if (
        post_policy["result"]["status"] != "settled"
        or validator["kind"] != "object_near_target"
        or position["accepted_mask"] != [True]
    ):
        raise RuntimeError("The delivered can did not settle at the target.")

    return {
        "success": True,
        "episode_accepted": True,
        "seed": _SEED,
        "injection_step": injection["step"],
        "injection_phase": injection["phase"],
        "drop_height_m": drop_height,
        "workflow_recovery_attempt": recovery["attempt_index"],
        "workflow_recovery_role": recovery["role"],
        "recovery_invocation_id": call["invocation_id"],
        "control_steps": episode["lengths"][0],
        "position_error_m": position["position_error"][0],
        "position_tolerance_m": position["position_tolerance"],
        "simulation_times_s": {
            "fault": injection["time_s"],
            "loss": loss_time,
            "source_reacquired": gates["source_acquired"],
            "destination_acquired": gates["destination_acquired"],
            "handover_completed": terminal["timestamp"],
            "episode_end": timeline["terminal_time_s"],
        },
    }


def _verify_disabled(
    episode: dict[str, Any], timeline: dict[str, Any]
) -> dict[str, Any]:
    """Require a real source drop and a terminal stop with zero recovery cycles."""
    (injection,) = timeline["injections"]
    (segment,) = episode["segments"]
    runtime = segment["metadata"]["runtime"]
    (original,) = runtime["calls"]
    events = {event["kind"]: event["timestamp"] for event in original["events"]}
    loss_time = events.get("held_object_lost")
    if (
        loss_time is None
        or loss_time <= injection["time_s"]
        or original["status"] != "failed"
        or runtime["workflow_recoveries"]
        or episode["success"] != [False]
        or segment["validator_accepted"] != [False]
    ):
        raise RuntimeError(
            "Expected source loss and rejected delivery without recovery."
        )
    after_loss = [
        sample for sample in timeline["steps"] if sample["time_s"] > loss_time + 1.0e-7
    ]
    if any(sample["kind"] == "runtime_command" for sample in after_loss):
        raise RuntimeError("HandOver dispatched a command after source loss.")
    hold_time = next(
        (
            sample["time_s"]
            for sample in after_loss
            if sample["kind"] == "runtime_safe_hold"
        ),
        None,
    )
    if hold_time is None:
        raise RuntimeError("HandOver did not dispatch a safe hold after source loss.")
    drop_height = (
        injection["before"]["can_xyz_m"][2] - timeline["steps"][-1]["can_xyz_m"][2]
    )
    if drop_height < _MIN_DROP_M:
        raise RuntimeError("The can did not physically drop before termination.")
    return {
        "success": True,
        "episode_accepted": False,
        "injection_step": injection["step"],
        "injection_phase": injection["phase"],
        "drop_height_m": drop_height,
        "control_steps": episode["lengths"][0],
        "simulation_times_s": {
            "fault": injection["time_s"],
            "loss": loss_time,
            "safe_hold": hold_time,
            "episode_end": timeline["terminal_time_s"],
        },
    }


def _write_subtitles(path: Path, report: dict[str, Any]) -> None:
    def timestamp(seconds: float) -> str:
        minutes, remainder = divmod(round(seconds * 1000), 60_000)
        whole_seconds, milliseconds = divmod(remainder, 1000)
        return f"00:{minutes:02d}:{whole_seconds:02d},{milliseconds:03d}"

    times = report["simulation_times_s"]
    captions = (
        (0.0, times["fault"], "Initial HandOver"),
        (
            times["fault"],
            times["loss"],
            "Fault injected. The source opens and drops the can.",
        ),
        (
            times["loss"],
            times["source_reacquired"],
            "Workflow recovery replans from the observed can pose.",
        ),
        (
            times["source_reacquired"],
            times["destination_acquired"],
            "Source reacquisition verified.",
        ),
        (
            times["destination_acquired"],
            times["handover_completed"],
            "Receiver acquisition verified. Delivering the can.",
        ),
        (
            times["handover_completed"],
            times["episode_end"],
            "Delivery acceptance passed.",
        ),
    )
    path.write_text(
        "\n\n".join(
            f"{index}\n{timestamp(start)} --> {timestamp(end)}\n{label}"
            for index, (start, end, label) in enumerate(captions, start=1)
        )
        + "\n",
        encoding="utf-8",
    )


def _verify_exhaustion(
    episode: dict[str, Any], timeline: dict[str, Any]
) -> dict[str, Any]:
    """Check consecutive measured losses and the terminal workflow failure."""
    (segment,) = episode["segments"]
    runtime = segment["metadata"]["runtime"]
    recoveries = runtime["workflow_recoveries"]
    injections = timeline["injections"]
    if episode["success"] != [False] or segment["validator_accepted"] != [False]:
        raise RuntimeError("Repeated source loss did not reject delivery.")
    if [entry["attempt_index"] for entry in recoveries] != [1, 2] or [
        injection["attempt_index"] for injection in injections
    ] != [0, 1, 2]:
        raise RuntimeError(
            "Expected a source drop on the original call and both recovery attempts."
        )
    calls = [*runtime["calls"], *(entry["call"] for entry in recoveries)]
    loss_times = []
    drops = []
    for call, injection in zip(calls, injections, strict=True):
        if call is None or call["status"] != "failed":
            raise RuntimeError("A persistently disturbed HandOver attempt completed.")
        losses = [
            event["timestamp"]
            for event in call["events"]
            if event["kind"] == "held_object_lost"
        ]
        if not losses or losses[0] <= injection["time_s"]:
            raise RuntimeError("The grip monitor did not verify an injected loss.")
        loss_times.append(losses[0])
        lost = min(
            timeline["steps"],
            key=lambda sample: abs(sample["time_s"] - losses[0]),
        )
        drop = injection["before"]["can_xyz_m"][2] - lost["can_xyz_m"][2]
        if drop < _MIN_DROP_M:
            raise RuntimeError("The can did not physically drop on this attempt.")
        drops.append(drop)
    if not any(
        "Workflow recovery exhausted" in failure["message"]
        for failure in runtime["failures"]
    ):
        raise RuntimeError(
            "Expected terminal failure from workflow recovery exhaustion."
        )
    return {
        "success": True,
        "episode_accepted": False,
        "fault_injection_steps": [item["step"] for item in injections],
        "fault_times_s": [item["time_s"] for item in injections],
        "held_object_loss_times_s": loss_times,
        "observed_drop_heights_m": drops,
        "workflow_recovery_attempts": [entry["attempt_index"] for entry in recoveries],
        "terminal_reason": episode["terminal_reason"],
        "control_steps": episode["lengths"][0],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the packaged task with a bounded source grip disturbance."""
    parser = argparse.ArgumentParser(
        prog="embodichain run-example sim/task_program/recovery hand-over",
        description=__doc__,
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New or empty output directory."
    )
    parser.add_argument(
        "--no-video", action="store_true", help="Save evidence without recording video."
    )
    parser.add_argument(
        "--mode",
        choices=("once", "disabled", "persistent", "baseline"),
        default="once",
        help="Inject once with or without recovery, inject every time, or run a baseline.",
    )
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Choose a new or empty output directory.")

    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "2")

    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.gym.utils.registration import REGISTERED_ENVS
    from embodichain.utils.utility import load_config

    output.mkdir(parents=True, exist_ok=True)
    deployment = Path(
        str(
            files("embodichain.extensions.tasks.configs").joinpath(
                "tasks/manipulation/hand_over/task.dual_ur5_robotiq_arg2f_140.yaml"
            )
        )
    )
    declaration = load_config(deployment)
    task_program = declaration["task_program"]
    integration = load_config(deployment.parent / task_program["integration"])
    hand_over_options = integration["profile"]["skill_options"]["hand_over"]
    hand_over_options.update(arm_selection="bound", hand_interp_steps=24)
    generators = integration["runtime_services"]["grasp_pose_generator_overrides"]
    for hand in ("left_eef", "right_eef"):
        generators[hand].update(
            sample_count=_GRASP_SAMPLES, max_candidates=_GRASP_CANDIDATES
        )
    task_program["integration"] = {"inline": integration}
    from embodichain.utils.config_paths import resolve_component_path

    raw_policy = task_program["execution_policy"]
    policy_ref = raw_policy["component"] if isinstance(raw_policy, dict) else raw_policy
    policy = load_config(
        resolve_component_path(
            policy_ref, category="execution_policies", base_dir=deployment.parent
        )
    )
    if isinstance(raw_policy, dict):
        for section, overrides in raw_policy.get("overrides", {}).items():
            policy[section].update(overrides)
    policy["motion"].update(velocity_limit=0.8, acceleration_limit=2.0)
    if args.mode in ("once", "disabled"):
        policy["workflow_recovery"]["max_recovery_attempts"] = int(args.mode == "once")
    task_program["execution_policy"] = {"inline": policy}
    declaration.update(
        headless=True,
        enable_sensor=False,
        renderer="no-render" if args.no_video else "fast-rt",
        device="cuda:0",
        seed=_SEED,
    )
    cfg = config_to_cfg(declaration, source_path=deployment)
    cfg.seed = _SEED
    cfg.filter_dataset_saving = True
    cfg.record_trajectory = False
    cfg.init_rollout_buffer = False
    cfg.sim_cfg.width = 1280
    cfg.sim_cfg.height = 720

    env = REGISTERED_ENVS[declaration["id"]].make(cfg=cfg)
    recording = False
    with env:
        env.reset(seed=_SEED)
        prepare_initial_grasps(env)
        if not args.no_video:
            recording = env.sim.start_window_record(
                save_path=str(output / "native.mp4"),
                fps=24,
                max_memory=11000,
                look_at=((-1.05, -0.33, 1.22), (0.16, 0.0, 0.66), (0.0, 0.0, 1.0)),
                use_sim_time=True,
            )
            if not recording:
                raise RuntimeError("Could not start the native video recorder.")
        episode, timeline = _run_episode(env, args.mode)
        _write_json(output / "runtime.json", episode)
        _write_json(output / "timeline.json", timeline)
        if args.mode == "persistent":
            report = _verify_exhaustion(episode, timeline)
        elif args.mode == "disabled":
            report = _verify_disabled(episode, timeline)
        elif args.mode == "baseline":
            if episode["success"] != [True]:
                raise RuntimeError("The unperturbed HandOver failed acceptance.")
            report = {
                "success": True,
                "episode_accepted": True,
                "control_steps": episode["lengths"][0],
            }
        else:
            report = _verify_episode(episode, timeline)
        report.update(
            deployment_id=declaration["id"],
            dexsim_engine=version("dexsim-engine"),
            mode=args.mode,
            seed=_SEED,
            max_recovery_attempts=policy["workflow_recovery"]["max_recovery_attempts"],
        )
        _write_json(output / "report.json", report)
        if recording and args.mode == "once":
            _write_subtitles(output / "native.srt", report)
        print(json.dumps(report, indent=2), flush=True)
    if recording and not (output / "native.mp4").is_file():
        raise RuntimeError("The native recorder did not save native.mp4.")
    return 0
