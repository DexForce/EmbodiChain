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

"""Run measured Franka Pick/Place with faults before or after release."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import nullcontext
from importlib.metadata import version
from importlib.resources import files
import json
from math import dist
import os
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from embodichain.lab.gym.envs import EmbodiedEnv

__all__ = ["main"]

_SEED = 42
_TARGET_SHIFT_N = 4.0
_GOAL_CHANGE_M = 0.025
_VISIBLE_SHIFT_M = 0.08
_LATERAL_PULSE_M_S = 1.8
_LATERAL_PULSE_STEPS = 2
_PLACE_OPEN_CONTROLS = 20
_SETTLE_IMPULSE_M_S = 0.27
_SETTLE_MODES = ("settle-pulse", "settle-persistent")
_TARGET_MODES = ("target-shift", "target-shift-wide")
_DROP_MODES = ("place-drop", "place-drop-offset")
_TRAJECTORY_MODES = ("target-shift-wide", "place-drop-offset")


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _execute(
    env: EmbodiedEnv, mode: str, writer: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Inject once while leaving measured evidence and scene stepping to Gym."""
    import numpy as np
    from tensordict import TensorDict

    from embodichain.lab.gym.envs.demo import execute_demo_episode
    from embodichain.lab.gym.envs.types import ControllerAction

    initial_observation, _ = env.reset(seed=_SEED, options={"save_data": False})
    cube = env.sim.get_rigid_object("cube")
    if cube is None:
        raise RuntimeError("The deployment is missing the cube.")
    initial_position = cube.get_local_pose()[0, :3].clone()
    gripper_ids = env.robot.get_joint_ids("eef")
    open_target = env.robot.get_qpos("eef", target=True).clone()
    start_time = env.sim.simulation_time
    original_step = env.step
    step = 0
    injection: dict[str, Any] | None = None
    blocked_generation: int | None = None
    place_controls = 0
    selected_call: str | None = None
    last_phase: str | None = None
    timeline: list[dict[str, Any]] = []
    paths: list[dict[str, Any]] = []
    last_session = None
    last_generation = None
    lateral_start: int | None = None
    settle_segment = None
    first_impulse_step = None
    previous_frame_id = None

    def capture(observation: Any) -> None:
        nonlocal previous_frame_id
        if writer is None:
            return
        sensor = env.sensors["cam_third"]
        metadata = sensor.get_capture_metadata()
        if (
            not metadata["valid"]
            or metadata["frame_id"] == previous_frame_id
            or abs(metadata["simulation_time"] - env.sim.simulation_time) > 1.0e-7
        ):
            raise RuntimeError(
                "Expected a fresh third-person camera frame at this step."
            )
        previous_frame_id = metadata["frame_id"]
        rgb = observation["sensor"]["cam_third"]["color"][0, ..., :3]
        writer.append_data(np.ascontiguousarray(rgb.detach().cpu().numpy()))

    def inject_fault(action: ControllerAction, **kwargs: Any) -> Any:
        nonlocal step, injection, blocked_generation, place_controls, selected_call, last_phase
        nonlocal settle_segment, first_impulse_step
        nonlocal last_session, last_generation, lateral_start
        step += 1
        bridge = env._active_task_program_bridge
        runtime = bridge._runtime if bridge is not None else None
        kind = action.metadata.get("bridge_action_kind")
        recovery = None if runtime is None else runtime._active_recovery_item
        active = None if runtime is None else runtime._active_call
        selected_call = None if active is None else active.semantic_id
        phase = runtime._last_sent_command_phase() if runtime is not None else None
        session = (
            None
            if runtime is None or runtime._runner is None
            else runtime._runner.session
        )
        attempts = () if session is None else session.plan_attempts
        generation = attempts[-1].attempt_generation if attempts else None
        if kind == "runtime_command" and phase is not None:
            last_phase = phase[0]
            cube_position = cube.get_local_pose()[0, :3]
            if mode in _TRAJECTORY_MODES and (
                session is not last_session or generation != last_generation
            ):
                from examples.sim.atomic_skill.dynamic_obstacle_recovery import (
                    _command_eef_positions,
                )

                points = _command_eef_positions(
                    env.robot, session.active_commands, control_part="arm"
                )
                paths.append(
                    {
                        "time_s": env.sim.simulation_time - start_time,
                        "semantic_call": selected_call,
                        "workflow_role": recovery.role.value if recovery else None,
                        "plan_generation": generation,
                        "tcp_xyz_m": points[0].cpu().tolist(),
                    }
                )
                last_session, last_generation = session, generation
            if injection is None:
                if (
                    mode in _TARGET_MODES
                    and selected_call == "pick"
                    and last_phase == "approach"
                    and phase[2] >= 5
                ):
                    if mode == "target-shift-wide":
                        lateral_start = step
                    else:
                        cube.add_force_torque(
                            force=cube_position.new_tensor(
                                [[0.0, _TARGET_SHIFT_N, 0.0]]
                            )
                        )
                elif (
                    mode == "missed-grasp"
                    and selected_call == "pick"
                    and last_phase == "close"
                ):
                    blocked_generation = generation
                elif (
                    mode in _DROP_MODES
                    and selected_call == "place"
                    and last_phase == "approach"
                    and phase[2] >= 2
                    and float(cube_position[2] - initial_position[2]) >= 0.04
                ):
                    place_controls = _PLACE_OPEN_CONTROLS
                else:
                    cube_position = None
                if cube_position is not None:
                    injection = {
                        "step": step,
                        "time_s": env.sim.simulation_time - start_time,
                        "semantic_call": selected_call,
                        "phase": last_phase,
                        "cube_xyz_m": cube_position.detach().cpu().tolist(),
                    }
                    print(f"Injected {mode} at control step {step}", flush=True)
        if (
            mode == "place-drop-offset"
            and injection is not None
            and lateral_start is None
            and injection["cube_xyz_m"][2] - float(cube.get_local_pose()[0, 2]) >= 0.01
        ):
            lateral_start = step
        if lateral_start is not None and step <= lateral_start + _LATERAL_PULSE_STEPS:
            # Preserve the measured vertical velocity and end the lateral pulse
            # before further control steps. The adapter still owns recovery.
            axis = 1 if mode == "target-shift-wide" else 0
            velocity = cube.body_data.lin_vel.clone()
            velocity[:, axis] = (
                _LATERAL_PULSE_M_S
                if step < lateral_start + _LATERAL_PULSE_STEPS
                else 0.0
            )
            cube.set_velocity(lin_vel=velocity)
            if step == lateral_start:
                injection["lateral_pulse_step"] = step
                injection["lateral_pulse_axis"] = ("x", "y")[axis]
                injection["lateral_velocity_m_s"] = _LATERAL_PULSE_M_S
        if recovery is not None or selected_call != "place":
            place_controls = 0

        hold_open = place_controls > 0 or (
            mode == "missed-grasp"
            and selected_call == "pick"
            and blocked_generation is not None
            and generation == blocked_generation
        )
        if hold_open:
            value = action.value.clone()
            if isinstance(value, TensorDict):
                value["qpos"][:, gripper_ids] = open_target
                if "qvel" in value.keys():
                    value["qvel"][:, gripper_ids] = 0.0
            else:
                value[:, gripper_ids] = open_target
            action = ControllerAction(value, action.metadata)
            place_controls = max(0, place_controls - 1)

        settle = None
        pulsed = False
        if mode in _SETTLE_MODES and kind == "program_post_policy":
            if settle_segment is None:
                settle_segment = next(
                    segment
                    for segment in bridge.program.iter_segments()
                    if segment.name == "place_cube"
                )
            (policy,) = settle_segment.post_policies
            settle = bridge.post_policy_port.post_policy_metadata(
                policy, segment=settle_segment
            )
            state = settle["state"]
            thresholds = settle["thresholds"]
            elapsed = state["elapsed_steps"]
            interval = thresholds["check_interval_steps"]
            next_is_check = (elapsed + 1 - thresholds["min_steps"]) % interval == 0
            if (
                first_impulse_step is None
                and next_is_check
                and state["stable_counts"] == [1]
            ):
                first_impulse_step = elapsed
                injection = {
                    "step": step,
                    "time_s": env.sim.simulation_time - start_time,
                    "stable_checks_before": state["stable_counts"][0],
                    "lateral_impulse_m_s": _SETTLE_IMPULSE_M_S,
                }
            if first_impulse_step is not None:
                pulsed = elapsed == first_impulse_step or (mode == "settle-persistent")
                if pulsed:
                    offset = elapsed - first_impulse_step
                    velocity = _SETTLE_IMPULSE_M_S if offset == 0 else 0.44
                    cube.set_velocity(
                        lin_vel=initial_position.new_tensor(
                            [[(-1) ** offset * velocity, 0.0, 0.0]]
                        )
                    )

        result = original_step(action, **kwargs)
        tcp = (
            env.robot.compute_fk(
                qpos=env.robot.get_qpos("arm"), name="arm", to_matrix=True
            )[0, :3, 3]
            .cpu()
            .tolist()
            if mode in _TRAJECTORY_MODES
            else None
        )
        timeline.append(
            {
                "step": step,
                "time_s": env.sim.simulation_time - start_time,
                "cube_xyz_m": cube.get_local_pose()[0, :3].cpu().tolist(),
                "semantic_call": selected_call,
                "phase": last_phase,
                "forced_open": hold_open,
                "plan_generation": generation,
                "workflow_role": recovery.role.value if recovery is not None else None,
                **({"tcp_xyz_m": tcp} if tcp is not None else {}),
                **(
                    {"settle": settle, "applied_settle_impulse": pulsed}
                    if settle is not None
                    else {}
                ),
            }
        )
        return result

    def observe(_active: tuple[bool, ...], _action: Any, observation: Any) -> None:
        capture(observation)

    capture(initial_observation)
    env.step = inject_fault
    try:
        episode = execute_demo_episode(env, step_observer=observe).to_metadata()
    finally:
        env.step = original_step
    return episode, {
        "seed": _SEED,
        "mode": mode,
        "initial_cube_xyz_m": initial_position.cpu().tolist(),
        "injection": injection,
        "steps": timeline,
        **({"plan_paths": paths} if paths else {}),
    }


def _verify(episode: dict[str, Any], timeline: dict[str, Any]) -> dict[str, Any]:
    """Use the concrete recovery trace and the original deployment validators."""
    mode = timeline["mode"]
    segments = episode["segments"]
    if (
        episode["success"] != [True]
        or len(segments) != 2
        or any(segment["validator_accepted"] != [True] for segment in segments)
    ):
        raise RuntimeError(
            f"Pick/Place failed measured acceptance: {episode['terminal_reason']}"
        )
    pick, place = (segment["metadata"]["runtime"] for segment in segments)
    (pick_call,) = pick["calls"]
    (place_call,) = place["calls"]
    injection = timeline["injection"]
    if mode != "baseline" and injection is None:
        raise RuntimeError("The requested injection did not occur.")

    events = {event["kind"]: event for event in pick_call["events"]}
    evidence_times = {}
    fault_measurements = {}
    attempts = pick_call["plan_attempts"]
    if mode in _TARGET_MODES:
        if (
            not {"dynamic_goal_changed", "replanned"} <= events.keys()
            or len(attempts) != 2
        ):
            raise RuntimeError("Expected one replacement plan for the moved cube.")
        evidence_times = {
            name: events[name]["timestamp"]
            for name in ("dynamic_goal_changed", "replanned")
        }
        moved = min(
            timeline["steps"],
            key=lambda sample: abs(sample["time_s"] - evidence_times["replanned"]),
        )
        shift = dist(injection["cube_xyz_m"][:2], moved["cube_xyz_m"][:2])
        minimum_shift = (
            _VISIBLE_SHIFT_M if mode == "target-shift-wide" else _GOAL_CHANGE_M
        )
        if shift < minimum_shift:
            raise RuntimeError(
                "The measured lateral shift did not reach the scenario minimum."
            )
        fault_measurements["lateral_shift_at_replan_m"] = shift
    elif mode == "missed-grasp":
        if (
            "skill_retry" not in events
            or len(attempts) != 2
            or attempts[0]["invocation_id"] != attempts[1]["invocation_id"]
        ):
            raise RuntimeError("The failed grasp did not retry the same invocation.")
        if not (
            {"phase_effect_gate_failed", "effect_verification_failed"} & events.keys()
        ):
            raise RuntimeError("A measured acquisition failure must precede the retry.")
        evidence_times["skill_retry"] = events["skill_retry"]["timestamp"]
    elif mode in _DROP_MODES:
        loss = next(
            (
                event
                for event in place_call["events"]
                if event["kind"] == "held_object_lost"
            ),
            None,
        )
        if (
            loss is None
            or place_call["status"] != "failed"
            or not any(
                event["kind"] == "recovery_required" for event in place_call["events"]
            )
        ):
            raise RuntimeError(
                "The original Place did not report loss of its verified grasp."
            )
        recoveries = place["workflow_recoveries"]
        if [
            (entry["role"], entry["call"]["semantic_id"], entry["masks"]["completed"])
            for entry in recoveries
        ] != [("reacquire", "pick", [True]), ("retry_reacquired", "place", [True])]:
            raise RuntimeError(
                "The dropped cube did not complete measured Pick and Place recovery."
            )
        evidence_times["held_object_lost"] = loss["timestamp"]
        first_pickup = next(
            sample
            for sample in timeline["steps"]
            if sample["workflow_role"] == "reacquire"
        )
        dropped = injection["cube_xyz_m"][2] - first_pickup["cube_xyz_m"][2]
        if dropped < 0.04:
            raise RuntimeError(
                "The cube did not fall from the accepted pick before reacquisition."
            )
        fault_measurements["drop_height_m"] = dropped
        if mode == "place-drop-offset":
            offset = dist(injection["cube_xyz_m"][:2], first_pickup["cube_xyz_m"][:2])
            if offset < _VISIBLE_SHIFT_M:
                raise RuntimeError(
                    "The released cube did not reach a visibly offset landing."
                )
            fault_measurements["lateral_shift_at_reacquisition_m"] = offset
            fault_measurements["measured_landing_xyz_m"] = first_pickup["cube_xyz_m"]
        for entry in recoveries:
            if not any(
                effect["boundary"] == {"kind": "terminal"}
                and effect["decision"]["success_mask"] == [True]
                for effect in entry["call"]["effects"]
            ):
                raise RuntimeError(
                    "A recovery call lacks measured terminal effect verification."
                )
            completed = next(
                event
                for event in entry["call"]["events"]
                if event["kind"] == "skill_completed"
            )
            evidence_times[entry["role"]] = completed["timestamp"]
    elif pick["workflow_recoveries"] or place["workflow_recoveries"]:
        raise RuntimeError("The undisturbed baseline used workflow recovery.")

    (lift,) = segments[0]["metadata"]["validation"]["validators"]
    position, upright = segments[1]["metadata"]["validation"]["validators"]
    return {
        "success": True,
        "mode": mode,
        "seed": _SEED,
        "injection": timeline["injection"],
        "key_events_s": evidence_times,
        "fault_measurements": fault_measurements,
        "pick_invocation": pick_call["invocation_id"],
        "pick_plan_attempts": len(pick_call["plan_attempts"]),
        "place_workflow_roles": [
            entry["role"] for entry in place["workflow_recoveries"]
        ],
        "measured_lift": lift["result"],
        "measured_position": position["result"],
        "measured_upright": upright["result"],
        "control_steps": episode["lengths"][0],
    }


def _verify_settling(
    episode: dict[str, Any], timeline: dict[str, Any]
) -> dict[str, Any]:
    """Verify a reset of the observed settle window and the final acceptance mask."""
    pick, place = episode["segments"]
    metadata = place["metadata"]
    (call,) = metadata["runtime"]["calls"]
    (post_policy,) = metadata["post_policies"]
    settle = post_policy["result"]
    injection = timeline["injection"]
    if (
        injection is None
        or pick["validator_accepted"] != [True]
        or call["status"] != "completed"
        or not any(
            record["boundary"] == {"kind": "terminal"}
            and record["decision"]["success_mask"] == [True]
            for record in call["effects"]
        )
    ):
        raise RuntimeError(
            "The fault requires a verified release and an active settle window."
        )
    resets = [
        sample
        for sample in timeline["steps"]
        if sample["step"] > injection["step"]
        and "settle" in sample
        and sample["settle"]["state"]["checked"]
        and sample["settle"]["state"]["stable_counts"] == [0]
        and sample["settle"]["state"]["max_linear_speed"][0]
        > settle["thresholds"]["linear_velocity"]
    ]
    if not resets:
        raise RuntimeError(
            "The measured velocity pulse did not reset the stable count."
        )
    accepted = timeline["mode"] == "settle-pulse"
    if (
        episode["success"] != [accepted]
        or place["validator_accepted"] != [accepted]
        or settle["status"] != ("settled" if accepted else "timed_out")
    ):
        raise RuntimeError(
            f"Unexpected settling result: {settle}; {episode['success']}"
        )
    if accepted and any(
        validator["result"]["accepted_mask"] != [True]
        for validator in metadata["validation"]["validators"]
    ):
        raise RuntimeError("The original placement and upright validators must pass.")
    return {
        "success": True,
        "episode_accepted": accepted,
        "mode": timeline["mode"],
        "seed": _SEED,
        "control_steps": episode["lengths"][0],
        "injection": injection,
        "first_reset_time_s": resets[0]["time_s"],
        "observed_reset_speed_m_s": resets[0]["settle"]["state"]["max_linear_speed"][0],
        "impulses": sum(
            sample.get("applied_settle_impulse", False) for sample in timeline["steps"]
        ),
        "settle": settle,
        "validators": metadata["validation"]["validators"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run one controlled fault against the packaged Franka Office deployment."""
    parser = argparse.ArgumentParser(
        prog="embodichain run-example sim/task_program/recovery pick-place",
        description=__doc__,
    )
    parser.add_argument(
        "--mode",
        choices=(
            "baseline",
            *_TARGET_MODES,
            "missed-grasp",
            *_DROP_MODES,
            *_SETTLE_MODES,
        ),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Choose a new or empty output directory.")
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")

    from imageio.v2 import get_writer

    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.gym.utils.registration import REGISTERED_ENVS
    from embodichain.utils.utility import load_config

    output.mkdir(parents=True, exist_ok=True)
    deployment = Path(
        str(
            files("embodichain.extensions.tasks.configs").joinpath(
                "tasks/manipulation/gaussian_pick_place/task.office.yaml"
            )
        )
    )
    data = load_config(deployment)
    if args.mode not in ("baseline", *_SETTLE_MODES):
        from embodichain.utils.config_paths import resolve_component_path

        task_program = data["task_program"]
        raw_policy = task_program["execution_policy"]
        policy_ref = (
            raw_policy["component"] if isinstance(raw_policy, dict) else raw_policy
        )
        policy = load_config(
            resolve_component_path(
                policy_ref,
                category="execution_policies",
                base_dir=deployment.parent,
            ).resolve()
        )
        if isinstance(raw_policy, dict):
            for section, overrides in raw_policy.get("overrides", {}).items():
                policy[section].update(overrides)
        if args.mode in _TARGET_MODES:
            policy["recovery"].update(
                max_replans=1,
                goal_translation_threshold=(
                    _VISIBLE_SHIFT_M
                    if args.mode == "target-shift-wide"
                    else _GOAL_CHANGE_M
                ),
            )
        elif args.mode == "missed-grasp":
            policy["recovery"]["max_skill_retries"] = 1
        else:
            policy["workflow_recovery"]["max_recovery_attempts"] = 1
        task_program["execution_policy"] = {"inline": policy}
    data.update(headless=True, seed=_SEED)
    cfg = config_to_cfg(data, source_path=deployment)
    cfg.seed = _SEED
    cfg.filter_dataset_saving = True
    cfg.record_trajectory = False
    cfg.init_rollout_buffer = False
    cfg.sim_cfg.render_cfg.spp = 1
    if not args.no_video:
        cfg.sim_cfg.render_cfg.denoising.offscreen = "dlss"

    with REGISTERED_ENVS[data["id"]].make(cfg=cfg) as env:
        recording = (
            nullcontext(None)
            if args.no_video
            else get_writer(
                str(output / "native.mp4"),
                fps=round(1 / env.step_dt),
                macro_block_size=None,
            )
        )
        with recording as writer:
            episode, timeline = _execute(env, args.mode, writer)
        _write_json(output / "runtime.json", episode)
        _write_json(output / "timeline.json", timeline)
        verify = _verify_settling if args.mode in _SETTLE_MODES else _verify
        report = verify(episode, timeline)
        report.update(
            deployment_id=data["id"],
            dexsim_engine=version("dexsim-engine"),
            offscreen_denoising=cfg.sim_cfg.render_cfg.denoising.offscreen,
        )
        _write_json(output / "report.json", report)
        print(json.dumps(report, indent=2), flush=True)
    return 0
