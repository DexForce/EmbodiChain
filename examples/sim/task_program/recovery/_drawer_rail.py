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

"""Replan the drawer handle approach after a measured rail displacement."""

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
_RAIL_NAME = "cabinet_to_drawer"
_OPEN_GOAL_M = 0.26
_FAULT_RAIL_POSITION_M = _OPEN_GOAL_M
_REPLAN_THRESHOLD_M = _OPEN_GOAL_M * 0.91
_FAULT_AFTER_COMMANDS = 30


def _execute(env: EmbodiedEnv, mode: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Displace the native drawer joint before contact and record the response."""
    from embodichain.lab.gym.envs.demo import execute_demo_episode
    from embodichain.lab.gym.envs.types import ControllerAction
    from examples.sim.atomic_skill.dynamic_obstacle_recovery import (
        _command_eef_positions,
    )

    drawer = env.sim.get_articulation("drawer")
    cube = env.sim.get_rigid_object("cube")
    if drawer is None or cube is None:
        raise RuntimeError("The Drawer Storage scene is missing its drawer or cube.")
    rail = drawer.joint_names.index(_RAIL_NAME)
    original_step = env.step
    start = env.sim.simulation_time
    timeline: list[dict[str, Any]] = []
    plan_paths: list[dict[str, Any]] = []
    injection = None

    def step_with_disturbance(action: ControllerAction, **kwargs: Any) -> Any:
        nonlocal injection
        command = action.metadata.get("bridge_action_kind") == "runtime_command"
        bridge = env._active_task_program_bridge
        runtime = None if bridge is None else bridge._runtime
        active = None if runtime is None else runtime._active_call
        phase = (
            runtime._last_sent_command_phase()
            if command and runtime is not None
            else None
        )
        opening = (
            active is not None
            and active.semantic_id == "simulation.articulation_link_slide"
            and active.arguments.get("position") == _OPEN_GOAL_M
        )
        if opening and phase is not None:
            if len(plan_paths) < 1 + int(mode == "recover"):
                session = runtime._require_runner().session
                generation = session.plan_attempts[-1].attempt_generation
                if len(plan_paths) == generation:
                    points = _command_eef_positions(
                        env.robot, session.active_commands, control_part="arm"
                    )
                    plan_paths.append(
                        {
                            "generation": generation,
                            "time_s": env.sim.simulation_time - start,
                            "observed_rail_m": float(drawer.get_qpos()[0, rail]),
                            "tcp_xyz_m": points[0].cpu().tolist(),
                        }
                    )
            if (
                injection is None
                and phase[0] == "approach"
                and phase[2] >= _FAULT_AFTER_COMMANDS
            ):
                before = float(drawer.get_qpos()[0, rail])
                position = drawer.get_qpos().new_tensor([[_FAULT_RAIL_POSITION_M]])
                drawer.set_qpos(position, joint_ids=[rail], target=False)
                drawer.set_qvel(
                    position.new_zeros((1, 1)), joint_ids=[rail], target=False
                )
                injection = {
                    "step": len(timeline) + 1,
                    "time_s": env.sim.simulation_time - start,
                    "phase": phase[0],
                    "before_m": before,
                    "after_m": float(drawer.get_qpos()[0, rail]),
                }
        result = original_step(action, **kwargs)
        timeline.append(
            {
                "time_s": env.sim.simulation_time - start,
                "rail_m": float(drawer.get_qpos()[0, rail]),
                "call": None if active is None else active.semantic_id,
                "phase": None if phase is None else phase[0],
                "tcp_xyz_m": env.robot.compute_fk(
                    qpos=env.robot.get_qpos("arm"), name="arm", to_matrix=True
                )[0, :3, 3]
                .cpu()
                .tolist(),
                "cube_xyz_m": cube.get_local_pose()[0, :3].cpu().tolist(),
            }
        )
        return result

    env.step = step_with_disturbance
    try:
        episode = execute_demo_episode(env).to_metadata()
    finally:
        env.step = original_step
    return episode, {
        "injection": injection,
        "steps": timeline,
        "open_plans": plan_paths,
    }


def _verify(
    episode: dict[str, Any], timeline: dict[str, Any], mode: str
) -> dict[str, Any]:
    segments = episode["segments"]
    opening = segments[0]["metadata"]["runtime"]["calls"][0]
    events = opening["events"]
    replans = [record for record in events if record["kind"] == "replanned"]
    shifted = [record for record in events if record["kind"] == "dynamic_goal_changed"]
    passed = mode == "recover"
    if episode["success"] != [passed]:
        raise RuntimeError(
            f"Unexpected Drawer Storage acceptance: {episode['terminal_reason']}"
        )
    if passed and (
        len(segments) != 4
        or any(segment["validator_accepted"] != [True] for segment in segments)
    ):
        raise RuntimeError(
            "Opening, loading and closing must all pass the deployment validators."
        )
    injection = timeline["injection"]
    if (
        injection is None
        or injection["after_m"] - injection["before_m"] < _REPLAN_THRESHOLD_M
        or len(shifted) != 1
        or len(replans) != int(passed)
    ):
        raise RuntimeError(
            "Expected one measured handle shift and the configured replan result."
        )
    if passed and (
        len(timeline["open_plans"]) != 2
        or timeline["open_plans"][1]["observed_rail_m"] < _REPLAN_THRESHOLD_M
        or opening["plan_attempts"][1]["planner_diagnostics"]["metadata"][
            "joint_target"
        ]["already_satisfied"]
        != [True]
    ):
        raise RuntimeError(
            "The replacement plan did not recognize the satisfied rail target."
        )
    if not passed and (
        len(segments) != 1
        or not any(record["kind"] == "recovery_exhausted" for record in events)
    ):
        raise RuntimeError("The zero-budget run must stop before loading.")
    report = {
        "success": True,
        "episode_accepted": passed,
        "mode": mode,
        "seed": _SEED,
        "dexsim_engine": version("dexsim-engine"),
        "injection": timeline["injection"],
        "replan_budget": int(mode == "recover"),
        "replans": len(replans),
        "replan_time_s": replans[0]["timestamp"] if replans else None,
        "segments": [
            {
                "name": segment["name"],
                "validator_accepted": segment["validator_accepted"],
                "steps": segment["end_step"] - segment["start_step"],
            }
            for segment in segments
        ],
        "final_rail_m": timeline["steps"][-1]["rail_m"],
    }
    if passed:
        (opening_position,) = segments[0]["metadata"]["validation"]["validators"]
        report["measured_opening"] = opening_position["result"]
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Run one example policy against the packaged UR5 Drawer Storage task."""
    parser = argparse.ArgumentParser(
        prog="embodichain run-example sim/task_program/recovery drawer",
        description=__doc__,
    )
    parser.add_argument("--mode", choices=("recover", "disabled"), default="recover")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Choose a new or empty output directory.")
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")

    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.gym.utils.registration import REGISTERED_ENVS
    from embodichain.lab.sim import SimulationManager
    from embodichain.utils.utility import load_config

    output.mkdir(parents=True, exist_ok=True)
    path = Path(
        str(
            files("embodichain.extensions.tasks.configs").joinpath(
                "tasks/manipulation/drawer_storage/task.ur5.yaml"
            )
        )
    )
    declaration = load_config(path)
    task = declaration["task_program"]
    integration = load_config(path.parent / task["integration"])
    (slide,) = integration["runtime_services"]["registered_semantic_lowerers"]
    slide["target_pose_mode"] = "live"
    # Rest the detached handle on its back during labeling. The fingers need
    # clearance on the pull side, as in the standalone Slide example.
    grip = integration["runtime_services"]["grasp_pose_generator_overrides"]["eef"]
    grip.update(
        validation_support_up_axis=[0.0, -1.0, 0.0],
        validation_approach_directions=[[0.0, 0.0, -1.0]],
    )
    task["integration"] = {"inline": integration}
    selection = task["execution_policy"]
    policy = load_config(path.parent / selection["component"])
    for section, overrides in selection.get("overrides", {}).items():
        policy[section].update(overrides)
    policy["motion"]["ik_seed_mode"] = "sequential"
    policy["recovery"].update(
        max_replans=int(args.mode == "recover"),
        goal_translation_threshold=_REPLAN_THRESHOLD_M,
    )
    task["execution_policy"] = {"inline": policy}
    declaration.update(
        headless=True,
        enable_sensor=False,
        device="cpu",
        seed=_SEED,
        renderer="no-render" if args.no_video else "fast-rt",
    )
    cfg = config_to_cfg(declaration, source_path=path)
    cfg.filter_dataset_saving = True
    cfg.record_trajectory = False
    cfg.init_rollout_buffer = False
    cfg.sim_cfg.width = 960
    cfg.sim_cfg.height = 540
    env = REGISTERED_ENVS[declaration["id"]].make(cfg=cfg)
    recording = False
    try:
        env.reset(seed=_SEED)
        prepare_initial_grasps(env)
        if not args.no_video:
            recording = env.sim.start_window_record(
                save_path=str(output / "native.mp4"),
                fps=12,
                max_memory=6000,
                look_at=((-0.08, 1.46, 1.25), (-0.55, 0.16, 0.37), (0.0, 0.0, 1.0)),
                use_sim_time=True,
            )
            if not recording:
                raise RuntimeError("Could not start the native drawer recorder.")
        episode, timeline = _execute(env, args.mode)
        for name, value in (("runtime", episode), ("timeline", timeline)):
            (output / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")
        report = _verify(episode, timeline, args.mode)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        try:
            if recording:
                if env.sim.is_window_recording():
                    env.sim.stop_window_record()
                env.sim.wait_window_record_saves()
        finally:
            env.close(exit_process=False)
            SimulationManager.flush_cleanup_queue()
    if recording and not (output / "native.mp4").is_file():
        raise RuntimeError("The native recorder did not save the drawer clip.")
    return 0
