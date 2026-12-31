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

"""Recover a dropped upper block and finish the packaged two-block stack."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from importlib.metadata import version
from importlib.resources import files
import json
import os
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from embodichain.lab.gym.envs import EmbodiedEnv

__all__ = ["main"]

_SEED = 7
_OPEN_COMMANDS = 20
_MIN_DROP_M = 0.05


def _execute(
    env: EmbodiedEnv, *, fail_grasp: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Disturb the right gripper once during the measured upper-block transfer."""
    from tensordict import TensorDict

    from embodichain.lab.gym.envs.demo import execute_demo_episode
    from embodichain.lab.gym.envs.types import ControllerAction
    from examples.sim.atomic_skill.dynamic_obstacle_recovery import (
        _command_eef_positions,
    )

    lower = env.sim.get_rigid_object("block_1")
    upper = env.sim.get_rigid_object("block_2")
    if lower is None or upper is None:
        raise RuntimeError("The stack deployment requires both blocks.")
    hand_ids = env.robot.get_joint_ids("right_eef")
    opened = env.robot.get_qpos("right_eef", target=True).clone()
    initial_upper = float(upper.get_local_pose()[0, 2])
    original_step = env.step
    start = env.sim.simulation_time
    recorded: list[dict[str, Any]] = []
    paths: dict[str, list[list[float]]] = {}
    injection = None
    opening_steps = 0

    def step(action: ControllerAction, **kwargs: Any) -> Any:
        nonlocal injection, opening_steps
        bridge = env._active_task_program_bridge
        runtime = None if bridge is None else bridge._runtime
        call = None if runtime is None else runtime._active_call
        recovery = None if runtime is None else runtime._active_recovery_item
        command = action.metadata.get("bridge_action_kind") == "runtime_command"
        phase = (
            runtime._last_sent_command_phase()
            if command and runtime is not None
            else None
        )
        aid = None if call is None else call.semantic_id
        role = None if recovery is None else recovery.role.value
        label = role or aid
        if (
            phase is not None
            and label in ("place", "reacquire", "retry_reacquired")
            and label not in paths
        ):
            path = _command_eef_positions(
                env.robot,
                runtime._require_runner().session.active_commands,
                control_part="right_arm",
            )
            paths[label] = path[0].cpu().tolist()
        if (
            fail_grasp
            and injection is None
            and aid == "place"
            and role is None
            and phase is not None
            and phase[0] == "approach"
            and phase[2] >= 8
        ):
            xyz = upper.get_local_pose()[0, :3]
            if float(xyz[2]) - initial_upper >= _MIN_DROP_M:
                injection = {
                    "step": len(recorded) + 1,
                    "time_s": env.sim.simulation_time - start,
                    "upper_xyz_m": xyz.cpu().tolist(),
                    "phase": phase[0],
                }
                opening_steps = _OPEN_COMMANDS
        if recovery is not None or aid != "place":
            opening_steps = 0
        forced_open = opening_steps > 0
        if forced_open:
            value = action.value.clone()
            if isinstance(value, TensorDict):
                value["qpos"][:, hand_ids] = opened
                if "qvel" in value.keys():
                    value["qvel"][:, hand_ids] = 0.0
            else:
                value[:, hand_ids] = opened
            action = ControllerAction(value, action.metadata)
            opening_steps -= 1
        result = original_step(action, **kwargs)
        recorded.append(
            {
                "time_s": env.sim.simulation_time - start,
                "upper_xyz_m": upper.get_local_pose()[0, :3].cpu().tolist(),
                "lower_xyz_m": lower.get_local_pose()[0, :3].cpu().tolist(),
                "tcp_xyz_m": env.robot.compute_fk(
                    qpos=env.robot.get_qpos("right_arm"),
                    name="right_arm",
                    to_matrix=True,
                )[0, :3, 3]
                .cpu()
                .tolist(),
                "call": aid,
                "phase": None if phase is None else phase[0],
                "role": role,
                "forced_open": forced_open,
            }
        )
        return result

    env.step = step
    try:
        episode = execute_demo_episode(env).to_metadata()
    finally:
        env.step = original_step
    return episode, {"injection": injection, "steps": recorded, "paths": paths}


def _verify(
    episode: dict[str, Any], timeline: dict[str, Any], mode: str
) -> dict[str, Any]:
    accepted = mode != "disabled"
    if episode["success"] != [accepted]:
        raise RuntimeError(f"Unexpected stack acceptance: {episode['terminal_reason']}")
    if len(episode["segments"]) != 2:
        raise RuntimeError("The example did not reach the stacking segment.")
    pick, place = episode["segments"]
    if pick["validator_accepted"] != [True] or place["validator_accepted"] != [
        accepted
    ]:
        raise RuntimeError("Incorrect measured lift or stack validator result.")
    metadata = place["metadata"]
    trace = metadata["runtime"]
    (original,) = trace["calls"]
    recovery_calls = trace["workflow_recoveries"]
    injection = timeline["injection"]
    fall_m = None
    milestones = {}
    if mode == "baseline":
        if injection is not None or recovery_calls:
            raise RuntimeError("The undisturbed stack used recovery.")
    else:
        loss = next(
            (
                event
                for event in original["events"]
                if event["kind"] == "held_object_lost"
            ),
            None,
        )
        if injection is None or loss is None or original["status"] != "failed":
            raise RuntimeError("The original Place did not report measured grip loss.")
        milestones["loss"] = loss["timestamp"]
        falls = [
            sample["upper_xyz_m"][2]
            for sample in timeline["steps"]
            if sample["time_s"] > injection["time_s"]
            and (sample["role"] is None or sample["role"] == "reacquire")
        ]
        fall_m = injection["upper_xyz_m"][2] - min(falls)
        if fall_m < _MIN_DROP_M:
            raise RuntimeError(f"The upper block fell only {fall_m:.3f} m.")
        roles = [(item["role"], item["call"]["semantic_id"]) for item in recovery_calls]
        if accepted and roles != [("reacquire", "pick"), ("retry_reacquired", "place")]:
            raise RuntimeError(f"Expected a workflow Pick and Place, observed {roles}.")
        if not accepted and recovery_calls:
            raise RuntimeError("Recovery ran with zero workflow budget.")
        for item in recovery_calls:
            if not any(
                detail["boundary"] == {"kind": "terminal"}
                and detail["decision"]["success_mask"] == [True]
                for detail in item["call"]["effects"]
            ):
                raise RuntimeError("A recovery invocation failed its measured effect.")
            milestones[item["role"]] = next(
                event["timestamp"]
                for event in item["call"]["events"]
                if event["kind"] == "skill_completed"
            )
        if accepted:
            recovery_samples = [
                sample for sample in timeline["steps"] if sample["role"] == "reacquire"
            ]
            lifted = max(s["upper_xyz_m"][2] for s in recovery_samples) - min(
                s["upper_xyz_m"][2] for s in recovery_samples
            )
            if lifted < _MIN_DROP_M:
                raise RuntimeError("Recovery did not physically lift the upper block.")
    final = timeline["steps"][-1]
    difference = [
        a - b for a, b in zip(final["upper_xyz_m"], final["lower_xyz_m"], strict=True)
    ]
    return {
        "success": True,
        "episode_accepted": accepted,
        "mode": mode,
        "seed": _SEED,
        "dexsim_engine": version("dexsim-engine"),
        "workflow_budget": int(mode == "recover"),
        "injection": injection,
        "fall_m": fall_m,
        "milestones_s": milestones,
        "final_relative_xyz_m": difference,
        "physical_validators": metadata["validation"]["validators"],
        "control_time_s": final["time_s"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Record stack recovery or the matched fault with no recovery budget."""
    parser = argparse.ArgumentParser(
        prog="embodichain run-example sim/task_program/recovery stack",
        description=__doc__,
    )
    parser.add_argument(
        "--mode", choices=("recover", "disabled", "baseline"), default="recover"
    )
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Choose a new or empty output directory.")
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")

    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.gym.utils.registration import REGISTERED_ENVS
    from embodichain.lab.sim import VisualMaterialCfg
    from embodichain.utils.utility import load_config

    output.mkdir(parents=True, exist_ok=True)
    path = Path(
        str(
            files("embodichain.extensions.tasks.configs").joinpath(
                "tasks/manipulation/tableware/stack_blocks_two/task.dual_ur5_dh_pgi_140_80.yaml"
            )
        )
    )
    data = load_config(path)
    task = data["task_program"]
    selection = task["integration"]
    integration = load_config(path.parent / selection["component"])
    updates = selection["overrides"]
    integration["integration_id"] = updates["integration_id"]
    integration["requires"].update(updates["requires"])
    integration["profile"]["skill_options"]["pick"].update(
        updates["profile"]["skill_options"]["pick"]
    )
    integration["profile"]["effect_monitors"] = {
        name: {
            "monitor_id": "builtin.composite_effect",
            "revision": "1",
            "params": {"consecutive_samples": 5},
        }
        for name in ("pick", "place")
    }
    task["integration"] = {"inline": integration}
    from embodichain.utils.config_paths import resolve_component_path

    raw_policy = task["execution_policy"]
    policy_ref = raw_policy["component"] if isinstance(raw_policy, dict) else raw_policy
    policy = load_config(
        resolve_component_path(
            policy_ref, category="execution_policies", base_dir=path.parent
        )
    )
    if isinstance(raw_policy, dict):
        for section, overrides in raw_policy.get("overrides", {}).items():
            policy[section].update(overrides)
    policy.update(effect_assurance="verified")
    policy["workflow_recovery"]["max_recovery_attempts"] = int(args.mode == "recover")
    task["execution_policy"] = {"inline": policy}
    data.update(
        headless=True,
        enable_sensor=False,
        device="cuda:0",
        seed=_SEED,
        renderer="no-render" if args.no_video else "fast-rt",
    )
    cfg = config_to_cfg(data, source_path=path)
    cfg.filter_dataset_saving = True
    cfg.record_trajectory = False
    cfg.init_rollout_buffer = False
    cfg.events.random_light = None
    cfg.sim_cfg.width = 960
    cfg.sim_cfg.height = 540
    for block in cfg.rigid_object:
        color = (
            [0.04, 0.45, 0.82, 1.0]
            if block.uid == "block_1"
            else [0.96, 0.23, 0.05, 1.0]
        )
        block.shape.visual_material = VisualMaterialCfg(
            uid=f"{block.uid}_color", base_color=color
        )
    env = REGISTERED_ENVS[data["id"]].make(cfg=cfg)
    recording = False
    with env:
        env.reset(seed=_SEED)
        if not args.no_video:
            recording = env.sim.start_window_record(
                save_path=str(output / "native.mp4"),
                fps=18,
                max_memory=4500,
                look_at=((0.16, 1.04, 1.40), (0.77, 0.03, 1.0), (0.0, 0.0, 1.0)),
                use_sim_time=True,
            )
            if not recording:
                raise RuntimeError("Could not start the native stack recorder.")
        episode, timeline = _execute(env, fail_grasp=args.mode != "baseline")
        for name, value in (("timeline", timeline), ("runtime", episode)):
            (output / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")
        report = _verify(episode, timeline, args.mode)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
    if recording and not (output / "native.mp4").is_file():
        raise RuntimeError("The native recorder did not save the stack clip.")
    return 0
