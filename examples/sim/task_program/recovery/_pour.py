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

"""Reduce the CobotMagic grip force and verify that Pour Water stops before pouring."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from importlib.metadata import version
from importlib.resources import files
import json
import math
import os
from pathlib import Path
from typing import Any

__all__ = ["main"]

_SEED = 0
_BOTTLE_MASS_KG = 0.25
_FAULT_EFFORT_N = 1.0
_CUP_LIMIT_M = 0.002


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the nominal control or the diagnosed one-newton fault."""
    parser = argparse.ArgumentParser(
        prog="embodichain run-example sim/task_program/recovery pour",
        description=__doc__,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--baseline", action="store_true", help="Keep the normal drive effort."
    )
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Choose a new or empty output directory.")
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")

    import torch

    from embodichain.lab.gym.envs.demo import execute_demo_episode
    from embodichain.lab.gym.envs.types import ControllerAction
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.gym.utils.registration import REGISTERED_ENVS
    from embodichain.lab.sim import SimulationManager
    from embodichain.utils.utility import load_config

    output.mkdir(parents=True, exist_ok=True)
    deployment = Path(
        str(
            files("embodichain.extensions.tasks.configs").joinpath(
                "tasks/manipulation/tableware/pour_water/task.cobotmagic.yaml"
            )
        )
    )
    data = load_config(deployment)
    data.update(headless=True, device="cuda:0", seed=_SEED)
    cfg = config_to_cfg(data, source_path=deployment)
    cfg.seed = _SEED
    cfg.filter_dataset_saving = True
    cfg.record_trajectory = False
    cfg.init_rollout_buffer = False
    cfg.sim_cfg.width = 1280
    cfg.sim_cfg.height = 720

    env = REGISTERED_ENVS[data["id"]].make(cfg=cfg)
    recording = False
    try:
        env.reset(seed=_SEED)
        bottle = env.sim.get_rigid_object("bottle")
        cup = env.sim.get_rigid_object("cup")
        if bottle is None or cup is None:
            raise RuntimeError("The deployed bottle or cup is missing.")
        mass = bottle.get_mass().clone()
        inertia = bottle.get_inertia().clone()
        bottle.set_mass(mass.new_full(mass.shape, _BOTTLE_MASS_KG))
        bottle.set_inertia(inertia * (_BOTTLE_MASS_KG / mass).reshape(-1, 1))

        joint_ids = env.robot.get_joint_ids("right_eef", remove_mimic=True)
        _, _, effort, *_ = env.robot.get_joint_drive(joint_ids=joint_ids)
        if not args.baseline:
            env.robot.set_joint_drive(
                max_effort=torch.full_like(effort, _FAULT_EFFORT_N),
                joint_ids=joint_ids,
            )
        _, _, effective, *_ = env.robot.get_joint_drive(joint_ids=joint_ids)
        if not args.baseline and not bool((effective == _FAULT_EFFORT_N).all()):
            raise RuntimeError("The intended right-gripper effort was not applied.")
        for _ in range(10):
            env.step(ControllerAction(value=env.robot.get_qpos(target=True)))

        initial_bottle, initial_cup = (
            obj.get_local_pose(to_matrix=True)[0].clone() for obj in (bottle, cup)
        )
        started = env.sim.simulation_time
        samples: list[dict[str, Any]] = []

        def observe(_active: tuple[bool, ...], _action: Any, _observation: Any) -> None:
            bottle_pose, cup_pose = (
                obj.get_local_pose(to_matrix=True)[0] for obj in (bottle, cup)
            )
            samples.append(
                {
                    "time_s": env.sim.simulation_time - started,
                    "bottle_lift_m": float(bottle_pose[2, 3] - initial_bottle[2, 3]),
                    "bottle_tilt_deg": math.degrees(
                        math.acos(
                            float(
                                (bottle_pose[:3, 2] @ initial_bottle[:3, 2]).clamp(
                                    -1.0, 1.0
                                )
                            )
                        )
                    ),
                    "cup_displacement_m": float(
                        torch.linalg.vector_norm(cup_pose[:3, 3] - initial_cup[:3, 3])
                    ),
                }
            )

        if not args.no_video:
            recording = env.sim.start_window_record(
                save_path=str(output / "native.mp4"),
                fps=24,
                max_memory=3000,
                look_at=((1.27, -1.05, 1.43), (0.49, -0.02, 1.0), (0.0, 0.0, 1.0)),
                use_sim_time=True,
            )
            if not recording:
                raise RuntimeError("Could not start the native video recorder.")
        episode = execute_demo_episode(env, step_observer=observe).to_metadata()
        _write_json(output / "runtime.json", episode)
        _write_json(output / "timeline.json", samples)

        attempted_calls = [
            call["semantic_id"]
            for segment in episode["segments"]
            for call in segment["metadata"].get("runtime", {}).get("calls", [])
        ]
        pour_attempted = "simulation.pour" in attempted_calls
        peak_cup_motion = max(sample["cup_displacement_m"] for sample in samples)
        peak_lift = max(sample["bottle_lift_m"] for sample in samples)
        peak_tilt = max(sample["bottle_tilt_deg"] for sample in samples)
        accepted = episode["success"] == [True]
        if args.baseline:
            passed = (
                accepted and pour_attempted and peak_lift >= 0.08 and peak_tilt >= 45.0
            )
        else:
            passed = (
                not accepted
                and not pour_attempted
                and episode["terminal_reason"] == "segment_validation_failed"
            )
        report = {
            "success": passed and peak_cup_motion <= _CUP_LIMIT_M,
            "mode": "baseline" if args.baseline else "low_grip_force",
            "episode_accepted": accepted,
            "terminal_reason": episode["terminal_reason"],
            "attempted_calls": attempted_calls,
            "deployment_id": data["id"],
            "dexsim_engine": version("dexsim-engine"),
            "seed": _SEED,
            "bottle_mass_kg": _BOTTLE_MASS_KG,
            "right_effort_n": effective[0].cpu().tolist(),
            "peak_cup_displacement_m": peak_cup_motion,
            "peak_bottle_lift_m": peak_lift,
            "peak_bottle_tilt_deg": peak_tilt,
            "control_steps": episode["lengths"][0],
        }
        _write_json(output / "report.json", report)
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
    return 0 if report["success"] else 1
