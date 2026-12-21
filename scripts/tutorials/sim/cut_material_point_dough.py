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

"""Measure conservation of material during the packaged W1 bread-cutting task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from embodichain.lab.gym.envs.demo import execute_demo_episode
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import discover_task_packages
from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.sensors import CameraCfg
from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config


def main() -> None:
    """Compare the mass and geometry before and after the knife traverses the loaf."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-damage", action="store_true")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--frames-dir", type=Path)
    args = parser.parse_args()
    discover_task_packages()
    path = resolve_config_path(
        "embodichain/extensions/tasks/configs/tasks/manipulation/cut_bread/task.w1_v030.yaml",
        base_dir=Path(__file__).parent,
    )
    deployment = load_config(path)
    cfg = config_to_cfg(deployment, source_path=path)
    cfg.sim_cfg.headless = args.headless
    cfg.sim_cfg.render_cfg.renderer = (
        "no-render" if args.headless and not args.frames_dir else "rt"
    )
    cfg.init_rollout_buffer = False
    cfg.filter_dataset_saving = True
    if args.no_damage:
        bread = next(obj for obj in cfg.deformable_object if obj.uid == "bread")
        bread.model.cohesion = {**bread.model.cohesion, "damage_band": 0.0}

    env = gym.make(deployment["id"], cfg=cfg).unwrapped
    try:
        env.reset()
        sim = env.sim
        material = sim.get_deformable_object("bread").data.entities[0]
        if not args.headless:
            sim.open_viewer()
        if args.frames_dir:
            from PIL import Image

            args.frames_dir.mkdir(parents=True, exist_ok=True)
            camera = sim.add_sensor(
                sensor_cfg=CameraCfg(
                    uid="cut",
                    width=640,
                    height=480,
                    intrinsics=(490.0, 490.0, 320.0, 240.0),
                    extrinsics=CameraCfg.ExtrinsicsCfg(
                        eye=[0.90, -0.58, 1.15],
                        target=[0.54, -0.24, 0.90],
                        up=[0.0, 0.0, 1.0],
                    ),
                    enable_color=True,
                )
            )
        records = []

        def measure() -> None:
            positions = material.get_particle_positions().numpy()
            mass = np.reciprocal(material.get_inverse_masses().numpy()).sum()
            records.append(
                dict(
                    step=sim.physics_step_index,
                    particles=len(positions),
                    mass=float(mass),
                    span_m=np.ptp(positions, axis=0).tolist(),
                )
            )
            if args.frames_dir:
                sim.render_camera_group([camera.group_id])
                camera.update(fetch_only=True)
                pixels = camera.get_data()["color"][0, :, :, :3].cpu().numpy()
                Image.fromarray(pixels).save(
                    args.frames_dir / f"frame_{len(records):04d}.png"
                )

        def observe(active: tuple[bool, ...], action: Any, observation: Any) -> None:
            if sim.physics_step_index % 2 == 0 and (args.frames_dir or args.trace):
                measure()

        measure()
        result = execute_demo_episode(env, step_observer=observe)
        if records[-1]["step"] != sim.physics_step_index:
            measure()
        print("Before", records[0])
        print("After", records[-1])
        print("Cut accepted", result.all_success)
        if args.trace:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            args.trace.write_text(json.dumps(records, indent=2) + "\n")
    finally:
        env.close(exit_process=False)
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    main()
