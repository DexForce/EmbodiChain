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

"""Run only the PickUp segment of the SO101 Follower workbench task."""

from __future__ import annotations

import argparse
from importlib.resources import files
from pathlib import Path

from embodichain.lab.gym.envs.demo import execute_demo_episode
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import REGISTERED_ENVS
from embodichain.lab.sim import SimulationManager
from embodichain.utils import set_seed
from embodichain.utils.utility import load_config
from examples.sim.task_program.recovery._grasp_cache import prepare_initial_grasps

__all__ = ["main"]


def main() -> int:
    """Pick up the cube and verify that it stays lifted for two more seconds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run without a viewer.")
    args = parser.parse_args()

    path = Path(
        str(
            files("embodichain.extensions.tasks.configs").joinpath(
                "tasks",
                "manipulation",
                "repeated_pick_place",
                "task.so101_follower.dexuni.yaml",
            )
        )
    )
    data = load_config(path)
    # Put the cube on the arm's centreline so the five-axis arm can approach
    # it vertically. Keep the deployment's grasp policy and lift requirements.
    cube_cfg = next(obj for obj in data["rigid_object"] if obj["uid"] == "cube")
    cube_cfg["init_pos"][1] = 0.0
    set_seed(data["seed"])
    data["headless"] = args.headless
    cfg = config_to_cfg(data, source_path=path)
    if args.headless:
        cfg.sim_cfg.render_cfg.renderer = "no-render"
    cfg.init_rollout_buffer = cfg.record_trajectory = False
    cfg.filter_dataset_saving = True

    # Keep the task's own PickUp policy and lift validator, skipping Place and repeats.
    program = cfg.task_program
    pick = next(
        segment for segment in program.program.body.items if segment.name == "pick_cube"
    )
    program.program = pick
    program.instruction = pick.instruction

    env = REGISTERED_ENVS[data["id"]].make(cfg=cfg)
    try:
        env.reset(seed=data["seed"], options={"save_data": False})
        if not args.headless:
            env.sim.viewer.set_look_at([0.47, -0.42, 0.36], [0.14, 0, 0.19], [0, 0, 1])
        prepare_initial_grasps(env)
        cube = env.sim.get_rigid_object("cube")
        start_z = cube.get_local_pose()[0, 2].item()
        result = execute_demo_episode(env)
        if not result.completed:
            print(f"SO101 PickUp failed: {result.terminal_reason}")
            return 1

        for _ in range(round(2.0 / env.step_dt)):
            env.sim.update(step=cfg.sim_steps_per_control)
        lift = cube.get_local_pose()[0, 2].item() - start_z
        minimum = pick.validators[0].minimum_lift
        print(
            f"SO101 PickUp after 2 s: {lift * 1000:.1f} mm (minimum {minimum * 1000:.1f} mm)"
        )
        return 0 if lift >= minimum else 1
    finally:
        env.close(exit_process=False)
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    raise SystemExit(main())
