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

from __future__ import annotations

import argparse
import time
import numpy as np
import torch

from IPython import embed

from embodichain.lab.sim.objects import Robot
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg
from embodichain.extensions.robots import DexforceW1Cfg
from embodichain.lab.visualization import (
    VisualizationCfg,
    add_viser_args_to_parser,
    visualization_cfg_from_args,
)


def main(visualization: VisualizationCfg | None = None) -> None:
    # Set print options for better readability
    np.set_printoptions(precision=5, suppress=True)
    torch.set_printoptions(precision=5, sci_mode=False)

    # Initialize simulation
    device = "cpu"
    with SimulationManager(
        SimulationManagerCfg(
            physics_cfg=NewtonPhysicsCfg(),
            headless=False,
            device=device,
            width=2200,
            height=1200,
            visualization=visualization or VisualizationCfg(),
        )
    ) as sim:
        _simulate(sim)


def _simulate(sim: SimulationManager) -> None:

    robot: Robot = sim.add_robot(cfg=DexforceW1Cfg.from_dict({"uid": "dexforce_w1"}))
    sim.prepare()
    arm_name = "left_arm"
    # Set initial joint positions for left arm
    qpos_fk_list = [
        torch.tensor([[0.0, 0.0, 0.0, -np.pi / 2, 0.0, 0.0, 0.0]], dtype=torch.float32),
    ]
    robot.set_qpos(qpos_fk_list[0], joint_ids=robot.get_joint_ids(arm_name))

    sim.update(step=round(0.5 / sim.sim_config.physics_dt))

    fk_xpos_batch = torch.cat(qpos_fk_list, dim=0)

    fk_xpos_list = robot.compute_fk(qpos=fk_xpos_batch, name=arm_name, to_matrix=True)

    start_time = time.time()
    res, ik_qpos = robot.compute_ik(
        pose=fk_xpos_list,
        name=arm_name,
        # joint_seed=qpos_fk_list[0],
        return_all_solutions=True,
    )
    end_time = time.time()
    print(
        f"Batch IK computation time for {len(fk_xpos_list)} poses: {end_time - start_time:.6f} seconds"
    )

    if ik_qpos.dim() == 3:
        first_solutions = ik_qpos[:, 0, :]
    else:
        first_solutions = ik_qpos
    robot.set_qpos(first_solutions, joint_ids=robot.get_joint_ids(arm_name))

    ik_xpos_list = robot.compute_fk(qpos=first_solutions, name=arm_name, to_matrix=True)

    print("fk_xpos_list: ", fk_xpos_list)
    print("ik_xpos_list: ", ik_xpos_list)

    sim.update(step=round(1.0 / sim.sim_config.physics_dt))
    sim.capture_visualization(force=True)
    embed(
        header="Test SRSSolver example. Physics is paused; call sim.update(step=N) to advance. Press Ctrl+D to exit."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_viser_args_to_parser(parser)
    main(visualization=visualization_cfg_from_args(parser.parse_args()))
