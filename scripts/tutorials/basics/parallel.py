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

"""Issue four different flange targets in a single batched call."""

from __future__ import annotations

import torch

from embodichain.lab.sim import SimulationManager
from scripts.tutorials.basics.reach import reach
from scripts.tutorials.basics.robot import add_arm
from scripts.tutorials.basics.scene import add_tabletop, make_sim


def main() -> None:
    """Build one target row per arena using local coordinates."""
    sim = make_sim(count=4)
    try:
        cube = add_tabletop(sim)
        robot = add_arm(sim)
        sim.prepare()
        # Set each cube independently, then measure the settled centres.
        poses = cube.get_local_pose().clone()
        poses[:, 1] = torch.linspace(-0.1, 0.1, sim.num_envs)
        cube.set_local_pose(poses)
        sim.update(step=100)
        targets = cube.get_local_pose()[:, :3].clone()
        print("Cube centres (m)", targets)
        targets[:, 2] += 0.25
        reach(sim, robot, targets)
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    main()
