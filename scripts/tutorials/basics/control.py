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

"""Compare a drive command with the measured joint angle over time."""

from __future__ import annotations

from embodichain.lab.sim import SimulationManager
from scripts.tutorials.basics.robot import add_arm
from scripts.tutorials.basics.scene import add_tabletop, make_sim


def move(sim: SimulationManager) -> None:
    """Rotate the first joint by a quarter radian."""
    add_tabletop(sim)
    robot = add_arm(sim)
    sim.prepare()
    joints = robot.get_joint_ids("arm")
    target = robot.get_qpos()[:, joints].clone()
    print("Initial angles (rad)", target)
    target[:, 0] += 0.25
    robot.set_qpos(qpos=target, joint_ids=joints, target=True)
    for step in range(0, 101, 20):
        if step:
            sim.update(step=20)
        measured = robot.get_qpos()[0, joints[0]].item()
        print(f"Step {step}: target={target[0,0]:.3f}, measured={measured:.3f} rad")


if __name__ == "__main__":
    sim = make_sim()
    try:
        move(sim)
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()
