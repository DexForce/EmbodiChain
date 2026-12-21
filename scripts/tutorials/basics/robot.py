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

"""Load the seven-joint Panda on the same table as the cube."""

from __future__ import annotations

from embodichain.extensions.robots import FrankaCfg
from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.objects import Robot
from scripts.tutorials.basics.scene import TABLE_Z, add_tabletop, make_sim


def add_arm(sim: SimulationManager) -> Robot:
    """Mount the bare arm with its base on the table."""
    cfg = FrankaCfg.from_dict({"arm_model": "panda", "init_pos": [0.0, 0.0, TABLE_Z]})
    # Use gentler drives on the low-torque wrist to limit overshoot on DexUni.
    cfg.joint_drive_props.stiffness = {"Joint[1-4]": 10000.0, "Joint[5-7]": 1000.0}
    cfg.joint_drive_props.damping = {"Joint[1-4]": 1000.0, "Joint[5-7]": 100.0}
    return sim.add_robot(cfg=cfg)


def main() -> None:
    """Read measured positions in the configured arm order."""
    sim = make_sim()
    try:
        add_tabletop(sim)
        robot = add_arm(sim)
        sim.prepare()
        joints = robot.get_joint_ids("arm")
        print("Arm joints", joints)
        print("Angles (rad)", robot.get_qpos()[:, joints])
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    main()
