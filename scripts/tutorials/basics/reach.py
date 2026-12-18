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

"""Position the flange above the settled cube using inverse kinematics."""

from __future__ import annotations

import torch

from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.objects import Robot
from scripts.tutorials.basics.robot import add_arm
from scripts.tutorials.basics.scene import add_tabletop, make_sim


def reach(sim: SimulationManager, robot: Robot, xyz: torch.Tensor) -> None:
    """Keep the initial flange orientation and change only its translation."""
    joints = robot.get_joint_ids("arm")
    seed = robot.get_qpos()[:, joints]
    target = robot.compute_fk(qpos=seed, name="arm", to_matrix=True).clone()
    target[:, :3, 3] = xyz
    success, angles = robot.compute_ik(pose=target, joint_seed=seed, name="arm")
    if not success.all():
        raise RuntimeError(f"Unreachable target. IK success by arena: {success}")
    robot.set_qpos(qpos=angles, joint_ids=joints, target=True)
    sim.update(step=150)
    measured = robot.compute_fk(
        qpos=robot.get_qpos()[:, joints], name="arm", to_matrix=True
    )
    error = torch.linalg.vector_norm(measured[:, :3, 3] - xyz, dim=1)
    print("Target (m)", xyz)
    print("Measured flange (m)", measured[:, :3, 3])
    print("Position error (mm)", 1000 * error)


def main() -> None:
    """Ask for 25 cm of clearance above the cube centre."""
    sim = make_sim()
    try:
        cube = add_tabletop(sim)
        robot = add_arm(sim)
        sim.prepare()
        sim.update(step=100)
        centre = cube.get_local_pose()[:, :3]
        reach(sim, robot, centre + torch.tensor([0.0, 0.0, 0.25]))
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    main()
