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

"""Compare a free hinge with a one-joint robot built from the same URDF."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    RobotCfg,
)

START = -0.70  # radians from vertical
TARGET = 0.70

HINGE_CFG = ArticulationCfg(
    uid="pendulum",
    root_props=ArticulationRootPropertiesCfg(fixed_base=True),
    init_pos=(-0.30, 0.0, 0.40),
    init_qpos=[START],
    asset_physics_mode="overlay",
    joint_drive_props=JointDrivePropertiesCfg(drive_type="none"),
)
ROBOT_CFG = RobotCfg(
    uid="robot",
    root_props=ArticulationRootPropertiesCfg(fixed_base=True),
    init_pos=(0.30, 0.0, 0.40),
    init_qpos=[START],
    joint_drive_props=JointDrivePropertiesCfg(
        drive_type="force", stiffness=12.0, damping=0.75
    ),
)


def main() -> None:
    """Release both links and command only the robot."""
    sim_cfg = SimulationManagerCfg(
        headless=True,
        startup_summary="off",
        enable_ground_plane=False,
        physics_cfg=NewtonPhysicsCfg(device="cuda:0", physics_dt=0.01),
        render_cfg=RenderCfg(renderer="no-render"),
    )
    with TemporaryDirectory() as folder, SimulationManager(sim_cfg) as sim:
        # Write the embedded model so the lesson also runs as a single download.
        model = Path(folder) / "lever.urdf"
        model.write_text(URDF, encoding="utf-8")

        hinge = sim.add_articulation(cfg=HINGE_CFG.replace(fpath=str(model)))
        robot = sim.add_robot(cfg=ROBOT_CFG.replace(fpath=str(model)))
        sim.prepare()

        # Rows are arenas and columns are joints. Each model has one joint.
        command = torch.tensor([[TARGET]], device=sim.device)
        robot.set_qpos(qpos=command, target=True)
        for step in range(0, 201, 20):
            if step:
                sim.update(step=20)
            free = hinge.get_qpos()[0, 0].item()
            driven = robot.get_qpos()[0, 0].item()
            print(f"Step {step:3d}  passive {free:+.3f} rad  robot {driven:+.3f} rad")


# The centre of mass lies below the pivot. Gravity pulls the lever towards zero.
URDF = """<robot name="lever">
  <link name="mount">
    <visual>
      <origin xyz="0 0.04 0"/>
      <geometry><box size="0.15 0.04 0.08"/></geometry>
      <material name="steel"><color rgba="0.16 0.31 0.42 1"/></material>
    </visual>
    <visual>
      <origin xyz="0 0 0" rpy="1.5708 0 0"/>
      <geometry><cylinder radius="0.019" length="0.058"/></geometry>
      <material name="axle"><color rgba="0.65 0.75 0.82 1"/></material>
    </visual>
  </link>
  <link name="arm">
    <inertial>
      <origin xyz="0 0 -0.15"/>
      <mass value="0.4"/>
      <inertia ixx="0.00303" ixy="0" ixz="0" iyy="0.00308" iyz="0" izz="0.00011"/>
    </inertial>
    <visual>
      <origin xyz="0 0 -0.15"/>
      <geometry><box size="0.05 0.03 0.30"/></geometry>
      <material name="orange"><color rgba="0.95 0.22 0.03 1"/></material>
    </visual>
    <collision>
      <origin xyz="0 0 -0.15"/>
      <geometry><box size="0.05 0.03 0.30"/></geometry>
    </collision>
  </link>
  <joint name="pivot" type="revolute">
    <parent link="mount"/><child link="arm"/>
    <axis xyz="0 -1 0"/>
    <limit lower="-1.4" upper="1.4" effort="20" velocity="30"/>
    <dynamics damping="0.04"/>
  </joint>
</robot>
"""


if __name__ == "__main__":
    main()
