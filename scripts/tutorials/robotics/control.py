# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

from embodichain.extensions.robots import FrankaCfg
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.shapes import CubeCfg

TABLE_Z = 0.40
SIDE = 0.05

TABLE_CFG = RigidObjectCfg(
    uid="table",
    body_type="static",
    shape=CubeCfg(size=[1.2, 1.0, 0.04]),
    init_pos=[0.3, 0.0, TABLE_Z - 0.02],
    attrs=RigidBodyPhysicsCfg(
        material_props=NewtonRigidBodyMaterialCfg(dynamic_friction=0.1)
    ),
)
CUBE_CFG = RigidObjectCfg(
    uid="cube",
    body_type="dynamic",
    shape=CubeCfg(size=[SIDE] * 3),
    init_pos=[0.5, 0.1, TABLE_Z + 0.20],
)


def main() -> None:
    """Run the joint response experiment on one arm."""
    sim_cfg = SimulationManagerCfg(
        headless=True,
        startup_summary="off",
        enable_ground_plane=False,
        physics_cfg=NewtonPhysicsCfg(
            device="cpu", physics_dt=0.01, use_cuda_graph=False
        ),
        render_cfg=RenderCfg(renderer="no-render"),
    )
    with SimulationManager(sim_cfg) as sim:
        sim.add_rigid_object(cfg=TABLE_CFG)
        sim.add_rigid_object(cfg=CUBE_CFG)

        robot_cfg = FrankaCfg.from_dict(
            {"arm_model": "panda", "init_pos": [0.0, 0.0, TABLE_Z]}
        )
        # The low-torque wrist needs gentler drives than the first four joints.
        robot_cfg.joint_drive_props.stiffness = {
            "Joint[1-4]": 10000.0,
            "Joint[5-7]": 1000.0,
        }
        robot_cfg.joint_drive_props.damping = {
            "Joint[1-4]": 1000.0,
            "Joint[5-7]": 100.0,
        }
        robot = sim.add_robot(cfg=robot_cfg)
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
            print(
                f"Step {step}: target={target[0, 0]:.3f}, measured={measured:.3f} rad"
            )


if __name__ == "__main__":
    main()
