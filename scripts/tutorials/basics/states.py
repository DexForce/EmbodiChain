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

"""Launch the cube, read its measured state and restore its starting pose."""

from __future__ import annotations

import torch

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
LAUNCH_SPEED = 0.4


def main() -> None:
    """Compare horizontal travel before contact with speed times duration."""
    sim_cfg = SimulationManagerCfg(
        headless=True,
        startup_summary="off",
        enable_ground_plane=False,
        physics_cfg=NewtonPhysicsCfg(device="cuda:0", physics_dt=0.01),
        render_cfg=RenderCfg(renderer="no-render"),
    )
    with SimulationManager(sim_cfg) as sim:
        sim.add_rigid_object(cfg=TABLE_CFG)
        cube = sim.add_rigid_object(cfg=CUBE_CFG)
        sim.prepare()

        start = cube.get_local_pose().clone()
        cube.set_velocity(
            lin_vel=torch.tensor([[LAUNCH_SPEED, 0.0, 0.0]], device=sim.device)
        )
        sim.update(step=10)
        dx = cube.get_local_pose()[0, 0] - start[0, 0]
        print(f"After {sim.simulation_time:.2f} s: dx = {dx.item():.3f} m")
        print("Linear velocity (m/s)", cube.body_state[0, 7:10])

        sim.reset_objects_state()
        print("Reset position (m)", cube.get_local_pose()[0, :3])
        print("Reset velocity (m/s)", cube.body_state[0, 7:10])
        print("Physics step", sim.physics_step_index)


if __name__ == "__main__":
    main()
