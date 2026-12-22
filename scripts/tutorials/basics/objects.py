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

"""Compare the sliding and rolling distances of three rigid bodies."""

from __future__ import annotations

import torch

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    MassPropertiesCfg,
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.shapes import CubeCfg, SphereCfg

TABLE_Z = 0.40
SIDE = 0.05

TABLE_CFG = RigidObjectCfg(
    uid="table",
    body_type="static",
    shape=CubeCfg(size=[1.2, 1.0, 0.04]),
    init_pos=[0.3, 0.0, TABLE_Z - 0.02],
    attrs=RigidBodyPhysicsCfg(
        material_props=NewtonRigidBodyMaterialCfg(dynamic_friction=0.1),
    ),
)

# Each lane has a name, shape, Y coordinate (m), friction and mass (kg).
LANES = [
    ("smooth", CubeCfg(size=[SIDE] * 3), -0.15, 0.05, 0.10),
    ("rough", CubeCfg(size=[SIDE] * 3), 0.00, 0.80, 0.10),
    ("ball", SphereCfg(radius=SIDE / 2), 0.15, 0.80, 0.10),
]
BODY_CFGS = [
    RigidObjectCfg(
        uid=name,
        body_type="dynamic",
        shape=shape,
        init_pos=[0.0, y, TABLE_Z + SIDE / 2],
        attrs=RigidBodyPhysicsCfg(
            mass_props=MassPropertiesCfg(mass=mass),
            material_props=NewtonRigidBodyMaterialCfg(dynamic_friction=friction),
        ),
    )
    for name, shape, y, friction, mass in LANES
]
LAUNCH_SPEED = 0.8


def main() -> None:
    """Compare two sliding cubes and a rolling ball after half a second."""
    sim_cfg = SimulationManagerCfg(
        headless=True,
        startup_summary="off",
        enable_ground_plane=False,
        physics_cfg=NewtonPhysicsCfg(device="cuda:0", physics_dt=0.01),
        render_cfg=RenderCfg(renderer="no-render"),
    )
    with SimulationManager(sim_cfg) as sim:
        sim.add_rigid_object(cfg=TABLE_CFG)
        bodies = [sim.add_rigid_object(cfg=cfg) for cfg in BODY_CFGS]
        sim.prepare()

        for body in bodies:
            body.set_velocity(
                lin_vel=torch.tensor([[LAUNCH_SPEED, 0.0, 0.0]], device=sim.device)
            )
        sim.update(step=50)
        for body in bodies:
            x = body.get_local_pose()[0, 0].item()
            print(f"{body.uid}: {body.get_mass().item():.2f} kg, travelled {x:.3f} m")


if __name__ == "__main__":
    main()
