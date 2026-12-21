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

from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.cfg import (
    MassPropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.objects import RigidObject
from embodichain.lab.sim.shapes import CubeCfg, SphereCfg

from scripts.tutorials.basics.scene import SIDE, TABLE_Z, add_table, make_sim


def add_body(
    sim: SimulationManager,
    name: str,
    shape: CubeCfg | SphereCfg,
    y: float,
    friction: float,
    mass: float = 0.10,
) -> RigidObject:
    """Give each body its own lane, mass in kg and sliding friction."""
    return sim.add_rigid_object(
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
    )


def add_bodies(sim: SimulationManager) -> list[RigidObject]:
    """Keep mass fixed, change friction first and then change the shape."""
    add_table(sim)
    smooth = VisualMaterialCfg(base_color=[0.02, 0.62, 0.54, 1.0])
    rough = VisualMaterialCfg(base_color=[0.97, 0.23, 0.04, 1.0])
    ball = VisualMaterialCfg(base_color=[0.97, 0.66, 0.04, 1.0])
    return [
        add_body(
            sim, "smooth", CubeCfg(size=[SIDE] * 3, visual_material=smooth), -0.15, 0.05
        ),
        add_body(
            sim, "rough", CubeCfg(size=[SIDE] * 3, visual_material=rough), 0.0, 0.8
        ),
        add_body(
            sim, "ball", SphereCfg(radius=SIDE / 2, visual_material=ball), 0.15, 0.8
        ),
    ]


def launch(bodies: list[RigidObject]) -> None:
    """Give all three objects the same starting speed."""
    for body in bodies:
        body.set_velocity(lin_vel=torch.tensor([[0.8, 0.0, 0.0]]))


def main() -> None:
    """Change one property at a time and compare displacement in metres."""
    with make_sim() as sim:
        bodies = add_bodies(sim)
        sim.prepare()
        launch(bodies)
        sim.update(step=50)
        for body in bodies:
            x = body.get_local_pose()[0, 0].item()
            print(f"{body.uid}: {body.get_mass().item():.2f} kg, travelled {x:.3f} m")


if __name__ == "__main__":
    main()
