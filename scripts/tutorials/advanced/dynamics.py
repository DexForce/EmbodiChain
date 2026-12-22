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

"""Fit a free-flight model and roll it past the first impact."""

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


def main() -> None:
    """Estimate a vertical velocity increment from the first ten steps."""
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
        cube = sim.add_rigid_object(cfg=CUBE_CFG)
        sim.prepare()
        dt = sim.sim_config.physics_dt
        heights, speeds = [], []
        for _ in range(41):
            heights.append(cube.get_local_pose()[0, 2].item())
            speeds.append(cube.body_state[0, 9].item())
            sim.update(step=1)

    # Fit the constant term of v[t+1] = v[t] + delta_v by least squares.
    delta_v = torch.diff(torch.tensor(speeds[:11])).mean().item()
    print(f"Estimated acceleration: {delta_v/dt:.3f} m/s²")
    height, speed = heights[10], speeds[10]
    for step in range(11, len(heights)):
        speed += delta_v
        height += speed * dt
        if step % 5 == 0:
            print(
                f"Step {step}: measured {heights[step]:.3f} m, predicted {height:.3f} m, error {abs(height-heights[step]):.3f} m"
            )


if __name__ == "__main__":
    main()
