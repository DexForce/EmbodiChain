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

"""Drop a cube on a table and measure the height of its centre."""

from __future__ import annotations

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
# Contact time constant (s) and damping ratio on both sides of the contact.
DROP_SOLREF = (0.0021, 2.0)

TABLE_CFG = RigidObjectCfg(
    uid="table",
    body_type="static",
    shape=CubeCfg(size=[1.2, 1.0, 0.04]),
    init_pos=[0.3, 0.0, TABLE_Z - 0.02],
    attrs=RigidBodyPhysicsCfg(
        material_props=NewtonRigidBodyMaterialCfg(
            dynamic_friction=0.1, solref=DROP_SOLREF
        ),
    ),
)
CUBE_CFG = RigidObjectCfg(
    uid="cube",
    body_type="dynamic",
    shape=CubeCfg(size=[SIDE] * 3),
    init_pos=[0.5, 0.1, TABLE_Z + 0.20],
    attrs=RigidBodyPhysicsCfg(
        material_props=NewtonRigidBodyMaterialCfg(solref=DROP_SOLREF),
    ),
)


def main() -> None:
    """Measure the height of the cube before and after one second."""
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
        print(f"Initial height: {cube.get_local_pose()[0, 2].item():.3f} m")
        sim.update(step=100)
        print(f"Final height: {cube.get_local_pose()[0, 2].item():.3f} m")
        print(f"Expected height: {TABLE_Z + SIDE / 2:.3f} m")


if __name__ == "__main__":
    main()
