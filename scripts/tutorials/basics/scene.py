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
from embodichain.lab.sim.cfg import NewtonPhysicsCfg, RenderCfg, RigidObjectCfg
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.objects import RigidObject
from embodichain.lab.sim.shapes import CubeCfg
from embodichain.lab.visualization import VisualizationCfg

TABLE_Z = 0.4
SIDE = 0.05


def make_sim(count: int = 1, renderer: str = "no-render") -> SimulationManager:
    """Use a fixed 100 Hz clock. Only the camera lesson needs a renderer."""
    return SimulationManager(
        SimulationManagerCfg(
            headless=True,
            device="cpu",
            num_envs=count,
            arena_space=2.0,
            physics_dt=0.01,
            physics_cfg=NewtonPhysicsCfg(
                device="cpu", solver_cfg={"solver_type": "dexuni"}
            ),
            render_cfg=RenderCfg(renderer=renderer),
            visualization=VisualizationCfg(),
        )
    )


def add_tabletop(sim: SimulationManager) -> RigidObject:
    """Keep the surface at TABLE_Z in each arena's coordinates."""
    sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid="table",
            body_type="static",
            shape=CubeCfg(
                size=[1.2, 1.0, 0.04],
                visual_material=VisualMaterialCfg(base_color=[0.08, 0.18, 0.26, 1.0]),
            ),
            init_pos=[0.3, 0.0, TABLE_Z - 0.02],
        )
    )
    return sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid="cube",
            body_type="dynamic",
            shape=CubeCfg(
                size=[SIDE] * 3,
                visual_material=VisualMaterialCfg(base_color=[0.95, 0.22, 0.03, 1.0]),
            ),
            init_pos=[0.5, 0.1, TABLE_Z + 0.2],
        )
    )


def main() -> None:
    """Declare all bodies before preparing the simulation."""
    sim = make_sim()
    try:
        cube = add_tabletop(sim)
        sim.prepare()
        print("Initial height (m)", cube.get_local_pose()[0, 2].item())
        sim.update(step=100)
        print("Final height (m)", cube.get_local_pose()[0, 2].item())
        print("Expected height (m)", TABLE_Z + SIDE / 2)
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    main()
