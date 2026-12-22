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
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.objects import RigidObject
from embodichain.lab.sim.shapes import CubeCfg
from embodichain.lab.visualization import VisualizationCfg

TABLE_Z = 0.4
SIDE = 0.05
# Contact time constant (seconds) and damping ratio for the two drop experiments.
DROP_SOLREF = (0.0021, 2.0)


def make_sim(
    count: int = 1,
    renderer: str = "no-render",
    *,
    physics: NewtonPhysicsCfg | None = None,
) -> SimulationManager:
    """Create a headless simulation, defaulting to a 100 Hz CPU clock.

    Args:
        count: Number of independent arenas.
        renderer: Use Hybrid for RGB-D or OfflineRT for recording.
        physics: Optional physics configuration for the CUDA experiment.

    Returns:
        A headless manager that owns the scene for this exercise.
    """
    return SimulationManager(
        SimulationManagerCfg(
            headless=True,
            startup_summary="off",
            enable_ground_plane=False,
            num_envs=count,
            arena_space=2.0,
            physics_cfg=physics
            or NewtonPhysicsCfg(
                physics_dt=0.01,
                device="cpu",
                use_cuda_graph=False,
                solver_cfg={"solver_type": "dexuni"},
            ),
            render_cfg=RenderCfg(renderer=renderer),
            visualization=VisualizationCfg(),
        )
    )


def add_table(
    sim: SimulationManager, *, solref: tuple[float, float] | None = None
) -> None:
    """Centre the slab half its thickness below the tabletop."""
    sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid="table",
            body_type="static",
            attrs=RigidBodyPhysicsCfg(
                material_props=NewtonRigidBodyMaterialCfg(
                    dynamic_friction=0.1, solref=solref
                )
            ),
            shape=CubeCfg(
                size=[1.2, 1.0, 0.04],
                visual_material=VisualMaterialCfg(base_color=[0.08, 0.18, 0.26, 1.0]),
            ),
            init_pos=[0.3, 0.0, TABLE_Z - 0.02],
        )
    )


def add_tabletop(
    sim: SimulationManager, *, solref: tuple[float, float] | None = None
) -> RigidObject:
    """Give both faces of the contact pair the same optional response."""
    add_table(sim, solref=solref)
    cube_attrs = RigidBodyPhysicsCfg()
    if solref is not None:
        cube_attrs.material_props = NewtonRigidBodyMaterialCfg(solref=solref)
    return sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid="cube",
            body_type="dynamic",
            attrs=cube_attrs,
            shape=CubeCfg(
                size=[SIDE] * 3,
                visual_material=VisualMaterialCfg(base_color=[0.95, 0.22, 0.03, 1.0]),
            ),
            init_pos=[0.5, 0.1, TABLE_Z + 0.2],
        )
    )


def main() -> None:
    """Declare all bodies before preparing the simulation."""
    with make_sim() as sim:
        cube = add_tabletop(sim, solref=DROP_SOLREF)
        sim.prepare()
        print(f"Initial height: {cube.get_local_pose()[0, 2].item():.3f} m")
        sim.update(step=100)
        print(f"Final height: {cube.get_local_pose()[0, 2].item():.3f} m")
        print(f"Expected height: {TABLE_Z + SIDE / 2:.3f} m")


if __name__ == "__main__":
    main()
