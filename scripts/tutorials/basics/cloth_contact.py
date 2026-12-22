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

"""Catch a rigid ball with a flexible sheet and measure the sag."""

from __future__ import annotations

import numpy as np

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    MassPropertiesCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    SurfaceDeformableObjectCfg,
    SurfaceDeformablePhysicsCfg,
    SurfaceElementPropertiesCfg,
    TriangleSurfaceModelCfg,
)
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.shapes import MeshCfg, SphereCfg

HEIGHT = 0.30  # height of the pinned edges in metres
MASS = 0.15  # ball mass in kilograms
RADIUS = 0.065
BALL = RigidObjectCfg(
    uid="ball",
    body_type="dynamic",
    shape=SphereCfg(
        radius=RADIUS,
        visual_material=VisualMaterialCfg(base_color=[0.99, 0.24, 0.035, 1.0]),
    ),
    init_pos=[0.0, 0.0, HEIGHT + 0.24],
    attrs=RigidBodyPhysicsCfg(mass_props=MassPropertiesCfg(mass=MASS)),
)


def sheet_config() -> SurfaceDeformableObjectCfg:
    """Split the grid into two triangles per cell and pin the two short edges."""
    x, y = np.meshgrid(np.linspace(-0.30, 0.30, 31), np.linspace(-0.18, 0.18, 19))
    vertices = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    ids = np.arange(x.size, dtype=np.int32).reshape(x.shape)
    a, b = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel()
    c, d = ids[1:, :-1].ravel(), ids[1:, 1:].ravel()
    faces = np.column_stack((a, b, d, a, d, c)).reshape(-1, 3)
    # Zero clears the active flag. The two outer columns stay in place.
    flags = np.ones(x.shape, dtype=np.int32)
    flags[:, [0, -1]] = 0
    return SurfaceDeformableObjectCfg(
        uid="sheet",
        init_pos=(0.0, 0.0, HEIGHT),
        particle_radius=0.006,
        particle_flags=flags.ravel(),
        model=TriangleSurfaceModelCfg(
            shape=MeshCfg(
                vertices=vertices,
                triangles=faces,
                visual_material=VisualMaterialCfg(base_color=[0.015, 0.62, 0.62, 1.0]),
            ),
            attrs=SurfaceDeformablePhysicsCfg(
                density=0.30,
                surface_props=SurfaceElementPropertiesCfg(
                    tri_ke=1000.0,
                    tri_ka=1000.0,
                    tri_kd=0.01,
                    edge_ke=0.001,
                    edge_kd=0.001,
                ),
            ),
        ),
    )


def main() -> None:
    """Measure the motion of the ball and the deflection of the sheet."""
    sim_cfg = SimulationManagerCfg(
        headless=True,
        startup_summary="off",
        enable_ground_plane=False,
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=0.01,
            solver_cfg={"solver_type": "dexuni", "kernel": "composed"},
        ),
        render_cfg=RenderCfg(renderer="no-render"),
    )
    with SimulationManager(sim_cfg) as sim:
        ball = sim.add_rigid_object(cfg=BALL)
        sheet = sim.add_deformable_object(cfg=sheet_config())
        sim.prepare()
        print("Kernel", sim.spawn_result.get_solver_diagnostics()["kernel"])

        # The single arena is at the world origin. Read both objects at the same step.
        for step in range(0, 101, 5):
            if step:
                sim.update(step=5)
            centre_z = ball.get_local_pose()[0, 2]
            node_z = sheet.data.nodal_pos_w[0, :, 2]
            sag = HEIGHT - node_z.min()
            print(
                f"Step {step:3d}  ball centre {centre_z.item():.3f} m  "
                f"cloth sag {1000 * sag.item():.1f} mm"
            )


if __name__ == "__main__":
    main()
