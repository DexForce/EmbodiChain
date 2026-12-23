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

"""Capture an RGB image and a metric depth array from a fixed camera."""

from __future__ import annotations

import numpy as np
from PIL import Image

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.sensors import CameraCfg
from embodichain.lab.sim.shapes import CubeCfg

TABLE_Z = 0.40
SIDE = 0.05

TABLE_CFG = RigidObjectCfg(
    uid="table",
    body_type="static",
    shape=CubeCfg(
        size=[1.2, 1.0, 0.04],
        visual_material=VisualMaterialCfg(base_color=[0.08, 0.18, 0.26, 1.0]),
    ),
    init_pos=[0.3, 0.0, TABLE_Z - 0.02],
    attrs=RigidBodyPhysicsCfg(
        material_props=NewtonRigidBodyMaterialCfg(dynamic_friction=0.1)
    ),
)
CUBE_CFG = RigidObjectCfg(
    uid="cube",
    body_type="dynamic",
    shape=CubeCfg(
        size=[SIDE] * 3,
        visual_material=VisualMaterialCfg(base_color=[0.95, 0.22, 0.03, 1.0]),
    ),
    init_pos=[0.5, 0.1, TABLE_Z + 0.20],
)


def main() -> None:
    """Capture both channels at the same simulation step."""
    sim_cfg = SimulationManagerCfg(
        headless=True,
        startup_summary="off",
        enable_ground_plane=False,
        physics_cfg=NewtonPhysicsCfg(
            device="cpu", physics_dt=0.01, use_cuda_graph=False
        ),
        render_cfg=RenderCfg(renderer="hybrid"),
    )
    with SimulationManager(sim_cfg) as sim:
        sim.add_rigid_object(cfg=TABLE_CFG)
        sim.add_rigid_object(cfg=CUBE_CFG)
        sim.prepare()
        camera = sim.add_sensor(
            sensor_cfg=CameraCfg(
                uid="overview",
                width=640,
                height=480,
                intrinsics=(480.0, 480.0, 320.0, 240.0),
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=[0.74, -0.33, 0.73],
                    target=[0.50, 0.10, 0.425],
                    up=[0.0, 0.0, 1.0],
                ),
                enable_color=True,
                enable_depth=True,
            )
        )
        sim.update(step=100)
        # Publish the settled poses to the headless renderer before capturing.
        sim.render_camera_group([camera.group_id])
        camera.update(fetch_only=True)
        frame = camera.get_data()
        rgb = frame["color"][0, ..., :3].cpu().numpy()
        depth = frame["depth"][0].cpu().numpy()
        Image.fromarray(rgb).save("tabletop.png")
        np.save("depth.npy", depth)
        print("Saved tabletop.png and depth.npy", rgb.shape, depth.shape)


if __name__ == "__main__":
    main()
