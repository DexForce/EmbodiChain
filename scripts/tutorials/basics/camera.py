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

"""Capture an RGB image and a metric depth array from a fixed camera."""

from __future__ import annotations

import numpy as np
from PIL import Image

from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.sensors import CameraCfg
from scripts.tutorials.basics.robot import add_arm
from scripts.tutorials.basics.scene import add_tabletop, make_sim


def main() -> None:
    """Capture both channels at the same simulation step."""
    sim = make_sim(renderer="hybrid")
    try:
        add_tabletop(sim)
        add_arm(sim)
        sim.prepare()
        camera = sim.add_sensor(
            sensor_cfg=CameraCfg(
                uid="overview",
                width=640,
                height=480,
                intrinsics=(480.0, 480.0, 320.0, 240.0),
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=[1.2, -0.9, 1.2], target=[0.24, 0.0, 0.56], up=[0.0, 0.0, 1.0]
                ),
                enable_color=True,
                enable_depth=True,
            )
        )
        sim.update(step=100)
        camera.update()
        frame = camera.get_data()
        rgb = frame["color"][0, ..., :3].cpu().numpy()
        depth = frame["depth"][0].cpu().numpy()
        Image.fromarray(rgb).save("tabletop.png")
        np.save("depth.npy", depth)
        print("Saved tabletop.png and depth.npy", rgb.shape, depth.shape)
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    main()
