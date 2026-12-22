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

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
import numpy as np
from pathlib import Path
from PIL import Image
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    UsdImportCfg,
    UsdSourceCfg,
    RenderCfg,
    DenoisingCfg,
    LightCfg,
)
from embodichain.lab.sim.sensors import CameraCfg
from embodichain.lab.visualization import VisualizationCfg


def main(root: Path) -> None:
    """Read the cup and tray bounding boxes from the native RT cameras."""
    with SimulationManager(
        SimulationManagerCfg(
            headless=True,
            enable_ground_plane=False,
            visualization=VisualizationCfg(backend="none"),
            render_cfg=RenderCfg(
                renderer="rt",
                spp=32,
                denoising=DenoisingCfg(window="off", offscreen="optix"),
                tone_mapping_enabled=True,
            ),
        )
    ) as sim:
        _capture(sim, root)


def _capture(sim: SimulationManager, root: Path) -> None:
    objects = sim.add_usd(
        UsdImportCfg(
            name="home",
            source=UsdSourceCfg(file_path=str(root / "run/scene/scene.usdz")),
        )
    )
    sim.add_light(LightCfg(uid="key", init_pos=(0.2, -1, 2.45), intensity=23))
    a = sim.add_sensor(
        CameraCfg(
            uid="workstation",
            enable_mask=True,
            width=640,
            height=480,
            intrinsics=(560, 560, 320, 240),
            extrinsics=CameraCfg.ExtrinsicsCfg(
                eye=(1.33, -1.23, 1.58), target=(0.53, 0.02, 0.76)
            ),
        )
    )
    b = sim.add_sensor(
        CameraCfg(
            uid="room",
            width=800,
            height=450,
            intrinsics=(426, 426, 400, 225),
            extrinsics=CameraCfg.ExtrinsicsCfg(
                eye=(-2.25, -1.60, 1.65), target=(0.65, 0.1, 1.0)
            ),
        )
    )
    sim.prepare()
    for camera, name in ((a, "task-view"), (b, "room-rt")):
        camera.update()
        Image.fromarray(camera.get_data()["color"][0, :, :, :3].cpu().numpy()).save(
            root / (name + ".png")
        )
    mask = a.get_data()["mask"][0].detach().cpu().numpy().squeeze()
    bounds = {}
    for path, obj in objects.items():
        uid = path.rsplit("/", 1)[-1]
        if uid in {"cup", "tray"}:
            y, x = np.nonzero(
                np.isin(mask, obj.get_render_ids().cpu().numpy().flatten())
            )
            if len(x) == 0:
                raise ValueError(f"{uid} not visible")
            bounds[uid] = [
                int(x.min() * 1000 / 640),
                int(y.min() * 1000 / 480),
                int((x.max() + 1) * 1000 / 640),
                int((y.max() + 1) * 1000 / 480),
            ]
    (root / "observation.json").write_text(json.dumps(bounds))
    for name, obj in objects.items():
        print(name, type(obj).__name__, obj.get_local_pose())
    objects = obj = camera = a = b = None


if __name__ == "__main__":
    main(Path(sys.argv[1]))
