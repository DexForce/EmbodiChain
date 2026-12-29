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

"""Lighting, follow camera and optional video output for the RP1 carry."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from embodichain.lab.sim.cfg import LightCfg, RenderCfg

if TYPE_CHECKING:
    from embodichain.lab.sim import SimulationManager

__all__: list[str] = []

RESOLUTION = (1280, 720)
VIDEO_FPS = 50
_CAMERA_OFFSET = (1.18, -2.18, 0.42)
_STEP_CAMERA_OFFSET = (1.36, -2.51, 0.48)
_RP_STEP_CAMERA_OFFSET = (1.65, -1.73, 0.49)


def render_cfg() -> RenderCfg:
    """Select the RGB renderer for the carrying scene."""
    return RenderCfg(renderer="fast-rt", spp=8)


def add_lighting(sim: SimulationManager) -> None:
    """Declare the two studio lights before the World is prepared."""
    for name, direction, intensity in (
        ("key", (-0.52, 0.46, -0.71), 3.0),
        ("fill", (0.38, -0.46, -0.80), 0.9),
    ):
        sim.add_light(
            LightCfg(
                uid=name,
                light_type="direction",
                direction=direction,
                intensity=intensity,
            )
        )


class CarryView:
    """Follow measured root motion on a prepared RP1 World."""

    def __init__(
        self,
        sim: SimulationManager,
        stack: ExitStack,
        *,
        scenario: str,
        rp_hand_step: bool,
        start_z: float,
        viewer: bool,
        video_path: Path | None,
    ) -> None:
        from dexsim import spawn

        self.sim = sim
        self.scenario = scenario
        self.rp_hand_step = rp_hand_step
        self.start_z = start_z
        stem = scenario.replace("-", "_")
        resolution = RESOLUTION
        self.video = None
        self.display = None
        if viewer:
            from embodichain.lab.visualization._camera_viewer import SceneViewer

            self.display = SceneViewer(*resolution, title="EmbodiChain Playground")
            stack.callback(self.display.close)
        # The source platform's projected edges give a roughly 865 px focal
        # length at this resolution. Allow some margin around the box.
        step_intrinsics = (
            np.array([[830.0, 0.0, 640.0], [0.0, 830.0, 360.0], [0.0, 0.0, 1.0]])
            if rp_hand_step
            else None
        )
        self.camera = sim.spawn_result.add_camera(
            spawn.CameraDesc(
                name=f"{stem}_camera",
                resolution=resolution,
                fov=None if rp_hand_step else 70.0,
                intrinsic=step_intrinsics,
            )
        )
        self.camera.open_camera()
        if video_path is not None:
            import imageio.v2 as imageio

            self.video = stack.enter_context(
                imageio.get_writer(
                    video_path,
                    fps=VIDEO_FPS,
                    codec="libx264",
                    pixelformat="yuv420p",
                    quality=8,
                    ffmpeg_log_level="error",
                )
            )

    def show(self, root: np.ndarray, seconds: float) -> bool:
        """Present a frame and return whether the viewer remains open."""
        camera, display = self.camera, self.display
        if display is not None and not display.poll():
            return False
        if self.rp_hand_step:
            center = np.array(
                [
                    0.28 + 0.66 * root[0],
                    0.60 * root[1] - 0.26,
                    0.76 + 0.90 * max(root[2] - self.start_z, 0.0),
                ]
            )
            camera_offset = _RP_STEP_CAMERA_OFFSET
        elif self.scenario == "step-up":
            center = np.array(
                [
                    0.18 + 0.55 * root[0],
                    0.60 * root[1],
                    0.72 + 0.44 * max(root[2] - self.start_z, 0.0),
                ]
            )
            camera_offset = _STEP_CAMERA_OFFSET
        else:
            center = np.array([root[0] + 0.10, root[1], 0.69])
            camera_offset = _CAMERA_OFFSET
        eye = center + camera_offset
        if display is not None:
            eye = display.eye(eye, center)
        camera.look_at(
            eye.tolist(),
            center.tolist(),
            [0, 0, 1],
        )
        self.sim.sync_render_state()
        camera.render()
        rgb = np.array(camera.get_rgb_map(), copy=True)[..., :3]
        if np.issubdtype(rgb.dtype, np.floating):
            rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        if self.video is not None:
            self.video.append_data(rgb)
        if display is not None:
            display.show(seconds, rgb)

        return True
