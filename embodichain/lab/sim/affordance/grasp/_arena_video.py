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

"""Offscreen, arena-local RGB capture during physical grasp labeling."""

from __future__ import annotations

import math
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, BinaryIO, cast

import torch

if TYPE_CHECKING:
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.cfg import RenderCfg
    from embodichain.lab.sim.sensors import Camera

__all__: list[str] = []

TILE_SIZE = 128
FPS = 25


def recording_render_cfg() -> RenderCfg:
    """Configure FastRT for offscreen arena RGB at the native tile resolution."""
    from embodichain.lab.sim.cfg import DenoisingCfg, DLSSCfg, RenderCfg

    return RenderCfg(
        renderer="fast-rt",
        dlss=DLSSCfg(
            dlss_quality=5, frame_time_delta_ms=1000 / FPS, tiled_overscan_pixels=0
        ),
        denoising=DenoisingCfg(offscreen="dlss", window="off"),
        spp=4,
        min_bounces=1,
        max_bounces=2,
    )


class _ArenaVideo:
    """Stream row-major arena images to the encoder on the validation clock."""

    def __init__(
        self, sim: SimulationManager, camera: Camera, stream: BinaryIO
    ) -> None:
        from .grasp_validation import DT

        self._sim = sim
        self._camera = camera
        self._stream = stream
        self._stride = round(1 / (FPS * DT))
        self._ticks = 0
        self.frames = 0
        self.active_rows = sim.num_envs
        self._side = math.isqrt(sim.num_envs - 1) + 1
        pixels = self._side * TILE_SIZE
        self._image = torch.zeros(
            (pixels, pixels, 3), dtype=torch.uint8, device=sim.device
        )
        self._tiles = self._image.view(
            self._side, TILE_SIZE, self._side, TILE_SIZE, 3
        ).transpose(1, 2)
        self._previous_rows = self.active_rows

    def step(self) -> None:
        """Capture after each fourth 10 ms physics step, hiding padded candidates."""
        self._ticks += 1
        if self._ticks % self._stride:
            return
        if not 0 <= self.active_rows <= self._sim.num_envs:
            raise ValueError("active_rows must be within the validation arena count")
        self._sim.render_camera_group(list(self._camera.group_ids))
        self._camera.update(fetch_only=True)
        images = self._camera.get_data()["color"][..., :3]
        if self.active_rows < self._previous_rows:
            self._image.zero_()
        self._previous_rows = self.active_rows
        rows, tail = divmod(self.active_rows, self._side)
        count = rows * self._side
        if rows:
            self._tiles[:rows].copy_(images[:count].unflatten(0, (rows, self._side)))
        if tail:
            self._tiles[rows, :tail].copy_(images[count : count + tail])
        self._stream.write(self._image.cpu().numpy())
        self.frames += 1


@contextmanager
def record_arena_video(sim: SimulationManager, path: Path) -> Iterator[_ArenaVideo]:
    """Attach one native camera per arena and publish the finished H.264 mosaic.

    Enter after preparing the validation scene. Set `active_rows` before each
    candidate batch and call `step()` following each completed physics step.
    A failed recording leaves any previously completed file at its destination.
    """
    from embodichain.lab.sim.sensors import Camera, CameraCfg

    size = (math.isqrt(sim.num_envs - 1) + 1) * TILE_SIZE
    cfg = CameraCfg(
        uid="grasp_label_rgb",
        width=TILE_SIZE,
        height=TILE_SIZE,
        intrinsics=(128.0, 128.0, 63.5, 63.5),
        near=0.01,
        far=3.0,
        extrinsics=CameraCfg.ExtrinsicsCfg(
            eye=(0.38, -0.45, 0.30), target=(0, 0, 0.09)
        ),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "recording.mp4"
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{size}x{size}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(staged),
        ]
        # One logical CameraCfg creates an ordered native view on each arena root.
        camera = cast(Camera, sim.add_sensor(cfg))
        try:
            encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
            assert encoder.stdin is not None
            try:
                video = _ArenaVideo(sim, camera, encoder.stdin)
                yield video
                if not video.frames:
                    raise RuntimeError("No grasp trial frames were available to record")
                encoder.stdin.close()
                if encoder.wait() != 0:
                    raise RuntimeError(
                        f"FFmpeg could not encode the arena video for {path}"
                    )
            finally:
                if encoder.poll() is None:
                    encoder.kill()
                with suppress(BrokenPipeError):
                    encoder.stdin.close()
                encoder.wait()
        finally:
            sim.remove_asset(cfg.uid)
        staged.replace(path)
