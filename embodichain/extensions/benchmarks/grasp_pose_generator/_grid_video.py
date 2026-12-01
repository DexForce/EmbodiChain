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

"""Synchronized native RGB capture and MP4 encoding for a physical grasp grid."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import TYPE_CHECKING, BinaryIO, Self, cast

import numpy as np

if TYPE_CHECKING:
    import torch

    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.affordance.grasp.grasp_validation import _GraspStation
    from embodichain.lab.sim.cfg import RenderCfg
    from embodichain.lab.sim.sensors import Camera, CameraCfg

__all__ = []

TILE_SIZE = 64
FPS = 25
_STRIDE = 4  # The benchmark advances its shared PhysX clock at 100 Hz.


def recording_render_cfg() -> RenderCfg:
    """Configure FastRT with DLAA at the native resolution of each offscreen view."""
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


def add_recording_table(sim: SimulationManager, side: int, spacing: float) -> None:
    """Add a shared visible tabletop and directional light to the recording scene."""
    from embodichain.lab.sim.cfg import LightCfg, VisualObjectCfg
    from embodichain.lab.sim.material import VisualMaterialCfg
    from embodichain.lab.sim.shapes import CubeCfg

    extent = side * spacing + 1.0
    sim.add_visual_object(
        VisualObjectCfg(
            uid="grid_table",
            shape=CubeCfg(
                size=(extent, extent, 0.1),
                visual_material=VisualMaterialCfg(
                    base_color=[0.10, 0.15, 0.19, 1.0], roughness=1.0, metallic=0.0
                ),
            ),
            init_pos=(0.0, 0.0, -0.05),
        )
    )
    sim.add_light(
        LightCfg(
            uid="grid_light",
            light_type="direction",
            direction=(-0.4, 0.7, -1.0),
            intensity=3.0,
        )
    )


def _bounds(station: _GraspStation) -> torch.Tensor:
    """Bound the physical target in the shared arena frame."""
    import torch

    pose = station.obj.get_local_pose(to_matrix=True)[0]
    lower, upper = [], []
    for shape in station.shapes:
        transform = pose @ shape.local_pose
        rotation, center = transform[:3, :3], transform[:3, 3]
        if shape.vertices is not None and len(shape.vertices):
            vertices = shape.vertices @ rotation.T + center
            lo, hi = torch.aminmax(vertices, dim=0)
        else:
            if shape.half_extents is not None:
                extent = rotation.abs() @ shape.half_extents
            else:
                extent = (shape.radius or 0.0) + rotation[:, 2].abs() * (
                    shape.half_height or 0.0
                )
            lo, hi = center - extent, center + extent
        lower.append(lo)
        upper.append(hi)
    return torch.stack((torch.stack(lower).amin(0), torch.stack(upper).amax(0)))


def _camera_configs(stations: Mapping[int, _GraspStation]) -> dict[int, CameraCfg]:
    import torch

    from embodichain.lab.sim.sensors import CameraCfg

    boxes = torch.stack([_bounds(s) for s in stations.values()]).cpu().numpy()
    direction = np.array([0.54, -0.71, 0.45])
    direction /= np.linalg.norm(direction)
    configs = {}
    for (index, station), (lower, upper) in zip(stations.items(), boxes, strict=True):
        mount = np.array([*station._mount_xy, 0.0])
        center = (lower + upper) / 2
        # An unsettled target may fall out of the station before cameras attach.
        if not np.isfinite(center).all() or np.max(np.abs(center - mount)) > 1:
            center = lower = upper = mount + [0, 0, 0.05]
        target = center + [0, 0, 0.07]
        distance = max(0.50, float(np.linalg.norm(upper - lower)) * 1.6 + 0.24)
        configs[index] = CameraCfg(
            uid=f"grid_rgb_{index}",
            width=TILE_SIZE,
            height=TILE_SIZE,
            intrinsics=(66.0, 66.0, 31.5, 31.5),
            near=0.01,
            far=distance + 0.8,
            extrinsics=CameraCfg.ExtrinsicsCfg(
                eye=tuple(target + distance * direction), target=tuple(target)
            ),
        )
    return configs


def grid_video_info(path: Path) -> tuple[int, int]:
    """Verify the grid MP4 format and return the image side in pixels and frame count."""
    entries = "codec_name,width,height,pix_fmt,avg_frame_rate,nb_frames,nb_read_packets"
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets"]
    command += [
        "-of",
        "json",
        "-show_entries",
        f"stream={entries}",
        str(path.resolve()),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    try:
        stream = json.loads(result.stdout)["streams"][0]
        size, frames = stream["width"], int(stream["nb_frames"])
        if (
            result.returncode == 0
            and not result.stderr.strip()
            and stream["codec_name"] == "h264"
            and stream["pix_fmt"] == "yuv420p"
            and stream["avg_frame_rate"] == f"{FPS}/1"
            and size == stream["height"]
            and size > 0
            and size % TILE_SIZE == 0
            and int(stream["nb_read_packets"]) == frames
            and frames > 0
        ):
            return size, frames
    except (IndexError, KeyError, TypeError, ValueError):
        pass
    raise ValueError(
        f"Invalid grasp grid video {path}: {result.stderr.strip() or 'unexpected stream metadata'}"
    )


class GridVideo:
    """Record a grid page at 25 fps with one 64-pixel square view per station.

    Create one context per fresh simulation scene. Call :meth:`step` after each
    trial physics step. Inactive stations remain visible and empty slots are black.
    """

    def __init__(
        self,
        sim: SimulationManager,
        stations: Mapping[int, _GraspStation],
        side: int,
        path: Path,
    ) -> None:
        if side < 1 or any(i < 0 or i >= side * side for i in stations):
            raise ValueError("Station indices must be inside a positive square grid.")
        self._sim = sim
        self._stations = stations
        self._side = side
        self._path = path
        self._ticks = self._frames = 0
        self._stack = ExitStack()
        self._views: list[tuple[Camera, torch.Tensor]] = []
        self._group_ids: list[int] = []
        self._image: torch.Tensor | None = None
        self._stream: BinaryIO | None = None

    @property
    def frames(self) -> int:
        """Return the number of RGB frames submitted to this clip."""
        return self._frames

    def __enter__(self) -> Self:
        import torch

        from embodichain.lab.sim.sensors import Camera

        if self._image is not None:
            raise RuntimeError("The grid video context is already active.")
        with ExitStack() as attaching:
            attaching.callback(self._clear_buffers)
            size = self._side * TILE_SIZE
            self._image = torch.zeros(
                (size, size, 3), dtype=torch.uint8, device=self._sim.device
            )
            configs = _camera_configs(self._stations) if self._stations else {}
            if configs:
                self._sim._plan_camera_groups(list(configs.values()))
            for index, cfg in configs.items():
                camera = cast(Camera, self._sim.add_sensor(cfg))
                attaching.callback(self._sim.remove_asset, cfg.uid)
                row, col = divmod(index, self._side)
                tile = self._image.narrow(0, row * TILE_SIZE, TILE_SIZE).narrow(
                    1, col * TILE_SIZE, TILE_SIZE
                )
                self._views.append((camera, tile))
            self._group_ids = sorted(
                {g for cam, _ in self._views for g in cam.group_ids}
            )
            self._stack = attaching.pop_all()
        return self

    @contextmanager
    def _encode(self) -> Iterator[BinaryIO]:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self._path.parent) as temp:
            staged = Path(temp) / "clip.mp4"
            size = self._side * TILE_SIZE
            command = ["ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo"]
            command += ["-pixel_format", "rgb24", "-video_size", f"{size}x{size}"]
            command += ["-framerate", str(FPS), "-i", "pipe:0", "-an"]
            command += [
                "-c:v",
                "libx264",
                "-threads",
                "4",
                "-preset",
                "veryfast",
                "-crf",
                "18",
            ]
            command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(staged)]
            encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
            assert encoder.stdin is not None
            try:
                yield encoder.stdin
                encoder.stdin.close()
                if encoder.wait() != 0 or grid_video_info(staged) != (
                    size,
                    self.frames,
                ):
                    raise RuntimeError(
                        f"Could not encode {self.frames} frames to {self._path}"
                    )
                staged.replace(self._path)
            finally:
                if encoder.poll() is None:
                    encoder.kill()
                with suppress(BrokenPipeError):
                    encoder.stdin.close()
                encoder.wait()

    def step(self) -> None:
        """Capture every fourth completed physics step on the shared scene clock."""
        if self._image is None:
            raise RuntimeError("Enter the grid video context before stepping.")
        self._ticks += 1
        if self._ticks % _STRIDE or not self._views:
            return
        self._sim.render_camera_group(self._group_ids)
        for camera, tile in self._views:
            camera.update(fetch_only=True)
            tile.copy_(camera.get_data()["color"][0, ..., :3])
        if self._stream is None:
            self._stream = self._stack.enter_context(self._encode())
        self._stream.write(self._image.cpu().numpy())
        self._frames += 1

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stack.__exit__(exc_type, exc_value, traceback)

    def _clear_buffers(self) -> None:
        self._views.clear()
        self._image = None
        self._stream = None


def concatenate_grid_videos(paths: list[Path], output: Path) -> None:
    """Stream-copy compatible page clips in order and verify the total frame count."""
    if not paths:
        raise ValueError("Supply at least one recorded grid clip.")
    dimensions, counts = zip(*(grid_video_info(p) for p in paths), strict=True)
    if len(set(dimensions)) != 1:
        raise ValueError("Grid clips have different image dimensions.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp)
        names = []
        for index, path in enumerate(paths):
            # Fixed basenames keep ffconcat safe for paths containing spaces or quotes.
            link = folder / f"clip-{index}.mp4"
            try:
                os.link(path.resolve(strict=True), link)
            except OSError:
                shutil.copyfile(path, link)
            names.append(f"file '{link.name}'\n")
        playlist = folder / "clips.ffconcat"
        playlist.write_text("".join(names), encoding="utf-8")
        staged = folder / "grid.mp4"
        command = ["ffmpeg", "-v", "error", "-nostdin", "-f", "concat", "-safe", "1"]
        command += [
            "-i",
            str(playlist),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(staged),
        ]
        subprocess.run(command, check=True)
        if grid_video_info(staged) != (dimensions[0], sum(counts)):
            raise RuntimeError(
                "Merged video does not contain the expected grid frames."
            )
        staged.replace(output)
