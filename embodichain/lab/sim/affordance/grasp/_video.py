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

"""Record a single batch of cached grasp poses in independent validation arenas."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import math
from pathlib import Path
import subprocess
from typing import TYPE_CHECKING, cast

import torch

from embodichain.lab.sim.cfg import DenoisingCfg, DLSSCfg, RenderCfg
from embodichain.lab.sim.sensors import Camera, CameraCfg
from embodichain.toolkits.graspkit.pg_grasp._ranking import _closing_axis_deviation
from .config import _tcp_approach_min_cosine
from .grasp_validation import GraspValidator
from .labeling import _label_scene_inputs

if TYPE_CHECKING:
    from embodichain.lab.sim.atomic_skills._grasp_selection import _GraspApproach

__all__ = ["ARENAS", "record_grasp_video"]

_SIDE, _TILE, _FPS = 8, 128, 25
ARENAS = _SIDE**2


@dataclass
class _VideoFilter:
    grasp_from_tcp: torch.Tensor
    deviation_angle: float
    alignment_angle: float | None
    approaches: list[_GraspApproach]

    def add_approach(self, query: _GraspApproach) -> None:
        """Share a single direction check across repeated Task Program calls."""
        if not any(
            existing.tcp_tolerance_deg == query.tcp_tolerance_deg
            and existing.link_local == query.link_local
            and torch.equal(existing.directions, query.directions)
            for existing in self.approaches
        ):
            self.approaches.append(query)

    def select(
        self,
        poses: torch.Tensor,
        placements: torch.Tensor,
        limit: int,
        *,
        contact_pose: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return matching cache indices in file order for the actual replay placements."""
        rotation = poses[:, :3, :3]
        if rotation.dtype != torch.float64:
            rotation = rotation.float()
        placement_rotation = placements[..., :3, :3].to(rotation)
        world_tcp = placement_rotation @ rotation
        world_contact = (
            world_tcp @ self.grasp_from_tcp[:3, :3].to(rotation).T
            if contact_pose is None
            else placement_rotation @ contact_pose[:, :3, :3].to(rotation)
        )
        closing = torch.nn.functional.normalize(world_contact[:, :, 0], dim=-1)
        contact_z = torch.nn.functional.normalize(world_contact[:, :, 2], dim=-1)
        tcp_z = torch.nn.functional.normalize(world_tcp[:, :, 2], dim=-1)
        accepted = torch.zeros(len(poses), dtype=torch.bool, device=poses.device)
        for query in self.approaches:
            min_cosine = _tcp_approach_min_cosine(query.tcp_tolerance_deg)
            directions = torch.nn.functional.normalize(
                query.directions.reshape(-1, 3).to(rotation), dim=-1
            )
            for direction in directions:
                if query.link_local:
                    direction = placement_rotation @ direction
                match = (tcp_z * direction).sum(-1) >= min_cosine
                match &= (
                    _closing_axis_deviation(closing, direction) <= self.deviation_angle
                )
                if self.alignment_angle is not None:
                    match &= (contact_z * direction).sum(-1) >= math.cos(
                        self.alignment_angle
                    )
                accepted |= match
        return torch.where(accepted)[0][:limit]


def _tile_frame(colors: torch.Tensor, active_rows: int) -> torch.Tensor:
    """Lay out one RGB view per arena in row order and blank unused tiles."""
    frame = (
        colors[..., :3]
        .reshape(_SIDE, _SIDE, _TILE, _TILE, 3)
        .transpose(1, 2)
        .contiguous()
    )
    # Blacken only the mosaic, leaving the camera's buffers untouched.
    full_rows, remaining = divmod(active_rows, _SIDE)
    if full_rows < _SIDE:
        frame[full_rows, :, remaining:] = 0
        frame[full_rows + 1 :] = 0
    return frame.view(_SIDE * _TILE, _SIDE * _TILE, 3)


def _add_camera(validator: GraspValidator) -> Camera:
    # Center each arena's view halfway between its settled and lifted object.
    vertices, _ = validator.obj.get_semantic_mesh([0])
    lower, upper = vertices[0].amin(0), vertices[0].amax(0)
    center = (upper + lower) * 0.5
    placement = validator.initial.expand(ARENAS, -1, -1)
    target = (placement[:, :3, :3] @ center) + placement[:, :3, 3]
    target[:, 2] += 0.05
    # Allow room for the object, the gripper root, the 8 cm approach and 10 cm lift.
    radius = (upper - lower).norm().item() * 0.5
    hand_reach = validator.root_tcp[:3, 3].norm().item()
    distance = max(0.48, 2.5 * (radius + hand_reach + 0.13))
    direction = target.new_tensor([0.38, -0.45, 0.21])
    camera = cast(
        Camera,
        validator.sim.add_sensor(
            CameraCfg(
                uid="grasp_rgb",
                width=_TILE,
                height=_TILE,
                intrinsics=(_TILE, _TILE, (_TILE - 1) / 2, (_TILE - 1) / 2),
                near=0.01,
                far=max(3.0, 2 * distance),
            )
        ),
    )
    camera.look_at(target + direction * (distance / direction.norm()), target)
    return camera


def record_grasp_video(
    config: dict,
    mesh_path: Path,
    urdf: Path,
    poses: torch.Tensor,
    video: Path,
    *,
    approach_filter: _VideoFilter,
    close_qpos: torch.Tensor,
    calibration_fingerprint: str | None,
    placements: torch.Tensor | None = None,
    contact_pose: torch.Tensor | None = None,
) -> int:
    """Replay up to 64 cached object-from-TCP poses to a fresh staged MP4.

    Args:
        config: Physical settings from the deployment's labeling job.
        mesh_path: The job's scaled target mesh.
        urdf: The mounted hand's standalone URDF.
        poses: Cached object-relative TCP transforms in display order.
        video: Fresh MP4 path inside the caller's temporary working directory.
        approach_filter: Resolved task directions and calibrated angular limits.
        close_qpos: Native hand commands aligned with the cached TCPs.
        calibration_fingerprint: Collision calibration identity for width-based labels.
        placements: Optional matching arena-from-object poses from full evidence.
            Pose-only caches replay on the validator's settled target.
        contact_pose: Sampled object-relative frames for contact-axis filtering.

    Returns:
        Number of recorded poses. Zero means no pose matched the task's approaches.
    """
    if not len(poses):
        return 0
    render = RenderCfg(
        renderer="fast-rt",
        spp=4,
        min_bounces=1,
        max_bounces=2,
        denoising=DenoisingCfg(window="off", offscreen="dlss"),
        dlss=DLSSCfg(
            dlss_quality=5, tiled_overscan_pixels=0, frame_time_delta_ms=1000 / _FPS
        ),
    )
    obj, hand, options = _label_scene_inputs(config, mesh_path, urdf)
    pixels = _SIDE * _TILE
    command = [
        *"ffmpeg -hide_banner -loglevel error -nostdin -n -f rawvideo -pix_fmt rgb24".split(),
        "-s",
        f"{pixels}x{pixels}",
        "-r",
        str(_FPS),
        "-i",
        "pipe:0",
        *"-an -c:v libx264 -threads 4 -preset veryfast -crf 18 -pix_fmt yuv420p".split(),
        "-movflags",
        "+faststart",
        str(video.resolve()),
    ]
    with closing(
        GraspValidator(
            obj,
            hand,
            num_envs=ARENAS,
            render_cfg=render,
            settle_on_init=placements is None,
            **options,
        )
    ) as validator:
        if (
            calibration_fingerprint is not None
            and calibration_fingerprint != validator.calibration.fingerprint
        ):
            raise ValueError(
                "Grasp video hand collision calibration differs from the tested hand."
            )
        indices = approach_filter.select(
            poses,
            validator.initial if placements is None else placements,
            ARENAS,
            contact_pose=contact_pose,
        )
        count = len(indices)
        if not count:
            return 0
        rows = indices[torch.arange(ARENAS).clamp_max(count - 1)]
        if placements is not None:
            validator.restore_placement(placements[rows])
        camera = _add_camera(validator)
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            assert encoder.stdin is not None
            elapsed = 0.0
            frames = 0
            with encoder.stdin as stream:

                def capture(dt: float) -> None:
                    nonlocal elapsed, frames
                    elapsed += dt
                    if elapsed + 1e-9 < 1 / _FPS:
                        return
                    elapsed -= 1 / _FPS
                    validator.sim.render_camera_group(list(camera.group_ids))
                    camera.update(fetch_only=True)
                    frame = _tile_frame(camera.get_data()["color"], count)
                    stream.write(frame.cpu().numpy())
                    frames += 1

                validator._validate_targets(
                    poses[rows].detach().cpu().float().numpy(),
                    close_qpos[rows],
                    after_substep=capture,
                )
            if encoder.wait():
                raise RuntimeError(f"FFmpeg failed to encode {video}")
            if not frames:
                raise RuntimeError("The grasp trial produced no video frames")
    return count
