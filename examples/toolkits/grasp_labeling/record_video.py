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

"""Record the CobotMagic cup grasp-labeling example with 64 arena cameras.

From the repository root, with DexSim FastRT and FFmpeg (libx264) installed:

    python examples/toolkits/grasp_labeling/record_video.py
    ffplay outputs/grasp-labeling/cobotmagic_video.mp4

Each 128 x 128 tile follows one physical trial. The sibling .pt file contains
the successful, deduplicated object-from-TCP poses under the key grasp_pose.
"""

from __future__ import annotations

import argparse
import math
import subprocess
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, cast
from unittest.mock import patch

import numpy as np
import torch
import yaml

from embodichain.data import get_data_path
from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.affordance.grasp import grasp_validation, labeling
from embodichain.lab.sim.affordance.grasp.config import GraspSamplingCfg
from embodichain.lab.sim.affordance.grasp.grasp_validation import GraspValidator
from embodichain.lab.sim.cfg import DenoisingCfg, DLSSCfg, RenderCfg, RigidObjectCfg
from embodichain.lab.sim.sensors import (
    BaseSensor,
    Camera,
    CameraCfg,
    SensorCfg,
    SensorRegistration,
    register_sensor,
)
from embodichain.robot_registry import resolve_robot_cfg
from embodichain.utils import configclass
from embodichain.utils.nms import pose_nms_indices

SIDE, TILE, FPS = 8, 128, 25
ARENAS = SIDE**2


@configclass
class _VideoClockCfg(SensorCfg):
    sensor_type: str = "GraspExampleVideoClock"
    sample_phase: str = "physics"
    sample_period: float = 1 / FPS

    def get_data_types(self) -> list[str]:
        return []


class _VideoClock(BaseSensor):
    """Sample the native cameras at 25 Hz while a validation batch is active."""

    active_rows = 0
    frames = 0
    camera: Camera
    stream: BinaryIO
    sim: SimulationManager

    def _build_sensor_from_config(
        self, config: SensorCfg, device: torch.device
    ) -> None:
        pass

    def set_local_pose(
        self, pose: torch.Tensor, env_ids: Sequence[int] | None = None
    ) -> None:
        self.camera.set_local_pose(pose, env_ids)

    def get_local_pose(self, to_matrix: bool = False) -> torch.Tensor:
        return self.camera.get_local_pose(to_matrix)

    def get_arena_pose(self, to_matrix: bool = False) -> torch.Tensor:
        return self.camera.get_arena_pose(to_matrix=to_matrix)

    def update(self, **kwargs: object) -> None:
        if not self.active_rows:
            return
        self.sim.render_camera_group(list(self.camera.group_ids))
        self.camera.update(fetch_only=True)
        rgb = self.camera.get_data()["color"][..., :3]
        if self.active_rows < ARENAS:
            rgb = torch.cat(
                (rgb[: self.active_rows], torch.zeros_like(rgb[self.active_rows :]))
            )
        frame = rgb.reshape(SIDE, SIDE, TILE, TILE, 3).transpose(1, 2)
        self.stream.write(frame.contiguous().cpu().numpy())
        self.frames += 1


def _add_recorder(sim: SimulationManager, stream: BinaryIO) -> _VideoClock:
    # CameraCfg creates one native view on each arena's scene root, in arena order.
    camera = sim.add_sensor(
        CameraCfg(
            uid="grasp_rgb",
            width=TILE,
            height=TILE,
            intrinsics=(128, 128, 63.5, 63.5),
            near=0.01,
            far=3.0,
            extrinsics=CameraCfg.ExtrinsicsCfg(
                eye=(0.38, -0.45, 0.30), target=(0, 0, 0.09)
            ),
        )
    )
    clock_cfg = _VideoClockCfg(uid="video_clock")
    register_sensor(
        SensorRegistration(clock_cfg.sensor_type, _VideoClockCfg, _VideoClock)
    )
    clock = cast(_VideoClock, sim.add_sensor(clock_cfg))
    clock.sim, clock.camera, clock.stream = sim, cast(Camera, camera), stream
    return clock


def _sample(
    validator: GraspValidator, urdf: Path, sampling: GraspSamplingCfg
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    place_seed, direction_seed, geometry_seed = np.random.SeedSequence(
        sampling.seed
    ).spawn(3)
    placements = labeling._placements(
        validator, sampling, np.random.default_rng(place_seed)
    )["placements"]
    directions = labeling._directions(
        np.random.default_rng(direction_seed), sampling.directions
    )
    seed = int(geometry_seed.generate_state(1)[0])
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = labeling._generator(validator, urdf, sampling, clearance=0.005)
    vertices, triangles = validator.obj.get_semantic_mesh([0])
    poses, placements_per_trial, costs = [], [], []
    for p, placement in enumerate(placements):
        for d, direction in enumerate(directions):
            group_seed = int(np.random.SeedSequence([seed, p, d]).generate_state(1)[0])
            np.random.seed(group_seed)
            torch.manual_seed(group_seed)
            group = labeling._candidates(
                generator, (vertices[0], triangles[0]), placement, direction
            )
            poses.append(group["poses"])
            placements_per_trial.append(placement.expand(len(group["poses"]), -1, -1))
            costs.append(group["costs"])
    return torch.cat(poses), torch.cat(placements_per_trial), torch.cat(costs)


def _record(
    validator: GraspValidator, urdf: Path, sampling: GraspSamplingCfg, video: Path
) -> torch.Tensor:
    poses, placements, costs = _sample(validator, urdf, sampling)
    if not len(poses):
        raise RuntimeError("No candidate grasps were generated for the video")
    pixels = SIDE * TILE
    command = [
        *"ffmpeg -hide_banner -loglevel error -nostdin -f rawvideo -pix_fmt rgb24".split(),
        "-s",
        f"{pixels}x{pixels}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        *"-an -c:v libx264 -threads 4 -preset veryfast -crf 18 -pix_fmt yuv420p".split(),
        "-movflags",
        "+faststart",
        str(video),
    ]
    success = []
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None
        clock = _add_recorder(validator.sim, encoder.stdin)
        for start in range(0, len(poses), ARENAS):
            # The validator requires one row per arena. Only real rows enter the video or labels.
            rows = torch.arange(start, start + ARENAS).clamp_max(len(poses) - 1)
            count = min(ARENAS, len(poses) - start)
            validator.restore_placement(placements[rows])
            clock.active_rows = count
            results = validator.validate(poses[rows].numpy())
            clock.active_rows = 0
            for result in results[:count]:
                if result["status"] != "ok":
                    raise RuntimeError(
                        "Incomplete physical observations for a recorded trial"
                    )
                success.append(result["success"])
        if not clock.frames:
            raise RuntimeError("The validation clock produced no video frames")
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg failed to encode the grasp video")
    successful = torch.where(torch.tensor(success, dtype=torch.bool))[0]
    ordered = poses[successful[costs[successful].argsort(stable=True)]]
    keep = pose_nms_indices(
        ordered,
        dist_th=sampling.nms_distance_m,
        angle_th=math.radians(sampling.nms_angle_deg),
        preserve_order=True,
    )
    print(
        f"Validated {len(poses)} candidates in {math.ceil(len(poses) / ARENAS)} batches."
    )
    return ordered[keep]


def _cup_validator(config: dict) -> tuple[GraspValidator, Path]:
    rigid = config["rigid"].copy()
    shape = dict(
        rigid.pop("shape"), shape_type="Mesh", fpath=get_data_path(config["mesh"])
    )
    target = RigidObjectCfg.from_dict(
        dict(
            rigid, uid="target", shape=shape, init_pos=(0, 0, 0.25), body_type="dynamic"
        )
    )
    gripper = config["gripper"].copy()
    model = gripper.pop("model")
    hand = resolve_robot_cfg(model)
    urdf = Path(hand.fpath or hand.urdf_cfg.assemble_urdf()).resolve(strict=True)
    # The stock validator builds its RenderCfg internally. Supply the offscreen
    # preset only during scene creation so both ray tracing and RGB output use 128 px.
    render = RenderCfg(
        renderer="fast-rt",
        spp=4,
        min_bounces=1,
        max_bounces=2,
        denoising=DenoisingCfg(window="off", offscreen="dlss"),
        dlss=DLSSCfg(
            dlss_quality=5, tiled_overscan_pixels=0, frame_time_delta_ms=1000 / FPS
        ),
    )
    with patch.object(grasp_validation, "RenderCfg", return_value=render):
        validator = GraspValidator(
            target,
            hand,
            num_envs=ARENAS,
            gripper_urdf=urdf,
            headless=True,
            settle_on_init=False,
            close_wait_steps=60,
            **gripper,
        )
    return validator, urdf


def main() -> None:
    """Generate the cup labels and their synchronized 8 x 8 video."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/grasp-labeling/cobotmagic_video.pt"),
        help="Destination .pt file. The MP4 uses the same basename.",
    )
    args = parser.parse_args()
    output = args.output
    if output.suffix != ".pt":
        parser.error("--output must end in .pt")
    video = output.with_suffix(".mp4")
    if output.exists() or video.exists():
        parser.error(
            "Choose a fresh --output; a label file or its video already exists"
        )
    config = yaml.safe_load(Path(__file__).with_name("cobotmagic_cup.yaml").read_text())
    sampling = GraspSamplingCfg(
        **config["sampling"],
        stable_poses=2,
        max_drops=12,
        directions=6,
        candidates_per_direction=12,
        sample_count=4000,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged_video = Path(temp) / video.name
        validator, urdf = _cup_validator(config)
        with closing(validator):
            labels = _record(validator, urdf, sampling, staged_video)
        staged_labels = Path(temp) / output.name
        torch.save({"grasp_pose": labels}, staged_labels)
        staged_video.replace(video)
        staged_labels.replace(output)
    print(f"Saved {len(labels)} grasp labels to {output} and video to {video}")


if __name__ == "__main__":
    main()
