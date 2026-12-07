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

"""Record three kinematic hand gestures with a fixed upper-body camera."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from embodichain.lab.sim.cfg import RobotCfg

__all__ = ["main"]

_FPS = 30
_SIZE = (1080, 960)
_PARTS = ("left_arm", "right_arm")


@dataclass(frozen=True)
class _Demo:
    urdf_name: str
    output_stem: str
    camera_height: float
    camera_focal_length: float


_ROBOTS = {
    "XHumanoidTianyi2Pro": _Demo("tianyi_urdf.urdf", "tianyi", 0.970, 3530.0),
    "XHumanoidTiangong3": _Demo("tiangong3.urdf", "tiangong", 1.230, 3250.0),
}

# Left-side joint order is shoulder pitch/roll/yaw, elbow pitch/yaw,
# wrist pitch/roll. Reflect axial angles to command the right arm.
_RIGHT_SIGNS = np.array([1, -1, -1, 1, -1, 1, -1])
_REST = np.array([-0.04, 0.10, 0.0, -0.14, 0.0, 0.0, 0.0])
_WAVE = np.array([-0.66, 0.78, 0.30, -1.76, 0.04, 0.05, 0.08])
_WAVE_SWING = np.array([0.0, 0.02, 0.0, 0.08, 0.10, 0.27, 0.26])
_WAVE_IN = _WAVE - _WAVE_SWING
_WAVE_OUT = _WAVE + _WAVE_SWING
_TURN_IN = np.array([-0.60, 0.38, 0.06, -1.23, -0.48, -0.14, -0.48])
_TURN_OUT = np.array([-0.60, 0.38, 0.06, -1.23, 0.52, -0.10, 0.52])
_REACH = np.array([-1.19, 0.04, -0.04, -0.42, 0.0, 0.10, 0.15])
_REACH_TILT = _REACH + np.array([0.0, 0.02, 0.0, -0.02, 0.10, -0.28, 0.26])

_KEY_POSES = (
    (0.00, _REST, _REST),
    (0.35, _REST, _REST),
    (1.40, _REST, _WAVE),
    (1.66, _REST, _WAVE_IN),
    (2.06, _REST, _WAVE_OUT),
    (2.46, _REST, _WAVE_IN),
    (2.86, _REST, _WAVE_OUT),
    (3.14, _REST, _WAVE),
    (4.20, _REST, _REST),
    (4.39, _REST, _REST),
    (5.17, _TURN_IN, _REST),
    (5.87, _TURN_OUT, _REST),
    (6.08, _TURN_OUT, _REST),
    (6.77, _TURN_IN, _REST),
    (7.51, _REST, _REST),
    (7.73, _REST, _REST),
    (8.64, _REACH, _REACH),
    (9.14, _REACH_TILT, _REACH_TILT),
    (9.62, _REACH_TILT, _REACH_TILT),
    (10.52, _REST, _REST),
    (10.82, _REST, _REST),
)
_SEGMENTS = (
    {"id": "right_wave", "start_s": 0.35, "end_s": 4.20},
    {"id": "left_wrist_turn", "start_s": 4.39, "end_s": 7.51},
    {"id": "two_hand_reach", "start_s": 7.73, "end_s": 10.52},
)


def _sample_motion() -> np.ndarray:
    times = np.array([time for time, _, _ in _KEY_POSES])
    poses = np.stack(
        [np.r_[left, right * _RIGHT_SIGNS] for _, left, right in _KEY_POSES]
    )
    samples = np.arange(round(times[-1] * _FPS) + 1) / _FPS
    segment = np.clip(
        np.searchsorted(times, samples, side="right") - 1, 0, len(times) - 2
    )
    progress = np.clip((samples - times[segment]) / np.diff(times)[segment], 0.0, 1.0)
    # Quintic easing holds zero velocity and acceleration at each key pose.
    weight = (progress**3 * (10.0 + progress * (-15.0 + 6.0 * progress)))[:, None]
    return poses[segment] + weight * (poses[segment + 1] - poses[segment])


def _record(
    cfg: RobotCfg, demo: _Demo, samples: np.ndarray, encoder: str, movie: Path
) -> None:
    import torch

    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import DLSSCfg, RenderCfg
    from embodichain.lab.sim.sensors import CameraCfg

    width, height = _SIZE
    focal = demo.camera_focal_length
    center = demo.camera_height
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=1,
            robot_ik_gizmo=None,
            render_cfg=RenderCfg(
                renderer="rt", dlss=DLSSCfg(frame_time_delta_ms=1000 / _FPS)
            ),
        )
    )
    try:
        robot = sim.add_robot(cfg)
        camera = sim.add_sensor(
            CameraCfg(
                uid="hand_camera",
                width=width,
                height=height,
                intrinsics=(focal, focal, width / 2, height / 2),
                near=0.03,
                far=60.0,
                enable_color=True,
                enable_depth=False,
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=(3.90, -1.58, center + 0.58),
                    target=(0.10, 0.0, center),
                    up=(0.0, 0.0, 1.0),
                ),
            )
        )
        sim.prepare()
        sim.enable_physics(False)
        joint_ids = [
            index for part in _PARTS for index in robot.get_joint_ids(name=part)
        ]
        positions = torch.as_tensor(samples, dtype=torch.float32, device=robot.device)
        bounds = robot.get_qpos_limits(joint_ids=joint_ids)[0]
        speed_limits = robot.get_qvel_limits(joint_ids=joint_ids)[0]
        speeds = torch.diff(positions, dim=0).abs() * _FPS
        if (
            torch.any(positions < bounds[:, 0])
            or torch.any(positions > bounds[:, 1])
            or torch.any(speeds > speed_limits)
        ):
            raise ValueError("The sampled gestures exceed the robot's joint limits.")

        robot.set_qpos(positions[:1], joint_ids=joint_ids, target=False)
        for _ in range(14):
            sim.render_camera_group([camera.group_id])

        command = [
            encoder,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(_FPS),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(movie),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            assert process.stdin is not None
            try:
                for position in positions.split(1):
                    robot.set_qpos(position, joint_ids=joint_ids, target=False)
                    sim.render_camera_group([camera.group_id])
                    camera.update(fetch_only=True)
                    rgb = camera.get_data()["color"][0, ..., :3].cpu().numpy()
                    process.stdin.write(rgb.tobytes())
            finally:
                process.stdin.close()
            if status := process.wait():
                raise subprocess.CalledProcessError(status, command)
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


def main() -> None:
    """Sample the arm poses and save the camera recording and joint trajectory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=_ROBOTS, default="XHumanoidTianyi2Pro")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/x_humanoid_hand_motion")
    )
    parser.add_argument(
        "--reference-finish",
        action="store_true",
        help="Use the prepared photo-referenced PBR bundle.",
    )
    args = parser.parse_args()

    if (encoder := shutil.which("ffmpeg")) is None:
        parser.error("ffmpeg with libx264 is required for recording.")
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")

    from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT
    from embodichain.robot_registry import resolve_robot_cfg

    demo = _ROBOTS[args.robot]
    fields = {}
    if args.reference_finish:
        urdf = (
            Path(EMBODICHAIN_DEFAULT_DATA_ROOT)
            / "derived"
            / "x_humanoid"
            / args.robot
            / "reference-v1"
            / demo.urdf_name
        ).resolve()
        if not urdf.is_file():
            parser.error(
                f"Missing reference finish at {urdf}. "
                "Run python -m scripts.tools.prepare_x_humanoid_appearance first."
            )
        fields["fpath"] = str(urdf)
    cfg = resolve_robot_cfg(args.robot, fields)
    samples = _sample_motion()
    data = {
        "robot": args.robot,
        "fps": _FPS,
        "joint_names": [joint for part in _PARTS for joint in cfg.control_parts[part]],
        "segments": _SEGMENTS,
        "positions_rad": np.round(samples, 7).tolist(),
    }

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    stem = f"{demo.output_stem}-hand-motions"
    with TemporaryDirectory(prefix=f".{stem}-", dir=output) as temporary:
        movie = Path(temporary) / f"{stem}.mp4"
        trajectory = movie.with_suffix(".json")
        _record(cfg, demo, samples, encoder, movie)
        trajectory.write_text(json.dumps(data, separators=(",", ":")) + "\n")
        for file in (movie, trajectory):
            destination = output / file.name
            file.replace(destination)
            print(f"Saved {destination}")


if __name__ == "__main__":
    main()
