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

"""Record one batch of cached object-local grasps per deployed hand and target."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch

from embodichain.compute.geometry.rigid import validate_rigid_pose_batch

from .cache import (
    _external_label_resolver,
    _internal_label_path,
    _resolve_label_key,
    _validated_grasp_poses,
)

if TYPE_CHECKING:
    from ._video import _VideoFilter

__all__ = ["visualize_grasp_labels"]


@dataclass
class _VideoJob:
    hand: str
    target: str
    key: str
    config: dict
    mesh: Path
    urdf: Path
    labels: Path
    video: Path
    approach_filter: _VideoFilter


def _video_rows(path: Path) -> tuple[dict, torch.Tensor | None]:
    """Keep the complete row mapping until the replay's placement filter runs."""
    data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    poses = _validated_grasp_poses(data, path)
    if not len(poses):
        return data, None
    if "object_pose" not in data and "object_pose_index" not in data:
        return data, None

    placements, indices = data.get("object_pose"), data.get("object_pose_index")
    if (
        not isinstance(placements, torch.Tensor)
        or not isinstance(indices, torch.Tensor)
        or indices.dtype != torch.long
        or indices.shape != (len(poses),)
        or placements.ndim != 3
        or not ((indices >= 0) & (indices < len(placements))).all()
    ):
        raise ValueError(
            f"{path}: invalid object placement evidence for the cached grasps."
        )
    validate_rigid_pose_batch(placements, len(placements))
    return data, placements[indices]


def _collect_video_jobs(
    gym_config: str | Path,
    grasp_labels: Sequence[Path],
    work: Path,
    staging: Path,
    physics: str | None,
    prepare_in: Path | None,
) -> list[_VideoJob]:
    from embodichain.lab.gym.envs.task_program._grasp_preparation import (
        _deployment_program,
        _program_grasp_inputs,
    )
    from ._video import _VideoFilter

    resolve = (
        _external_label_resolver(grasp_labels) if grasp_labels else _internal_label_path
    )
    jobs: dict[tuple[str, str, str], _VideoJob] = {}
    # Imported render meshes can differ by renderer. Discover the same physical
    # inputs as label-grasps, including when replaying an existing cache.
    with _deployment_program(str(gym_config), physics) as (assembly, program, recorded):
        for source in _program_grasp_inputs(
            assembly, program, for_visualization=True, recorded_refinements=recorded
        ):
            assert source.approach is not None
            mesh = source.affordance
            for commands in source.commands:
                cache = source.cache.with_commands(commands)
                key, urdf, signature, algorithm = cache._label_job(
                    mesh.mesh_vertices,
                    mesh.mesh_triangles,
                    mesh.validation_attrs,
                    source.pose_adjustment,
                )
                if prepare_in is None:
                    key, label_path = _resolve_label_key(
                        key,
                        resolve,
                        urdf,
                        mesh.mesh_vertices,
                        mesh.mesh_triangles,
                        signature,
                        source.pose_adjustment,
                    )
                pair = source.hand, source.target, key
                if pair in jobs:
                    jobs[pair].approach_filter.add_approach(source.approach)
                    continue
                assets = work / str(len(jobs))
                assets.mkdir()
                hand_urdf = cache._write_validation_assets(
                    assets, urdf, mesh.mesh_vertices, mesh.mesh_triangles
                )
                mesh_path = assets / "target.obj"
                if prepare_in is not None:
                    label_path = cache._prepare_labels(
                        key,
                        hand_urdf,
                        mesh.mesh_vertices,
                        mesh.mesh_triangles,
                        signature,
                        prepare_in,
                        prepared_mesh=mesh_path,
                    )
                    print(f"{source.hand} / {source.target}: {label_path}", flush=True)
                jobs[pair] = _VideoJob(
                    source.hand,
                    source.target,
                    key,
                    signature["config"],
                    mesh_path,
                    hand_urdf.resolve(),
                    label_path.resolve(),
                    staging / f"{len(jobs)}.mp4",
                    _VideoFilter(
                        torch.as_tensor(cache.geometry.provenance["grasp_from_tcp"]),
                        algorithm.approach_deviation_angle,
                        cache.algorithm.get("approach_alignment_angle"),
                        [source.approach],
                    ),
                )
    return list(jobs.values())


def visualize_grasp_labels(
    gym_config: str | Path,
    grasp_labels: Sequence[Path],
    output_dir: Path,
    *,
    physics: str | None = None,
) -> Iterator[tuple[str, str, Path]]:
    """Replay one 8 × 8 batch of prepared grasps per deployment hand, target and key.

    Args:
        gym_config: Task Program deployment accepted by ``label-grasps --gym-config``.
        grasp_labels: Keyed files or directories accepted by ``run-task --grasp-labels``.
            An empty sequence selects the built-in validated cache.
        output_dir: Destination for the MP4 videos.
        physics: Optional confirmation of the deployment's physics backend.

    Yields:
        Hand ID, target ID and completed video path in Task Program discovery order.
        Repeated runs add a numeric suffix to occupied filenames.
    """
    yield from _deployment_videos(gym_config, grasp_labels, output_dir, physics, None)


def _label_and_record_grasps(
    gym_config: str | Path, output_dir: Path, *, physics: str | None = None
) -> Iterator[tuple[str, str, Path]]:
    """Prepare every external label before starting playback in a FastRT process."""
    yield from _deployment_videos(
        gym_config, (), output_dir / "videos", physics, output_dir
    )


def _deployment_videos(
    gym_config: str | Path,
    grasp_labels: Sequence[Path],
    output_dir: Path,
    physics: str | None,
    prepare_in: Path | None,
) -> Iterator[tuple[str, str, Path]]:
    from ._video_output import headless_video_environment, publish_video

    output_dir = output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    # Keep native asset paths independent of output names that DexSim may
    # interpret as URIs. Stage videos on their destination filesystem.
    with TemporaryDirectory() as temp, TemporaryDirectory(dir=output_dir) as videos:
        work = Path(temp).resolve()
        jobs = _collect_video_jobs(
            gym_config, grasp_labels, work, Path(videos).resolve(), physics, prepare_in
        )
        if not jobs:
            return
        # The discovery world is closed and all labels have been published. A
        # fresh process can now select FastRT without changing the cache keys.
        manifest = work / "jobs.json"
        payload = [
            asdict(job)
            | {
                "mesh": str(job.mesh),
                "urdf": str(job.urdf),
                "labels": str(job.labels),
                "video": str(job.video),
            }
            for job in jobs
        ]
        manifest.write_text(json.dumps(payload, default=torch.Tensor.tolist))
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "embodichain.lab.sim.affordance.grasp._video_worker",
                str(manifest),
            ],
            env=headless_video_environment(),
        )
        for job in jobs:
            if job.video.is_file():
                output = publish_video(
                    job.video, output_dir, job.hand, job.target, job.key
                )
                yield job.hand, job.target, output
        error_file = work / "error.json"
        if error_file.is_file():
            error = json.loads(error_file.read_text())
            if error["missing_file"]:
                raise FileNotFoundError(error["message"])
            raise ValueError(error["message"])
        process.check_returncode()
