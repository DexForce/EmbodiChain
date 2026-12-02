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
from dataclasses import dataclass
from itertools import count
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch

from embodichain.compute.geometry.rigid import validate_rigid_pose_batch

from .cache import (
    _external_label_resolver,
    _internal_label_path,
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
    poses: torch.Tensor
    placements: torch.Tensor | None
    approach_filter: _VideoFilter


def _video_rows(path: Path) -> tuple[torch.Tensor, torch.Tensor | None]:
    data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    poses = _validated_grasp_poses(data, path)
    if not len(poses):
        return poses, None
    if "object_pose" not in data and "object_pose_index" not in data:
        return poses, None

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
    return poses, placements[indices]


def _collect_video_jobs(
    gym_config: str | Path,
    grasp_labels: Sequence[Path],
    work: Path,
    physics: str | None,
) -> list[_VideoJob]:
    from embodichain.lab.gym.envs.task_program._grasp_preparation import (
        _deployment_program,
        _program_grasp_inputs,
    )
    from ._video import _VideoFilter

    resolve = (
        _external_label_resolver(grasp_labels) if grasp_labels else _internal_label_path
    )
    jobs: dict[tuple[str, str, str], _VideoJob | None] = {}
    # DexSim fixes the process renderer when its first world is created.
    with _deployment_program(str(gym_config), physics, renderer="fast-rt") as (
        assembly,
        program,
    ):
        for source in _program_grasp_inputs(assembly, program, for_visualization=True):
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
                pair = source.hand, source.target, key
                if pair in jobs:
                    if (job := jobs[pair]) is not None:
                        job.approach_filter.add_approach(source.approach)
                    continue
                label_path = resolve(key)
                poses, placements = _video_rows(label_path)
                if not len(poses):
                    print(
                        f"Skipping {source.hand} / {source.target}: "
                        f"{label_path} contains no grasp poses.",
                        flush=True,
                    )
                    jobs[pair] = None
                    continue
                assets = work / str(len(jobs))
                assets.mkdir()
                hand_urdf = cache._write_validation_assets(
                    assets, urdf, mesh.mesh_vertices, mesh.mesh_triangles
                )
                jobs[pair] = _VideoJob(
                    source.hand,
                    source.target,
                    key,
                    signature["config"],
                    assets / "target.obj",
                    hand_urdf,
                    poses,
                    placements,
                    _VideoFilter(
                        torch.as_tensor(cache.geometry.provenance["grasp_from_tcp"]),
                        algorithm.approach_deviation_angle,
                        cache.algorithm.get("approach_alignment_angle"),
                        [source.approach],
                    ),
                )
    return [job for job in jobs.values() if job is not None]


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
    from ._video import record_grasp_video

    output_dir = output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp:
        # Release the discovery world before allocating the 64 validator arenas.
        jobs = _collect_video_jobs(gym_config, grasp_labels, Path(temp), physics)
        for job in jobs:
            staged = job.mesh.with_name("video.mp4")
            recorded = record_grasp_video(
                job.config,
                job.mesh,
                job.urdf,
                job.poses,
                staged,
                placements=job.placements,
                approach_filter=job.approach_filter,
            )
            if not recorded:
                print(
                    f"Skipping {job.hand} / {job.target}: none of the "
                    f"{len(job.poses)} cached poses match the task approach in the replay placement.",
                    flush=True,
                )
                continue
            print(
                f"Recorded {recorded} approach-matched poses from "
                f"{len(job.poses)} cached grasps for {job.hand} / {job.target}.",
                flush=True,
            )
            names = [
                re.sub(r"[^\w.-]", "_", value)[:64] for value in (job.hand, job.target)
            ]
            stem = f"{names[0]}_{names[1]}_{job.key}"
            for index in count():
                suffix = f"_{index}" if index else ""
                output = output_dir / f"{stem}{suffix}.mp4"
                try:
                    output.hardlink_to(staged)
                except FileExistsError:
                    continue
                break
            yield job.hand, job.target, output
