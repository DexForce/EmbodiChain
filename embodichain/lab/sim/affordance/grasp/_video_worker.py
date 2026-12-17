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

"""Replay prepared grasp jobs in a process dedicated to the FastRT renderer."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

from .visualization import _video_rows
from .cache import _validate_targets

__all__: list[str] = []


def _record_manifest(manifest: Path) -> None:
    from embodichain.lab.sim.atomic_skills._grasp_selection import _GraspApproach
    from ._video import _VideoFilter, record_grasp_video

    for job in json.loads(manifest.read_text()):
        pair = f"{job['hand']} / {job['target']}"
        labels = Path(job["labels"])
        data, placements = _video_rows(labels)
        _validate_targets(data, labels, job["config"], Path(job["urdf"]))
        poses = data["grasp_pose"]
        if not len(poses):
            print(f"Skipping {pair}: {labels} contains no grasp poses.", flush=True)
            continue
        settings = job["approach_filter"]
        approaches = []
        for query in settings["approaches"]:
            query["directions"] = torch.tensor(query["directions"], dtype=torch.float64)
            approaches.append(_GraspApproach(**query))
        approach_filter = _VideoFilter(
            torch.tensor(settings["grasp_from_tcp"], dtype=torch.float64),
            settings["deviation_angle"],
            settings["alignment_angle"],
            approaches,
        )
        mesh = Path(job["mesh"])
        video = Path(job["video"])
        staged = video.with_suffix(".part.mp4")
        recorded = record_grasp_video(
            job["config"],
            mesh,
            Path(job["urdf"]),
            poses,
            staged,
            close_qpos=data["close_qpos"],
            calibration_fingerprint=data.get("calibration_fingerprint"),
            placements=placements,
            contact_pose=data.get("contact_pose"),
            approach_filter=approach_filter,
        )
        if recorded:
            # Only a recording whose encoder and simulation both finished can
            # be published by the parent, even if a later pair fails.
            staged.rename(video)
            print(
                f"Recorded {recorded} approach-matched poses from "
                f"{len(poses)} cached grasps for {pair}.",
                flush=True,
            )
        else:
            print(
                f"Skipping {pair}: none of the {len(poses)} cached poses "
                "match the task approach in the replay placement.",
                flush=True,
            )


if __name__ == "__main__":
    manifest = Path(sys.argv[1])
    try:
        _record_manifest(manifest)
    except (FileNotFoundError, ValueError) as error:
        # Preserve user-facing input errors across the renderer process boundary.
        manifest.with_name("error.json").write_text(
            json.dumps(
                {
                    "missing_file": isinstance(error, FileNotFoundError),
                    "message": str(error),
                }
            )
        )
        sys.exit(1)
