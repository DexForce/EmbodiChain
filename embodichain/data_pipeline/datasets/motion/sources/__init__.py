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

"""Shared conversion of upstream WXYZ clips into a training archive."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import json
from pathlib import Path

import numpy as np
import torch

from embodichain.compute.trajectory import resample_floating_trajectory
from ..library import MotionLibrary

__all__ = ["pack_clips"]


def pack_clips(
    clips: Iterable[tuple[Path, np.ndarray, float]],
    joints: tuple[str, ...],
    output: Path,
    *,
    recording: Callable[[str], str] | None = None,
) -> None:
    """Convert owned WXYZ poses at their individual sample rates to a 50 Hz library."""
    names, positions, velocities = [], [], []
    for path, pose, fps in clips:
        if pose.ndim != 2 or pose.shape[1] != 7 + len(joints):
            raise ValueError(f"Unexpected joint count in {path}")
        pose[:, 3:7] = pose[:, [4, 5, 6, 3]]
        pos, vel = resample_floating_trajectory(
            torch.as_tensor(pose, dtype=torch.float32), fps, 50
        )
        names.append(path.stem)
        positions.append(pos)
        velocities.append(vel)
    if not names:
        raise ValueError("No motion files matched")
    library = MotionLibrary(
        np.concatenate(positions),
        np.concatenate(velocities),
        list(map(len, positions)),
        names,
        joints,
        50,
    )
    groups = {name: recording(name) for name in names} if recording else {}
    output.mkdir(parents=True, exist_ok=False)
    library.save_npz(output / "motion.npz")
    if groups:
        (output / "groups.json").write_text(
            json.dumps(groups, ensure_ascii=False), encoding="utf-8"
        )
