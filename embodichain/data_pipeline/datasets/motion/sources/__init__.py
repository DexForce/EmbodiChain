# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Shared conversion of upstream WXYZ clips into a training archive."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import json
from pathlib import Path
from tempfile import TemporaryDirectory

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
    if output.exists():
        raise FileExistsError(output)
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
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory) / "source"
        stage.mkdir()
        library.save_npz(stage / "motion.npz")
        if groups:
            (stage / "groups.json").write_text(
                json.dumps(groups, ensure_ascii=False), encoding="utf-8"
            )
        stage.rename(output)
