# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""PartyMimic pelvis-first recording import."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
import json
import re
from pathlib import Path

import numpy as np

__all__ = ["party_clips", "party_recording"]


def party_clips(paths: Iterable[Path]) -> Iterator[tuple[Path, np.ndarray, float]]:
    """Decode the world-space pelvis and joints for each recording."""
    for path in paths:
        with np.load(path, allow_pickle=False) as raw:
            pose = np.column_stack(
                (raw["body_pos_w"][:, 0], raw["body_quat_w"][:, 0], raw["joint_pos"])
            )
            yield path, pose, float(raw["fps"].item())


def party_recording(qa: Path | None = None) -> Callable[[str], str]:
    """Group Party cuts and mirrors by take or KungfuAthlete source video."""
    videos = (
        None
        if qa is None
        else {row["id"]: row["video"] for row in json.loads(qa.read_text())}
    )

    def recording(name: str) -> str:
        take = re.sub(r"(?:_p[0-9]+|_M|_mirror)+$", "", name, flags=re.IGNORECASE)
        if videos is None:
            return take
        video = videos.get(take.rsplit("_", 1)[-1])
        if not video:
            raise ValueError(f"Missing KungfuAthlete source video for {name}")
        return video

    return recording
