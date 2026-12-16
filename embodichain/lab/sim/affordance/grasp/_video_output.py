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

"""Process environment and filenames for offscreen grasp recordings."""

from __future__ import annotations

from itertools import count
import os
from pathlib import Path
import re
import sys

__all__: list[str] = []


def headless_video_environment() -> dict[str, str]:
    """Select SDL's offscreen driver for a display-less Linux recording worker."""
    env = os.environ.copy()
    if sys.platform.startswith("linux") and not (
        env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")
    ):
        env.setdefault("SDL_VIDEODRIVER", "offscreen")
    return env


def publish_video(
    staged: Path, directory: Path, hand: str, target: str, key: str
) -> Path:
    """Link a finished video under a unique name within the filesystem's byte limit."""
    hand, target = (re.sub(r"[^\w.-]", "_", name)[:64] for name in (hand, target))
    encoding = sys.getfilesystemencoding()
    hand_bytes, target_bytes = os.fsencode(hand), os.fsencode(target)
    name_max = os.pathconf(directory, "PC_NAME_MAX") if hasattr(os, "pathconf") else 255
    for index in count():
        suffix = f"_{index}" if index else ""
        tail = f"_{key}{suffix}.mp4"
        if name_max > 0:
            budget = name_max - len(os.fsencode(tail)) - 1  # separator between IDs
            if budget < 0:
                raise ValueError(
                    f"Filesystem filename limit cannot fit grasp cache key {key}"
                )
            hand_budget = max(budget // 2, budget - len(target_bytes))
            hand = hand_bytes[:hand_budget].decode(encoding, errors="ignore")
            target = target_bytes[: budget - len(os.fsencode(hand))].decode(
                encoding, errors="ignore"
            )
        path = directory / f"{hand}_{target}{tail}"
        try:
            path.hardlink_to(staged)
        except FileExistsError:
            continue
        return path
