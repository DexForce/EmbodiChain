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

"""PartyMimic pelvis-first recording import."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

__all__ = ["party_clips"]


def party_clips(paths: Iterable[Path]) -> Iterator[tuple[Path, np.ndarray, float]]:
    """Decode the world-space pelvis and joints for each recording."""
    for path in paths:
        with np.load(path, allow_pickle=False) as raw:
            pose = np.column_stack(
                (raw["body_pos_w"][:, 0], raw["body_quat_w"][:, 0], raw["joint_pos"])
            )
            yield path, pose, float(raw["fps"].item())
