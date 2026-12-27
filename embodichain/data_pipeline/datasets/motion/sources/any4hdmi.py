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

"""Decode the ordered any4hdmi benchmark catalog."""

from __future__ import annotations

from collections.abc import Iterator
import hashlib
import json
from pathlib import Path

import numpy as np

__all__ = ["benchmark_clips"]


def benchmark_clips(
    root: Path, joints: tuple[str, ...]
) -> Iterator[tuple[Path, np.ndarray, float]]:
    """Read any4hdmi references in the benchmark's published order."""
    info = json.loads((root / "manifest.json").read_text())
    root_fields = [
        "root_tx",
        "root_ty",
        "root_tz",
        "root_qw",
        "root_qx",
        "root_qy",
        "root_qz",
    ]
    if info["qpos_names"] != root_fields + list(joints):
        raise ValueError("Benchmark root or joint order differs from the profile")
    names = (root / "motion-list.txt").read_text().splitlines()
    if len(names) != info["num_motions"] or info["timestep"] <= 0:
        raise ValueError("Invalid benchmark motion count or timestep")
    checksums = root / "checksums.json"
    if checksums.exists():
        expected = json.loads(checksums.read_text())
        if not set(names) <= expected.keys():
            raise ValueError("Missing benchmark motion checksum")
        for name, digest in expected.items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Benchmark checksum mismatch: {name}")
    for name in names:
        with np.load(root / name, allow_pickle=False) as raw:
            yield root / name, raw["qpos"], 1.0 / info["timestep"]
