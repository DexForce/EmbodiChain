# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Decode the ordered any4hdmi benchmark catalog."""

from __future__ import annotations

from collections.abc import Iterator
import hashlib
import io
import json
from pathlib import Path

import numpy as np

__all__ = ["benchmark_clips"]


def benchmark_clips(
    root: Path, joints: tuple[str, ...]
) -> Iterator[tuple[Path, np.ndarray, float]]:
    """Read any4hdmi references in the benchmark's published order."""
    checksums = root / "checksums.json"
    require_checksums = checksums.exists()
    expected = json.loads(checksums.read_text()) if require_checksums else {}
    if not isinstance(expected, dict):
        raise ValueError("Invalid benchmark checksum map")

    def read(name: str) -> bytes:
        payload = (root / name).read_bytes()
        if name in expected and hashlib.sha256(payload).hexdigest() != expected[name]:
            raise ValueError(f"Benchmark checksum mismatch: {name}")
        return payload

    info = json.loads(read("manifest.json"))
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
    names = read("motion-list.txt").decode().splitlines()
    if len(names) != info["num_motions"] or info["timestep"] <= 0:
        raise ValueError("Invalid benchmark motion count or timestep")
    if require_checksums:
        motions = set(names)
        if not motions <= expected.keys():
            raise ValueError("Missing benchmark motion checksum")
        # Preserve checks on auxiliary files such as licenses and selection lists.
        for name in expected.keys() - motions - {"manifest.json", "motion-list.txt"}:
            read(name)
    for name in names:
        with np.load(io.BytesIO(read(name)), allow_pickle=False) as raw:
            yield root / name, raw["qpos"], 1.0 / info["timestep"]
