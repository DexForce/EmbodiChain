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
"""Recount the historical lift controls and cross-engine evaluations on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

__all__ = ["main"]


def _episode(task: str, data: np.lib.npyio.NpzFile, key: str) -> np.ndarray:
    valid = data[key + "_valid"]
    xyz = data[key + "_xyz"]
    goal = data[key + "_goal"]
    steps = 250 if task == "cube" else 150
    if (
        valid.shape != (steps, 256)
        or valid.dtype != bool
        or xyz.shape != (*valid.shape, 3)
        or goal.shape != (256, 3)
        or not np.array_equal(valid, np.arange(steps)[:, None] < valid.sum(0))
        or not valid[0].all()
        or not np.isfinite(xyz[valid]).all()
        or not np.isfinite(goal).all()
    ):
        raise ValueError(f"Invalid first-episode data for {key}")
    hit = valid & (np.linalg.norm(xyz - goal[None], axis=-1) < 0.05)
    if task == "cube":
        hit &= xyz[:, :, 2] > 0.04
    return hit


def _recount(folder: Path, task: str, spec: dict) -> None:
    path = folder / (task + ".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError(f"Incorrect archive for {task}")
    counts = {}
    with np.load(path, allow_pickle=False) as data:
        for key, expected in spec["hits"].items():
            if task in ("cube", "cable"):
                hit = _episode(task, data, key)
                ok = hit.any(0)
                held = np.lib.stride_tricks.sliding_window_view(hit, 10, axis=0)
                note = f"continuous10={held.all(-1).any(0).sum()} last={hit[-1].sum()}"
            else:
                # The legacy archive retains opposed, lifted, and at-goal masks.
                n = 25 if task == "openarm" else 15
                flags = data[key][-n:]
                if flags.shape != (n, 256, 3) or flags.dtype != bool:
                    raise ValueError(f"Invalid retention window for {key}")
                ok = flags.all((0, 2))
                note = f"window={n}"
            counts[key] = int(ok.sum())
            if counts[key] != expected:
                raise ValueError(f"{key} yielded {counts[key]}, expected {expected}")
            print(task, key, f"{counts[key]}/256", note)
    if task in ("cube", "cable"):
        for level in ("medium", "high"):
            for backend in ("diff", "lab"):
                prefix = f"{level}_{backend}_"
                delta = counts[prefix + "apg"] - counts[prefix + "cut"]
                print(task, level, backend, f"full-cut={100*delta/256:+.2f} pp")
    else:
        pairs = (
            [("force", "state")]
            if task == "openarm"
            else [("apg", "no_force"), ("short", "state_short")]
        )
        for left, right in pairs:
            delta = counts[left] - counts[right]
            print(task, f"{left}-{right}={100*delta/256:+.2f} pp")


def main() -> None:
    """Check the requested task against the archived reference rollouts."""
    specs = json.loads(Path(__file__).with_name("reference_scores.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["all", *specs])
    parser.add_argument("--bundle", type=Path, default=Path("seed11-checks"))
    args = parser.parse_args()
    for task, spec in specs.items():
        if args.task in ("all", task):
            _recount(args.bundle, task, spec)


if __name__ == "__main__":
    main()
