# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Paired resampling for a fixed set of robot and terrain tasks."""

from __future__ import annotations

import math
import random
from statistics import mean
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .compare import Group, Metrics

__all__ = ["paired_sensitivity"]

_MEASURES = (
    "auc",
    "strict_auc",
    "final",
    "train_s",
    "wall_s",
    "train_at_budget",
    "wall_at_budget",
    "fit_sec",
    "all_drop",
)


def paired_sensitivity(
    candidate: Group, reference: Group, draws: int = 20_000, *, seed: int = 20261228
) -> dict[str, Metrics]:
    """Resample training seeds independently within each fixed task.

    Args:
        candidate: Candidate results indexed by task and training seed.
        reference: Reference results for the same cells.
        draws: Number of paired bootstrap draws.
        seed: Local random seed. The default reproduces the fitting study.

    Returns:
        Mean differences, central percentile ranges and sensitivity to seed
        and robot selection. Only complete measures enter the resampling.
    """
    if draws <= 0 or not candidate or candidate.keys() != reference.keys():
        raise ValueError("Expected a positive draw count and matched runs.")
    tasks = list(dict.fromkeys(t for t, _ in candidate))
    seeds = sorted({s for _, s in candidate})
    n = len(seeds)
    if n < 2 or len(candidate) != len(tasks) * n:
        raise ValueError(
            "Resampling requires at least two seeds per task and a balanced grid."
        )
    cells = [(t, s) for t in tasks for s in seeds]
    differences = {}
    for key in _MEASURES:
        series = []
        for cell in cells:
            x, y = candidate[cell].get(key), reference[cell].get(key)
            if x is None or y is None:
                break
            series.append(x - y)
        else:
            differences[key] = series
    if not differences:
        raise ValueError("No complete measurements to resample.")
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {key: [] for key in differences}
    for _ in range(draws):
        indices = [
            start + rng.randrange(n)
            for start in range(0, len(cells), n)
            for _ in range(n)
        ]
        for key, values in differences.items():
            samples[key].append(sum(values[i] for i in indices) / len(indices))

    robots = [task.partition("_")[0] for task, _ in cells]
    result: dict[str, Metrics] = {}
    for key, values in differences.items():
        dist = sorted(samples[key])
        by_seed = [mean(values[i::n]) for i in range(n)]
        omit = []
        if len(set(robots)) > 1:
            for robot in sorted(set(robots)):
                omit.append(
                    mean(v for v, r in zip(values, robots, strict=True) if r != robot)
                )
        result[key] = dict(
            mean=mean(values),
            low=dist[math.floor(0.025 * draws)],
            high=dist[math.ceil(0.975 * draws) - 1],
            seed_min=min(by_seed),
            seed_max=max(by_seed),
            omit_robot_min=min(omit, default=None),
            omit_robot_max=max(omit, default=None),
        )
    return result
