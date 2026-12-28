# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Matched directional comparisons for the frozen-policy return probe."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def eligible_scenes(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    """Keep a common set of scenes across all directions, magnitudes and objectives.

    Args:
        arrays: Named arrays from one policy and horizon in the return probe.

    Returns:
        Boolean scene mask. Excluded scenes still appear in the raw output.
    """
    values = arrays["objective"].astype(np.float64)
    g = arrays["gradient"].astype(np.float64)
    if values.ndim != 3 or values.shape[1] != 2 or values.shape[0] < 2:
        raise ValueError("Expected repeated baselines and two objective channels.")
    n = values.shape[-1]
    if g.ndim != 3 or g.shape[:2] != (2, n):
        raise ValueError("Expected one first-action gradient per objective and scene.")
    if any(arrays[key].shape != (len(values), n) for key in ("completed", "valid")):
        raise ValueError("Scene masks must cover all replays.")
    return (
        arrays["completed"].all(0)
        & arrays["valid"].all(0)
        & np.isfinite(values).all((0, 1))
        & np.isfinite(g).all((0, 2))
        & (np.linalg.norm(g, axis=-1) > 0).all(0)
        & (np.abs(values[0] - values[1]) <= 1e-5).all(0)
    )


def compare_directions(
    arrays: Mapping[str, np.ndarray],
) -> list[dict[str, int | float | str]]:
    """Count strict improvements and ties against both the reverse and baseline.

    Args:
        arrays: Named arrays from one policy and horizon in the return probe.

    Returns:
        Per-perturbation counts with the number of eligible and total scenes.
    """
    y, trials = arrays["objective"], arrays["trials"]
    keep = eligible_scenes(arrays)
    names = ("reward", "with_value", "random")
    if (
        trials.shape != (len(y), 2)
        or len(trials) < 8
        or (len(trials) - 2) % 6
        or not np.all(trials[:2] == [-1, 0])
    ):
        raise ValueError("Expected two baselines and complete symmetric replays.")
    rows = []
    for start in range(2, len(trials), 6):
        scale = float(trials[start, 1])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Expected a finite positive offset.")
        for index, name in enumerate(names):
            i = start + index * 2
            if not np.array_equal(trials[i : i + 2], [[index, scale], [index, -scale]]):
                raise ValueError("Missing or reordered perturbation pair.")
            for j, objective in enumerate(names[:2]):
                plus, minus = y[i, j, keep], y[i + 1, j, keep]
                base = y[j, j, keep]
                rows.append(
                    {
                        "scale": scale,
                        "direction": name,
                        "objective": objective,
                        "scenes": len(keep),
                        "eligible": int(keep.sum()),
                        "above_reverse": int((plus > minus).sum()),
                        "tied_reverse": int((plus == minus).sum()),
                        "above_base": int((plus > base).sum()),
                        "tied_base": int((plus == base).sum()),
                    }
                )
    return rows
