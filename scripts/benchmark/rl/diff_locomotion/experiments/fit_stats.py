# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Summarize the optional actor regression trace without loading Torch."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

__all__ = ["fit_metrics"]

_PHASES = ("index_ms", "gather_ms", "backward_ms", "norm_wait_ms", "adam_ms")


def _drop(probes: list[dict[str, float]], population: str) -> float | None:
    fractions = []
    for q in probes:
        before = q[population + "_before"]
        if before > 0 and q[population + "_n"] > 0:
            fractions.append(100 * (1 - q[population + "_after"] / before))
    return mean(fractions) if fractions else None


def fit_metrics(
    path: Path, settings: dict[str, Any], end: int
) -> dict[str, float | None]:
    """Compute costs and fixed-target error reductions for one actor-fit run.

    Args:
        path: Per-window JSONL trace produced by FitProbe.
        settings: Resolved training arguments, including rollout dimensions.
        end: Expected final sample count.

    Returns:
        Stage times, sample coverage and percentage reductions in weighted
        squared error. Unseen-row statistics are absent for full batches.
    """
    rows = settings["num_envs"] * settings["horizon"]
    updates, remainder = divmod(end, rows)
    fits = settings["nabla_steps"]
    batch = min(rows, settings["nabla_minibatch_size"] or rows)
    critic = settings["shac_critic_minibatches"] * settings["shac_critic_epochs"]
    trace = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if remainder or not updates or len(trace) != updates:
        raise ValueError(f"{path}: expected {updates} complete windows.")
    probes = []
    detailed = []
    clean = []
    for i, r in enumerate(trace, 1):
        if r["step"] != i or r["steps"] != fits or r["skipped_update"]:
            raise ValueError(f"{path}: incomplete actor fit at window {i}.")
        counts = (r["critic_updates"], r["critic_skipped_updates"])
        if (
            sum(counts) != critic
            or min(counts) < 0
            or not all(float(x).is_integer() for x in counts)
        ):
            raise ValueError(f"{path}: incorrect critic count at window {i}.")
        inspect = i == 1 or i % 30 == 0
        if inspect != ("costs" in r) or inspect != ("quality" in r):
            raise ValueError(f"{path}: missing or unexpected probe at window {i}.")
        for phase in ("fit_ms", "target_ms", "graph_ms", "rest_ms", "probe_ms"):
            if not math.isfinite(r[phase]) or r[phase] < 0:
                raise ValueError(f"{path}: invalid {phase} at window {i}.")
        if not inspect:
            clean.append(r["fit_ms"])
            continue
        q = r["quality"]
        if len(r["costs"]) != fits or not 0 < q["unique"] <= min(rows, fits * batch):
            raise ValueError(f"{path}: inconsistent sampling at window {i}.")
        if batch == rows and (q["unique"] != rows or q["unseen_n"] != 0):
            raise ValueError(f"{path}: expected full-batch coverage at window {i}.")
        if not all(math.isfinite(v) and v >= 0 for v in q.values()):
            raise ValueError(f"{path}: invalid regression statistics at window {i}.")
        for field in ("n", "before", "after", "move"):
            if not math.isclose(
                q["seen_" + field] + q["unseen_" + field],
                q["all_" + field],
                rel_tol=2.0e-5,
                abs_tol=1.0e-8,
            ):
                raise ValueError(
                    f"{path}: inconsistent seen/unseen {field} at window {i}."
                )
        if any(
            not math.isfinite(c[k]) or c[k] < 0 for c in r["costs"] for k in _PHASES
        ):
            raise ValueError(f"{path}: invalid fit timing at window {i}.")
        probes.append(q)
        if i > 1:
            detailed.append(r)
    result: dict[str, float | None] = {
        "rows_per_fit": batch,
        "fits_per_window": fits,
        "probe_count": len(probes),
        "fit_clean_ms": mean(clean) if clean else None,
        "coverage": 100 * mean(q["unique"] / rows for q in probes),
        "critic_updates": sum(r["critic_updates"] for r in trace),
        "critic_skips": sum(r["critic_skipped_updates"] for r in trace),
        "critic_skip_windows": sum(r["critic_skipped_updates"] > 0 for r in trace),
    }
    for stage in ("graph", "target", "fit", "rest", "probe"):
        result[stage + "_sec"] = sum(r[stage + "_ms"] for r in trace) / 1000
    for population in ("all", "seen", "unseen"):
        result[population + "_drop"] = _drop(probes, population)
    movements = [q for q in probes if q["all_n"] > 0 and q["all_before"] > 0]
    result["all_step"] = (
        mean(100 * math.sqrt(q["all_move"] / q["all_before"]) for q in movements)
        if movements
        else None
    )
    result["all_projection"] = (
        mean(
            50 * (q["all_before"] + q["all_move"] - q["all_after"]) / q["all_before"]
            for q in movements
        )
        if movements
        else None
    )
    result["all_worse"] = (
        mean(100 * int(q["all_after"] > q["all_before"]) for q in movements)
        if movements
        else None
    )
    if detailed:
        result["fit_cross_ms"] = mean(r["fit_ms"] for r in detailed)
        for phase in _PHASES:
            result[phase] = mean(sum(x[phase] for x in r["costs"]) for r in detailed)
        result["misc_ms"] = mean(
            r["fit_ms"] - sum(c[k] for c in r["costs"] for k in _PHASES)
            for r in detailed
        )
    return result
