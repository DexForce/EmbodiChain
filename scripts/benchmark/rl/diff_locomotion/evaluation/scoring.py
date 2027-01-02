# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Shared scalar learning-curve and rliable statistical metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import random
from typing import Any

__all__ = [
    "confirmed_index",
    "fixed_budget_auc",
    "interquartile_mean",
    "normalized_auc",
    "performance_profile",
    "probability_of_improvement",
    "stratified_bootstrap_iqm",
    "summarize_learning_curve",
]

Curve = list[dict[str, Any]]


def confirmed_index(
    records: Curve,
    success_threshold: float = 0.80,
    consecutive: int = 3,
    *,
    metric: str = "eval_success",
) -> int | None:
    """Find the checkpoint that confirms the first qualifying streak."""
    if consecutive < 1:
        raise ValueError("A streak needs at least one observation.")
    streak = 0
    for i, row in enumerate(records):
        val = row.get(metric)
        streak = (
            streak + 1 if val is not None and float(val) >= success_threshold else 0
        )
        if streak >= consecutive:
            return i
    return None


def normalized_auc(
    records: Curve,
    metric: str = "eval_success",
    *,
    axis: str = "env_steps",
    anchor_zero: bool = False,
) -> float:
    """Integrate a scalar by the trapezoidal rule over the observed span."""
    points = [(r[axis], r[metric]) for r in records]
    if not points:
        raise ValueError("Integration needs an observation.")
    if anchor_zero and points[0][0] > 0:
        points.insert(0, (0, 0.0))
    area = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x1 < x0:
            raise ValueError(f"Curve is out of order on {axis}.")
        area += (x1 - x0) * (y0 + y1) / 2
    span = points[-1][0] - points[0][0]
    return area / span if span > 0 else float(points[-1][1])


def fixed_budget_auc(
    records: Curve,
    metric: str = "eval_success",
    *,
    axis: str = "train_wall_sec",
    budget: float,
    anchor_zero: bool = True,
    carry_final: bool = True,
) -> float | None:
    """Integrate ``metric`` over a common budget window ``[0, budget]``.

    Eliminates unequal-span distortion when comparing wall-clock efficiency of
    methods that finish the same step budget in different amounts of GPU time.
    """
    if budget <= 0.0 or not math.isfinite(budget) or not records:
        return None
    raw: list[tuple[float, float]] = []
    for r in records:
        xv = r.get(axis)
        yv = r.get(metric)
        if xv is None or yv is None:
            continue
        fx, fy = float(xv), float(yv)
        if math.isfinite(fx) and math.isfinite(fy):
            raw.append((fx, fy))
    if not raw:
        return None
    pts = sorted(raw, key=lambda p: p[0])
    if anchor_zero and pts[0][0] > 0.0:
        pts.insert(0, (0.0, 0.0))
    clipped: list[tuple[float, float]] = []
    for idx, (x, y) in enumerate(pts):
        if x < 0.0:
            continue
        if x <= budget:
            clipped.append((x, y))
            continue
        if clipped:
            x0, y0 = clipped[-1]
            if x > x0:
                frac = (budget - x0) / (x - x0)
                clipped.append((budget, y0 + frac * (y - y0)))
        elif idx > 0:
            x0, y0 = pts[idx - 1]
            if x > x0:
                frac = (budget - x0) / (x - x0)
                clipped.append((0.0, y0))
                clipped.append((budget, y0 + frac * (y - y0)))
        break
    if not clipped:
        return None
    if clipped[-1][0] < budget:
        if not carry_final:
            return None
        clipped.append((budget, clipped[-1][1]))
    if len(clipped) < 2:
        return float(clipped[-1][1])
    area = 0.0
    for (x0, y0), (x1, y1) in zip(clipped, clipped[1:]):
        area += 0.5 * (y0 + y1) * (x1 - x0)
    return area / float(budget)


def summarize_learning_curve(
    records: Curve,
    *,
    success_threshold: float = 0.80,
    consecutive: int = 3,
    drop_margin: float = 0.10,
) -> dict[str, Any]:
    """Score one run, preserving historical fields and adding train-only wall clock."""
    if not records:
        return {}
    last = records[-1]
    index = confirmed_index(records, success_threshold, consecutive)
    hit = records[index] if index is not None else None
    first_hit = next(
        (r for r in records if float(r.get("eval_success", 0.0)) >= success_threshold),
        None,
    )
    after = (
        [r["eval_success"] for r in records[index + 1 :]] if index is not None else []
    )
    events = sum(
        a >= success_threshold > b for a, b in zip([success_threshold, *after], after)
    )
    has_train_wall = all(r.get("train_wall_sec") is not None for r in records)
    out: dict[str, Any] = {
        "final_env_steps": int(last["env_steps"]),
        "final_wall_sec": float(last["wall_sec"]),
        "final_success": float(last["eval_success"]),
        "best_success": float(max(r["eval_success"] for r in records)),
        "final_return": float(last["eval_return"]),
        "best_return": float(max(r["eval_return"] for r in records)),
        "sample_efficiency_auc": normalized_auc(records),
        "learning_efficiency_auc": normalized_auc(
            records, axis="wall_sec", anchor_zero=True
        ),
        "steps_to_80pct_3x": int(hit["env_steps"]) if hit else None,
        "wall_sec_to_80pct_3x": float(hit["wall_sec"]) if hit else None,
        "post_threshold_drops_below_80": sum(v < success_threshold for v in after),
        "post_threshold_drops_below_70": sum(
            v < success_threshold - drop_margin for v in after
        ),
        "post_threshold_drop_events_below_80": events,
        "end_to_end_sps": float(last["env_steps"] / max(last["wall_sec"], 1e-6)),
    }
    if has_train_wall:
        out["train_wall_sec_to_80pct_3x"] = (
            float(hit["train_wall_sec"]) if hit else None
        )
        out["train_wall_sec_to_80pct_first"] = (
            float(first_hit["train_wall_sec"]) if first_hit else None
        )
        out["train_only_learning_efficiency_auc"] = normalized_auc(
            records, axis="train_wall_sec", anchor_zero=True
        )
    return out


def interquartile_mean(values: Sequence[float]) -> float | None:
    """Compute exact 25%-trimmed interquartile mean (IQM, per ``rliable``)."""
    clean = sorted(float(v) for v in values if math.isfinite(float(v)))
    n = len(clean)
    if n == 0:
        return None
    if n < 4:
        return sum(clean) / n
    lo, hi = 0.25 * n, 0.75 * n
    total = 0.0
    w_sum = 0.0
    for idx, val in enumerate(clean):
        left = max(float(idx), lo)
        right = min(float(idx + 1), hi)
        if right > left:
            w = right - left
            total += w * val
            w_sum += w
    return (total / w_sum) if w_sum > 0.0 else None


def _percentile_ci(
    samples: Sequence[float], confidence: float
) -> tuple[float | None, float | None]:
    if not samples:
        return None, None
    ordered = sorted(samples)
    alpha = 0.5 * (1.0 - confidence)
    lo_i = max(0, min(len(ordered) - 1, int(math.floor(alpha * len(ordered)))))
    hi_i = max(
        0, min(len(ordered) - 1, int(math.ceil((1.0 - alpha) * len(ordered))) - 1)
    )
    return ordered[lo_i], ordered[hi_i]


def stratified_bootstrap_iqm(
    scores_by_task: Mapping[str, Sequence[float]],
    *,
    num_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float | None]:
    """Stratified-bootstrap IQM and CI across tasks (``rliable`` convention)."""
    cleaned: dict[str, list[float]] = {}
    for task, vals in sorted(scores_by_task.items()):
        finite = [float(v) for v in vals if math.isfinite(float(v))]
        if finite:
            cleaned[str(task)] = finite
    if not cleaned:
        return {"iqm": None, "mean": None, "ci_low": None, "ci_high": None}
    flat = [v for vals in cleaned.values() for v in vals]
    point_iqm = interquartile_mean(flat)
    point_mean = sum(sum(v) / len(v) for v in cleaned.values()) / len(cleaned)
    if all(len(v) == 1 for v in cleaned.values()) and len(cleaned) == 1:
        return {
            "iqm": point_iqm,
            "mean": point_mean,
            "ci_low": point_iqm,
            "ci_high": point_iqm,
        }
    rng = random.Random(seed)
    boot: list[float] = []
    task_lists = list(cleaned.values())
    for _ in range(max(1, num_resamples)):
        sample_flat: list[float] = []
        for vals in task_lists:
            m = len(vals)
            for _ in range(m):
                sample_flat.append(vals[rng.randrange(m)])
        est = interquartile_mean(sample_flat)
        if est is not None:
            boot.append(est)
    lo, hi = _percentile_ci(boot, confidence)
    return {"iqm": point_iqm, "mean": point_mean, "ci_low": lo, "ci_high": hi}


def _mann_whitney_prob(xs: Sequence[float], ys: Sequence[float]) -> float:
    wins = 0.0
    total = len(xs) * len(ys)
    for x in xs:
        for y in ys:
            if x > y:
                wins += 1.0
            elif x == y:
                wins += 0.5
    return wins / float(total)


def probability_of_improvement(
    candidate_by_task: Mapping[str, Sequence[float]],
    baseline_by_task: Mapping[str, Sequence[float]],
    *,
    num_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float | int | None]:
    """Mann-Whitney ``P(candidate > baseline)`` averaged across shared tasks."""
    shared = sorted(set(candidate_by_task).intersection(baseline_by_task))
    pairs: list[tuple[list[float], list[float]]] = []
    for task in shared:
        xs = [float(v) for v in candidate_by_task[task] if math.isfinite(float(v))]
        ys = [float(v) for v in baseline_by_task[task] if math.isfinite(float(v))]
        if xs and ys:
            pairs.append((xs, ys))
    if not pairs:
        return {"prob": None, "ci_low": None, "ci_high": None, "num_tasks": 0}
    point_prob = sum(_mann_whitney_prob(xs, ys) for xs, ys in pairs) / len(pairs)
    rng = random.Random(seed)
    boot: list[float] = []
    for _ in range(max(1, num_resamples)):
        acc = 0.0
        for xs, ys in pairs:
            nx, ny = len(xs), len(ys)
            bxs = [xs[rng.randrange(nx)] for _ in range(nx)]
            bys = [ys[rng.randrange(ny)] for _ in range(ny)]
            acc += _mann_whitney_prob(bxs, bys)
        boot.append(acc / len(pairs))
    lo, hi = _percentile_ci(boot, confidence)
    return {"prob": point_prob, "ci_low": lo, "ci_high": hi, "num_tasks": len(pairs)}


def performance_profile(
    scores_by_task: Mapping[str, Sequence[float]],
    *,
    thresholds: Sequence[float] = (0.50, 0.70, 0.80, 0.85, 0.90, 0.95),
) -> list[dict[str, float]]:
    """Equal-task-weight fraction of runs achieving ``score >= tau``."""
    cleaned: list[list[float]] = []
    for _, vals in sorted(scores_by_task.items()):
        finite = [float(v) for v in vals if math.isfinite(float(v))]
        if finite:
            cleaned.append(finite)
    if not cleaned:
        return []
    out: list[dict[str, float]] = []
    for tau in thresholds:
        t = float(tau)
        per_task = [sum(1 for v in vals if v >= t) / len(vals) for vals in cleaned]
        out.append({"threshold": t, "fraction": sum(per_task) / len(per_task)})
    return out
