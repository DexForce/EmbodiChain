# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Efficiency, stability, and rliable-style statistical uncertainty metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import random
from typing import Any

from ..contracts import EfficiencySummary, StabilitySummary

__all__ = [
    "bootstrap_iqm",
    "bootstrap_paired_difference",
    "compute_efficiency_summary",
    "compute_stability_summary",
    "fixed_horizon_auc",
    "interquartile_mean",
    "performance_profile",
    "probability_of_improvement",
    "trapezoidal_auc",
]


def trapezoidal_auc(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    normalize: bool = True,
) -> float | None:
    """Compute trapezoidal area under ``(xs, ys)``, optionally normalized by span."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    pts = sorted(
        (float(x), float(y))
        for x, y in zip(xs, ys)
        if math.isfinite(float(x)) and math.isfinite(float(y))
    )
    if len(pts) < 2:
        return None
    span = pts[-1][0] - pts[0][0]
    if span <= 0.0:
        return None
    area = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        area += 0.5 * (y0 + y1) * (x1 - x0)
    return area / span if normalize else area


def fixed_horizon_auc(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    budget: float,
    anchor_zero: bool = True,
    carry_final: bool = True,
) -> float | None:
    """Integrate ``(xs, ys)`` strictly over a common budget window ``[0, budget]``.

    Unlike :func:`trapezoidal_auc`, which normalizes by each run's own span,
    :func:`fixed_horizon_auc` integrates over a shared horizon ``budget`` (steps
    or train-only wall-clock seconds), linearly interpolating at ``x = budget``
    when a run exceeds ``budget`` and optionally carrying the terminal value
    when a run completes early.
    """
    if budget <= 0.0 or not math.isfinite(budget):
        return None
    if len(xs) != len(ys) or not xs:
        return None
    raw_pts = sorted(
        (float(x), float(y))
        for x, y in zip(xs, ys)
        if math.isfinite(float(x)) and math.isfinite(float(y))
    )
    if not raw_pts:
        return None

    pts: list[tuple[float, float]] = list(raw_pts)
    if anchor_zero and pts[0][0] > 0.0:
        pts.insert(0, (0.0, 0.0))

    clipped: list[tuple[float, float]] = []
    for idx, (x, y) in enumerate(pts):
        if x < 0.0:
            continue
        if x <= budget:
            clipped.append((x, y))
            continue
        # First point past budget: linearly interpolate onto x = budget.
        if clipped:
            x0, y0 = clipped[-1]
            if x > x0:
                frac = (budget - x0) / (x - x0)
                y_end = y0 + frac * (y - y0)
                clipped.append((budget, y_end))
        elif idx > 0:
            x0, y0 = pts[idx - 1]
            if x > x0:
                frac = (budget - x0) / (x - x0)
                y_end = y0 + frac * (y - y0)
                clipped.append((0.0, y0))
                clipped.append((budget, y_end))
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


def compute_efficiency_summary(
    eval_history: Sequence[Mapping[str, Any]],
    *,
    metric_key: str = "success_rate",
    threshold: float = 0.80,
    sustain_evals: int = 3,
    train_wall_time_key: str = "train_only_wall_time_s",
    fixed_wall_time_budget_s: float | None = None,
) -> EfficiencySummary:
    """Compute sample-efficiency and wall-clock-efficiency summaries from eval points.

    Each entry in ``eval_history`` should supply ``step`` (or ``global_step``),
    ``wall_time_s`` (optional), ``train_only_wall_time_s`` / ``train_wall_sec``
    (optional pure-training clock excluding setup and evaluation), and
    ``metric_key``.
    """
    steps: list[float] = []
    times: list[float] = []
    train_times: list[float] = []
    values_for_steps: list[float] = []
    values_for_times: list[float] = []
    values_for_train_times: list[float] = []

    first_hit_step: int | None = None
    sustained_step: int | None = None
    sustained_time: float | None = None
    sustained_train_time: float | None = None
    consecutive = 0
    window_start_step: int | None = None
    window_start_time: float | None = None
    window_start_train_time: float | None = None

    for point in eval_history:
        raw_val = point.get(metric_key)
        raw_step = point.get("step", point.get("global_step", point.get("env_steps")))
        raw_time = point.get("wall_time_s", point.get("wall_sec"))
        raw_train_time = point.get(
            train_wall_time_key,
            point.get("train_wall_sec", point.get("train_only_wall_sec")),
        )
        if raw_val is None or raw_step is None:
            continue
        val = float(raw_val)
        step = int(raw_step)
        if not math.isfinite(val):
            continue
        steps.append(float(step))
        values_for_steps.append(val)
        t_val: float | None = None
        if raw_time is not None and math.isfinite(float(raw_time)):
            t_val = float(raw_time)
            times.append(t_val)
            values_for_times.append(val)
        tt_val: float | None = None
        if raw_train_time is not None and math.isfinite(float(raw_train_time)):
            tt_val = float(raw_train_time)
            train_times.append(tt_val)
            values_for_train_times.append(val)

        if val >= threshold:
            if first_hit_step is None:
                first_hit_step = step
            if consecutive == 0:
                window_start_step = step
                window_start_time = t_val
                window_start_train_time = tt_val
            consecutive += 1
            if sustained_step is None and consecutive >= max(1, sustain_evals):
                sustained_step = window_start_step
                sustained_time = window_start_time
                sustained_train_time = window_start_train_time
        else:
            consecutive = 0
            window_start_step = None
            window_start_time = None
            window_start_train_time = None

    fixed_wall_auc: float | None = None
    if fixed_wall_time_budget_s is not None and fixed_wall_time_budget_s > 0.0:
        time_axis = train_times if train_times else times
        time_vals = values_for_train_times if train_times else values_for_times
        fixed_wall_auc = fixed_horizon_auc(
            time_axis,
            time_vals,
            budget=float(fixed_wall_time_budget_s),
            anchor_zero=True,
            carry_final=True,
        )

    return EfficiencySummary(
        sample_auc=trapezoidal_auc(steps, values_for_steps, normalize=True),
        wall_time_auc=trapezoidal_auc(times, values_for_times, normalize=True),
        steps_to_threshold_first_hit=first_hit_step,
        steps_to_threshold_sustained=sustained_step,
        wall_time_to_threshold_s=sustained_time,
        train_only_wall_time_s=(max(train_times) if train_times else None),
        train_only_wall_time_auc=trapezoidal_auc(
            train_times, values_for_train_times, normalize=True
        ),
        train_only_wall_time_to_threshold_s=sustained_train_time,
        fixed_wall_time_budget_s=(
            float(fixed_wall_time_budget_s)
            if fixed_wall_time_budget_s is not None
            else None
        ),
        fixed_wall_time_auc=fixed_wall_auc,
        threshold=threshold,
        sustain_evals=sustain_evals,
    )


def compute_stability_summary(
    eval_history: Sequence[Mapping[str, Any]],
    *,
    metric_key: str = "success_rate",
    threshold: float = 0.80,
    nan_count: int = 0,
    oom_count: int = 0,
    crash_count: int = 0,
    skipped_updates: int = 0,
) -> StabilitySummary:
    """Count numerical anomalies and post-threshold regressions below ``threshold``."""
    reached = False
    drops = 0
    for point in eval_history:
        raw_val = point.get(metric_key)
        if raw_val is None:
            continue
        val = float(raw_val)
        if not math.isfinite(val):
            nan_count += 1
            continue
        if val >= threshold:
            reached = True
        elif reached:
            drops += 1
    return StabilitySummary(
        nan_count=int(nan_count),
        oom_count=int(oom_count),
        crash_count=int(crash_count),
        skipped_updates=int(skipped_updates),
        post_threshold_drops=drops,
    )


def interquartile_mean(values: Sequence[float]) -> float | None:
    """Compute the exact 25%-trimmed interquartile mean (IQM, per ``rliable``).

    Discards the bottom 25% and top 25% of sorted finite scores with exact
    fractional boundary weights when ``len(values)`` is not divisible by 4.
    """
    clean = sorted(float(v) for v in values if math.isfinite(float(v)))
    n = len(clean)
    if n == 0:
        return None
    if n < 4:
        return sum(clean) / n
    lo = 0.25 * n
    hi = 0.75 * n
    total = 0.0
    weight_sum = 0.0
    for idx, val in enumerate(clean):
        left = max(float(idx), lo)
        right = min(float(idx + 1), hi)
        if right > left:
            w = right - left
            total += w * val
            weight_sum += w
    return (total / weight_sum) if weight_sum > 0.0 else None


def _percentile_ci(
    samples: Sequence[float], confidence: float
) -> tuple[float | None, float | None]:
    if not samples:
        return None, None
    ordered = sorted(samples)
    alpha = 0.5 * (1.0 - confidence)
    lo_idx = max(0, min(len(ordered) - 1, int(math.floor(alpha * len(ordered)))))
    hi_idx = max(
        0, min(len(ordered) - 1, int(math.ceil((1.0 - alpha) * len(ordered))) - 1)
    )
    return ordered[lo_idx], ordered[hi_idx]


def bootstrap_iqm(
    scores_by_task: Mapping[str, Sequence[float]],
    *,
    num_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float | None]:
    """Estimate IQM and stratified-bootstrap CI across tasks (``rliable`` style).

    Each task's seeds are resampled independently with replacement on every
    bootstrap replicate so task weights stay balanced even with unequal seeds.
    """
    cleaned: dict[str, list[float]] = {}
    for task, vals in sorted(scores_by_task.items()):
        finite = [float(v) for v in vals if math.isfinite(float(v))]
        if finite:
            cleaned[str(task)] = finite
    if not cleaned:
        return {"iqm": None, "mean": None, "ci_low": None, "ci_high": None}

    flat = [v for vals in cleaned.values() for v in vals]
    point_iqm = interquartile_mean(flat)
    # Equal-task-weight mean across tasks.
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
    ci_lo, ci_hi = _percentile_ci(boot, confidence)
    return {
        "iqm": point_iqm,
        "mean": point_mean,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
    }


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
    """Compute ``P(candidate > baseline)`` across matched tasks with stratified CI.

    Follows Agarwal et al. (NeurIPS 2021, ``rliable``): per-task Mann-Whitney U
    statistic averaged equally across shared tasks, with stratified bootstrap CI.
    """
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
    ci_lo, ci_hi = _percentile_ci(boot, confidence)
    return {
        "prob": point_prob,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "num_tasks": len(pairs),
    }


def performance_profile(
    scores_by_task: Mapping[str, Sequence[float]],
    *,
    thresholds: Sequence[float] = (
        0.0,
        0.2,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.85,
        0.9,
        0.95,
        1.0,
    ),
) -> list[dict[str, float]]:
    """Compute fraction of runs reaching ``score >= tau`` across thresholds ``tau``.

    Tasks receive equal weight (averaging each task's within-task pass fraction)
    so tasks with different seed counts do not bias the profile.
    """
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


def bootstrap_paired_difference(
    candidate_scores: Sequence[float],
    baseline_scores: Sequence[float],
    *,
    num_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float | None]:
    """Estimate a paired bootstrap confidence interval for ``candidate - baseline``."""
    if len(candidate_scores) != len(baseline_scores) or not candidate_scores:
        return {"mean_diff": None, "ci_low": None, "ci_high": None}
    diffs = [float(a) - float(b) for a, b in zip(candidate_scores, baseline_scores)]
    n = len(diffs)
    mean_diff = sum(diffs) / n
    if n == 1:
        return {"mean_diff": mean_diff, "ci_low": mean_diff, "ci_high": mean_diff}
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(max(1, num_resamples)):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        samples.append(total / n)
    ci_lo, ci_hi = _percentile_ci(samples, confidence)
    return {
        "mean_diff": mean_diff,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
    }
