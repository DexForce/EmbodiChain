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

"""Efficiency, stability, and paired bootstrap uncertainty metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import random
from typing import Any

from ..contracts import EfficiencySummary, StabilitySummary

__all__ = [
    "bootstrap_paired_difference",
    "compute_efficiency_summary",
    "compute_stability_summary",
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


def compute_efficiency_summary(
    eval_history: Sequence[Mapping[str, Any]],
    *,
    metric_key: str = "success_rate",
    threshold: float = 0.80,
    sustain_evals: int = 3,
) -> EfficiencySummary:
    """Compute sample-efficiency and wall-clock-efficiency summaries from eval points.

    Each entry in ``eval_history`` should supply ``step`` (or ``global_step``),
    ``wall_time_s`` (optional), and ``metric_key``.
    """
    steps: list[float] = []
    times: list[float] = []
    values_for_steps: list[float] = []
    values_for_times: list[float] = []

    first_hit_step: int | None = None
    sustained_step: int | None = None
    sustained_time: float | None = None
    consecutive = 0
    window_start_step: int | None = None
    window_start_time: float | None = None

    for point in eval_history:
        raw_val = point.get(metric_key)
        raw_step = point.get("step", point.get("global_step"))
        raw_time = point.get("wall_time_s")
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

        if val >= threshold:
            if first_hit_step is None:
                first_hit_step = step
            if consecutive == 0:
                window_start_step = step
                window_start_time = t_val
            consecutive += 1
            if sustained_step is None and consecutive >= max(1, sustain_evals):
                sustained_step = window_start_step
                sustained_time = window_start_time
        else:
            consecutive = 0
            window_start_step = None
            window_start_time = None

    return EfficiencySummary(
        sample_auc=trapezoidal_auc(steps, values_for_steps, normalize=True),
        wall_time_auc=trapezoidal_auc(times, values_for_times, normalize=True),
        steps_to_threshold_first_hit=first_hit_step,
        steps_to_threshold_sustained=sustained_step,
        wall_time_to_threshold_s=sustained_time,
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
    samples.sort()
    alpha = 0.5 * (1.0 - confidence)
    lo_idx = max(0, min(len(samples) - 1, int(math.floor(alpha * len(samples)))))
    hi_idx = max(
        0, min(len(samples) - 1, int(math.ceil((1.0 - alpha) * len(samples))) - 1)
    )
    return {
        "mean_diff": mean_diff,
        "ci_low": samples[lo_idx],
        "ci_high": samples[hi_idx],
    }
