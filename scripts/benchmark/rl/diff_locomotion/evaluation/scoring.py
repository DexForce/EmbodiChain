# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Shared scalar learning-curve metrics for DexSim, Isaac Lab and offline studies."""

from __future__ import annotations

from typing import Any

__all__ = ["confirmed_index", "normalized_auc", "summarize_learning_curve"]

Curve = list[dict[str, Any]]


def confirmed_index(
    records: Curve, success_threshold: float = 0.80, consecutive: int = 3
) -> int | None:
    """Find the checkpoint that confirms the first qualifying streak.

    Args:
        records: Chronological evaluations.
        success_threshold: Required fraction of successful scenes at each point.
        consecutive: Number of qualifying evaluations in a row.

    Returns:
        Index of the last evaluation in the streak, or None if unconfirmed.
    """
    if consecutive < 1:
        raise ValueError("A streak needs at least one observation.")
    streak = 0
    for i, row in enumerate(records):
        streak = streak + 1 if row["eval_success"] >= success_threshold else 0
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
    """Integrate a scalar by the trapezoidal rule over the observed span.

    Args:
        records: Nonempty evaluations ordered along the axis.
        metric: Name of the measured scalar.
        axis: Sample or time field.
        anchor_zero: Include setup time by prepending the origin if needed.

    Returns:
        Mean over the interval, or the final value for a zero-length interval.
    """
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


def summarize_learning_curve(
    records: Curve,
    *,
    success_threshold: float = 0.80,
    consecutive: int = 3,
    drop_margin: float = 0.10,
) -> dict[str, Any]:
    """Score one run, preserving the historical summary fields.

    Args:
        records: Chronological evaluations with success fractions and returns.
        success_threshold: Required success fraction.
        consecutive: Streak length that confirms success.
        drop_margin: Distance below threshold defining a major drop.

    Returns:
        Normalized areas, endpoints, first confirmation and subsequent losses.
    """
    if not records:
        return {}
    last = records[-1]
    index = confirmed_index(records, success_threshold, consecutive)
    hit = records[index] if index is not None else None
    after = (
        [r["eval_success"] for r in records[index + 1 :]] if index is not None else []
    )
    events = sum(
        a >= success_threshold > b for a, b in zip([success_threshold, *after], after)
    )
    return {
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
