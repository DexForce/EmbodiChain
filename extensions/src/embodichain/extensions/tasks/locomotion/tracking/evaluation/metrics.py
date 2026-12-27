# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Compute common clip statistics from measured physical transitions."""

from __future__ import annotations

import numpy as np
import torch
from .drift import root_drift, summarize_drift

__all__: list[str] = []


def clip_metrics(
    sums: dict[str, torch.Tensor],
    position_error: np.ndarray,
    dt: float,
    reference_steps: int,
    failed: bool,
) -> dict:
    """Use frame zero for drift only. Include each usable successor through termination."""
    steps = len(position_error) - 1
    return dict(
        reference_steps=reference_steps,
        measured_steps=steps,
        failed=failed,
        complete=not failed and steps == reference_steps,
        coverage=steps / reference_steps,
        tracking_rmse={
            key: float((value / steps).sqrt()) if steps else None
            for key, value in sums.items()
        },
        **root_drift(position_error, dt),
    )


def summary(rows: list[dict], *, invalid: int) -> dict:
    """Reduce each clip once, using the same mask and units across deployments."""
    return dict(
        clips=len(rows),
        complete=sum(r["complete"] for r in rows),
        complete_under_50cm=sum(
            r["complete"] and r["tracking_rmse"]["root_pos"] <= 0.5 for r in rows
        ),
        coverage=float(np.mean([r["coverage"] for r in rows])),
        reward=sum(r["normalized_return"] for r in rows) / len(rows),
        invalid=invalid,
        **summarize_drift(rows),
    )


def by_source(rows: list[dict], sources: dict[str, str]) -> dict:
    """Macro-average full held-out clips by source, including early failures."""
    groups = {}
    for row in rows:
        groups.setdefault(sources[row["clip"]], []).append(row)
    result = {}
    for source, clips in groups.items():
        scores = summary(
            clips, invalid=sum("invalid_transition" in r["end_reasons"] for r in clips)
        )
        scores["success_rate"] = scores["complete"] / len(clips)
        for key in ("body_pos", "root_pos"):
            values = [r["tracking_rmse"][key] for r in clips if r["measured_steps"]]
            scores[key + "_rmse_m"] = float(np.mean(values)) if values else None
        result[source] = scores
    return result
