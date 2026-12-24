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
    """Reduce each clip once, using the same mask and units for both state layouts."""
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
