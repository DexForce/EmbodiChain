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

"""World-space root drift on one uninterrupted physical replay per clip."""

from __future__ import annotations

import numpy as np

__all__: list[str] = []

_TIMES = (30, 60, 120)
_WINDOWS = {"500ms": 0.5, "2s": 2, "5s": 5}


def root_drift(
    error: np.ndarray, dt: float, *, include_start: bool = True
) -> dict[str, float | None]:
    """Measure signed position differences before reducing over time.

    Row zero is the physical start. The scene rollout excludes it from pose RMSE but needs
    it for the first displacement window. Never pad an unreached timestamp.
    """
    error = np.asarray(error, dtype=np.float64)
    xy = error[:, :2]
    measured = error if include_start else error[1:]
    result = {
        "root_xy_rmse_m": (
            float(np.sqrt(np.square(measured[:, :2]).sum(1).mean()))
            if len(measured)
            else None
        ),
        "root_z_rmse_m": (
            float(np.sqrt(np.square(measured[:, 2]).mean())) if len(measured) else None
        ),
    }
    for seconds in _TIMES:
        i = round(seconds / dt)
        result[f"xy_drift_{seconds}s_m"] = (
            float(np.linalg.norm(xy[i])) if i < len(xy) else None
        )
    for label, seconds in _WINDOWS.items():
        lag = round(seconds / dt)
        delta = xy[lag:] - xy[:-lag]
        result[f"xy_disp_rmse_{label}_m"] = (
            float(np.sqrt(np.square(delta).sum(1).mean())) if len(delta) else None
        )
    return result


def summarize_drift(rows: list[dict]) -> dict[str, float | int | None]:
    """Weight clips equally and report how many reached each time or lag."""
    result = {}
    rmse = [
        "root_xy_rmse_m",
        "root_z_rmse_m",
        *(f"xy_disp_rmse_{w}_m" for w in _WINDOWS),
    ]
    for field in rmse + [f"xy_drift_{t}s_m" for t in _TIMES]:
        values = [r[field] for r in rows if r.get(field) is not None]
        result[field + "_count"] = len(values)
        reduce = np.mean if field in rmse else np.median
        result[field] = float(reduce(values)) if values else None
    return result
