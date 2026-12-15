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

"""Check the three physical swap phases and confirmed spring returns."""

from __future__ import annotations

import numpy as np

from button_native_goal import STEP_LIMIT, _home, _swapped

__all__ = ["mat_swap_goal"]


def mat_swap_goal(rows: list[dict], spec: dict) -> dict:
    """Verify actual transport, each spring confirmation, and terminal homing."""
    values = np.asarray([row["articulations"]["button0"][0][0] for row in rows])
    lower, upper = spec["fixture_limits"]["button0"]
    rest = float(values[0])
    span = rest - lower
    if not np.isfinite(values).all() or span < 0.8 * (upper - lower):
        raise ValueError("Invalid confirmation spring state at reset")
    intervals = []
    pending = None
    for step, value in enumerate(values):
        if pending is None and value <= lower + 0.15 * span:
            pending = step
        elif pending is not None and value >= rest - 0.10 * span:
            intervals.append((pending, step, "button0"))
            pending = None
    assignment_valid, placements = _swapped(
        rows, intervals, spec["support_local_xyz_m"]
    )
    home, park = _home(rows)
    start = intervals[-1][1] if intervals else len(rows)
    hits = np.flatnonzero(home[start : STEP_LIMIT + 1]) + start
    success = len(intervals) == 3 and assignment_valid and bool(len(hits) and home[-1])
    return {
        "original_benchmark_achieved_before_cap": success,
        "source_first_success_step": int(hits[0]) if success else None,
        "control_step_limit": STEP_LIMIT,
        "press_intervals": intervals,
        "spring_stroke_m": rest - float(values.min()),
        "terminal_arm_reset": park,
        **placements,
    }
