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

"""Validate scene 21 from measured spring travel and return."""

from __future__ import annotations

import numpy as np

from button_native_goal import STEP_LIMIT, _home

__all__ = ["card_press_goal"]

EXPECTED_BUTTONS = ["button0"] * 9 + ["button1", "button2"]


def card_press_goal(rows: list[dict], spec: dict) -> dict:
    """Check full presses against each spring's measured unloaded position."""
    events = []
    travel = {}
    all_released = True
    for uid, (lower, upper) in spec["fixture_limits"].items():
        values = np.asarray([row["articulations"][uid][0][0] for row in rows])
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite spring position for {uid}")
        rest = float(values[0])
        span = rest - lower
        if span < 0.8 * (upper - lower):
            raise ValueError(f"Spring {uid} did not start at its unloaded position")
        rest_threshold = rest - 0.1 * span
        down_threshold = lower + 0.15 * span
        down = None
        armed = True
        for step, value in enumerate(values):
            if value >= rest_threshold:
                armed = True
                if down is not None:
                    events.append({"down": down, "up": step, "button": uid})
                    down = None
            elif armed and value <= down_threshold:
                down = step
                armed = False
        all_released &= values[-1] >= rest_threshold
        travel[uid] = {
            "rest_m": rest,
            "minimum_m": float(values.min()),
            "maximum_stroke_m": float(rest - values.min()),
            "final_m": float(values[-1]),
        }
    events.sort(key=lambda item: item["down"])
    exact_order = [e["button"] for e in events] == EXPECTED_BUTTONS
    home, park = _home(rows)
    start = events[-1]["up"] if events else len(rows)
    hits = np.flatnonzero(home[start : STEP_LIMIT + 1]) + start
    returned = len(hits) > 0 and bool(home[-1])
    passed = bool(exact_order and returned and all_released)
    return {
        "original_benchmark_achieved_before_cap": passed,
        "source_first_success_step": int(hits[0]) if passed else None,
        "control_step_limit": STEP_LIMIT,
        "ordered_spring_events": events,
        "all_buttons_released": bool(all_released),
        "measured_spring_travel": travel,
        "terminal_arm_reset": park,
    }
