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

"""Measure separate hits against physical key geometry after each lift."""

from __future__ import annotations

import numpy as np


def task_goal(rows: list[dict], spec: dict) -> dict:
    instrument = np.asarray(rows[0]["objects"]["xylophone"][0])
    mallet = np.asarray(
        [
            state["objects"]["mallet"][0]
            for state in rows[: spec["control_step_limit"] + 1]
        ]
    )
    local = (mallet[:, :3, 3] - instrument[:3, 3]) @ instrument[:3, :3]
    first = 1
    completed = []
    for key in spec["keys"]:
        gap = local[:, 2] - spec["head_radius_m"] - key["surface_z"]
        inside = (np.abs(local[:, :2] - key["local_xy"]) <= key["local_half_xy"]).all(
            axis=1
        )
        eligible = np.flatnonzero(inside[first:] & (abs(gap[first:]) < 0.003)) + first
        if eligible.size == 0:
            break
        step = int(eligible[0])
        completed.append(
            {"key": key["key"], "step": step, "head_to_key_gap_m": float(gap[step])}
        )
        lifted = (
            np.flatnonzero(local[step + 1 :, 2] - local[step, 2] > 0.026) + step + 1
        )
        if lifted.size == 0:
            break
        first = int(lifted[0]) + 1
    ok = len(completed) == len(spec["keys"]) and first > completed[-1]["step"]
    return {
        "original_benchmark_achieved_before_cap": ok,
        "source_first_success_step": completed[-1]["step"] if ok else None,
        "source_benchmark_step_limit": spec["source_benchmark_step_limit"],
        "control_step_limit": spec["control_step_limit"],
        "ordered_strikes": completed,
    }
