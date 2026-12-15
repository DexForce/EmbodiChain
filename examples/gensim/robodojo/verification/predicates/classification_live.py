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

"""Evaluate live generation-specific category assignments."""

from __future__ import annotations

import numpy as np

from button_native_goal import _home


def classification_goal(rows, spec):
    completed, parked = _home(rows)
    per_item = {}
    for uid, fixture in spec["assignments"].items():
        basket = np.asarray([r["objects"][fixture][0] for r in rows])
        world = np.asarray([r["objects"][uid][0] for r in rows])
        position = (world[:, :3, 3] - basket[:, :3, 3])[:, None, :] @ basket[:, :3, :3]
        local = position[:, 0]
        dims = np.asarray(spec["inner_size"][fixture])
        contained = (
            (np.abs(local[:, :2]) < dims[:2] / 2).all(axis=1)
            & (local[:, 2] > 0)
            & (local[:, 2] < dims[2])
        )
        lift = float((world[:, 2, 3] - world[0, 2, 3]).max())
        completed &= contained & (lift > 0.04)
        per_item[uid] = {
            "basket": fixture,
            "contained": bool(contained[-1]),
            "basket_local_m": local[-1].tolist(),
            "maximum_lift_m": lift,
        }
    cap = spec["control_step_limit"]
    horizon = spec.get("execution_validation_horizon", cap)
    source_benchmark = spec.get("source_benchmark_step_limit", cap)
    hits = np.flatnonzero(completed[1 : horizon + 1]) + 1
    physically_complete = bool(len(hits) and completed[-1])
    return {
        "original_benchmark_achieved_before_cap": bool(
            physically_complete and hits[0] <= source_benchmark
        ),
        "physical_reference_pass": physically_complete,
        "execution_validation_horizon": horizon,
        "source_benchmark_step_limit": source_benchmark,
        "source_first_success_step": int(hits[0]) if len(hits) else None,
        "control_step_limit": cap,
        "items": per_item,
        "terminal_arm_reset": parked,
    }
