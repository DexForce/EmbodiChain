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

"""Verify the live geometry throughout the RoboDojo spelling scene."""

from __future__ import annotations

import numpy as np

from button_native_goal import _home

__all__ = ["spelling_goal"]


def spelling_goal(rows: list[dict], spec: dict) -> dict:
    order = spec["roles"]
    target = np.asarray(spec["letter_targets_xy_m"])
    motion = np.asarray([[row["objects"][uid][0] for uid in order] for row in rows])
    error = np.linalg.norm(motion[:, :, :2, 3] - target, axis=2)
    lift = (motion[:, :, 2, 3] - motion[0, :, 2, 3]).max(axis=0)
    home, receipt = _home(rows)
    valid = (error <= 0.018).all(1) & (motion[:, :, 2, 2] > 0.98).all(1)
    valid &= home & (motion[:, :, 1, 1] > np.cos(np.deg2rad(22))).all(1)
    valid &= (lift > 0.025).all()
    steps = np.flatnonzero(valid[1:2001]) + 1
    return {
        "original_benchmark_achieved_before_cap": bool(len(steps) and valid[-1]),
        "source_first_success_step": int(steps[0]) if len(steps) else None,
        "control_step_limit": 2000,
        "goal_basis": "Official training task description, checked against live letter poses.",
        "spelling": "RoboDojo",
        "terminal_letter_errors_m": error[-1].tolist(),
        "max_lifts_m": lift.tolist(),
        "terminal_arm_reset": receipt,
    }
