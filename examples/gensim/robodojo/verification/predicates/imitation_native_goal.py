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

"""Verify the demonstrated object order and the matching player order."""

from __future__ import annotations

import numpy as np

from button_native_goal import _home

__all__ = ["imitation_goal"]


def imitation_goal(rows: list[dict], spec: dict) -> dict:
    cutoff = spec["demonstration_end"]
    evidence = []
    participant_present = []
    lifts = {}
    balloted = _home(rows)[0]
    for basket, ordered in zip(
        ("basket1", "basket0"), spec["object_orders"], strict=True
    ):
        fixture = np.asarray(rows[0]["objects"][basket][0])
        corners = np.asarray(spec["basket_bounds"][basket])
        minimum, maximum = corners.min(0), corners.max(0)
        placements = []
        for uid in ordered:
            objects = np.asarray([row["objects"][uid][0] for row in rows])
            xyz = (objects[:, :3, 3] - fixture[:3, 3]) @ fixture[:3, :3]
            pickup_z = objects[:, 2, 3] - objects[0, 2, 3]
            valid_lift = pickup_z > 0.035
            valid_lift[:40] = False
            ever_lifted = np.maximum.accumulate(valid_lift)
            xy = ((xyz[:, :2] > minimum[:2]) & (xyz[:, :2] < maximum[:2])).all(1)
            placements.append(
                xy
                & ever_lifted
                & (xyz[:, 2] > minimum[2])
                & (xyz[:, 2] < maximum[2] + 0.040)
            )
            lifts[uid] = float(np.max(pickup_z))
        present = np.asarray(placements).T
        next_start = 40 if basket == "basket1" else cutoff
        for index, uid in enumerate(ordered):
            complete_prefix = present[:, : index + 1].all(1) & ~present[
                :, index + 1 :
            ].any(1)
            if basket == "basket1":
                complete_prefix[cutoff + 1 :] = False
            following = np.flatnonzero(complete_prefix[next_start:])
            if not len(following):
                break
            first = next_start + int(following[0])
            evidence.append({"item": uid, "basket": basket, "first_step": first})
            next_start = first + 1
        participant_present.append(present)
        balloted &= present.all(1)
    benchmark = spec["player_benchmark_step_limit"]
    limit = cutoff + spec["player_control_limit"]
    valid = (
        len(evidence) == 10
        and len(rows) > cutoff
        and participant_present[0][cutoff].all()
    )
    hits = np.flatnonzero(balloted[cutoff : limit + 1]) + cutoff if valid else []
    success = bool(len(hits) and balloted[-1])
    first = int(hits[0]) if success else None
    met_source_budget = first is not None and first - cutoff <= benchmark
    return {
        "physical_reference_pass": success,
        "first_physical_success_step": first,
        "original_benchmark_achieved_before_cap": met_source_budget,
        "source_first_success_step": first if met_source_budget else None,
        "source_benchmark_step_limit": benchmark,
        "source_benchmark_step_limit_starts_after_demonstration": True,
        "control_step_limit": limit,
        "demonstration_control_steps": cutoff,
        "player_control_steps": len(rows) - 1 - cutoff,
        "ordered_placements": evidence,
        "physical_lift_m": lifts,
    }
