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

"""Check packing and hammer-to-carton clearance in scene 11."""

from __future__ import annotations

from itertools import product

import numpy as np
from shapely.geometry import MultiPoint

from button_native_goal import _home

__all__ = ["clean_packing_goal"]


def clean_packing_goal(rows: list[dict], spec: dict) -> dict:
    """Measure the two stage moves and carton occupancy from live rigid poses."""
    samples = {
        uid: np.asarray([r["objects"][uid][0] for r in rows]) for uid in spec["roles"]
    }
    box = samples.pop("box_001")
    lift = {
        uid: float((pose[:, 2, 3] - pose[0, 2, 3]).max())
        for uid, pose in samples.items()
    }
    home, park = _home(rows)
    center_error = np.linalg.norm(box[:, :2, 3] - [0.019, -0.15], axis=1)
    valid = home & (center_error < 0.04) & (box[:, 2, 2] > 0.97)
    final = {}
    box_min, box_max = np.asarray(spec["box_bounds"])
    for uid, pose in samples.items():
        p = (pose[:, None, :3, 3] - box[:, None, :3, 3]) @ box[:, :3, :3]
        p = p[:, 0]
        inside = (p > [box_min[0] + 0.006, box_min[1] + 0.006, -0.005]).all(1)
        inside &= (
            p < [box_max[0] - 0.006, box_max[1] - 0.006, box_max[2] + 0.017]
        ).all(1)
        valid &= inside & (lift[uid] > 0.04)
        final[uid] = {
            "contained": bool(inside[-1]),
            "local_center_m": p[-1].tolist(),
            "max_lift_m": lift[uid],
        }
    moved = np.linalg.norm(box[:, :2, 3] - box[0, :2, 3], axis=1)
    transport_rows = np.flatnonzero(
        (moved >= 0.024) & (moved < 0.22) & (box[:, 2, 3] > box[0, 2, 3] + 0.018)
    )
    approach_clearance = None
    if len(transport_rows):
        hammer = samples["hammer_001"]
        box_points = np.asarray(list(product(*np.asarray(spec["box_bounds"]).T)))
        hammer_points = np.asarray(list(product(*np.asarray(spec["hammer_bounds"]).T)))

        def footprint(local, matrix):
            return MultiPoint(
                (local @ matrix[:3, :3].T + matrix[:3, 3])[:, :2]
            ).convex_hull

        approach_clearance = min(
            footprint(box_points, box[j]).distance(footprint(hammer_points, hammer[j]))
            for j in transport_rows
        )
    valid &= (
        approach_clearance is not None
        and approach_clearance >= spec["minimum_transport_clearance_m"]
    )
    source_limit = 1300
    validation_limit = spec.get("execution_validation_horizon", source_limit)
    measured = np.flatnonzero(valid[1 : validation_limit + 1]) + 1
    first = int(measured[0]) if len(measured) and valid[-1] else None
    in_source_budget = first is not None and first <= source_limit
    return {
        "physical_reference_pass": first is not None,
        "first_physical_success_step": first,
        "original_benchmark_achieved_before_cap": in_source_budget,
        "source_benchmark_step_limit": source_limit,
        "control_step_limit": validation_limit,
        "source_first_success_step": first if in_source_budget else None,
        "carton_center_error_m": float(center_error[-1]),
        "items": final,
        "hammer_clearance_during_carton_transport_m": approach_clearance,
        "terminal_arm_reset": park,
    }
