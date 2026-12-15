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

"""Check the measured multi-level tower and final robot reset."""

from __future__ import annotations

import numpy as np

from button_native_goal import _home
from tower_native_goal import tower_terms

__all__ = ["tower_atomic_goal"]


def tower_atomic_goal(rows: list[dict], spec: dict) -> dict:
    """Check the original eight-piece geometry against live world frames."""
    poses = {
        uid: np.asarray([r["objects"][uid][0] for r in rows]) for uid in spec["roles"]
    }
    terms = tower_terms(poses)
    home, park = _home(rows)
    passed = np.logical_and.reduce(tuple(terms.values())) & home
    cap = spec["control_step_limit"]
    hits = np.flatnonzero(passed[1 : cap + 1]) + 1
    success = bool(len(hits) and passed[-1])
    return {
        "original_benchmark_achieved_before_cap": success,
        "control_step_limit": cap,
        "source_first_success_step": int(hits[0]) if success else None,
        "physical_tower_terms": {k: bool(v[-1]) for k, v in terms.items()},
        "terminal_arm_reset": park,
    }
