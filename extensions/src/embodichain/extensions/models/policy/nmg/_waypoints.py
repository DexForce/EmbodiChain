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

"""Re-export waypoint helpers from ``gs_world.motion.nmg._waypoints``."""

from __future__ import annotations

from gs_world.motion.nmg._waypoints import (
    _goal_reached,
    _goal_window,
    _group_indices,
    _interval_positions,
    _pack_waypoints,
    _tracking_window,
    _upsample_positions,
)

__all__ = [
    "_goal_reached",
    "_goal_window",
    "_group_indices",
    "_interval_positions",
    "_pack_waypoints",
    "_tracking_window",
    "_upsample_positions",
]
