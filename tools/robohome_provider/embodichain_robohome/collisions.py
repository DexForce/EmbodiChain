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

"""Check added task fixtures against the delivered oriented collision boxes."""

from __future__ import annotations

import math


def overlaps(a: dict, b: dict, tolerance: float = 0.001) -> bool:
    ah, bh = a["half_extents"], b["half_extents"]
    dx, dy, dz = (v - u for u, v in zip(a["center"], b["center"], strict=True))
    if abs(dz) >= ah[2] + bh[2] - tolerance:
        return False
    yaw_a, yaw_b = a.get("yaw_rad", 0), b.get("yaw_rad", 0)
    for angle in (yaw_a, yaw_a + math.pi / 2, yaw_b, yaw_b + math.pi / 2):
        distance = abs(dx * math.cos(angle) + dy * math.sin(angle))
        radius = sum(
            half[0] * abs(math.cos(yaw - angle)) + half[1] * abs(math.sin(yaw - angle))
            for half, yaw in ((ah, yaw_a), (bh, yaw_b))
        )
        if distance >= radius - tolerance:
            return False
    return True


def check_fixtures(bodies: dict, fixtures: set[str]) -> None:
    for name, boxes in bodies.items():
        for box in boxes:
            if (
                len(box["center"]) != 3
                or len(box["half_extents"]) != 3
                or not all(
                    math.isfinite(x)
                    for x in (
                        *box["center"],
                        *box["half_extents"],
                        box.get("yaw_rad", 0),
                    )
                )
                or min(box["half_extents"]) <= 0
            ):
                raise ValueError(f"Invalid collision box for {name}")
    for uid in fixtures:
        for other, boxes in bodies.items():
            if other == uid or (other in fixtures and other < uid):
                continue
            if any(overlaps(a, b) for a in bodies[uid] for b in boxes):
                raise ValueError(f"Task fixture {uid} penetrates {other}")
