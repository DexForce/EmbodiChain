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

"""Spatial search budgets and reproducible detours in a bounded joint plane."""

from __future__ import annotations

import numpy as np

from embodichain.lab.sim.motion._rrt_connect import _connect, _edge_clear


def test_detour_and_separating_wall() -> None:
    """Check interpolated edges against an analytic obstruction, not just vertices."""
    start = np.array([-0.8, 0.0])
    goal = -start
    bounds = np.array([[-1.0, 1.0], [-1.0, 1.0]])

    def route(height: float) -> list[np.ndarray] | None:
        def valid(q: np.ndarray) -> bool:
            return abs(q[0]) > 0.2 or abs(q[1]) > height

        return _connect(
            start,
            goal,
            bounds,
            lambda a, b: _edge_clear(a, b, valid, 0.01),
            rng=np.random.default_rng(12),
            max_extensions=256,
            step=0.25,
        )

    assert route(1.0) is None
    path = route(0.35)
    assert path is not None and len(path) > 2
    np.testing.assert_array_equal(path, route(0.35))
    np.testing.assert_array_equal(path[0], start)
    np.testing.assert_array_equal(path[-1], goal)
    for a, b in zip(path, path[1:]):
        assert np.all(np.abs(a) <= 1)
        # At the wall's centre the segment must clear one end.
        if a[0] * b[0] < 0:
            assert abs(a[1] - a[0] * (b[1] - a[1]) / (b[0] - a[0])) > 0.35
