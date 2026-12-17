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
"""CPU tests for success thresholds and the first-episode mask."""

from __future__ import annotations

import numpy as np
import pytest

from examples.learning.diff_mujoco_rl.evaluate_lab import _episodes

pytestmark = pytest.mark.no_sim


def _trajectory(steps, worlds):
    return dict(
        state=np.zeros((steps + 1, worlds, 13)),
        reward=np.ones((steps, worlds)),
        action=np.zeros((steps, worlds, 4)),
        done=np.zeros((steps, worlds), dtype=bool),
        contacts=np.zeros((steps, worlds)),
        target=np.zeros((worlds, 3)),
    )


@pytest.mark.parametrize("task", ["cartpole", "cartpole_showcase"])
def test_pole_strict_angle_and_inclusive_track(task):
    z = _trajectory(300, 6)
    x = z["state"]
    x[150, 0, 1] = np.pi / 2
    x[0, 1, 1] = -np.pi / 2
    x[200, 2, 0] = -3
    x[-1, 3, 0] = 3.001
    x[87, 4, 1] = 2 * np.pi - 0.2
    z["done"][14, 5] = True
    x[16:, 5] = np.nan
    r = _episodes(task, z, 1 / 60)
    assert r["success"].tolist() == [False, False, True, False, True, False]
    assert not r["nonfinite"].any()
    assert r["balanced_s"][0] == 2.5
    assert r["balanced_s"][1] == 0
    assert r["episode_return"][5] == 15


@pytest.mark.parametrize("task,height", [("ant", 0.31), ("humanoid", 0.8)])
def test_forward_speed_and_survival(task, height):
    z = _trajectory(960, 5)
    x = z["state"]
    x[:, :, 2] = height
    x[-1, :, 0] = 16.0
    x[3, 1, 2] -= 1.0e-5
    x[-1, 2, 0] = 15.999
    z["done"][899, 3] = True
    x[900, 3, 0] = 16
    z["action"][100, 4, 0] = np.inf
    r = _episodes(task, z, 1 / 60)
    assert r["success"].tolist() == [True, False, False, False, False]
    assert r["nonfinite"].tolist() == [False, False, False, False, True]
    assert r["forward_m_s"][0] == 1.0
    assert r["alive_s"][3] == 15.0


def test_drone_last_second_includes_every_sample():
    z = _trajectory(50, 8)
    x = z["state"]
    x[40, 0, 0] = 0.21
    x[41, 1, 0] = 0.21
    x[43, 2, 7] = 0.21
    x[-1, 3, 12] = 0.51
    x[3, 4, 2] = -3.01
    z["contacts"][0, 5] = 1
    x[-1, 6, [0, 7, 10]] = [0.2, 0.2, 0.5]
    z["done"][48, 7] = True
    r = _episodes("arl", z, 0.1)
    assert r["success"].tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
        True,
        False,
    ]
    assert r["crash"].sum() == r["collision"].sum() == 1
    assert r["distance_m"][1] == 0.0
    assert r["max_distance_m"][1] == 0.21


@pytest.mark.parametrize("task,horizon", [("franka", 960), ("openarm", 480)])
def test_drawer_opening_release_and_hold(task, horizon):
    z = _trajectory(horizon, 4)
    z["fingers"] = np.zeros((horizon, 4, 2), dtype=bool)
    z["state"][30, 0, 9] = 0.300001
    z["state"][1:, 1, 9] = 0.30
    z["state"][horizon - 59 :, 2, 9] = 0.31
    z["state"][-1, 3, 9] = 0.32
    z["fingers"][4:30, 0, :] = True
    z["fingers"][20:, 2, :] = True
    z["fingers"][:, 3, 0] = True
    r = _episodes(task, z, 1 / 60)
    assert r["success"].tolist() == [True, False, True, True]
    assert r["held"].tolist() == [False, False, True, False]
    assert r["opened_at_end"].tolist() == [False, False, True, True]
    assert r["grasped"].tolist() == [True, False, True, False]
    assert r["lost_grip"].tolist() == [True, False, False, False]
    assert r["released"].tolist() == [True, False, False, False]


def test_pendulum_world_angles_and_consecutive_window() -> None:
    z = _trajectory(299, 8)
    x = z["state"]
    z["done"][-1, :] = True
    x[239, 0, 1] = 0.3  # One sample before the required window.
    x[240, 1, 1] = 0.3
    x[260, 2, 1:3] = [0.2, 0.2]  # Individually small, sum too large.
    x[280, 3, 1:3] = [0.2, -0.4]  # Relative angle outside, both world angles inside.
    x[-1, 4, 0] = 3.01  # Failure on the timeout step.
    z["done"][99, 5] = True  # Ignore the next episode.
    x[-1, 6, 2] = 2 * np.pi
    z["done"][-1, 7] = False
    result = _episodes("pendulum", z, 1 / 60)
    assert result["success"].tolist() == [
        True,
        False,
        False,
        True,
        False,
        False,
        True,
        False,
    ]
    np.testing.assert_allclose(result["final_upright_s"][:2], [1, 59 / 60])
    assert result["steps"][5] == 100
