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

"""Measured StackCube feedback and independent acceptance boundary regressions."""

from __future__ import annotations
import numpy as np
import torch
from embodichain.lab.task_program.integrations.simulation.stack_cube_feedback import (
    _StackCubeFeedbackGeometry,
)
from embodichain.extensions.tasks.manipulation.stack_cube import stack_cube_metrics


def _state(red_z: float = 0.0234):
    blue = np.eye(4)[None].copy()
    blue[0, :3, 3] = [0.4, 0, 0.0234]
    red = np.eye(4)[None].copy()
    red[0, :3, 3] = [0.55, 0.05, red_z]
    tcp = red.copy()
    tcp[0, :3, :3] = _StackCubeFeedbackGeometry().wrist_rotation
    return blue, red, tcp


def test_supported_closed_grasp_opens_then_retreats_in_absorbing_goal():
    blue, red, tcp = _state(0.0702)
    red[0, :2, 3] = blue[0, :2, 3]
    tcp[0, :3, 3] = red[0, :3, 3]
    geometry = _StackCubeFeedbackGeometry()
    target, opened, available, limit, phase = geometry.compute(
        blue, red, tcp, np.array([[0.0234, 0.0234]])
    )
    assert (
        opened.tolist() == [True]
        and available.tolist() == [True]
        and phase.tolist() == [2]
    )
    np.testing.assert_array_equal(target, tcp)
    target, opened, available, limit, phase = geometry.compute(
        blue, red, tcp, np.array([[0.04, 0.04]])
    )
    assert opened.tolist() == [True] and target[0, 2, 3] >= 0.1968


def test_transport_target_compensates_actual_lateral_grasp_offset():
    blue, red, tcp = _state(0.15)
    offset = np.array([0.006, -0.003, 0.0])
    tcp[0, :3, 3] += offset
    target, opened, available, limit, phase = _StackCubeFeedbackGeometry().compute(
        blue, red, tcp, np.array([[0.0234, 0.0234]])
    )
    np.testing.assert_allclose(
        target[0, :2, 3], blue[0, :2, 3] + offset[:2], atol=1e-12
    )
    assert not opened[0] and available[0] and phase[0] == 1


def test_empty_closed_grasp_reopens_and_dropped_states_are_unavailable():
    blue, red, tcp = _state()
    _, opened, available, _, phase = _StackCubeFeedbackGeometry().compute(
        blue, red, tcp, np.zeros((1, 2))
    )
    assert opened[0] and available[0] and phase[0] == 0
    red[0, 2, 3] = -0.1
    assert not _StackCubeFeedbackGeometry().compute(blue, red, tcp, np.zeros((1, 2)))[
        2
    ][0]


def test_strict_stack_measurement_keeps_reference_height_and_finger_conventions():
    positions = torch.tensor(
        [[[0.4, 0, 0.0234], [0.4, 0, 0.0702]], [[0.4, 0, 0.0234], [0.4, 0, 0.03]]]
    )
    fingers = torch.full((2, 2), 0.04)
    speed = torch.zeros(2, 2)
    metrics = stack_cube_metrics(positions, fingers, speed, speed)
    assert metrics["baseline_success"].tolist() == [True, True]
    assert metrics["stable_frame"].tolist() == [True, False]
    fingers[0, 1] = -0.04
    assert not stack_cube_metrics(positions, fingers, speed, speed)["baseline_success"][
        0
    ]
