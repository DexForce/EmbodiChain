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

"""CPU checks for Isaac-Lift-Cable-Franka task terms independent of the solver."""

from __future__ import annotations

import math

import pytest
import torch

from examples.learning.diff_mujoco_rl.tasks.native_cable_task import NativeCableTask


def test_reset_translates_one_straight_cable_and_shares_the_finger_offset() -> None:
    task = NativeCableTask("cpu", torch.float64)
    reset = task.sample(256, torch.Generator().manual_seed(11))
    replay = task.sample(256, torch.Generator().manual_seed(11))
    for actual, repeated in zip(reset, replay, strict=True):
        assert torch.equal(actual, repeated)
    arm, points, goal = reset
    assert arm.shape == (256, 18) and points.shape == (256, 13, 3)
    assert not arm[:, 9:].any()
    assert torch.equal(arm[:, 7], arm[:, 8])
    assert arm[:, 7].min() >= 0.02 and arm[:, 7].max() <= 0.04
    assert arm[:, 3].min().item() == pytest.approx(-3.0718)
    delta = points.diff(dim=1)
    torch.testing.assert_close(
        delta, points.new_tensor([0.03, 0.0, 0.0]).expand_as(delta)
    )
    assert points[:, 0, 0].min() >= 0.17 and points[:, 0, 0].max() <= 0.42
    assert points[:, 0, 1].abs().max() <= 0.2
    assert (points[..., 2] == 0.011).all()
    assert (goal[:, :3] >= goal.new_tensor([0.4, -0.25, 0.25])).all()
    assert (goal[:, :3] <= goal.new_tensor([0.6, 0.25, 0.5])).all()
    assert torch.equal(
        goal[:, 3:], goal.new_tensor([0.0, 0.0, 0.0, 1.0]).expand(256, 4)
    )


def test_raw_action_history_and_active_finger_rescaling() -> None:
    task = NativeCableTask("cpu")
    arm, points, goal = task.sample(3, torch.Generator().manual_seed(11))
    raw = torch.full((3, 8), 2.0)
    raw[:, 7] = torch.tensor([-2.0, 0.25, 2.0])
    raw.requires_grad_()
    targets = task.targets(arm, raw)
    torch.testing.assert_close(targets[:, :7], arm[:, :7] + 0.06)
    torch.testing.assert_close(targets[:, 7], torch.tensor([0.0, 0.025, 0.04]))
    derivative = torch.autograd.grad(targets.sum(), raw)[0]
    torch.testing.assert_close(derivative[:, 7], torch.tensor([0.0, 0.02, 0.0]))
    segments = (points[:, 1:] + points[:, :-1]) * 0.5
    arm[:, 9:] = torch.arange(9)
    obs = task.observe(arm, segments, goal, raw)
    assert obs.shape == (3, 69)
    nominal = torch.tensor([0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741, 0.04, 0.04])
    torch.testing.assert_close(obs[:, :9], arm[:, :9] - nominal)
    assert torch.equal(obs[:, 9:18], arm[:, 9:])
    assert torch.equal(obs[:, 18:54], segments.flatten(1))
    assert torch.equal(obs[:, 54:61], goal)
    assert torch.equal(obs[:, 61:], raw)


def test_reward_tracks_index_six_but_reaches_nearest_center() -> None:
    task = NativeCableTask("cpu", torch.float64)
    arm, _, goal = task.sample(2, torch.Generator().manual_seed(11))
    goal[:, :3] = arm.new_tensor([0.5, 0.0, 0.25])
    segments = arm.new_zeros((2, 12, 3))
    segments[:, :, 0] = 0.5
    segments[:, 6, 2] = 0.25
    segments[:, 6, 1] = arm.new_tensor([0.049, 0.05])
    segments[:, 5] = goal[:, :3]  # An adjacent perfect match does not count.
    xyz = arm.new_zeros((2, 3, 3))
    xyz[:, 0] = arm.new_tensor([0.3966, 0.0, 0.02])
    rot = arm.new_tensor([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]).expand(2, 3, 3, 3)
    ee = task.ee_position(xyz, rot)
    torch.testing.assert_close(ee, arm.new_tensor([0.5, 0.0, 0.02]).expand(2, 3))
    raw = arm.new_zeros((2, 8))
    raw[:, 7] = 2.0
    result = task.evaluate(
        arm, segments, ee, goal, raw, raw * 0.0, torch.tensor([149, 150]), -0.1
    )
    assert result.hit.tolist() == [True, False]
    assert not result.terminated.any()
    assert result.truncated.tolist() == [False, True]
    shared = 1.0 - math.tanh(0.2) + 5.0 * math.tanh((0.5 / 12) / 0.05) - 0.4
    expected = [
        (shared + 5.0 * (1.0 - math.tanh(d / 0.3)) + bonus) / 30
        for d, bonus in ((0.049, 20.0), (0.05, 0.0))
    ]
    torch.testing.assert_close(result.reward, arm.new_tensor(expected))


def test_termination_checks_all_segments_ee_and_joint_velocities() -> None:
    task = NativeCableTask("cpu")
    arm, _, goal = task.sample(7, torch.Generator().manual_seed(11))
    centers = arm.new_zeros((7, 12, 3))
    centers[:, 0] = arm.new_tensor([1.0, 0.5, 1.0])
    centers[:, -1] = arm.new_tensor([0.0, -0.5, -0.02])
    centers[1, -1, 0] -= 1e-5
    centers[2, 0, 1] += 1e-5
    centers[3, -1, 2] -= 1e-5
    ee = arm.new_zeros((7, 3))
    ee[4, 2] = -1e-5
    arm[0, 9:] = arm.new_tensor([2.175] * 4 + [2.61] * 3 + [2.0] * 2)
    arm[5, 9] = -2.18
    arm[6, -1] = 2.01
    action = arm.new_zeros((7, 8))
    result = task.evaluate(arm, centers, ee, goal, action, action, torch.ones(7))
    assert result.terminated.tolist() == [False] + [True] * 6
    assert not result.truncated.any()


def test_reward_has_motion_and_both_action_gradients() -> None:
    task = NativeCableTask("cpu", torch.float64)
    arm, points, goal = task.sample(1, torch.Generator().manual_seed(11))
    segments = (points[:, 1:] + points[:, :-1]) / 2
    ee = segments[:, 8] + arm.new_tensor([0.003, 0.01, 0.03])
    action = arm.new_full((1, 8), 0.5)
    previous = -action

    def reward(
        s: torch.Tensor, p: torch.Tensor, a: torch.Tensor, h: torch.Tensor
    ) -> torch.Tensor:
        return task.evaluate(arm, s, p, goal, a, h, torch.ones(1)).reward

    values = tuple(x.requires_grad_() for x in (segments, ee, action, previous))
    assert torch.autograd.gradcheck(reward, values, fast_mode=True)


def test_curriculum_uses_policy_steps_and_strict_action_rate_boundary() -> None:
    assert NativeCableTask.curriculum(0) == pytest.approx((-0.0001, -0.001))
    assert NativeCableTask.curriculum(5000) == pytest.approx((-4.90505, -0.001))
    assert NativeCableTask.curriculum(15000) == pytest.approx((-9.81, -0.001))
    assert NativeCableTask.curriculum(15001) == pytest.approx((-9.81, -0.1))
