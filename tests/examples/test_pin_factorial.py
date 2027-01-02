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
"""CPU checks for the paired pin controllers, training resets and physical reward."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from examples.learning.diff_mujoco_rl.tasks.p0_pin import (
    P0Pin,
    _factory_score,
    _pin_feed_reward,
)

pytestmark = pytest.mark.no_sim


def test_controller_pair_changes_only_lateral_command_response() -> None:
    env = P0Pin.__new__(P0Pin)
    env.coordinated = env.timed = True
    env.feed = torch.tensor([0.0, 5.0])
    env.origin = torch.tensor([[0.0, 0.0001], [0.0, -0.0001]])
    env.lateral = torch.eye(2, 7)
    env.ranges = torch.tensor([[-100.0, 100.0]]).expand(9, -1)
    env.knots = torch.zeros(267, 7)
    env.knots[:, 2] = torch.arange(267) / 10
    action = torch.tensor([[1.0, -1.0, 0.5, 0.3]] * 2, requires_grad=True)

    def simulate(mode: str | None) -> torch.Tensor:
        env.study_control = mode
        env.filtered = torch.zeros_like(action)
        return env._action_to_ctrl(action)

    baseline = simulate(None)
    enhanced = simulate("c1")
    basic = simulate("c0")
    assert torch.equal(enhanced, baseline)
    assert torch.equal(enhanced[:, 2:], basic[:, 2:])
    torch.testing.assert_close(
        (basic[:, :2] - env.origin) * 1000, torch.tensor([[0.12, -0.12]] * 2)
    )
    torch.testing.assert_close(
        (enhanced[1, :2] - env.origin[1]) * 1000, torch.tensor([0.024, -0.024])
    )
    torch.testing.assert_close(
        torch.autograd.grad(basic[:, 0].sum(), action)[0][:, 0],
        torch.full((2,), 0.00012),
    )


def test_friction_groups_cover_reset_space_without_changing_evaluation() -> None:
    env = P0Pin.__new__(P0Pin)
    env.device = torch.device("cpu")
    env.initial = torch.zeros(31, dtype=torch.float64)
    env.initial[9] = 0.47
    env.initial[11] = 0.052
    env.lateral = torch.eye(2, 7)
    env.friction_scales = (1.0, 0.8, 0.9, 1.1)
    env.interactions = 0

    def sample(mode: str | None, stratified: bool) -> torch.Tensor:
        env.study_control = mode
        env.stratified = stratified
        return env._sample_initial_state(512, torch.Generator().manual_seed(11))

    original = sample(None, False)
    assert torch.equal(original, sample("c0", False))
    assert torch.equal(original, sample("c1", False))
    q = sample("c0", True)
    assert torch.equal(q, sample("c1", True))
    # The hand tracks Y at reset, while the peg can be off center in X.
    torch.testing.assert_close(q[:, 1], q[:, 10])
    assert not q[:, 0].any()
    assert (q[:, 11] == 0.052).all()
    for i in range(len(env.friction_scales)):
        xy = (q[i::4, 9:11] - env.initial[9:11]) / torch.tensor(
            [0.0003, 0.0002], dtype=q.dtype
        )
        assert (xy.abs() <= 1).all()
        bins = ((xy + 1) * 4).floor().long()
        counts = torch.bincount(bins[:, 0] * 8 + bins[:, 1], minlength=64).reshape(8, 8)
        assert counts.min() == 1
        # One full-grid sample and four extra samples per outer corner cell.
        assert (counts[[0, -1]][:, [0, -1]] == 5).all()


def test_measured_progress_and_grip_recovery_have_distinct_gradients() -> None:
    depth = torch.tensor([-2.0, 0.0, 11.0, 23.5, 24.6], requires_grad=True)
    slip = torch.tensor([0.0, 0.0, 0.3, 0.6, 0.6], requires_grad=True)
    previous = torch.tensor([0.0, 0.0, 0.27, 0.62, 0.6], requires_grad=True)
    tilt = torch.tensor([[0.0, 0.08]] * 5, requires_grad=True)
    score = _pin_feed_reward(depth, slip, previous, tilt)
    dz, ds, dp, dt = torch.autograd.grad(score.sum(), (depth, slip, previous, tilt))
    assert (dz > 0).all() and dz[0] > dz[2] > dz[-1]
    assert (ds[2:] < 0).all() and (dt[:, 1] < 0).all()
    assert dp[2] > 0 and not dp[3:].any()


def test_wall_cost_uses_peg_contacts_and_preserves_factory_verdict() -> None:
    env = P0Pin.__new__(P0Pin)
    env.study_control = "c1"
    env.timed = env.align_tip = env.clearance = True
    env.target = torch.tensor([0.47, 0.0, 0.025])
    state = torch.zeros(2, 31)
    state[:, 9:12] = env.target
    state[:, 12] = 1
    state[1, 11] += 0.00101
    cmd = torch.zeros(2, 4)
    ids = torch.tensor(
        [[[36, 32], [1, 36], [36, 35], [34, 6], [36, 0], [-1, -1]]]
    ).expand(2, -1, -1)
    env.adjoint = SimpleNamespace(last_contact_geoms=ids)
    c = torch.zeros(2, 6, 17)
    c[..., 16] = 2.0
    c.requires_grad_()
    reward = env._control_reward(state, state, cmd, cmd, c)
    valid, raw = _factory_score(state, env.target)
    assert env._isaac_valid.tolist() == [True, False] and torch.equal(
        valid, env._isaac_valid
    )
    assert torch.equal(raw, env._isaac_reward)
    grad = torch.autograd.grad(reward.sum(), c)[0][..., 16]
    assert (grad[:, :2] < 0).all() and not grad[:, 2:].any()
    # Peak normal load is the maximum over the per-substep force sums.
    samples = torch.zeros(2, 2, 6, 5)
    samples[..., 3:] = ids
    samples[0, :, :, 2] = 2
    samples[1, :, 0, 2] = 3
    results = env._load_metrics(samples)
    torch.testing.assert_close(results["pin_wall_n"], torch.full((2,), 4.0))
