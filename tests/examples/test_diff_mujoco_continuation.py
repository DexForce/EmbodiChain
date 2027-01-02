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

"""Analytic checks for short-horizon policy updates."""

from __future__ import annotations

import torch
import pytest
from examples.learning.diff_mujoco_rl.core.continuation import (
    choose_step,
    window_return,
    limit_policy_change,
)

pytestmark = pytest.mark.no_sim


def test_timeout_uses_pre_reset_value_and_true_terminal_cancels_tail() -> None:
    r = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], requires_grad=True)
    t = torch.tensor([[False, True], [False, False], [False, False]])
    u = torch.tensor([[True, True], [False, False], [False, True]])
    v = torch.tensor([[8.0, 90.0], [99.0, 99.0], [10.0, 12.0]], requires_grad=True)
    lp = torch.zeros_like(r, requires_grad=True)
    b = torch.ones_like(r, requires_grad=True)
    j = window_return(r, t, u, v, 0.5, score=lp, baseline=b)
    # World 0 has an initial timeout. World 1 has a simultaneous true terminal.
    assert j.item() == (5 + 3 + 0.5 * 10 + 2 + 4 + 0.5 * 12) / 2
    j.backward()
    torch.testing.assert_close(
        v.grad, torch.tensor([[0.25, 0.0], [0.0, 0.0], [0.125, 0.125]])
    )
    torch.testing.assert_close(
        lp.grad, torch.tensor([[2.0, 0.5], [3.5, 4.5], [2.25, 2.75]])
    )
    assert b.grad is None


def test_late_value_changes_early_action_gradient() -> None:
    x = torch.tensor(2.0, requires_grad=True)
    states = torch.stack([x, 3 * x]).unsqueeze(1)
    mask = torch.zeros_like(states, dtype=torch.bool)
    g = window_return(-states, mask, mask, states.square(), 0.5)
    assert torch.autograd.grad(g, x)[0].item() == pytest.approx(6.5)


def test_policy_backtrack_bounds_both_groups_and_restores_invalid_step() -> None:
    p = torch.tensor(4.0)
    old = [torch.tensor(0.0)]
    s, _ = limit_policy_change(
        [p], old, lambda: torch.stack([p * p, 4 * p * p]), torch.tensor([2.0, 1.0])
    )
    assert (s, p.item()) == (0.125, 0.5)
    p.fill_(float("nan"))
    s, _ = limit_policy_change([p], old, lambda: p.square(), torch.tensor(1.0))
    assert (s, p.item()) == (0.0, 0.0)


def test_paired_sign_requires_feasible_evidence_on_matched_rollouts() -> None:
    rows = torch.tensor([[2.0, 3.0, 4.0], [3.0, 1.0, 6.0], [4.0, 5.0, 6.0]])
    allowed = torch.tensor([True, True, True])
    assert choose_step(rows, allowed) == 2
    # A noisy gain smaller than one standard error cannot override the anchor.
    assert choose_step(rows, torch.tensor([True, True, False])) == 0
    assert choose_step(rows[[0, 2, 1]], allowed) == 1
    assert choose_step(rows[[0, 0, 0]], allowed) == 0
    rows[2, 0] = torch.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        choose_step(rows, allowed)
