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

"""Check Factory scoring independently of actuator and rim diagnostics."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_pin import (
    DiffPinEnv,
    _contact_regions,
    _factory_score,
    _jitter,
)


def test_factory_uses_shaft_base_and_scores_before_timeout() -> None:
    goal = torch.tensor([0.47, 0.0, 0.025])
    state = torch.zeros(3, 31)
    state[:, 9:12] = goal
    state[:, 12] = 1
    state[1, 11] += 0.0011
    # A 6 degree rotation about y moves the base 2.61 mm away from the axis.
    half = torch.deg2rad(torch.tensor(3.0))
    state[2, 12] = half.cos()
    state[2, 14] = half.sin()
    valid, score = _factory_score(state, goal)
    assert valid.tolist() == [True, False, False]
    torch.testing.assert_close(score[0], torch.tensor(2.0 + 1 / 6 + 1 / 4 + 1 / 2))
    z = state.new_zeros(3)
    c = SimpleNamespace(
        pos=state.new_zeros(3, 1, 3),
        normal=state.new_zeros(3, 1, 3),
        normal_force=state.new_zeros(3, 1),
    )
    env = SimpleNamespace(
        _physical=lambda s: s,
        _goal=goal,
        _origin=state.new_zeros(3, 3),
        _grip_geometry=lambda s: (s.new_zeros(3, 3), s.new_ones(3, 2)),
        _reduce=lambda s, t: (z, z, z),
        dynamics_view=SimpleNamespace(contacts=lambda s: c),
    )
    a = state.new_zeros(3, 4)
    task = dict(
        filtered=a,
        feed=z,
        baseline=state.new_zeros(3, 3),
        held=z.long(),
        steps=z.long() + 148,
        train_ticks=z.long(),
        isaac=z.bool(),
    )
    _, _, done, task, info = DiffPinEnv._evaluate_transition(env, state, a, state, task)
    assert not done.any() and not info["success"].any()
    # Swap the worlds at timeout. The saved verdict must survive even though
    # the final geometry changed and no opposing contact was observed.
    r, _, done, _, info = DiffPinEnv._evaluate_transition(
        env, state, a, state.flip(0), task
    )
    assert done.all() and r.isfinite().all()
    assert info["reference_final"].tolist() == [False, False, True]
    assert torch.equal(info["success"], valid) and not info["coverage"].any()


def test_rim_estimate_requires_lip_and_upward_or_downward_normal() -> None:
    pos = torch.tensor(
        [[[0.005, 0, 0.025], [0.005, 0, 0.025], [0.003, 0, 0.025], [0.005, 0, 0.03]]]
    )
    normal = torch.tensor([[[0, 0, -1], [1, 0, 0], [0, 0, 1], [0, 0, 1]]])
    bore, rim = _contact_regions(pos, normal, torch.zeros(3))
    assert bore.tolist() == [[False, True, True, False]]
    assert rim.tolist() == [[True, False, False, False]]


def test_each_friction_group_visits_every_cell_and_all_corners() -> None:
    # Mid-cell samples guarantee deterministic coverage at every shift.
    xy = _jitter(torch.full((512, 2), 0.5), torch.tensor([19]))
    for group in range(4):
        values = xy[group::4]
        bins = ((values + 1) * 4).long()
        assert torch.unique(bins, dim=0).shape == (64, 2)
        assert (values.abs() > 0.5).all(1).sum() == 80
