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

"""Check 2 kHz fixture safety and the terminal seat criterion without a GPU."""

from __future__ import annotations


import torch

from embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_forge_pin import (
    DiffForgePinEnv,
    _contact_peaks,
    _pin_status,
)


def test_force_limit_retains_transient_contact() -> None:
    # An early 6 N rim strike exceeds only the first environment's limit.
    # Both pins subsequently sit between the fingers and have no fixture load.
    n = 2
    env = object.__new__(DiffForgePinEnv)
    env.max_episode_steps = 150
    env._goal = torch.tensor([0.47, 0.0, 0.025])
    env._force_scale = torch.tensor([1.0, 1.0, 3.0])
    action = torch.zeros(n, 4)
    task = dict(
        held=torch.full((n,), 7),
        steps=torch.full((n,), 149),
        peak=torch.zeros(n),
        load=torch.zeros(n),
        limit=torch.tensor([5.0, 6.0]),
        overloaded=torch.zeros(n, dtype=torch.bool),
        previous=action,
    )
    z = torch.tensor([[0.015, 0.01, 0.036]]).expand(n, -1)
    pos = torch.stack((torch.zeros_like(z), torch.zeros_like(z), z), -1)
    task = env._record(
        task,
        pos,
        torch.full_like(z, -30e-6),
        torch.tensor([[2.0, 4.0, 100.0]]).expand(n, -1),
    )
    sample = torch.zeros(n, 31)
    sample[:, 7:9] = 0.003993
    sample[:, 9:12] = env._goal
    sample[:, 12] = 1.0
    contact = torch.tensor([[[0.47, -0.004, 0.036], [0.47, 0.004, 0.036]]]).expand(
        n, -1, -1
    )
    env._physical = lambda state: state
    env._samples = lambda state: (contact, torch.zeros(n, 2), torch.ones(n, 2))
    reward, _, _, _, info = env._evaluate_transition(sample, action, sample, task)
    assert info["coverage"].tolist() == [True, True]
    assert info["success"].tolist() == [False, True]
    torch.testing.assert_close(
        reward[1] - reward[0], torch.tensor(0.1), atol=1e-6, rtol=0
    )


def test_pin_contact_counts_fixture_and_rejects_prior_wall_penetration() -> None:
    # The bottom contributes load but not wall penetration. The unloaded wall
    # slot and the loaded finger above the fixture must not pollute the maximum.
    z = torch.tensor([[0.0, 0.013, 0.02, 0.033]])
    d = torch.tensor([[-0.001, -58e-6, -0.001, -0.002]])
    force = torch.tensor([[1.0, 2.0, 0.0, 8.0]], requires_grad=True)
    peak, load = _contact_peaks(z, d, force)
    torch.testing.assert_close(peak, torch.tensor([58.0]))
    torch.testing.assert_close(load, torch.tensor([3.0]))
    load.sum().backward()
    torch.testing.assert_close(force.grad, torch.tensor([[1.0, 1.0, 1.0, 0.0]]))
    holds = _pin_status(
        torch.full((3,), 0.024),
        torch.zeros(3),
        torch.zeros(3),
        torch.tensor([True, True, False]),
        torch.tensor([57.0, peak.item(), 57.0]),
        torch.full((3,), 7),
    )
    assert holds.tolist() == [8, 0, 0]
