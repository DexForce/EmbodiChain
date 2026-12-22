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
"""CPU checks for Factory PegInsert scoring and policy state boundaries."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from examples.learning.diff_mujoco_rl.tasks.p0_pin import P0Pin, _factory_score

pytestmark = pytest.mark.no_sim


def test_factory_uses_base_not_shaft_center_and_four_axial_keypoints() -> None:
    # A 0.12 rad inclination displaces the shaft center 3 mm from the base.
    # Swap which point is centered. Keep both bases at socket-bottom height.
    r = Rotation.from_rotvec([0.0, 0.12, 0.0])
    axis = r.apply([0.0, 0.0, 1.0])
    target = np.array([0.47, 0.0, 0.025])
    base_goal = target - [0.0, 0.0, 0.025]
    bases = np.tile(base_goal, (4, 1))
    bases[1, 0] -= 0.025 * axis[0]
    bases[2:, 2] += [0.00101, 0.02251]
    state = np.zeros((4, 31))
    state[:, 9:12] = bases + 0.025 * axis
    state[:, 12:16] = r.as_quat()[[3, 0, 1, 2]]
    valid, reward = _factory_score(torch.from_numpy(state), torch.from_numpy(target))
    assert valid.tolist() == [True, False, False, False]

    offsets = np.zeros((4, 3))
    offsets[:, 2] = np.linspace(-0.075, 0.075, 4)
    markers = bases[:, None] + r.apply(offsets)
    goal = base_goal + offsets
    d = np.linalg.norm(markers - goal, axis=2).mean(axis=1)
    dense = sum(1 / (2 * np.cosh(a * d) + b) for a, b in [(5, 4), (50, 2), (100, 0)])
    np.testing.assert_allclose(reward.numpy(), dense + [2, 0, 1, 0], atol=1e-12)


def _pin_probe() -> P0Pin:
    # Exercise the production action, scoring, timeout and checkpoint paths
    # without the optional Panda asset or CUDA contact backend.
    env = P0Pin.__new__(P0Pin)
    env.robust = env.align_tip = True
    env.device = torch.device("cpu")
    env.num_envs = 2
    env.nq = 16
    env._reset_rng = torch.Generator().manual_seed(11)
    env.target = torch.tensor([0.47, 0.0, 0.025])
    env.scale = torch.tensor([1000.0, 1000.0, 40.0])
    env._phys_state = torch.zeros(2, 31)
    env._phys_state[:, 9:12] = env.target
    env._phys_state[:, 12] = 1
    env.interactions = 0
    env._step_count = torch.tensor([148, 0])
    env._prev_action = torch.zeros(2, 4)
    env._last_con_out = torch.zeros(2, 1, 17)
    env.held = torch.zeros(2, dtype=torch.long)
    env.feed = env.peak = torch.zeros(2)
    env.lateral = torch.eye(2, 7)
    env.knots = torch.zeros(267, 7)
    env.ranges = torch.tensor([[-1.0, 1.0]]).expand(9, -1)
    env.filtered = torch.zeros_like(env._prev_action)
    env._reset_task_buffers(None)
    env.control_substeps = 1
    env.max_episode_steps = 150
    env.fk = SimpleNamespace(forward=lambda q: (None, None))
    env._seed = 11
    env.initial = env._phys_state[0].clone()
    env.initial[11] = 0.052
    env.action_dim = 4
    env.adjoint = SimpleNamespace(step=lambda st, ctrl: (st, env._last_con_out))

    return env


def test_pin_filter_checkpoint_and_independent_terminal_verdicts() -> None:
    env = _pin_probe()
    action = torch.tensor([[0.1, -0.5, 1.0, 0.2]]).repeat(2, 1).requires_grad_()
    first, *_ = env.step(action)
    saved, meta = env.capture_checkpoint_state()
    obs, _, _, done, info = env.step(action)
    assert done.tolist() == [True, False]
    # No finger contacts, so perfect geometric seating cannot pass strict.
    assert info["isaac_valid"].all() and not info["success"].any()
    assert info["isaac_success"].tolist() == [True, False]
    assert not env.filtered[0].any()
    torch.testing.assert_close(env.filtered[1], 0.36 * action[1])
    torch.testing.assert_close(env.feed, torch.tensor([0.0, 0.14]))
    torch.testing.assert_close(env.restore_checkpoint_state(saved, meta), first)
    torch.testing.assert_close(env.step(action)[0], obs)
    assert env.filtered.requires_grad
    assert not env.detach_state().requires_grad


@pytest.mark.parametrize(
    ("options", "limit"), [({}, 26.6), ({"refinement": True}, 26.9)]
)
def test_pin_stroke_is_signed_and_reaches_its_last_ik_interval(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, bool], limit: float
) -> None:
    from examples.learning.diff_mujoco_rl.tasks import p0_pin

    def initialize(env: P0Pin, count: int, **kwargs: object) -> None:
        env.initial = torch.zeros(31)
        env._prev_action = torch.zeros(count, 4)
        env.lateral = torch.zeros(2, 7)
        env.ranges = torch.tensor([[-100.0, 100.0]]).expand(9, -1)

    # A synthetic nonlinear arm joint distinguishes interpolation in the
    # final interval from extrapolation out of the original table.
    def reference(intervals: int = 266) -> np.ndarray:
        q = np.zeros((intervals + 1, 7))
        q[:, 0] = np.arange(intervals + 1) / 10
        q[-1, 1] = 1.0
        return q

    monkeypatch.setattr(p0_pin.StudyPin, "__init__", initialize)
    monkeypatch.setattr(p0_pin, "_upright_knots", reference)
    env = P0Pin(4, device="cpu", **options)
    env.feed = torch.tensor([limit - 0.025, limit, limit, limit - 0.1])
    actions = torch.zeros(4, 4)
    actions[:, 2] = torch.tensor([1.0, 0.0, -1.0, 1.0])
    actions.requires_grad_()
    ctrl = env._action_to_ctrl(actions)
    # From rest, the first filtered axial change is at most 0.05 mm.
    torch.testing.assert_close(
        ctrl[:, 0], torch.tensor([limit, limit, limit - 0.05, limit - 0.05])
    )
    torch.testing.assert_close(
        ctrl[:, 1], torch.tensor([1.0, 1.0, 0.5, 0.5]), atol=4e-5, rtol=0
    )
    dz = torch.autograd.grad(ctrl[:, 0].sum(), actions)[0][:, 2]
    torch.testing.assert_close(dz[[0, 2, 3]], torch.tensor([0.0, 0.05, 0.05]))


def test_pin_curriculum_uses_transition_clock_and_keeps_the_paired_reset() -> None:
    env = _pin_probe()
    env.clearance = True
    env.record_pin_geoms = True
    env.adjoint.last_contact_geoms = torch.full((2, 1, 2), -1.0)
    env.curriculum_steps = 4
    env.knots[:, 0] = torch.arange(267) / 1000
    obs, _ = env.reset(seed=11)
    assert torch.equal(obs, env.reset()[0])
    assert env.interactions == 0
    assert (env.feed == 2.04).all()
    assert ((env._phys_state[:, 9:11] - env.target[:2]).norm(dim=1) < 28e-6).all()
    torch.testing.assert_close(env._phys_state[:, 11], torch.full((2,), 0.04996))
    control = env._action_to_ctrl(torch.zeros(2, 4))
    torch.testing.assert_close(control[:, :7], env._phys_state[:, :7])
    assert not control[:, 7:].any()
    # A mixed timeout must not rewind the global schedule or the surviving row.
    env._step_count[:] = torch.tensor([149, 148])
    saved, meta = env.capture_checkpoint_state()
    next_obs, *_, info = env.step(torch.zeros(2, 4))
    assert env.interactions == 2 and env._step_count.tolist() == [0, 149]
    torch.testing.assert_close(env.feed, torch.tensor([1.02, 2.04]))
    assert not info["isaac_success"].any()
    assert torch.equal(
        next_obs, env.restore_checkpoint_state(*env.capture_checkpoint_state())
    )
    env.restore_checkpoint_state(saved, meta)
    assert env.interactions == 0
    assert torch.equal(next_obs, env.step(torch.zeros(2, 4))[0])
    env.step(torch.zeros(2, 4))
    assert env.interactions == 4
    torch.testing.assert_close(env.feed, torch.tensor([1.02, 0.0]))
    eval_env = _pin_probe()
    assert torch.equal(
        env._sample_initial_state(2, torch.Generator().manual_seed(11)),
        eval_env.reset()[0][:, :31],
    )


def test_pin_contact_ids_are_per_substep_and_independent_of_old_success() -> None:
    env = _pin_probe()
    env.clearance = env.record_pin_geoms = True
    env.control_substeps = 2
    env._step_count[:] = 149
    env.held[:] = 7
    # Both rows pass the historic position heuristic. The second has two
    # contacts with the same finger at the final substep, so it fails true grip.
    contacts = torch.zeros(2, 2, 3, 17)
    contacts[..., 3] = 0.03
    contacts[..., 0] = -2e-6
    contacts[..., 16] = 0.02
    contacts[:, :, 0, 2], contacts[:, :, 1, 2] = 0.004, -0.004
    ids = torch.tensor(
        [
            [[[32, 34], [36, 1], [-1, -1]], [[35, 36], [36, 34], [-1, -1]]],
            [[[36, 34], [35, 36], [-1, -1]], [[34, 36], [36, 34], [0, 35]]],
        ]
    )
    samples = iter(zip(contacts, ids))

    def substep(state: torch.Tensor, ctrl: torch.Tensor) -> tuple:
        con, env.adjoint.last_contact_geoms = next(samples)
        return state, con

    env.adjoint.step = substep
    _, _, _, tr, info = env.step(torch.zeros(2, 4))
    assert tr.all() and info["success"].all() and info["isaac_success"].all()
    assert info["pad_wall"].tolist() == [True, False]
    assert info["pad_wall_substeps"].tolist() == [[True, False], [False, False]]
    assert info["pad_grip"].tolist() == [True, False]
    torch.testing.assert_close(info["pin_wall_um"], torch.tensor([2.0, 0.0]))
    assert not env.held.any()


def test_pin_entry_bonus_tracks_actual_bottom_without_request_or_force_labels() -> None:
    env = _pin_probe()
    env.clearance = True
    state = env.initial.repeat(2, 1)
    state[1, 9] += 0.0002
    state.requires_grad_()
    a = torch.zeros(2, 4)
    con = env._last_con_out
    reward = env._control_reward(state, state, a, a, con)
    _, original = _factory_score(state, env.target)
    assert torch.equal(original, env._isaac_reward)
    bonus = reward - original
    assert bonus[0] > bonus[1] > 0
    jac = torch.autograd.grad(bonus.sum(), state)[0]
    assert (jac[:, 11] < 0).all() and jac[1, 9] < 0
    assert torch.equal(reward, env._control_reward(state, state, a + 1, a, con + 1))
