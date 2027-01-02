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

"""CPU controls and reward checks for the FORGE controller comparison."""

from __future__ import annotations

from math import pi
from types import SimpleNamespace

import pytest
import torch

from examples.learning.diff_mujoco_rl.tasks.p0_nut import (
    P0Nut,
    _approach_cost,
    _factory_terms,
    _timed_objective,
)
from examples.learning.diff_mujoco_rl.tasks.perturbed_assembly import PerturbedAssembly

pytestmark = pytest.mark.no_sim


@pytest.fixture
def arm(monkeypatch):
    """Use a linear XY reference to observe lateral commands without the solver."""

    def init(env, task, num_envs, **kwargs):
        env.num_envs, env.j, env.nq, env.arm_dof = num_envs, 10, 17, 7
        env.obs_dim = 55
        env.r9 = env.retention = env.rotary = True
        env.profiled = False
        env.goal = torch.tensor([0.47, 0, 0.068])
        env.parts = SimpleNamespace(
            travel=torch.full((num_envs,), 0.002), pitch=torch.full((num_envs,), 0.002)
        )
        env.command = torch.zeros(num_envs, 2)
        env.turn = torch.full((num_envs,), 5.8)
        env._phys_state = torch.zeros(num_envs, 33)
        env._phys_state[:, 12] = env.goal[2] - 0.00042
        env._step_count = torch.full((num_envs,), 400)
        env.dt, env.control_substeps = env._control_timing()
        env.strength, env.plan = 2.0, torch.zeros(num_envs, 5)
        env.refs = torch.zeros(83, 7)
        env.correction = torch.zeros(83, 3, 7)
        env.correction[:, :2, :2] = torch.eye(2)
        env.ctrl_range = torch.tensor([[-10.0, 10.0]]).expand(10, -1)

    monkeypatch.setattr(PerturbedAssembly, "__init__", init)

    def build(**kwargs) -> P0Nut:
        return P0Nut(
            "forge_nut",
            3,
            refinement=True,
            persistence=True,
            timed=True,
            coordinated=True,
            **kwargs,
        )

    return build


def test_basic_rejects_active_relief_and_preserves_two_way_control(arm) -> None:
    with pytest.raises(ValueError, match="Conflicting"):
        arm(study_control="c0", nut_brake="damped")
    env = arm(study_control="c0")
    env._lateral_origin[:] = torch.tensor([0.00025, -0.0001])
    env._phys_state[2, 12] = env.goal[2] + 0.003
    env.turn[2] = 0
    a = torch.zeros(3, 5)
    a[1, 2:4] = 1
    a[2, 2:4] = -1
    ctrl = env._action_to_ctrl(a.requires_grad_())
    torch.testing.assert_close(ctrl[:, :2], env._lateral_origin)
    assert not env.command[0].any()
    torch.testing.assert_close(env.command[1], -env.command[2])
    # From the furthest entry, both channels have enough authority to
    # reach their targets by the first retained frame, even in basic mode.
    assert -443 * env.command[1, 0] > 0.004
    assert 443 * env.command[1, 1] > 2 * pi
    grad = torch.autograd.grad(env.command[:, 0].sum(), a)[0]
    assert (grad[:, 2] < 0).all() and not grad[:, [0, 1, 3, 4]].any()


def test_enhanced_matches_previous_damped_control_through_switch(arm) -> None:
    original = arm(nut_brake="damped")
    study = arm(study_control="c1")
    for k in [299, 300, 301]:
        action = torch.tensor(
            [
                [0.1, 0.2, 1.0, -0.8, 0.1],
                [-0.1, 0.2, -0.2, 0.5, 0.3],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        )
        for env in (original, study):
            env._step_count.fill_(k)
        assert torch.equal(
            study._action_to_ctrl(action), original._action_to_ctrl(action)
        )
        assert torch.equal(study.command, original.command)
    # The active reference still withdraws autonomously from excess depth.
    assert study.command[2, 0] > 0


@pytest.mark.parametrize("width", [7.0, 25.0, 50.0])
def test_predeadline_score_has_both_gradients_and_keeps_factory_gate(
    width: float,
) -> None:
    def sample(z: torch.Tensor, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        zero = torch.zeros_like(z)
        base = torch.stack((zero, zero, z + 0.001), dim=1)
        pitch = zero + 0.002
        yaw = zero - 0.4
        valid, factory, _ = _factory_terms(base, torch.zeros_like(base), yaw, pitch)
        reward, _, _ = _timed_objective(
            zero + step,
            z.new_zeros((3, 2)),
            valid,
            factory,
            base,
            yaw,
            pitch,
            z + 0.0003,
            zero + 2 * pi,
            zero,
            zero,
            zero + 6.6,
            width,
        )
        return reward, valid

    h = torch.tensor(
        [-0.00039, -0.00030, -0.00021], dtype=torch.float64, requires_grad=True
    )
    r, valid = sample(h, 443)
    assert valid.tolist() == [True, True, False]
    assert r[0] < r[1] > r[2]
    grad = torch.autograd.grad(r.sum(), h)[0]
    assert grad[0] > 0 > grad[2]
    eps = 1e-9
    fd = (sample(h + eps, 443)[0] - sample(h - eps, 443)[0]) / (2 * eps)
    torch.testing.assert_close(grad, fd, atol=1.0e-5, rtol=1.0e-6)
    # Hold a fixed handover pose. The first retained step already carries
    # additional credit without changing the hard geometry.
    assert sample(h, 443)[0][1] > sample(h, 442)[0][1]


def test_braking_detects_advance_before_crossing_and_hidden_pressure() -> None:
    depth = torch.tensor([-0.00030, -0.00030, -0.00030, 0.001, 0.001])
    forecast = torch.tensor([0.0, -0.000070, 0.0, 0.0013, 0.0013], requires_grad=True)
    pitch = torch.full_like(depth, 0.002)
    turn = torch.tensor([2 * pi, 2 * pi, 2 * pi, pi, 1.0], requires_grad=True)
    feed = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0], requires_grad=True)
    cost = _approach_cost(forecast, depth, pitch, pitch, turn, turn.detach(), feed)
    df, da, dt = torch.autograd.grad(cost.sum(), (forecast, feed, turn))
    assert cost[0] < cost[1] and df[1] < 0
    assert cost[2] > cost[0] and da[2] > 0 and da[0] == 0
    assert cost[3] < cost[4] and dt[4] < 0


@pytest.mark.parametrize("control", ["c0", "c1", None])
def test_study_does_not_feed_hard_seat_events_back_into_actions(arm, control) -> None:
    env = arm(study_control=control)
    env.sensed = True
    env.features = torch.zeros(3, 4)
    env.held = torch.tensor([0, 7, 8])
    env.load = torch.full((3,), 1.5, requires_grad=True)
    env.limit = torch.full((3,), 4.0)
    env.turn = torch.full((3,), 2 * pi - 0.1, requires_grad=True)
    state = env._phys_state.clone().requires_grad_()
    args = (state, torch.zeros(3, 5), env._step_count)
    v = env._features(*args)
    torch.testing.assert_close(v[:, 55:57], torch.tensor([[0.15, 0.4]]).expand(3, 2))
    assert v.shape == (3, 66)
    assert env.held.tolist() == [0, 7, 8]
    if control is None:
        torch.testing.assert_close(v[:, 54], torch.tensor([0.0, 0.875, 1.0]))
        return
    assert torch.equal(v, v[:1].expand_as(v))
    dz, da, df = torch.autograd.grad(v[:, 54:56].sum(), (state, env.turn, env.load))
    assert (dz[:, 12] > 0).all() and (da > 0).all()
    torch.testing.assert_close(df, torch.full((3,), 0.1))
    env.held.zero_()
    assert torch.equal(v, env._features(*args))


def test_position_carry_recovers_sub_ulp_translation_without_changing_vjp(arm) -> None:
    """Individual increments round away, but the physical displacement accumulates."""
    env = arm(study_control="c0")
    env.task = "forge_nut"
    env.mj_model = SimpleNamespace(
        nv=16,
        jnt_qposadr=range(11),
        jnt_dofadr=range(11),
        jnt_type=[3] * 10 + [0],
        opt=SimpleNamespace(integrator=3),
    )
    env.enable_position_carry()
    x = env._phys_state.clone()
    x[:, 0] = 1.0
    x[:, 10] = -1.0
    x[:, 13] = 1.0
    x[:, 17] = 2**-26 / env.dt
    x[:, 27] = -x[:, 17]
    raw = x.clone().requires_grad_()
    for _ in range(8):
        raw = x.detach().clone().requires_grad_()
        x = env._after_integration(x, raw)
    assert torch.equal(x[:, 0], torch.full((3,), 1.0 + 2**-23))
    assert torch.equal(x[:, 10], -x[:, 0])
    assert torch.equal(x[:, 13:], raw[:, 13:])
    torch.testing.assert_close(
        torch.autograd.grad(x.sum(), raw)[0], torch.ones_like(raw)
    )
    with pytest.raises(RuntimeError, match="already initialized"):
        env.enable_position_carry()
