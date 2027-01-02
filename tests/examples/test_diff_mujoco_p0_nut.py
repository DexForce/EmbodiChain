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

"""CPU checks for M16 free approach and the two distinct seating criteria."""

from __future__ import annotations

from math import pi
from types import SimpleNamespace

import pytest
import torch

from examples.learning.diff_mujoco_rl.tasks.p0_nut import P0Nut

pytestmark = pytest.mark.no_sim


def _nut(count: int) -> P0Nut:
    env = P0Nut.__new__(P0Nut)
    env.j, env.nq, env.arm_dof, env.num_envs = 10, 17, 7, count
    env.r9 = env.retention = env.rotary = env.revised_reward = True
    env.profiled = env.sensed = env.removal = False
    env.max_episode_steps = 450
    env.goal = torch.tensor([0.47, 0.0, 0.068])
    env.parts = SimpleNamespace(
        travel=torch.full((count,), 0.002),
        pitch=torch.full((count,), 0.002),
        offset=torch.tensor([0.0, 0.0, 0.068]),
        thread=torch.ones(count, dtype=torch.bool),
    )
    env.turn = torch.zeros(count)
    env.command = torch.zeros(count, 2)
    return env


def test_free_rotation_brakes_without_driving_the_nut_or_losing_force_pulses() -> None:
    env = _nut(5)
    env._phys_state = torch.zeros(5, 33)
    env._phys_state[:, 7] = torch.deg2rad(torch.tensor([0.0, 60, 60, 60, 60]))
    env._phys_state[:, 12] = env.goal[2] + torch.tensor(
        [0.003, 0.003, 0.001, 0.003, 0.003]
    )
    env.plan = torch.tensor([[2.0, 120, -1, 1, 0]]).expand(5, -1)
    env.strength = 2.0
    env._step_count = torch.full((5,), 119)
    env.refs = torch.zeros(83, 7)
    env.correction = torch.zeros(83, 3, 7)
    env.ctrl_range = torch.tensor([[-9.0, 9.0]]).expand(10, -1)
    env.command[:, 0] = 0.003
    env.command[:, 1] = env._phys_state[:, 7]
    start = env.command.clone()
    action = torch.zeros(5, 5)
    action[:, 3] = torch.tensor([1.0, 1, 1, -1, 0])
    ctrl = env._action_to_ctrl(action.requires_grad_())
    rotation = ctrl[:, 7] - start[:, 1]
    assert 0 < rotation[1] < 0.1 * rotation[0]
    torch.testing.assert_close(rotation[2], rotation[0])
    torch.testing.assert_close(rotation[3], -rotation[1])
    assert rotation[4] == 0
    torch.testing.assert_close(env.command[:, 0], start[:, 0])
    torch.testing.assert_close(env._pulse[:, 2], torch.full((5,), -3.0))
    assert (torch.autograd.grad(rotation.sum(), action)[0][:, 3] > 0).all()


def test_base_depth_and_signed_wrist_yaw_are_independent_of_retained_turns() -> None:
    n = 6
    env = _nut(n)
    env.mj_model = SimpleNamespace(jnt_bodyid=[0] * 7 + [1, 0, 0, 2])
    env.held = torch.full((n,), 7)
    env.turn.fill_(2 * pi)
    env.loads = env.pen = [torch.zeros(n)]
    env.peak = env._drive_z = env._drive_angle = torch.zeros(n)
    env.features = torch.zeros(n, 4)
    state = torch.zeros(n, 33)
    state[:, 10:13] = env.goal
    # The original target is 3 mm below the bolt tip, 1 mm lower than
    # the retained one-turn zero. Its tolerance is one-sided.
    state[:, 12] += torch.tensor([0.0, -0.00030, -0.00030, -0.001, -0.00030, -0.00030])
    state[4, 10] += 0.0026
    state[:, 13] = 1
    state[5, 13] = torch.cos(torch.tensor(0.02))
    state[5, 15] = torch.sin(torch.tensor(0.02))
    xpos = torch.zeros(n, 3, 3)
    xpos[:, 2] = state[:, 10:13]
    xmat = torch.eye(3).expand(n, 3, 3, 3).clone()
    yaw = torch.deg2rad(torch.tensor([-20.0, -160, 0, -20, -20, -20]))
    xmat[:, 1, 0, 0] = yaw.cos()
    xmat[:, 1, 1, 0] = yaw.sin()
    # A 40 mrad tilt shifts the physical base sideways by 2.72 mm.
    xmat[5, 2, 0, 2] = torch.sin(torch.tensor(0.04))
    xmat[5, 2, 2, 2] = torch.cos(torch.tensor(0.04))
    contacts = torch.zeros(n, 2, 17)
    contacts[:, :, 1:4] = state[:, None, 10:13]
    contacts[:, :, 2] += torch.tensor([-0.008, 0.008])
    contacts[:, :, 16] = 2
    action = torch.zeros(n, 5)
    reward, _, _, info = env._compute_reward_and_done(
        state, state, xpos, xmat, action, action, contacts, torch.full((n,), 450)
    )
    assert info["success"].tolist() == [True, True, True, False, False, True]
    assert info["isaac_success"].tolist() == [False, True, False, True, False, False]
    assert info["factory_reward"][3] == pytest.approx(3.0)
    torch.testing.assert_close(
        reward, info["isaac_reward"] + 0.03 * info["retention_reward"]
    )


@pytest.mark.parametrize("sensed", [False, True])
def test_refinement_rewards_the_overlap_without_changing_either_gate(
    sensed: bool,
) -> None:
    n = 5
    # All samples already made one turn. Check the upper and lower failure
    # modes separately, including the laterally displaced carrier.
    offsets = torch.tensor(
        [
            [0, 0, -0.22],
            [0, 0, -0.30],
            [0, 0, -0.60],
            [0.8, 0, -0.30],
            [-0.8, 0, -0.30],
        ],
        requires_grad=True,
    )
    x = torch.zeros(n, 33)
    x[:, 10:13] = torch.tensor([0.47, 0, 0.068]) + offsets * 0.001
    x[:, 13] = 1
    rotation = torch.eye(3).expand(n, 3, 3, 3).clone()
    rotation[:, 1, :2, :2] = torch.tensor([[0.8660254, 0.5], [-0.5, 0.8660254]])
    position = torch.zeros(n, 3, 3)
    position[:, 2] = x[:, 10:13]
    drive = torch.zeros(n, requires_grad=True)
    contacts = torch.zeros(n, 2, 17)
    contacts[:, :, 1:4] = x.detach()[:, None, 10:13]
    contacts[:, :, 2] += torch.tensor([-0.008, 0.008])
    contacts[:, :, 16] = 4.0
    actions = torch.zeros(n, 5)

    def evaluate(refine: bool) -> tuple[torch.Tensor, dict]:
        env = _nut(n)
        env.refinement = refine
        env.sensed = sensed
        env.mj_model = SimpleNamespace(jnt_bodyid=[0] * 7 + [1, 0, 0, 2])
        env.held = torch.full((n,), 7)
        env.turn.fill_(2 * pi)
        env.limit = torch.full((n,), 5.0)
        env.loads = env.pen = [torch.zeros(n)]
        env.peak = env._drive_angle = torch.zeros(n)
        env._drive_z = drive
        env.features = torch.zeros(n, 4)
        score, _, _, info = env._compute_reward_and_done(
            x, x, position, rotation, actions, actions, contacts, torch.full((n,), 450)
        )
        return score, info

    prior, before = evaluate(False)
    refined, info = evaluate(True)
    for k in before:
        assert torch.equal(info[k], before[k])
    assert info["success"].tolist() == [True, True, False, False, False]
    assert info["isaac_success"].tolist() == [False, True, True, True, True]
    assert info["seating_error_m"][1].abs() < 1e-8
    torch.testing.assert_close(refined, prior + info["refinement_reward"])
    assert refined.argmax() == 1
    grad, drive_grad = torch.autograd.grad(refined.sum(), (offsets, drive))
    assert drive_grad[0] < 0 < drive_grad[2]
    assert torch.isfinite(grad).all()
    assert grad[0, 2] < 0 < grad[2, 2]
    assert grad[3, 0] < 0 < grad[4, 0]


def test_persistence_is_opt_in_for_refined_forge_only() -> None:
    for task, refined in (("nut", True), ("forge_nut", False)):
        with pytest.raises(ValueError, match="Persistence"):
            P0Nut(task, 1, refinement=refined, persistence=True)


def test_hold_clock_factory_snapshot_and_terminal_success_do_not_alias() -> None:
    steps = torch.tensor([449, 450, 451, 599, 600, 600])
    n = len(steps)
    env = _nut(n)
    env.sensed = env.refinement = env.persistence = True
    env.max_episode_steps = 600
    env.mj_model = SimpleNamespace(jnt_bodyid=[0] * 7 + [1, 0, 0, 2])
    env._motion = torch.zeros(n, 7)
    env.limit = torch.full((n,), 6.0)
    env.loads = [torch.ones(n)]
    env.pen = [torch.zeros(n)]
    env.peak = env._drive_z = env._drive_angle = torch.zeros(n)
    env.features = torch.zeros(n, 4)
    env.held = torch.tensor([7, 7, 7, 7, 7, 6])
    env.turn.fill_(2 * pi)
    state = torch.zeros(n, 33)
    state[:, 10:13] = env.goal
    state[:, 12] -= 0.0003
    state[:, 13] = 1
    prev = state.clone()
    prev[:, 12] += 0.000016
    xpos = torch.zeros(n, 3, 3)
    xpos[:, 2] = state[:, 10:13]
    xpos[:, 1] = xpos[:, 2]
    xpos[:, 1, 2] -= 0.1029
    xmat = torch.eye(3).expand(n, 3, 3, 3).clone()
    xmat[:, 1, :2, :2] = torch.tensor([[0.8660254, 0.5], [-0.5, 0.8660254]])
    con = torch.zeros(n, 2, 17)
    con[:, :, 1:4] = xpos[:, None, 2]
    con[:, :, 2] += torch.tensor([0.008, -0.008])
    con[:, :, 16] = 2.0
    a = torch.zeros(n, 5)
    score, terminated, truncated, info = env._compute_reward_and_done(
        prev, state, xpos, xmat, a, a, con, steps
    )
    assert not terminated.any()
    assert torch.equal(truncated, steps == 600)
    assert info["isaac_valid"].all()
    assert torch.equal(info["isaac_success"], steps == 450)
    assert info["success"].tolist() == [False, False, False, False, True, False]
    assert torch.equal(info["held"], env.held)
    assert torch.equal(info["limit"], env.limit)
    assert torch.equal(info["load"], env.load)
    assert torch.equal(info["command"], env.command)
    obs = info["terminal_observation"]
    assert obs.shape == (n, 66)
    torch.testing.assert_close(obs[:, 44], steps.clamp_max(450) / 450)
    torch.testing.assert_close(obs[:, 57], ((steps - 450) / 150).clamp_min(0))
    torch.testing.assert_close(obs[:, 60], info["grip_slip_m"] * 1000)
    torch.testing.assert_close(obs[:, 64], torch.full((n,), -0.10), atol=3e-5, rtol=0)
    assert (info["forecast_error_m"] < -0.0001).all()
    torch.testing.assert_close(
        score,
        info["isaac_reward"]
        + 0.03 * info["retention_reward"]
        + info["refinement_reward"]
        + info["persistence_reward"],
    )


def test_persistence_gradients_allow_correction_on_both_sides() -> None:
    from examples.learning.diff_mujoco_rl.tasks.p0_nut import _persistence_terms

    # The two center rows are at the same depth and drifting in opposite directions.
    e = torch.tensor([-0.00008, 0, 0, 0.00008], dtype=torch.float64, requires_grad=True)
    v = torch.tensor([0, -0.0000004, 0.0000004, 0], dtype=e.dtype, requires_grad=True)
    z = torch.zeros_like(e, requires_grad=True)
    spin = torch.zeros_like(e, requires_grad=True)

    def score(h, d, u, w):
        return _persistence_terms(
            torch.full_like(e, 450),
            h,
            d,
            u,
            w,
            torch.full_like(e, 0.002),
            torch.full_like(e, 2 * pi),
            torch.zeros_like(e),
            torch.ones_like(e),
            torch.ones_like(e),
        )[0]

    gradients = torch.autograd.grad(score(e, v, z, spin).sum(), (e, v, z, spin))
    for g, sign in zip(gradients, (1, 1, 1, -1)):
        assert (sign * g[:2] > 0).all()
        assert (sign * g[2:] < 0).all()
    assert torch.autograd.gradcheck(
        score, (e, v, z, spin), eps=1e-10, atol=0.0001, rtol=0.0001
    )


def test_timed_policy_period_preserves_impulse_and_corrective_authority() -> None:
    env = _nut(2)
    env.timed = True
    env.dt, env.control_substeps = env._control_timing()
    assert env.dt * env.control_substeps * 450 == pytest.approx(30.0)
    assert env.dt <= 0.001
    env._phys_state = torch.zeros(2, 33)
    env._phys_state[:, 12] = env.goal[2] - 0.0003
    env.turn.fill_(2 * pi)
    env.plan = torch.tensor([[2, 120, -1, 1, 0], [3, 120, 1, 1, 0]])
    env.strength = 2.0
    env.refs = torch.zeros(83, 7)
    env.correction = torch.zeros(83, 3, 7)
    env.ctrl_range = torch.tensor([[-9.0, 9.0]]).expand(10, -1)
    pulse = torch.zeros(2, 6)
    for step in range(118, 128):
        env._step_count = torch.full((2,), step)
        env._action_to_ctrl(torch.zeros(2, 5))
        env.loads = []
        for _ in range(env.control_substeps):
            env.loads.append(torch.zeros(2))
            pulse += env.dt * env._applied_pulse()
    # Both physical pulses last 80 ms, including the fractional final substep.
    torch.testing.assert_close(pulse[0, 2], torch.tensor(-3.0 * 0.08))
    torch.testing.assert_close(pulse[1, 5], torch.tensor(0.036 * 0.08))
    assert not env.command.any()
    a = torch.zeros(2, 5)
    a[:, 2] = torch.tensor([1.0, -1.0])
    env._action_to_ctrl(a.requires_grad_())
    assert env.command[0, 0] < -3e-6 and env.command[1, 0] > 3e-6
    grad = torch.autograd.grad(env.command[:, 0].sum(), a)[0]
    assert (grad[:, 2] < 0).all()


def test_timed_reward_cannot_replace_ontime_success_by_late_seating() -> None:
    from examples.learning.diff_mujoco_rl.tasks.p0_nut import (
        _factory_terms,
        _timed_objective,
    )

    def score(z, memory, step):
        zero = torch.zeros_like(z)
        base = torch.stack((zero, zero, z + 0.001), dim=1)
        yaw = zero - 0.5
        pitch = zero + 0.002
        valid, factory, _ = _factory_terms(base, torch.zeros_like(base), yaw, pitch)
        return _timed_objective(
            zero + step,
            memory,
            valid,
            factory,
            base,
            yaw,
            pitch,
            z + 0.0003,
            zero + 2 * pi,
            zero,
            zero,
        )[:2]

    # Every row passes the local depth test at 450, but the second is too
    # shallow for Factory. Both have exactly the same pose from 451 onwards.
    z = torch.tensor([-0.00030, -0.00022], dtype=torch.float64)
    state = z.new_zeros((2, 2))
    first, state = score(z, state, 449)
    last, state = score(z, state, 450)
    hold, _ = score(z.new_full((2,), -0.0003), state, 451)
    assert first[0] > first[1]
    assert last[0] > last[1] + 60
    assert 0 <= hold[1] < hold[0]
    assert 150 * hold.max() <= 16
    assert first[0] + last[0] > first[1] + last[1] + 150 * hold[1]

    # Check the true derivative through the transition to the extension.
    h = torch.tensor([-0.00039, -0.000235], dtype=z.dtype, requires_grad=True)

    def pair(height):
        before, saved = score(height, torch.zeros_like(state), 450)
        after, _ = score(z, saved, 451)
        return before + after

    gradient = torch.autograd.grad(pair(h).sum(), h)[0]
    assert gradient[0] > 0 > gradient[1]
    assert torch.autograd.gradcheck(pair, (h,), eps=1e-10, atol=0.001, rtol=1e-5)


def test_coordinated_rates_allow_recovery_but_no_automatic_feed_or_spin() -> None:
    from examples.learning.diff_mujoco_rl.tasks.p0_nut import _spindle_cost

    with pytest.raises(ValueError, match="timed"):
        P0Nut("forge_nut", 1, refinement=True, persistence=True, coordinated=True)

    n = 8
    env = _nut(n)
    env.timed = env.coordinated = True
    env.dt, env.control_substeps = env._control_timing()
    env.plan = torch.zeros(n, 5)
    env.strength = 2.0
    env._step_count = torch.full((n,), 100)
    env.refs = torch.zeros(83, 7)
    env.correction = torch.zeros(83, 3, 7)
    env.ctrl_range = torch.tensor([[-9.0, 9.0]]).expand(10, -1)
    env._phys_state = torch.zeros(n, 33)
    env._phys_state[:, 12] = env.goal[2] + 0.001
    env.turn[1] = pi
    env.command[1, 1] = pi
    env.command[4:, 1] = torch.tensor([-0.25, -0.25, 7.8, 0.0])
    env._phys_state[:, 7] = env.command[:, 1]
    start = env.command.clone()
    a = torch.zeros(n, 5)
    a[:3, 2] = torch.tensor([1, 1, -1])
    a[3:7, 3] = torch.tensor([-1, -1, 1, 1])
    env._action_to_ctrl(a.requires_grad_())
    dz, spin = (env.command - start).unbind(1)
    # At the same depth the unturned nut has less downward authority,
    # while the upward command still has its full useful travel.
    assert 0 < -dz[0] < -0.2 * dz[1] < dz[2]
    assert not dz[3:].any() and not spin[:3].any() and spin[7] == 0
    assert spin[3] < env._drive_angle[4] < 0 < spin[5]
    assert spin[4] == spin[6] == 0
    score = spin - dz - _spindle_cost(env._spindle_request)
    grad = torch.autograd.grad(score.sum(), a)[0]
    assert (grad[:, 2] > 0).all()
    # The saturated rows still receive a gradient pointing away from the stop.
    assert grad[4, 3] > 0 > grad[6, 3]


def test_coordinated_progress_rewards_free_spin_and_both_depth_margins() -> None:
    from examples.learning.diff_mujoco_rl.tasks.p0_nut import (
        _factory_terms,
        _timed_objective,
    )

    dtype = torch.float64
    z = torch.tensor(
        [0.003, 0.003, 0.003, -0.00022, -0.00030, -0.00038],
        dtype=dtype,
        requires_grad=True,
    )
    spindle = torch.tensor(
        [-0.2, 0, 0.2, 6.5, 6.5, 6.5], dtype=dtype, requires_grad=True
    )
    turn = torch.tensor([0, 0, 0, 2 * pi, 2 * pi, 2 * pi], dtype=dtype)
    step = torch.tensor([1, 1, 1, 449, 449, 449])
    zero = torch.zeros_like(z)
    base = torch.stack((zero, zero, z + 0.001), dim=1)
    pitch = zero + 0.002
    yaw = torch.atan2(-spindle.sin(), spindle.cos())
    valid, factory, _ = _factory_terms(base, torch.zeros_like(base), yaw, pitch)
    value, state, _ = _timed_objective(
        step,
        z.new_zeros((len(z), 2)),
        valid,
        factory,
        base,
        yaw,
        pitch,
        z + 0.0003,
        turn,
        zero,
        zero,
        spindle,
    )
    depth_grad, angle_grad = torch.autograd.grad(value.sum(), (z, spindle))
    assert value[0] < value[1] < value[2]
    assert (angle_grad[:3] > 0).all()
    assert value[3] < value[4] > value[5]
    assert depth_grad[3] < 0 < depth_grad[5]
    # Factory itself still accepts the over-deep sample and has no lower bound.
    assert valid[3:].tolist() == [False, True, True]
    assert not state[:, 1].any()


def test_late_brake_separates_passive_stops_and_active_relief() -> None:
    """A mixed batch can cross the boundary row by row, without automatic rotation."""

    def drive(mode: str) -> tuple[torch.Tensor, torch.Tensor]:
        env = _nut(5)
        env.timed = env.coordinated = True
        env.nut_brake = mode
        env.dt, env.control_substeps = env._control_timing()
        env.plan = torch.zeros(5, 5)
        env.strength = 2.0
        env._step_count = torch.tensor([299, 300, 300, 300, 300])
        env.refs = torch.zeros(83, 7)
        env.correction = torch.zeros(83, 3, 7)
        env.ctrl_range = torch.tensor([[-9.0, 9.0]]).expand(10, -1)
        env._phys_state = torch.zeros(5, 33)
        env._phys_state[:, 12] = env.goal[2] - 0.0004
        env._phys_state[4, 12] = env.goal[2] - 0.0002
        env.turn[:] = 5.65
        env.command[:, 1] = 5.65
        env._phys_state[:, 7] = 5.65
        start = env.command.clone()
        a = torch.zeros(5, 5)
        a[:, 2] = torch.tensor([1, 1, 0, -1, -1])
        a[:, 3] = torch.tensor([-1, -1, 0, 1, 0])
        env._action_to_ctrl(a.requires_grad_())
        assert torch.autograd.grad(env.command.sum(), a)[0].isfinite().all()
        return (env.command - start).unbind(1)

    base, spin0 = drive("off")
    slow, spin = drive("rates")
    stop, spin2 = drive("stop")
    relief, spin3 = drive("relief")
    assert base[0] == slow[0] == stop[0] == relief[0] < 0 and spin0[0] == spin[0]
    assert torch.equal(spin, spin2) and torch.equal(spin2, spin3)
    assert spin0[1] < spin[1] < 0 and spin[3] == spin0[3] > 0 and spin[2] == 0
    assert slow[1] < 0 and stop[1] == stop[2] == 0
    assert relief[1] > 0 and relief[2] > 0 and relief[3] == stop[3] > 0
    assert base[4] > slow[4] > 0


def test_damped_xy_respects_row_clocks_and_checkpoint_history(monkeypatch) -> None:
    from examples.learning.diff_mujoco_rl.tasks.perturbed_assembly import (
        PerturbedAssembly,
    )

    env = _nut(3)
    env.nut_brake = "damped"
    env.timed = env.persistence = True
    env._deadline = torch.zeros(3, 2)
    env._motion = torch.zeros(3, 7)
    env._filtered_xy = torch.zeros(3, 2)
    env._step_count = torch.tensor([0, 299, 300])
    u = torch.ones(3, 2, requires_grad=True)
    y = env._damp_lateral(u)
    assert torch.equal(y[:2], u[:2])
    torch.testing.assert_close(y[2], torch.full((2,), 0.2 / 3))
    monkeypatch.setattr(PerturbedAssembly, "_extra_checkpoint_tensors", lambda self: ())
    monkeypatch.setattr(
        PerturbedAssembly,
        "_restore_extra_checkpoint_tensors",
        lambda self, values: None,
    )
    saved = env._extra_checkpoint_tensors()
    env._step_count += 1
    advanced = env._damp_lateral(-u)
    env._restore_extra_checkpoint_tensors(saved)
    assert torch.equal(advanced, env._damp_lateral(-u))
    assert torch.autograd.grad(advanced.sum(), u)[0].isfinite().all()
    monkeypatch.setattr(
        PerturbedAssembly, "detach_state", lambda self: self._filtered_xy
    )
    assert env.detach_state().grad_fn is None
    monkeypatch.setattr(
        PerturbedAssembly, "_reset_task_buffers", lambda self, mask: None
    )
    env.persistence = False
    env._reset_task_buffers(torch.tensor([True, False, False]))
    assert not env._filtered_xy[0].any()
    assert torch.equal(env._filtered_xy[1:], advanced[1:])
