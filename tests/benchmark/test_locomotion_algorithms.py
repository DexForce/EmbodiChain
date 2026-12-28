# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""CPU references for locomotion policy updates without a physics backend."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts.benchmark.rl.diff_locomotion.algorithms.action_metric import (
    ActionMetric,
    conjugate_gradient,
)
from scripts.benchmark.rl.diff_locomotion.algorithms.fitting import fit_actions
from scripts.benchmark.rl.diff_locomotion.algorithms.shac import (
    action_limit,
    apply_shac_step,
)
from scripts.benchmark.rl.diff_locomotion.algorithms.targets import (
    clip_batched_gradient_norm_median_graphsafe,
    make_targets,
)
from scripts.benchmark.rl.diff_locomotion.algorithms.world_model import (
    LocomotionResidualWM,
    LocoReplayBuffer,
)
from scripts.benchmark.rl.diff_locomotion.envs.rewards import compute_smooth_reward
from scripts.benchmark.rl.diff_locomotion.envs.rotations import quat_exp
from scripts.benchmark.rl.diff_locomotion.experiments.fit_probe import (
    fit_quality,
    sampling_seed,
)


def test_action_metric_matches_explicit_jacobian() -> None:
    """Check both matrix products and the solve against a small dense system."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        net = nn.Sequential(nn.Linear(3, 4), nn.ELU(), nn.Linear(4, 2)).double()
        x = torch.randn(13, 3, dtype=torch.float64)
        params = dict(net.named_parameters())
        jac = torch.func.jacrev(lambda p: torch.func.functional_call(net, p, x))(params)
        matrix = torch.cat([entry.reshape(26, -1) for entry in jac.values()], dim=1)
        v = torch.randn(matrix.shape[1], dtype=x.dtype)
        g = torch.randn(13, 2, dtype=x.dtype)
    metric = ActionMetric(net, x)
    torch.testing.assert_close(metric.jvp(v).flatten(), matrix @ v)
    torch.testing.assert_close(metric.vjp(g), matrix.T @ g.flatten())
    system = matrix.T @ matrix / len(x) + 0.2 * torch.eye(len(v), dtype=x.dtype)
    direction, residual = conjugate_gradient(metric, v, 0.2, 40)
    torch.testing.assert_close(direction, torch.linalg.solve(system, v))
    assert residual < 1e-7
    zero, _ = conjugate_gradient(metric, v * 0, 0.02, 16)
    assert torch.count_nonzero(zero) == 0
    with pytest.raises(TypeError):
        ActionMetric(nn.Sequential(net[0], nn.ReLU(), net[2]), x)


@pytest.mark.parametrize(
    "direction,multiple", [("adam", 0.0), ("natural", 0.0), ("natural", 3.0)]
)
def test_measured_action_bound_and_clip_ties(direction: str, multiple: float) -> None:
    """The measured displacement must obey the bound after nonlinearity."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        actor = nn.Sequential(nn.Linear(4, 8), nn.ELU(), nn.Linear(8, 2))
        x = torch.randn(57, 4)
        adjoints = torch.randn(57, 2) / len(x)
    reference = copy.deepcopy(actor)
    bounds = (torch.tensor(-1.0), torch.tensor(1.0))
    raw = actor(x)
    raw = raw + (torch.linspace(-1.2, 1.2, len(x)).unsqueeze(1) - raw.detach())
    # Include exact ties at both bounds in addition to saturated samples.
    with torch.no_grad():
        raw[:2] = torch.tensor([[-1.0, 1.0], [1.0, -1.0]])
    bounded = torch.maximum(torch.minimum(raw, bounds[1]), bounds[0])
    grads = torch.autograd.grad((bounded * adjoints).sum(), actor.parameters())
    gradient = torch.cat([g.flatten() for g in grads])
    with torch.no_grad():
        actor[-1].bias.add_(0.5)
    measures = apply_shac_step(
        actor,
        reference,
        x,
        gradient,
        adjoints,
        raw.detach(),
        bounds,
        update=7,
        limit=0.02,
        direction=direction,
        relative_clip=multiple,
    )
    actual = (actor(x) - reference(x)).detach().square().mean().sqrt().item()
    assert measures["actual_rms"] == pytest.approx(actual)
    assert 0 < actual <= 0.0200001
    assert measures["ref_error"] < 1e-5
    if direction == "adam":
        assert measures["scaled"] <= 1
    with pytest.raises(FloatingPointError):
        apply_shac_step(
            actor,
            reference,
            x,
            -gradient,
            adjoints,
            raw.detach(),
            bounds,
            update=7,
            limit=0.02,
            direction="natural",
        )


def test_action_schedule_uses_full_budget() -> None:
    """The fixed-length prefix must use the original rollout schedule."""
    assert action_limit(1, 630, 0.02, 20) == pytest.approx(0.001)
    assert action_limit(20, 630, 0.02, 20) == pytest.approx(0.02)
    assert action_limit(630, 630, 0.04, 20) == pytest.approx(0.006)
    assert action_limit(300, 630, 0.04, 20) > action_limit(300, 300, 0.04, 20)


def test_live_median_and_out_of_range_policy() -> None:
    """Finite positive rows define the lower median, excluding the dead rows."""
    slopes = torch.tensor(
        [
            [0.0, 0.0],
            [float("nan"), 1.0],
            [1.0, 0.0],
            [0.0, 2.0],
            [0.0, 3.0],
            [60.0, 80.0],
        ]
    )
    clipped = clip_batched_gradient_norm_median_graphsafe(slopes, 3.0)
    torch.testing.assert_close(
        clipped.norm(dim=1), torch.tensor([0.0, 0.0, 1.0, 2.0, 3.0, 6.0])
    )
    blank = clip_batched_gradient_norm_median_graphsafe(slopes[:2], 3.0)
    assert not torch.count_nonzero(blank)
    base = torch.zeros_like(clipped)
    base[0, 0] = 7.0
    targets = make_targets(base, clipped, torch.ones(6), step_rms=0.08, bound=6.0)
    assert targets.live_count == 4 and targets.weights.sum() == 5
    assert targets.actions[0, 0] == 6.0
    assert float(targets.actions[2:].square().mean().sqrt()) == pytest.approx(0.08)


@pytest.mark.parametrize("size", [0, 5, 16])
def test_fitting_uses_fixed_targets_and_independent_samples(size: int) -> None:
    """Check all optimizer steps, repeated row indices and the default RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        actor = nn.Linear(3, 2)
        x = torch.randn(16, 3)
        gradient = torch.randn(16, 2)
    other = copy.deepcopy(actor)
    targets = make_targets(actor(x), gradient, torch.ones(16), step_rms=0.08, bound=6.0)
    step_seed = sampling_seed(23, 12)
    assert step_seed == 1_230_012
    rows = []
    state = torch.random.get_rng_state()
    result = fit_actions(
        actor,
        actor.parameters(),
        torch.optim.Adam(actor.parameters(), lr=0.002),
        x,
        targets,
        steps=8,
        batch_size=size,
        max_grad_norm=1.0,
        generator=torch.Generator().manual_seed(step_seed),
        observe=lambda k, phase, idx: rows.append(idx) if idx is not None else None,
    )
    assert result.completed == 8
    assert torch.equal(state, torch.random.get_rng_state())
    optim = torch.optim.Adam(other.parameters(), lr=0.002)
    rng = torch.Generator().manual_seed(step_seed)
    for k in range(8):
        idx = (
            torch.randint(0, 16, (size,), generator=rng)
            if 0 < size < 16
            else torch.arange(16)
        )
        if 0 < size < 16:
            assert torch.equal(rows[k], idx)
        loss = (other(x[idx]) - targets.actions[idx]).square().mean()
        optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(other.parameters(), 1.0)
        optim.step()
    torch.testing.assert_close(actor(x), other(x))
    measured = fit_quality(targets, actor(x), rows)
    assert measured["unique"] == (torch.cat(rows).unique().numel() if rows else len(x))
    assert measured["seen_n"] + measured["unseen_n"] == 16
    assert measured["all_after"] == pytest.approx(
        measured["seen_after"] + measured["unseen_after"]
    )


def test_tracking_potentials_have_distinct_large_error_gradients() -> None:
    """Verify both the value shifts and the training signal far from the command."""
    residual = torch.tensor([0.0, 0.5, 3.0], dtype=torch.float64, requires_grad=True)
    zero = torch.zeros_like(residual)
    feet = zero[:, None].expand(-1, 2)
    error = (residual.square() + 0.01).sqrt() - 0.1
    for soft in (True, False):
        reward = compute_smooth_reward(
            r_cont_base=zero,
            lin_err_sq=residual.square(),
            ang_err_sq=zero,
            cmd_xy=feet,
            foot_z_rel=feet,
            foot_swing_speed_xy=feet,
            foot_contact_speed_xy=feet,
            root_clearance=zero,
            proj_grav_z=-torch.ones_like(zero),
            alive_bonus=0.25,
            w_lin_pot=2.0,
            w_ang_pot=0.0,
            charb_delta=0.1,
            w_clearance=0.0,
            z_tgt=0.0,
            h_gate=0.0,
            w_slide=0.0,
            w_safe_barrier=0.0,
            z_safe=0.0,
            tilt_safe_cos=0.0,
            is_biped=True,
            softplus_potential=soft,
        )
        potential = 0.2 * torch.log1p(torch.exp(5 * (1 - error))) if soft else -error
        torch.testing.assert_close(reward, 0.25 + 2 * potential)
        slope = -2 * residual / (error + 0.1)
        if soft:
            slope = slope * torch.sigmoid(5 * (1 - error))
        torch.testing.assert_close(
            torch.autograd.grad(reward.sum(), residual)[0], slope
        )


def test_world_model_round_trip_in_both_joint_layouts() -> None:
    """Recover intended states after a body rotation and joint reordering."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        start, goal = 0.2 * torch.randn(2, 6, 19)
        for s in (start, goal):
            s[:, 3:7] = quat_exp(torch.randn(6, 3) * 0.4)
        for order in (torch.arange(3), torch.tensor([1, 2, 0])):
            layout = SimpleNamespace(
                nq=10,
                nv=9,
                num_joints=3,
                _root_qadr=0,
                _root_dadr=0,
                _act_qadr=7 + order,
                _act_dadr=6 + order,
                _q_default=torch.zeros(3),
                terrain_map=None,
                height_scan_dim=0,
                _scan_offsets=None,
            )
            model = LocomotionResidualWM(layout, hidden=(8,), use_bf16=False)
            delta = model.compute_target_delta(start, goal)
            torch.testing.assert_close(model.integrate(start, delta), goal)
            # The residual head starts at zero, including for a rotated root.
            torch.testing.assert_close(model.step(start, torch.zeros(6, 3)), start)


def test_model_replay_wraps_and_masks_across_a_reset() -> None:
    """Never learn a transition to a new episode or sample unwritten history."""
    replay = LocoReplayBuffer(4, 1, 3, 1, torch.device("cpu"))
    with pytest.raises(ValueError, match="history"):
        replay.sample_windows(1, 4)
    for i in range(6):
        s = torch.full((1, 3), float(i))
        replay.add(
            s,
            s,
            s[:, :1],
            s[:, :1],
            s + 1,
            torch.tensor([i == 3]),
            torch.tensor([i == 4]),
        )
    with torch.random.fork_rng(devices=[]):
        sample = replay.sample_windows(1, 4)
        start, _, _ = replay.sample_starts(1, reset_fraction=1.0)
    assert sample["s"][0, :, 0].tolist() == [2, 3, 4, 5]
    assert sample["mask"].tolist() == [[1, 0, 0, 0]]
    assert start.tolist() == [[4, 4, 4]]


def test_actor_updates_reject_silent_broadcasts_and_aliasing() -> None:
    """Mask or action broadcasting can silently couple different rollout rows."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        actor = nn.Sequential(nn.Linear(2, 1))
    x = torch.ones(4, 2)
    means = actor(x).detach()
    slopes = torch.ones_like(means)
    with pytest.raises(ValueError, match="weights"):
        make_targets(means, slopes, torch.ones(4, 1), step_rms=0.08, bound=6.0)
    targets = make_targets(means, slopes, torch.ones(4), step_rms=0.08, bound=6.0)
    with pytest.raises(ValueError, match="matrices"):
        fit_actions(
            lambda t: actor(t).squeeze(-1),
            actor.parameters(),
            torch.optim.Adam(actor.parameters()),
            x,
            targets,
            steps=1,
            batch_size=0,
            max_grad_norm=1.0,
        )
    with pytest.raises(ValueError, match="separate copy"):
        apply_shac_step(
            actor,
            actor,
            x,
            torch.ones(3),
            slopes,
            means,
            (torch.tensor(-1.0), torch.tensor(1.0)),
            update=1,
            limit=0.02,
            direction="natural",
        )
