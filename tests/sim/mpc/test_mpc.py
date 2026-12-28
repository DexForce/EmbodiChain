# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit and GPU integration tests for embodichain.lab.sim.mpc Phase 1 planners."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import pytest
import torch

from embodichain.compute.trajectory import (
    BSplineTrajectoryParam,
    BSplineTrajectorySpec,
    DirectTrajectoryParam,
)
from embodichain.lab.sim.diff import (
    BatchedOptGuardCfg,
    DifferentiableRollout,
)
from embodichain.lab.sim.mpc import (
    GradientMPCCfg,
    GradientMPCPlanner,
    MPCPlannerProtocol,
    MPCProblem,
    SamplingMPCCfg,
    SamplingMPCPlanner,
    broadcast_functional_state,
    state_from_mujoco_repeated,
)


@dataclass
class _MockState:
    physical: dict[str, torch.Tensor]
    history: dict[str, torch.Tensor] = field(default_factory=dict)
    valid_history_lengths: torch.Tensor | None = None


class _LinearPointMassSession:
    """Differentiable 2-D double-integrator mock session for deterministic CPU tests."""

    def __init__(
        self,
        num_envs: int,
        dt: float = 0.1,
        *,
        invalid_env: int | None = None,
        require_no_grad: bool = False,
    ) -> None:
        self.num_envs = num_envs
        self.dt = dt
        self.mode = "mock"
        self.device = torch.device("cpu")
        self.invalid_env = invalid_env
        self.require_no_grad = require_no_grad
        self.rollout_calls = 0

    def rollout(
        self,
        initial_state: _MockState,
        controls: torch.Tensor,
        *,
        horizon_steps: int | None = None,
        record_states: bool = False,
        tail_states: int = 1,
    ) -> DifferentiableRollout:
        self.rollout_calls += 1
        if self.require_no_grad:
            assert not torch.is_grad_enabled(), "SamplingMPCPlanner must run in no_grad"
        assert isinstance(controls, torch.Tensor)
        h = controls.shape[1] if horizon_steps is None else horizon_steps
        pos = initial_state.physical["pos"]
        vel = initial_state.physical["vel"]
        states: list[_MockState] = []
        keep_from = 0 if record_states else max(0, h - tail_states)
        for step in range(h):
            acc = controls[:, step, :]
            vel = vel + acc * self.dt
            pos = pos + vel * self.dt
            st = _MockState(physical={"pos": pos, "vel": vel})
            if step >= keep_from:
                states.append(st)
        valid = torch.ones((self.num_envs,), dtype=torch.bool, device=pos.device)
        if self.invalid_env is not None:
            valid[self.invalid_env] = False
        return DifferentiableRollout(
            final_state=states[-1],
            states=tuple(states),
            valid=valid,
            signals={},
        )


def test_gradient_mpc_receding_horizon_recovers_from_mid_episode_disturbance() -> None:
    """Closed-loop GradientMPC tracks target despite an unmodeled mid-episode impulse."""
    num_envs = 2
    horizon = 8
    num_knots = 4
    dt = 0.1
    session = _LinearPointMassSession(num_envs=num_envs, dt=dt)
    spline = BSplineTrajectoryParam(
        BSplineTrajectorySpec(
            num_steps=horizon, num_knots=num_knots, start_repeat=1, end_repeat=2
        )
    )
    target = torch.tensor([[1.5, -1.0], [-1.2, 1.4]], dtype=torch.float32)
    low = torch.full((1, 1, 2), -10.0)
    high = torch.full((1, 1, 2), 10.0)

    def _decode(knots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        acc, eff = spline.evaluate(knots, low=low, high=high)
        return acc, eff

    def _evaluate(
        rollout: DifferentiableRollout,
        _eff: torch.Tensor,
        _aux: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Stage + terminal tracking cost across retained states.
        pos_err_sq = torch.zeros(num_envs)
        for st in rollout.states:
            pos_err_sq = pos_err_sq + ((st.physical["pos"] - target) ** 2).sum(dim=-1)
        final_pos = rollout.final_state.physical["pos"]
        final_vel = rollout.final_state.physical["vel"]
        loss = (
            pos_err_sq / len(rollout.states)
            + 4.0 * ((final_pos - target) ** 2).sum(dim=-1)
            + 0.4 * (final_vel**2).sum(dim=-1)
        )
        dist = torch.norm(final_pos - target, dim=-1).detach()
        return loss, {"final_dist": dist}

    problem = MPCProblem(
        decode_controls=_decode,
        evaluate_rollout=_evaluate,
        param_low=low,
        param_high=high,
        horizon_steps=horizon,
    )
    planner = GradientMPCPlanner(
        session,
        GradientMPCCfg(
            num_iters=8,
            warm_start_iters=25,
            lr=0.45,
            momentum_decay=0.0,
            record_states=True,
        ),
    )
    assert isinstance(planner, MPCPlannerProtocol)
    planner.reset(torch.zeros((num_envs, num_knots, 2)))

    pos = torch.zeros((num_envs, 2))
    vel = torch.zeros((num_envs, 2))
    total_ticks = 18
    for tick in range(total_ticks):
        cur_state = _MockState(physical={"pos": pos.clone(), "vel": vel.clone()})
        res = planner.plan(
            cur_state,
            problem,
            shift_fn=lambda k: spline.shift(k, 1, low=low, high=high),
        )
        assert res.action is not None and res.action.shape == (num_envs, 2)
        assert bool(res.valid_mask.all())
        vel = vel + res.action * dt
        pos = pos + vel * dt
        # Inject an unexpected lateral/opposite impulse at tick 6.
        if tick == 6:
            vel = vel + torch.tensor([[-1.2, 1.0], [1.0, -1.2]])

    final_err = torch.norm(pos - target, dim=-1)
    assert float(final_err.max()) < 0.12


def test_gradient_mpc_isolates_invalid_env_and_supports_momentum_decay() -> None:
    num_envs = 3
    session = _LinearPointMassSession(num_envs=num_envs, dt=0.1, invalid_env=1)
    param = DirectTrajectoryParam()
    target = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, -1.0]])

    def _decode(u: torch.Tensor) -> tuple[torch.Tensor, None]:
        return param.evaluate(u)[0], None

    def _evaluate(
        rollout: DifferentiableRollout,
        _aux: None,
        _aux_vars: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        p = rollout.final_state.physical["pos"]
        loss = ((p - target) ** 2).sum(dim=-1)
        # Inject NaN on env 1 to verify sibling envs (0, 2) remain completely unaffected.
        loss = torch.where(
            torch.tensor([False, True, False]),
            torch.full_like(loss, float("nan")),
            loss,
        )
        return loss, {}

    problem = MPCProblem(decode_controls=_decode, evaluate_rollout=_evaluate)
    planner = GradientMPCPlanner(
        session,
        GradientMPCCfg(
            num_iters=10,
            lr=0.4,
            momentum_decay=0.5,
            guard=BatchedOptGuardCfg(max_grad_norm=5.0, rollback_on_invalid=True),
        ),
    )
    init_u = torch.zeros((num_envs, 5, 2))
    planner.reset(init_u)
    st = _MockState(
        physical={"pos": torch.zeros((num_envs, 2)), "vel": torch.zeros((num_envs, 2))}
    )
    res = planner.plan(st, problem)
    assert bool(res.valid_mask[0]) and bool(res.valid_mask[2])
    assert not bool(res.valid_mask[1])
    assert torch.isfinite(res.params).all()
    # Env 1 stays untouched at initial zero parameters; envs 0 and 2 make clear progress.
    torch.testing.assert_close(res.params[1], init_u[1])
    assert float(res.best_cost[0]) < 0.25 and float(res.best_cost[2]) < 0.25

    # Shift with momentum_decay=0.5 preserves decayed optimizer buffers without error.
    shifted = planner.shift(lambda u: param.shift(u, 1))
    assert shifted.shape == init_u.shape
    assert planner._optimizer is not None
    assert len(planner._optimizer.state) > 0


@pytest.mark.parametrize(
    ("algorithm", "update_rule", "diffuse_steps"),
    [
        ("dial", "weighted", 4),
        ("mppi", "weighted", 2),
        ("dial", "elite", 4),
    ],
)
def test_sampling_mpc_modes_converge_under_no_grad_on_nonsmooth_cost(
    algorithm: str, update_rule: str, diffuse_steps: int
) -> None:
    """MPPI, DIAL-MPC, and Elite modes solve a non-smooth L1 tracking cost without grads."""
    n_ctrl = 2
    n_samples = 32
    horizon = 6
    num_knots = 4
    dt = 0.1
    session = _LinearPointMassSession(
        num_envs=n_ctrl * n_samples, dt=dt, require_no_grad=True
    )
    spline = BSplineTrajectoryParam(
        BSplineTrajectorySpec(num_steps=horizon, num_knots=num_knots, end_repeat=2)
    )
    target_ctrl = torch.tensor([[0.9, -0.6], [-0.7, 0.8]], dtype=torch.float32)
    target_flat = target_ctrl.repeat_interleave(n_samples, dim=0)
    low = torch.full((1, 1, 2), -8.0)
    high = torch.full((1, 1, 2), 8.0)

    def _decode(knots: torch.Tensor) -> tuple[torch.Tensor, None]:
        return spline.evaluate(knots, low=low, high=high)[0], None

    def _evaluate(
        rollout: DifferentiableRollout,
        _aux: None,
        _aux_vars: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        pos = rollout.final_state.physical["pos"]
        # Non-smooth L1 + piecewise step penalty (unreachable by pure smooth gradients).
        dist = torch.norm(pos - target_flat, dim=-1)
        l1 = (pos - target_flat).abs().sum(dim=-1)
        bonus = torch.where(
            dist < 0.25, torch.zeros_like(dist), torch.full_like(dist, 0.5)
        )
        return l1 + bonus, {"dist": dist}

    problem = MPCProblem(
        decode_controls=_decode,
        evaluate_rollout=_evaluate,
        param_low=low,
        param_high=high,
        horizon_steps=horizon,
    )
    planner = SamplingMPCPlanner(
        session,
        SamplingMPCCfg(
            algorithm=algorithm,  # type: ignore[arg-type]
            update_rule=update_rule,  # type: ignore[arg-type]
            num_samples=n_samples,
            num_diffuse_steps=diffuse_steps,
            temperature=0.15,
            noise_std=2.5,
            traj_anneal=0.6,
            horizon_anneal=0.85,
            elite_fallback=(update_rule == "weighted"),
            seed=7,
        ),
    )
    assert isinstance(planner, MPCPlannerProtocol)
    planner.reset(torch.zeros((n_ctrl, num_knots, 2)))

    base_state = _MockState(
        physical={"pos": torch.zeros((n_ctrl, 2)), "vel": torch.zeros((n_ctrl, 2))}
    )
    batched_state = broadcast_functional_state(session, base_state, n_samples)
    assert batched_state.physical["pos"].shape == (n_ctrl * n_samples, 2)

    res = planner.plan(batched_state, problem)
    assert res.action is not None and res.action.shape == (n_ctrl, 2)
    assert res.planned_controls is not None
    assert res.planned_controls.shape == (n_ctrl, horizon, 2)
    assert bool(res.valid_mask.all())
    assert float(res.best_cost.max()) < 0.45


def test_mpc_config_and_state_helper_validation() -> None:
    with pytest.raises(ValueError, match="num_iters"):
        GradientMPCCfg(num_iters=0)
    with pytest.raises(ValueError, match="momentum_decay"):
        GradientMPCCfg(momentum_decay=1.5)
    with pytest.raises(ValueError, match="num_samples"):
        SamplingMPCCfg(num_samples=1)
    with pytest.raises(ValueError, match="traj_anneal"):
        SamplingMPCCfg(traj_anneal=0.0)
    with pytest.raises(ValueError, match="divisible"):
        SamplingMPCPlanner(
            _LinearPointMassSession(num_envs=10), SamplingMPCCfg(num_samples=4)
        )
    with pytest.raises(RuntimeError, match="reset"):
        GradientMPCPlanner(_LinearPointMassSession(num_envs=2)).shift(lambda x: x)
    with pytest.raises(ValueError, match="repeats"):
        broadcast_functional_state(
            _LinearPointMassSession(num_envs=2),
            _MockState(physical={"pos": torch.zeros(2, 2)}),
            0,
        )


def test_broadcast_functional_state_preserves_flat_newton_world_order() -> None:
    """Flat world-major joint/body buffers must repeat per world, not per element."""
    # Single plant world with 2 DOFs and 3 bodies broadcast to 3 parallel rollouts.
    session_1 = _LinearPointMassSession(num_envs=3)
    st_1 = _MockState(
        physical={
            "joint_q": torch.tensor([1.0, 2.0]),
            "joint_qd": torch.tensor([10.0, 20.0]),
            "body_q": torch.arange(3 * 7, dtype=torch.float32).reshape(3, 7),
            "body_qd": torch.arange(3 * 6, dtype=torch.float32).reshape(3, 6),
        },
        history={"states_embedding": torch.tensor([[[1.0, 2.0]]])},
        valid_history_lengths=torch.tensor([5]),
    )
    b1 = broadcast_functional_state(session_1, st_1, 3)
    torch.testing.assert_close(
        b1.physical["joint_q"], torch.tensor([1.0, 2.0, 1.0, 2.0, 1.0, 2.0])
    )
    torch.testing.assert_close(
        b1.physical["joint_qd"], torch.tensor([10.0, 20.0, 10.0, 20.0, 10.0, 20.0])
    )
    assert b1.physical["body_q"].shape == (9, 7)
    torch.testing.assert_close(b1.physical["body_q"][0:3], st_1.physical["body_q"])
    torch.testing.assert_close(b1.physical["body_q"][3:6], st_1.physical["body_q"])
    torch.testing.assert_close(b1.physical["body_q"][6:9], st_1.physical["body_q"])
    assert b1.history["states_embedding"].shape == (3, 1, 2)
    assert b1.valid_history_lengths is not None
    assert b1.valid_history_lengths.tolist() == [5, 5, 5]

    # Two plant worlds with 2 DOFs each broadcast with repeats=2 -> [w0, w0, w1, w1].
    session_2 = _LinearPointMassSession(num_envs=4)
    st_2 = _MockState(
        physical={
            "joint_q": torch.tensor([1.0, 2.0, 3.0, 4.0]),
            "body_q": torch.arange(4 * 7, dtype=torch.float32).reshape(4, 7),
        }
    )
    b2 = broadcast_functional_state(session_2, st_2, 2)
    torch.testing.assert_close(
        b2.physical["joint_q"],
        torch.tensor([1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]),
    )
    torch.testing.assert_close(b2.physical["body_q"][0:2], st_2.physical["body_q"][0:2])
    torch.testing.assert_close(b2.physical["body_q"][2:4], st_2.physical["body_q"][0:2])
    torch.testing.assert_close(b2.physical["body_q"][4:6], st_2.physical["body_q"][2:4])
    torch.testing.assert_close(b2.physical["body_q"][6:8], st_2.physical["body_q"][2:4])

    # Non-divisible leading dimensions raise cleanly instead of silently misaligning.
    with pytest.raises(ValueError, match="divisible"):
        broadcast_functional_state(
            _LinearPointMassSession(num_envs=4),
            _MockState(physical={"joint_q": torch.zeros(3)}),
            2,
        )


def test_gradient_mpc_supports_rank1_params_and_guards_before_best_update() -> None:
    """GradientMPC handles rank-1 (B,) params and checks rollback before updating best."""
    num_envs = 2
    session = _LinearPointMassSession(num_envs=num_envs, dt=0.1)
    target = torch.tensor([[0.5, 0.0], [-0.5, 0.0]])
    seen_p: list[torch.Tensor] = []

    def _decode(p: torch.Tensor) -> tuple[torch.Tensor, None]:
        seen_p.append(p.detach().clone())
        # Rank-1 (B,) scalar acceleration along X, zero along Y over H=3 steps.
        acc = (
            torch.stack([p, torch.zeros_like(p)], dim=-1).unsqueeze(1).expand(-1, 3, -1)
        )
        return acc, None

    def _evaluate(
        rollout: DifferentiableRollout, _aux: None, _aux_vars: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        it = len(seen_p) - 1
        pos = rollout.final_state.physical["pos"]
        err = ((pos - target) ** 2).sum(dim=-1)
        dist = torch.norm(pos - target, dim=-1).detach()
        if it == 2:
            # Lower loss with metric spike on env 0 -> must not overwrite best_metrics/params.
            dist = torch.stack([torch.tensor(5.0), dist[1]])
        return err, {"dist": dist}

    planner = GradientMPCPlanner(
        session,
        GradientMPCCfg(
            num_iters=12,
            lr=0.4,
            guard=BatchedOptGuardCfg(
                rollback_on_invalid=True,
                rollback_after_iter=2,
                rollback_metric_key="dist",
                rollback_abs_threshold=2.0,
                rollback_delta_threshold=0.5,
            ),
        ),
    )
    planner.reset(torch.zeros((num_envs,)))
    st = _MockState(
        physical={"pos": torch.zeros((num_envs, 2)), "vel": torch.zeros((num_envs, 2))}
    )
    res = planner.plan(
        st, MPCProblem(decode_controls=_decode, evaluate_rollout=_evaluate)
    )

    assert bool(res.valid_mask.all())
    assert res.params.shape == (num_envs,)
    # Iter 3 must see iter 1's best for env 0 after iter 2's spike rolled back.
    torch.testing.assert_close(seen_p[3][0], seen_p[1][0])
    assert float(res.metrics["dist"][0].item()) < 0.5


def test_gradient_mpc_single_iter_updates_and_preserves_warm_start_on_invalid_ticks() -> (
    None
):
    """num_iters=1 evaluates post-step candidate; invalid ticks never drift via momentum."""
    num_envs = 2
    session = _LinearPointMassSession(num_envs=num_envs, dt=0.1)

    def _decode(p: torch.Tensor) -> tuple[torch.Tensor, None]:
        # Map (B, 1, 1) scalar to (B, 1, 2) controls for trivial inspection.
        zeros = torch.zeros_like(p)
        return torch.cat([p, zeros], dim=-1), None

    def _eval_quad(
        rollout: DifferentiableRollout,
        _aux: None,
        aux_vars: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Target acceleration = 0.2 -> pos after 1 step of dt=0.1 is 0.01 * p.
        p_est = rollout.final_state.physical["pos"][:, 0] / 0.01
        aux_pen = (aux_vars["scale"] - 1.5).square()
        return (p_est - 0.2).square() + aux_pen, {"p_est": p_est.detach()}

    # Mixed float lower bound + per-env tensor upper bound exercises bound normalization.
    problem = MPCProblem(
        decode_controls=_decode,
        evaluate_rollout=_eval_quad,
        aux_bounds={"scale": (0.0, torch.tensor([1.0, 2.0]))},
        horizon_steps=1,
    )
    planner = GradientMPCPlanner(
        session,
        GradientMPCCfg(num_iters=1, lr=0.05, momentum_decay=0.5),
    )
    planner.reset(
        torch.zeros((num_envs, 1, 1)),
        aux_params={"scale": torch.tensor([0.5, 0.5])},
    )
    st = _MockState(
        physical={"pos": torch.zeros((num_envs, 2)), "vel": torch.zeros((num_envs, 2))}
    )

    prev_cost = float("inf")
    prev_action = 0.0
    for _ in range(3):
        res = planner.plan(st, problem)
        assert bool(res.valid_mask.all())
        assert res.action is not None
        cur_action = float(res.action[0, 0].item())
        cur_cost = float(res.best_cost[0].item())
        assert cur_action > prev_action
        assert cur_cost < prev_cost
        assert float(res.aux_params["scale"][0].item()) <= 1.0 + 1e-6
        prev_action = cur_action
        prev_cost = cur_cost

    # Now run two completely invalid ticks with 3 iters each: warm start must not drift
    # under carried-over Adam momentum (momentum_decay=0.5).
    saved_params = planner.nominal_params.clone()
    saved_aux = planner.nominal_aux_params["scale"].clone()

    def _eval_invalid(
        rollout: DifferentiableRollout,
        _aux: None,
        aux_vars: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        p_est = rollout.final_state.physical["pos"][:, 0] / 0.01
        return p_est * float("nan"), {"p_est": p_est.detach()}

    invalid_problem = MPCProblem(
        decode_controls=_decode,
        evaluate_rollout=_eval_invalid,
        aux_bounds={"scale": (0.0, torch.tensor([1.0, 2.0]))},
        horizon_steps=1,
    )
    for _ in range(2):
        inv_res = planner.plan(st, invalid_problem, num_iters=3)
        assert not bool(inv_res.valid_mask.any())
        torch.testing.assert_close(planner.nominal_params, saved_params)
        torch.testing.assert_close(planner.nominal_aux_params["scale"], saved_aux)


def test_sampling_mpc_bounds_resolution_shift_and_elite_fallback_metrics() -> None:
    """Per-joint 1-D bounds, expanded bounds + shift, and elite_fallback metrics/validity."""
    n_ctrl, n_samp, horizon, dof = 2, 4, 3, 2
    total = n_ctrl * n_samp
    session = _LinearPointMassSession(num_envs=total, dt=0.1, require_no_grad=True)
    base_state = _MockState(
        physical={"pos": torch.zeros((n_ctrl, 2)), "vel": torch.zeros((n_ctrl, 2))}
    )
    batched_state = broadcast_functional_state(session, base_state, n_samp)

    # Case A: Per-joint 1-D limit (2,) matching n_ctrl=2 must broadcast over trailing DOF,
    # NOT expand along batch axis; mixed scalar/tensor aux_bounds also work.
    problem_a = MPCProblem(
        decode_controls=lambda u: (u, None),
        evaluate_rollout=lambda r, _d, aux: (
            (r.final_state.physical["pos"] - 0.1).square().sum(dim=-1)
            + (aux["s"] - 0.4).square(),
            {"pos_x": r.final_state.physical["pos"][:, 0]},
        ),
        param_low=torch.tensor([-0.5, -1.0]),
        param_high=torch.tensor([0.5, 1.0]),
        aux_bounds={"s": (0.0, torch.tensor([0.5, 1.0]))},
        horizon_steps=horizon,
    )
    planner_a = SamplingMPCPlanner(
        session,
        SamplingMPCCfg(
            algorithm="dial",
            update_rule="weighted",
            num_samples=n_samp,
            num_diffuse_steps=2,
            noise_std=0.3,
            elite_fallback=True,
            seed=11,
        ),
    )
    planner_a.reset(
        torch.zeros((n_ctrl, horizon, dof)),
        aux_params={"s": torch.tensor([0.2, 0.2])},
    )
    res_a0 = planner_a.plan(batched_state, problem_a)
    assert bool(res_a0.valid_mask.all())
    assert (res_a0.params[..., 0].abs() <= 0.5 + 1e-6).all()
    assert (res_a0.params[..., 1].abs() <= 1.0 + 1e-6).all()

    # Case B: Expanded (total, 1, dof) bounds must resolve to per-env bounds before shift().
    exp_low = torch.full((total, 1, dof), -0.4)
    exp_high = torch.full((total, 1, dof), 0.4)
    problem_b = MPCProblem(
        decode_controls=lambda u: (u, None),
        evaluate_rollout=lambda r, _d, _a: (
            r.final_state.physical["pos"].square().sum(dim=-1),
            {"pos_x": r.final_state.physical["pos"][:, 0]},
        ),
        param_low=exp_low,
        param_high=exp_high,
        horizon_steps=horizon,
    )
    planner_b = SamplingMPCPlanner(
        session,
        SamplingMPCCfg(
            algorithm="mppi",
            update_rule="weighted",
            num_samples=n_samp,
            num_diffuse_steps=1,
            noise_std=0.2,
            seed=3,
        ),
    )
    planner_b.reset(torch.zeros((n_ctrl, horizon, dof)))
    planner_b.plan(batched_state, problem_b, shift_fn=lambda x: x)
    res_b1 = planner_b.plan(batched_state, problem_b, shift_fn=lambda x: x)
    assert bool(res_b1.valid_mask.all())
    assert (res_b1.params.abs() <= 0.4 + 1e-6).all()

    # Case C: With elite_fallback=True, when the weighted mean beats the elite, returned
    # metrics must come from the weighted mean rollout (not stale elite metrics).
    def _eval_mean_beats_elite(
        rollout: DifferentiableRollout,
        _dec: None,
        _aux: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Recover mean control magnitude from pos_x; minimum is at action_x == 0.0.
        pos_x = rollout.final_state.physical["pos"][:, 0]
        return pos_x.square(), {"pos_x": pos_x}

    problem_c = MPCProblem(
        decode_controls=lambda u: (u, None),
        evaluate_rollout=_eval_mean_beats_elite,
        horizon_steps=horizon,
    )
    planner_c = SamplingMPCPlanner(
        session,
        SamplingMPCCfg(
            algorithm="mppi",
            update_rule="weighted",
            num_samples=n_samp,
            num_diffuse_steps=1,
            temperature=0.5,
            noise_std=1.0,
            keep_nominal_candidate=False,
            elite_fallback=True,
            seed=19,
        ),
    )
    planner_c.reset(torch.zeros((n_ctrl, horizon, dof)))
    res_c = planner_c.plan(batched_state, problem_c)
    assert bool(res_c.valid_mask.all())
    assert res_c.planned_controls is not None
    # Verify returned metric matches the exact rollout of res_c.planned_controls.
    expected_rollout = _LinearPointMassSession(num_envs=n_ctrl, dt=0.1).rollout(
        base_state, res_c.planned_controls, horizon_steps=horizon
    )
    torch.testing.assert_close(
        res_c.metrics["pos_x"],
        expected_rollout.final_state.physical["pos"][:, 0],
        rtol=1e-5,
        atol=1e-5,
    )

    # Case D: When keep_nominal_candidate=False and all sampled rollouts fail on round 0,
    # if the elite_fallback verification rollout of the mean succeeds, valid_mask must be
    # True and action/metrics must be finite (not NaN).
    eval_calls = {"n": 0}

    def _eval_samples_fail_mean_ok(
        rollout: DifferentiableRollout,
        _dec: None,
        _aux: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        eval_calls["n"] += 1
        pos_x = rollout.final_state.physical["pos"][:, 0]
        if eval_calls["n"] == 1:
            return torch.full_like(pos_x, float("nan")), {"pos_x": pos_x}
        return pos_x.square(), {"pos_x": pos_x}

    planner_d = SamplingMPCPlanner(
        session,
        SamplingMPCCfg(
            algorithm="mppi",
            update_rule="weighted",
            num_samples=n_samp,
            num_diffuse_steps=1,
            keep_nominal_candidate=False,
            elite_fallback=True,
            seed=5,
        ),
    )
    planner_d.reset(torch.zeros((n_ctrl, horizon, dof)))
    res_d = planner_d.plan(
        batched_state,
        MPCProblem(
            decode_controls=lambda u: (u, None),
            evaluate_rollout=_eval_samples_fail_mean_ok,
            horizon_steps=horizon,
        ),
    )
    assert bool(res_d.valid_mask.all())
    assert res_d.action is not None and torch.isfinite(res_d.action).all()
    assert torch.isfinite(res_d.best_cost).all()
    assert torch.isfinite(res_d.metrics["pos_x"]).all()


@pytest.mark.gpu
def test_gpu_dexuni_mpc_ball_throw_recovers_from_mid_launch_impulse() -> None:
    """Real CUDA DexUni closed-loop GradientMPC + DIAL-MPC recover from impulse."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for DexUni GPU MPC integration test.")

    from embodichain.lab.differentiation import DifferentiationCfg
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import (
        MassPropertiesCfg,
        NewtonPhysicsCfg,
        RenderCfg,
        RigidBodyPhysicsCfg,
        RigidObjectCfg,
    )
    from embodichain.lab.sim.diff import DifferentiableDynamicsSession
    from embodichain.lab.sim.shapes import SphereCfg

    dt = 0.02
    g = 9.81
    mass = 0.62
    push_steps = 10
    num_knots = 5
    target_local_xyz = (2.2, 0.3, 3.05)
    disturb_step = 3
    disturb_dv = torch.tensor([[0.0, 0.50, -0.35]], device="cuda:0")

    def _make_sim_cfg(num_envs: int, *, requires_grad: bool) -> SimulationManagerCfg:
        solver_cfg: dict[str, Any] = {
            "solver_type": "dexuni",
            "joint_mode": "dynamic",
            "request_body_acceleration": False,
        }
        if requires_grad:
            solver_cfg["adjoint"] = {
                "enabled": True,
                "precision": "fp32",
                "refinement_steps": 0,
                "check_residual": False,
            }
        return SimulationManagerCfg(
            headless=True,
            device="cuda:0",
            num_envs=num_envs,
            arena_space=6.0,
            enable_ground_plane=False,
            physics_cfg=NewtonPhysicsCfg(
                device="cuda:0",
                physics_dt=dt,
                num_substeps=4,
                requires_grad=requires_grad,
                use_cuda_graph=False,
                sync_to_renderer=False,
                collision_cfg=None,
                solver_cfg=solver_cfg,
            ),
        )

    def _add_ball(sim: SimulationManager) -> Any:
        return sim.add_rigid_object(
            RigidObjectCfg(
                uid="ball",
                body_type="dynamic",
                init_pos=(0.0, 0.0, 1.40),
                shape=SphereCfg(radius=0.1213),
                attrs=RigidBodyPhysicsCfg(mass_props=MassPropertiesCfg(mass=mass)),
            )
        )

    def _run_closed_loop(mode: str) -> float:
        n_samp = 1 if mode == "gradient" else 24
        executed_forces = torch.zeros((1, push_steps, 3), dtype=torch.float32)
        with SimulationManager(_make_sim_cfg(n_samp, requires_grad=True)) as plan_sim:
            _add_ball(plan_sim)
            plan_sim.prepare()

            session = DifferentiableDynamicsSession(
                plan_sim, DifferentiationCfg(mode="dynamics"), intervals=1
            )
            view = session.dynamics_view
            dev = view.device
            qball, dball, _ = view.free_joint_addresses("ball")
            plan_init = session.initial_state()
            plan_origins = view.qpos(plan_init)[:, qball : qball + 3].detach().clone()
            plan_origins[:, 2] = 0.0
            start_local = (
                view.qpos(plan_init)[0:1, qball : qball + 3].detach()
                - plan_origins[0:1]
            )

            target_t = torch.tensor([target_local_xyz], dtype=torch.float32, device=dev)
            target_exp = target_t.expand(n_samp, -1)
            e_z = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=dev)
            zero_trq_plan = torch.zeros((n_samp, 3), dtype=torch.float32, device=dev)
            low = torch.tensor([[[-60.0, -60.0, -20.0]]], device=dev)
            high = torch.tensor([[[60.0, 60.0, 80.0]]], device=dev)

            spline = BSplineTrajectoryParam(
                BSplineTrajectorySpec(
                    num_steps=push_steps,
                    num_knots=num_knots,
                    start_repeat=1,
                    end_repeat=2,
                ),
                device=dev,
            )
            init_tf = torch.tensor([0.72], dtype=torch.float32, device=dev)
            req_vel = (
                target_t - start_local + 0.5 * g * (init_tf.unsqueeze(-1) ** 2) * e_z
            ) / init_tf.unsqueeze(-1)
            warm_f = mass * (req_vel / (push_steps * dt) + g * e_z)
            init_knots = warm_f.unsqueeze(1).repeat(1, num_knots, 1)

            if mode == "gradient":
                planner: GradientMPCPlanner | SamplingMPCPlanner = GradientMPCPlanner(
                    session,
                    GradientMPCCfg(
                        num_iters=14,
                        warm_start_iters=35,
                        lr=0.95,
                        aux_lr_scale=0.15,
                        guard=BatchedOptGuardCfg(max_grad_norm=30.0, aux_grad_clip=1.0),
                    ),
                )
            else:
                planner = SamplingMPCPlanner(
                    session,
                    SamplingMPCCfg(
                        algorithm="dial",
                        update_rule="weighted",
                        num_samples=n_samp,
                        num_diffuse_steps=5,
                        warm_start_diffuse_steps=10,
                        temperature=0.2,
                        noise_std=8.0,
                        traj_anneal=0.65,
                        horizon_anneal=0.9,
                        aux_noise_std=0.06,
                        elite_fallback=True,
                        seed=42,
                    ),
                )
            planner.reset(init_knots, aux_params={"log_tf": torch.log(init_tf)})

            # Maintain detached physical plant state (local coords) advanced via no_grad DexUni.
            plant_state = plan_init
            for t in range(push_steps):
                rem = push_steps - t
                p_live = (
                    view.qpos(plant_state)[0:1, qball : qball + 3].detach()
                    - plan_origins[0:1]
                )
                v_live = view.body_velocities(plant_state, "ball")[0][0:1].detach()
                mj_local = view.empty_mujoco_state(batch_size=1, use_qpos0=True)
                mj_local[:, qball : qball + 3] = p_live
                mj_local[:, view.nq + dball : view.nq + dball + 3] = v_live
                plan_state = state_from_mujoco_repeated(
                    session,
                    mj_local,
                    n_samp,
                    free_pos_indices=(qball,),
                    origin_offsets=plan_origins,
                )

                def _decode(
                    knots: torch.Tensor, *, _t: int = t, _rem: int = rem
                ) -> tuple[list[dict[str, torch.Tensor]], torch.Tensor]:
                    forces, _ = spline.evaluate(
                        knots, low=low, high=high, start_step=_t, horizon_steps=_rem
                    )
                    seq = [
                        {
                            "wrench": view.body_wrench_tensor(
                                "ball",
                                torch.cat([forces[:, k, :], zero_trq_plan], dim=-1),
                            )
                        }
                        for k in range(_rem)
                    ]
                    return seq, forces

                def _evaluate(
                    rollout: DifferentiableRollout,
                    forces: torch.Tensor,
                    aux_vars: dict[str, torch.Tensor],
                ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                    st = rollout.final_state
                    bp = view.qpos(st)[:, qball : qball + 3] - plan_origins
                    bv, _ = view.body_velocities(st, "ball")
                    tf = torch.exp(aux_vars["log_tf"]).clamp(0.40, 1.35)
                    p_hit = (
                        bp
                        + bv * tf.unsqueeze(-1)
                        - 0.5 * g * (tf.unsqueeze(-1) ** 2) * e_z
                    )
                    err_sq = ((p_hit - target_exp) ** 2).sum(dim=-1)
                    vz_hit = bv[:, 2] - g * tf
                    vxy = torch.sqrt((bv[:, :2] ** 2).sum(dim=-1) + 1e-6)
                    entry_pen = (
                        torch.relu(
                            vz_hit + math.tan(math.radians(46.0)) * vxy.clamp(min=1.0)
                        )
                        ** 2
                    )
                    loss = (
                        40.0 * err_sq
                        + 4.0 * entry_pen
                        + 1e-4 * forces.square().mean(dim=(1, 2))
                    )
                    return loss, {}

                prob = MPCProblem(
                    decode_controls=_decode,
                    evaluate_rollout=_evaluate,
                    param_low=low,
                    param_high=high,
                    aux_bounds={"log_tf": (math.log(0.40), math.log(1.35))},
                    horizon_steps=rem,
                    extract_control_tensor=lambda _c, f: f,
                )
                step_res = planner.plan(plan_state, prob, horizon_steps=rem)
                assert step_res.action is not None
                cmd_f = step_res.action
                executed_forces[:, t, :] = cmd_f.detach().cpu()
                applied_f = cmd_f + (
                    mass * disturb_dv / dt if t == disturb_step else 0.0
                )
                with torch.no_grad():
                    plant_state, _ = session.advance(
                        plan_state,
                        {
                            "wrench": view.body_wrench_tensor(
                                "ball",
                                torch.cat(
                                    [applied_f.expand(n_samp, -1), zero_trq_plan],
                                    dim=-1,
                                ),
                            )
                        },
                    )

        # Verify in a completely independent non-differentiable DexUni sim over full flight.
        with SimulationManager(_make_sim_cfg(1, requires_grad=False)) as live_sim:
            live_ball = _add_ball(live_sim)
            live_sim.prepare()
            dev = torch.device(live_sim.device)
            forces_gpu = executed_forces.to(dev)
            zero_trq_live = torch.zeros((1, 3), dtype=torch.float32, device=dev)
            live_origin = live_ball.get_local_pose()[:, :3].detach().to(dev)
            live_origin[:, 2] = 0.0
            for t in range(push_steps):
                cmd_f = forces_gpu[:, t, :]
                if t == disturb_step:
                    cmd_f = cmd_f + mass * disturb_dv.to(dev) / dt
                live_ball.add_force_torque(force=cmd_f, torque=zero_trq_live)
                live_sim.update(step=1, render_final_step=False)

            prev_p = (
                (live_ball.get_local_pose()[:, :3].detach().to(dev) - live_origin)[0]
                .cpu()
                .numpy()
            )
            for _ in range(70):
                live_sim.update(step=1, render_final_step=False)
                cur_p = (
                    (live_ball.get_local_pose()[:, :3].detach().to(dev) - live_origin)[
                        0
                    ]
                    .cpu()
                    .numpy()
                )
                if (
                    prev_p[2] >= target_local_xyz[2] >= cur_p[2]
                    and prev_p[2] > cur_p[2]
                ):
                    alpha = (prev_p[2] - target_local_xyz[2]) / (prev_p[2] - cur_p[2])
                    cross = (1.0 - alpha) * prev_p + alpha * cur_p
                    dx = float(cross[0] - target_local_xyz[0])
                    dy = float(cross[1] - target_local_xyz[1])
                    return math.hypot(dx, dy)
                prev_p = cur_p
            return float("inf")

    dr_grad = _run_closed_loop("gradient")
    dr_dial = _run_closed_loop("dial")
    assert (
        dr_grad < 0.05
    ), f"GradientMPC disturbed crossing error too high: {dr_grad:.3f} m"
    assert (
        dr_dial < 0.10
    ), f"DIAL-MPC disturbed crossing error too high: {dr_dial:.3f} m"
