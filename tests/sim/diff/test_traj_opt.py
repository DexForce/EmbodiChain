# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for DifferentiableTrajectoryOptimizer, guardrails, and parity checks."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodichain.compute.trajectory import (
    BSplineTrajectoryParam,
    BSplineTrajectorySpec,
)
from embodichain.lab.sim.diff import (
    BatchedOptGuardCfg,
    DifferentiableRollout,
    DifferentiableTrajOptCfg,
    DifferentiableTrajectoryOptimizer,
    ParityReport,
    TrajOptProblem,
    verify_trajectory_parity,
)


class _AnalyticRolloutSession:
    """Pure-PyTorch differentiable linear integrator session for deterministic tests."""

    def __init__(
        self,
        num_envs: int,
        *,
        dt: float = 0.05,
        invalid_rule: dict[tuple[int, int], bool] | None = None,
    ) -> None:
        self.num_envs = num_envs
        self.dt = dt
        self.call_count = 0
        self._invalid_rule = invalid_rule or {}

    def rollout(
        self,
        initial_state,
        controls: torch.Tensor,
        *,
        horizon_steps: int | None = None,
        record_states: bool = False,
        tail_states: int = 1,
    ) -> DifferentiableRollout:
        it = self.call_count
        self.call_count += 1
        x = initial_state.clone()
        states = []
        h = controls.shape[1]
        for step in range(h):
            x = x + self.dt * controls[:, step, :]
            states.append(x)
        valid = torch.ones((self.num_envs,), dtype=torch.bool, device=controls.device)
        for env_idx in range(self.num_envs):
            if self._invalid_rule.get((it, env_idx), False):
                valid[env_idx] = False
        kept = tuple(states) if record_states else tuple(states[-tail_states:])
        return DifferentiableRollout(
            final_state=x, states=kept, valid=valid, signals={}
        )


def test_optimizer_converges_with_bspline_aux_params_and_snapshots() -> None:
    num_envs, horizon, num_knots, dof = 2, 10, 4, 2
    session = _AnalyticRolloutSession(num_envs=num_envs, dt=0.05)
    spline = BSplineTrajectoryParam(
        BSplineTrajectorySpec(num_steps=horizon, num_knots=num_knots, end_repeat=2)
    )
    targets = torch.tensor([[1.0, -0.5], [-0.8, 1.2]], dtype=torch.float32)

    def _decode(knots: torch.Tensor):
        traj, eff = spline.evaluate(knots)
        return traj, eff

    def _evaluate(rollout: DifferentiableRollout, _eff, aux):
        scale = torch.exp(aux["log_scale"]).unsqueeze(-1)
        pred = rollout.final_state * scale
        err = ((pred - targets) ** 2).sum(dim=-1)
        return err, {"dist": torch.sqrt(err + 1e-8)}

    problem = TrajOptProblem(
        initial_state=torch.zeros((num_envs, dof)),
        initial_params=torch.zeros((num_envs, num_knots, dof)),
        decode_controls=_decode,
        evaluate_rollout=_evaluate,
        param_low=torch.full((1, 1, dof), -4.0),
        param_high=torch.full((1, 1, dof), 4.0),
        aux_params={"log_scale": torch.zeros((num_envs,))},
        aux_bounds={"log_scale": (-0.5, 0.5)},
        history_metric_keys=("dist",),
    )
    opt = DifferentiableTrajectoryOptimizer(
        session,  # type: ignore[arg-type]
        DifferentiableTrajOptCfg(
            num_iters=80,
            lr=0.18,
            snapshot_iters=(0, 40, 79),
        ),
    )
    res = opt.optimize(problem)

    assert float(res.best_loss.max().item()) < 1e-4
    assert res.best_controls is not None
    assert res.best_controls.shape == (num_envs, horizon, dof)
    assert res.snapshot_iters == (0, 40, 79)
    assert res.snapshot_controls is not None
    assert res.snapshot_controls.shape == (3, num_envs, horizon, dof)
    assert len(res.history) == 80
    assert "dist" in res.history[0] and "best_dist" in res.history[0]

    archive = res.to_npz_dict()
    assert set(archive) >= {
        "best_params",
        "best_controls",
        "best_loss",
        "snapshot_iters",
        "snapshot_controls",
        "metric_dist",
        "aux_log_scale",
    }


def test_batched_opt_guard_isolates_invalid_nan_and_derailed_env() -> None:
    """Env 0 suffers invalid adjoint, NaN loss, and derailment; env 1 must converge cleanly."""
    num_envs, horizon, dof = 2, 4, 2
    # Env 0 has adjoint_valid=False at iter 5
    session = _AnalyticRolloutSession(
        num_envs=num_envs, dt=0.1, invalid_rule={(5, 0): True}
    )
    targets = torch.tensor([[0.8, 0.0], [0.0, 0.8]], dtype=torch.float32)
    iter_box = {"it": 0}

    def _evaluate(rollout: DifferentiableRollout, _aux_dec, _aux):
        it = iter_box["it"]
        iter_box["it"] += 1
        err = ((rollout.final_state - targets) ** 2).sum(dim=-1)
        dist = torch.sqrt(err + 1e-8)
        # Inject NaN loss on env 0 at iter 8 to verify per-env NaN isolation.
        if it == 8:
            err = torch.stack([err[0] * float("nan"), err[1]])
        # Inject huge metric spike on env 0 at iter 14 to trigger derailment rollback.
        if it == 14:
            dist = torch.stack([torch.tensor(5.0), dist[1]])
        return err, {"dist": dist}

    problem = TrajOptProblem(
        initial_state=torch.zeros((num_envs, dof)),
        initial_params=torch.zeros((num_envs, horizon, dof)),
        decode_controls=lambda p: (p, None),
        evaluate_rollout=_evaluate,
    )
    cfg = DifferentiableTrajOptCfg(
        num_iters=45,
        lr=0.2,
        guard=BatchedOptGuardCfg(
            max_grad_norm=1.0,
            rollback_on_invalid=True,
            rollback_after_iter=12,
            rollback_metric_key="dist",
            rollback_abs_threshold=2.0,
            rollback_delta_threshold=0.5,
        ),
    )
    res = DifferentiableTrajectoryOptimizer(session, cfg).optimize(problem)

    assert torch.isfinite(res.best_params).all()
    assert torch.isfinite(res.best_loss).all()
    # Both environments must converge cleanly despite env 0's faults.
    assert float(res.best_loss[0].item()) < 1e-3
    assert float(res.best_loss[1].item()) < 1e-3
    assert res.history[5]["valid_count"] == 1
    assert res.history[8]["valid_count"] == 1


def test_optimize_multi_seed_preserves_baseline_and_jitter_mask() -> None:
    """Group candidate 0 stays unperturbed; masked channels stay untouched across seeds."""
    num_groups, group_size, num_knots, dof = 2, 3, 4, 3
    num_envs = num_groups * group_size
    session = _AnalyticRolloutSession(num_envs=num_envs, dt=0.1)

    captured_init: list[torch.Tensor] = []

    def _decode(p: torch.Tensor):
        if not captured_init:
            captured_init.append(p.detach().clone())
        return p, None

    # Construct a non-convex bimodal loss where baseline (0) is a poor local stationary point
    # while nonzero perturbed seeds roll down to x = +1.0.
    def _evaluate(rollout: DifferentiableRollout, _dec, _aux):
        x = rollout.final_state[:, 1]
        loss = (x - 1.0).square() * (x + 0.1).square()
        return loss, {"x": x.detach()}

    base_init = torch.zeros((num_envs, num_knots, dof))
    # Only allow jitter on knots >= 1 and dof >= 1 (protect knot 0 & dof 0).
    jitter_mask = torch.zeros((1, num_knots, dof), dtype=torch.bool)
    jitter_mask[:, 1:, 1:] = True

    problem = TrajOptProblem(
        initial_state=torch.zeros((num_envs, dof)),
        initial_params=base_init,
        decode_controls=_decode,
        evaluate_rollout=_evaluate,
    )
    opt = DifferentiableTrajectoryOptimizer(
        session,  # type: ignore[arg-type]
        DifferentiableTrajOptCfg(num_iters=30, lr=0.2),
    )
    selected, winners = opt.optimize_multi_seed(
        problem,
        group_size=group_size,
        jitter_std=0.25,
        jitter_mask=jitter_mask,
        seed=7,
    )

    init_used = captured_init[0]
    # Baseline candidates 0 and 3 remain identically zero.
    torch.testing.assert_close(
        init_used[0::group_size], torch.zeros((2, num_knots, dof))
    )
    # Masked knot 0 and dof 0 stay identically zero across ALL seeds.
    torch.testing.assert_close(init_used[:, 0, :], torch.zeros((num_envs, dof)))
    torch.testing.assert_close(init_used[:, :, 0], torch.zeros((num_envs, num_knots)))
    # Unmasked non-baseline candidates were actually perturbed.
    assert float(init_used[1, 1:, 1:].abs().max().item()) > 0.0
    assert len(winners) == num_groups
    assert selected.best_params.shape == (num_groups, num_knots, dof)


def test_verify_trajectory_parity_with_rotated_world_replay() -> None:
    yaws = np.radians([40.0, -62.0])
    origins = np.array([[-2.0, 1.5, 0.79], [-1.0, -2.0, 0.79]], dtype=np.float64)
    opt_pos = np.array([[0.35, 0.04, 0.92], [0.40, -0.02, 0.88]], dtype=np.float64)
    opt_vel = np.array([[4.2, -0.1, 5.6], [3.8, 0.05, 5.1]], dtype=np.float64)

    # Rotate canonical optimization vectors into world frame by +yaw.
    replay_pos = np.empty_like(opt_pos)
    replay_vel = np.empty_like(opt_vel)
    for i, yaw in enumerate(yaws):
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        replay_pos[i] = origins[i] + rot @ opt_pos[i]
        replay_vel[i] = rot @ opt_vel[i]

    ok_report = verify_trajectory_parity(
        opt_pos,
        opt_vel,
        replay_pos,
        replay_vel,
        yaw_rad=yaws,
        replay_origin=origins,
        pos_tol_m=1e-6,
        vel_tol_m_s=1e-6,
    )
    assert isinstance(ok_report, ParityReport)
    assert ok_report.all_passed
    assert ok_report.max_pos_err_m < 1e-12
    assert ok_report.max_vel_err_m_s < 1e-12

    # Inject a 0.15 m/s velocity discrepancy in env 1 (simulating contact bifurcation).
    replay_vel_bad = replay_vel.copy()
    replay_vel_bad[1, 0] += 0.15
    bad_report = verify_trajectory_parity(
        opt_pos,
        opt_vel,
        replay_pos,
        replay_vel_bad,
        yaw_rad=yaws,
        replay_origin=origins,
        vel_tol_m_s=0.02,
    )
    assert not bad_report.all_passed
    assert bad_report.passed.tolist() == [True, False]
    assert bad_report.vel_err_m_s[1] == pytest.approx(0.15, abs=1e-9)


def test_traj_opt_cfg_validation_contracts() -> None:
    with pytest.raises(ValueError, match="max_grad_norm"):
        BatchedOptGuardCfg(max_grad_norm=0.0)
    with pytest.raises(ValueError, match="rollback_metric_key"):
        BatchedOptGuardCfg(rollback_abs_threshold=2.0)
    with pytest.raises(ValueError, match="num_iters"):
        DifferentiableTrajOptCfg(num_iters=0)
    with pytest.raises(ValueError, match="lr_schedule"):
        DifferentiableTrajOptCfg(lr_schedule="linear")  # type: ignore[arg-type]
    # Mapping coercion for nested guard config.
    cfg = DifferentiableTrajOptCfg(guard={"max_grad_norm": 1.5})  # type: ignore[arg-type]
    assert isinstance(cfg.guard, BatchedOptGuardCfg)
    assert cfg.guard.max_grad_norm == 1.5


@pytest.mark.parametrize("num_envs", [1, 2])
def test_optimizer_supports_rank1_flat_batch_params(num_envs: int) -> None:
    """Rank-1 (B,) initial_params must clip gradients cleanly without IndexError."""
    session = _AnalyticRolloutSession(num_envs=num_envs, dt=0.1)
    targets = torch.linspace(0.5, 1.0, num_envs)

    def _decode(p: torch.Tensor):
        # Expand (B,) scalar gain into (B, H=4, D=1) controls.
        return p.view(num_envs, 1, 1).expand(num_envs, 4, 1), None

    def _evaluate(rollout: DifferentiableRollout, _dec, _aux):
        pred = rollout.final_state[:, 0]
        err = (pred - targets).square()
        return err, {"dist": (pred - targets).abs()}

    problem = TrajOptProblem(
        initial_state=torch.zeros((num_envs, 1)),
        initial_params=torch.zeros((num_envs,)),
        decode_controls=_decode,
        evaluate_rollout=_evaluate,
    )
    res = DifferentiableTrajectoryOptimizer(
        session,  # type: ignore[arg-type]
        DifferentiableTrajOptCfg(num_iters=80, lr=0.2),
    ).optimize(problem)

    assert bool(res.valid_mask.all())
    assert res.best_params.shape == (num_envs,)
    assert float(res.best_loss.max().item()) < 1e-4


def test_guard_evaluates_nan_grad_and_metric_spike_before_updating_best() -> None:
    """NaN-grad or metric-spiked lower-loss iterates must not overwrite best_params/metrics."""
    num_envs, horizon, dof = 2, 2, 1
    targets = torch.tensor([[1.0], [1.0]])

    # --- Case A: lower finite loss with NaN gradient on env 0 at iter 1 ---
    class _FiniteLossNaNGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor) -> torch.Tensor:
            return x * 0.5

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
            return torch.full_like(grad_out, float("nan"))

    session_a = _AnalyticRolloutSession(num_envs=num_envs, dt=0.5)
    seen_params_a: list[torch.Tensor] = []

    def _decode_a(p: torch.Tensor):
        seen_params_a.append(p.detach().clone())
        return p, None

    def _eval_a(rollout: DifferentiableRollout, _dec, _aux):
        it = len(seen_params_a) - 1
        err = ((rollout.final_state - targets) ** 2).sum(dim=-1)
        if it == 1:
            # Finite lower loss on env 0 whose backward produces NaN gradient.
            bad_loss_0 = _FiniteLossNaNGrad.apply(err[0])
            assert bad_loss_0 is not None
            err = torch.stack([bad_loss_0, err[1]])
        return err, {"dist": torch.sqrt(err.detach().clamp(min=0.0) + 1e-8)}

    res_a = DifferentiableTrajectoryOptimizer(
        session_a,  # type: ignore[arg-type]
        DifferentiableTrajOptCfg(
            num_iters=60,
            lr=0.12,
            guard=BatchedOptGuardCfg(rollback_on_invalid=True),
        ),
    ).optimize(
        TrajOptProblem(
            initial_state=torch.zeros((num_envs, dof)),
            initial_params=torch.zeros((num_envs, horizon, dof)),
            decode_controls=_decode_a,
            evaluate_rollout=_eval_a,
        )
    )
    # Iter 1 must be counted invalid for env 0 and roll env 0 back to iter 0's best (0.0).
    assert res_a.history[1]["valid_count"] == 1
    torch.testing.assert_close(seen_params_a[2][0], seen_params_a[0][0])
    assert bool(res_a.valid_mask.all())
    assert float(res_a.best_loss.max().item()) < 1e-3

    # --- Case B: lower loss with monitored metric spike from ~0 to 5.0 at iter 2 ---
    session_b = _AnalyticRolloutSession(num_envs=num_envs, dt=0.5)
    seen_params_b: list[torch.Tensor] = []

    def _decode_b(p: torch.Tensor):
        seen_params_b.append(p.detach().clone())
        return p, None

    def _eval_b(rollout: DifferentiableRollout, _dec, _aux):
        it = len(seen_params_b) - 1
        err = ((rollout.final_state - targets) ** 2).sum(dim=-1)
        dist = torch.sqrt(err.detach() + 1e-8)
        if it == 2:
            # Lower loss than iter 1, but monitored metric spikes to 5.0 -> must trigger rollback!
            dist = torch.stack([torch.tensor(5.0), dist[1]])
        return err, {"dist": dist}

    res_b = DifferentiableTrajectoryOptimizer(
        session_b,  # type: ignore[arg-type]
        DifferentiableTrajOptCfg(
            num_iters=60,
            lr=0.12,
            guard=BatchedOptGuardCfg(
                rollback_on_invalid=True,
                rollback_after_iter=2,
                rollback_metric_key="dist",
                rollback_abs_threshold=2.0,
                rollback_delta_threshold=0.5,
            ),
        ),
    ).optimize(
        TrajOptProblem(
            initial_state=torch.zeros((num_envs, dof)),
            initial_params=torch.zeros((num_envs, horizon, dof)),
            decode_controls=_decode_b,
            evaluate_rollout=_eval_b,
        )
    )
    # Iter 2's spike must NOT replace iter 1's best, so iter 3 receives iter 1's params.
    assert res_b.history[2]["valid_count"] == 1
    torch.testing.assert_close(seen_params_b[3][0], seen_params_b[1][0])
    assert bool(res_b.valid_mask.all())
    assert float(res_b.best_loss.max().item()) < 1e-3
    assert float(res_b.best_metrics["dist"][0].item()) < 0.1


def test_result_valid_mask_and_failed_row_sentinels() -> None:
    """Cover both entirely-invalid batches and permanently-invalid rows alongside valid rows."""
    num_envs, horizon, dof = 2, 3, 2
    targets = torch.tensor([[0.6, -0.3], [-0.4, 0.5]])

    def _make_problem() -> TrajOptProblem:
        return TrajOptProblem(
            initial_state=torch.zeros((num_envs, dof)),
            initial_params=torch.ones((num_envs, horizon, dof)) * 0.2,
            decode_controls=lambda p: (p, None),
            evaluate_rollout=lambda ro, _d, aux: (
                (
                    (ro.final_state * torch.exp(aux["log_s"]).unsqueeze(-1) - targets)
                    ** 2
                ).sum(dim=-1),
                {
                    "opt_pos": ro.final_state.detach(),
                    "flag": torch.ones((num_envs,), dtype=torch.bool),
                },
            ),
            aux_params={"log_s": torch.zeros((num_envs,))},
        )

    # 1. Entirely invalid batch (no row ever succeeds).
    all_invalid_rule = {(it, env): True for it in range(10) for env in range(num_envs)}
    res_all_bad = DifferentiableTrajectoryOptimizer(
        _AnalyticRolloutSession(num_envs=num_envs, dt=0.1, invalid_rule=all_invalid_rule),  # type: ignore[arg-type]
        DifferentiableTrajOptCfg(num_iters=10, lr=0.2),
    ).optimize(_make_problem())

    assert res_all_bad.valid_mask.tolist() == [False, False]
    assert torch.isinf(res_all_bad.best_loss).all()
    assert torch.isnan(res_all_bad.best_params).all()
    assert res_all_bad.best_controls is not None
    assert torch.isnan(res_all_bad.best_controls).all()
    assert torch.isnan(res_all_bad.best_aux_params["log_s"]).all()
    assert "opt_pos" in res_all_bad.best_metrics
    assert torch.isnan(res_all_bad.best_metrics["opt_pos"]).all()
    assert res_all_bad.best_metrics["flag"].tolist() == [False, False]
    npz = res_all_bad.to_npz_dict()
    assert npz["valid_mask"].tolist() == [False, False]

    # 2. Mixed batch: env 0 permanently invalid, env 1 converges cleanly.
    env0_bad_rule = {(it, 0): True for it in range(30)}
    res_mixed = DifferentiableTrajectoryOptimizer(
        _AnalyticRolloutSession(num_envs=num_envs, dt=0.1, invalid_rule=env0_bad_rule),  # type: ignore[arg-type]
        DifferentiableTrajOptCfg(num_iters=30, lr=0.25),
    ).optimize(_make_problem())

    assert res_mixed.valid_mask.tolist() == [False, True]
    assert math.isinf(float(res_mixed.best_loss[0].item()))
    assert torch.isnan(res_mixed.best_params[0]).all()
    assert res_mixed.best_controls is not None
    assert torch.isnan(res_mixed.best_controls[0]).all()
    assert torch.isnan(res_mixed.best_aux_params["log_s"][0]).all()
    assert torch.isnan(res_mixed.best_metrics["opt_pos"][0]).all()
    assert not bool(res_mixed.best_metrics["flag"][0].item())

    # Env 1 must have clean, finite, converged outputs.
    assert float(res_mixed.best_loss[1].item()) < 1e-3
    assert torch.isfinite(res_mixed.best_params[1]).all()
    assert torch.isfinite(res_mixed.best_controls[1]).all()
    assert torch.isfinite(res_mixed.best_metrics["opt_pos"][1]).all()
    assert bool(res_mixed.best_metrics["flag"][1].item())


def test_mixed_scalar_and_tensor_aux_bounds_clamping() -> None:
    """aux_bounds mixing float and tensor endpoints must clamp cleanly per env."""
    num_envs = 2
    session = _AnalyticRolloutSession(num_envs=num_envs, dt=0.1)

    def _evaluate(rollout: DifferentiableRollout, _dec, aux):
        target_s = torch.tensor([3.0, 3.0])
        return (aux["s"] - target_s).square() + rollout.final_state.square().sum(
            dim=-1
        ), {}

    problem = TrajOptProblem(
        initial_state=torch.zeros((num_envs, 1)),
        initial_params=torch.zeros((num_envs, 2, 1)),
        decode_controls=lambda u: (u, None),
        evaluate_rollout=_evaluate,
        aux_params={"s": torch.tensor([-0.5, 0.5])},
        aux_bounds={"s": (0.0, torch.tensor([1.0, 2.0]))},
    )
    res = DifferentiableTrajectoryOptimizer(
        session,  # type: ignore[arg-type]
        DifferentiableTrajOptCfg(num_iters=40, lr=0.2, aux_lr_scale=1.0),
    ).optimize(problem)

    assert bool(res.valid_mask.all())
    assert float(res.best_aux_params["s"][0].item()) <= 1.0 + 1e-5
    assert float(res.best_aux_params["s"][0].item()) >= 0.9
    assert float(res.best_aux_params["s"][1].item()) <= 2.0 + 1e-5
    assert float(res.best_aux_params["s"][1].item()) >= 1.8
