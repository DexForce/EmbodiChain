# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for pure-PyTorch differentiable B-spline trajectory utilities."""

from __future__ import annotations

import pytest
import torch

from embodichain.compute.trajectory import (
    BSplineTrajectoryParam,
    BSplineTrajectorySpec,
    DirectTrajectoryParam,
    TrajectoryParamProtocol,
    bspline_knot_shift_matrix,
    cubic_bspline_basis,
    eval_cubic_bspline,
    knot_hold_penalty,
    knot_smoothness_penalty,
    shift_bspline_knots,
    trajectory_velocity_penalty,
)

HORIZON_STEPS = 22
NUM_KNOTS = 8
BATCH_SIZE = 3
DOF_DIM = 5


def test_cubic_bspline_basis_partition_of_unity_and_endpoint_clamping() -> None:
    basis = cubic_bspline_basis(
        HORIZON_STEPS, NUM_KNOTS, start_repeat=2, end_repeat=2, dtype=torch.float64
    )
    assert basis.shape == (HORIZON_STEPS, NUM_KNOTS + 4)
    torch.testing.assert_close(
        basis.sum(dim=-1),
        torch.ones(HORIZON_STEPS, dtype=torch.float64),
        rtol=1e-12,
        atol=1e-12,
    )

    # Start and end clamped spline must interpolate knot 0 and knot K-1 exactly.
    knots = torch.linspace(-1.0, 2.5, NUM_KNOTS, dtype=torch.float64).view(
        1, NUM_KNOTS, 1
    )
    traj = eval_cubic_bspline(knots, basis, start_repeat=2, end_repeat=2)
    assert traj.shape == (1, HORIZON_STEPS, 1)
    torch.testing.assert_close(traj[0, 0, 0], knots[0, 0, 0], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(traj[0, -1, 0], knots[0, -1, 0], rtol=1e-12, atol=1e-12)

    # With constant trailing knots and end_repeat=2, terminal velocity approaches zero.
    fine_basis = cubic_bspline_basis(
        201, NUM_KNOTS, start_repeat=0, end_repeat=2, dtype=torch.float64
    )
    fine_traj = eval_cubic_bspline(knots, fine_basis, start_repeat=0, end_repeat=2)
    torch.testing.assert_close(
        fine_traj[0, -1, 0], knots[0, -1, 0], rtol=1e-12, atol=1e-12
    )
    end_slope = abs(float((fine_traj[0, -1, 0] - fine_traj[0, -2, 0]) * 200.0))
    assert end_slope < 1e-2


def test_bspline_param_pins_start_indices_clamps_bounds_and_gradcheck() -> None:
    spec = BSplineTrajectorySpec(
        num_steps=10,
        num_knots=5,
        end_repeat=2,
        pin_start_indices=(0, 2),
    )
    param = BSplineTrajectoryParam(spec, dtype=torch.float64)
    assert isinstance(param, TrajectoryParamProtocol)

    knots = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
    start_values = torch.tensor(
        [[0.25, -0.5, 0.75, 0.1], [-0.2, 0.4, 0.6, -0.3]], dtype=torch.float64
    )
    low = torch.full((1, 1, 4), -0.8, dtype=torch.float64)
    high = torch.full((1, 1, 4), 0.8, dtype=torch.float64)

    traj, eff = param.evaluate(knots, start_values=start_values, low=low, high=high)
    assert traj.shape == (2, 10, 4)
    assert eff.shape == (2, 5, 4)
    # Pinned DOFs (0, 2) at knot 0 must match start_values exactly.
    torch.testing.assert_close(eff[:, 0, 0], start_values[:, 0])
    torch.testing.assert_close(eff[:, 0, 2], start_values[:, 2])
    # Unpinned DOFs must stay within [low, high].
    assert (eff >= low - 1e-12).all() and (eff <= high + 1e-12).all()

    # Autograd must flow cleanly through unpinned knots and stay zero on pinned knot-0 DOFs.
    interior = torch.linspace(-0.3, 0.3, 2 * 5 * 4, dtype=torch.float64).reshape(
        2, 5, 4
    )
    interior.requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda k: param.evaluate(k, start_values=start_values, low=low, high=high)[0],
        (interior,),
        eps=1e-6,
        atol=1e-5,
    )
    loss = param.evaluate(interior, start_values=start_values)[0].square().sum()
    (grad,) = torch.autograd.grad(loss, interior)
    assert torch.all(grad[:, 0, [0, 2]] == 0.0)
    assert torch.all(grad[:, 0, [1, 3]].abs() > 0.0)
    assert torch.all(grad[:, 1:, :].abs() > 0.0)


def test_direct_trajectory_param_pins_and_clamps() -> None:
    param = DirectTrajectoryParam(pin_start_indices=(1,))
    assert isinstance(param, TrajectoryParamProtocol)
    controls = torch.tensor(
        [[[2.0, 2.0], [-2.0, 0.5], [0.2, -0.3]]], dtype=torch.float32
    )
    start_val = torch.tensor([[0.0, 0.1]], dtype=torch.float32)
    low = torch.tensor([[[-1.0, -1.0]]], dtype=torch.float32)
    high = torch.tensor([[[1.0, 1.0]]], dtype=torch.float32)

    traj, eff = param.evaluate(controls, start_values=start_val, low=low, high=high)
    torch.testing.assert_close(traj, eff)
    expected = torch.tensor(
        [[[1.0, 0.1], [-1.0, 0.5], [0.2, -0.3]]], dtype=torch.float32
    )
    torch.testing.assert_close(traj, expected)


def test_spline_penalties_match_closed_form_values() -> None:
    # Constant sequence must have identically zero penalties.
    const_k = torch.ones((BATCH_SIZE, NUM_KNOTS, DOF_DIM), dtype=torch.float64) * 0.4
    torch.testing.assert_close(
        knot_smoothness_penalty(const_k), torch.zeros(BATCH_SIZE, dtype=torch.float64)
    )
    torch.testing.assert_close(
        knot_hold_penalty(const_k, tail_knots=3),
        torch.zeros(BATCH_SIZE, dtype=torch.float64),
    )
    torch.testing.assert_close(
        trajectory_velocity_penalty(const_k, dt=0.02),
        torch.zeros(BATCH_SIZE, dtype=torch.float64),
    )

    # Quadratic ramp x_k = k^2 has constant second difference d2 = 2 across all interior knots.
    k_idx = torch.arange(5, dtype=torch.float64).view(1, 5, 1)
    quad = torch.cat([k_idx**2, 2.0 * (k_idx**2)], dim=-1)  # (1, 5, 2)
    weights = torch.tensor([1.0, 0.5], dtype=torch.float64)
    # 3 interior diffs: d2[:, :, 0] = 2 (sq=4), d2[:, :, 1] = 4 (sq=16, weighted=8) -> sum = 3*(4+8) = 36
    expected_smooth = torch.tensor([36.0], dtype=torch.float64)
    torch.testing.assert_close(
        knot_smoothness_penalty(quad, weights=weights), expected_smooth
    )

    # Tail 3 knots: [4, 9, 16] -> diffs [5, 7], sq sum = 25+49 = 74; ch1 doubled -> sq sum = 296, *0.5 = 148; mean over 2 DOFs = 111
    expected_hold = torch.tensor([111.0], dtype=torch.float64)
    torch.testing.assert_close(
        knot_hold_penalty(quad, tail_knots=3, weights=weights), expected_hold
    )

    # Constant velocity trajectory x_t = [t*dt, 2*t*dt] -> vel = [1, 2], weighted sq sum = 1 + 0.5*4 = 3
    dt = 0.05
    t_idx = torch.arange(6, dtype=torch.float64).view(1, 6, 1) * dt
    lin_traj = torch.cat([t_idx, 2.0 * t_idx], dim=-1)
    expected_vel = torch.tensor([3.0], dtype=torch.float64)
    torch.testing.assert_close(
        trajectory_velocity_penalty(lin_traj, dt=dt, weights=weights), expected_vel
    )


def test_spline_validation_contracts() -> None:
    with pytest.raises(ValueError, match="num_steps"):
        cubic_bspline_basis(0, 4)
    with pytest.raises(ValueError, match="num_knots"):
        cubic_bspline_basis(10, 1)
    with pytest.raises(ValueError, match="start_values"):
        param = BSplineTrajectoryParam(
            BSplineTrajectorySpec(num_steps=8, num_knots=4, pin_start_indices=(0,))
        )
        param.evaluate(torch.zeros((2, 4, 3)))
    with pytest.raises(ValueError, match="K >= 3"):
        knot_smoothness_penalty(torch.zeros((1, 2, 3)))
    with pytest.raises(ValueError, match="dt must be positive"):
        trajectory_velocity_penalty(torch.zeros((1, 4, 2)), dt=0.0)


def test_bspline_shift_preserves_constants_and_shifts_smooth_trajectories() -> None:
    spec = BSplineTrajectorySpec(
        num_steps=16,
        num_knots=6,
        start_repeat=1,
        end_repeat=2,
    )
    param = BSplineTrajectoryParam(spec, dtype=torch.float64)

    # Constant knots must be preserved identically under both repeat and linear padding.
    const_knots = torch.full((2, 6, 3), 1.75, dtype=torch.float64)
    for pad_mode in ("repeat", "linear"):
        shifted = param.shift(const_knots, shift_steps=2, pad_mode=pad_mode)
        torch.testing.assert_close(shifted, const_knots, rtol=1e-11, atol=1e-11)

    # Unclamped linear ramp shifts exactly under pad_mode="linear".
    lin_param = BSplineTrajectoryParam(
        BSplineTrajectorySpec(num_steps=16, num_knots=6, start_repeat=0, end_repeat=0),
        dtype=torch.float64,
    )
    t_knots = torch.linspace(0.0, 1.0, 6, dtype=torch.float64).view(1, 6, 1)
    lin_orig, _ = lin_param.evaluate(t_knots)
    lin_shifted_k = lin_param.shift(t_knots, shift_steps=2, pad_mode="linear")
    lin_shifted, _ = lin_param.evaluate(lin_shifted_k)
    torch.testing.assert_close(
        lin_shifted[:, :-2, :], lin_orig[:, 2:, :], rtol=2e-2, atol=1e-2
    )

    # Clamped smooth quadratic trajectory projected via shift beats unshifted knots in L2.
    knots = torch.cat([t_knots, 0.5 * (t_knots**2) - 0.2 * t_knots], dim=-1)
    orig_traj, _ = param.evaluate(knots)
    shifted_knots = param.shift(knots, shift_steps=2, pad_mode="repeat")
    shifted_traj, _ = param.evaluate(shifted_knots)
    target_shifted = torch.cat(
        [orig_traj[:, 2:, :], orig_traj[:, -1:, :].expand(-1, 2, -1)], dim=1
    )
    shifted_err = (shifted_traj - target_shifted).abs().max()
    unshifted_err = (orig_traj - target_shifted).abs().max()
    assert float(shifted_err) < 0.06
    assert float(shifted_err) < 0.4 * float(unshifted_err)
    # Repeat tail padding holds the terminal value smoothly.
    torch.testing.assert_close(
        shifted_traj[:, -1, :], orig_traj[:, -1, :], rtol=2e-2, atol=2e-2
    )

    # Functional shift helper matches cached method and preserves gradients.
    k_grad = knots.clone().requires_grad_(True)
    fn_shifted = shift_bspline_knots(
        k_grad,
        shift_steps=2,
        num_steps=16,
        start_repeat=1,
        end_repeat=2,
        pad_mode="repeat",
    )
    torch.testing.assert_close(fn_shifted, shifted_knots, rtol=1e-12, atol=1e-12)
    fn_shifted.square().sum().backward()
    assert k_grad.grad is not None and torch.isfinite(k_grad.grad).all()

    # shift_steps == 0 returns identity matrix.
    eye = bspline_knot_shift_matrix(16, 6, shift_steps=0, dtype=torch.float64)
    torch.testing.assert_close(eye, torch.eye(6, dtype=torch.float64))


def test_bspline_evaluate_slice_and_continuous_evaluate_at() -> None:
    spec = BSplineTrajectorySpec(
        num_steps=11,
        num_knots=5,
        start_repeat=2,
        end_repeat=2,
        pin_start_indices=(0,),
    )
    param = BSplineTrajectoryParam(spec, dtype=torch.float64)
    knots = torch.linspace(-0.5, 1.2, 2 * 5 * 3, dtype=torch.float64).reshape(2, 5, 3)
    start_val = torch.tensor([[0.1, 0.2, 0.3], [-0.4, 0.0, 0.5]], dtype=torch.float64)

    full_traj, _ = param.evaluate(knots, start_values=start_val)
    suffix_traj, _ = param.evaluate(
        knots, start_values=start_val, start_step=4, horizon_steps=5
    )
    assert suffix_traj.shape == (2, 5, 3)
    torch.testing.assert_close(suffix_traj, full_traj[:, 4:9, :])

    # Continuous evaluation at grid fractions i / (T - 1) must match discrete grid identically.
    grid_t = torch.linspace(0.0, 1.0, 11, dtype=torch.float64)
    cont_traj, _ = param.evaluate_at(knots, grid_t, start_values=start_val)
    torch.testing.assert_close(cont_traj, full_traj, rtol=1e-12, atol=1e-12)

    # Scalar query + clamp_time=True safely clamps out-of-range times to endpoints.
    val_end, _ = param.evaluate_at(knots, 1.5, start_values=start_val, clamp_time=True)
    assert val_end.shape == (2, 3)
    torch.testing.assert_close(val_end, full_traj[:, -1, :], rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="clamp_time=False"):
        param.evaluate_at(knots, 1.2, start_values=start_val, clamp_time=False)


def test_direct_trajectory_param_shift_and_slice() -> None:
    param = DirectTrajectoryParam()
    seq = torch.tensor([[[0.0], [1.0], [2.0], [3.0]]], dtype=torch.float64)
    sub, _ = param.evaluate(seq, start_step=1, horizon_steps=2)
    torch.testing.assert_close(sub, torch.tensor([[[1.0], [2.0]]], dtype=torch.float64))

    rep = param.shift(seq, shift_steps=1, pad_mode="repeat")
    torch.testing.assert_close(
        rep, torch.tensor([[[1.0], [2.0], [3.0], [3.0]]], dtype=torch.float64)
    )
    lin = param.shift(seq, shift_steps=2, pad_mode="linear")
    torch.testing.assert_close(
        lin, torch.tensor([[[2.0], [3.0], [4.0], [5.0]]], dtype=torch.float64)
    )


def test_clamp_bounds_preserves_higher_precision_tensor_limits_and_mixed_bounds() -> (
    None
):
    high = torch.tensor([1.0006], dtype=torch.float32)
    low = torch.tensor([-1.0006], dtype=torch.float32)

    direct = DirectTrajectoryParam()
    controls = torch.tensor([[[-2.0], [2.0]]], dtype=torch.float16)
    traj_hi, eff_hi = direct.evaluate(controls, low=0.0, high=high)
    assert traj_hi.dtype == torch.float32
    assert eff_hi.dtype == torch.float32
    assert bool((traj_hi <= high).all())
    assert bool((traj_hi >= 0.0).all())
    torch.testing.assert_close(
        traj_hi,
        torch.tensor([[[0.0], [1.0006]]], dtype=torch.float32),
        rtol=0.0,
        atol=0.0,
    )

    traj_lo, _ = direct.evaluate(controls, low=low, high=0.0)
    assert traj_lo.dtype == torch.float32
    assert bool((traj_lo >= low).all())
    assert bool((traj_lo <= 0.0).all())

    bspline = BSplineTrajectoryParam(
        BSplineTrajectorySpec(num_steps=5, num_knots=3, start_repeat=2, end_repeat=2)
    )
    knots = torch.full((1, 3, 1), 2.0, dtype=torch.float16)
    b_traj, b_eff = bspline.evaluate(knots, low=-1.0, high=high)
    assert b_eff.dtype == torch.float32
    assert bool((b_eff <= high).all())
    assert bool((b_traj <= high + 1e-6).all())
    val_at, _ = bspline.evaluate_at(knots, 0.5, low=-1.0, high=high)
    assert val_at.dtype == torch.float32
    assert bool((val_at <= high + 1e-6).all())
