# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Differentiable B-spline and direct trajectory parameterizations.

Provides pure-PyTorch batched trajectory parameterizations and regularization
penalties with zero dependency on ``embodichain.lab`` or native simulation
backends. Suitable for contact-implicit trajectory optimization, retiming, and
differentiable control loops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import torch

__all__ = [
    "BSplineTrajectoryParam",
    "BSplineTrajectorySpec",
    "DirectTrajectoryParam",
    "TrajectoryParamProtocol",
    "bspline_knot_shift_matrix",
    "cubic_bspline_basis",
    "eval_cubic_bspline",
    "knot_hold_penalty",
    "knot_smoothness_penalty",
    "shift_bspline_knots",
    "trajectory_velocity_penalty",
]


@runtime_checkable
class TrajectoryParamProtocol(Protocol):
    """Protocol shared by differentiable batched trajectory parameterizations."""

    def evaluate(
        self,
        params: torch.Tensor,
        *,
        start_values: torch.Tensor | None = None,
        low: torch.Tensor | None = None,
        high: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode batched optimization parameters into a trajectory.

        Args:
            params: Parameter tensor of shape ``(B, K, D)``.
            start_values: Optional reference values for pinned initial DOFs,
                shaped ``(B, D)`` or ``(B, 1, D)``.
            low: Optional lower bound broadcastable to ``params``.
            high: Optional upper bound broadcastable to ``params``.

        Returns:
            Tuple ``(trajectory, effective_params)`` where ``trajectory`` has
            shape ``(B, T, D)`` and ``effective_params`` has shape ``(B, K, D)``.
        """


def _clamp_bounds(
    tensor: torch.Tensor,
    low: torch.Tensor | float | None,
    high: torch.Tensor | float | None,
) -> torch.Tensor:
    out = tensor
    if low is not None:
        low_v = (
            low.to(device=out.device, dtype=out.dtype)
            if isinstance(low, torch.Tensor)
            else low
        )
        out = torch.clamp(out, min=low_v)
    if high is not None:
        high_v = (
            high.to(device=out.device, dtype=out.dtype)
            if isinstance(high, torch.Tensor)
            else high
        )
        out = torch.clamp(out, max=high_v)
    return out


def _pin_knot_zero(
    params: torch.Tensor,
    pin_start_indices: tuple[int, ...],
    start_values: torch.Tensor | None,
) -> torch.Tensor:
    if not pin_start_indices:
        return params
    if start_values is None:
        raise ValueError(
            "start_values must be provided when pin_start_indices is non-empty."
        )
    if start_values.ndim == 2:
        start_k0 = start_values.unsqueeze(1)
    elif start_values.ndim == 3 and start_values.shape[1] == 1:
        start_k0 = start_values
    else:
        raise ValueError(
            "start_values must have shape (B, D) or (B, 1, D), "
            f"got {tuple(start_values.shape)}."
        )
    dof_dim = params.shape[-1]
    if start_k0.shape[0] != params.shape[0] or start_k0.shape[-1] != dof_dim:
        raise ValueError(
            f"start_values shape {tuple(start_values.shape)} is incompatible with "
            f"params shape {tuple(params.shape)}."
        )
    mask = torch.zeros((1, 1, dof_dim), dtype=torch.bool, device=params.device)
    for idx in pin_start_indices:
        if idx < 0 or idx >= dof_dim:
            raise IndexError(
                f"pin_start_indices entry {idx} out of range for DOF dimension {dof_dim}."
            )
        mask[0, 0, idx] = True
    k0 = torch.where(
        mask,
        start_k0.to(device=params.device, dtype=params.dtype),
        params[:, 0:1, :],
    )
    if params.shape[1] == 1:
        return k0
    return torch.cat([k0, params[:, 1:, :]], dim=1)


def _bspline_s_bounds(
    num_knots: int, *, start_repeat: int = 0, end_repeat: int = 0
) -> tuple[float, float, int]:
    m = num_knots + start_repeat + end_repeat
    s_min = float(max(0, start_repeat - 1))
    last_orig = start_repeat + num_knots - 1
    s_max = float(last_orig + min(1, end_repeat))
    return s_min, s_max, m


def _cubic_bspline_basis_at_s(
    s: torch.Tensor,
    num_knots: int,
    *,
    start_repeat: int = 0,
    end_repeat: int = 0,
) -> torch.Tensor:
    _, _, m = _bspline_s_bounds(
        num_knots, start_repeat=start_repeat, end_repeat=end_repeat
    )
    centers = torch.arange(m, device=s.device, dtype=s.dtype)
    u = torch.abs(s.unsqueeze(-1) - centers.unsqueeze(0))
    w = torch.zeros_like(u)
    m1 = u < 1.0
    m2 = (u >= 1.0) & (u < 2.0)
    w[m1] = (2.0 / 3.0) - u[m1] ** 2 + 0.5 * u[m1] ** 3
    w[m2] = ((2.0 - u[m2]) ** 3) / 6.0
    return w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)


def _effective_bspline_basis(
    basis: torch.Tensor,
    num_knots: int,
    *,
    start_repeat: int = 0,
    end_repeat: int = 0,
) -> torch.Tensor:
    """Fold repeated boundary columns of ``basis`` into a ``(T, num_knots)`` matrix."""
    if start_repeat == 0 and end_repeat == 0:
        return basis
    cols: list[torch.Tensor] = [basis[:, : start_repeat + 1].sum(dim=1, keepdim=True)]
    if num_knots > 2:
        cols.append(basis[:, start_repeat + 1 : start_repeat + num_knots - 1])
    cols.append(basis[:, start_repeat + num_knots - 1 :].sum(dim=1, keepdim=True))
    return torch.cat(cols, dim=1)


def cubic_bspline_basis(
    num_steps: int,
    num_knots: int,
    *,
    start_repeat: int = 0,
    end_repeat: int = 0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a row-normalized uniform cubic B-spline basis matrix.

    Repeating the boundary control points clamps endpoint position and velocity:

    - ``end_repeat=2`` appends ``[uk_{K-1}, uk_{K-1}]`` and evaluates up to the
      clamped terminal knot so the trajectory ends exactly at ``uk_{K-1}`` with
      zero first derivative (ideal for clean follow-through holds).
    - ``start_repeat=2`` prepends ``[uk_0, uk_0]`` so the trajectory starts
      exactly at ``uk_0`` with zero initial slope.

    Args:
        num_steps: Number of discrete output samples ``T >= 1``.
        num_knots: Number of optimizable control knots ``K >= 2``.
        start_repeat: Non-negative number of leading copies of ``uk_0``.
        end_repeat: Non-negative number of trailing copies of ``uk_{K-1}``.
        device: Target PyTorch device. Defaults to CPU.
        dtype: Floating-point tensor dtype. Defaults to ``torch.float32``.

    Returns:
        Row-normalized basis tensor of shape ``(num_steps, num_knots + start_repeat + end_repeat)``.

    Raises:
        ValueError: If ``num_steps < 1``, ``num_knots < 2``, or either repeat
            count is negative.
    """
    if type(num_steps) is not int or num_steps < 1:
        raise ValueError(f"num_steps must be an integer >= 1, got {num_steps!r}.")
    if type(num_knots) is not int or num_knots < 2:
        raise ValueError(f"num_knots must be an integer >= 2, got {num_knots!r}.")
    if type(start_repeat) is not int or start_repeat < 0:
        raise ValueError(
            f"start_repeat must be a non-negative integer, got {start_repeat!r}."
        )
    if type(end_repeat) is not int or end_repeat < 0:
        raise ValueError(
            f"end_repeat must be a non-negative integer, got {end_repeat!r}."
        )

    s_min, s_max, _ = _bspline_s_bounds(
        num_knots, start_repeat=start_repeat, end_repeat=end_repeat
    )
    s = torch.linspace(s_min, s_max, num_steps, device=device, dtype=dtype)
    return _cubic_bspline_basis_at_s(
        s, num_knots, start_repeat=start_repeat, end_repeat=end_repeat
    )


def bspline_knot_shift_matrix(
    num_steps: int,
    num_knots: int,
    shift_steps: int = 1,
    *,
    start_repeat: int = 0,
    end_repeat: int = 0,
    pad_mode: Literal["repeat", "linear"] = "repeat",
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a ``(num_knots, num_knots)`` least-squares MPC warm-start shift matrix.

    Projects the discrete trajectory shifted forward by ``shift_steps`` control
    steps back onto ``num_knots`` cubic B-spline control points so receding-horizon
    MPC can warm-start each planning tick with a single matrix multiply and zero
    host synchronization.

    Args:
        num_steps: Horizon length ``T >= 1`` on which the spline is evaluated.
        num_knots: Number of optimizable control knots ``K >= 2``.
        shift_steps: Non-negative number of control steps to advance the horizon.
        start_repeat: Leading repetitions of knot ``0``.
        end_repeat: Trailing repetitions of knot ``K - 1``.
        pad_mode: Tail extrapolation policy for steps beyond ``T - 1``:
            ``"repeat"`` holds the terminal control sample (box-bound safe);
            ``"linear"`` extrapolates using the final step slope.
        device: Target PyTorch device. Defaults to CPU.
        dtype: Floating-point dtype for the returned matrix.

    Returns:
        Projection matrix of shape ``(num_knots, num_knots)`` mapping old knots
        to shifted knots via ``torch.einsum("ij,bjd->bid", mat, knots)``.

    Raises:
        ValueError: If arguments are out of range or ``pad_mode`` is invalid.
    """
    if type(num_steps) is not int or num_steps < 1:
        raise ValueError(f"num_steps must be an integer >= 1, got {num_steps!r}.")
    if type(num_knots) is not int or num_knots < 2:
        raise ValueError(f"num_knots must be an integer >= 2, got {num_knots!r}.")
    if type(shift_steps) is not int or shift_steps < 0:
        raise ValueError(
            f"shift_steps must be a non-negative integer, got {shift_steps!r}."
        )
    if pad_mode not in ("repeat", "linear"):
        raise ValueError(f"pad_mode must be 'repeat' or 'linear', got {pad_mode!r}.")

    if shift_steps == 0:
        return torch.eye(num_knots, device=device, dtype=dtype)

    basis64 = cubic_bspline_basis(
        num_steps,
        num_knots,
        start_repeat=start_repeat,
        end_repeat=end_repeat,
        device=device,
        dtype=torch.float64,
    )
    b_eff = _effective_bspline_basis(
        basis64, num_knots, start_repeat=start_repeat, end_repeat=end_repeat
    )
    s_pad = torch.zeros(
        (num_steps, num_steps), device=b_eff.device, dtype=torch.float64
    )
    for i in range(num_steps):
        src = i + shift_steps
        if src < num_steps:
            s_pad[i, src] = 1.0
        elif pad_mode == "repeat" or num_steps == 1:
            s_pad[i, num_steps - 1] = 1.0
        else:
            delta = float(src - (num_steps - 1))
            s_pad[i, num_steps - 1] = 1.0 + delta
            s_pad[i, num_steps - 2] = -delta

    m_shift = torch.linalg.pinv(b_eff) @ (s_pad @ b_eff)
    return m_shift.to(dtype=dtype)


def shift_bspline_knots(
    knots: torch.Tensor,
    shift_steps: int = 1,
    *,
    num_steps: int,
    start_repeat: int = 0,
    end_repeat: int = 0,
    pad_mode: Literal["repeat", "linear"] = "repeat",
    low: torch.Tensor | None = None,
    high: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shift batched cubic B-spline control knots forward for MPC warm-starting.

    Args:
        knots: Control knots tensor of shape ``(B, K, D)``.
        shift_steps: Number of control steps to shift forward (``>= 0``).
        num_steps: Discrete evaluation horizon ``T >= 1``.
        start_repeat: Leading repetitions of knot ``0``.
        end_repeat: Trailing repetitions of knot ``K - 1``.
        pad_mode: Tail padding policy (``"repeat"`` or ``"linear"``).
        low: Optional lower clamp bound broadcastable to ``knots``.
        high: Optional upper clamp bound broadcastable to ``knots``.

    Returns:
        Shifted control knots tensor of shape ``(B, K, D)``.
    """
    if knots.ndim != 3:
        raise ValueError(f"knots must have shape (B, K, D), got {tuple(knots.shape)}.")
    mat = bspline_knot_shift_matrix(
        num_steps,
        int(knots.shape[1]),
        shift_steps=shift_steps,
        start_repeat=start_repeat,
        end_repeat=end_repeat,
        pad_mode=pad_mode,
        device=knots.device,
        dtype=knots.dtype,
    )
    shifted = torch.einsum("ij,bjd->bid", mat, knots)
    return _clamp_bounds(shifted, low, high)


def eval_cubic_bspline(
    knots: torch.Tensor,
    basis: torch.Tensor,
    *,
    start_repeat: int = 0,
    end_repeat: int = 0,
) -> torch.Tensor:
    """Evaluate a batched cubic B-spline trajectory from control knots.

    Args:
        knots: Control knots tensor of shape ``(B, K, D)``.
        basis: Basis matrix of shape ``(T, K + start_repeat + end_repeat)``,
            typically constructed with :func:`cubic_bspline_basis`.
        start_repeat: Number of leading repetitions of ``knots[:, 0]``.
        end_repeat: Number of trailing repetitions of ``knots[:, -1]``.

    Returns:
        Evaluated trajectory tensor of shape ``(B, T, D)``.

    Raises:
        ValueError: If tensor ranks or knot counts do not match ``basis``.
    """
    if knots.ndim != 3:
        raise ValueError(f"knots must have shape (B, K, D), got {tuple(knots.shape)}.")
    if basis.ndim != 2:
        raise ValueError(f"basis must have shape (T, M), got {tuple(basis.shape)}.")
    expected_m = knots.shape[1] + start_repeat + end_repeat
    if basis.shape[1] != expected_m:
        raise ValueError(
            f"basis width {basis.shape[1]} does not match "
            f"num_knots + start_repeat + end_repeat = {expected_m}."
        )
    parts: list[torch.Tensor] = []
    if start_repeat > 0:
        parts.extend([knots[:, 0:1, :]] * start_repeat)
    parts.append(knots)
    if end_repeat > 0:
        parts.extend([knots[:, -1:, :]] * end_repeat)
    ctrl = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
    return torch.einsum(
        "tm,bmd->btd", basis.to(device=knots.device, dtype=knots.dtype), ctrl
    )


@dataclass(frozen=True)
class BSplineTrajectorySpec:
    """Immutable structural specification for :class:`BSplineTrajectoryParam`.

    Args:
        num_steps: Number of discrete control steps ``T >= 1``.
        num_knots: Number of optimizable control knots ``K >= 2``.
        start_repeat: Leading boundary repetitions of knot ``0``.
        end_repeat: Trailing boundary repetitions of knot ``K - 1``.
        pin_start_indices: Local DOF indices hard-pinned to ``start_values`` at
            knot ``0`` (e.g., waist joints to guarantee zero step-0 jump).
    """

    num_steps: int
    num_knots: int
    start_repeat: int = 0
    end_repeat: int = 0
    pin_start_indices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if type(self.num_steps) is not int or self.num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {self.num_steps!r}.")
        if type(self.num_knots) is not int or self.num_knots < 2:
            raise ValueError(f"num_knots must be >= 2, got {self.num_knots!r}.")
        if type(self.start_repeat) is not int or self.start_repeat < 0:
            raise ValueError(f"start_repeat must be >= 0, got {self.start_repeat!r}.")
        if type(self.end_repeat) is not int or self.end_repeat < 0:
            raise ValueError(f"end_repeat must be >= 0, got {self.end_repeat!r}.")
        indices = tuple(int(i) for i in self.pin_start_indices)
        if any(i < 0 for i in indices) or len(set(indices)) != len(indices):
            raise ValueError(
                f"pin_start_indices must contain unique non-negative ints, got {indices!r}."
            )
        object.__setattr__(self, "pin_start_indices", indices)


class BSplineTrajectoryParam:
    """Differentiable batched cubic B-spline trajectory parameterization.

    Caches the normalized basis matrix on the target device and applies optional
    box clamping and knot-0 DOF pinning before spline evaluation without
    mutating caller tensors in place.

    Args:
        spec: Structural specification of horizon, knot count, repeats, and
            optional pinned start indices.
        device: Device hosting the cached basis matrix.
        dtype: Floating-point dtype for the cached basis matrix.
    """

    def __init__(
        self,
        spec: BSplineTrajectorySpec,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.spec = spec
        self._basis = cubic_bspline_basis(
            spec.num_steps,
            spec.num_knots,
            start_repeat=spec.start_repeat,
            end_repeat=spec.end_repeat,
            device=device,
            dtype=dtype,
        )
        self._shift_cache: dict[tuple[int, str], torch.Tensor] = {}

    @property
    def basis(self) -> torch.Tensor:
        """Cached basis matrix of shape ``(num_steps, M)``."""
        return self._basis

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> BSplineTrajectoryParam:
        """Move or cast the cached basis matrix and clear cached shift matrices.

        Args:
            device: Target PyTorch device. When ``None``, preserves the current
                device.
            dtype: Target floating-point dtype. When ``None``, preserves the
                current dtype.

        Returns:
            This :class:`BSplineTrajectoryParam` instance (``self``) for method
            chaining.
        """
        self._basis = self._basis.to(device=device, dtype=dtype)
        self._shift_cache.clear()
        return self

    def evaluate(
        self,
        params: torch.Tensor,
        *,
        start_values: torch.Tensor | None = None,
        low: torch.Tensor | None = None,
        high: torch.Tensor | None = None,
        start_step: int = 0,
        horizon_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Clamp, pin, and evaluate batched control knots into a trajectory.

        Args:
            params: Control knots tensor of shape ``(B, num_knots, D)``.
            start_values: Reference values ``(B, D)`` or ``(B, 1, D)`` used
                when ``spec.pin_start_indices`` is non-empty.
            low: Optional lower bound broadcastable to ``params``.
            high: Optional upper bound broadcastable to ``params``.
            start_step: Optional starting step index ``0 <= start_step < num_steps``
                to evaluate a suffix window (ideal for shrinking-horizon MPC).
            horizon_steps: Optional number of steps starting at ``start_step``.
                Defaults to ``num_steps - start_step``.

        Returns:
            Tuple ``(trajectory, effective_knots)`` with shapes
            ``(B, horizon_steps, D)`` and ``(B, num_knots, D)``.

        Raises:
            ValueError: If ``params`` shape or slice range is invalid.
        """
        if params.ndim != 3 or params.shape[1] != self.spec.num_knots:
            raise ValueError(
                f"Expected params shape (B, {self.spec.num_knots}, D), "
                f"got {tuple(params.shape)}."
            )
        if type(start_step) is not int or not (0 <= start_step < self.spec.num_steps):
            raise ValueError(
                f"start_step must satisfy 0 <= start_step < {self.spec.num_steps}, "
                f"got {start_step!r}."
            )
        max_h = self.spec.num_steps - start_step
        h = max_h if horizon_steps is None else horizon_steps
        if type(h) is not int or not (1 <= h <= max_h):
            raise ValueError(
                f"horizon_steps must satisfy 1 <= horizon_steps <= {max_h}, got {h!r}."
            )
        clamped = _clamp_bounds(params, low, high)
        effective = _pin_knot_zero(clamped, self.spec.pin_start_indices, start_values)
        basis_slice = self._basis[start_step : start_step + h]
        traj = eval_cubic_bspline(
            effective,
            basis_slice,
            start_repeat=self.spec.start_repeat,
            end_repeat=self.spec.end_repeat,
        )
        return traj, effective

    def evaluate_at(
        self,
        params: torch.Tensor,
        t_norm: float | torch.Tensor,
        *,
        start_values: torch.Tensor | None = None,
        low: torch.Tensor | None = None,
        high: torch.Tensor | None = None,
        clamp_time: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate batched cubic B-spline controls at arbitrary normalized times.

        Useful for asynchronous or multi-rate MPC executors querying a spline at
        continuous time fractions ``t_norm`` in ``[0, 1]``.

        Args:
            params: Control knots tensor of shape ``(B, num_knots, D)``.
            t_norm: Scalar float, 0-D tensor, or 1-D tensor ``(Q,)`` of
                normalized query times in ``[0, 1]``.
            start_values: Optional reference values for pinned knot-0 DOFs.
            low: Optional lower clamp bound broadcastable to ``params``.
            high: Optional upper clamp bound broadcastable to ``params``.
            clamp_time: If ``True`` (default), clamps ``t_norm`` into ``[0, 1]``
                so lagging asynchronous executors hold the terminal control
                smoothly; if ``False``, raises on out-of-range times.

        Returns:
            Tuple ``(values, effective_knots)`` where ``values`` has shape
            ``(B, D)`` for scalar ``t_norm`` or ``(B, Q, D)`` for 1-D ``t_norm``.
        """
        if params.ndim != 3 or params.shape[1] != self.spec.num_knots:
            raise ValueError(
                f"Expected params shape (B, {self.spec.num_knots}, D), "
                f"got {tuple(params.shape)}."
            )
        t_tensor = torch.as_tensor(t_norm, device=params.device, dtype=params.dtype)
        is_scalar = t_tensor.ndim == 0
        if t_tensor.ndim > 1:
            raise ValueError(
                f"t_norm must be a scalar or 1-D tensor, got shape {tuple(t_tensor.shape)}."
            )
        t_1d = t_tensor.reshape(1) if is_scalar else t_tensor
        if t_1d.numel() == 0:
            raise ValueError("t_norm must contain at least one query time.")
        if clamp_time:
            t_1d = t_1d.clamp(0.0, 1.0)
        elif bool(((t_1d < 0.0) | (t_1d > 1.0)).any()):
            raise ValueError("t_norm values must lie in [0, 1] when clamp_time=False.")

        clamped = _clamp_bounds(params, low, high)
        effective = _pin_knot_zero(clamped, self.spec.pin_start_indices, start_values)
        s_min, s_max, _ = _bspline_s_bounds(
            self.spec.num_knots,
            start_repeat=self.spec.start_repeat,
            end_repeat=self.spec.end_repeat,
        )
        s = s_min + t_1d * (s_max - s_min)
        basis = _cubic_bspline_basis_at_s(
            s,
            self.spec.num_knots,
            start_repeat=self.spec.start_repeat,
            end_repeat=self.spec.end_repeat,
        )
        vals = eval_cubic_bspline(
            effective,
            basis,
            start_repeat=self.spec.start_repeat,
            end_repeat=self.spec.end_repeat,
        )
        if is_scalar:
            vals = vals[:, 0, :]
        return vals, effective

    def shift(
        self,
        params: torch.Tensor,
        shift_steps: int = 1,
        *,
        pad_mode: Literal["repeat", "linear"] = "repeat",
        low: torch.Tensor | None = None,
        high: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Warm-start shift batched knots forward by ``shift_steps`` control steps.

        Caches the least-squares ``(K, K)`` projection matrix on this spline's
        device so repeated receding-horizon shifts execute as a single matmul.

        Args:
            params: Control knots tensor of shape ``(B, num_knots, D)``.
            shift_steps: Non-negative number of control steps to shift forward.
            pad_mode: Tail extrapolation mode (``"repeat"`` or ``"linear"``).
            low: Optional lower clamp bound broadcastable to ``params``.
            high: Optional upper clamp bound broadcastable to ``params``.

        Returns:
            Shifted control knots tensor of shape ``(B, num_knots, D)``.
        """
        if params.ndim != 3 or params.shape[1] != self.spec.num_knots:
            raise ValueError(
                f"Expected params shape (B, {self.spec.num_knots}, D), "
                f"got {tuple(params.shape)}."
            )
        key = (int(shift_steps), pad_mode)
        mat = self._shift_cache.get(key)
        if mat is None:
            mat = bspline_knot_shift_matrix(
                self.spec.num_steps,
                self.spec.num_knots,
                shift_steps=shift_steps,
                start_repeat=self.spec.start_repeat,
                end_repeat=self.spec.end_repeat,
                pad_mode=pad_mode,
                device=self._basis.device,
                dtype=self._basis.dtype,
            )
            self._shift_cache[key] = mat
        shifted = torch.einsum(
            "ij,bjd->bid",
            mat.to(device=params.device, dtype=params.dtype),
            params,
        )
        return _clamp_bounds(shifted, low, high)


class DirectTrajectoryParam:
    """Direct per-step trajectory parameterization with optional start pinning.

    Args:
        pin_start_indices: Optional local DOF indices hard-pinned at step ``0``.
    """

    def __init__(self, *, pin_start_indices: tuple[int, ...] = ()) -> None:
        indices = tuple(int(i) for i in pin_start_indices)
        if any(i < 0 for i in indices) or len(set(indices)) != len(indices):
            raise ValueError(
                f"pin_start_indices must contain unique non-negative ints, got {indices!r}."
            )
        self.pin_start_indices = indices

    def evaluate(
        self,
        params: torch.Tensor,
        *,
        start_values: torch.Tensor | None = None,
        low: torch.Tensor | None = None,
        high: torch.Tensor | None = None,
        start_step: int = 0,
        horizon_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Clamp and optionally pin step 0 of a ``(B, T, D)`` control sequence.

        Args:
            params: Per-step control sequence of shape ``(B, T, D)``.
            start_values: Optional reference values ``(B, D)`` or ``(B, 1, D)``.
            low: Optional lower bound broadcastable to ``params``.
            high: Optional upper bound broadcastable to ``params``.
            start_step: Optional starting step index ``0 <= start_step < T``.
            horizon_steps: Optional window length starting at ``start_step``.

        Returns:
            Tuple ``(trajectory_slice, effective_controls)``.
        """
        if params.ndim != 3:
            raise ValueError(
                f"Expected params shape (B, T, D), got {tuple(params.shape)}."
            )
        total_steps = int(params.shape[1])
        if type(start_step) is not int or not (0 <= start_step < total_steps):
            raise ValueError(
                f"start_step must satisfy 0 <= start_step < {total_steps}, "
                f"got {start_step!r}."
            )
        max_h = total_steps - start_step
        h = max_h if horizon_steps is None else horizon_steps
        if type(h) is not int or not (1 <= h <= max_h):
            raise ValueError(
                f"horizon_steps must satisfy 1 <= horizon_steps <= {max_h}, got {h!r}."
            )
        clamped = _clamp_bounds(params, low, high)
        effective = _pin_knot_zero(clamped, self.pin_start_indices, start_values)
        return effective[:, start_step : start_step + h, :], effective

    def shift(
        self,
        params: torch.Tensor,
        shift_steps: int = 1,
        *,
        pad_mode: Literal["repeat", "linear"] = "repeat",
        low: torch.Tensor | None = None,
        high: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Shift a ``(B, T, D)`` direct control sequence forward for MPC warm-start.

        Args:
            params: Per-step control sequence of shape ``(B, T, D)``.
            shift_steps: Non-negative number of control steps to shift forward.
            pad_mode: Tail padding policy (``"repeat"`` or ``"linear"``).
            low: Optional lower clamp bound broadcastable to ``params``.
            high: Optional upper clamp bound broadcastable to ``params``.

        Returns:
            Shifted control sequence of shape ``(B, T, D)``.
        """
        if params.ndim != 3 or params.shape[1] < 1:
            raise ValueError(
                f"Expected params shape (B, T, D) with T >= 1, got {tuple(params.shape)}."
            )
        if type(shift_steps) is not int or shift_steps < 0:
            raise ValueError(
                f"shift_steps must be a non-negative integer, got {shift_steps!r}."
            )
        if pad_mode not in ("repeat", "linear"):
            raise ValueError(
                f"pad_mode must be 'repeat' or 'linear', got {pad_mode!r}."
            )
        if shift_steps == 0:
            return _clamp_bounds(params, low, high)
        total = int(params.shape[1])
        tail_count = min(shift_steps, total)
        last = params[:, -1:, :]
        if pad_mode == "repeat" or total == 1:
            tail = last.expand(-1, tail_count, -1)
        else:
            slope = params[:, -1:, :] - params[:, -2:-1, :]
            start_offset = max(1, shift_steps - total + 1)
            offsets = torch.arange(
                start_offset,
                start_offset + tail_count,
                device=params.device,
                dtype=params.dtype,
            ).view(1, tail_count, 1)
            tail = last + offsets * slope
        if shift_steps >= total:
            shifted = tail
        else:
            shifted = torch.cat([params[:, shift_steps:, :], tail], dim=1)
        return _clamp_bounds(shifted, low, high)


def _prepare_channel_weights(
    weights: torch.Tensor | None,
    dof_dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    if weights is None:
        return None
    w = weights.to(device=device, dtype=dtype)
    if w.ndim == 1:
        if w.shape[0] != dof_dim:
            raise ValueError(
                f"1-D weights length {w.shape[0]} does not match DOF dim {dof_dim}."
            )
        return w.view(1, 1, dof_dim)
    if w.ndim == 3 and w.shape[-1] == dof_dim:
        return w
    raise ValueError(
        f"weights must have shape (D,) or (1, 1, D), got {tuple(weights.shape)}."
    )


def knot_smoothness_penalty(
    knots: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-batch second-difference smoothness penalty over control knots.

    Args:
        knots: Control knot tensor of shape ``(B, K, D)`` with ``K >= 3``.
        weights: Optional per-DOF weights of shape ``(D,)`` or ``(1, 1, D)``.

    Returns:
        Per-batch scalar penalty tensor of shape ``(B,)``.

    Raises:
        ValueError: If ``knots`` is not 3-D or has fewer than 3 knots.
    """
    if knots.ndim != 3 or knots.shape[1] < 3:
        raise ValueError(
            f"knots must have shape (B, K, D) with K >= 3, got {tuple(knots.shape)}."
        )
    d2 = knots[:, 2:, :] - 2.0 * knots[:, 1:-1, :] + knots[:, :-2, :]
    sq = d2.square()
    w = _prepare_channel_weights(
        weights, knots.shape[-1], device=knots.device, dtype=knots.dtype
    )
    if w is not None:
        sq = sq * w
    return sq.sum(dim=(1, 2))


def knot_hold_penalty(
    knots: torch.Tensor,
    *,
    tail_knots: int = 3,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Penalize motion across the trailing ``tail_knots`` control points.

    Args:
        knots: Control knot tensor of shape ``(B, K, D)``.
        tail_knots: Number of trailing knots to keep stationary
            (``2 <= tail_knots <= K``). Defaults to ``3`` (last two intervals).
        weights: Optional per-DOF weights of shape ``(D,)`` or ``(1, 1, D)``.

    Returns:
        Per-batch mean squared tail-knot delta tensor of shape ``(B,)``.

    Raises:
        ValueError: If ``knots`` is not 3-D or ``tail_knots`` is out of bounds.
    """
    if knots.ndim != 3:
        raise ValueError(f"knots must have shape (B, K, D), got {tuple(knots.shape)}.")
    if type(tail_knots) is not int or tail_knots < 2 or tail_knots > knots.shape[1]:
        raise ValueError(
            f"tail_knots must satisfy 2 <= tail_knots <= {knots.shape[1]}, "
            f"got {tail_knots!r}."
        )
    tail = knots[:, -tail_knots:, :]
    diffs = tail[:, 1:, :] - tail[:, :-1, :]
    sq = diffs.square()
    w = _prepare_channel_weights(
        weights, knots.shape[-1], device=knots.device, dtype=knots.dtype
    )
    if w is not None:
        sq = sq * w
    return sq.sum(dim=1).mean(dim=-1)


def trajectory_velocity_penalty(
    traj: torch.Tensor,
    dt: float,
    *,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-batch mean squared finite-difference velocity penalty.

    Args:
        traj: Trajectory tensor of shape ``(B, T, D)`` with ``T >= 2``.
        dt: Positive time interval between adjacent samples in seconds.
        weights: Optional per-DOF weights of shape ``(D,)`` or ``(1, 1, D)``.

    Returns:
        Per-batch penalty tensor of shape ``(B,)``, summed across DOFs and
        averaged over time steps.

    Raises:
        ValueError: If ``traj`` is not 3-D with ``T >= 2`` or ``dt <= 0``.
    """
    if traj.ndim != 3 or traj.shape[1] < 2:
        raise ValueError(
            f"traj must have shape (B, T, D) with T >= 2, got {tuple(traj.shape)}."
        )
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt!r}.")
    dq = (traj[:, 1:, :] - traj[:, :-1, :]) / float(dt)
    sq = dq.square()
    w = _prepare_channel_weights(
        weights, traj.shape[-1], device=traj.device, dtype=traj.dtype
    )
    if w is not None:
        sq = sq * w
    return sq.sum(dim=-1).mean(dim=1)
