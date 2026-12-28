# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Batched contact-implicit differentiable trajectory optimization.

Provides :class:`DifferentiableTrajectoryOptimizer`, per-environment gradient
and derailment guardrails (:class:`BatchedOptGuardCfg`), multi-seed warm-start
selection, and :func:`verify_trajectory_parity` to validate optimized rollouts
against full-scene non-differentiable replay.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
import time
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch

from embodichain.utils import configclass

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from .session import DifferentiableDynamicsSession, DifferentiableRollout

__all__ = [
    "BatchedOptGuardCfg",
    "DifferentiableTrajOptCfg",
    "DifferentiableTrajectoryOptimizer",
    "ParityReport",
    "TrajOptProblem",
    "TrajOptResult",
    "verify_trajectory_parity",
]


@configclass
class BatchedOptGuardCfg:
    """Per-environment numerical safety guardrails for batched trajectory optimization.

    Prevents a single contact-divergent or NaN-gradient environment from
    corrupting sibling environments in the same GPU optimization batch.
    """

    max_grad_norm: float = 2.5
    """Maximum per-environment L2 gradient norm on primary parameters."""

    aux_grad_clip: float = 1.5
    """Elementwise gradient clip magnitude for auxiliary parameters."""

    rollback_on_invalid: bool = True
    """Restore an environment's best parameters whenever ``adjoint_valid`` is
    ``False`` or its loss/gradient contains non-finite values."""

    rollback_after_iter: int = 12
    """Minimum iteration index before metric-based derailment rollback activates."""

    rollback_metric_key: str | None = None
    """Optional scalar metric key (shape ``(B,)``) monitored for derailment."""

    rollback_abs_threshold: float | None = None
    """Absolute metric upper bound above which an environment may be rolled back."""

    rollback_delta_threshold: float | None = None
    """Optional margin above ``best_metrics[rollback_metric_key]`` required in
    addition to ``rollback_abs_threshold`` before triggering rollback."""

    def __post_init__(self) -> None:
        if self.max_grad_norm <= 0.0:
            raise ValueError(
                f"BatchedOptGuardCfg.max_grad_norm must be positive, got {self.max_grad_norm!r}."
            )
        if self.aux_grad_clip <= 0.0:
            raise ValueError(
                f"BatchedOptGuardCfg.aux_grad_clip must be positive, got {self.aux_grad_clip!r}."
            )
        if type(self.rollback_after_iter) is not int or self.rollback_after_iter < 0:
            raise ValueError(
                "BatchedOptGuardCfg.rollback_after_iter must be a non-negative integer, "
                f"got {self.rollback_after_iter!r}."
            )
        if self.rollback_abs_threshold is not None and self.rollback_metric_key is None:
            raise ValueError(
                "BatchedOptGuardCfg.rollback_abs_threshold requires rollback_metric_key."
            )
        if (
            self.rollback_delta_threshold is not None
            and self.rollback_metric_key is None
        ):
            raise ValueError(
                "BatchedOptGuardCfg.rollback_delta_threshold requires rollback_metric_key."
            )


@configclass
class DifferentiableTrajOptCfg:
    """Hyperparameters and snapshot controls for :class:`DifferentiableTrajectoryOptimizer`."""

    num_iters: int = 150
    """Total Adam optimization iterations."""

    lr: float = 0.025
    """Initial Adam learning rate for primary trajectory parameters."""

    aux_lr_scale: float = 0.55
    """Learning rate multiplier applied to auxiliary variables (such as ``log_tf``)."""

    lr_schedule: Literal["cosine", "constant"] = "cosine"
    """Learning-rate schedule over ``num_iters``."""

    eta_min_scale: float = 0.04
    """Minimum learning-rate ratio for ``lr_schedule='cosine'``."""

    snapshot_iters: tuple[int, ...] = ()
    """Iteration indices at which to save control trajectories into ``snapshot_controls``."""

    record_states: bool = False
    """Pass ``record_states=True`` to :meth:`DifferentiableDynamicsSession.rollout`."""

    tail_states: int = 1
    """Trailing states retained by ``rollout`` when ``record_states=False``."""

    log_interval: int = 0
    """Print progress every ``log_interval`` iterations (``0`` disables printing)."""

    guard: BatchedOptGuardCfg = field(default_factory=BatchedOptGuardCfg)
    """Per-environment gradient masking, clipping, and rollback guardrails."""

    def __post_init__(self) -> None:
        if isinstance(self.guard, Mapping):
            self.guard = BatchedOptGuardCfg(**self.guard)
        if not isinstance(self.guard, BatchedOptGuardCfg):
            raise TypeError(
                "DifferentiableTrajOptCfg.guard must be BatchedOptGuardCfg."
            )
        if type(self.num_iters) is not int or self.num_iters < 1:
            raise ValueError(
                f"DifferentiableTrajOptCfg.num_iters must be >= 1, got {self.num_iters!r}."
            )
        if self.lr <= 0.0:
            raise ValueError(
                f"DifferentiableTrajOptCfg.lr must be positive, got {self.lr!r}."
            )
        if self.aux_lr_scale <= 0.0:
            raise ValueError(
                f"DifferentiableTrajOptCfg.aux_lr_scale must be positive, got {self.aux_lr_scale!r}."
            )
        if self.lr_schedule not in ("cosine", "constant"):
            raise ValueError(
                f"DifferentiableTrajOptCfg.lr_schedule must be 'cosine' or 'constant', "
                f"got {self.lr_schedule!r}."
            )
        if self.eta_min_scale < 0.0:
            raise ValueError(
                f"DifferentiableTrajOptCfg.eta_min_scale must be non-negative, got {self.eta_min_scale!r}."
            )
        if type(self.tail_states) is not int or self.tail_states < 1:
            raise ValueError(
                f"DifferentiableTrajOptCfg.tail_states must be >= 1, got {self.tail_states!r}."
            )
        if type(self.log_interval) is not int or self.log_interval < 0:
            raise ValueError(
                f"DifferentiableTrajOptCfg.log_interval must be >= 0, got {self.log_interval!r}."
            )
        self.snapshot_iters = tuple(int(s) for s in self.snapshot_iters)


@dataclass
class TrajOptProblem:
    """Task-agnostic batched differentiable trajectory optimization problem.

    Attributes:
        initial_state: Detached batched initial solver state for ``B`` envs.
        initial_params: Initial optimizable parameter tensor of shape ``(B, ...)``
            (for example ``(B, K, D)`` B-spline knots or ``(B, H, C)`` controls).
        decode_controls: Callable mapping clamped ``params`` to
            ``(controls, decoded_aux)``, where ``controls`` is accepted by
            :meth:`DifferentiableDynamicsSession.rollout` and ``decoded_aux`` is
            forwarded verbatim to ``evaluate_rollout``.
        evaluate_rollout: Callable ``(rollout, decoded_aux, aux_params)``
            returning ``(per_env_loss, metrics)`` where ``per_env_loss`` has
            shape ``(B,)`` and ``metrics`` maps names to per-env tensors whose
            leading dimension is ``B``.
        param_low: Optional lower box bound broadcastable to ``initial_params``.
        param_high: Optional upper box bound broadcastable to ``initial_params``.
        aux_params: Optional named auxiliary tensors (leading dim ``B``) jointly
            optimized alongside ``initial_params`` (for example flight time).
        aux_bounds: Optional ``(low, high)`` scalar or tensor clamp bounds per
            auxiliary parameter key.
        horizon_steps: Optional explicit horizon passed to ``session.rollout``.
        extract_control_tensor: Optional callable ``(controls, decoded_aux)``
            returning a ``(B, H, C)`` tensor for ``best_controls`` and snapshots
            when ``controls`` is not already a tensor.
        history_metric_keys: Optional metric keys recorded per iteration in
            ``TrajOptResult.history``.
    """

    initial_state: FunctionalSolverState
    initial_params: torch.Tensor
    decode_controls: Callable[
        [torch.Tensor],
        tuple[
            torch.Tensor
            | Sequence[Mapping[str, torch.Tensor]]
            | Callable[[int, FunctionalSolverState], Mapping[str, torch.Tensor]],
            Any,
        ],
    ]
    evaluate_rollout: Callable[
        [DifferentiableRollout, Any, dict[str, torch.Tensor]],
        tuple[torch.Tensor, dict[str, torch.Tensor]],
    ]
    param_low: torch.Tensor | None = None
    param_high: torch.Tensor | None = None
    aux_params: dict[str, torch.Tensor] = field(default_factory=dict)
    aux_bounds: dict[str, tuple[float | torch.Tensor, float | torch.Tensor]] = field(
        default_factory=dict
    )
    horizon_steps: int | None = None
    extract_control_tensor: Callable[[Any, Any], torch.Tensor] | None = None
    history_metric_keys: tuple[str, ...] = ()


@dataclass
class TrajOptResult:
    """Outputs produced by :meth:`DifferentiableTrajectoryOptimizer.optimize`.

    Rows where ``valid_mask[i]`` is ``False`` never achieved a valid, finite,
    non-derailed optimization step; for those failed rows, ``best_loss[i]`` is
    ``+inf``, floating-point tensors in ``best_params``, ``best_controls``,
    ``best_aux_params``, and ``best_metrics`` contain ``NaN``, and non-floating
    metric tensors contain ``False`` / ``0``.

    Attributes:
        best_params: Per-environment best clamped primary parameters ``(B, ...)``
            (``NaN`` for rows where ``valid_mask`` is ``False``).
        best_controls: Per-environment best decoded control tensor ``(B, H, C)``
            (``NaN`` for rows where ``valid_mask`` is ``False``), or ``None``
            when controls are non-tensor and no extractor was given.
        best_loss: Per-environment best objective values ``(B,)`` (``+inf`` for
            rows where ``valid_mask`` is ``False``).
        valid_mask: Per-environment boolean mask ``(B,)`` indicating whether
            each row achieved at least one eligible (valid adjoint, finite loss
            and gradients, non-derailed) solution.
        best_metrics: Per-environment metric tensors captured at each
            environment's best iteration (``NaN`` / ``False`` / ``0`` for rows
            where ``valid_mask`` is ``False``).
        best_aux_params: Per-environment best auxiliary parameter tensors
            (``NaN`` for rows where ``valid_mask`` is ``False``).
        history: Per-iteration JSON-serializable convergence summary.
        snapshot_iters: Sorted iteration indices saved in ``snapshot_controls``.
        snapshot_controls: Stacked ``(S, B, H, C)`` float32 array of control
            snapshots, or ``None`` if no snapshots were requested or extractable.
        elapsed_s: Wall-clock optimization duration in seconds.
    """

    best_params: torch.Tensor
    best_controls: torch.Tensor | None
    best_loss: torch.Tensor
    best_metrics: dict[str, torch.Tensor]
    best_aux_params: dict[str, torch.Tensor]
    history: list[dict[str, Any]]
    snapshot_iters: tuple[int, ...]
    snapshot_controls: np.ndarray | None
    elapsed_s: float
    valid_mask: torch.Tensor

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        """Serialize core numeric optimization results into a NumPy archive dict.

        Returns:
            Dictionary suitable for ``np.savez_compressed(path, **res.to_npz_dict())``.
        """
        out: dict[str, np.ndarray] = {
            "best_params": self.best_params.detach().cpu().numpy().astype(np.float32),
            "best_loss": self.best_loss.detach().cpu().numpy().astype(np.float32),
            "valid_mask": self.valid_mask.detach().cpu().numpy().astype(np.bool_),
            "snapshot_iters": np.asarray(self.snapshot_iters, dtype=np.int32),
        }
        if self.best_controls is not None:
            out["best_controls"] = (
                self.best_controls.detach().cpu().numpy().astype(np.float32)
            )
        if self.snapshot_controls is not None:
            out["snapshot_controls"] = self.snapshot_controls.astype(np.float32)
        for key, val in self.best_metrics.items():
            out[f"metric_{key}"] = val.detach().cpu().numpy().astype(np.float32)
        for key, val in self.best_aux_params.items():
            out[f"aux_{key}"] = val.detach().cpu().numpy().astype(np.float32)
        return out


def _clamp_optional(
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


def _clamp_inplace_optional(
    tensor: torch.Tensor,
    low: torch.Tensor | float | None,
    high: torch.Tensor | float | None,
) -> None:
    if low is not None:
        low_v = (
            low.to(device=tensor.device, dtype=tensor.dtype)
            if isinstance(low, torch.Tensor)
            else low
        )
        tensor.clamp_(min=low_v)
    if high is not None:
        high_v = (
            high.to(device=tensor.device, dtype=tensor.dtype)
            if isinstance(high, torch.Tensor)
            else high
        )
        tensor.clamp_(max=high_v)


def _broadcast_env_mask(mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return mask.view((mask.shape[0],) + (1,) * (target.ndim - 1))


def _row_finite(tensor: torch.Tensor) -> torch.Tensor:
    finite = torch.isfinite(tensor)
    if finite.ndim == 1:
        return finite
    return finite.flatten(1).all(dim=1)


def _empty_invalid_like(tensor: torch.Tensor) -> torch.Tensor:
    """Create a failed-row sentinel tensor (NaN for floats, 0/False otherwise)."""
    if tensor.is_floating_point() or tensor.is_complex():
        return torch.full_like(tensor, float("nan"))
    return torch.zeros_like(tensor)


class DifferentiableTrajectoryOptimizer:
    """GPU batched contact-implicit differentiable trajectory optimizer.

    Drives a :class:`DifferentiableDynamicsSession` with Adam, per-environment
    ``adjoint_valid``/NaN gradient isolation, per-environment L2 gradient
    clipping, best-so-far tracking, derailment rollback, and convergence
    snapshot capture.

    Args:
        session: Prepared differentiable dynamics session.
        cfg: Optimizer hyperparameters and numerical guardrail configuration.
    """

    def __init__(
        self,
        session: DifferentiableDynamicsSession,
        cfg: DifferentiableTrajOptCfg | None = None,
    ) -> None:
        self.session = session
        self.cfg = cfg if cfg is not None else DifferentiableTrajOptCfg()

    def optimize(
        self,
        problem: TrajOptProblem,
        *,
        on_iter: (
            Callable[[int, dict[str, torch.Tensor], torch.Tensor], None] | None
        ) = None,
    ) -> TrajOptResult:
        """Run batched differentiable trajectory optimization on ``problem``.

        Args:
            problem: Batched optimization problem matching ``session.num_envs``.
            on_iter: Optional callback invoked after each iteration's best-state
                update with ``(iter_idx, metrics, best_loss)``.

        Returns:
            :class:`TrajOptResult` containing per-environment best parameters,
            decoded controls, metrics, history, and requested snapshots.

        Raises:
            ValueError: If batch sizes or loss shapes do not match
                ``session.num_envs``.
        """
        cfg = self.cfg
        guard = cfg.guard
        num_envs = self.session.num_envs
        if (
            problem.initial_params.ndim < 1
            or problem.initial_params.shape[0] != num_envs
        ):
            raise ValueError(
                f"initial_params leading dimension must match session.num_envs={num_envs}, "
                f"got shape {tuple(problem.initial_params.shape)}."
            )
        device = problem.initial_params.device

        params = (
            _clamp_optional(
                problem.initial_params.detach(), problem.param_low, problem.param_high
            )
            .clone()
            .requires_grad_(True)
        )
        aux_vars: dict[str, torch.Tensor] = {}
        for name, init_v in problem.aux_params.items():
            if init_v.ndim < 1 or init_v.shape[0] != num_envs:
                raise ValueError(
                    f"aux_params[{name!r}] leading dimension must match "
                    f"session.num_envs={num_envs}, got shape {tuple(init_v.shape)}."
                )
            bounds = problem.aux_bounds.get(name)
            v = init_v.detach().to(device=device)
            if bounds is not None:
                v = _clamp_optional(v, bounds[0], bounds[1])
            aux_vars[name] = v.clone().requires_grad_(True)

        param_groups: list[dict[str, Any]] = [{"params": [params], "lr": cfg.lr}]
        if aux_vars:
            param_groups.append(
                {
                    "params": list(aux_vars.values()),
                    "lr": cfg.lr * cfg.aux_lr_scale,
                }
            )
        optimizer = torch.optim.Adam(param_groups)
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=cfg.num_iters,
                eta_min=cfg.lr * cfg.eta_min_scale,
            )
            if cfg.lr_schedule == "cosine"
            else None
        )

        snap_set = sorted(
            {min(cfg.num_iters - 1, max(0, int(s))) for s in cfg.snapshot_iters}
        )
        if cfg.snapshot_iters and (cfg.num_iters - 1) not in snap_set:
            snap_set.append(cfg.num_iters - 1)

        valid_mask = torch.zeros((num_envs,), dtype=torch.bool, device=device)
        best_loss = torch.full(
            (num_envs,), float("inf"), dtype=params.dtype, device=device
        )
        best_params = _empty_invalid_like(params.detach())
        best_controls: torch.Tensor | None = None
        best_metrics: dict[str, torch.Tensor] = {}
        best_aux: dict[str, torch.Tensor] = {
            k: _empty_invalid_like(v.detach()) for k, v in aux_vars.items()
        }

        history: list[dict[str, Any]] = []
        snapshot_controls_list: list[np.ndarray] = []
        snapshot_iters_saved: list[int] = []
        t0 = time.perf_counter()

        for it in range(cfg.num_iters):
            optimizer.zero_grad()
            p_clamped = _clamp_optional(params, problem.param_low, problem.param_high)
            controls, decoded_aux = problem.decode_controls(p_clamped)
            rollout = self.session.rollout(
                problem.initial_state,
                controls,
                horizon_steps=problem.horizon_steps,
                record_states=cfg.record_states,
                tail_states=cfg.tail_states,
            )
            per_env_loss, metrics = problem.evaluate_rollout(
                rollout, decoded_aux, aux_vars
            )
            if per_env_loss.shape != (num_envs,):
                raise ValueError(
                    f"evaluate_rollout must return per_env_loss of shape ({num_envs},), "
                    f"got {tuple(per_env_loss.shape)}."
                )

            valid = rollout.valid.to(device=device, dtype=torch.bool) & torch.isfinite(
                per_env_loss
            )
            if (
                guard.rollback_metric_key is not None
                and guard.rollback_metric_key in metrics
            ):
                valid = valid & _row_finite(
                    metrics[guard.rollback_metric_key].to(device=device)
                )

            masked_loss = torch.where(
                valid, per_env_loss, torch.zeros_like(per_env_loss)
            )
            if masked_loss.requires_grad:
                masked_loss.sum().backward()

            with torch.no_grad():
                grad_ok = valid.clone()
                if params.grad is not None:
                    grad_ok = grad_ok & _row_finite(params.grad)
                for av in aux_vars.values():
                    if av.grad is not None:
                        grad_ok = grad_ok & _row_finite(av.grad)

                # Evaluate rollback conditions against the PREVIOUS best before
                # any best_* fields can be overwritten by the current iterate.
                has_prev_best = valid_mask
                invalid_step = (
                    (~grad_ok)
                    if guard.rollback_on_invalid
                    else torch.zeros(num_envs, dtype=torch.bool, device=device)
                )
                metric_bad = torch.zeros(num_envs, dtype=torch.bool, device=device)
                if (
                    it >= guard.rollback_after_iter
                    and guard.rollback_metric_key is not None
                    and guard.rollback_metric_key in metrics
                    and (
                        guard.rollback_abs_threshold is not None
                        or guard.rollback_delta_threshold is not None
                    )
                ):
                    cur_m = (
                        metrics[guard.rollback_metric_key].detach().to(device=device)
                    )
                    cond = torch.ones(num_envs, dtype=torch.bool, device=device)
                    if guard.rollback_abs_threshold is not None:
                        cond = cond & (cur_m > guard.rollback_abs_threshold)
                    if guard.rollback_delta_threshold is not None:
                        if guard.rollback_metric_key in best_metrics:
                            prev_best_m = best_metrics[guard.rollback_metric_key]
                            cond = (
                                cond
                                & has_prev_best
                                & (cur_m > prev_best_m + guard.rollback_delta_threshold)
                            )
                        else:
                            cond = torch.zeros(
                                num_envs, dtype=torch.bool, device=device
                            )
                    metric_bad = cond

                derailed = invalid_step | metric_bad
                rollback_mask = derailed & has_prev_best
                eligible = grad_ok & (~metric_bad)
                step_grad_ok = grad_ok & (~rollback_mask)

                if params.grad is not None:
                    g_mask = _broadcast_env_mask(step_grad_ok, params.grad)
                    params.grad.copy_(
                        torch.where(g_mask, params.grad, torch.zeros_like(params.grad))
                    )
                    g_norms = (
                        params.grad.abs().clamp(min=1e-6)
                        if params.grad.ndim == 1
                        else params.grad.flatten(1).norm(dim=1).clamp(min=1e-6)
                    )
                    scale = (guard.max_grad_norm / g_norms).clamp(max=1.0)
                    params.grad.mul_(
                        scale.view((num_envs,) + (1,) * (params.grad.ndim - 1))
                    )

                for av in aux_vars.values():
                    if av.grad is not None:
                        a_mask = _broadcast_env_mask(step_grad_ok, av.grad)
                        av.grad.copy_(
                            torch.where(a_mask, av.grad, torch.zeros_like(av.grad))
                        )
                        av.grad.clamp_(-guard.aux_grad_clip, guard.aux_grad_clip)

                ctrl_tensor: torch.Tensor | None = None
                if problem.extract_control_tensor is not None:
                    ctrl_tensor = problem.extract_control_tensor(controls, decoded_aux)
                elif isinstance(controls, torch.Tensor):
                    ctrl_tensor = controls

                if ctrl_tensor is not None and best_controls is None:
                    best_controls = _empty_invalid_like(ctrl_tensor.detach())
                for mk, mv in metrics.items():
                    if (
                        isinstance(mv, torch.Tensor)
                        and mv.ndim >= 1
                        and mv.shape[0] == num_envs
                        and mk not in best_metrics
                    ):
                        best_metrics[mk] = _empty_invalid_like(
                            mv.detach().to(device=device)
                        )

                improved = eligible & (per_env_loss.detach() < best_loss)
                valid_mask = valid_mask | eligible
                if bool(improved.any()):
                    best_loss = torch.where(improved, per_env_loss.detach(), best_loss)
                    best_params = torch.where(
                        _broadcast_env_mask(improved, best_params),
                        p_clamped.detach(),
                        best_params,
                    )
                    if ctrl_tensor is not None and best_controls is not None:
                        best_controls = torch.where(
                            _broadcast_env_mask(improved, best_controls),
                            ctrl_tensor.detach(),
                            best_controls,
                        )
                    for k, av in aux_vars.items():
                        best_aux[k] = torch.where(
                            _broadcast_env_mask(improved, best_aux[k]),
                            av.detach(),
                            best_aux[k],
                        )
                    for mk, mv in metrics.items():
                        if mk in best_metrics and isinstance(mv, torch.Tensor):
                            mv_d = mv.detach().to(device=device)
                            best_metrics[mk] = torch.where(
                                _broadcast_env_mask(improved, best_metrics[mk]),
                                mv_d,
                                best_metrics[mk],
                            )

                row: dict[str, Any] = {
                    "iter": it,
                    "loss": [
                        round(float(x), 5) for x in per_env_loss.detach().cpu().tolist()
                    ],
                    "best_loss": [
                        round(float(x), 5) for x in best_loss.detach().cpu().tolist()
                    ],
                    "valid_count": int(eligible.sum().item()),
                }
                for mk in problem.history_metric_keys:
                    if mk in metrics and metrics[mk].ndim == 1:
                        row[mk] = [
                            round(float(x), 5)
                            for x in metrics[mk].detach().cpu().tolist()
                        ]
                    if mk in best_metrics and best_metrics[mk].ndim == 1:
                        row[f"best_{mk}"] = [
                            round(float(x), 5)
                            for x in best_metrics[mk].detach().cpu().tolist()
                        ]
                history.append(row)

                if it in snap_set and ctrl_tensor is not None:
                    snap_src = (
                        best_controls
                        if (it == cfg.num_iters - 1 and best_controls is not None)
                        else ctrl_tensor
                    )
                    snapshot_controls_list.append(
                        snap_src.detach().cpu().numpy().astype(np.float32)
                    )
                    snapshot_iters_saved.append(it)

            if on_iter is not None:
                on_iter(it, metrics, best_loss)

            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            with torch.no_grad():
                if bool(rollback_mask.any()):
                    params.copy_(
                        torch.where(
                            _broadcast_env_mask(rollback_mask, params),
                            best_params,
                            params,
                        )
                    )
                    for k, av in aux_vars.items():
                        av.copy_(
                            torch.where(
                                _broadcast_env_mask(rollback_mask, av),
                                best_aux[k],
                                av,
                            )
                        )

                _clamp_inplace_optional(params, problem.param_low, problem.param_high)
                for k, av in aux_vars.items():
                    bounds = problem.aux_bounds.get(k)
                    if bounds is not None:
                        _clamp_inplace_optional(av, bounds[0], bounds[1])

            if cfg.log_interval > 0 and (
                it % cfg.log_interval == 0 or it == cfg.num_iters - 1
            ):
                finite_losses = best_loss[valid_mask]
                mean_l = (
                    float(finite_losses.mean().item())
                    if finite_losses.numel() > 0
                    else float("inf")
                )
                print(
                    f"[DiffTrajOpt iter {it:3d}/{cfg.num_iters}] "
                    f"mean_best_loss={mean_l:.4f} | valid={int(eligible.sum().item())}/{num_envs} "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

        elapsed = time.perf_counter() - t0
        snapshot_arr = (
            np.stack(snapshot_controls_list, axis=0) if snapshot_controls_list else None
        )
        return TrajOptResult(
            best_params=best_params,
            best_controls=best_controls,
            best_loss=best_loss,
            best_metrics=best_metrics,
            best_aux_params=best_aux,
            history=history,
            snapshot_iters=tuple(snapshot_iters_saved),
            snapshot_controls=snapshot_arr,
            elapsed_s=elapsed,
            valid_mask=valid_mask,
        )

    def optimize_multi_seed(
        self,
        problem: TrajOptProblem,
        *,
        group_size: int,
        jitter_std: float = 0.05,
        jitter_mask: torch.Tensor | None = None,
        seed: int = 42,
        select_fn: Callable[[TrajOptResult, int, int], int] | None = None,
    ) -> tuple[TrajOptResult, list[int]]:
        """Optimize ``N`` groups of ``group_size`` warm-start seeds and pick winners.

        For each group ``g``, candidate ``0`` preserves the exact baseline
        ``initial_params`` while candidates ``1 .. group_size - 1`` receive
        deterministic Gaussian perturbations scaled by ``jitter_std`` (masked by
        ``jitter_mask`` when provided) to escape contact local minima.

        Args:
            problem: Batched problem of size ``B = N * group_size``.
            group_size: Number of seed candidates per target group (``>= 1``).
            jitter_std: Standard deviation of Gaussian perturbation on
                non-baseline candidates (``>= 0.0``).
            jitter_mask: Optional boolean tensor broadcastable to
                ``initial_params`` where ``True`` allows perturbation and
                ``False`` preserves initial values (e.g., knot 0 or torso DOFs).
            seed: Deterministic CPU RNG seed for warm-start jitter.
            select_fn: Optional selector ``(full_result, start_idx, end_idx) -> winner_idx``
                returning an index in ``[start_idx, end_idx)``. Defaults to the
                lowest ``best_loss`` candidate in the group.

        Returns:
            Tuple ``(selected_result, winner_indices)`` where ``selected_result``
            gathers the ``N`` winning trajectories and ``winner_indices`` lists
            their indices in the full batch.

        Raises:
            ValueError: If ``group_size < 1``, ``jitter_std < 0``, or
                ``session.num_envs`` is not divisible by ``group_size``.
        """
        num_envs = self.session.num_envs
        if type(group_size) is not int or group_size < 1:
            raise ValueError(f"group_size must be an integer >= 1, got {group_size!r}.")
        if num_envs % group_size != 0:
            raise ValueError(
                f"session.num_envs={num_envs} must be divisible by group_size={group_size}."
            )
        if jitter_std < 0.0:
            raise ValueError(f"jitter_std must be >= 0.0, got {jitter_std!r}.")

        init_params = problem.initial_params.detach().clone()
        if jitter_std > 0.0 and group_size > 1:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            noise = torch.randn(
                init_params.shape, generator=gen, dtype=init_params.dtype
            ).to(init_params.device) * float(jitter_std)
            # Keep candidate 0 of every group as the exact unperturbed baseline.
            noise[0::group_size] = 0.0
            if jitter_mask is not None:
                noise = torch.where(
                    jitter_mask.to(device=init_params.device, dtype=torch.bool),
                    noise,
                    torch.zeros_like(noise),
                )
            init_params = _clamp_optional(
                init_params + noise, problem.param_low, problem.param_high
            )

        jittered_problem = TrajOptProblem(
            initial_state=problem.initial_state,
            initial_params=init_params,
            decode_controls=problem.decode_controls,
            evaluate_rollout=problem.evaluate_rollout,
            param_low=problem.param_low,
            param_high=problem.param_high,
            aux_params=problem.aux_params,
            aux_bounds=problem.aux_bounds,
            horizon_steps=problem.horizon_steps,
            extract_control_tensor=problem.extract_control_tensor,
            history_metric_keys=problem.history_metric_keys,
        )
        full_res = self.optimize(jittered_problem)

        num_groups = num_envs // group_size
        winners: list[int] = []
        for g in range(num_groups):
            start = g * group_size
            end = start + group_size
            if select_fn is not None:
                w = int(select_fn(full_res, start, end))
                if not (start <= w < end):
                    raise ValueError(
                        f"select_fn returned out-of-group index {w} for [{start}, {end})."
                    )
            else:
                group_losses = full_res.best_loss[start:end]
                w = start + int(torch.argmin(group_losses).item())
            winners.append(w)

        idx_t = torch.tensor(
            winners, dtype=torch.long, device=full_res.best_params.device
        )
        selected = TrajOptResult(
            best_params=full_res.best_params.index_select(0, idx_t),
            best_controls=(
                full_res.best_controls.index_select(0, idx_t)
                if full_res.best_controls is not None
                else None
            ),
            best_loss=full_res.best_loss.index_select(0, idx_t),
            best_metrics={
                k: v.index_select(0, idx_t) for k, v in full_res.best_metrics.items()
            },
            best_aux_params={
                k: v.index_select(0, idx_t) for k, v in full_res.best_aux_params.items()
            },
            history=full_res.history,
            snapshot_iters=full_res.snapshot_iters,
            snapshot_controls=(
                full_res.snapshot_controls[:, winners]
                if full_res.snapshot_controls is not None
                else None
            ),
            elapsed_s=full_res.elapsed_s,
            valid_mask=full_res.valid_mask.index_select(0, idx_t),
        )
        return selected, winners


@dataclass(frozen=True)
class ParityReport:
    """Physical consistency report comparing optimized and full-scene replayed states.

    Attributes:
        pos_err_m: Per-environment position Euclidean error ``(B,)`` in metres.
        vel_err_m_s: Per-environment velocity Euclidean error ``(B,)`` in m/s.
        passed: Per-environment boolean mask ``(B,)`` where both position and
            velocity errors stay within their configured tolerances.
        max_pos_err_m: Maximum position error across the batch in metres.
        max_vel_err_m_s: Maximum velocity error across the batch in m/s.
        mean_vel_err_m_s: Mean velocity error across the batch in m/s.
        pos_tol_m: Position error tolerance used for ``passed``.
        vel_tol_m_s: Velocity error tolerance used for ``passed``.
    """

    pos_err_m: np.ndarray
    vel_err_m_s: np.ndarray
    passed: np.ndarray
    max_pos_err_m: float
    max_vel_err_m_s: float
    mean_vel_err_m_s: float
    pos_tol_m: float
    vel_tol_m_s: float

    @property
    def all_passed(self) -> bool:
        """Whether every environment satisfied both position and velocity tolerances."""
        return bool(np.all(self.passed))


def _to_np_vec3(value: torch.Tensor | np.ndarray, name: str) -> np.ndarray:
    arr = (
        value.detach().cpu().numpy()
        if isinstance(value, torch.Tensor)
        else np.asarray(value)
    ).astype(np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (B, 3), got {arr.shape}.")
    return arr


def _rotate_z_batch(vecs: np.ndarray, angles_rad: np.ndarray) -> np.ndarray:
    c = np.cos(angles_rad)
    s = np.sin(angles_rad)
    out = np.empty_like(vecs)
    out[:, 0] = c * vecs[:, 0] - s * vecs[:, 1]
    out[:, 1] = s * vecs[:, 0] + c * vecs[:, 1]
    out[:, 2] = vecs[:, 2]
    return out


def verify_trajectory_parity(
    opt_pos: torch.Tensor | np.ndarray,
    opt_vel: torch.Tensor | np.ndarray,
    replay_pos: torch.Tensor | np.ndarray,
    replay_vel: torch.Tensor | np.ndarray,
    *,
    yaw_rad: Sequence[float] | np.ndarray | None = None,
    replay_origin: torch.Tensor | np.ndarray | None = None,
    pos_tol_m: float = 0.01,
    vel_tol_m_s: float = 0.02,
) -> ParityReport:
    """Compare differentiable rollout states against full-scene replay states.

    When optimization runs in a canonical facing frame (``yaw = 0``) while
    validation replays each robot rotated by ``yaw_rad`` at ``replay_origin``,
    supply ``yaw_rad`` (and optionally ``replay_origin``) to transform replayed
    world-frame positions and velocities back into the canonical frame before
    computing Euclidean discrepancies.

    Args:
        opt_pos: Canonical-frame positions from optimization, shape ``(B, 3)``.
        opt_vel: Canonical-frame linear velocities from optimization, shape ``(B, 3)``.
        replay_pos: Replayed positions (world frame if ``replay_origin``/``yaw_rad``
            are supplied, canonical frame otherwise), shape ``(B, 3)``.
        replay_vel: Replayed linear velocities, shape ``(B, 3)``.
        yaw_rad: Optional per-environment yaw angles (radians) applied to the
            robot during world-frame replay, shape ``(B,)``.
        replay_origin: Optional per-environment world origin subtracted from
            ``replay_pos`` before inverse-yaw rotation, shape ``(B, 3)``.
        pos_tol_m: Pass threshold for position error in metres. Defaults to ``0.01``.
        vel_tol_m_s: Pass threshold for velocity error in m/s. Defaults to ``0.02``.

    Returns:
        :class:`ParityReport` with per-environment errors and pass mask.

    Raises:
        ValueError: If batch sizes mismatch or tolerances are negative.
    """
    if pos_tol_m < 0.0 or vel_tol_m_s < 0.0:
        raise ValueError("pos_tol_m and vel_tol_m_s must be non-negative.")
    op = _to_np_vec3(opt_pos, "opt_pos")
    ov = _to_np_vec3(opt_vel, "opt_vel")
    rp = _to_np_vec3(replay_pos, "replay_pos")
    rv = _to_np_vec3(replay_vel, "replay_vel")
    b = op.shape[0]
    if not (ov.shape[0] == rp.shape[0] == rv.shape[0] == b):
        raise ValueError(
            "opt_pos, opt_vel, replay_pos, and replay_vel must share batch size."
        )
    if replay_origin is not None:
        orig = _to_np_vec3(replay_origin, "replay_origin")
        if orig.shape[0] != b:
            raise ValueError("replay_origin batch size must match opt_pos.")
        rp = rp - orig
    if yaw_rad is not None:
        yaws = np.asarray(yaw_rad, dtype=np.float64).reshape(-1)
        if yaws.shape[0] != b:
            raise ValueError(
                f"yaw_rad length {yaws.shape[0]} does not match batch size {b}."
            )
        rp = _rotate_z_batch(rp, -yaws)
        rv = _rotate_z_batch(rv, -yaws)

    pos_err = np.linalg.norm(rp - op, axis=-1)
    vel_err = np.linalg.norm(rv - ov, axis=-1)
    passed = (pos_err <= pos_tol_m) & (vel_err <= vel_tol_m_s)
    return ParityReport(
        pos_err_m=pos_err,
        vel_err_m_s=vel_err,
        passed=passed,
        max_pos_err_m=float(pos_err.max()) if b > 0 else 0.0,
        max_vel_err_m_s=float(vel_err.max()) if b > 0 else 0.0,
        mean_vel_err_m_s=float(vel_err.mean()) if b > 0 else 0.0,
        pos_tol_m=float(pos_tol_m),
        vel_tol_m_s=float(vel_tol_m_s),
    )
