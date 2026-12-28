# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""First-order GPU gradient MPC planner with warm-start and numerical guardrails."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import field
import time
from typing import TYPE_CHECKING, Any, Literal

import torch

from embodichain.lab.sim.diff.traj_opt import BatchedOptGuardCfg
from embodichain.utils import configclass

from .types import MPCProblem, MPCStepResult

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from embodichain.lab.sim.diff.session import DifferentiableDynamicsSession

__all__ = [
    "GradientMPCCfg",
    "GradientMPCPlanner",
]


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


@configclass
class GradientMPCCfg:
    """Hyperparameters for :class:`GradientMPCPlanner`.

    Controls per-tick online iteration budgets, warm-start optimizer moment
    decay across receding-horizon ticks, and per-environment numerical
    guardrails via :class:`~embodichain.lab.sim.diff.BatchedOptGuardCfg`.
    """

    num_iters: int = 5
    """Number of first-order gradient iterations executed per online MPC tick."""

    warm_start_iters: int | None = None
    """Optional larger iteration budget used on tick ``0`` immediately after
    :meth:`GradientMPCPlanner.reset`."""

    lr: float = 0.05
    """Step size for primary trajectory parameters (e.g., B-spline knots)."""

    aux_lr_scale: float = 0.5
    """Learning-rate multiplier applied to auxiliary parameters."""

    optimizer: Literal["adam", "sgd"] = "adam"
    """First-order optimizer backend (``"adam"`` or ``"sgd"``)."""

    momentum: float = 0.0
    """Momentum factor used when ``optimizer == "sgd"``."""

    momentum_decay: float = 0.0
    """Multiplicative decay factor in ``[0, 1]`` applied to persistent
    optimizer moments when shifting or advancing between MPC ticks. ``0.0``
    clears stale momentum cleanly at every tick."""

    record_states: bool = False
    """Pass ``record_states=True`` to :meth:`DifferentiableDynamicsSession.rollout`."""

    tail_states: int = 1
    """Trailing states retained by ``rollout`` when ``record_states=False``."""

    guard: BatchedOptGuardCfg = field(default_factory=BatchedOptGuardCfg)
    """Per-environment ``adjoint_valid``/NaN masking, clipping, and rollback."""

    def __post_init__(self) -> None:
        if isinstance(self.guard, Mapping):
            self.guard = BatchedOptGuardCfg(**self.guard)
        if not isinstance(self.guard, BatchedOptGuardCfg):
            raise TypeError("GradientMPCCfg.guard must be BatchedOptGuardCfg.")
        if type(self.num_iters) is not int or self.num_iters < 1:
            raise ValueError(
                f"GradientMPCCfg.num_iters must be an integer >= 1, got {self.num_iters!r}."
            )
        if self.warm_start_iters is not None and (
            type(self.warm_start_iters) is not int or self.warm_start_iters < 1
        ):
            raise ValueError(
                "GradientMPCCfg.warm_start_iters must be None or an integer >= 1, "
                f"got {self.warm_start_iters!r}."
            )
        if self.lr <= 0.0:
            raise ValueError(f"GradientMPCCfg.lr must be positive, got {self.lr!r}.")
        if self.aux_lr_scale <= 0.0:
            raise ValueError(
                f"GradientMPCCfg.aux_lr_scale must be positive, got {self.aux_lr_scale!r}."
            )
        if self.optimizer not in ("adam", "sgd"):
            raise ValueError(
                f"GradientMPCCfg.optimizer must be 'adam' or 'sgd', got {self.optimizer!r}."
            )
        if not (0.0 <= self.momentum < 1.0):
            raise ValueError(
                f"GradientMPCCfg.momentum must lie in [0, 1), got {self.momentum!r}."
            )
        if not (0.0 <= self.momentum_decay <= 1.0):
            raise ValueError(
                f"GradientMPCCfg.momentum_decay must lie in [0, 1], got {self.momentum_decay!r}."
            )
        if type(self.tail_states) is not int or self.tail_states < 1:
            raise ValueError(
                f"GradientMPCCfg.tail_states must be an integer >= 1, got {self.tail_states!r}."
            )


class GradientMPCPlanner:
    """Zero-CPU-sync first-order receding- and shrinking-horizon GPU MPC planner.

    Maintains warm-started nominal trajectory parameters (typically cubic
    B-spline knots) across control ticks, executes a small guarded first-order
    update loop inside :class:`DifferentiableDynamicsSession` with branchless
    on-device tracking and rollback, and returns the immediate control step.

    Args:
        session: Prepared differentiable dynamics session of batch size
            ``N_ctrl``.
        cfg: Planner hyperparameters and numerical safety guardrails.
    """

    def __init__(
        self,
        session: DifferentiableDynamicsSession,
        cfg: GradientMPCCfg | None = None,
    ) -> None:
        self.session = session
        self.cfg = cfg if cfg is not None else GradientMPCCfg()
        self._params: torch.Tensor | None = None
        self._aux_vars: dict[str, torch.Tensor] = {}
        self._optimizer: torch.optim.Optimizer | None = None
        self._tick: int = 0

    @property
    def num_controlled(self) -> int:
        """Number of parallel controlled environments managed by this planner."""
        return self.session.num_envs

    @property
    def tick(self) -> int:
        """Number of completed planning ticks since the last :meth:`reset`."""
        return self._tick

    @property
    def nominal_params(self) -> torch.Tensor:
        """Detached copy of the current warm-start primary parameters."""
        if self._params is None:
            raise RuntimeError("GradientMPCPlanner.reset() must be called first.")
        return self._params.detach().clone()

    @property
    def nominal_aux_params(self) -> dict[str, torch.Tensor]:
        """Detached copy of the current warm-start auxiliary parameters."""
        return {k: v.detach().clone() for k, v in self._aux_vars.items()}

    def _build_optimizer(self) -> torch.optim.Optimizer:
        assert self._params is not None
        groups: list[dict[str, Any]] = [{"params": [self._params], "lr": self.cfg.lr}]
        if self._aux_vars:
            groups.append(
                {
                    "params": list(self._aux_vars.values()),
                    "lr": self.cfg.lr * self.cfg.aux_lr_scale,
                }
            )
        if self.cfg.optimizer == "adam":
            return torch.optim.Adam(groups)
        return torch.optim.SGD(groups, momentum=self.cfg.momentum)

    def _decay_optimizer_state(self) -> None:
        if self._optimizer is None:
            return
        decay = float(self.cfg.momentum_decay)
        if decay == 1.0:
            return
        if decay == 0.0:
            self._optimizer.state.clear()
            return
        for state in self._optimizer.state.values():
            for key in ("exp_avg", "momentum_buffer"):
                buf = state.get(key)
                if isinstance(buf, torch.Tensor):
                    buf.mul_(decay)
            exp_avg_sq = state.get("exp_avg_sq")
            if isinstance(exp_avg_sq, torch.Tensor):
                exp_avg_sq.mul_(decay * decay)

    def reset(
        self,
        initial_params: torch.Tensor,
        *,
        aux_params: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        """Initialize or reset warm-start parameters and optimizer state.

        Args:
            initial_params: Initial nominal parameter tensor ``(N_ctrl, ...)``.
            aux_params: Optional named auxiliary tensors ``(N_ctrl, ...)``.

        Raises:
            ValueError: If leading batch dimensions do not match
                ``session.num_envs``.
        """
        num_envs = self.session.num_envs
        if initial_params.ndim < 1 or initial_params.shape[0] != num_envs:
            raise ValueError(
                f"initial_params leading dimension must match session.num_envs={num_envs}, "
                f"got shape {tuple(initial_params.shape)}."
            )
        device = initial_params.device
        self._params = initial_params.detach().clone().requires_grad_(True)
        self._aux_vars = {}
        if aux_params is not None:
            for name, val in aux_params.items():
                if val.ndim < 1 or val.shape[0] != num_envs:
                    raise ValueError(
                        f"aux_params[{name!r}] leading dimension must match "
                        f"session.num_envs={num_envs}, got shape {tuple(val.shape)}."
                    )
                self._aux_vars[name] = (
                    val.detach().to(device=device).clone().requires_grad_(True)
                )
        self._optimizer = self._build_optimizer()
        self._tick = 0

    def shift(
        self,
        shift_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        param_low: torch.Tensor | None = None,
        param_high: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Shift the nominal warm-start parameters forward and decay momentum.

        Args:
            shift_fn: Callable mapping ``(N_ctrl, ...) -> (N_ctrl, ...)`` (for
                example ``lambda k: spline.shift(k, 1)``).
            param_low: Optional lower clamp bound applied after shifting.
            param_high: Optional upper clamp bound applied after shifting.

        Returns:
            Detached copy of the shifted nominal parameters.

        Raises:
            RuntimeError: If :meth:`reset` has not been called.
            ValueError: If ``shift_fn`` changes tensor shape.
        """
        if self._params is None:
            raise RuntimeError("GradientMPCPlanner.reset() must be called first.")
        with torch.no_grad():
            shifted = shift_fn(self._params.detach())
            if shifted.shape != self._params.shape:
                raise ValueError(
                    f"shift_fn returned shape {tuple(shifted.shape)}, expected "
                    f"{tuple(self._params.shape)}."
                )
            self._params.copy_(
                _clamp_optional(
                    shifted.to(device=self._params.device, dtype=self._params.dtype),
                    param_low,
                    param_high,
                )
            )
        self._decay_optimizer_state()
        return self._params.detach().clone()

    def plan(
        self,
        current_state: FunctionalSolverState,
        problem: MPCProblem,
        *,
        num_iters: int | None = None,
        horizon_steps: int | None = None,
        shift_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> MPCStepResult:
        """Run one online gradient MPC planning tick from ``current_state``.

        All gradient masking, norm clipping, best-iterate tracking, and
        derailment rollback run branchlessly on device without host-device
        synchronization inside the iteration loop.

        Args:
            current_state: Current detached ``FunctionalSolverState`` for
                ``N_ctrl`` controlled environments.
            problem: Task-specific decode and rollout-cost callbacks.
            num_iters: Optional override for the iteration count on this tick.
            horizon_steps: Optional override for ``problem.horizon_steps``
                (useful for shrinking-horizon tasks).
            shift_fn: Optional warm-start shift function automatically invoked
                when ``self.tick > 0`` before running iterations.

        Returns:
            :class:`MPCStepResult` containing the immediate control action,
            planned trajectory, updated warm-start parameters, and metrics.

        Raises:
            RuntimeError: If :meth:`reset` has not been called.
            ValueError: If ``num_iters < 1`` or ``evaluate_rollout`` returns a
                mismatched cost shape.
        """
        if self._params is None or self._optimizer is None:
            raise RuntimeError("GradientMPCPlanner.reset() must be called first.")

        t0 = time.perf_counter()
        cfg = self.cfg
        guard = cfg.guard
        num_envs = self.session.num_envs

        if shift_fn is not None and self._tick > 0:
            self.shift(
                shift_fn, param_low=problem.param_low, param_high=problem.param_high
            )
        elif self._tick > 0:
            self._decay_optimizer_state()

        if num_iters is not None:
            iters = num_iters
        elif self._tick == 0 and cfg.warm_start_iters is not None:
            iters = cfg.warm_start_iters
        else:
            iters = cfg.num_iters
        if type(iters) is not int or iters < 1:
            raise ValueError(f"num_iters must be an integer >= 1, got {iters!r}.")

        h_steps = problem.horizon_steps if horizon_steps is None else int(horizon_steps)
        params = self._params
        aux_vars = self._aux_vars
        optimizer = self._optimizer
        device = params.device

        with torch.no_grad():
            _clamp_inplace_optional(params, problem.param_low, problem.param_high)
            for k, av in aux_vars.items():
                bounds = problem.aux_bounds.get(k)
                if bounds is not None:
                    _clamp_inplace_optional(av, bounds[0], bounds[1])
            incoming_params = params.detach().clone()
            incoming_aux: dict[str, torch.Tensor] = {
                k: v.detach().clone() for k, v in aux_vars.items()
            }

        best_loss = torch.full(
            (num_envs,), float("inf"), dtype=params.dtype, device=device
        )
        best_params = incoming_params.clone()
        best_controls: torch.Tensor | None = None
        best_metrics: dict[str, torch.Tensor] = {}
        best_aux: dict[str, torch.Tensor] = {
            k: v.clone() for k, v in incoming_aux.items()
        }
        any_valid = torch.zeros((num_envs,), dtype=torch.bool, device=device)
        last_step_grad_ok = torch.zeros((num_envs,), dtype=torch.bool, device=device)
        tracked_params: list[torch.Tensor] = [params, *aux_vars.values()]

        for it in range(iters):
            optimizer.zero_grad(set_to_none=True)
            p_clamped = _clamp_optional(params, problem.param_low, problem.param_high)
            controls, decoded_aux = problem.decode_controls(p_clamped)
            rollout = self.session.rollout(
                current_state,
                controls,
                horizon_steps=h_steps,
                record_states=cfg.record_states,
                tail_states=cfg.tail_states,
            )
            per_env_loss, metrics = problem.evaluate_rollout(
                rollout, decoded_aux, aux_vars
            )
            if per_env_loss.shape != (num_envs,):
                raise ValueError(
                    f"evaluate_rollout must return cost of shape ({num_envs},), "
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

                # Evaluate rollback guards against the PREVIOUS best before
                # overwriting any best_* state with the current iterate.
                has_prev_best = any_valid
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
                last_step_grad_ok = step_grad_ok
                any_valid = any_valid | eligible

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

                # Snapshot parameters and per-row optimizer buffers before stepping
                # so rejected rows never drift under stale momentum.
                pre_params = params.detach().clone()
                pre_aux = {k: v.detach().clone() for k, v in aux_vars.items()}
                pre_opt_state: dict[int, dict[str, torch.Tensor]] = {}
                for tp in tracked_params:
                    st_dict = optimizer.state.get(tp)
                    if st_dict:
                        pre_opt_state[id(tp)] = {
                            sk: sv.detach().clone()
                            for sk, sv in st_dict.items()
                            if isinstance(sv, torch.Tensor)
                            and sv.ndim >= 1
                            and sv.shape[0] == num_envs
                        }

            optimizer.step()

            with torch.no_grad():
                rejected = ~step_grad_ok
                restore_p = torch.where(
                    _broadcast_env_mask(rollback_mask, params),
                    best_params,
                    pre_params,
                )
                params.copy_(
                    torch.where(
                        _broadcast_env_mask(rejected, params),
                        restore_p,
                        params,
                    )
                )
                for k, av in aux_vars.items():
                    restore_a = torch.where(
                        _broadcast_env_mask(rollback_mask, av),
                        best_aux[k],
                        pre_aux[k],
                    )
                    av.copy_(
                        torch.where(
                            _broadcast_env_mask(rejected, av),
                            restore_a,
                            av,
                        )
                    )
                for tp in tracked_params:
                    st_dict = optimizer.state.get(tp)
                    if not st_dict:
                        continue
                    prev_bufs = pre_opt_state.get(id(tp))
                    for sk, sv in st_dict.items():
                        if (
                            isinstance(sv, torch.Tensor)
                            and sv.ndim >= 1
                            and sv.shape[0] == num_envs
                        ):
                            old_buf = (
                                prev_bufs[sk]
                                if (prev_bufs is not None and sk in prev_bufs)
                                else torch.zeros_like(sv)
                            )
                            sv.copy_(
                                torch.where(
                                    _broadcast_env_mask(rejected, sv),
                                    old_buf,
                                    sv,
                                )
                            )
                _clamp_inplace_optional(params, problem.param_low, problem.param_high)
                for k, av in aux_vars.items():
                    bounds = problem.aux_bounds.get(k)
                    if bounds is not None:
                        _clamp_inplace_optional(av, bounds[0], bounds[1])

        # Evaluate the final stepped candidate under no_grad so the last
        # optimizer.step() update (including num_iters=1) can be selected.
        with torch.no_grad():
            p_final = _clamp_optional(params, problem.param_low, problem.param_high)
            controls_f, decoded_aux_f = problem.decode_controls(p_final)
            rollout_f = self.session.rollout(
                current_state,
                controls_f,
                horizon_steps=h_steps,
                record_states=cfg.record_states,
                tail_states=cfg.tail_states,
            )
            loss_f, metrics_f = problem.evaluate_rollout(
                rollout_f, decoded_aux_f, aux_vars
            )
            if loss_f.shape != (num_envs,):
                raise ValueError(
                    f"evaluate_rollout must return cost of shape ({num_envs},), "
                    f"got {tuple(loss_f.shape)}."
                )
            valid_f = rollout_f.valid.to(
                device=device, dtype=torch.bool
            ) & torch.isfinite(loss_f)
            if (
                guard.rollback_metric_key is not None
                and guard.rollback_metric_key in metrics_f
            ):
                valid_f = valid_f & _row_finite(
                    metrics_f[guard.rollback_metric_key].to(device=device)
                )
            metric_bad_f = torch.zeros(num_envs, dtype=torch.bool, device=device)
            if (
                iters >= guard.rollback_after_iter
                and guard.rollback_metric_key is not None
                and guard.rollback_metric_key in metrics_f
                and (
                    guard.rollback_abs_threshold is not None
                    or guard.rollback_delta_threshold is not None
                )
            ):
                cur_mf = metrics_f[guard.rollback_metric_key].detach().to(device=device)
                cond_f = torch.ones(num_envs, dtype=torch.bool, device=device)
                if guard.rollback_abs_threshold is not None:
                    cond_f = cond_f & (cur_mf > guard.rollback_abs_threshold)
                if guard.rollback_delta_threshold is not None:
                    if guard.rollback_metric_key in best_metrics:
                        prev_best_mf = best_metrics[guard.rollback_metric_key]
                        cond_f = (
                            cond_f
                            & any_valid
                            & (cur_mf > prev_best_mf + guard.rollback_delta_threshold)
                        )
                    else:
                        cond_f = torch.zeros(num_envs, dtype=torch.bool, device=device)
                metric_bad_f = cond_f

            eligible_f = last_step_grad_ok & valid_f & (~metric_bad_f)
            any_valid = any_valid | eligible_f

            ctrl_f: torch.Tensor | None = None
            if problem.extract_control_tensor is not None:
                ctrl_f = problem.extract_control_tensor(controls_f, decoded_aux_f)
            elif isinstance(controls_f, torch.Tensor):
                ctrl_f = controls_f
            if ctrl_f is not None and best_controls is None:
                best_controls = _empty_invalid_like(ctrl_f.detach())
            for mk, mv in metrics_f.items():
                if (
                    isinstance(mv, torch.Tensor)
                    and mv.ndim >= 1
                    and mv.shape[0] == num_envs
                    and mk not in best_metrics
                ):
                    best_metrics[mk] = _empty_invalid_like(
                        mv.detach().to(device=device)
                    )

            improved_f = eligible_f & (loss_f.detach() < best_loss)
            best_loss = torch.where(improved_f, loss_f.detach(), best_loss)
            best_params = torch.where(
                _broadcast_env_mask(improved_f, best_params),
                p_final.detach(),
                best_params,
            )
            if ctrl_f is not None and best_controls is not None:
                best_controls = torch.where(
                    _broadcast_env_mask(improved_f, best_controls),
                    ctrl_f.detach(),
                    best_controls,
                )
            for k, av in aux_vars.items():
                best_aux[k] = torch.where(
                    _broadcast_env_mask(improved_f, best_aux[k]),
                    av.detach(),
                    best_aux[k],
                )
            for mk, mv in metrics_f.items():
                if mk in best_metrics and isinstance(mv, torch.Tensor):
                    mv_d = mv.detach().to(device=device)
                    best_metrics[mk] = torch.where(
                        _broadcast_env_mask(improved_f, best_metrics[mk]),
                        mv_d,
                        best_metrics[mk],
                    )

            # Restore best valid parameters; preserve incoming warm start for fully invalid rows.
            params.copy_(
                torch.where(
                    _broadcast_env_mask(any_valid, params),
                    best_params,
                    incoming_params,
                )
            )
            for k, av in aux_vars.items():
                av.copy_(
                    torch.where(
                        _broadcast_env_mask(any_valid, av),
                        best_aux[k],
                        incoming_aux[k],
                    )
                )
            _clamp_inplace_optional(params, problem.param_low, problem.param_high)
            for k, av in aux_vars.items():
                bounds = problem.aux_bounds.get(k)
                if bounds is not None:
                    _clamp_inplace_optional(av, bounds[0], bounds[1])

        self._tick += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        action = None if best_controls is None else best_controls[:, 0, :].clone()
        return MPCStepResult(
            action=action,
            planned_controls=(None if best_controls is None else best_controls.clone()),
            params=params.detach().clone(),
            aux_params={k: v.detach().clone() for k, v in aux_vars.items()},
            best_cost=best_loss.clone(),
            valid_mask=any_valid,
            metrics=best_metrics,
            elapsed_ms=elapsed_ms,
        )
