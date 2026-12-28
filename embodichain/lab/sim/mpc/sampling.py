# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""GPU-parallel zero-order sampling MPC planner (MPPI, DIAL-MPC, and Elite)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import time
from typing import TYPE_CHECKING, Literal

import torch

from embodichain.utils import configclass

from .types import MPCProblem, MPCStepResult

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from embodichain.lab.sim.diff.session import DifferentiableDynamicsSession

__all__ = [
    "SamplingMPCCfg",
    "SamplingMPCPlanner",
]


def _empty_invalid_like(tensor: torch.Tensor) -> torch.Tensor:
    """Create a failed-row sentinel tensor (NaN for floats, 0/False otherwise)."""
    if tensor.is_floating_point() or tensor.is_complex():
        return torch.full_like(tensor, float("nan"))
    return torch.zeros_like(tensor)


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


def _resolve_sampling_bound(
    bound: torch.Tensor | float | None,
    n_ctrl: int,
    n_samp: int,
    param_ndim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor | float | None, torch.Tensor | float | None]:
    """Return ``(ctrl_bound, flat_bound)`` handling scalar, trailing-broadcast,
    per-env, or sample-expanded bounds."""
    if bound is None or not isinstance(bound, torch.Tensor):
        return bound, bound
    b = bound.to(device=device, dtype=dtype)
    if b.ndim < param_ndim:
        # Trailing-axis broadcast (e.g. per-DOF ``(D,)`` or ``(K, D)``):
        # axis 0 is not the batch axis, so preserve as-is for both views.
        return b, b
    total = n_ctrl * n_samp
    if b.ndim == param_ndim:
        if b.shape[0] == total and total != n_ctrl:
            return b[0::n_samp], b
        if b.shape[0] == n_ctrl and n_ctrl > 1:
            return b, b.repeat_interleave(n_samp, dim=0)
    return b, b


@configclass
class SamplingMPCCfg:
    """Hyperparameters for :class:`SamplingMPCPlanner` (MPPI & DIAL-MPC).

    Supports:

    - **MPPI** (``algorithm="mppi", update_rule="weighted"``): constant-variance
      path-integral softmax weighting over ``num_samples`` parallel rollouts.
    - **DIAL-MPC** (``algorithm="dial", update_rule="weighted"``):
      diffusion-inspired dual-level annealing combining trajectory-level decay
      (``traj_anneal``) across diffusion rounds with horizon-level annealing
      (``horizon_anneal``) across spline knots.
    - **Predictive Sampling / Elite** (``update_rule="elite"``): selects the
      single lowest-cost valid candidate per environment.
    """

    algorithm: Literal["mppi", "dial"] = "dial"
    """Sampling schedule: ``"mppi"`` (constant noise) or ``"dial"`` (annealed)."""

    update_rule: Literal["weighted", "elite"] = "weighted"
    """Distribution update: path-integral ``"weighted"`` mean or ``"elite"`` pick."""

    num_samples: int = 32
    """Monte-Carlo rollout particles per controlled environment. Requires
    ``session.num_envs % num_samples == 0``."""

    num_diffuse_steps: int = 3
    """Sampling/annealing rounds per online MPC tick (``1`` for single-pass MPPI)."""

    warm_start_diffuse_steps: int | None = None
    """Optional larger number of sampling rounds on tick ``0`` after ``reset()``."""

    temperature: float = 0.1
    """Path-integral softmax temperature ``lambda > 0`` for ``update_rule='weighted'``."""

    noise_std: float = 0.25
    """Base Gaussian perturbation standard deviation for primary parameters."""

    traj_anneal: float = 0.6
    """DIAL-MPC iteration-level noise decay ``beta_1`` in ``(0, 1]``."""

    horizon_anneal: float = 0.85
    """DIAL-MPC horizon-level knot decay ``beta_2`` in ``(0, 1]`` (sharper near
    knot ``0``, wider exploration toward the terminal knot)."""

    aux_noise_std: float = 0.05
    """Base Gaussian perturbation std for jointly sampled auxiliary parameters."""

    keep_nominal_candidate: bool = True
    """Keep sample index ``0`` of every environment noise-free as the warm-start
    baseline."""

    elite_fallback: bool = False
    """When ``True`` and ``update_rule == 'weighted'``, runs one extra
    ``no_grad`` verification rollout of the weighted mean and falls back to the
    best valid elite whenever weighted averaging degrades on multimodal costs."""

    record_states: bool = False
    """Pass ``record_states=True`` to :meth:`DifferentiableDynamicsSession.rollout`."""

    tail_states: int = 1
    """Trailing states retained by ``rollout`` when ``record_states=False``."""

    seed: int | None = 42
    """Optional RNG seed for reproducible Monte-Carlo rollouts."""

    def __post_init__(self) -> None:
        if self.algorithm not in ("mppi", "dial"):
            raise ValueError(
                f"SamplingMPCCfg.algorithm must be 'mppi' or 'dial', got {self.algorithm!r}."
            )
        if self.update_rule not in ("weighted", "elite"):
            raise ValueError(
                f"SamplingMPCCfg.update_rule must be 'weighted' or 'elite', got {self.update_rule!r}."
            )
        if type(self.num_samples) is not int or self.num_samples < 2:
            raise ValueError(
                f"SamplingMPCCfg.num_samples must be an integer >= 2, got {self.num_samples!r}."
            )
        if type(self.num_diffuse_steps) is not int or self.num_diffuse_steps < 1:
            raise ValueError(
                "SamplingMPCCfg.num_diffuse_steps must be an integer >= 1, "
                f"got {self.num_diffuse_steps!r}."
            )
        if self.warm_start_diffuse_steps is not None and (
            type(self.warm_start_diffuse_steps) is not int
            or self.warm_start_diffuse_steps < 1
        ):
            raise ValueError(
                "SamplingMPCCfg.warm_start_diffuse_steps must be None or >= 1, "
                f"got {self.warm_start_diffuse_steps!r}."
            )
        if self.temperature <= 0.0:
            raise ValueError(
                f"SamplingMPCCfg.temperature must be positive, got {self.temperature!r}."
            )
        if self.noise_std < 0.0:
            raise ValueError(
                f"SamplingMPCCfg.noise_std must be non-negative, got {self.noise_std!r}."
            )
        if not (0.0 < self.traj_anneal <= 1.0):
            raise ValueError(
                f"SamplingMPCCfg.traj_anneal must lie in (0, 1], got {self.traj_anneal!r}."
            )
        if not (0.0 < self.horizon_anneal <= 1.0):
            raise ValueError(
                f"SamplingMPCCfg.horizon_anneal must lie in (0, 1], got {self.horizon_anneal!r}."
            )
        if self.aux_noise_std < 0.0:
            raise ValueError(
                f"SamplingMPCCfg.aux_noise_std must be non-negative, got {self.aux_noise_std!r}."
            )
        if type(self.tail_states) is not int or self.tail_states < 1:
            raise ValueError(
                f"SamplingMPCCfg.tail_states must be an integer >= 1, got {self.tail_states!r}."
            )


class SamplingMPCPlanner:
    """Zero-order GPU-parallel sampling MPC planner (MPPI / DIAL-MPC / Elite).

    Evaluates ``num_samples`` candidate trajectories per controlled environment
    simultaneously inside ``torch.no_grad()`` over a prepared
    :class:`DifferentiableDynamicsSession` (``session.num_envs == N_ctrl * num_samples``),
    requiring no gradients through contact or cost discontinuities.

    Args:
        session: Prepared dynamics session of total batch size
            ``N_ctrl * cfg.num_samples``.
        cfg: Sampling hyperparameters and annealing schedule.

    Raises:
        ValueError: If ``session.num_envs`` is not divisible by ``cfg.num_samples``.
    """

    def __init__(
        self,
        session: DifferentiableDynamicsSession,
        cfg: SamplingMPCCfg | None = None,
    ) -> None:
        self.session = session
        self.cfg = cfg if cfg is not None else SamplingMPCCfg()
        if session.num_envs % self.cfg.num_samples != 0:
            raise ValueError(
                f"session.num_envs={session.num_envs} must be divisible by "
                f"cfg.num_samples={self.cfg.num_samples}."
            )
        self._num_controlled = session.num_envs // self.cfg.num_samples
        self._mean_params: torch.Tensor | None = None
        self._mean_aux: dict[str, torch.Tensor] = {}
        self._noise_scale: torch.Tensor | None = None
        self._noise_mask: torch.Tensor | None = None
        self._generator: torch.Generator | None = None
        self._tick: int = 0

    @property
    def num_controlled(self) -> int:
        """Number of controlled environments (``session.num_envs // num_samples``)."""
        return self._num_controlled

    @property
    def tick(self) -> int:
        """Number of completed planning ticks since the last :meth:`reset`."""
        return self._tick

    @property
    def nominal_params(self) -> torch.Tensor:
        """Detached copy of the current nominal parameter mean ``(N_ctrl, ...)``."""
        if self._mean_params is None:
            raise RuntimeError("SamplingMPCPlanner.reset() must be called first.")
        return self._mean_params.detach().clone()

    @property
    def nominal_aux_params(self) -> dict[str, torch.Tensor]:
        """Detached copy of the current nominal auxiliary parameter means."""
        return {k: v.detach().clone() for k, v in self._mean_aux.items()}

    def _ensure_generator(self, device: torch.device) -> torch.Generator:
        if self._generator is None or self._generator.device != device:
            gen = torch.Generator(device=device)
            if self.cfg.seed is not None:
                gen.manual_seed(int(self.cfg.seed))
            self._generator = gen
        return self._generator

    def reset(
        self,
        initial_params: torch.Tensor,
        *,
        aux_params: Mapping[str, torch.Tensor] | None = None,
        noise_scale: torch.Tensor | None = None,
        noise_mask: torch.Tensor | None = None,
    ) -> None:
        """Initialize or reset the nominal sampling mean and optional noise masks.

        Args:
            initial_params: Nominal parameter mean of shape ``(N_ctrl, ...)``.
            aux_params: Optional named auxiliary means ``(N_ctrl, ...)``.
            noise_scale: Optional tensor broadcastable to ``(1, 1, *P)`` scaling
                per-DOF / per-knot perturbation magnitudes.
            noise_mask: Optional boolean tensor broadcastable to ``(1, 1, *P)``
                where ``False`` freezes those entries at the nominal mean.

        Raises:
            ValueError: If leading dimensions do not match ``num_controlled``.
        """
        if initial_params.ndim < 1 or initial_params.shape[0] != self._num_controlled:
            raise ValueError(
                f"initial_params leading dimension must match "
                f"num_controlled={self._num_controlled}, got shape {tuple(initial_params.shape)}."
            )
        device = initial_params.device
        dtype = initial_params.dtype
        self._mean_params = initial_params.detach().clone()
        self._mean_aux = {}
        if aux_params is not None:
            for name, val in aux_params.items():
                if val.ndim < 1 or val.shape[0] != self._num_controlled:
                    raise ValueError(
                        f"aux_params[{name!r}] leading dimension must match "
                        f"num_controlled={self._num_controlled}, got shape {tuple(val.shape)}."
                    )
                self._mean_aux[name] = (
                    val.detach().to(device=device, dtype=dtype).clone()
                )
        self._noise_scale = (
            None
            if noise_scale is None
            else noise_scale.detach().to(device=device, dtype=dtype).clone()
        )
        self._noise_mask = (
            None
            if noise_mask is None
            else noise_mask.detach().to(device=device, dtype=torch.bool).clone()
        )
        self._generator = None
        self._ensure_generator(device)
        self._tick = 0

    def shift(
        self,
        shift_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        param_low: torch.Tensor | None = None,
        param_high: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Shift the nominal sampling mean forward for the next receding tick.

        Args:
            shift_fn: Callable mapping nominal parameters ``(N_ctrl, ...)`` to
                shifted parameters of the same shape.
            param_low: Optional lower clamp bound applied after shifting.
            param_high: Optional upper clamp bound applied after shifting.

        Returns:
            Detached copy of the shifted nominal sampling mean.

        Raises:
            RuntimeError: If :meth:`reset` has not been called.
            ValueError: If ``shift_fn`` changes the parameter tensor shape.
        """
        if self._mean_params is None:
            raise RuntimeError("SamplingMPCPlanner.reset() must be called first.")
        with torch.no_grad():
            shifted = shift_fn(self._mean_params)
            if shifted.shape != self._mean_params.shape:
                raise ValueError(
                    f"shift_fn returned shape {tuple(shifted.shape)}, expected "
                    f"{tuple(self._mean_params.shape)}."
                )
            self._mean_params = _clamp_optional(
                shifted.to(
                    device=self._mean_params.device, dtype=self._mean_params.dtype
                ),
                param_low,
                param_high,
            )
        return self._mean_params.clone()

    @torch.no_grad()
    def plan(
        self,
        current_state: FunctionalSolverState,
        problem: MPCProblem,
        *,
        num_iters: int | None = None,
        horizon_steps: int | None = None,
        shift_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> MPCStepResult:
        """Execute one zero-order GPU sampling MPC tick under ``torch.no_grad()``.

        Args:
            current_state: Detached ``FunctionalSolverState`` already broadcast
                to ``session.num_envs == N_ctrl * num_samples`` (see
                :func:`broadcast_functional_state` or
                :func:`state_from_mujoco_repeated`).
            problem: Task-specific decode and rollout-cost callbacks accepting
                batch size ``session.num_envs``.
            num_iters: Optional override for the number of sampling/annealing
                rounds on this tick.
            horizon_steps: Optional override for ``problem.horizon_steps``.
            shift_fn: Optional warm-start shift function automatically invoked
                when ``self.tick > 0`` before sampling.

        Returns:
            :class:`MPCStepResult` containing the immediate control action,
            planned controls, updated nominal mean, and per-env metrics.
        """
        if self._mean_params is None:
            raise RuntimeError("SamplingMPCPlanner.reset() must be called first.")

        t0 = time.perf_counter()
        cfg = self.cfg
        n_ctrl = self._num_controlled
        n_samp = cfg.num_samples
        total_envs = self.session.num_envs

        device = self._mean_params.device
        dtype = self._mean_params.dtype
        low_ctrl, low_exp = _resolve_sampling_bound(
            problem.param_low, n_ctrl, n_samp, self._mean_params.ndim, device, dtype
        )
        high_ctrl, high_exp = _resolve_sampling_bound(
            problem.param_high, n_ctrl, n_samp, self._mean_params.ndim, device, dtype
        )

        if shift_fn is not None and self._tick > 0:
            self.shift(shift_fn, param_low=low_ctrl, param_high=high_ctrl)

        if num_iters is not None:
            rounds = num_iters
        elif self._tick == 0 and cfg.warm_start_diffuse_steps is not None:
            rounds = cfg.warm_start_diffuse_steps
        else:
            rounds = cfg.num_diffuse_steps
        if type(rounds) is not int or rounds < 1:
            raise ValueError(f"num_iters must be an integer >= 1, got {rounds!r}.")

        h_steps = problem.horizon_steps if horizon_steps is None else int(horizon_steps)
        mean_params = _clamp_optional(self._mean_params, low_ctrl, high_ctrl)
        mean_aux: dict[str, torch.Tensor] = {}
        aux_bounds_resolved: dict[
            str, tuple[torch.Tensor | float | None, torch.Tensor | float | None]
        ] = {}
        for k, v in self._mean_aux.items():
            bounds = problem.aux_bounds.get(k)
            if bounds is None:
                mean_aux[k] = v
                aux_bounds_resolved[k] = (None, None)
            else:
                al_ctrl, al_flat = _resolve_sampling_bound(
                    bounds[0], n_ctrl, n_samp, v.ndim, device, v.dtype
                )
                ah_ctrl, ah_flat = _resolve_sampling_bound(
                    bounds[1], n_ctrl, n_samp, v.ndim, device, v.dtype
                )
                mean_aux[k] = _clamp_optional(v, al_ctrl, ah_ctrl)
                aux_bounds_resolved[k] = (al_flat, ah_flat)

        param_tail_shape = tuple(mean_params.shape[1:])
        gen = self._ensure_generator(device)

        # Precompute DIAL-MPC horizon-level knot decay vector when params are (N, K, ...).
        horizon_scale: torch.Tensor | None = None
        if (
            cfg.algorithm == "dial"
            and mean_params.ndim >= 3
            and mean_params.shape[1] > 1
        ):
            k_len = int(mean_params.shape[1])
            k_idx = torch.arange(k_len, device=device, dtype=dtype)
            h_vec = cfg.horizon_anneal ** (
                (float(k_len - 1) - k_idx) / float(k_len - 1)
            )
            horizon_scale = h_vec.view((1, 1, k_len) + (1,) * (mean_params.ndim - 2))

        best_cost = torch.full((n_ctrl,), float("inf"), dtype=dtype, device=device)
        elite_params = mean_params.clone()
        elite_aux = {k: v.clone() for k, v in mean_aux.items()}
        elite_controls: torch.Tensor | None = None
        elite_metrics: dict[str, torch.Tensor] = {}
        any_valid_ever = torch.zeros((n_ctrl,), dtype=torch.bool, device=device)

        env_arange = torch.arange(n_ctrl, device=device, dtype=torch.long)

        for r in range(rounds):
            traj_scale = (cfg.traj_anneal**r) if cfg.algorithm == "dial" else 1.0
            sigma = cfg.noise_std * traj_scale
            eps = torch.randn(
                (n_ctrl, n_samp, *param_tail_shape),
                generator=gen,
                device=device,
                dtype=dtype,
            )
            if cfg.keep_nominal_candidate:
                eps[:, 0] = 0.0
            noise = eps * sigma
            if horizon_scale is not None:
                noise = noise * horizon_scale
            if self._noise_scale is not None:
                noise = noise * self._noise_scale
            if self._noise_mask is not None:
                noise = torch.where(self._noise_mask, noise, torch.zeros_like(noise))

            cand = mean_params.unsqueeze(1) + noise
            cand_flat = _clamp_optional(
                cand.reshape(total_envs, *param_tail_shape), low_exp, high_exp
            )
            cand = cand_flat.view(n_ctrl, n_samp, *param_tail_shape)

            aux_cand: dict[str, torch.Tensor] = {}
            aux_flat: dict[str, torch.Tensor] = {}
            aux_sigma = cfg.aux_noise_std * traj_scale
            for k, mv in mean_aux.items():
                tail = tuple(mv.shape[1:])
                a_eps = torch.randn(
                    (n_ctrl, n_samp, *tail),
                    generator=gen,
                    device=device,
                    dtype=mv.dtype,
                )
                if cfg.keep_nominal_candidate:
                    a_eps[:, 0] = 0.0
                ac = mv.unsqueeze(1) + a_eps * aux_sigma
                al_flat, ah_flat = aux_bounds_resolved[k]
                ac_flat = _clamp_optional(
                    ac.reshape(total_envs, *tail), al_flat, ah_flat
                )
                aux_flat[k] = ac_flat
                aux_cand[k] = ac_flat.view(n_ctrl, n_samp, *tail)

            controls, decoded_aux = problem.decode_controls(cand_flat)
            rollout = self.session.rollout(
                current_state,
                controls,
                horizon_steps=h_steps,
                record_states=cfg.record_states,
                tail_states=cfg.tail_states,
            )
            costs_flat, metrics_flat = problem.evaluate_rollout(
                rollout, decoded_aux, aux_flat
            )
            if costs_flat.shape != (total_envs,):
                raise ValueError(
                    f"evaluate_rollout must return cost of shape ({total_envs},), "
                    f"got {tuple(costs_flat.shape)}."
                )

            valid_flat = rollout.valid.to(
                device=device, dtype=torch.bool
            ) & torch.isfinite(costs_flat)
            costs = costs_flat.view(n_ctrl, n_samp)
            valid = valid_flat.view(n_ctrl, n_samp)
            inf_tensor = torch.full_like(costs, float("inf"))
            safe_costs = torch.where(valid, costs, inf_tensor)
            round_min, round_best_idx = safe_costs.min(dim=1)
            round_valid = torch.isfinite(round_min)
            any_valid_ever = any_valid_ever | round_valid

            # Track global best valid elite across rounds.
            improved = round_valid & (round_min < best_cost)
            best_cost = torch.where(improved, round_min, best_cost)
            round_elite_p = cand[env_arange, round_best_idx]
            elite_params = torch.where(
                improved.view((n_ctrl,) + (1,) * (elite_params.ndim - 1)),
                round_elite_p,
                elite_params,
            )
            for k, ac in aux_cand.items():
                round_elite_a = ac[env_arange, round_best_idx]
                elite_aux[k] = torch.where(
                    improved.view((n_ctrl,) + (1,) * (elite_aux[k].ndim - 1)),
                    round_elite_a,
                    elite_aux[k],
                )

            ctrl_tensor: torch.Tensor | None = None
            if problem.extract_control_tensor is not None:
                ctrl_tensor = problem.extract_control_tensor(controls, decoded_aux)
            elif isinstance(controls, torch.Tensor):
                ctrl_tensor = controls
            if ctrl_tensor is not None:
                c_view = ctrl_tensor.detach().view(
                    n_ctrl, n_samp, *ctrl_tensor.shape[1:]
                )
                round_elite_c = c_view[env_arange, round_best_idx]
                if elite_controls is None:
                    elite_controls = _empty_invalid_like(round_elite_c)
                elite_controls = torch.where(
                    improved.view((n_ctrl,) + (1,) * (elite_controls.ndim - 1)),
                    round_elite_c,
                    elite_controls,
                )

            for mk, mv in metrics_flat.items():
                if (
                    isinstance(mv, torch.Tensor)
                    and mv.ndim >= 1
                    and mv.shape[0] == total_envs
                ):
                    m_view = (
                        mv.detach()
                        .to(device=device)
                        .view(n_ctrl, n_samp, *mv.shape[1:])
                    )
                    round_elite_m = m_view[env_arange, round_best_idx]
                    if mk not in elite_metrics:
                        elite_metrics[mk] = _empty_invalid_like(round_elite_m)
                    elite_metrics[mk] = torch.where(
                        improved.view((n_ctrl,) + (1,) * (elite_metrics[mk].ndim - 1)),
                        round_elite_m,
                        elite_metrics[mk],
                    )

            if cfg.update_rule == "elite":
                mean_params = torch.where(
                    round_valid.view((n_ctrl,) + (1,) * (mean_params.ndim - 1)),
                    round_elite_p,
                    mean_params,
                )
                for k, ac in aux_cand.items():
                    mean_aux[k] = torch.where(
                        round_valid.view((n_ctrl,) + (1,) * (mean_aux[k].ndim - 1)),
                        ac[env_arange, round_best_idx],
                        mean_aux[k],
                    )
            else:
                zero_min = torch.where(
                    round_valid, round_min, torch.zeros_like(round_min)
                )
                delta = torch.where(
                    valid,
                    safe_costs - zero_min.unsqueeze(1),
                    torch.full_like(safe_costs, 1e9),
                )
                logits = -(delta / float(cfg.temperature))
                raw_w = torch.where(
                    valid, torch.exp(logits.clamp(min=-80.0)), torch.zeros_like(logits)
                )
                w_sum = raw_w.sum(dim=1, keepdim=True).clamp(min=1e-12)
                weights = raw_w / w_sum

                w_p = weights.view((n_ctrl, n_samp) + (1,) * len(param_tail_shape))
                weighted_p = (w_p * cand).sum(dim=1)
                mean_params = torch.where(
                    round_valid.view((n_ctrl,) + (1,) * (mean_params.ndim - 1)),
                    weighted_p,
                    mean_params,
                )
                for k, ac in aux_cand.items():
                    w_a = weights.view((n_ctrl, n_samp) + (1,) * (ac.ndim - 2))
                    weighted_a = (w_a * ac).sum(dim=1)
                    mean_aux[k] = torch.where(
                        round_valid.view((n_ctrl,) + (1,) * (mean_aux[k].ndim - 1)),
                        weighted_a,
                        mean_aux[k],
                    )

        # Optionally evaluate the final weighted mean vs elite when elite_fallback is active.
        final_params = mean_params
        final_aux = mean_aux
        final_controls = elite_controls
        final_valid = any_valid_ever.clone()
        final_metrics: dict[str, torch.Tensor] = {
            k: v.clone() for k, v in elite_metrics.items()
        }
        if cfg.update_rule == "weighted":
            # Decode final weighted mean cleanly via the problem's own decoder.
            final_flat = _clamp_optional(
                final_params.repeat_interleave(n_samp, dim=0), low_exp, high_exp
            )
            dec_ctrl, dec_aux = problem.decode_controls(final_flat)
            if problem.extract_control_tensor is not None:
                c_all = problem.extract_control_tensor(dec_ctrl, dec_aux)
                final_controls = c_all.detach()[0::n_samp].clone()
            elif isinstance(dec_ctrl, torch.Tensor):
                final_controls = dec_ctrl.detach()[0::n_samp].clone()

            if cfg.elite_fallback:
                # Verify weighted mean does not degrade beyond elite on non-convex costs.
                check_aux = {
                    k: v.repeat_interleave(n_samp, dim=0) for k, v in final_aux.items()
                }
                check_rollout = self.session.rollout(
                    current_state,
                    dec_ctrl,
                    horizon_steps=h_steps,
                    record_states=cfg.record_states,
                    tail_states=cfg.tail_states,
                )
                check_costs, check_metrics = problem.evaluate_rollout(
                    check_rollout, dec_aux, check_aux
                )
                c0 = check_costs[0::n_samp]
                v0 = check_rollout.valid.to(device=device, dtype=torch.bool)[
                    0::n_samp
                ] & torch.isfinite(c0)
                use_mean = v0 & ((~any_valid_ever) | (c0 <= best_cost))
                use_elite = any_valid_ever & (~use_mean)
                final_valid = any_valid_ever | v0

                final_params = torch.where(
                    use_elite.view((n_ctrl,) + (1,) * (final_params.ndim - 1)),
                    elite_params,
                    final_params,
                )
                for k in final_aux:
                    final_aux[k] = torch.where(
                        use_elite.view((n_ctrl,) + (1,) * (final_aux[k].ndim - 1)),
                        elite_aux[k],
                        final_aux[k],
                    )
                if final_controls is not None and elite_controls is not None:
                    final_controls = torch.where(
                        use_elite.view((n_ctrl,) + (1,) * (final_controls.ndim - 1)),
                        elite_controls,
                        final_controls,
                    )
                best_cost = torch.where(use_mean, c0, best_cost)

                all_metric_keys = set(final_metrics.keys()) | {
                    mk
                    for mk, mv in check_metrics.items()
                    if isinstance(mv, torch.Tensor)
                    and mv.ndim >= 1
                    and mv.shape[0] == total_envs
                }
                for mk in all_metric_keys:
                    cm_raw = check_metrics.get(mk)
                    cm0 = (
                        cm_raw.detach().to(device=device)[0::n_samp]
                        if isinstance(cm_raw, torch.Tensor)
                        and cm_raw.ndim >= 1
                        and cm_raw.shape[0] == total_envs
                        else None
                    )
                    em = final_metrics.get(mk)
                    if cm0 is not None:
                        if em is None:
                            em = _empty_invalid_like(cm0)
                        final_metrics[mk] = torch.where(
                            use_mean.view((n_ctrl,) + (1,) * (em.ndim - 1)),
                            cm0,
                            em,
                        )
                    elif em is not None:
                        final_metrics[mk] = torch.where(
                            use_elite.view((n_ctrl,) + (1,) * (em.ndim - 1)),
                            em,
                            _empty_invalid_like(em),
                        )

        if final_controls is not None:
            final_controls = torch.where(
                final_valid.view((n_ctrl,) + (1,) * (final_controls.ndim - 1)),
                final_controls,
                _empty_invalid_like(final_controls),
            )
        for mk, mv in final_metrics.items():
            final_metrics[mk] = torch.where(
                final_valid.view((n_ctrl,) + (1,) * (mv.ndim - 1)),
                mv,
                _empty_invalid_like(mv),
            )

        self._mean_params = final_params.detach().clone()
        self._mean_aux = {k: v.detach().clone() for k, v in final_aux.items()}
        self._tick += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        action = None if final_controls is None else final_controls[:, 0, :].clone()
        return MPCStepResult(
            action=action,
            planned_controls=final_controls,
            params=self._mean_params.clone(),
            aux_params={k: v.clone() for k, v in self._mean_aux.items()},
            best_cost=best_cost.clone(),
            valid_mask=final_valid,
            metrics=final_metrics,
            elapsed_ms=elapsed_ms,
        )
