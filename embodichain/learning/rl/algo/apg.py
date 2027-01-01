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

"""Analytic policy gradients for differentiable environments."""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Dict
from contextlib import AbstractContextManager, nullcontext

import torch

from embodichain.learning.rl.bptt import (
    DifferentiableRolloutChunk,
    EpisodeBoundaryMode,
)
from embodichain.learning.rl.collector import DifferentiableRollout
from embodichain.learning.rl.gradients import BatchedGradientNormStats
from embodichain.learning.rl.utils import AlgorithmCfg
from embodichain.utils import configclass

from .base import BaseAlgorithm, RolloutKind

__all__ = [
    "APG",
    "APGCfg",
    "complete_discounted_return",
    "segmented_discounted_return",
]


def segmented_discounted_return(
    rollout: DifferentiableRollout,
    gamma: float,
) -> torch.Tensor:
    """Compute one discounted return per environment within a rollout segment."""
    if rollout.num_steps == 0:
        raise ValueError("Cannot compute returns for an empty rollout.")
    discount = torch.ones_like(rollout.transitions[0].reward)
    returns = torch.zeros_like(discount)
    for transition in rollout.transitions:
        returns = returns + discount * transition.reward
        continuation_discount = discount * gamma
        discount = torch.where(
            transition.done,
            torch.ones_like(discount),
            continuation_discount,
        )
    return returns


def complete_discounted_return(
    rollout: DifferentiableRollout,
    gamma: float,
    *,
    terminal_value: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-environment returns up to the first terminal transition.

    Unlike segmented TBPTT returns, complete-rollout discounting never restarts
    after ``done``. This excludes rewards emitted by any automatic reset during
    the fixed full horizon. A false ``valid`` masks only the current reward,
    so later valid steps still contribute until the first ``done``.

    Args:
        rollout: Complete graph-preserving trajectory.
        gamma: Per-step discount factor.
        terminal_value: Optional value at the final next state, shaped like
            one reward row. It retains gradients and contributes with discount
            ``gamma**num_steps`` only for valid final rows without a prior or
            current termination or truncation.
            Callers own value estimation and any differentiable soft survival.

    Returns:
        One masked discounted return per environment.

    Raises:
        ValueError: If the rollout is empty or the terminal value has wrong shape.
    """
    if rollout.num_steps == 0:
        raise ValueError("Cannot compute returns for an empty rollout.")
    rewards = rollout.rewards
    discounts = torch.as_tensor(gamma, device=rewards.device, dtype=rewards.dtype) ** (
        torch.arange(rollout.num_steps, device=rewards.device, dtype=rewards.dtype)
    )
    alive_mask = rollout.alive_mask
    returns = (rewards * alive_mask.to(rewards.dtype) * discounts.unsqueeze(-1)).sum(
        dim=0
    )
    if terminal_value is not None:
        if terminal_value.shape != returns.shape:
            raise ValueError("terminal_value must have one value per environment.")
        survives = alive_mask[-1] & ~rollout.transitions[-1].done
        returns = returns + gamma**rollout.num_steps * torch.where(
            survives, terminal_value, torch.zeros_like(terminal_value)
        )
    return returns


@configclass
class APGCfg(AlgorithmCfg):
    """Analytic policy-gradient config.

    ``gamma`` carries across TBPTT segments within an update and restarts after
    done. Complete rollouts stop accumulating rewards after the first done.
    """

    ent_coef: float = 0.0
    skip_nonfinite_updates: bool = True
    max_grad_norm_before_clip: float = 0.0
    fo_desired_kl: float | None = None
    fo_desired_kl_final: float | None = None
    fo_kl_hard_limit: float | None = None
    fo_kl_backtrack_attempts: int = 8
    fo_min_lr: float = 1e-6
    fo_max_lr: float | None = None


class APG(BaseAlgorithm[DifferentiableRollout]):
    """Optimize policy parameters through differentiable rollout rewards."""

    rollout_kind = RolloutKind.DIFFERENTIABLE

    supports_transition_weights = False
    bootstraps_chunks = False

    def __init__(self, cfg: APGCfg, policy: torch.nn.Module) -> None:
        if cfg.max_grad_norm_before_clip < 0.0:
            raise ValueError("max_grad_norm_before_clip cannot be negative.")
        if cfg.fo_desired_kl is not None and cfg.fo_desired_kl <= 0.0:
            raise ValueError("fo_desired_kl must be positive.")
        if cfg.fo_desired_kl_final is not None:
            if cfg.fo_desired_kl_final <= 0.0:
                raise ValueError("fo_desired_kl_final must be positive.")
            if cfg.fo_desired_kl is None:
                raise ValueError("fo_desired_kl_final requires fo_desired_kl.")
        if cfg.fo_kl_hard_limit is not None and cfg.fo_kl_hard_limit <= 0.0:
            raise ValueError("fo_kl_hard_limit must be positive.")
        if (
            isinstance(cfg.fo_kl_backtrack_attempts, bool)
            or not isinstance(cfg.fo_kl_backtrack_attempts, int)
            or cfg.fo_kl_backtrack_attempts < 1
        ):
            raise ValueError("fo_kl_backtrack_attempts must be a positive integer.")
        if cfg.fo_min_lr <= 0.0:
            raise ValueError("fo_min_lr must be positive.")
        if cfg.fo_max_lr is not None and cfg.fo_max_lr < cfg.fo_min_lr:
            raise ValueError("fo_max_lr must be >= fo_min_lr.")
        self.cfg = cfg
        self.policy = policy
        self.device = torch.device(cfg.device)
        self._setup_optimization(
            cfg,
            self._optimization_parameters(),
            modules=self._optimization_modules(),
        )
        self._actor_initial_lrs = tuple(
            float(group["lr"]) for group in self.optimizer.param_groups
        )
        self._update_active = False
        self._update_valid = True
        self._discount: torch.Tensor | None = None
        self._loss_total = 0.0
        self._objective_total = 0.0
        self._entropy_total = 0.0
        self._num_accumulated_steps = 0
        self._action_gradient_stats: list[BatchedGradientNormStats] = []
        self._fo_kl_obs_samples: list[torch.Tensor] = []
        self._fo_kl_total_updates: int = 0
        self._fo_kl_updates_completed: int = 0

    def rollout_context(self) -> AbstractContextManager[None]:
        """Return the model-state context used during graph-preserving collection."""
        return nullcontext()

    def _optimization_parameters(self) -> tuple[torch.nn.Parameter, ...]:
        return tuple(self.policy.parameters())

    def _optimization_modules(self) -> torch.nn.Module:
        return self.policy

    def update(self, rollout: DifferentiableRollout) -> Dict[str, float]:
        """Apply one pathwise-gradient update from a rollout segment."""
        self.begin_update()
        try:
            self.accumulate_segment(rollout)
            return self.finish_update()
        except BaseException:
            self.cancel_update()
            raise

    def begin_update(self) -> None:
        if self._update_active:
            raise RuntimeError("An APG optimizer update is already active.")
        self.optimizer.zero_grad(set_to_none=True)
        self._update_active = True
        self._update_valid = True
        self._discount = None
        self._loss_total = 0.0
        self._objective_total = 0.0
        self._entropy_total = 0.0
        self._num_accumulated_steps = 0
        self._action_gradient_stats = []
        self._fo_kl_obs_samples = []

    def accumulate(self, chunk: DifferentiableRolloutChunk) -> None:
        """Accumulate pathwise gradients from one rollout chunk without stepping.

        This is the unified algorithm accumulation entrypoint decoupled from
        the temporal BPTT strategy.  Episode boundary handling, discount carry,
        return scaling, and gradient accumulation are described by ``chunk``.
        """
        if not self._update_active:
            raise RuntimeError("Call begin_update() before accumulating a rollout.")
        rollout = chunk.rollout
        if rollout.num_steps == 0:
            raise ValueError("APG requires a non-empty differentiable rollout.")
        if chunk.accumulation_scale <= 0.0:
            raise ValueError("accumulation_scale must be positive.")

        if chunk.episode_boundary is EpisodeBoundaryMode.STOP:
            returns = complete_discounted_return(
                rollout, self.cfg.gamma, terminal_value=chunk.terminal_value
            )
            entropy_returns = torch.zeros_like(returns)
            discount = torch.ones_like(returns)
            alive = torch.ones_like(returns, dtype=torch.bool)
            for transition in rollout.transitions:
                if "entropy" in transition.policy_output.keys():
                    entropy_returns = entropy_returns + (
                        discount
                        * transition.policy_output["entropy"]
                        * alive.to(discount.dtype)
                    )
                alive = alive & ~transition.done
                discount = discount * self.cfg.gamma

            # A replay block has the same local objective as a full rollout.
            # Only the discount and survival through prior blocks carry over.
            for prefix in (chunk.initial_discount, chunk.initial_weight):
                if prefix is not None:
                    factor = prefix.to(returns)
                    returns = returns * factor
                    entropy_returns = entropy_returns * factor
        elif chunk.episode_boundary is EpisodeBoundaryMode.RESTART:
            initial_discount = (
                chunk.initial_discount
                if chunk.initial_discount is not None
                else (self._discount if chunk.carry_discount else None)
            )
            returns, entropy_returns, next_discount = self._discounted_terms(
                rollout,
                initial_discount=initial_discount,
            )
            if chunk.terminal_value is not None:
                if chunk.terminal_value.shape != returns.shape:
                    raise ValueError(
                        "terminal_value must have one value per environment."
                    )
                survives = ~rollout.transitions[-1].done
                returns = returns + next_discount * torch.where(
                    survives,
                    chunk.terminal_value,
                    torch.zeros_like(chunk.terminal_value),
                )
            if chunk.carry_discount:
                self._discount = next_discount
        else:
            raise ValueError(
                f"Unsupported episode boundary mode: {chunk.episode_boundary!r}."
            )

        scale = self._validate_objective_scale(chunk.objective_scale, returns)
        objective = (returns * scale).mean() if scale is not None else returns.mean()
        entropy = (
            (entropy_returns * scale).mean()
            if scale is not None
            else entropy_returns.mean()
        )
        base_loss = -objective - self.cfg.ent_coef * entropy
        if chunk.accumulation_scale == 1.0:
            loss = base_loss
            logged_objective = objective
            logged_entropy = entropy
        else:
            loss = base_loss * chunk.accumulation_scale
            logged_objective = objective * chunk.accumulation_scale
            logged_entropy = entropy * chunk.accumulation_scale
        backward_loss = (
            loss if chunk.boundary_loss is None else loss + chunk.boundary_loss
        )
        if rollout.action_gradient_stats is not None:
            rollout.action_gradient_stats.row_loss_scale = float(
                chunk.accumulation_scale
            ) / float(returns.numel())
        if self._fo_kl_enabled():
            self._record_fo_kl_observations(rollout)
        self._accumulate_loss(
            rollout,
            loss=backward_loss,
            objective=logged_objective,
            entropy=logged_entropy,
            logged_loss=loss,
            boundary_adjoints=chunk.boundary_adjoints,
        )

    @staticmethod
    def _validate_objective_scale(
        objective_scale: float | torch.Tensor,
        returns: torch.Tensor,
    ) -> torch.Tensor | None:
        if (
            isinstance(objective_scale, (int, float))
            and not isinstance(objective_scale, bool)
            and float(objective_scale) == 1.0
        ):
            return None
        scale = torch.as_tensor(
            objective_scale,
            dtype=returns.dtype,
            device=returns.device,
        ).detach()
        if scale.ndim > 1 or (scale.ndim == 1 and scale.shape != returns.shape):
            raise ValueError(
                "objective_scale must be scalar or have one value per environment."
            )
        if not bool(torch.isfinite(scale).all()):
            raise ValueError("objective_scale must contain only finite values.")
        return scale

    def accumulate_segment(self, rollout: DifferentiableRollout) -> None:
        """Accumulate gradients from one TBPTT segment without stepping the optimizer."""
        self.accumulate(
            DifferentiableRolloutChunk(
                rollout=rollout,
                episode_boundary=EpisodeBoundaryMode.RESTART,
                carry_discount=True,
                objective_scale=1.0,
                accumulation_scale=1.0,
            )
        )

    def accumulate_complete_rollout(
        self,
        rollout: DifferentiableRollout,
        *,
        objective_scale: float | torch.Tensor = 1.0,
        accumulation_scale: float = 1.0,
        terminal_value: torch.Tensor | None = None,
    ) -> None:
        """Accumulate one independent full-horizon rollout.

        Args:
            rollout: Complete graph-preserving trajectory.
            objective_scale: Scalar or per-environment return multiplier.
            accumulation_scale: Loss multiplier, normally reciprocal to the
                number of independent rollout microbatches in one update.
            terminal_value: Optional graph-connected final-state value. Hard
                terminal/truncated rows do not bootstrap; see
                :func:`complete_discounted_return`. Value fitting and freezing
                estimator weights remain the caller's responsibility.

        Raises:
            RuntimeError: If no APG update is active.
            ValueError: If the rollout, scaling, or accumulation factor is invalid.
        """
        self.accumulate(
            DifferentiableRolloutChunk(
                rollout=rollout,
                episode_boundary=EpisodeBoundaryMode.STOP,
                carry_discount=False,
                objective_scale=objective_scale,
                accumulation_scale=accumulation_scale,
                terminal_value=terminal_value,
            )
        )

    def _accumulate_loss(
        self,
        rollout: DifferentiableRollout,
        *,
        loss: torch.Tensor,
        objective: torch.Tensor,
        entropy: torch.Tensor,
        logged_loss: torch.Tensor | None = None,
        boundary_adjoints: tuple[tuple[torch.Tensor, torch.Tensor], ...] = (),
    ) -> None:
        """Validate and backpropagate one contribution to the active update."""
        scalars = (
            loss.detach(),
            objective.detach(),
            entropy.detach(),
            (logged_loss if logged_loss is not None else loss).detach(),
        )
        if loss.is_cuda and all(value.device == loss.device for value in scalars):
            # Read reporting scalars at the existing pre-backward safety boundary.
            loss_value, objective_value, entropy_value, reported = (
                torch.stack(scalars).cpu().tolist()
            )
        else:
            loss_value, objective_value, entropy_value, reported = map(float, scalars)
        self._loss_total += reported
        self._objective_total += objective_value
        self._entropy_total += entropy_value
        self._num_accumulated_steps += rollout.num_steps
        if rollout.action_gradient_stats is not None:
            self._action_gradient_stats.append(rollout.action_gradient_stats)

        loss_is_finite = math.isfinite(loss_value)
        if not loss_is_finite and not self.cfg.skip_nonfinite_updates:
            raise FloatingPointError("APG produced a non-finite loss.")

        # Backward is also the lifecycle boundary for custom differentiable
        # simulator steps. Invoke it even when this accumulation window is
        # already invalid so every rollout can release its retained graph/tape.
        if boundary_adjoints:
            outputs: list[torch.Tensor] = []
            grad_outputs: list[torch.Tensor] = []
            if loss.requires_grad:
                outputs.append(loss)
                grad_outputs.append(torch.ones_like(loss))
            for out, grad in boundary_adjoints:
                if out.requires_grad:
                    outputs.append(out)
                    grad_outputs.append(
                        grad.detach().to(dtype=out.dtype, device=out.device)
                    )
            if outputs:
                torch.autograd.backward(outputs, grad_outputs)
        else:
            loss.backward()
        gradients = [
            parameter.grad
            for parameter in self._optimization_parameters()
            if parameter.grad is not None
        ]
        if (
            len(gradients) > 1
            and gradients[0].is_cuda
            and all(
                type(gradient) is torch.Tensor
                and gradient.layout == torch.strided
                and gradient.device == gradients[0].device
                for gradient in gradients
            )
        ):
            # Every segment must reject non-finite gradients before the next one.
            gradients_are_finite = bool(
                torch.stack(
                    [torch.isfinite(gradient).all() for gradient in gradients]
                ).all()
            )
        else:
            gradients_are_finite = all(
                bool(torch.isfinite(gradient).all()) for gradient in gradients
            )
        if not loss_is_finite or not gradients_are_finite or not self._update_valid:
            if not self.cfg.skip_nonfinite_updates:
                raise FloatingPointError("APG produced a non-finite policy gradient.")
            self._update_valid = False
            self.optimizer.zero_grad(set_to_none=True)
            return

    def finish_update(self) -> Dict[str, float]:
        """Clip gradients and apply one optimizer step."""
        if not self._update_active:
            raise RuntimeError("Call begin_update() before finishing an update.")
        if self._num_accumulated_steps == 0:
            raise RuntimeError("Cannot finish an APG update without any segments.")

        parameters = self._optimization_parameters()
        if not self._update_valid:
            metrics = self._accumulated_metrics(
                grad_norm=float("nan"),
                skipped_update=1.0,
                skipped_excessive_gradient=0.0,
            )
            self._update_active = False
            return metrics
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                parameters,
                self.cfg.max_grad_norm,
            ).detach()
        )
        excessive_gradient = not math.isfinite(grad_norm) or (
            self.cfg.max_grad_norm_before_clip > 0.0
            and grad_norm > self.cfg.max_grad_norm_before_clip
        )
        # A zero gradient still moves Adam's momentum. Only suppress it if
        # clipping discarded every action adjoint and there is no other signal
        # (e.g. entropy). Keep ordinary zero gradients and mixed batches valid.
        dropped_all = False
        if grad_norm == 0.0 and self._action_gradient_stats:
            rows = sum(s.rows for s in self._action_gradient_stats)
            dropped = sum(s.dropped_rows for s in self._action_gradient_stats)
            dropped_all = bool((rows > 0) & (dropped == rows))
        if excessive_gradient or dropped_all:
            self.optimizer.zero_grad(set_to_none=True)
            if dropped_all and not self.cfg.skip_nonfinite_updates:
                raise FloatingPointError(
                    "APG discarded all non-finite action adjoints."
                )
            metrics = self._accumulated_metrics(
                grad_norm=grad_norm,
                skipped_update=1.0,
                skipped_excessive_gradient=float(excessive_gradient),
            )
            self._update_active = False
            return metrics
        self._after_gradient_clip()
        fo_kl_metrics: dict[str, float] = {}
        actor_obs = (
            self._consume_fo_kl_observations() if self._fo_kl_enabled() else None
        )
        if actor_obs is not None:
            pre_mean, pre_std = self._sample_actor_mean_std(actor_obs)
            before_params, before_opt = (
                self._snapshot_fo_actor_state()
                if self.cfg.fo_kl_hard_limit is not None
                else (None, None)
            )
            self.optimizer.step()
            self._step_scheduler()
            fo_kl_metrics = self._finish_fo_kl_control(
                actor_obs,
                pre_mean,
                pre_std,
                before_params,
                before_opt,
            )
        else:
            self.optimizer.step()
            self._step_scheduler()
        metrics = self._accumulated_metrics(
            grad_norm=grad_norm,
            skipped_update=0.0,
            skipped_excessive_gradient=0.0,
        )
        metrics.update(fo_kl_metrics)
        self._update_active = False
        return metrics

    def _fo_kl_enabled(self) -> bool:
        return (
            self.cfg.fo_desired_kl is not None or self.cfg.fo_kl_hard_limit is not None
        )

    @torch.no_grad()
    def _record_fo_kl_observations(
        self, rollout: DifferentiableRollout, *, max_samples: int = 2048
    ) -> None:
        collected = sum(t.shape[0] for t in self._fo_kl_obs_samples)
        if collected >= max_samples:
            return
        for step in rollout.transitions:
            obs = (
                step.policy_output["obs"]
                if "obs" in step.policy_output.keys()
                else step.observation
            )
            if not isinstance(obs, torch.Tensor) or obs.ndim < 2:
                continue
            remaining = max_samples - collected
            if remaining <= 0:
                break
            chunk = obs[:remaining].detach()
            self._fo_kl_obs_samples.append(chunk)
            collected += chunk.shape[0]

    def _consume_fo_kl_observations(self) -> torch.Tensor | None:
        if not self._fo_kl_obs_samples:
            return None
        obs = (
            self._fo_kl_obs_samples[0]
            if len(self._fo_kl_obs_samples) == 1
            else torch.cat(self._fo_kl_obs_samples, dim=0)
        )
        self._fo_kl_obs_samples = []
        return obs

    @torch.no_grad()
    def _sample_actor_mean_std(
        self, actor_obs: torch.Tensor, *, max_samples: int = 2048
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if actor_obs.shape[0] == 0:
            return None, None
        sample = actor_obs[:max_samples]
        if callable(getattr(self.policy, "_distribution", None)):
            dist = self.policy._distribution(sample)
            return getattr(dist, "mean", None), getattr(dist, "stddev", None)
        return None, None

    @torch.no_grad()
    def _measure_actor_kl(
        self,
        actor_obs: torch.Tensor,
        pre_mean: torch.Tensor | None,
        pre_std: torch.Tensor | None,
    ) -> float | None:
        if pre_mean is None or pre_std is None or actor_obs.shape[0] == 0:
            return None
        post_mean, post_std = self._sample_actor_mean_std(
            actor_obs, max_samples=pre_mean.shape[0]
        )
        if post_mean is None or post_std is None:
            return None
        os = pre_std.clamp_min(1e-8)
        ns = post_std.clamp_min(1e-8)
        kl_t = torch.sum(
            torch.log(ns / os)
            + (os.square() + (pre_mean - post_mean).square()) / (2.0 * ns.square())
            - 0.5,
            dim=-1,
        ).mean()
        if not bool(torch.isfinite(kl_t)):
            return None
        return float(kl_t)

    @torch.no_grad()
    def _snapshot_fo_actor_state(
        self,
    ) -> tuple[list[torch.Tensor], dict[int, dict[str, Any]]]:
        params = self._optimization_parameters()
        before_params = [p.detach().clone() for p in params]
        before_opt: dict[int, dict[str, Any]] = {}
        for idx, p in enumerate(params):
            st = self.optimizer.state.get(p)
            if isinstance(st, dict) and st:
                before_opt[idx] = {
                    k: (
                        v.detach().clone()
                        if isinstance(v, torch.Tensor)
                        else deepcopy(v)
                    )
                    for k, v in st.items()
                }
        return before_params, before_opt

    @torch.no_grad()
    def _restore_fo_actor_state(
        self,
        before_params: list[torch.Tensor],
        before_opt: dict[int, dict[str, Any]],
    ) -> None:
        params = self._optimization_parameters()
        for p, old in zip(params, before_params, strict=True):
            p.copy_(old)
        for idx, p in enumerate(params):
            saved = before_opt.get(idx)
            if saved is None:
                self.optimizer.state.pop(p, None)
                continue
            cur = self.optimizer.state.get(p)
            if not isinstance(cur, dict):
                self.optimizer.state[p] = {
                    k: (v.clone() if isinstance(v, torch.Tensor) else deepcopy(v))
                    for k, v in saved.items()
                }
            else:
                for k, v in saved.items():
                    if (
                        k in cur
                        and isinstance(cur[k], torch.Tensor)
                        and isinstance(v, torch.Tensor)
                    ):
                        cur[k].copy_(v)
                    else:
                        cur[k] = (
                            v.clone() if isinstance(v, torch.Tensor) else deepcopy(v)
                        )

    def bind_schedule(self, *, total_updates: int) -> None:
        """Bind LR and optional FO KL annealing schedules from the update budget."""
        super().bind_schedule(total_updates=total_updates)
        if self._restart_schedule or self._fo_kl_total_updates <= 0:
            self._fo_kl_total_updates = int(total_updates)
            if self._restart_schedule:
                self._fo_kl_updates_completed = 0

    def current_fo_desired_kl(self) -> float | None:
        """Return the active FO KL target, applying cosine annealing when configured."""
        start = self.cfg.fo_desired_kl
        if start is None:
            return None
        end = self.cfg.fo_desired_kl_final
        if end is None or self._fo_kl_total_updates <= 0:
            return float(start)
        frac = min(
            1.0,
            float(self._fo_kl_updates_completed) / float(self._fo_kl_total_updates),
        )
        return float(end) + 0.5 * (float(start) - float(end)) * (
            1.0 + math.cos(math.pi * frac)
        )

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["fo_kl_total_updates"] = int(self._fo_kl_total_updates)
        state["fo_kl_updates_completed"] = int(self._fo_kl_updates_completed)
        return state

    def load_state_dict(
        self, state: dict[str, Any], *, resume_scheduler: str = "restore"
    ) -> None:
        super().load_state_dict(state, resume_scheduler=resume_scheduler)
        if resume_scheduler == "restart":
            self._fo_kl_total_updates = 0
            self._fo_kl_updates_completed = 0
        else:
            self._fo_kl_total_updates = int(state.get("fo_kl_total_updates", 0))
            self._fo_kl_updates_completed = int(state.get("fo_kl_updates_completed", 0))

    @torch.no_grad()
    def _set_fo_learning_rate(self, lr: float) -> None:
        """Update primary FO LR while preserving configured multi-group LR ratios."""
        base_lrs = self._actor_initial_lrs
        if (
            len(base_lrs) == len(self.optimizer.param_groups)
            and len(base_lrs) > 1
            and base_lrs[0] > 0.0
        ):
            base0 = base_lrs[0]
            for group, base_lr in zip(
                self.optimizer.param_groups, base_lrs, strict=True
            ):
                group["lr"] = lr if base_lr == base0 else lr * (base_lr / base0)
        else:
            for group in self.optimizer.param_groups:
                group["lr"] = lr

    @torch.no_grad()
    def _adapt_fo_learning_rate_from_kl(
        self,
        kl_val: float | None,
        *,
        backtracked: bool = False,
        rejected: bool = False,
    ) -> None:
        min_lr = float(self.cfg.fo_min_lr)
        lr = float(self.optimizer.param_groups[0]["lr"])
        if rejected:
            self._set_fo_learning_rate(max(min_lr, lr * 0.5))
            return
        desired_kl = self.current_fo_desired_kl()
        if desired_kl is None:
            if backtracked:
                self._set_fo_learning_rate(max(min_lr, lr / 1.5))
            return
        if kl_val is None:
            return
        max_lr = (
            float(self.cfg.fo_max_lr)
            if self.cfg.fo_max_lr is not None
            else float(self._actor_initial_lrs[0])
        )
        if backtracked or kl_val > desired_kl * 2.0:
            lr = max(min_lr, lr / 1.5)
        elif 0.0 < kl_val < desired_kl * 0.5:
            lr = min(max_lr, lr * 1.2)
        self._set_fo_learning_rate(lr)

    @torch.no_grad()
    def _finish_fo_kl_control(
        self,
        actor_obs: torch.Tensor | None,
        pre_mean: torch.Tensor | None,
        pre_std: torch.Tensor | None,
        before_params: list[torch.Tensor] | None = None,
        before_opt: dict[int, dict[str, Any]] | None = None,
    ) -> dict[str, float]:
        """Enforce optional hard KL backtracking and adapt FO learning rate."""
        out: dict[str, float] = {}
        hard_limit = self.cfg.fo_kl_hard_limit
        if actor_obs is None or pre_mean is None or pre_std is None:
            return out

        kl_val = self._measure_actor_kl(actor_obs, pre_mean, pre_std)
        if (
            hard_limit is not None
            and before_params is not None
            and before_opt is not None
        ):
            limit = float(hard_limit)
            attempts = int(self.cfg.fo_kl_backtrack_attempts)
            accepted_scale = 0.0
            if kl_val is not None and 0.0 <= kl_val <= limit:
                accepted_scale = 1.0
            else:
                params = self._optimization_parameters()
                for attempt in range(1, attempts + 1):
                    for p, old in zip(params, before_params, strict=True):
                        p.lerp_(old, 0.5)
                    kl_val = self._measure_actor_kl(actor_obs, pre_mean, pre_std)
                    if kl_val is not None and 0.0 <= kl_val <= limit:
                        accepted_scale = 2.0 ** (-attempt)
                        break
            rejected = accepted_scale == 0.0
            if rejected:
                self._restore_fo_actor_state(before_params, before_opt)
                kl_val = 0.0
            self._adapt_fo_learning_rate_from_kl(
                kl_val,
                backtracked=(0.0 < accepted_scale < 1.0),
                rejected=rejected,
            )
            out["fo_kl"] = float(kl_val if kl_val is not None else 0.0)
            out["fo_kl_backtrack_scale"] = float(accepted_scale)
            out["fo_kl_rejected"] = 1.0 if rejected else 0.0
            self._fo_kl_updates_completed += 1
            return out

        if self.cfg.fo_desired_kl is not None:
            self._adapt_fo_learning_rate_from_kl(kl_val)
            out["fo_kl"] = float(kl_val if kl_val is not None else 0.0)
        self._fo_kl_updates_completed += 1
        return out

    @torch.no_grad()
    def _adapt_fo_learning_rate(
        self,
        actor_obs: torch.Tensor,
        pre_mean: torch.Tensor | None,
        pre_std: torch.Tensor | None,
    ) -> float:
        res = self._finish_fo_kl_control(actor_obs, pre_mean, pre_std)
        return float(res.get("fo_kl", 0.0))

    def _after_gradient_clip(self) -> None:
        """Apply algorithm-specific gradient transforms after norm validation."""

    def cancel_update(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        self._update_active = False
        self._action_gradient_stats = []
        self._fo_kl_obs_samples = []

    def _discounted_terms(
        self,
        rollout: DifferentiableRollout,
        initial_discount: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        discount = (
            torch.ones_like(rollout.transitions[0].reward)
            if initial_discount is None
            else initial_discount
        )
        returns = torch.zeros_like(discount)
        entropy_returns = torch.zeros_like(discount)
        for transition in rollout.transitions:
            returns = returns + discount * transition.reward
            if "entropy" in transition.policy_output.keys():
                entropy_returns = (
                    entropy_returns + discount * transition.policy_output["entropy"]
                )
            discount = torch.where(
                transition.done,
                torch.ones_like(discount),
                discount * self.cfg.gamma,
            )
        return returns, entropy_returns, discount

    def _accumulated_metrics(
        self,
        *,
        grad_norm: float,
        skipped_update: float,
        skipped_excessive_gradient: float,
    ) -> Dict[str, float]:
        metrics = {
            "loss": self._loss_total,
            "objective": self._objective_total,
            "entropy": self._entropy_total,
            "grad_norm": grad_norm,
            "skipped_update": skipped_update,
            "skipped_excessive_gradient": skipped_excessive_gradient,
            "learning_rate": self.current_learning_rate(),
        }
        if self._action_gradient_stats:
            fields = [
                (
                    stats.rows,
                    stats.finite_rows,
                    stats.norm_sum,
                    stats.norm_max,
                    stats.clipped_rows,
                    stats.nonfinite_rows,
                    stats.dropped_rows,
                )
                for stats in self._action_gradient_stats
            ]
            scalars = [value for values in fields for value in values]
            if scalars[0].is_cuda and all(
                value.device == scalars[0].device for value in scalars
            ):
                # Hooks have finished. Transfer once, retaining the original
                # Python sum/max order and precision across rollout segments.
                values = torch.stack(scalars).cpu().tolist()
                snapshots = [
                    values[index : index + 7] for index in range(0, len(values), 7)
                ]
            else:
                snapshots = [list(map(float, values)) for values in fields]
            rows = sum(values[0] for values in snapshots)
            finite_rows = sum(values[1] for values in snapshots)
            metrics.update(
                {
                    "action_adjoint_preclip_mean_norm": (
                        sum(values[2] for values in snapshots) / finite_rows
                        if finite_rows > 0.0
                        else 0.0
                    ),
                    "action_adjoint_preclip_max_norm": max(
                        values[3] for values in snapshots
                    ),
                    "action_adjoint_clipped_fraction": (
                        sum(values[4] for values in snapshots) / rows
                        if rows > 0.0
                        else 0.0
                    ),
                    "action_adjoint_dropped_rows": sum(
                        values[6] for values in snapshots
                    ),
                    "action_adjoint_nonfinite_fraction": (
                        sum(values[5] for values in snapshots) / rows
                        if rows > 0.0
                        else 0.0
                    ),
                }
            )
        return metrics
