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

from __future__ import annotations

import math
from typing import Dict

import torch
from tensordict import TensorDict

from embodichain.learning.rl.utils import AlgorithmCfg, coerce_lr_scheduler_cfg
from embodichain.utils import configclass
from .common import (
    _resolve_training_input_spec,
    _training_transition_view,
    _update_observation_normalization,
    compute_gae,
)
from .base import BaseAlgorithm

__all__ = ["PPO", "PPOCfg", "clipped_policy_loss"]


def clipped_policy_loss(
    logratio: torch.Tensor, advantages: torch.Tensor, clip_coefficient: float
) -> torch.Tensor:
    """Compute the mean negative clipped PPO surrogate.

    The advantage sign selects the active log-ratio bound before exponentiation.
    This avoids overflow on the clipped branch and preserves the unbounded
    penalty for increasing the probability of a negative-advantage action.

    Args:
        logratio: Per-sample log probability under the updated policy minus
            the log probability under the sampling policy.
        advantages: Per-sample advantage estimates.
        clip_coefficient: PPO ratio clipping width around one.

    Returns:
        Scalar policy loss to minimize.
    """
    if clip_coefficient < 0:
        # Keep torch.clamp's previously supported inverted-bound behavior.
        ratio = logratio.exp()
        return -torch.minimum(
            ratio * advantages,
            ratio.clamp(1 - clip_coefficient, 1 + clip_coefficient) * advantages,
        ).mean()
    lower = math.log1p(-clip_coefficient) if clip_coefficient < 1 else -math.inf
    bounded_log_ratio = torch.where(
        advantages >= 0,
        logratio.clamp_max(math.log1p(clip_coefficient)),
        logratio.clamp_min(lower),
    )
    return -(bounded_log_ratio.exp() * advantages).mean()


@configclass
class PPOCfg(AlgorithmCfg):
    """Configuration for the PPO algorithm."""

    n_epochs: int = 10
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    action_bound_coef: float = 0.0
    use_clipped_value_loss: bool = False
    schedule: str = "fixed"
    desired_kl: float | None = None
    minimum_learning_rate: float = 1e-5
    maximum_learning_rate: float = 1e-2
    num_mini_batches: int | None = None
    normalize_advantage_per_mini_batch: bool = False
    auxiliary_coef: float = 0.0


class PPO(BaseAlgorithm[TensorDict]):
    """PPO algorithm consuming TensorDict rollouts."""

    def __init__(self, cfg: PPOCfg, policy):
        if cfg.schedule not in {"fixed", "adaptive"}:
            raise ValueError("PPO schedule must be 'fixed' or 'adaptive'.")
        if cfg.schedule == "adaptive" and (
            cfg.desired_kl is None or cfg.desired_kl <= 0.0
        ):
            raise ValueError("Adaptive PPO requires a positive desired_kl.")
        if (
            cfg.schedule == "adaptive"
            and coerce_lr_scheduler_cfg(cfg.lr_scheduler).name is not None
        ):
            raise ValueError(
                "Adaptive PPO cannot be combined with algorithm.cfg.lr_scheduler."
            )
        if cfg.minimum_learning_rate <= 0.0:
            raise ValueError("minimum_learning_rate must be positive.")
        if cfg.maximum_learning_rate < cfg.minimum_learning_rate:
            raise ValueError(
                "maximum_learning_rate must be greater than or equal to "
                "minimum_learning_rate."
            )
        if cfg.num_mini_batches is not None and cfg.num_mini_batches <= 0:
            raise ValueError("num_mini_batches must be positive when provided.")
        if cfg.action_bound_coef < 0.0:
            raise ValueError("action_bound_coef must be non-negative.")
        if cfg.auxiliary_coef < 0.0:
            raise ValueError("auxiliary_coef must be non-negative.")
        if cfg.auxiliary_coef and not callable(
            getattr(getattr(policy, "module", policy), "auxiliary_loss", None)
        ):
            raise ValueError(
                "auxiliary_coef requires a policy auxiliary_loss implementation."
            )
        if cfg.auxiliary_coef and not getattr(
            getattr(policy, "module", policy), "supports_auxiliary_loss", True
        ):
            raise ValueError(
                "auxiliary_coef requires configured tasks for auxiliary_loss."
            )
        self.cfg = cfg
        self.policy = policy
        self.device = torch.device(cfg.device)
        self._setup_optimization(cfg, policy.parameters())

    def compute_losses(self, batch: TensorDict) -> dict[str, torch.Tensor]:
        """Evaluate the complete PPO objective for one prepared minibatch.

        Args:
            batch: Transition minibatch with the policy's evaluation inputs and
                ``sample_log_prob``, ``return``, ``advantage`` and ``value`` from
                the rollout. Scalar targets have shape ``[batch_size]``.
                Reference likelihoods, returns, values and advantages are
                detached from their source graphs. Advantages are normalized
                here only when ``normalize_advantage_per_mini_batch`` is
                enabled. Otherwise, they are used as supplied; :meth:`update`
                normalizes them over the complete rollout before minibatching.

        Returns:
            Differentiable scalar tensors named ``total``, ``actor``, ``value``,
            ``action_bound``, ``entropy`` and ``auxiliary``. Components are
            unweighted; ``entropy`` is the negative mean entropy. ``total``
            applies the configured coefficients. The value objective has no
            additional factor of one half.

        The policy is evaluated once. This method does not update optimizer,
        learning-rate scheduler or observation-normalization state. Custom
        policy evaluation and auxiliary hooks retain their own side effects.
        """
        input_spec = _resolve_training_input_spec(self.policy)
        targets = self._prepare_loss_targets(
            batch, mutates_inputs=input_spec.mutates_inputs
        )
        policy_module = getattr(self.policy, "module", self.policy)
        eval_batch = policy_module.evaluate_actions(batch)
        return self._compute_losses(batch, eval_batch, *targets)

    def update(self, rollout: TensorDict) -> Dict[str, float]:
        """Update the policy using a collected rollout."""
        # GAE adds fields but does not mutate the collected tensors. A shallow
        # clone isolates those fields without copying the entire GPU rollout.
        rollout = rollout.clone(recurse=False)
        compute_gae(rollout, gamma=self.cfg.gamma, gae_lambda=self.cfg.gae_lambda)
        fields = ("sample_log_prob", "return", "advantage", "value")
        if self.cfg.schedule == "adaptive":
            fields += ("action_mean", "action_std")
        input_spec = _resolve_training_input_spec(self.policy)
        flat_rollout = _training_transition_view(rollout, input_spec, fields)

        if not self.cfg.normalize_advantage_per_mini_batch:
            advantages = flat_rollout["advantage"]
            # Preserve the sample standard deviation for larger batches while
            # using a finite zero variance for a singleton.
            flat_rollout["advantage"] = (advantages - advantages.mean()) / (
                advantages.std(unbiased=advantages.numel() > 1) + 1e-8
            )

        # Match Python scalar accumulation precision without synchronizing each
        # minibatch merely to report metrics.
        total_metrics = torch.zeros(5, dtype=torch.float64, device=self.device)
        total_kl = 0.0
        total_steps = 0

        for _ in range(self.cfg.n_epochs):
            for indices in self._minibatch_indices(flat_rollout.batch_size[0]):
                batch = flat_rollout[indices]
                targets = self._prepare_loss_targets(
                    batch, mutates_inputs=input_spec.mutates_inputs
                )

                policy_module = getattr(self.policy, "module", self.policy)
                eval_batch = policy_module.evaluate_actions(batch)
                kl = self._update_adaptive_learning_rate(batch, eval_batch)
                losses = self._compute_losses(batch, eval_batch, *targets)

                self.optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                self._sync_gradients()
                self._clip_gradients()
                self.optimizer.step()

                bs = batch.batch_size[0]
                total_metrics.add_(
                    torch.stack(
                        (
                            losses["actor"].detach(),
                            losses["value"].detach(),
                            losses["action_bound"].detach(),
                            -losses["entropy"].detach(),
                            losses["auxiliary"].detach(),
                        )
                    ).to(torch.float64),
                    alpha=bs,
                )
                total_kl += kl * bs
                total_steps += bs

        self._step_scheduler()
        _update_observation_normalization(
            self.policy, rollout, input_spec, flat_rollout
        )
        actor, value, action_bound, entropy, auxiliary = (
            total_metrics / max(1, total_steps)
        ).tolist()
        return {
            "actor_loss": actor,
            "value_loss": value,
            "action_bound_loss": action_bound,
            "entropy": entropy,
            "kl": total_kl / max(1, total_steps),
            "learning_rate": self.current_learning_rate(),
            "auxiliary_loss": auxiliary,
        }

    def _prepare_loss_targets(
        self, batch: TensorDict, *, mutates_inputs: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare rollout targets before policy evaluation can mutate inputs."""
        old_logprobs = batch["sample_log_prob"].detach()
        returns = batch["return"].detach()
        old_values = batch["value"].detach()
        if mutates_inputs:
            old_logprobs = old_logprobs.clone()
            returns = returns.clone()
            old_values = old_values.clone()
        advantages = batch["advantage"].detach()
        if self.cfg.normalize_advantage_per_mini_batch:
            advantages = (advantages - advantages.mean()) / (
                advantages.std(unbiased=advantages.numel() > 1) + 1e-8
            )
        elif mutates_inputs:
            advantages = advantages.clone()
        return old_logprobs, returns, advantages, old_values

    def _compute_losses(
        self,
        batch: TensorDict,
        eval_batch: TensorDict,
        old_logprobs: torch.Tensor,
        returns: torch.Tensor,
        advantages: torch.Tensor,
        old_values: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute all loss terms using an existing policy evaluation."""
        actor = clipped_policy_loss(
            eval_batch["sample_log_prob"] - old_logprobs,
            advantages,
            self.cfg.clip_coef,
        )
        value = self._value_loss(eval_batch["value"], returns, old_values)
        action_bound = self._action_bound_loss(eval_batch["action_mean"])
        entropy = -eval_batch["entropy"].mean()
        policy_module = getattr(self.policy, "module", self.policy)
        auxiliary = (
            policy_module.auxiliary_loss(batch, eval_batch)
            if self.cfg.auxiliary_coef
            else actor.new_zeros(())
        )
        if auxiliary.numel() != 1:
            raise ValueError("auxiliary_loss must return a single-element tensor.")
        auxiliary = auxiliary.reshape(())
        total = (
            actor
            + self.cfg.vf_coef * value
            + self.cfg.action_bound_coef * action_bound
            + self.cfg.ent_coef * entropy
            + self.cfg.auxiliary_coef * auxiliary
        )
        return {
            "total": total,
            "actor": actor,
            "value": value,
            "action_bound": action_bound,
            "entropy": entropy,
            "auxiliary": auxiliary,
        }

    def _minibatch_indices(self, total: int) -> tuple[torch.Tensor, ...]:
        """Build a shuffled mini-batch partition without dropping transitions."""
        if self.cfg.num_mini_batches is not None:
            if self.cfg.num_mini_batches > total:
                raise ValueError(
                    "num_mini_batches cannot exceed the rollout transition count."
                )
            permutation = torch.randperm(total, device=self.device)
            return permutation.chunk(self.cfg.num_mini_batches)
        if self.cfg.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        permutation = torch.randperm(total, device=self.device)
        return tuple(
            permutation[start : start + self.cfg.batch_size]
            for start in range(0, total, self.cfg.batch_size)
        )

    def _value_loss(
        self,
        values: torch.Tensor,
        returns: torch.Tensor,
        old_values: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the configured PPO value objective."""
        if not self.cfg.use_clipped_value_loss:
            return torch.nn.functional.mse_loss(values, returns)
        value_delta = (values - old_values).clamp(
            -self.cfg.clip_coef,
            self.cfg.clip_coef,
        )
        clipped_values = old_values + value_delta
        value_losses = (values - returns).square()
        clipped_value_losses = (clipped_values - returns).square()
        return torch.maximum(value_losses, clipped_value_losses).mean()

    @staticmethod
    def _action_bound_loss(action_mean: torch.Tensor) -> torch.Tensor:
        """Penalize policy means outside the normalized action range."""
        above = torch.clamp(action_mean - 1.0, min=0.0).square().mean()
        below = torch.clamp(action_mean + 1.0, max=0.0).square().mean()
        return above + below

    @torch.no_grad()
    def _update_adaptive_learning_rate(
        self,
        batch: TensorDict,
        eval_batch: TensorDict,
    ) -> float:
        """Apply exact diagonal-Gaussian KL scheduling and return mean KL."""
        if self.cfg.schedule != "adaptive":
            return 0.0
        desired_kl = self.cfg.desired_kl
        if desired_kl is None:
            raise RuntimeError("adaptive PPO requires desired_kl")
        for name in ("action_mean", "action_std"):
            if name not in batch.keys():
                raise KeyError(f"adaptive PPO requires rollout field '{name}'")
        old_mean = batch["action_mean"]
        old_std = batch["action_std"].clamp_min(1e-8)
        new_mean = eval_batch["action_mean"]
        new_std = eval_batch["action_std"].clamp_min(1e-8)
        kl = torch.sum(
            torch.log(new_std / old_std)
            + (old_std.square() + (old_mean - new_mean).square())
            / (2.0 * new_std.square())
            - 0.5,
            dim=-1,
        ).mean()
        if isinstance(self.policy, torch.nn.parallel.DistributedDataParallel):
            kl = kl.detach()
            torch.distributed.all_reduce(kl)
            kl.div_(torch.distributed.get_world_size())
        mean_kl = float(kl)
        learning_rate = self.current_learning_rate()
        if mean_kl > desired_kl * 2.0:
            learning_rate = max(
                self.cfg.minimum_learning_rate,
                learning_rate / 1.5,
            )
        elif 0.0 < mean_kl < desired_kl * 0.5:
            learning_rate = min(
                self.cfg.maximum_learning_rate,
                learning_rate * 1.5,
            )
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = learning_rate
        return mean_kl

    def _clip_gradients(self) -> None:
        """Clip actor and critic gradients and reject non-finite updates."""
        policy_module = getattr(self.policy, "module", self.policy)
        parameter_groups = getattr(policy_module, "optimization_parameter_groups", None)
        groups = (
            parameter_groups()
            if parameter_groups is not None
            else (tuple(self.policy.parameters()),)
        )
        try:
            seen: set[int] = set()
            for parameters in groups:
                parameters = tuple(
                    parameter
                    for parameter in dict.fromkeys(parameters)
                    if id(parameter) not in seen
                )
                seen.update(id(parameter) for parameter in parameters)
                if not parameters:
                    continue
                torch.nn.utils.clip_grad_norm_(
                    parameters,
                    self.cfg.max_grad_norm,
                    error_if_nonfinite=True,
                )
        except RuntimeError as exc:
            raise FloatingPointError(
                "PPO update produced non-finite gradients; optimizer step skipped."
            ) from exc
