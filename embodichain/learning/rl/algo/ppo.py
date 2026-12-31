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


def _uses_builtin_normalizers(policy_module: torch.nn.Module) -> bool:
    """Check that live actor/critic normalizers are built-in non-mutating transforms."""
    from embodichain.learning.models import EmpiricalNormalizer
    from embodichain.learning.rl.policies.temporal import TemporalObservationNormalizer

    if getattr(policy_module, "_custom_normalization", False):
        return False
    for attr in ("actor_obs_normalizer", "critic_obs_normalizer"):
        norm = getattr(policy_module, attr, None)
        if norm is None or norm._forward_hooks or norm._forward_pre_hooks:
            return False
        norm_type = type(norm)
        if norm_type is torch.nn.Identity:
            if getattr(norm.forward, "__func__", None) is not torch.nn.Identity.forward:
                return False
        elif norm_type is EmpiricalNormalizer:
            if (
                getattr(norm.forward, "__func__", None)
                is not EmpiricalNormalizer.forward
                or getattr(norm.update, "__func__", None)
                is not EmpiricalNormalizer.update
            ):
                return False
        elif norm_type is TemporalObservationNormalizer:
            if (
                getattr(norm.forward, "__func__", None)
                is not TemporalObservationNormalizer.forward
                or getattr(norm.update, "__func__", None)
                is not EmpiricalNormalizer.update
            ):
                return False
        else:
            return False
    return True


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
    compile_update: bool = False
    """Compile the standard ActorCritic minibatch loss and CUDA GAE scan with ``torch.compile``."""
    amp_dtype: str | None = None
    """Optional CUDA execution precision for learner forwards (``None``, ``'tf32'``, or ``'bf16'``)."""


class PPO(BaseAlgorithm[TensorDict]):
    """PPO algorithm consuming TensorDict rollouts."""

    def __init__(self, cfg: PPOCfg, policy):
        if not isinstance(cfg.compile_update, bool):
            raise TypeError("PPO compile_update must be a boolean.")
        if cfg.amp_dtype not in {None, "bf16", "tf32"}:
            raise ValueError("PPO amp_dtype must be None, 'bf16', or 'tf32'.")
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
        self._setup_optimization(cfg, policy.parameters(), modules=policy)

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
        compute_gae(
            rollout,
            gamma=self.cfg.gamma,
            gae_lambda=self.cfg.gae_lambda,
            compile_scan=self.cfg.compile_update,
        )
        fields = ("sample_log_prob", "return", "advantage", "value")
        if self.cfg.schedule == "adaptive":
            fields += ("action_mean", "action_std")
        input_spec = _resolve_training_input_spec(self.policy)
        policy_module = getattr(self.policy, "module", self.policy)
        allow_zero_copy = _uses_builtin_normalizers(policy_module) and (
            self.cfg.compile_update
            or self.cfg.amp_dtype is not None
            or rollout.device.type == "cuda"
        )
        flat_rollout = _training_transition_view(
            rollout, input_spec, fields, allow_zero_copy=allow_zero_copy
        )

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

        if self._can_use_fast_actor_critic_step(input_spec):
            total_kl, total_steps = self._run_fast_actor_critic_epochs(
                flat_rollout, total_metrics
            )
        else:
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
        self._set_learning_rate(learning_rate)
        return mean_kl

    def _set_learning_rate(self, learning_rate: float) -> None:
        """Update primary LR while preserving configured multi-group LR ratios."""
        base_lrs = getattr(self, "_configured_group_lrs", ())
        if (
            len(base_lrs) == len(self.optimizer.param_groups)
            and len(base_lrs) > 1
            and base_lrs[0] > 0.0
        ):
            base0 = base_lrs[0]
            for param_group, base_lr in zip(
                self.optimizer.param_groups, base_lrs, strict=True
            ):
                param_group["lr"] = (
                    learning_rate
                    if base_lr == base0
                    else learning_rate * (base_lr / base0)
                )
        else:
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = learning_rate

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

    def _can_use_fast_actor_critic_step(self, input_spec) -> bool:
        from embodichain.learning.rl.policies.actor_critic import ActorCritic

        if not (
            self.cfg.compile_update
            or self.cfg.amp_dtype is not None
            or self.device.type == "cuda"
        ):
            return False
        if self.cfg.auxiliary_coef or input_spec.mutates_inputs:
            return False
        policy_module = getattr(self.policy, "module", self.policy)
        if (
            type(policy_module) is not ActorCritic
            or policy_module._auxiliary_tasks
            or not _uses_builtin_normalizers(policy_module)
        ):
            return False
        return (
            getattr(policy_module.evaluate_actions, "__func__", None)
            is ActorCritic.evaluate_actions
            and getattr(policy_module._critic_observation, "__func__", None)
            is ActorCritic._critic_observation
            and getattr(policy_module._distribution, "__func__", None)
            is ActorCritic._distribution
            and getattr(policy_module._actor_outputs, "__func__", None)
            is ActorCritic._actor_outputs
            and getattr(policy_module._value, "__func__", None) is ActorCritic._value
        )

    def _get_fast_forward_loss_fn(self):
        policy_module = getattr(self.policy, "module", self.policy)
        cache_key = (
            id(policy_module),
            id(policy_module.actor),
            id(policy_module.critic),
            id(policy_module.actor_obs_normalizer),
            id(policy_module.critic_obs_normalizer),
            self.cfg.compile_update,
            self.cfg.amp_dtype,
            self.cfg.clip_coef,
            self.cfg.vf_coef,
            self.cfg.ent_coef,
            self.cfg.action_bound_coef,
            self.cfg.use_clipped_value_loss,
            self.cfg.normalize_advantage_per_mini_batch,
            self.cfg.schedule,
            policy_module.action_std_range,
        )
        cached = getattr(self, "_cached_fast_loss_entry", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        use_bf16 = (
            self.cfg.amp_dtype == "bf16"
            and self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )
        clip_coef = self.cfg.clip_coef
        vf_coef = self.cfg.vf_coef
        ent_coef = self.cfg.ent_coef
        ab_coef = self.cfg.action_bound_coef
        clipped_vf = self.cfg.use_clipped_value_loss
        norm_mb = self.cfg.normalize_advantage_per_mini_batch
        is_adaptive = self.cfg.schedule == "adaptive"
        lower_std, upper_std = policy_module.action_std_range
        log_lower = math.log(lower_std)
        log_upper = math.log(upper_std)
        log_sqrt_2pi = math.log(math.sqrt(2.0 * math.pi))
        half_log_2pi_e = 0.5 + log_sqrt_2pi

        def forward_loss_kl(
            actor_obs: torch.Tensor,
            critic_obs: torch.Tensor,
            action: torch.Tensor,
            old_logprobs: torch.Tensor,
            returns: torch.Tensor,
            advantages: torch.Tensor,
            old_values: torch.Tensor,
            old_mean: torch.Tensor,
            old_std: torch.Tensor,
        ):
            norm_a = policy_module.actor_obs_normalizer(actor_obs)
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16
            ):
                new_mean = policy_module.actor(norm_a).float()
            norm_c = policy_module.critic_obs_normalizer(critic_obs)
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16
            ):
                values = policy_module.critic(norm_c).squeeze(-1).float()

            log_std = policy_module.log_std.clamp(log_lower, log_upper)
            new_std = log_std.exp()
            var = new_std.square()
            new_logprob = (
                -((action - new_mean) ** 2) / (2.0 * var) - log_std - log_sqrt_2pi
            ).sum(dim=-1)
            entropy_vec = (log_std + half_log_2pi_e).sum(dim=-1)

            if norm_mb:
                advantages = (advantages - advantages.mean()) / (
                    advantages.std(unbiased=advantages.numel() > 1) + 1e-8
                )

            actor_loss = clipped_policy_loss(
                new_logprob - old_logprobs, advantages, clip_coef
            )
            if clipped_vf:
                v_delta = (values - old_values).clamp(-clip_coef, clip_coef)
                v_clipped = old_values + v_delta
                value_loss = torch.maximum(
                    (values - returns).square(), (v_clipped - returns).square()
                ).mean()
            else:
                value_loss = torch.nn.functional.mse_loss(values, returns)

            if ab_coef > 0.0:
                action_bound = (
                    torch.clamp(new_mean - 1.0, min=0.0).square().mean()
                    + torch.clamp(new_mean + 1.0, max=0.0).square().mean()
                )
                weighted_action_bound = ab_coef * action_bound
            else:
                detached_mean = new_mean.detach()
                action_bound = (
                    torch.clamp(detached_mean - 1.0, min=0.0).square().mean()
                    + torch.clamp(detached_mean + 1.0, max=0.0).square().mean()
                )
                weighted_action_bound = 0.0

            neg_entropy = -entropy_vec.mean()
            aux_zero = actor_loss.new_zeros(())
            total = (
                actor_loss
                + vf_coef * value_loss
                + weighted_action_bound
                + ent_coef * neg_entropy
            )

            if is_adaptive:
                o_std = old_std.clamp_min(1e-8)
                n_std = new_std.clamp_min(1e-8).unsqueeze(0)
                kl = (
                    (
                        torch.log(n_std / o_std)
                        + (o_std.square() + (old_mean - new_mean).square())
                        / (2.0 * n_std.square())
                        - 0.5
                    )
                    .sum(dim=-1)
                    .mean()
                )
            else:
                kl = actor_loss.new_zeros(())

            metrics = torch.stack(
                (
                    actor_loss.detach(),
                    value_loss.detach(),
                    action_bound.detach(),
                    -neg_entropy.detach(),
                    aux_zero,
                )
            ).to(torch.float64)
            return total, metrics, kl.detach()

        if self.cfg.compile_update:
            fn = torch.compile(forward_loss_kl)
        else:
            fn = forward_loss_kl
        self._cached_fast_loss_entry = (cache_key, fn)
        return fn

    def _run_fast_actor_critic_epochs(
        self, flat_rollout: TensorDict, total_metrics: torch.Tensor
    ) -> tuple[float, int]:
        policy_module = getattr(self.policy, "module", self.policy)
        fn = self._get_fast_forward_loss_fn()
        obs_all = flat_rollout["obs"]
        critic_obs_all = (
            flat_rollout["critic_obs"]
            if policy_module.uses_separate_critic_obs
            else obs_all
        )
        act_all = flat_rollout["action"]
        old_lp_all = flat_rollout["sample_log_prob"].detach()
        ret_all = flat_rollout["return"].detach()
        adv_all = flat_rollout["advantage"].detach()
        old_val_all = flat_rollout["value"].detach()
        is_adaptive = self.cfg.schedule == "adaptive"
        if is_adaptive:
            for name in ("action_mean", "action_std"):
                if name not in flat_rollout.keys():
                    raise KeyError(f"adaptive PPO requires rollout field '{name}'")
            old_mean_all = flat_rollout["action_mean"].detach()
            old_std_all = flat_rollout["action_std"].detach()
        else:
            dummy = obs_all.new_empty((1, 1))
            old_mean_all = dummy
            old_std_all = dummy

        raw_groups = policy_module.optimization_parameter_groups()
        seen: set[int] = set()
        cached_param_groups: list[tuple[torch.nn.Parameter, ...]] = []
        for grp in raw_groups:
            dedup = tuple(p for p in dict.fromkeys(grp) if id(p) not in seen)
            seen.update(id(p) for p in dedup)
            if dedup:
                cached_param_groups.append(dedup)

        total_n = obs_all.shape[0]
        kl_accum = torch.zeros((), dtype=torch.float64, device=self.device)
        total_steps = 0
        is_ddp = isinstance(self.policy, torch.nn.parallel.DistributedDataParallel)
        use_tf32 = self.cfg.amp_dtype == "tf32" and self.device.type == "cuda"
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        if use_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        try:
            for _ in range(self.cfg.n_epochs):
                for idx in self._minibatch_indices(total_n):
                    b_obs = obs_all[idx]
                    b_cobs = (
                        critic_obs_all[idx] if critic_obs_all is not obs_all else b_obs
                    )
                    b_act = act_all[idx]
                    b_lp = old_lp_all[idx]
                    b_ret = ret_all[idx]
                    b_adv = adv_all[idx]
                    b_val = old_val_all[idx]
                    b_om = old_mean_all[idx] if is_adaptive else old_mean_all
                    b_os = old_std_all[idx] if is_adaptive else old_std_all

                    total_loss, mb_metrics, kl_tensor = fn(
                        b_obs, b_cobs, b_act, b_lp, b_ret, b_adv, b_val, b_om, b_os
                    )
                    if is_adaptive:
                        if is_ddp:
                            torch.distributed.all_reduce(kl_tensor)
                            kl_tensor.div_(torch.distributed.get_world_size())
                        mean_kl = float(kl_tensor)
                        lr = self.current_learning_rate()
                        desired_kl = self.cfg.desired_kl
                        if mean_kl > desired_kl * 2.0:
                            lr = max(self.cfg.minimum_learning_rate, lr / 1.5)
                        elif 0.0 < mean_kl < desired_kl * 0.5:
                            lr = min(self.cfg.maximum_learning_rate, lr * 1.5)
                        self._set_learning_rate(lr)

                    self.optimizer.zero_grad(set_to_none=True)
                    total_loss.backward()
                    self._sync_gradients()

                    norms = [
                        torch.nn.utils.clip_grad_norm_(
                            grp, self.cfg.max_grad_norm, error_if_nonfinite=False
                        )
                        for grp in cached_param_groups
                    ]
                    if norms and not bool(torch.isfinite(torch.stack(norms)).all()):
                        raise FloatingPointError(
                            "PPO update produced non-finite gradients; optimizer step skipped."
                        )
                    self.optimizer.step()

                    bs = b_obs.shape[0]
                    total_metrics.add_(mb_metrics, alpha=bs)
                    kl_accum.add_(kl_tensor.to(torch.float64), alpha=bs)
                    total_steps += bs
        finally:
            if use_tf32:
                torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
                torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

        return float(kl_accum), total_steps
