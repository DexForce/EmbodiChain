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

"""Pathwise actor optimization with terminal values and detached lambda targets."""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager
from copy import deepcopy
from dataclasses import dataclass
import math
import time
from typing import Any, Iterator

import torch
from tensordict import TensorDict

from embodichain.learning.rl.bptt import (
    DifferentiableRolloutChunk,
    EpisodeBoundaryMode,
)
from embodichain.learning.rl.collector import DifferentiableRollout
from embodichain.learning.rl.utils import (
    OptimizerCfg,
    build_optimizer,
    coerce_optimizer_cfg,
)
from embodichain.utils import configclass
from .apg import APG, APGCfg

__all__ = ["APGActorCritic", "APGActorCriticCfg", "differentiable_lambda_returns"]


def differentiable_lambda_returns(
    rewards: torch.Tensor,
    next_values: torch.Tensor,
    continuation: torch.Tensor,
    done: torch.Tensor,
    *,
    gamma: float,
    gae_lambda: float,
) -> torch.Tensor:
    """Compute time-major lambda returns with episode-local bootstrap.

    Args:
        rewards: Rewards shaped ``[time, environments]``.
        next_values: Values of successors captured before auto-reset.
        continuation: Soft continuation times hard-termination and validity masks.
        done: Episode boundaries. Truncations bootstrap but stop the recursion.
        gamma: Discount per control step.
        gae_lambda: Mixing coefficient between one-step and longer targets.

    Returns:
        Returns with the same shape as rewards. Detachment is caller-owned.
    """
    if (
        rewards.shape != next_values.shape
        or rewards.shape != continuation.shape
        or rewards.shape != done.shape
    ):
        raise ValueError("Lambda-return fields must have matching shapes.")
    if rewards.ndim != 2 or rewards.shape[0] == 0:
        raise ValueError("Lambda returns require a non-empty time-major batch.")
    future = next_values[-1]
    returns = []
    for index in range(rewards.shape[0] - 1, -1, -1):
        future = torch.where(done[index], next_values[index], future)
        future = rewards[index] + gamma * continuation[index] * (
            (1.0 - gae_lambda) * next_values[index] + gae_lambda * future
        )
        returns.append(future)
    return torch.stack(returns[::-1])


@configclass
class APGActorCriticCfg(APGCfg):
    """Actor and critic optimization settings for short differentiable rollouts.

    ``normalize_return`` divides the actor objective by the collected horizon.
    Critic targets retain unscaled discounted reward units. Critic normalization
    statistics can be updated after actor backpropagation, before forming targets.

    ``target_critic_alpha`` enables the SHAC target value network: a slowly
    updated copy of the critic supplies the actor bootstrap and the critic
    regression targets, and after every critic fit it becomes
    ``alpha * target + (1 - alpha) * critic``. ``None`` keeps the live critic
    for both. ``schedule_critic_learning_rate`` scales the critic learning rate
    by the actor scheduler's current decay factor. Both need an eager rollout:
    a trainer with ``use_cuda_graph`` rejects them.
    """

    critic_optimizer: OptimizerCfg = OptimizerCfg(learning_rate=2e-4)
    critic_epochs: int = 5
    critic_minibatches: int = 4
    critic_max_grad_norm: float = 1.0
    actor_grad_value_clip: float = 0.0
    normalize_return: bool = True
    update_critic_normalization: bool = False
    target_critic_alpha: float | None = None
    schedule_critic_learning_rate: bool = False
    fo_actor_coef: float = 1.0
    ppo_actor_coef: float = 0.0
    ppo_clip_coef: float = 0.2
    ppo_epochs: int | None = None
    ppo_minibatches: int | None = None
    ppo_ent_coef: float = 0.0
    ppo_actor_lr: float | None = None
    ppo_max_grad_norm: float | None = None
    ppo_desired_kl: float | None = None
    ppo_min_lr: float = 1e-5
    ppo_max_lr: float = 1e-2
    ppo_normalize_advantage: bool = True
    ppo_action_bound_coef: float = 0.0
    ppo_before_fo: bool = True
    fo_desired_kl: float | None = None
    fo_kl_hard_limit: float | None = None
    fo_kl_backtrack_attempts: int = 8
    fo_min_lr: float = 1e-6
    fo_max_lr: float | None = None
    fo_stop_update: int | None = None
    critic_clip_coef: float | None = None
    critic_follow_ppo_lr: bool = False


@dataclass
class _CriticBatch:
    inputs: torch.Tensor
    successors: torch.Tensor
    rewards: torch.Tensor
    continuation: torch.Tensor
    done: torch.Tensor
    weights: torch.Tensor
    sequence_id: int | None = None
    chunk_index: int = 0
    actor_inputs: torch.Tensor | None = None
    actions: torch.Tensor | None = None
    old_log_probs: torch.Tensor | None = None
    old_means: torch.Tensor | None = None
    old_stds: torch.Tensor | None = None


class APGActorCritic(APG):
    """Optimize an actor through rewards and a frozen terminal-value function.

    Policies expose disjoint actor/critic ``optimization_parameter_groups()``
    and ``get_value(TensorDict)``. Each segment bootstraps its final successor;
    complete rollouts ignore rows after their first episode boundary. Critic
    fitting uses detached inputs, lambda targets and soft-survival weights.
    """

    supports_transition_weights = True
    bootstraps_chunks = True

    def __init__(self, cfg: APGActorCriticCfg, policy: torch.nn.Module) -> None:
        if not hasattr(policy, "optimization_parameter_groups"):
            raise TypeError(
                "APGActorCritic requires actor and critic parameter groups."
            )
        actor, critic = policy.optimization_parameter_groups()
        self._actor_parameters, self._critic_parameters = tuple(actor), tuple(critic)
        if not actor or not critic or set(map(id, actor)) & set(map(id, critic)):
            raise ValueError(
                "Actor and critic parameter groups must be non-empty and disjoint."
            )
        if not 0.0 <= cfg.gamma <= 1.0 or not 0.0 <= cfg.gae_lambda <= 1.0:
            raise ValueError("gamma and gae_lambda must lie in [0, 1].")
        if cfg.critic_epochs < 1 or cfg.critic_minibatches < 1:
            raise ValueError("Critic epochs and minibatches must be positive.")
        if cfg.critic_max_grad_norm <= 0 or cfg.actor_grad_value_clip < 0:
            raise ValueError("Invalid actor or critic gradient clipping limit.")
        if cfg.update_critic_normalization and not callable(
            getattr(policy, "update_critic_normalization", None)
        ):
            raise TypeError("Policy must expose update_critic_normalization().")
        alpha = cfg.target_critic_alpha
        if alpha is not None and not 0.0 <= alpha < 1.0:
            raise ValueError("target_critic_alpha must lie in [0, 1).")
        if alpha is not None and not isinstance(
            getattr(policy, "critic", None), torch.nn.Module
        ):
            raise TypeError("A target critic requires a policy.critic module.")
        if cfg.fo_actor_coef < 0.0:
            raise ValueError("fo_actor_coef must be non-negative.")
        if cfg.ppo_actor_coef < 0.0:
            raise ValueError("ppo_actor_coef must be non-negative.")
        if cfg.ppo_clip_coef < 0.0:
            raise ValueError("ppo_clip_coef must be non-negative.")
        if cfg.ppo_epochs is not None and cfg.ppo_epochs < 1:
            raise ValueError("ppo_epochs must be positive.")
        if cfg.ppo_minibatches is not None and cfg.ppo_minibatches < 1:
            raise ValueError("ppo_minibatches must be positive.")
        if cfg.ppo_ent_coef < 0.0:
            raise ValueError("ppo_ent_coef must be non-negative.")
        if cfg.ppo_actor_lr is not None and cfg.ppo_actor_lr <= 0.0:
            raise ValueError("ppo_actor_lr must be positive.")
        if cfg.ppo_max_grad_norm is not None and cfg.ppo_max_grad_norm <= 0.0:
            raise ValueError("ppo_max_grad_norm must be positive.")
        if cfg.ppo_desired_kl is not None and cfg.ppo_desired_kl <= 0.0:
            raise ValueError("ppo_desired_kl must be positive.")
        if cfg.ppo_min_lr <= 0.0 or cfg.ppo_max_lr < cfg.ppo_min_lr:
            raise ValueError("Invalid ppo_min_lr / ppo_max_lr bounds.")
        if cfg.ppo_action_bound_coef < 0.0:
            raise ValueError("ppo_action_bound_coef must be non-negative.")
        if cfg.fo_desired_kl is not None and cfg.fo_desired_kl <= 0.0:
            raise ValueError("fo_desired_kl must be positive.")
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
        if cfg.fo_stop_update is not None and cfg.fo_stop_update < 0:
            raise ValueError("fo_stop_update must be non-negative.")
        if cfg.critic_clip_coef is not None and cfg.critic_clip_coef <= 0.0:
            raise ValueError("critic_clip_coef must be positive.")
        if cfg.ppo_actor_coef > 0.0 and not (
            callable(getattr(policy, "_distribution", None))
            or callable(getattr(policy, "evaluate_actions", None))
        ):
            raise TypeError(
                "Hybrid PPO actor updates require policy._distribution() or policy.evaluate_actions()."
            )
        super().__init__(cfg, policy)
        cfg.critic_optimizer = coerce_optimizer_cfg(cfg.critic_optimizer)
        self.critic_optimizer = build_optimizer(
            self._critic_parameters, cfg.critic_optimizer
        )
        self.ppo_actor_optimizer: torch.optim.Optimizer | None = None
        if cfg.ppo_actor_coef > 0.0:
            ppo_opt_cfg = deepcopy(coerce_optimizer_cfg(cfg.optimizer))
            if cfg.ppo_actor_lr is not None:
                ppo_opt_cfg.learning_rate = float(cfg.ppo_actor_lr)
            self.ppo_actor_optimizer = build_optimizer(
                self._actor_parameters, ppo_opt_cfg
            )
        self._critic_batches: list[_CriticBatch] = []
        self._hybrid_update_count: int = 0
        self._actor_initial_lrs = tuple(
            float(group["lr"]) for group in self.optimizer.param_groups
        )
        self._critic_initial_lr = float(cfg.critic_optimizer.learning_rate)
        self._target_critic: torch.nn.Module | None = None
        # Policy weights may be loaded after construction; copy them lazily.
        self._target_critic_stale = True
        if alpha is not None:
            self._target_critic = deepcopy(policy.critic).requires_grad_(False)
            self._target_critic.eval()

    def _optimization_parameters(self) -> tuple[torch.nn.Parameter, ...]:
        return self._actor_parameters

    def rollout_context(self) -> AbstractContextManager[None]:
        """Keep critic parameters and statistics fixed during actor collection."""
        return self._frozen_critic()

    @contextmanager
    def _frozen_critic(self) -> Iterator[None]:
        flags = [parameter.requires_grad for parameter in self._critic_parameters]
        modules = []
        for name in ("critic", "critic_obs_normalizer"):
            module = getattr(self.policy, name, None)
            if isinstance(module, torch.nn.Module):
                modules.extend(module.modules())
        modes = [(module, module.training) for module in modules]
        try:
            for module, _ in modes:
                module.training = False
            for parameter in self._critic_parameters:
                parameter.requires_grad_(False)
            yield
        finally:
            for module, mode in modes:
                module.training = mode
            for parameter, flag in zip(self._critic_parameters, flags):
                parameter.requires_grad_(flag)

    def _value(self, observation: torch.Tensor) -> torch.Tensor:
        fields = TensorDict(
            {"obs": observation, "critic_obs": observation},
            batch_size=observation.shape[:-1],
        )
        return self.policy.get_value(fields)["value"]

    def _bootstrap_value(self, observation: torch.Tensor) -> torch.Tensor:
        """Evaluate successor values with the target critic when it is enabled."""
        if self._target_critic is None:
            return self._value(observation)
        if getattr(self.policy, "uses_separate_critic_obs", False):
            fields = TensorDict(
                {"obs": observation, "critic_obs": observation},
                batch_size=observation.shape[:-1],
                device=observation.device,
            )
            observation = self.policy._critic_observation(fields)
        normalizer = getattr(self.policy, "critic_obs_normalizer", None)
        inputs = observation if normalizer is None else normalizer(observation)
        return self._target_critic(inputs).squeeze(-1)

    def _evaluate_actor_distribution(
        self,
        actor_obs: torch.Tensor,
        actions: torch.Tensor,
        *,
        critic_obs: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Evaluate actor log_prob, entropy, mean and std for PPO surrogate steps."""
        if callable(getattr(self.policy, "_distribution", None)):
            dist = self.policy._distribution(actor_obs)
            return (
                dist.log_prob(actions).sum(dim=-1),
                dist.entropy().sum(dim=-1),
                getattr(dist, "mean", None),
                getattr(dist, "stddev", None),
            )
        fields = TensorDict(
            {
                "obs": actor_obs,
                "critic_obs": actor_obs if critic_obs is None else critic_obs,
                "action": actions,
            },
            batch_size=actor_obs.shape[:-1],
            device=actor_obs.device,
        )
        evaluated = self.policy.evaluate_actions(fields)
        return (
            evaluated["sample_log_prob"],
            evaluated["entropy"],
            evaluated.get("action_mean", None),
            evaluated.get("action_std", None),
        )

    def _run_ppo_actor_update(
        self,
        actor_inputs: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        weights: torch.Tensor,
        *,
        old_means: torch.Tensor | None = None,
        old_stds: torch.Tensor | None = None,
        critic_inputs: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Run zero-order PPO clipped surrogate actor epochs on active rollout rows."""
        if self.ppo_actor_optimizer is None or self.cfg.ppo_actor_coef <= 0.0:
            return {}
        n_active = int(actor_inputs.shape[0])
        if n_active == 0:
            return {
                "ppo_actor_loss": 0.0,
                "ppo_kl": 0.0,
                "ppo_entropy": 0.0,
                "ppo_grad_norm": 0.0,
                "ppo_learning_rate": float(
                    self.ppo_actor_optimizer.param_groups[0]["lr"]
                ),
                "ppo_updates": 0.0,
                "ppo_skipped_updates": 0.0,
            }

        adv = advantages.detach()
        if self.cfg.ppo_normalize_advantage and n_active > 1:
            adv = (adv - adv.mean()) / (adv.std(unbiased=True) + 1e-8)

        n_epochs = (
            int(self.cfg.ppo_epochs)
            if self.cfg.ppo_epochs is not None
            else int(self.cfg.critic_epochs)
        )
        n_mb = min(
            (
                int(self.cfg.ppo_minibatches)
                if self.cfg.ppo_minibatches is not None
                else int(self.cfg.critic_minibatches)
            ),
            n_active,
        )
        clip_coef = float(self.cfg.ppo_clip_coef)
        lower_log = math.log1p(-clip_coef) if clip_coef < 1.0 else -math.inf
        upper_log = math.log1p(clip_coef)
        max_gn = (
            float(self.cfg.ppo_max_grad_norm)
            if self.cfg.ppo_max_grad_norm is not None
            else float(self.cfg.max_grad_norm)
        )
        desired_kl = self.cfg.ppo_desired_kl
        ent_coef = float(self.cfg.ppo_ent_coef)
        bound_coef = float(self.cfg.ppo_action_bound_coef)
        ppo_coef = float(self.cfg.ppo_actor_coef)

        totals = actor_inputs.new_zeros(5)  # loss, kl, ent, grad_norm, skipped
        updates = 0
        with self._frozen_critic():
            for _ in range(n_epochs):
                indices = torch.randperm(n_active, device=actor_inputs.device)
                for batch in indices.tensor_split(n_mb):
                    obs_mb = actor_inputs[batch]
                    act_mb = actions[batch]
                    old_lp_mb = old_log_probs[batch]
                    adv_mb = adv[batch]
                    w_mb = weights[batch]
                    c_mb = None if critic_inputs is None else critic_inputs[batch]

                    new_lp, new_ent, new_mean, new_std = (
                        self._evaluate_actor_distribution(
                            obs_mb, act_mb, critic_obs=c_mb
                        )
                    )
                    logratio = new_lp - old_lp_mb
                    bounded_log_ratio = torch.where(
                        adv_mb >= 0.0,
                        logratio.clamp_max(upper_log),
                        logratio.clamp_min(lower_log),
                    )
                    w_sum = w_mb.sum().clamp_min(1.0)
                    surrogate = -(bounded_log_ratio.exp() * adv_mb)
                    actor_loss = (surrogate * w_mb).sum() / w_sum
                    ent_mean = (new_ent * w_mb).sum() / w_sum
                    total_loss = ppo_coef * actor_loss - ent_coef * ent_mean
                    if bound_coef > 0.0 and new_mean is not None:
                        over = (new_mean - 1.0).clamp_min(0.0).square()
                        under = (-1.0 - new_mean).clamp_min(0.0).square()
                        bound_loss = ((over + under).sum(dim=-1) * w_mb).sum() / w_sum
                        total_loss = total_loss + bound_coef * bound_loss

                    with torch.no_grad():
                        if (
                            old_means is not None
                            and old_stds is not None
                            and new_mean is not None
                            and new_std is not None
                        ):
                            om = old_means[batch]
                            os = old_stds[batch].clamp_min(1e-8)
                            ns = new_std.clamp_min(1e-8)
                            kl_t = torch.sum(
                                torch.log(ns / os)
                                + (os.square() + (om - new_mean).square())
                                / (2.0 * ns.square())
                                - 0.5,
                                dim=-1,
                            ).mean()
                        else:
                            kl_t = ((logratio.exp() - 1.0) - logratio).mean()
                        if desired_kl is not None and bool(torch.isfinite(kl_t)):
                            kl_val = float(kl_t)
                            lr = float(self.ppo_actor_optimizer.param_groups[0]["lr"])
                            if kl_val > desired_kl * 2.0:
                                lr = max(float(self.cfg.ppo_min_lr), lr / 1.5)
                            elif 0.0 < kl_val < desired_kl * 0.5:
                                lr = min(float(self.cfg.ppo_max_lr), lr * 1.5)
                            for group in self.ppo_actor_optimizer.param_groups:
                                group["lr"] = lr

                    self.ppo_actor_optimizer.zero_grad(set_to_none=True)
                    total_loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(
                        self._actor_parameters, max_gn
                    )
                    if bool(torch.isfinite(total_loss) & torch.isfinite(norm)):
                        self.ppo_actor_optimizer.step()
                        totals[0] += actor_loss.detach()
                        totals[1] += kl_t.detach()
                        totals[2] += ent_mean.detach()
                        totals[3] += norm.detach()
                        updates += 1
                    else:
                        self.ppo_actor_optimizer.zero_grad(set_to_none=True)
                        totals[4] += 1
                        if not self.cfg.skip_nonfinite_updates:
                            raise FloatingPointError(
                                "APGActorCritic produced non-finite PPO actor gradients."
                            )

        vals = totals.tolist()
        denom = max(updates, 1)
        return {
            "ppo_actor_loss": float(vals[0]) / denom,
            "ppo_kl": float(vals[1]) / denom,
            "ppo_entropy": float(vals[2]) / denom,
            "ppo_grad_norm": float(vals[3]) / denom,
            "ppo_learning_rate": float(self.ppo_actor_optimizer.param_groups[0]["lr"]),
            "ppo_updates": float(updates),
            "ppo_skipped_updates": float(vals[4]),
        }

    def _fo_step_active(self) -> bool:
        if float(self.cfg.fo_actor_coef) <= 0.0:
            return False
        if self.cfg.fo_stop_update is not None and self._hybrid_update_count >= int(
            self.cfg.fo_stop_update
        ):
            return False
        return True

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
        before_params = [p.detach().clone() for p in self._actor_parameters]
        before_opt: dict[int, dict[str, Any]] = {}
        for idx, p in enumerate(self._actor_parameters):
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
        for p, old in zip(self._actor_parameters, before_params, strict=True):
            p.copy_(old)
        for idx, p in enumerate(self._actor_parameters):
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

    @torch.no_grad()
    def _set_fo_learning_rate(self, lr: float) -> None:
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
        if self.cfg.fo_desired_kl is None:
            if backtracked:
                self._set_fo_learning_rate(max(min_lr, lr / 1.5))
            return
        if kl_val is None:
            return
        desired_kl = float(self.cfg.fo_desired_kl)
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
        """Enforce optional hard KL backtracking (PR #1397 limit_policy_change) and adapt FO LR."""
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
                for attempt in range(1, attempts + 1):
                    for p, old in zip(
                        self._actor_parameters, before_params, strict=True
                    ):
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
            return out

        if self.cfg.fo_desired_kl is not None:
            self._adapt_fo_learning_rate_from_kl(kl_val)
            out["fo_kl"] = float(kl_val if kl_val is not None else 0.0)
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

    @torch.no_grad()
    def sync_target_critic(self) -> None:
        """Copy the live critic into a target that has no restored state yet."""
        if self._target_critic is not None and self._target_critic_stale:
            for target, source in zip(
                self._target_critic.parameters(), self.policy.critic.parameters()
            ):
                target.copy_(source)
            for target, source in zip(
                self._target_critic.buffers(), self.policy.critic.buffers()
            ):
                target.copy_(source)
        self._target_critic_stale = False

    @torch.no_grad()
    def update_target_critic(self) -> None:
        """Move the target critic toward the freshly fitted critic."""
        if self._target_critic is None:
            return
        alpha = float(self.cfg.target_critic_alpha)
        for target, source in zip(
            self._target_critic.parameters(), self.policy.critic.parameters()
        ):
            target.mul_(alpha).add_(source, alpha=1.0 - alpha)
        for target, source in zip(
            self._target_critic.buffers(), self.policy.critic.buffers()
        ):
            target.copy_(source)

    def sync_critic_learning_rate(self) -> None:
        """Apply the actor scheduler's current decay factor (or adaptive PPO LR) to the critic."""
        if self.cfg.critic_follow_ppo_lr and self.ppo_actor_optimizer is not None:
            value = float(self.ppo_actor_optimizer.param_groups[0]["lr"])
            for critic_group in self.critic_optimizer.param_groups:
                current = critic_group["lr"]
                if isinstance(current, torch.Tensor):
                    current.fill_(value)
                else:
                    critic_group["lr"] = value
            return
        if not self.cfg.schedule_critic_learning_rate:
            return
        group = self.optimizer.param_groups[0]
        initial = float(group.get("initial_lr", self._actor_initial_lrs[0]))
        factor = float(group["lr"]) / initial if initial > 0.0 else 1.0
        value = self._critic_initial_lr * factor
        for critic_group in self.critic_optimizer.param_groups:
            current = critic_group["lr"]
            if isinstance(current, torch.Tensor):
                # Captured critic graphs read this tensor at every replay.
                current.fill_(value)
            else:
                critic_group["lr"] = value

    def begin_update(self) -> None:
        super().begin_update()
        self.sync_target_critic()
        self.critic_optimizer.zero_grad(set_to_none=True)
        self._critic_batches = []

    def accumulate_complete_rollout(
        self,
        rollout: DifferentiableRollout,
        *,
        objective_scale: float | torch.Tensor = 1.0,
        accumulation_scale: float = 1.0,
    ) -> None:
        """Accumulate one independent rollout through its first episode boundary."""
        self.accumulate(
            DifferentiableRolloutChunk(
                rollout=rollout,
                episode_boundary=EpisodeBoundaryMode.STOP,
                carry_discount=False,
                objective_scale=objective_scale,
                accumulation_scale=accumulation_scale,
            )
        )

    def accumulate(self, chunk: DifferentiableRolloutChunk) -> None:
        """Accumulate one rollout chunk with frozen-critic terminal bootstrapping.

        Each chunk begins a self-contained value-bootstrapped window regardless
        of ``chunk.carry_discount``; ``chunk.episode_boundary`` selects whether
        in-chunk ``done`` events stop accumulation (Full BPTT) or restart
        weights and discounting (Truncated BPTT / SHAC).
        """
        if not self._update_active:
            raise RuntimeError("Call begin_update() before accumulating a rollout.")
        if chunk.terminal_value is not None:
            raise ValueError(
                "APGActorCritic computes terminal values from its own critic; "
                "do not supply chunk.terminal_value."
            )
        if chunk.episode_boundary not in (
            EpisodeBoundaryMode.STOP,
            EpisodeBoundaryMode.RESTART,
        ):
            raise ValueError(
                f"Unsupported episode boundary mode: {chunk.episode_boundary!r}."
            )
        rollout = chunk.rollout
        objective_scale = chunk.objective_scale
        accumulation_scale = chunk.accumulation_scale
        stop_on_done = chunk.episode_boundary is EpisodeBoundaryMode.STOP
        if not rollout.num_steps or accumulation_scale <= 0:
            raise ValueError(
                "A non-empty rollout and positive accumulation scale are required."
            )
        transitions = rollout.transitions
        observations, successors = [], []
        missing_terminal = [
            step.truncated
            for step in transitions
            if step.terminal_critic_observation is None
        ]
        if missing_terminal and bool(torch.stack(missing_terminal).any()):
            raise ValueError(
                "Truncation requires a pre-reset terminal_critic_observation."
            )
        for step in transitions:
            observations.append(
                step.critic_observation
                if step.critic_observation is not None
                else step.observation
            )
            successor = (
                step.next_critic_observation
                if step.next_critic_observation is not None
                else step.next_observation
            )
            if step.terminal_critic_observation is not None:
                successor = torch.where(
                    step.done.unsqueeze(-1), step.terminal_critic_observation, successor
                )
            successors.append(successor)
        inputs = torch.stack([observation.detach() for observation in observations])
        critic_successors = torch.stack(
            [successor.detach() for successor in successors]
        )
        rewards = rollout.rewards
        ones = torch.ones_like(rewards[0])
        valid = torch.stack(
            [
                ones if step.valid is None else step.valid.to(ones)
                for step in transitions
            ]
        ).detach()
        next_valid = torch.stack(
            [
                ones if step.next_valid is None else step.next_valid.to(ones)
                for step in transitions
            ]
        ).detach()
        soft = torch.stack(
            [
                ones if step.continuation is None else step.continuation.to(ones)
                for step in transitions
            ]
        )
        terminated = torch.stack([step.terminated for step in transitions])
        done = torch.stack([step.done for step in transitions])
        continuation = soft * (~terminated).to(soft) * next_valid
        rewards = rewards * next_valid
        scale = torch.as_tensor(
            objective_scale, device=rewards.device, dtype=rewards.dtype
        ).detach()
        if (
            scale.ndim > 1
            or (scale.ndim == 1 and scale.shape != ones.shape)
            or not bool(torch.isfinite(scale).all())
        ):
            raise ValueError(
                "objective_scale must be finite and scalar or one value per environment."
            )
        with self._frozen_critic():
            # Only episode boundaries and (when enabled) the final step
            # bootstrap the actor. Other successor values enter detached critic
            # targets in finish_update().
            if chunk.bootstrap_terminal:
                if not bool(done[:-1].any()):
                    values = torch.cat(
                        (
                            torch.zeros_like(rewards[:-1]),
                            self._bootstrap_value(successors[-1])[None],
                        )
                    )
                else:
                    bootstrap = done.clone()
                    bootstrap[-1] = True
                    values = torch.zeros_like(rewards).masked_scatter(
                        bootstrap,
                        self._bootstrap_value(torch.stack(successors)[bootstrap]),
                    )
            elif not bool(done.any()):
                values = torch.zeros_like(rewards)
            else:
                values = torch.zeros_like(rewards).masked_scatter(
                    done, self._bootstrap_value(torch.stack(successors)[done])
                )
            returns, entropy = torch.zeros_like(ones), torch.zeros_like(ones)
            weight = (
                ones
                if chunk.initial_weight is None
                else chunk.initial_weight.to(dtype=ones.dtype, device=ones.device)
            )
            discount = (
                ones
                if chunk.initial_discount is None
                else chunk.initial_discount.to(dtype=ones.dtype, device=ones.device)
            )
            critic_weights = []
            for index, step in enumerate(transitions):
                weight = weight * valid[index]
                critic_weights.append(weight.detach())
                returns = returns + discount * weight * rewards[index]
                if "entropy" in step.policy_output.keys():
                    entropy = (
                        entropy + discount * weight * step.policy_output["entropy"]
                    )
                boundary = (
                    step.done
                    if index + 1 < rollout.num_steps or not chunk.bootstrap_terminal
                    else torch.ones_like(step.done)
                )
                returns = (
                    returns
                    + discount
                    * self.cfg.gamma
                    * weight
                    * continuation[index]
                    * boundary
                    * values[index]
                )
                weight = weight * continuation[index]
                discount = discount * self.cfg.gamma
                if stop_on_done:
                    weight = weight * (~step.done)
                else:
                    weight = torch.where(step.done, ones, weight)
                    discount = torch.where(step.done, ones, discount)
            horizon = (
                rollout.num_steps
                if chunk.return_horizon is None
                else int(chunk.return_horizon)
            )
            if horizon <= 0:
                raise ValueError("return_horizon must be positive.")
            divisor = horizon if self.cfg.normalize_return else 1
            objective = (returns * scale).mean() / divisor
            entropy = (entropy * scale).mean() / divisor
            fo_scale = float(self.cfg.fo_actor_coef)
            loss = (
                (-objective - self.cfg.ent_coef * entropy)
                * accumulation_scale
                * fo_scale
            )
            backward_loss = (
                loss if chunk.boundary_loss is None else loss + chunk.boundary_loss
            )
            logged_objective = (
                objective * accumulation_scale * chunk.objective_log_scale
            )
            logged_entropy = entropy * accumulation_scale
            logged_loss = -logged_objective - self.cfg.ent_coef * logged_entropy
            boundary_adjoints = chunk.boundary_adjoints
            if chunk.terminal_weight_grad is not None and weight.requires_grad:
                boundary_adjoints = (
                    *boundary_adjoints,
                    (
                        weight,
                        chunk.terminal_weight_grad.to(
                            dtype=weight.dtype, device=weight.device
                        ).detach(),
                    ),
                )
            ppo_actor_inputs = None
            ppo_actions = None
            ppo_old_log_probs = None
            ppo_old_means = None
            ppo_old_stds = None
            if self.cfg.ppo_actor_coef > 0.0:
                ppo_actor_inputs = torch.stack(
                    [
                        (
                            step.policy_output["obs"]
                            if "obs" in step.policy_output.keys()
                            else step.observation
                        ).detach()
                        for step in transitions
                    ]
                )
                ppo_actions = torch.stack(
                    [
                        (
                            step.policy_output["raw_action"]
                            if "raw_action" in step.policy_output.keys()
                            else step.action
                        ).detach()
                        for step in transitions
                    ]
                )
                t_steps, b_envs = ppo_actor_inputs.shape[:2]
                with torch.no_grad():
                    lp_flat, _, mean_flat, std_flat = self._evaluate_actor_distribution(
                        ppo_actor_inputs.reshape(t_steps * b_envs, -1),
                        ppo_actions.reshape(t_steps * b_envs, -1),
                        critic_obs=inputs.detach().reshape(t_steps * b_envs, -1),
                    )
                    ppo_old_log_probs = lp_flat.reshape(t_steps, b_envs).detach()
                    if mean_flat is not None:
                        ppo_old_means = mean_flat.reshape(t_steps, b_envs, -1).detach()
                    if std_flat is not None:
                        ppo_old_stds = std_flat.reshape(t_steps, b_envs, -1).detach()
            self._critic_batches.append(
                _CriticBatch(
                    inputs.detach(),
                    critic_successors,
                    rewards.detach(),
                    continuation.detach(),
                    done,
                    torch.stack(critic_weights),
                    sequence_id=chunk.critic_sequence_id,
                    chunk_index=chunk.critic_chunk_index,
                    actor_inputs=ppo_actor_inputs,
                    actions=ppo_actions,
                    old_log_probs=ppo_old_log_probs,
                    old_means=ppo_old_means,
                    old_stds=ppo_old_stds,
                )
            )
            if rollout.action_gradient_stats is not None:
                rollout.action_gradient_stats.row_loss_scale = float(
                    accumulation_scale
                ) / float(returns.numel() * divisor)
            self._accumulate_loss(
                rollout,
                loss=backward_loss,
                objective=logged_objective,
                entropy=logged_entropy,
                logged_loss=logged_loss,
                boundary_adjoints=boundary_adjoints,
            )

    def finish_update(self) -> dict[str, float]:
        """Apply optional PPO actor epochs and FO actor update, then regress the critic."""
        use_ppo = self.cfg.ppo_actor_coef > 0.0 and self.ppo_actor_optimizer is not None
        run_ppo_first = bool(use_ppo and self.cfg.ppo_before_fo)
        saved_fo_grads: list[torch.Tensor | None] | None = None
        fo_active = self._fo_step_active()
        if run_ppo_first:
            if not fo_active:
                saved_fo_grads = [None for _ in self._actor_parameters]
            else:
                saved_fo_grads = [
                    None if p.grad is None else p.grad.detach().clone()
                    for p in self._actor_parameters
                ]
            metrics: dict[str, float] = {}
            fo_only_spike = False
        else:
            if not fo_active:
                self.optimizer.zero_grad(set_to_none=True)
            need_fo_kl = fo_active and (
                self.cfg.fo_desired_kl is not None
                or self.cfg.fo_kl_hard_limit is not None
            )
            fo_sample_obs = None
            pre_mean = None
            pre_std = None
            before_params = None
            before_opt = None
            if need_fo_kl and self._critic_batches:
                first_b = self._critic_batches[0]
                src_obs = (
                    first_b.actor_inputs
                    if first_b.actor_inputs is not None
                    else first_b.inputs
                )
                fo_sample_obs = src_obs.flatten(0, 1)
                pre_mean, pre_std = self._sample_actor_mean_std(fo_sample_obs)
                if self.cfg.fo_kl_hard_limit is not None:
                    before_params, before_opt = self._snapshot_fo_actor_state()
            metrics = super().finish_update()
            if metrics["skipped_update"] == 0.0 and need_fo_kl:
                metrics.update(
                    self._finish_fo_kl_control(
                        fo_sample_obs, pre_mean, pre_std, before_params, before_opt
                    )
                )
            fo_only_spike = bool(
                use_ppo
                and metrics["skipped_update"]
                and metrics.get("skipped_excessive_gradient", 0.0) > 0.0
                and math.isfinite(float(metrics.get("loss", float("nan"))))
            )
            if metrics["skipped_update"] and not fo_only_spike:
                self._critic_batches = []
                metrics["critic_seconds"] = 0.0
                return metrics
        critic_started = time.perf_counter()
        sequences = self._ordered_critic_sequences()
        # Release the collector list immediately; each chunk tensor is dropped
        # as soon as its critic forward or active-row gather consumes it.
        self._critic_batches = []
        if self.cfg.update_critic_normalization:
            # Count valid current states once. Add bootstrapped successors only
            # when they are absent from the next valid current-state row.
            samples = []
            for parts in sequences:
                for idx, part in enumerate(parts):
                    active_part = part.weights > 0
                    samples.append(part.inputs[active_part])
                    missing = torch.ones_like(part.done)
                    if part.done.shape[0] > 1:
                        missing[:-1] = part.done[:-1] | ~active_part[1:]
                    if idx + 1 < len(parts):
                        next_active_0 = parts[idx + 1].weights[0] > 0
                        missing[-1] = part.done[-1] | ~next_active_0
                    bootstrap = active_part & (part.continuation > 0) & missing
                    samples.append(part.successors[bootstrap])
            samples = torch.cat(samples)
            if samples.shape[0]:
                self.policy.update_critic_normalization(samples)
            del samples
        with torch.no_grad(), self._frozen_critic():
            target_parts = []
            old_value_parts = [] if use_ppo else None
            for parts in sequences:
                if len(parts) == 1:
                    part = parts[0]
                    next_values = self._bootstrap_value(part.successors)
                    if old_value_parts is not None:
                        old_value_parts.append(
                            self._bootstrap_value(part.inputs).flatten()
                        )
                    part.successors = None  # type: ignore[assignment]
                    seq_rewards = part.rewards
                    seq_continuation = part.continuation
                    seq_done = part.done
                else:
                    value_chunks = []
                    for part in parts:
                        value_chunks.append(self._bootstrap_value(part.successors))
                        if old_value_parts is not None:
                            old_value_parts.append(
                                self._bootstrap_value(part.inputs).flatten()
                            )
                        part.successors = None  # type: ignore[assignment]
                    next_values = torch.cat(value_chunks, dim=0)
                    del value_chunks
                    seq_rewards = torch.cat([p.rewards for p in parts], dim=0)
                    seq_continuation = torch.cat([p.continuation for p in parts], dim=0)
                    seq_done = torch.cat([p.done for p in parts], dim=0)
                target_parts.append(
                    differentiable_lambda_returns(
                        seq_rewards,
                        next_values,
                        seq_continuation,
                        seq_done,
                        gamma=self.cfg.gamma,
                        gae_lambda=self.cfg.gae_lambda,
                    ).flatten()
                )
                for part in parts:
                    part.rewards = None  # type: ignore[assignment]
                    part.continuation = None  # type: ignore[assignment]
                    part.done = None  # type: ignore[assignment]
            targets = (
                target_parts[0]
                if len(target_parts) == 1
                else torch.cat(target_parts, dim=0)
            )
            old_values = (
                None
                if old_value_parts is None
                else (
                    old_value_parts[0]
                    if len(old_value_parts) == 1
                    else torch.cat(old_value_parts, dim=0)
                )
            )
            del target_parts, old_value_parts
        weight_parts = []
        active_input_parts = []
        ppo_actor_in_parts: list[torch.Tensor] = []
        ppo_act_parts: list[torch.Tensor] = []
        ppo_lp_parts: list[torch.Tensor] = []
        ppo_mean_parts: list[torch.Tensor] = []
        ppo_std_parts: list[torch.Tensor] = []
        has_ppo_mean = use_ppo
        has_ppo_std = use_ppo
        for parts in sequences:
            for part in parts:
                flat_w = part.weights.flatten()
                active_mask = flat_w > 0
                weight_parts.append(flat_w)
                active_input_parts.append(part.inputs.flatten(0, 1)[active_mask])
                if use_ppo:
                    assert (
                        part.actor_inputs is not None
                        and part.actions is not None
                        and part.old_log_probs is not None
                    )
                    ppo_actor_in_parts.append(
                        part.actor_inputs.flatten(0, 1)[active_mask]
                    )
                    ppo_act_parts.append(part.actions.flatten(0, 1)[active_mask])
                    ppo_lp_parts.append(part.old_log_probs.flatten()[active_mask])
                    if part.old_means is not None:
                        ppo_mean_parts.append(part.old_means.flatten(0, 1)[active_mask])
                    else:
                        has_ppo_mean = False
                    if part.old_stds is not None:
                        ppo_std_parts.append(part.old_stds.flatten(0, 1)[active_mask])
                    else:
                        has_ppo_std = False
                part.inputs = None  # type: ignore[assignment]
                part.weights = None  # type: ignore[assignment]
                part.actor_inputs = None
                part.actions = None
                part.old_log_probs = None
                part.old_means = None
                part.old_stds = None
        del sequences
        weights = (
            weight_parts[0]
            if len(weight_parts) == 1
            else torch.cat(weight_parts, dim=0)
        )
        del weight_parts
        # Empty-weight rows must not create Adam steps: momentum can update
        # parameters even when the current minibatch gradient is zero.
        target_mean, weight_mean = float(targets.mean()), float(weights.mean())
        active = weights > 0
        inputs = (
            active_input_parts[0]
            if len(active_input_parts) == 1
            else torch.cat(active_input_parts, dim=0)
        )
        del active_input_parts
        targets, weights = targets[active], weights[active]
        if use_ppo:
            assert old_values is not None
            ppo_advantages = targets - old_values[active]
            ppo_actor_in = (
                ppo_actor_in_parts[0]
                if len(ppo_actor_in_parts) == 1
                else torch.cat(ppo_actor_in_parts, dim=0)
            )
            ppo_actions = (
                ppo_act_parts[0]
                if len(ppo_act_parts) == 1
                else torch.cat(ppo_act_parts, dim=0)
            )
            ppo_old_lp = (
                ppo_lp_parts[0]
                if len(ppo_lp_parts) == 1
                else torch.cat(ppo_lp_parts, dim=0)
            )
            ppo_old_m = (
                None
                if not has_ppo_mean
                else (
                    ppo_mean_parts[0]
                    if len(ppo_mean_parts) == 1
                    else torch.cat(ppo_mean_parts, dim=0)
                )
            )
            ppo_old_s = (
                None
                if not has_ppo_std
                else (
                    ppo_std_parts[0]
                    if len(ppo_std_parts) == 1
                    else torch.cat(ppo_std_parts, dim=0)
                )
            )
            del (
                ppo_actor_in_parts,
                ppo_act_parts,
                ppo_lp_parts,
                ppo_mean_parts,
                ppo_std_parts,
            )
            ppo_metrics = self._run_ppo_actor_update(
                ppo_actor_in,
                ppo_actions,
                ppo_old_lp,
                ppo_advantages,
                weights,
                old_means=ppo_old_m,
                old_stds=ppo_old_s,
                critic_inputs=inputs,
            )
            if run_ppo_first:
                assert saved_fo_grads is not None
                need_fo_kl = fo_active and (
                    self.cfg.fo_desired_kl is not None
                    or self.cfg.fo_kl_hard_limit is not None
                )
                pre_mean, pre_std = (
                    self._sample_actor_mean_std(ppo_actor_in)
                    if need_fo_kl
                    else (None, None)
                )
                before_params, before_opt = (
                    self._snapshot_fo_actor_state()
                    if (need_fo_kl and self.cfg.fo_kl_hard_limit is not None)
                    else (None, None)
                )
                for p, g in zip(self._actor_parameters, saved_fo_grads, strict=True):
                    p.grad = g
                del saved_fo_grads
                fo_metrics = super().finish_update()
                fo_only_spike = bool(
                    fo_metrics["skipped_update"]
                    and fo_metrics.get("skipped_excessive_gradient", 0.0) > 0.0
                    and math.isfinite(float(fo_metrics.get("loss", float("nan"))))
                )
                if fo_metrics["skipped_update"] == 0.0 and need_fo_kl:
                    fo_metrics.update(
                        self._finish_fo_kl_control(
                            ppo_actor_in,
                            pre_mean,
                            pre_std,
                            before_params,
                            before_opt,
                        )
                    )
                metrics.update(fo_metrics)
            metrics.update(ppo_metrics)
            if fo_only_spike and ppo_metrics.get("ppo_updates", 0.0) > 0.0:
                metrics["skipped_update"] = 0.0
        totals = inputs.new_zeros(3)
        updates = 0
        self.sync_critic_learning_rate()
        old_vals_active = (
            old_values[active]
            if (old_values is not None and self.cfg.critic_clip_coef is not None)
            else None
        )
        crit_clip = self.cfg.critic_clip_coef
        for _ in range(self.cfg.critic_epochs if inputs.shape[0] else 0):
            indices = torch.randperm(inputs.shape[0], device=inputs.device)
            for batch in indices.tensor_split(
                min(self.cfg.critic_minibatches, inputs.shape[0])
            ):
                predictions = self._value(inputs[batch])
                sq_unclipped = (predictions - targets[batch]).square()
                if crit_clip is not None and old_vals_active is not None:
                    ov = old_vals_active[batch]
                    clipped = ov + (predictions - ov).clamp(-crit_clip, crit_clip)
                    sq_err = torch.maximum(
                        sq_unclipped, (clipped - targets[batch]).square()
                    )
                else:
                    sq_err = sq_unclipped
                loss = (sq_err * weights[batch]).sum() / weights[batch].sum().clamp_min(
                    1.0
                )
                self.critic_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    self._critic_parameters, self.cfg.critic_max_grad_norm
                )
                if bool(torch.isfinite(loss) & torch.isfinite(norm)):
                    self.critic_optimizer.step()
                    totals[0] += loss.detach()
                    totals[1] += norm.detach()
                    updates += 1
                else:
                    self.critic_optimizer.zero_grad(set_to_none=True)
                    totals[2] += 1
                    if not self.cfg.skip_nonfinite_updates:
                        raise FloatingPointError(
                            "APGActorCritic produced non-finite critic gradients."
                        )
        self.update_target_critic()
        self._hybrid_update_count += 1
        metrics.update(
            critic_loss=float(totals[0]) / max(updates, 1),
            critic_grad_norm=float(totals[1]) / max(updates, 1),
            critic_updates=float(updates),
            critic_skipped_updates=float(totals[2]),
            critic_target_mean=target_mean,
            critic_weight_mean=weight_mean,
        )
        metrics["critic_seconds"] = time.perf_counter() - critic_started
        return metrics

    def _ordered_critic_sequences(self) -> list[list[_CriticBatch]]:
        """Group reverse-replayed chunks by sequence id in chronological order."""
        if all(batch.sequence_id is None for batch in self._critic_batches):
            return [[batch] for batch in self._critic_batches]
        sequences: list[list[_CriticBatch]] = []
        grouped: dict[int, list[_CriticBatch]] = {}
        order: list[tuple[str, int]] = []
        for index, batch in enumerate(self._critic_batches):
            if batch.sequence_id is None:
                order.append(("single", index))
            else:
                if batch.sequence_id not in grouped:
                    grouped[batch.sequence_id] = []
                    order.append(("group", batch.sequence_id))
                grouped[batch.sequence_id].append(batch)
        for kind, key in order:
            if kind == "single":
                sequences.append([self._critic_batches[key]])
            else:
                sequences.append(
                    sorted(grouped[key], key=lambda item: item.chunk_index)
                )
        return sequences

    def _after_gradient_clip(self) -> None:
        if self.cfg.actor_grad_value_clip > 0:
            torch.nn.utils.clip_grad_value_(
                self._actor_parameters, self.cfg.actor_grad_value_clip
            )

    def cancel_update(self) -> None:
        super().cancel_update()
        self.critic_optimizer.zero_grad(set_to_none=True)
        if self.ppo_actor_optimizer is not None:
            self.ppo_actor_optimizer.zero_grad(set_to_none=True)
        self._critic_batches = []

    def state_dict(self) -> dict[str, Any]:
        """Include both optimizers in trainer checkpoints."""
        state = {
            **super().state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }
        if self._target_critic is not None:
            self.sync_target_critic()
            state["target_critic"] = self._target_critic.state_dict()
        if self.ppo_actor_optimizer is not None:
            state["ppo_actor_optimizer"] = self.ppo_actor_optimizer.state_dict()
            state["hybrid_update_count"] = int(self._hybrid_update_count)
        return state

    def validate_state_dict(
        self, state: dict[str, Any], *, resume_scheduler: str = "restore"
    ) -> None:
        """Validate both optimizer layouts before restoring live state."""
        super().validate_state_dict(state, resume_scheduler=resume_scheduler)
        saved = state["critic_optimizer"]
        groups = saved["param_groups"]
        if len(groups) != len(self.critic_optimizer.param_groups):
            raise ValueError("Incompatible critic optimizer parameter groups.")
        for group, current in zip(groups, self.critic_optimizer.param_groups):
            if len(group["params"]) != len(current["params"]):
                raise ValueError("Incompatible critic optimizer parameter count.")
            for identifier, parameter in zip(group["params"], current["params"]):
                for value in saved["state"].get(identifier, {}).values():
                    if (
                        isinstance(value, torch.Tensor)
                        and value.ndim > 0
                        and value.shape != parameter.shape
                    ):
                        raise ValueError("Incompatible critic optimizer state shape.")

    def _load_state_dict(self, state: dict[str, Any], *, resume_scheduler: str) -> None:
        super()._load_state_dict(state, resume_scheduler=resume_scheduler)
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        if self._target_critic is not None:
            # Checkpoints written without a target start from the restored critic.
            self._target_critic_stale = "target_critic" not in state
            if not self._target_critic_stale:
                self._target_critic.load_state_dict(state["target_critic"])
        if self.ppo_actor_optimizer is not None and "ppo_actor_optimizer" in state:
            self.ppo_actor_optimizer.load_state_dict(state["ppo_actor_optimizer"])
        if "hybrid_update_count" in state:
            self._hybrid_update_count = int(state["hybrid_update_count"])
