# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Hybrid first-order (APG) + zero-order (PPO) actor-critic optimization."""

from __future__ import annotations

from copy import deepcopy
import math
import time
from typing import Any

import torch
from tensordict import TensorDict

from embodichain.learning.optim.parameter_groups import validate_parameter_groups
from embodichain.learning.rl.utils import build_optimizer, coerce_optimizer_cfg
from embodichain.utils import configclass

from .apg import APG
from .apg_actor_critic import APGActorCritic, APGActorCriticCfg
from .common import (
    _action_bound_penalty,
    _adapt_kl_learning_rate,
    _clipped_surrogate_per_sample,
    _diagonal_gaussian_kl,
)

__all__ = ["HybridAPGActorCritic", "HybridAPGActorCriticCfg"]


@configclass
class HybridAPGActorCriticCfg(APGActorCriticCfg):
    """Configuration for update-level hybrid FO (APG) + ZO (PPO) actor-critic.

    Combines pathwise first-order actor gradients (scaled by ``fo_actor_coef``)
    with on-policy clipped PPO actor epochs (scaled by ``ppo_actor_coef``) on
    the same differentiable rollout trajectories, sharing one TD(lambda) critic.

    Setting ``ppo_before_fo=True`` evaluates PPO surrogate updates against the
    sampling policy ``theta_0`` before applying the preserved first-order actor
    step. Setting ``fo_stop_update`` disables further first-order actor updates
    (and skips split-graph backward replay) once the hybrid update counter
    reaches that threshold.
    """

    fo_actor_coef: float = 1.0
    ppo_actor_coef: float = 1.0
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
    fo_stop_update: int | None = None
    critic_follow_ppo_lr: bool = False


class HybridAPGActorCritic(APGActorCritic):
    """Update-level hybrid first-order APG + zero-order PPO actor-critic.

    Inherits differentiable rollout collection, frozen-critic terminal value
    bootstrapping, TD(lambda) critic fitting, target-critic EMA, and CUDA Graph
    execution from :class:`APGActorCritic`, while adding a dedicated PPO actor
    optimizer and update-order choreography for hybrid FO+ZO training.
    """

    cfg: HybridAPGActorCriticCfg

    def __init__(self, cfg: HybridAPGActorCriticCfg, policy: torch.nn.Module) -> None:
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
        if cfg.fo_stop_update is not None and cfg.fo_stop_update < 0:
            raise ValueError("fo_stop_update must be non-negative.")
        if cfg.ppo_actor_coef > 0.0 and not (
            callable(getattr(policy, "_distribution", None))
            or callable(getattr(policy, "evaluate_actions", None))
        ):
            raise TypeError(
                "Hybrid PPO actor updates require policy._distribution() or policy.evaluate_actions()."
            )
        super().__init__(cfg, policy)
        self.ppo_actor_optimizer: torch.optim.Optimizer | None = None
        self._ppo_actor_initial_lrs: tuple[float, ...] = ()
        if cfg.ppo_actor_coef > 0.0:
            ppo_opt_cfg = deepcopy(coerce_optimizer_cfg(cfg.optimizer))
            if cfg.ppo_actor_lr is not None:
                ppo_opt_cfg.learning_rate = float(cfg.ppo_actor_lr)
            self.ppo_actor_optimizer = build_optimizer(
                self._actor_parameters,
                ppo_opt_cfg,
                modules=self._optimization_modules(),
            )
            self._ppo_actor_initial_lrs = tuple(
                float(group["lr"]) for group in self.ppo_actor_optimizer.param_groups
            )
        self._hybrid_update_count: int = 0

    # -- Capability hooks ------------------------------------------------- #

    @property
    def uses_ppo_actor(self) -> bool:
        return (
            float(self.cfg.ppo_actor_coef) > 0.0
            and self.ppo_actor_optimizer is not None
        )

    @property
    def fo_actor_scale(self) -> float:
        return float(self.cfg.fo_actor_coef)

    @property
    def runs_ppo_before_fo(self) -> bool:
        return bool(self.uses_ppo_actor and self.cfg.ppo_before_fo)

    def fo_step_active(self) -> bool:
        if float(self.cfg.fo_actor_coef) <= 0.0:
            return False
        if self.cfg.fo_stop_update is not None and self._hybrid_update_count >= int(
            self.cfg.fo_stop_update
        ):
            return False
        return True

    def captures_fo_backward(self) -> bool:
        if float(self.cfg.fo_actor_coef) <= 0.0:
            return False
        if self.cfg.fo_stop_update is not None and int(self.cfg.fo_stop_update) <= 0:
            return False
        return True

    def on_update_completed(self) -> None:
        self._hybrid_update_count += 1

    def _needs_old_values(self) -> bool:
        return self.uses_ppo_actor or super()._needs_old_values()

    def sync_critic_learning_rate(self) -> None:
        """Follow the adaptive PPO actor LR when enabled, else the FO schedule."""
        if self.cfg.critic_follow_ppo_lr and self.ppo_actor_optimizer is not None:
            value = float(self.ppo_actor_optimizer.param_groups[0]["lr"])
            for critic_group in self.critic_optimizer.param_groups:
                current = critic_group["lr"]
                if isinstance(current, torch.Tensor):
                    current.fill_(value)
                else:
                    critic_group["lr"] = value
            return
        super().sync_critic_learning_rate()

    # -- PPO surrogate helpers -------------------------------------------- #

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

    def _prepare_critic_batch_extras(
        self,
        transitions: Any,
        inputs: torch.Tensor,
    ) -> dict[str, torch.Tensor | None]:
        if not self.uses_ppo_actor:
            return {}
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
        ppo_old_means = None
        ppo_old_stds = None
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
        return {
            "actor_inputs": ppo_actor_inputs,
            "actions": ppo_actions,
            "old_log_probs": ppo_old_log_probs,
            "old_means": ppo_old_means,
            "old_stds": ppo_old_stds,
        }

    def run_ppo_actor_update(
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
        if not self.uses_ppo_actor:
            return {}
        assert self.ppo_actor_optimizer is not None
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
                    w_sum = w_mb.sum().clamp_min(1.0)
                    surrogate = _clipped_surrogate_per_sample(
                        logratio, adv_mb, clip_coef
                    )
                    actor_loss = (surrogate * w_mb).sum() / w_sum
                    ent_mean = (new_ent * w_mb).sum() / w_sum
                    total_loss = ppo_coef * actor_loss - ent_coef * ent_mean
                    if bound_coef > 0.0 and new_mean is not None:
                        bound_loss = (
                            _action_bound_penalty(new_mean) * w_mb
                        ).sum() / w_sum
                        total_loss = total_loss + bound_coef * bound_loss

                    with torch.no_grad():
                        if (
                            old_means is not None
                            and old_stds is not None
                            and new_mean is not None
                            and new_std is not None
                        ):
                            kl_t = _diagonal_gaussian_kl(
                                old_means[batch],
                                old_stds[batch],
                                new_mean,
                                new_std,
                            )
                        else:
                            kl_t = ((logratio.exp() - 1.0) - logratio).mean()
                        if desired_kl is not None and bool(torch.isfinite(kl_t)):
                            cur_lr = float(
                                self.ppo_actor_optimizer.param_groups[0]["lr"]
                            )
                            new_lr = _adapt_kl_learning_rate(
                                cur_lr,
                                float(kl_t),
                                desired_kl,
                                min_lr=float(self.cfg.ppo_min_lr),
                                max_lr=float(self.cfg.ppo_max_lr),
                            )
                            base_lrs = self._ppo_actor_initial_lrs
                            if (
                                len(base_lrs)
                                == len(self.ppo_actor_optimizer.param_groups)
                                and len(base_lrs) > 1
                                and base_lrs[0] > 0.0
                            ):
                                base0 = base_lrs[0]
                                for group, base_lr in zip(
                                    self.ppo_actor_optimizer.param_groups,
                                    base_lrs,
                                    strict=True,
                                ):
                                    group["lr"] = (
                                        new_lr
                                        if base_lr == base0
                                        else new_lr * (base_lr / base0)
                                    )
                            else:
                                for group in self.ppo_actor_optimizer.param_groups:
                                    group["lr"] = new_lr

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
                                "HybridAPGActorCritic produced non-finite PPO actor gradients."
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

    # -- Hybrid finish_update orchestration ------------------------------- #

    def finish_update(self) -> dict[str, float]:
        """Apply optional PPO actor epochs and FO actor update, then regress the critic."""
        use_ppo = self.uses_ppo_actor
        run_ppo_first = self.runs_ppo_before_fo
        saved_fo_grads: list[torch.Tensor | None] | None = None
        fo_active = self.fo_step_active()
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
            need_fo_kl = fo_active and self._fo_kl_enabled()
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
            metrics = APG.finish_update(self)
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
        self._critic_batches = []
        self._update_critic_normalizer(sequences)
        targets, old_values = self._compute_critic_targets(
            sequences, need_old_values=self._needs_old_values()
        )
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
            ppo_metrics = self.run_ppo_actor_update(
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
                need_fo_kl = fo_active and self._fo_kl_enabled()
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
                fo_metrics = APG.finish_update(self)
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

        old_vals_active = None if old_values is None else old_values[active]
        metrics.update(
            self._fit_critic(
                inputs,
                targets,
                weights,
                old_values_active=old_vals_active,
                target_mean=target_mean,
                weight_mean=weight_mean,
            )
        )
        metrics["critic_seconds"] = time.perf_counter() - critic_started
        return metrics

    def cancel_update(self) -> None:
        super().cancel_update()
        if self.ppo_actor_optimizer is not None:
            self.ppo_actor_optimizer.zero_grad(set_to_none=True)

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        if self.ppo_actor_optimizer is not None:
            state["ppo_actor_optimizer"] = self.ppo_actor_optimizer.state_dict()
            state["hybrid_update_count"] = int(self._hybrid_update_count)
        return state

    def validate_state_dict(
        self, state: dict[str, Any], *, resume_scheduler: str = "restore"
    ) -> None:
        super().validate_state_dict(state, resume_scheduler=resume_scheduler)
        if self.ppo_actor_optimizer is not None and "ppo_actor_optimizer" in state:
            validate_parameter_groups(
                self.ppo_actor_optimizer, state["ppo_actor_optimizer"]
            )

    def _load_state_dict(self, state: dict[str, Any], *, resume_scheduler: str) -> None:
        super()._load_state_dict(state, resume_scheduler=resume_scheduler)
        if self.ppo_actor_optimizer is not None and "ppo_actor_optimizer" in state:
            self.ppo_actor_optimizer.load_state_dict(state["ppo_actor_optimizer"])
        if "hybrid_update_count" in state:
            self._hybrid_update_count = int(state["hybrid_update_count"])
