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
"""Shared, benchmark-local physics rollout and terminal bootstrapping.

The baseline CG-SHAC path still uses the upstream strategy. The experimental
SHAC runner differentiates the scalar loss. NablaPO differentiates the sum
of returns with respect to each bounded action instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from embodichain.learning.rl._truncated_bptt_cuda_graph import (
    _actor_action_and_entropy,
    _eval_critic_value,
    _TruncatedBPTTCUDAGraphRunner,
)
from embodichain.learning.rl.algo import APGActorCritic
from embodichain.learning.rl.gradients import BatchedGradientNormStats
from embodichain.utils.cuda_graph import iter_tensor_tree

if TYPE_CHECKING:
    from embodichain.learning.rl.differentiable_trainer import DifferentiableTrainer

    from ..experiments.diagnostics import WindowTrace


__all__: list[str] = []

_GENERATOR_STATE = frozenset({"rng_state", "cmd_rng_state", "obs_noise_rng_state"})


class _LocomotionGraph(_TruncatedBPTTCUDAGraphRunner):
    _entropy_coef: float = 0.0
    _detach_bootstrap: bool = False
    _advance_rng: bool = False
    trace: WindowTrace | None = None
    _g_actor_obs_buf: torch.Tensor | None = None
    _g_action_grad_buf: torch.Tensor | None = None

    def _bind_env_to_static_state(
        self, env: Any, *, obs: torch.Tensor | None = None
    ) -> None:
        if not self._advance_rng or obs is None:
            # Capture and explicit checkpoint restoration must replay all state.
            super()._bind_env_to_static_state(env, obs=obs)
            return
        # Graph replay has already advanced these three device generators.
        # Rewind neither them nor the original metadata retained for capture.
        if not isinstance(self._in_meta, dict) or getattr(env, "_managed", False):
            raise TypeError("Advancing RNGs requires a locomotion checkpoint mapping.")
        meta = {k: v for k, v in self._in_meta.items() if k not in _GENERATOR_STATE}
        env.restore_checkpoint_state(self._in_state, meta)

    def _prepare_backward(
        self, trainer: DifferentiableTrainer, horizon: int, zero_grads: bool
    ) -> None:
        """Initialize per-capture gradients before the first action."""

    def _on_action(self, t: int, raw: torch.Tensor, action: torch.Tensor) -> None:
        """Register any per-action hooks while tracing the forward pass."""

    def _differentiate(
        self,
        returns: torch.Tensor,
        actions_list: list[torch.Tensor],
        loss: torch.Tensor,
    ) -> None:
        raise NotImplementedError

    def _allocate_static_buffers(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
    ) -> None:
        super()._allocate_static_buffers(trainer, horizon)
        device = trainer.algorithm.device
        B = int(trainer.env.num_envs)
        obs_dim = int(trainer.env.single_observation_space.shape[-1])
        act_dim = int(trainer.env.single_action_space.shape[-1])
        self._g_actor_obs_buf = torch.empty(
            (horizon, B, obs_dim), dtype=torch.float32, device=device
        )
        self._g_action_grad_buf = torch.empty(
            (horizon, B, act_dim), dtype=torch.float32, device=device
        )
        if self._grad_stats is None:
            self._grad_stats = BatchedGradientNormStats(device)

    def _rollout_and_backward(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
        *,
        zero_grads_inplace: bool,
    ) -> None:
        """Graph-capturable H-step rollout + exact action adjoint extraction."""
        self._prepare_backward(trainer, horizon, zero_grads_inplace)
        env: Any = trainer.env
        policy = trainer.policy
        algo = trainer.algorithm
        is_ac = isinstance(algo, APGActorCritic)
        gamma = float(algo.cfg.gamma)
        deterministic = bool(trainer.cfg.deterministic_actions)
        clip_actions = bool(trainer.cfg.clip_actions_to_space)
        use_separate_critic_obs = bool(
            getattr(policy, "uses_separate_critic_obs", False)
        )

        assert self._in_meta is not None
        assert self._out_obs is not None
        assert self._g_obs_raw_buf is not None
        assert self._g_actor_obs_buf is not None
        assert self._g_action_grad_buf is not None
        assert self._g_critic_in_buf is not None
        assert self._g_critic_succ_buf is not None
        assert self._g_rew_buf is not None
        assert self._g_cont_buf is not None
        assert self._g_done_buf is not None
        assert self._g_critic_w_buf is not None
        assert self._g_loss is not None
        assert self._g_obj is not None
        assert self._g_ent is not None

        state_in = tuple(t.clone() for t in self._in_state)
        obs = env.restore_checkpoint_state(state_in, self._in_meta)

        B = int(env.num_envs)
        device = algo.device
        ones = torch.ones(B, dtype=torch.float32, device=device)
        zeros = torch.zeros(B, dtype=torch.float32, device=device)

        actions_list: list[torch.Tensor] = []
        rewards_list: list[torch.Tensor] = []
        cont_list: list[torch.Tensor] = []
        done_list: list[torch.Tensor] = []
        valid_list: list[torch.Tensor | None] = []
        succ_norm_list: list[torch.Tensor] = []
        ent_list: list[torch.Tensor | None] = []

        for t in range(horizon):
            obs_raw = obs
            obs_norm = self._normalize_obs_static(obs_raw)
            critic_in_t = obs_raw if use_separate_critic_obs else obs_norm
            self._g_obs_raw_buf[t].copy_(obs_raw.detach())
            self._g_actor_obs_buf[t].copy_(obs_norm.detach())
            self._g_critic_in_buf[t].copy_(critic_in_t.detach())

            # Newer SDKs append optional PPO statistics to these two values.
            action, step_ent = _actor_action_and_entropy(
                policy,
                obs_norm,
                critic_obs=critic_in_t,
                deterministic=deterministic,
                compute_entropy=True,
            )[:2]
            raw = action
            if clip_actions:
                assert (
                    self._g_action_low is not None and self._g_action_high is not None
                )
                action = torch.maximum(
                    torch.minimum(action, self._g_action_high),
                    self._g_action_low,
                )
            self._on_action(t, raw, action)
            actions_list.append(action)

            if self.trace is not None:
                self.trace.observe(t, raw, env)
            if self.trace is not None and self.trace.substeps is not None:
                result = env.step(action, trace_buffers=self.trace.substeps.buffers(t))
            else:
                result = env.step(action)
            next_obs, rew, term, trunc, info = result
            if self.trace is not None:
                self.trace.candidates(t, info)
            done = term | trunc

            term_obs = info.get("terminal_observation")
            if term_obs is not None:
                succ_raw = torch.where(done.unsqueeze(-1), term_obs, next_obs)
            else:
                succ_raw = next_obs
            succ_critic = (
                succ_raw
                if use_separate_critic_obs
                else self._normalize_obs_static(succ_raw)
            )

            soft = info.get("continuation")
            valid_t = info.get("valid")
            next_valid_t = info.get("next_valid")
            if valid_t is not None or soft is not None or next_valid_t is not None:
                self._has_weighted_critic = True

            not_term = (~term).to(rew.dtype)
            cont_t = not_term if soft is None else soft.to(rew.dtype) * not_term
            if next_valid_t is not None:
                nv_f = next_valid_t.to(rew.dtype).detach()
                cont_t = cont_t * nv_f
                rew_eff = rew * nv_f
            else:
                rew_eff = rew

            self._g_critic_succ_buf[t].copy_(succ_critic.detach())
            self._g_rew_buf[t].copy_(rew_eff.detach())
            self._g_cont_buf[t].copy_(cont_t.detach())
            self._g_done_buf[t].copy_(done.detach())

            rewards_list.append(rew_eff)
            cont_list.append(cont_t)
            done_list.append(done)
            valid_list.append(
                None if valid_t is None else valid_t.to(rew.dtype).detach()
            )
            succ_norm_list.append(succ_critic)
            ent_list.append(step_ent)
            obs = next_obs

        if is_ac:
            succ_stacked = torch.stack(succ_norm_list, dim=0)
            obs_flat = succ_stacked.reshape(horizon * B, -1)
            if getattr(algo, "_target_critic", None) is None:
                values = _eval_critic_value(policy, obs_flat)
            else:
                # Use the same successor values for the actor and critic targets.
                values = algo._bootstrap_value(obs_flat)
            all_vals = values.reshape(horizon, B)
        else:
            all_vals = None

        returns = torch.zeros_like(ones)
        entropy_accum = torch.zeros_like(ones)
        weight = ones
        discount = ones

        for t in range(horizon):
            vt = valid_list[t]
            if vt is not None:
                weight = weight * vt
            self._g_critic_w_buf[t].copy_(weight.detach())

            returns = returns + discount * weight * rewards_list[t]
            step_ent = ent_list[t]
            if step_ent is not None:
                if not self._entropy_coef:
                    step_ent = step_ent.detach()
                entropy_accum = entropy_accum + discount * weight * step_ent

            if is_ac:
                assert all_vals is not None
                if t + 1 < horizon:
                    boot_val = torch.where(done_list[t], all_vals[t], zeros)
                else:
                    boot_val = all_vals[t]
                if self._detach_bootstrap:
                    boot_val = boot_val.detach()
                returns = returns + discount * gamma * weight * cont_list[t] * boot_val
                weight = weight * cont_list[t]
                discount = discount * gamma
                weight = torch.where(done_list[t], ones, weight)
                discount = torch.where(done_list[t], ones, discount)
            else:
                discount = torch.where(done_list[t], ones, discount * gamma)

        divisor = float(horizon) if (is_ac and bool(algo.cfg.normalize_return)) else 1.0
        objective = returns.mean() / divisor
        entropy_mean = entropy_accum.mean() / divisor
        loss = -objective
        if self._entropy_coef:
            loss = loss - self._entropy_coef * entropy_mean

        self._g_loss.copy_(loss.detach())
        self._g_obj.copy_(objective.detach())
        self._g_ent.copy_(entropy_mean.detach())

        self._differentiate(returns, actions_list, loss)

        end_tensors, end_meta = env.capture_checkpoint_state()
        for dst, src in zip(self._out_state, end_tensors, strict=True):
            dst.copy_(src.detach())
        end_meta_tensors = iter_tensor_tree(end_meta)
        for dst, src in zip(self._out_meta_tensors, end_meta_tensors, strict=True):
            dst.copy_(src.detach())
        self._out_obs.copy_(obs.detach())
