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
"""Worklog CG-NablaPO strategy built on merged EmbodiChain ``_TruncatedBPTTCUDAGraphRunner``.

Explicitly attributed as a local worklog experimental extension inspired by
Nabla Engine's NablaPO algorithm (NOT part of upstream EmbodiChain PR #1392).

Shares the exact same DexSim MuJoCo differentiable physics + Critic TD(lambda) CUDA Graph
as native ``cg_shac``, and adds NablaPO's three stabilization pillars:
  1. Graph-safe per-sample live median-relative action-adjoint clipping (``kappa``),
     invariant to batch size ``B``, horizon ``H``, and robot actuator gain scale.
  2. RMS-normalized fixed-radius physical action targets
     ``y_t = clamp(clamp(pi(o_t), -B, B) + delta * g_tilde / RMS(g_tilde), -B, B)``.
  3. ``K`` multi-step actor MSE regression updates per physics backward pass
     (recovering multi-update policy step density at large ``B = 4,096`` at near-zero
     extra physics cost).
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from embodichain.learning.rl._truncated_bptt_cuda_graph import (
    _TruncatedBPTTCUDAGraphRunner,
    _actor_action_and_entropy,
    _eval_critic_value,
)
from embodichain.learning.rl.algo import APGActorCritic
from embodichain.learning.rl.bptt import TruncatedBPTTStrategy
from embodichain.learning.rl.gradients import BatchedGradientNormStats
from embodichain.utils.cuda_graph import iter_tensor_tree

from .rewards_v2 import annealed_target_step_rms

if TYPE_CHECKING:
    from embodichain.learning.rl.differentiable_trainer import DifferentiableTrainer


def clip_batched_gradient_norm_median_graphsafe(
    gradient: torch.Tensor,
    kappa: float,
    stats: BatchedGradientNormStats | None = None,
) -> torch.Tensor:
    """Exact live per-sample median-relative clipping without dynamic boolean indexing.

    Computes ``g_tilde_i = g_i * min(1, kappa * median_live(||g||_2) / ||g_i||_2)``
    where ``live`` includes finite rows with strictly positive L2 norm.
    """
    if kappa <= 0.0:
        return gradient
    if gradient.ndim < 2:
        raise ValueError("gradient must have a leading batch dimension.")

    flat = gradient.flatten(start_dim=1)
    finite_rows = torch.isfinite(flat).all(dim=1, keepdim=True)
    finite_values = torch.where(finite_rows, flat, torch.zeros_like(flat))
    max_abs = finite_values.abs().amax(dim=1, keepdim=True)
    safe_max_abs = max_abs.clamp_min(1.0e-12)
    scaled_norm = (finite_values / safe_max_abs).norm(dim=1, keepdim=True)
    raw_norm = max_abs * scaled_norm

    norm_1d = raw_norm.squeeze(1)
    finite_1d = finite_rows.squeeze(1) & torch.isfinite(norm_1d)
    live_1d = finite_1d & (norm_1d > 0.0)

    inf_fill = torch.full_like(norm_1d, float("inf"))
    sorted_vals, _ = torch.sort(torch.where(live_1d, norm_1d, inf_fill))
    n_live = live_1d.to(torch.int64).sum()
    mid_idx = ((n_live.clamp_min(1) - 1) // 2).unsqueeze(0)
    med_raw = sorted_vals.index_select(0, mid_idx).squeeze(0)
    has_live = n_live > 0
    safe_med = torch.where(
        has_live & torch.isfinite(med_raw), med_raw, torch.zeros_like(med_raw)
    )
    threshold = (float(kappa) * safe_med).clamp_min(1.0e-12)

    if stats is not None:
        with torch.no_grad():
            detached_norm = norm_1d.detach()
            finite_norm = torch.where(
                finite_1d.detach(), detached_norm, torch.zeros_like(detached_norm)
            )
            stats.norm_sum.add_(finite_norm.sum())
            stats.finite_rows.add_(finite_1d.detach().sum())
            stats.rows.add_(detached_norm.numel())
            stats.clipped_rows.add_(
                (live_1d.detach() & (detached_norm > threshold.detach())).sum()
            )
            stats.nonfinite_rows.add_((~finite_1d.detach()).sum())
            if finite_norm.numel():
                stats.norm_max.copy_(torch.maximum(stats.norm_max, finite_norm.max()))

    scale = (threshold / raw_norm.clamp_min(1.0e-12)).clamp(max=1.0)
    scale = torch.where(finite_rows & has_live, scale, torch.zeros_like(scale))
    broadcast_shape = (-1,) + (1,) * (gradient.ndim - 1)
    safe_gradient = torch.where(
        finite_rows.view(broadcast_shape), gradient, torch.zeros_like(gradient)
    )
    return safe_gradient * scale.view(broadcast_shape)


class _NablaPOCUDAGraphRunner(_TruncatedBPTTCUDAGraphRunner):
    """CUDA-Graph runner for CG-NablaPO built directly on EmbodiChain's runner."""

    def __init__(
        self,
        *,
        median_kappa: float = 3.0,
        target_step_rms: float = 0.08,
        target_step_rms_final: float | None = None,
        anneal_start_frac: float = 0.30,
        total_updates: int = 0,
        target_steps: int = 6,
        target_minibatch_size: int = 0,
        target_action_bound: float = 4.0,
        warmup_steps: int = 2,
        capture_critic_update: bool = True,
        track_episode_stats: bool = False,
    ) -> None:
        super().__init__(
            warmup_steps=warmup_steps,
            capture_critic_update=capture_critic_update,
            track_episode_stats=track_episode_stats,
        )
        self.median_kappa = float(median_kappa)
        self.target_step_rms = float(target_step_rms)
        self.target_step_rms_final = (
            None if target_step_rms_final is None else float(target_step_rms_final)
        )
        self.anneal_start_frac = float(anneal_start_frac)
        self.total_updates = int(total_updates)
        self._update_count = 0
        self.target_steps = int(target_steps)
        self.target_minibatch_size = int(target_minibatch_size)
        self.target_action_bound = float(target_action_bound)
        self._g_actor_obs_buf: torch.Tensor | None = None
        self._g_action_grad_buf: torch.Tensor | None = None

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
        del zero_grads_inplace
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

            action, step_ent = _actor_action_and_entropy(
                policy,
                obs_norm,
                critic_obs=critic_in_t,
                deterministic=deterministic,
                compute_entropy=True,
            )
            if clip_actions:
                assert (
                    self._g_action_low is not None and self._g_action_high is not None
                )
                action = torch.maximum(
                    torch.minimum(action, self._g_action_high),
                    self._g_action_low,
                )
            actions_list.append(action)

            next_obs, rew, term, trunc, info = env.step(action)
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
            all_vals = _eval_critic_value(
                policy, succ_stacked.reshape(horizon * B, -1)
            ).reshape(horizon, B)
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
                entropy_accum = entropy_accum + discount * weight * step_ent.detach()

            if is_ac:
                assert all_vals is not None
                if t + 1 < horizon:
                    boot_val = torch.where(done_list[t], all_vals[t], zeros)
                else:
                    boot_val = all_vals[t]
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

        self._g_loss.copy_(loss.detach())
        self._g_obj.copy_(objective.detach())
        self._g_ent.copy_(entropy_mean.detach())

        # Differentiate closed-loop ascent objective w.r.t. action sequence inside CUDA Graph
        ascent_total = returns.sum()
        raw_grads = torch.autograd.grad(
            ascent_total, actions_list, retain_graph=False, allow_unused=True
        )
        for t, g in enumerate(raw_grads):
            if g is None:
                self._g_action_grad_buf[t].zero_()
            else:
                self._g_action_grad_buf[t].copy_(g.detach())

        end_tensors, end_meta = env.capture_checkpoint_state()
        for dst, src in zip(self._out_state, end_tensors, strict=True):
            dst.copy_(src.detach())
        end_meta_tensors = iter_tensor_tree(end_meta)
        for dst, src in zip(self._out_meta_tensors, end_meta_tensors, strict=True):
            dst.copy_(src.detach())
        self._out_obs.copy_(obs.detach())

    def _actor_mean_from_norm_obs(
        self, policy: nn.Module, obs_norm: torch.Tensor
    ) -> torch.Tensor:
        actor_norm = getattr(policy, "actor_obs_normalizer", None)
        actor_in = actor_norm(obs_norm) if actor_norm is not None else obs_norm
        return policy.actor(actor_in)

    def run_update(
        self,
        trainer: DifferentiableTrainer,
        *,
        segment_length: int,
    ) -> tuple[int, dict[str, float]]:
        if trainer.collector._observation is None:
            trainer.collector.reset(seed=trainer.cfg.rollout_seed)

        env: Any = trainer.env
        algo = trainer.algorithm
        policy = trainer.policy
        device = algo.device
        key = self._capture_key(trainer, segment_length)

        prev_graph_mode = getattr(env, "graph_capture_mode", False)
        has_graph_mode_attr = hasattr(env, "graph_capture_mode")

        try:
            if self._captured_key != key or self._graph is None:
                self._capture_graph(trainer, segment_length)

            assert self._stream is not None
            assert self._graph is not None
            assert self._out_obs is not None
            assert self._g_obs_raw_buf is not None
            assert self._g_actor_obs_buf is not None
            assert self._g_action_grad_buf is not None
            assert self._g_critic_w_buf is not None
            assert self._g_loss is not None
            assert self._g_obj is not None
            assert self._g_ent is not None
            assert self._grad_stats is not None

            stream = self._stream
            caller_stream = torch.cuda.current_stream(device)
            if caller_stream != stream:
                stream.wait_stream(caller_stream)

            with torch.cuda.stream(stream):
                # 1. Refresh normalizer & sync env input state
                self._refresh_normalizer_buffers(trainer)
                self._sync_env_into_input_buffers(env)

                # 2. Replay H-step physics + frozen critic + action-adjoint CUDA Graph
                self._graph.replay()

                # 3. Advance static state + meta tensors (_out -> _in) and rebind env
                for dst, src in zip(self._in_state, self._out_state, strict=True):
                    dst.copy_(src)
                for dst, src in zip(
                    self._in_meta_tensors, self._out_meta_tensors, strict=True
                ):
                    dst.copy_(src)
                self._bind_env_to_static_state(env, obs=self._out_obs)
                trainer.collector.set_observation(self._out_obs)

                # 4. Pillar 1: Per-sample median-relative action-adjoint clipping
                actor_started = time.perf_counter()
                flat_obs = self._g_actor_obs_buf.reshape(
                    -1, self._g_actor_obs_buf.shape[-1]
                )
                flat_grads = self._g_action_grad_buf.reshape(
                    -1, self._g_action_grad_buf.shape[-1]
                )
                flat_w = self._g_critic_w_buf.reshape(-1)
                self._zero_grad_stats_inplace()
                if self.median_kappa > 0.0:
                    clipped_grads = clip_batched_gradient_norm_median_graphsafe(
                        flat_grads, self.median_kappa, stats=self._grad_stats
                    )
                else:
                    finite_r = torch.isfinite(flat_grads).all(dim=-1, keepdim=True)
                    clipped_grads = torch.where(
                        finite_r, flat_grads, torch.zeros_like(flat_grads)
                    )

                # 5. Pillar 2: RMS-normalized fixed-radius physical action targets
                row_norms = clipped_grads.norm(dim=-1)
                live = (flat_w > 0.0) & (row_norms > 0.0)
                live_f = live.to(torch.float32)
                live_cnt = live_f.sum()
                act_dim = float(flat_grads.shape[-1])

                cur_step_rms = annealed_target_step_rms(
                    self._update_count,
                    initial_rms=self.target_step_rms,
                    final_rms=self.target_step_rms_final,
                    total_updates=self.total_updates,
                    anneal_start_frac=self.anneal_start_frac,
                )

                with torch.no_grad():
                    base_actions = self._actor_mean_from_norm_obs(
                        policy, flat_obs
                    ).detach()
                    mean_sq = (clipped_grads.square().sum(dim=-1) * live_f).sum() / (
                        live_cnt.clamp_min(1.0) * act_dim
                    )
                    rms = torch.sqrt(mean_sq + 1.0e-30)
                    eta = torch.where(
                        live_cnt > 0.0,
                        float(cur_step_rms) / rms,
                        torch.zeros_like(rms),
                    )
                    bound = float(self.target_action_bound)
                    if bound > 0.0:
                        targets = torch.clamp(
                            torch.clamp(base_actions, -bound, bound)
                            + eta * clipped_grads,
                            -bound,
                            bound,
                        )
                        live_reg = live | (base_actions.abs().amax(dim=-1) > bound)
                    else:
                        targets = base_actions + eta * clipped_grads
                        live_reg = live
                    reg_w = live_reg.to(torch.float32)
                    reg_denom = reg_w.sum().clamp_min(1.0)

                # 6. Pillar 3: K-step actor MSE regression onto analytical targets
                n_total = int(flat_obs.shape[0])
                mb_size = (
                    n_total
                    if self.target_minibatch_size <= 0
                    or self.target_minibatch_size >= n_total
                    else int(self.target_minibatch_size)
                )
                actor_params = tuple(algo._optimization_parameters())
                mse_sum = torch.zeros((), dtype=torch.float32, device=device)
                gn_sum = torch.zeros((), dtype=torch.float32, device=device)
                steps_done = 0
                loss_val = float(self._g_loss.item())
                obj_val = float(self._g_obj.item())
                ent_val = float(self._g_ent.item())
                loss_finite = math.isfinite(loss_val)

                if loss_finite and float(reg_w.sum().item()) > 0.0:
                    for _ in range(self.target_steps):
                        if mb_size < n_total:
                            idx = torch.randint(0, n_total, (mb_size,), device=device)
                            obs_mb = flat_obs[idx]
                            tgt_mb = targets[idx]
                            w_mb = reg_w[idx]
                            denom_mb = w_mb.sum().clamp_min(1.0)
                        else:
                            obs_mb = flat_obs
                            tgt_mb = targets
                            w_mb = reg_w
                            denom_mb = reg_denom
                        pred = self._actor_mean_from_norm_obs(policy, obs_mb)
                        mse_loss = (
                            (pred - tgt_mb).square().mean(dim=-1) * w_mb
                        ).sum() / denom_mb
                        algo.optimizer.zero_grad(set_to_none=True)
                        mse_loss.backward()
                        gn = torch.nn.utils.clip_grad_norm_(
                            actor_params, algo.cfg.max_grad_norm
                        )
                        if bool(torch.isfinite(mse_loss) & torch.isfinite(gn)):
                            algo._after_gradient_clip()
                            algo.optimizer.step()
                            mse_sum = mse_sum + mse_loss.detach()
                            gn_sum = gn_sum + gn.detach()
                            steps_done += 1
                        else:
                            algo.optimizer.zero_grad(set_to_none=True)
                    if steps_done > 0:
                        algo._step_scheduler()

                skipped_update = 0.0 if (loss_finite and steps_done > 0) else 1.0
                actor_seconds = time.perf_counter() - actor_started

                # 7. Update observation normalizer
                if trainer.observation_normalizer is not None and skipped_update == 0.0:
                    obs_raw_flat = self._g_obs_raw_buf.reshape(
                        -1, self._g_obs_raw_buf.shape[-1]
                    )
                    if bool(torch.isfinite(obs_raw_flat).all()):
                        trainer.observation_normalizer.update(obs_raw_flat)

                if self.track_episode_stats:
                    self._update_episode_trackers(trainer, segment_length)

                metrics: dict[str, float] = {
                    "loss": float(loss_val),
                    "objective": float(obj_val),
                    "entropy": float(ent_val),
                    "grad_norm": float(gn_sum.item()) / max(steps_done, 1),
                    "target_mse_loss": float(mse_sum.item()) / max(steps_done, 1),
                    "target_grad_rms": float(rms.item()),
                    "target_step_rms": float(cur_step_rms),
                    "target_live_fraction": float(live_cnt.item()) / max(n_total, 1),
                    "skipped_update": float(skipped_update),
                    "learning_rate": float(algo.current_learning_rate()),
                    "actor_seconds": float(actor_seconds),
                    "cuda_graph_replayed": 1.0,
                }
                self._update_count += 1
                metrics.update(self._grad_stats.metrics())

                # 8. Replay captured Critic TD(lambda) CUDA Graph
                if isinstance(algo, APGActorCritic):
                    if skipped_update == 0.0:
                        metrics.update(self._run_critic_update(trainer, segment_length))
                    else:
                        metrics["critic_seconds"] = 0.0

            if caller_stream != stream:
                caller_stream.wait_stream(stream)
            return segment_length, metrics
        finally:
            if has_graph_mode_attr:
                env.graph_capture_mode = prev_graph_mode


class CUDAGraphNablaPOStrategy(TruncatedBPTTStrategy):
    """Drop-in ``TruncatedBPTTStrategy`` using ``_NablaPOCUDAGraphRunner``."""

    canonical_mode = "cuda_graph_nablapo"

    def __init__(
        self,
        *,
        median_kappa: float = 3.0,
        target_step_rms: float = 0.08,
        target_step_rms_final: float | None = None,
        anneal_start_frac: float = 0.30,
        total_updates: int = 0,
        target_steps: int = 6,
        target_minibatch_size: int = 0,
        target_action_bound: float = 4.0,
        warmup_steps: int = 2,
        capture_critic_update: bool = True,
        track_episode_stats: bool = False,
    ) -> None:
        super().__init__(
            use_cuda_graph=True,
            warmup_steps=warmup_steps,
            capture_critic_update=capture_critic_update,
            track_episode_stats=track_episode_stats,
        )
        self._cuda_graph_runner = _NablaPOCUDAGraphRunner(
            median_kappa=median_kappa,
            target_step_rms=target_step_rms,
            target_step_rms_final=target_step_rms_final,
            anneal_start_frac=anneal_start_frac,
            total_updates=total_updates,
            target_steps=target_steps,
            target_minibatch_size=target_minibatch_size,
            target_action_bound=target_action_bound,
            warmup_steps=warmup_steps,
            capture_critic_update=capture_critic_update,
            track_episode_stats=track_episode_stats,
        )
