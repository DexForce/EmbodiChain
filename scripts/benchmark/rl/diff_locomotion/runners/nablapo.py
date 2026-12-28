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
"""Benchmark CG-NablaPO strategy built on EmbodiChain ``_TruncatedBPTTCUDAGraphRunner``.

Both methods share a physics rollout and critic update. For each rollout,
CG-NablaPO constructs bounded targets from the policy mean and the normalized
action gradients, then fits the actor to those fixed targets. It clips the
gradients relative to the median of live rows after backpropagation. The
optional step-limit control also clips each action during backpropagation.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from embodichain.learning.rl.algo import APGActorCritic
from embodichain.learning.rl.bptt import TruncatedBPTTStrategy
from embodichain.learning.rl.gradients import clip_batched_gradient_norm

from ..algorithms.fitting import fit_actions
from ..algorithms.targets import (
    annealed_target_step_rms,
    clip_batched_gradient_norm_median_graphsafe,
    make_targets,
)
from ..experiments.fit_probe import FitProbe, sampling_seed
from .rollout import _LocomotionGraph

if TYPE_CHECKING:
    from embodichain.learning.rl.differentiable_trainer import DifferentiableTrainer

__all__ = ["CUDAGraphNablaPOStrategy", "clip_batched_gradient_norm_median_graphsafe"]


class _NablaPOCUDAGraphRunner(_LocomotionGraph):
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
        advance_rng: bool = False,
        step_adjoint_limit: float = 0.0,
        sample_seed: int | None = None,
        fit_log: Path | None = None,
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
        if target_steps <= 0 or target_minibatch_size < 0:
            raise ValueError("Check the number of actor fits and the minibatch size.")
        if not math.isfinite(step_adjoint_limit) or step_adjoint_limit < 0:
            raise ValueError("Expected a finite, nonnegative action gradient limit.")
        self.step_adjoint_limit = float(step_adjoint_limit)
        self._advance_rng = advance_rng
        self._sample_seed = sample_seed
        self._generator: torch.Generator | None = None
        self._fit_log = fit_log
        self._probe: FitProbe | None = None

    def _on_action(self, t: int, raw: torch.Tensor, action: torch.Tensor) -> None:
        if not self.step_adjoint_limit or not action.requires_grad:
            return

        def limit_step(g: torch.Tensor) -> torch.Tensor:
            if self.trace is not None:
                self.trace.raw_adjoint[t].copy_(g.detach())
            # This runner differentiates a sum. SHAC differentiates a reduced
            # loss and scales the threshold by the same reduction factor.
            clipped = clip_batched_gradient_norm(g, self.step_adjoint_limit)
            # autograd.grad can return an action's incoming gradient even when
            # the hook passed a clipped value to its predecessors.
            assert self._g_action_grad_buf is not None
            self._g_action_grad_buf[t].copy_(clipped.detach())
            return clipped

        # The hook also changes gradients passed to earlier actions.
        action.register_hook(limit_step)

    def _differentiate(
        self,
        returns: torch.Tensor,
        actions_list: list[torch.Tensor],
        loss: torch.Tensor,
    ) -> None:
        assert self._g_action_grad_buf is not None
        # Differentiate closed-loop ascent objective w.r.t. action sequence inside CUDA Graph
        if self.step_adjoint_limit:
            self._g_action_grad_buf.zero_()
            if self.trace is not None:
                self.trace.raw_adjoint.zero_()
        ascent_total = returns.sum()
        raw_grads = torch.autograd.grad(
            ascent_total, actions_list, retain_graph=False, allow_unused=True
        )
        for t, g in enumerate(raw_grads):
            if g is None:
                self._g_action_grad_buf[t].zero_()
            elif not self.step_adjoint_limit:
                self._g_action_grad_buf[t].copy_(g.detach())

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
                if self._sample_seed is not None:
                    if self._generator is None:
                        self._generator = torch.Generator(device=device)
                    self._generator.manual_seed(
                        sampling_seed(self._sample_seed, self._update_count + 1)
                    )
                if self._fit_log is not None and self._probe is None:
                    self._probe = FitProbe(self._fit_log, self.target_steps, device)
                probe = self._probe
                if probe is not None:
                    probe.begin(self._update_count + 1)

                # Replay physics once, independently of the number of actor fits.
                self._refresh_normalizer_buffers(trainer)
                self._sync_env_into_input_buffers(env)

                self._graph.replay()
                if probe is not None:
                    probe.mark(1)

                # Advance the environment and rebind the graph inputs.
                for dst, src in zip(self._in_state, self._out_state, strict=True):
                    dst.copy_(src)
                for dst, src in zip(
                    self._in_meta_tensors, self._out_meta_tensors, strict=True
                ):
                    dst.copy_(src)
                self._bind_env_to_static_state(env, obs=self._out_obs)
                trainer.collector.set_observation(self._out_obs)

                # Clip the action derivatives before constructing fixed targets.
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
                    batch = make_targets(
                        base_actions,
                        clipped_grads,
                        flat_w,
                        step_rms=cur_step_rms,
                        bound=self.target_action_bound,
                    )
                observe = probe.measure if probe is not None and probe.inspect else None
                if self.trace is not None:
                    observe = self.trace.observe_fit(
                        batch,
                        clipped_grads,
                        lambda: self._actor_mean_from_norm_obs(policy, flat_obs),
                    )
                loss_val = float(self._g_loss.item())
                obj_val = float(self._g_obj.item())
                ent_val = float(self._g_ent.item())
                if probe is not None:
                    probe.mark(2)
                result = None
                if math.isfinite(loss_val):
                    result = fit_actions(
                        lambda x: self._actor_mean_from_norm_obs(policy, x),
                        algo._optimization_parameters(),
                        algo.optimizer,
                        flat_obs,
                        batch,
                        steps=self.target_steps,
                        batch_size=self.target_minibatch_size,
                        max_grad_norm=algo.cfg.max_grad_norm,
                        after_clip=algo._after_gradient_clip,
                        generator=self._generator,
                        observe=observe,
                    )
                steps_done = result.completed if result is not None else 0
                if steps_done:
                    algo._step_scheduler()
                if probe is not None:
                    probe.mark(3)
                skipped_update = float(steps_done == 0)
                actor_seconds = time.perf_counter() - actor_started

                # Update observation statistics once per successful window.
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
                    "grad_norm": (
                        float(result.norm_sum) / max(steps_done, 1) if result else 0.0
                    ),
                    "target_mse_loss": (
                        float(result.loss_sum) / max(steps_done, 1) if result else 0.0
                    ),
                    "target_grad_rms": float(batch.gradient_rms),
                    "target_step_rms": float(cur_step_rms),
                    "target_live_fraction": float(batch.live_count) / len(flat_obs),
                    "actual_fit_steps": float(steps_done),
                    "skipped_update": float(skipped_update),
                    "learning_rate": float(algo.current_learning_rate()),
                    "actor_seconds": float(actor_seconds),
                    "cuda_graph_replayed": 1.0,
                }
                self._update_count += 1
                metrics.update(self._grad_stats.metrics())

                # Reuse the captured critic TD(lambda) update.
                if isinstance(algo, APGActorCritic):
                    if skipped_update == 0.0:
                        metrics.update(self._run_critic_update(trainer, segment_length))
                    else:
                        metrics["critic_seconds"] = 0.0

                if probe is not None:
                    probe.finish(
                        metrics,
                        batch,
                        lambda: self._actor_mean_from_norm_obs(policy, flat_obs),
                    )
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
        advance_rng: bool = False,
        step_adjoint_limit: float = 0.0,
        sample_seed: int | None = None,
        fit_log: Path | None = None,
    ) -> None:
        super().__init__(
            use_cuda_graph=True,
            warmup_steps=warmup_steps,
            capture_critic_update=capture_critic_update,
            track_episode_stats=track_episode_stats,
        )
        self._cuda_graph_runner = _NablaPOCUDAGraphRunner(
            advance_rng=advance_rng,
            step_adjoint_limit=step_adjoint_limit,
            sample_seed=sample_seed,
            fit_log=fit_log,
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
