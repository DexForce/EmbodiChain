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

"""Internal CUDA-Graph execution runner for :class:`TruncatedBPTTStrategy`.

Built on top of the shared CUDA Graph infrastructure in
:mod:`embodichain.utils.cuda_graph`, this module owns only the RL-specific
stateful rollout + backward + critic TD(lambda) Adam capture logic used by
:class:`~embodichain.learning.rl.bptt.TruncatedBPTTStrategy` when
``use_cuda_graph=True``.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from contextlib import nullcontext
import gc
import math
import time
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import torch
import torch.nn as nn
from tensordict import TensorDict

from embodichain.learning.rl.algo import APG, APGActorCritic
from embodichain.learning.rl.algo.apg_actor_critic import (
    differentiable_lambda_returns,
)
from embodichain.learning.rl.env import DifferentiableEnvProtocol, _differentiation_spec
from embodichain.learning.rl.gradients import (
    BatchedGradientNormStats,
    clip_batched_gradient_norm,
)
from embodichain.learning.rl.policies.actor_critic import ActorCritic
from embodichain.learning.rl.policies.actor_only import ActorOnly
from embodichain.utils.cuda_graph import (
    GraphSafeIndexMode,
    acquire_capture_lock,
    capture_stream_context,
    clone_tensor_tree,
    collect_cuda_generators,
    constant_tensor_cache_guard,
    coordinated_cuda_graph,
    copy_tensor_tree_,
    iter_tensor_tree,
    resolve_capture_stream,
    warp_scratch_reuse_guard,
)

if TYPE_CHECKING:
    from embodichain.learning.rl.differentiable_trainer import (
        DifferentiableTrainer,
        DifferentiableTrainerCfg,
    )

__all__: list[str] = []

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_LOG_SQRT_2PI_PLUS_HALF = 0.5 + _HALF_LOG_2PI


# --------------------------------------------------------------------------- #
# Policy & split helpers for graph-captured truncated BPTT
# --------------------------------------------------------------------------- #
def _uses_standard_critic_value(policy: nn.Module) -> bool:
    """Return True iff direct ``policy.critic(critic_obs_normalizer(obs))`` is exact."""
    return (
        isinstance(policy, ActorCritic)
        and getattr(policy.get_value, "__func__", None) is ActorCritic.get_value
        and getattr(policy._value, "__func__", None) is ActorCritic._value
        and getattr(policy._critic_observation, "__func__", None)
        is ActorCritic._critic_observation
        and not bool(getattr(policy, "uses_separate_critic_obs", False))
    )


def _uses_standard_gaussian_actor(policy: nn.Module) -> bool:
    """Return True iff the direct Gaussian shortcut matches ``policy`` exactly."""
    if isinstance(policy, ActorCritic):
        return (
            getattr(policy.get_differentiable_action, "__func__", None)
            is ActorCritic.get_differentiable_action
            and getattr(policy._sample_action, "__func__", None)
            is ActorCritic._sample_action
            and getattr(policy._distribution, "__func__", None)
            is ActorCritic._distribution
            and getattr(policy._actor_outputs, "__func__", None)
            is ActorCritic._actor_outputs
        )
    if isinstance(policy, ActorOnly):
        return (
            getattr(policy.get_differentiable_action, "__func__", None)
            is ActorOnly.get_differentiable_action
            and getattr(policy._sample_action, "__func__", None)
            is ActorOnly._sample_action
            and getattr(policy._distribution, "__func__", None)
            is ActorOnly._distribution
        )
    return False


def _eval_critic_value(policy: nn.Module, obs: torch.Tensor) -> torch.Tensor:
    """Evaluate critic value, delegating to ``policy.get_value`` for custom policies."""
    if _uses_standard_critic_value(policy):
        critic_norm = getattr(policy, "critic_obs_normalizer", None)
        critic_in = critic_norm(obs) if critic_norm is not None else obs
        return policy.critic(critic_in).squeeze(-1)
    fields = TensorDict(
        {"obs": obs, "critic_obs": obs},
        batch_size=obs.shape[:-1],
        device=obs.device,
    )
    return policy.get_value(fields)["value"]


def _eval_bootstrap_value(
    algo: APGActorCritic, policy: nn.Module, obs: torch.Tensor
) -> torch.Tensor:
    """Evaluate bootstrap values using the target critic when enabled."""
    target = algo._target_critic
    if target is None:
        return _eval_critic_value(policy, obs)
    if _uses_standard_critic_value(policy):
        critic_norm = getattr(policy, "critic_obs_normalizer", None)
        critic_in = critic_norm(obs) if critic_norm is not None else obs
        return target(critic_in).squeeze(-1)
    fields = TensorDict(
        {"obs": obs, "critic_obs": obs},
        batch_size=obs.shape[:-1],
        device=obs.device,
    )
    critic_in = policy._critic_observation(fields)
    critic_norm = getattr(policy, "critic_obs_normalizer", None)
    if critic_norm is not None:
        critic_in = critic_norm(critic_in)
    return target(critic_in).squeeze(-1)


def _actor_action_and_entropy(
    policy: nn.Module,
    obs_in: torch.Tensor,
    *,
    critic_obs: torch.Tensor | None = None,
    deterministic: bool,
    compute_entropy: bool,
    compute_ppo_stats: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Graph-safe actor forward pass preserving custom policy overrides."""
    if _uses_standard_gaussian_actor(policy):
        actor_norm = getattr(policy, "actor_obs_normalizer", None)
        actor_in = actor_norm(obs_in) if actor_norm is not None else obs_in
        mean = policy.actor(actor_in)

        if hasattr(policy, "action_std"):
            std = policy.action_std.expand(mean.shape[0], -1)
        elif hasattr(policy, "log_std"):
            lo = float(getattr(policy, "log_std_min", -5.0))
            hi = float(getattr(policy, "log_std_max", 2.0))
            std = policy.log_std.clamp(lo, hi).exp().expand(mean.shape[0], -1)
        else:
            std = None

        if deterministic or std is None:
            action = mean
        else:
            action = mean + std * torch.randn_like(mean)

        entropy: torch.Tensor | None = None
        if compute_entropy and std is not None:
            entropy = (_LOG_SQRT_2PI_PLUS_HALF + torch.log(std)).sum(dim=-1)

        log_prob: torch.Tensor | None = None
        out_mean: torch.Tensor | None = None
        out_std: torch.Tensor | None = None
        if compute_ppo_stats and std is not None:
            out_mean = mean.detach()
            out_std = std.detach()
            z = (action.detach() - out_mean) / out_std.clamp_min(1e-8)
            log_prob = (
                -0.5 * z.square() - torch.log(out_std.clamp_min(1e-8)) - _HALF_LOG_2PI
            ).sum(dim=-1)
        return action, entropy, log_prob, out_mean, out_std

    sample_action = getattr(
        policy,
        "_collect_differentiable_action",
        getattr(policy, "get_differentiable_action", None),
    )
    if not callable(sample_action):
        raise TypeError(
            "TruncatedBPTTStrategy(use_cuda_graph=True) requires a policy "
            "implementing get_differentiable_action()."
        )
    policy_input = TensorDict(
        {
            "obs": obs_in,
            "critic_obs": obs_in if critic_obs is None else critic_obs,
        },
        batch_size=obs_in.shape[:-1],
        device=obs_in.device,
    )
    policy_output = sample_action(policy_input, deterministic=deterministic)
    action = policy_output["action"]
    entropy = policy_output.get("entropy", None) if compute_entropy else None
    log_prob = None
    out_mean = None
    out_std = None
    if compute_ppo_stats:
        with torch.no_grad():
            if callable(getattr(policy, "_distribution", None)):
                dist = policy._distribution(obs_in.detach())
                log_prob = dist.log_prob(action.detach()).sum(dim=-1)
                out_mean = getattr(dist, "mean", None)
                out_std = getattr(dist, "stddev", None)
            elif callable(getattr(policy, "evaluate_actions", None)):
                eval_td = TensorDict(
                    {
                        "obs": obs_in.detach(),
                        "critic_obs": (
                            obs_in if critic_obs is None else critic_obs
                        ).detach(),
                        "action": action.detach(),
                    },
                    batch_size=obs_in.shape[:-1],
                    device=obs_in.device,
                )
                evaluated = policy.evaluate_actions(eval_td)
                log_prob = evaluated["sample_log_prob"].detach()
                out_mean = evaluated.get("action_mean", None)
                out_std = evaluated.get("action_std", None)
    return action, entropy, log_prob, out_mean, out_std


def _tensor_split_slices(total: int, chunks: int) -> tuple[slice, ...]:
    """Return exact index slices matching ``torch.tensor_split(total, chunks)``."""
    base, rem = divmod(total, chunks)
    slices: list[slice] = []
    start = 0
    for idx in range(chunks):
        end = start + base + (1 if idx < rem else 0)
        slices.append(slice(start, end))
        start = end
    return tuple(slices)


# --------------------------------------------------------------------------- #
# Internal CUDA-Graph runner for TruncatedBPTTStrategy(use_cuda_graph=True)
# --------------------------------------------------------------------------- #
class _TruncatedBPTTCUDAGraphRunner:
    """CUDA-Graph capture/replay execution engine for ``TruncatedBPTTStrategy``.

    Captures the complete ``H``-step differentiable rollout, frozen-critic
    terminal bootstrapping, and full PyTorch/Warp ``loss.backward()`` into a
    single ``torch.cuda.CUDAGraph``, and optionally captures the critic
    TD(lambda) regression loop into a second ``torch.cuda.CUDAGraph``.
    """

    def __init__(
        self,
        *,
        warmup_steps: int = 2,
        capture_critic_update: bool = True,
        track_episode_stats: bool = False,
        graph_chunk_steps: int | None = None,
        preserve_rng_keys: Collection[str] | None = None,
    ) -> None:
        if warmup_steps < 1:
            raise ValueError("warmup_steps must be at least 1.")
        if graph_chunk_steps is not None and (
            isinstance(graph_chunk_steps, bool)
            or not isinstance(graph_chunk_steps, int)
            or graph_chunk_steps < 1
        ):
            raise ValueError("graph_chunk_steps must be None or a positive integer.")
        self.warmup_steps = int(warmup_steps)
        self.capture_critic_update = bool(capture_critic_update)
        self.track_episode_stats = bool(track_episode_stats)
        self.graph_chunk_steps = (
            None if graph_chunk_steps is None else int(graph_chunk_steps)
        )
        self._preserve_rng_keys: frozenset[str] = (
            frozenset()
            if preserve_rng_keys is None
            else frozenset(str(k) for k in preserve_rng_keys)
        )

        self._captured_key: tuple[Any, ...] | None = None
        self._stream: torch.cuda.Stream | None = None
        self._warp_stream: Any = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._fwd_graphs: tuple[torch.cuda.CUDAGraph, ...] = ()
        self._bwd_graphs: tuple[torch.cuda.CUDAGraph, ...] = ()
        self._const_tensor_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self._warp_scratch_pool: dict[tuple[Any, ...], list[Any]] = {}
        self._warp_scratch_pool_env_id: int | None = None

        # Static boundary buffers for chunked split-graph capture
        self._chunk_in_state: list[tuple[torch.Tensor, ...]] = []
        self._chunk_in_meta: list[Any] = []
        self._chunk_in_meta_tensors: list[tuple[torch.Tensor, ...]] = []
        self._chunk_in_weight: list[torch.Tensor] = []
        self._chunk_in_discount: list[torch.Tensor] = []
        self._chunk_grad_out_state: list[tuple[torch.Tensor, ...]] = []
        self._chunk_grad_out_weight: list[torch.Tensor] = []

        # Static state I/O buffers
        self._in_state: tuple[torch.Tensor, ...] = ()
        self._out_state: tuple[torch.Tensor, ...] = ()
        self._in_meta: Any = None
        self._out_meta: Any = None
        self._in_meta_tensors: tuple[torch.Tensor, ...] = ()
        self._out_meta_tensors: tuple[torch.Tensor, ...] = ()
        self._out_obs: torch.Tensor | None = None

        # Static obs normalizer buffers
        self._g_obs_mean: torch.Tensor | None = None
        self._g_obs_denom: torch.Tensor | None = None
        self._g_obs_mask: torch.Tensor | None = None

        # Static action space clipping bounds
        self._g_action_low: torch.Tensor | None = None
        self._g_action_high: torch.Tensor | None = None

        # Static rollout transition buffers (filled inside actor CUDA graph)
        self._g_obs_raw_buf: torch.Tensor | None = None
        self._g_critic_in_buf: torch.Tensor | None = None
        self._g_critic_succ_buf: torch.Tensor | None = None
        self._g_rew_buf: torch.Tensor | None = None
        self._g_cont_buf: torch.Tensor | None = None
        self._g_done_buf: torch.Tensor | None = None
        self._g_critic_w_buf: torch.Tensor | None = None
        self._g_ppo_obs_buf: torch.Tensor | None = None
        self._g_ppo_act_buf: torch.Tensor | None = None
        self._g_ppo_logp_buf: torch.Tensor | None = None
        self._g_ppo_mean_buf: torch.Tensor | None = None
        self._g_ppo_std_buf: torch.Tensor | None = None
        self._has_weighted_critic: bool = False

        # Static scalar metric buffers (filled inside actor CUDA graph)
        self._g_loss: torch.Tensor | None = None
        self._g_obj: torch.Tensor | None = None
        self._g_ent: torch.Tensor | None = None
        self._g_metrics_pack: torch.Tensor | None = None

        # Captured actor parameter / static grad buffer bindings
        self._actor_params: tuple[nn.Parameter, ...] = ()
        self._captured_grad_params: tuple[nn.Parameter, ...] = ()
        self._captured_grad_bufs: tuple[torch.Tensor, ...] = ()
        self._grad_stats: BatchedGradientNormStats | None = None

        # Optional captured critic CUDA graph state
        self._critic_graph: torch.cuda.CUDAGraph | None = None
        self._critic_grad_params: tuple[nn.Parameter, ...] = ()
        self._critic_grad_bufs: tuple[torch.Tensor, ...] = ()
        self._critic_zero_bufs: tuple[torch.Tensor, ...] = ()
        self._critic_guard_tensors: tuple[torch.Tensor, ...] = ()
        self._critic_prev_bufs: tuple[torch.Tensor, ...] = ()
        self._g_critic_lrs: tuple[torch.Tensor, ...] = ()
        self._g_critic_metrics_pack: torch.Tensor | None = None

    def validate_config(
        self,
        cfg: DifferentiableTrainerCfg,
        update_horizon: int,
    ) -> None:
        if update_horizon != cfg.segment_length:
            raise ValueError(
                "TruncatedBPTTStrategy(use_cuda_graph=True) requires "
                f"update_horizon == segment_length (got update_horizon={update_horizon}, "
                f"segment_length={cfg.segment_length})."
            )
        if cfg.adversarial_dr is not None and cfg.adversarial_dr.enabled:
            raise ValueError(
                "TruncatedBPTTStrategy(use_cuda_graph=True) does not support "
                "adversarial_dr; disable use_cuda_graph when running Grad-AdvDR."
            )

    def validate_env(self, env: DifferentiableEnvProtocol) -> None:
        if torch.device(env.device).type != "cuda":
            raise ValueError(
                "TruncatedBPTTStrategy(use_cuda_graph=True) requires a CUDA environment."
            )
        if not (
            callable(getattr(env, "capture_checkpoint_state", None))
            and callable(getattr(env, "restore_checkpoint_state", None))
        ):
            raise TypeError(
                "TruncatedBPTTStrategy(use_cuda_graph=True) requires an environment "
                "implementing capture_checkpoint_state / restore_checkpoint_state."
            )
        spec = _differentiation_spec(env)
        if spec is not None and not spec.checkpoint_replay:
            raise ValueError(
                "TruncatedBPTTStrategy(use_cuda_graph=True) requires "
                "checkpoint_replay=True on the environment."
            )
        obs_space = getattr(env, "single_observation_space", None)
        if not isinstance(obs_space, gym.spaces.Box) or len(obs_space.shape) != 1:
            raise ValueError(
                "TruncatedBPTTStrategy(use_cuda_graph=True) requires a 1-D Box "
                "observation space."
            )

    def reset_graph(self) -> None:
        """Release any captured CUDA graphs and static buffers."""
        if (
            self._graph is not None
            or self._fwd_graphs
            or self._bwd_graphs
            or self._critic_graph is not None
        ):
            torch.cuda.synchronize()
        self._captured_key = None
        self._graph = None
        self._fwd_graphs = ()
        self._bwd_graphs = ()
        self._critic_graph = None
        self._const_tensor_cache.clear()
        # Keep _warp_scratch_pool alive across same-env recaptures because
        # env-owned cached graphs can still reference Warp scratch buffers
        # allocated on the first warmup pass. Clear only on env change.
        self._chunk_in_state = []
        self._chunk_in_meta = []
        self._chunk_in_meta_tensors = []
        self._chunk_in_weight = []
        self._chunk_in_discount = []
        self._chunk_grad_out_state = []
        self._chunk_grad_out_weight = []
        self._in_state = ()
        self._out_state = ()
        self._in_meta = None
        self._out_meta = None
        self._in_meta_tensors = ()
        self._out_meta_tensors = ()
        self._out_obs = None
        self._captured_grad_params = ()
        self._captured_grad_bufs = ()
        self._critic_grad_params = ()
        self._critic_grad_bufs = ()
        self._critic_zero_bufs = ()
        self._critic_guard_tensors = ()
        self._critic_prev_bufs = ()
        self._g_critic_lrs = ()
        self._grad_stats = None
        self._g_ppo_obs_buf = None
        self._g_ppo_act_buf = None
        self._g_ppo_logp_buf = None
        self._g_ppo_mean_buf = None
        self._g_ppo_std_buf = None
        self._has_weighted_critic = False
        gc.collect()

    def _resolve_stream(self, env: Any, device: torch.device) -> torch.cuda.Stream:
        stream, warp_stream = resolve_capture_stream(
            env, device, fallback_stream=self._stream
        )
        self._stream = stream
        self._warp_stream = warp_stream
        return stream

    def _capture_key(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
    ) -> tuple[Any, ...]:
        return (
            id(trainer.env),
            id(trainer.policy),
            id(trainer.algorithm),
            int(horizon),
            int(trainer.env.num_envs),
            bool(trainer.cfg.deterministic_actions),
            bool(trainer.cfg.clip_actions_to_space),
            float(trainer.cfg.action_adjoint_max_norm),
            float(trainer.cfg.action_adjoint_clip_quantile),
            trainer.observation_normalizer is not None,
            isinstance(trainer.algorithm, APGActorCritic),
            isinstance(trainer.algorithm, APGActorCritic)
            and trainer.algorithm._target_critic is not None,
            float(trainer.algorithm.cfg.gamma),
            float(trainer.algorithm.cfg.ent_coef),
            bool(getattr(trainer.algorithm.cfg, "normalize_return", False)),
            float(
                trainer.algorithm.fo_actor_scale
                if isinstance(trainer.algorithm, APGActorCritic)
                else 1.0
            ),
            isinstance(trainer.algorithm, APGActorCritic)
            and trainer.algorithm.uses_ppo_actor,
            bool(self.capture_critic_update),
            self.graph_chunk_steps,
        )

    def _normalize_obs_static(self, obs: torch.Tensor) -> torch.Tensor:
        if self._g_obs_mean is None:
            return obs
        assert self._g_obs_denom is not None and self._g_obs_mask is not None
        normalized = (obs - self._g_obs_mean) / self._g_obs_denom
        return torch.where(self._g_obs_mask, normalized, obs)

    def _refresh_normalizer_buffers(self, trainer: DifferentiableTrainer) -> None:
        norm = trainer.observation_normalizer
        if norm is None or self._g_obs_mean is None:
            return
        assert self._g_obs_denom is not None and self._g_obs_mask is not None
        self._g_obs_mean.copy_(norm.mean)
        self._g_obs_denom.copy_(norm.var.sqrt() + 1.0e-8)
        self._g_obs_mask.copy_(norm.normalize_mask)

    def _sync_env_into_input_buffers(self, env: Any) -> None:
        """Copy live env state into static input buffers if externally modified."""
        if not self._in_state or self._in_meta is None:
            return
        if (
            getattr(env, "_managed", False)
            and getattr(env, "_state", None) is not None
            and isinstance(self._in_meta, Mapping)
            and getattr(env, "_elapsed_steps", None) is self._in_meta.get("elapsed")
        ):
            first_float = next(
                (v for v in env._state.physical.values() if v.is_floating_point()),
                None,
            )
            if (
                first_float is not None
                and first_float.data_ptr() == self._in_state[0].data_ptr()
            ):
                return

        cur_tensors, cur_meta = env.capture_checkpoint_state()
        for dst, src in zip(self._in_state, cur_tensors, strict=True):
            if dst.data_ptr() != src.data_ptr():
                dst.copy_(src.detach())
        copy_tensor_tree_(self._in_meta_tensors, cur_meta)

    def _bind_env_to_static_state(
        self, env: Any, *, obs: torch.Tensor | None = None
    ) -> None:
        """Bind ``env`` live tensors directly to static input buffers."""
        assert self._in_meta is not None
        if (
            getattr(env, "_managed", False)
            and hasattr(env, "_state")
            and hasattr(env, "_task_state")
            and hasattr(env, "_elapsed_steps")
            and isinstance(self._in_meta, Mapping)
            and "fields" in self._in_meta
        ):
            physical, history, task = (
                {
                    k: self._in_state[v] if isinstance(v, int) else v
                    for k, v in group.items()
                }
                for group in self._in_meta["fields"]
            )
            lengths = self._in_meta["lengths"]
            env._state = type(env._state)(physical, history, lengths)
            env._task_state = task
            env._elapsed_steps = self._in_meta["elapsed"]
            if obs is not None:
                env._obs = obs
            else:
                with torch.no_grad():
                    env._obs = env._observe(env._state, env._task_state)
        else:
            meta = self._in_meta
            if (
                obs is not None
                and self._preserve_rng_keys
                and isinstance(meta, Mapping)
            ):
                # Graph replay has already advanced these device RNG streams;
                # skip rewinding them on post-replay handoff while keeping
                # full state restoration during capture and warmup.
                meta = {
                    k: v for k, v in meta.items() if k not in self._preserve_rng_keys
                }
            env.restore_checkpoint_state(self._in_state, meta)

    def _observe_action(
        self,
        index: int,
        obs: torch.Tensor,
        sample: torch.Tensor,
        action: torch.Tensor,
    ) -> None:
        """Let a strategy observe actions and register post-clip gradient hooks."""

    def _on_replay_gradients_ready(self, trainer: DifferentiableTrainer) -> None:
        """Hook invoked after CUDA Graph replay before actor gradient clipping."""
        del trainer

    def _allocate_static_buffers(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
    ) -> None:
        env: Any = trainer.env
        device = trainer.algorithm.device
        B = int(env.num_envs)
        obs_dim = int(env.single_observation_space.shape[-1])

        raw_tensors, raw_meta = env.capture_checkpoint_state()
        self._in_state = tuple(t.detach().clone() for t in raw_tensors)
        self._out_state = tuple(t.detach().clone() for t in raw_tensors)
        self._in_meta, self._in_meta_tensors = clone_tensor_tree(raw_meta)
        self._out_meta, self._out_meta_tensors = clone_tensor_tree(raw_meta)
        self._out_obs = torch.empty((B, obs_dim), dtype=torch.float32, device=device)

        if trainer.observation_normalizer is not None:
            self._g_obs_mean = torch.zeros(obs_dim, dtype=torch.float32, device=device)
            self._g_obs_denom = torch.ones(obs_dim, dtype=torch.float32, device=device)
            self._g_obs_mask = torch.ones(obs_dim, dtype=torch.bool, device=device)
            self._refresh_normalizer_buffers(trainer)
        else:
            self._g_obs_mean = None
            self._g_obs_denom = None
            self._g_obs_mask = None

        if trainer.cfg.clip_actions_to_space:
            action_space = env.single_action_space
            self._g_action_low = torch.as_tensor(
                action_space.low, dtype=torch.float32, device=device
            )
            self._g_action_high = torch.as_tensor(
                action_space.high, dtype=torch.float32, device=device
            )
        else:
            self._g_action_low = None
            self._g_action_high = None

        self._g_obs_raw_buf = torch.empty(
            (horizon, B, obs_dim), dtype=torch.float32, device=device
        )
        self._g_critic_in_buf = torch.empty(
            (horizon, B, obs_dim), dtype=torch.float32, device=device
        )
        self._g_critic_succ_buf = torch.empty(
            (horizon, B, obs_dim), dtype=torch.float32, device=device
        )
        self._g_rew_buf = torch.empty((horizon, B), dtype=torch.float32, device=device)
        self._g_cont_buf = torch.empty((horizon, B), dtype=torch.float32, device=device)
        self._g_done_buf = torch.empty((horizon, B), dtype=torch.bool, device=device)
        self._g_critic_w_buf = torch.empty(
            (horizon, B), dtype=torch.float32, device=device
        )
        algo = trainer.algorithm
        use_ppo = isinstance(algo, APGActorCritic) and algo.uses_ppo_actor
        if use_ppo:
            act_dim = int(env.single_action_space.shape[-1])
            self._g_ppo_obs_buf = (
                torch.empty((horizon, B, obs_dim), dtype=torch.float32, device=device)
                if trainer.observation_normalizer is not None
                else None
            )
            self._g_ppo_act_buf = torch.empty(
                (horizon, B, act_dim), dtype=torch.float32, device=device
            )
            self._g_ppo_logp_buf = torch.empty(
                (horizon, B), dtype=torch.float32, device=device
            )
            self._g_ppo_mean_buf = torch.empty(
                (horizon, B, act_dim), dtype=torch.float32, device=device
            )
            self._g_ppo_std_buf = torch.empty(
                (horizon, B, act_dim), dtype=torch.float32, device=device
            )
        else:
            self._g_ppo_obs_buf = None
            self._g_ppo_act_buf = None
            self._g_ppo_logp_buf = None
            self._g_ppo_mean_buf = None
            self._g_ppo_std_buf = None

        self._g_loss = torch.zeros((), dtype=torch.float32, device=device)
        self._g_obj = torch.zeros((), dtype=torch.float32, device=device)
        self._g_ent = torch.zeros((), dtype=torch.float32, device=device)
        self._g_metrics_pack = torch.zeros(11, dtype=torch.float32, device=device)
        self._g_critic_metrics_pack = torch.zeros(5, dtype=torch.float32, device=device)

        self._grad_stats = (
            BatchedGradientNormStats(device)
            if trainer.cfg.action_adjoint_max_norm > 0.0
            or trainer.cfg.action_adjoint_clip_quantile > 0.0
            else None
        )
        self._has_weighted_critic = False

        # Allocate static chunk-boundary buffers when split-graph capture is active.
        self._chunk_in_state = []
        self._chunk_in_meta = []
        self._chunk_in_meta_tensors = []
        self._chunk_in_weight = []
        self._chunk_in_discount = []
        self._chunk_grad_out_state = []
        self._chunk_grad_out_weight = []
        if self.graph_chunk_steps is not None and self.graph_chunk_steps < horizon:
            num_chunks = (
                horizon + self.graph_chunk_steps - 1
            ) // self.graph_chunk_steps
            for c_idx in range(num_chunks):
                if c_idx == 0:
                    self._chunk_in_state.append(self._in_state)
                    self._chunk_in_meta.append(self._in_meta)
                    self._chunk_in_meta_tensors.append(self._in_meta_tensors)
                else:
                    self._chunk_in_state.append(
                        tuple(t.detach().clone() for t in raw_tensors)
                    )
                    c_meta, c_meta_tensors = clone_tensor_tree(raw_meta)
                    self._chunk_in_meta.append(c_meta)
                    self._chunk_in_meta_tensors.append(c_meta_tensors)
                self._chunk_in_weight.append(
                    torch.ones(B, dtype=torch.float32, device=device)
                )
                self._chunk_in_discount.append(
                    torch.ones(B, dtype=torch.float32, device=device)
                )
                if c_idx + 1 < num_chunks:
                    self._chunk_grad_out_state.append(
                        tuple(torch.zeros_like(t) for t in raw_tensors)
                    )
                    self._chunk_grad_out_weight.append(
                        torch.zeros(B, dtype=torch.float32, device=device)
                    )

    def _zero_captured_grads_inplace(self) -> None:
        if self._captured_grad_bufs:
            torch._foreach_zero_(self._captured_grad_bufs)

    def _zero_grad_stats_inplace(self) -> None:
        stats = self._grad_stats
        if stats is None:
            return
        stats.norm_sum.zero_()
        stats.norm_max.zero_()
        stats.finite_rows.zero_()
        stats.rows.zero_()
        stats.clipped_rows.zero_()
        stats.nonfinite_rows.zero_()
        stats.dropped_rows.zero_()

    def _rollout_and_backward(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
        *,
        zero_grads_inplace: bool,
    ) -> None:
        """Graph-capturable ``H``-step SHAC/APG forward + frozen bootstrap + backward."""
        env: Any = trainer.env
        policy = trainer.policy
        algo = trainer.algorithm
        is_ac = isinstance(algo, APGActorCritic)
        use_ppo = is_ac and algo.uses_ppo_actor
        fo_actor_coef = algo.fo_actor_scale if is_ac else 1.0
        gamma = float(algo.cfg.gamma)
        ent_coef = float(algo.cfg.ent_coef)
        deterministic = bool(trainer.cfg.deterministic_actions)
        clip_actions = bool(trainer.cfg.clip_actions_to_space)
        adjoint_max_norm = float(trainer.cfg.action_adjoint_max_norm)
        adjoint_quantile = float(trainer.cfg.action_adjoint_clip_quantile)
        use_separate_critic_obs = bool(
            getattr(policy, "uses_separate_critic_obs", False)
        )

        assert self._in_meta is not None
        assert self._out_obs is not None
        assert self._g_obs_raw_buf is not None
        assert self._g_critic_in_buf is not None
        assert self._g_critic_succ_buf is not None
        assert self._g_rew_buf is not None
        assert self._g_cont_buf is not None
        assert self._g_done_buf is not None
        assert self._g_critic_w_buf is not None
        assert self._g_loss is not None
        assert self._g_obj is not None
        assert self._g_ent is not None

        if zero_grads_inplace:
            self._zero_captured_grads_inplace()
        self._zero_grad_stats_inplace()

        state_in = tuple(t.clone() for t in self._in_state)
        obs = env.restore_checkpoint_state(state_in, self._in_meta)

        B = int(env.num_envs)
        device = algo.device
        divisor = float(horizon) if (is_ac and bool(algo.cfg.normalize_return)) else 1.0
        row_loss_scale = 1.0 / (float(B) * divisor)
        ones = torch.ones(B, dtype=torch.float32, device=device)
        zeros = torch.zeros(B, dtype=torch.float32, device=device)

        rewards_list: list[torch.Tensor] = []
        cont_list: list[torch.Tensor] = []
        done_list: list[torch.Tensor] = []
        valid_list: list[torch.Tensor | None] = []
        succ_norm_list: list[torch.Tensor] = []
        ent_list: list[torch.Tensor | None] = []

        stats = self._grad_stats
        if stats is not None:
            stats.row_loss_scale = row_loss_scale
        for t in range(horizon):
            obs_raw = obs
            obs_norm = self._normalize_obs_static(obs_raw)
            critic_in_t = obs_raw if use_separate_critic_obs else obs_norm
            self._g_obs_raw_buf[t].copy_(obs_raw.detach())
            self._g_critic_in_buf[t].copy_(critic_in_t.detach())

            action, step_ent, step_logp, step_mean, step_std = (
                _actor_action_and_entropy(
                    policy,
                    obs_norm,
                    critic_obs=critic_in_t,
                    deterministic=deterministic,
                    compute_entropy=True,
                    compute_ppo_stats=use_ppo,
                )
            )
            if use_ppo:
                if self._g_ppo_obs_buf is not None:
                    self._g_ppo_obs_buf[t].copy_(obs_norm.detach())
                assert (
                    self._g_ppo_act_buf is not None
                    and self._g_ppo_logp_buf is not None
                    and step_logp is not None
                )
                self._g_ppo_act_buf[t].copy_(action.detach())
                self._g_ppo_logp_buf[t].copy_(step_logp.detach())
                if (
                    step_mean is not None
                    and step_std is not None
                    and self._g_ppo_mean_buf is not None
                    and self._g_ppo_std_buf is not None
                ):
                    self._g_ppo_mean_buf[t].copy_(step_mean.detach())
                    self._g_ppo_std_buf[t].copy_(step_std.detach())
            sample = action
            if clip_actions:
                assert (
                    self._g_action_low is not None and self._g_action_high is not None
                )
                action = torch.maximum(
                    torch.minimum(action, self._g_action_high),
                    self._g_action_low,
                )
            if stats is not None and action.requires_grad:
                action.register_hook(
                    lambda grad, max_n=adjoint_max_norm, q=adjoint_quantile, st=stats, rscale=row_loss_scale: clip_batched_gradient_norm(
                        grad,
                        max_n,
                        st,
                        row_loss_scale=rscale,
                        quantile=q,
                    )
                )
            self._observe_action(t, obs_norm, sample, action)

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

        # Evaluate frozen critic values in one batched forward pass (zero dynamic indexing).
        if is_ac:
            assert isinstance(algo, APGActorCritic)
            succ_stacked = torch.stack(succ_norm_list, dim=0)
            all_vals = _eval_bootstrap_value(
                algo, policy, succ_stacked.reshape(horizon * B, -1)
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
                if ent_coef != 0.0:
                    entropy_accum = entropy_accum + discount * weight * step_ent
                else:
                    entropy_accum = (
                        entropy_accum + discount * weight * step_ent.detach()
                    )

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

        objective = returns.mean() / divisor
        entropy_mean = entropy_accum.mean() / divisor
        if ent_coef != 0.0:
            loss = -objective - ent_coef * entropy_mean
        else:
            loss = -objective

        self._g_loss.copy_(loss.detach())
        self._g_obj.copy_(objective.detach())
        self._g_ent.copy_(entropy_mean.detach())

        if fo_actor_coef != 0.0:
            backward_loss = loss if fo_actor_coef == 1.0 else loss * fo_actor_coef
            backward_loss.backward()

        end_tensors, end_meta = env.capture_checkpoint_state()
        for dst, src in zip(self._out_state, end_tensors, strict=True):
            dst.copy_(src.detach())
        end_meta_tensors = iter_tensor_tree(end_meta)
        for dst, src in zip(self._out_meta_tensors, end_meta_tensors, strict=True):
            dst.copy_(src.detach())
        self._out_obs.copy_(obs.detach())

    def _chunk_ranges(self, horizon: int) -> list[tuple[int, int]]:
        assert self.graph_chunk_steps is not None
        step = int(self.graph_chunk_steps)
        return [(s, min(s + step, horizon)) for s in range(0, horizon, step)]

    def _rollout_chunk_forward(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
        chunk_idx: int,
        start_step: int,
        end_step: int,
        *,
        is_last_chunk: bool,
        zero_grads_inplace: bool,
    ) -> dict[str, Any]:
        """Run one forward chunk ``[start_step, end_step)`` with differentiable boundary leaves."""
        env: Any = trainer.env
        policy = trainer.policy
        algo = trainer.algorithm
        is_ac = isinstance(algo, APGActorCritic)
        use_ppo = is_ac and algo.uses_ppo_actor
        fo_actor_coef = algo.fo_actor_scale if is_ac else 1.0
        gamma = float(algo.cfg.gamma)
        ent_coef = float(algo.cfg.ent_coef)
        deterministic = bool(trainer.cfg.deterministic_actions)
        clip_actions = bool(trainer.cfg.clip_actions_to_space)
        adjoint_max_norm = float(trainer.cfg.action_adjoint_max_norm)
        adjoint_quantile = float(trainer.cfg.action_adjoint_clip_quantile)
        use_separate_critic_obs = bool(
            getattr(policy, "uses_separate_critic_obs", False)
        )

        assert self._out_obs is not None
        assert self._g_obs_raw_buf is not None
        assert self._g_critic_in_buf is not None
        assert self._g_critic_succ_buf is not None
        assert self._g_rew_buf is not None
        assert self._g_cont_buf is not None
        assert self._g_done_buf is not None
        assert self._g_critic_w_buf is not None
        assert self._g_loss is not None
        assert self._g_obj is not None
        assert self._g_ent is not None

        B = int(env.num_envs)
        device = algo.device
        divisor = float(horizon) if (is_ac and bool(algo.cfg.normalize_return)) else 1.0
        row_loss_scale = 1.0 / (float(B) * divisor)
        ones = torch.ones(B, dtype=torch.float32, device=device)
        zeros = torch.zeros(B, dtype=torch.float32, device=device)

        if chunk_idx == 0:
            if zero_grads_inplace:
                self._zero_captured_grads_inplace()
            self._zero_grad_stats_inplace()
            state_leaf = tuple(t.clone() for t in self._in_state)
            obs = env.restore_checkpoint_state(state_leaf, self._in_meta)
            weight_leaf: torch.Tensor | None = None
            weight = ones
            discount = ones
        else:
            state_leaf = tuple(
                (
                    t.detach().clone().requires_grad_(True)
                    if t.is_floating_point()
                    else t.detach().clone()
                )
                for t in self._chunk_in_state[chunk_idx]
            )
            obs = env.restore_checkpoint_state(
                state_leaf, self._chunk_in_meta[chunk_idx]
            )
            weight_leaf = (
                self._chunk_in_weight[chunk_idx].detach().clone().requires_grad_(True)
            )
            weight = weight_leaf
            discount = self._chunk_in_discount[chunk_idx].detach().clone()

        rewards_list: list[torch.Tensor] = []
        cont_list: list[torch.Tensor] = []
        done_list: list[torch.Tensor] = []
        valid_list: list[torch.Tensor | None] = []
        succ_norm_list: list[torch.Tensor] = []
        ent_list: list[torch.Tensor | None] = []

        stats = self._grad_stats
        if stats is not None:
            stats.row_loss_scale = row_loss_scale

        for t in range(start_step, end_step):
            obs_raw = obs
            obs_norm = self._normalize_obs_static(obs_raw)
            critic_in_t = obs_raw if use_separate_critic_obs else obs_norm
            self._g_obs_raw_buf[t].copy_(obs_raw.detach())
            self._g_critic_in_buf[t].copy_(critic_in_t.detach())

            action, step_ent, step_logp, step_mean, step_std = (
                _actor_action_and_entropy(
                    policy,
                    obs_norm,
                    critic_obs=critic_in_t,
                    deterministic=deterministic,
                    compute_entropy=True,
                    compute_ppo_stats=use_ppo,
                )
            )
            if use_ppo:
                if self._g_ppo_obs_buf is not None:
                    self._g_ppo_obs_buf[t].copy_(obs_norm.detach())
                assert (
                    self._g_ppo_act_buf is not None
                    and self._g_ppo_logp_buf is not None
                    and step_logp is not None
                )
                self._g_ppo_act_buf[t].copy_(action.detach())
                self._g_ppo_logp_buf[t].copy_(step_logp.detach())
                if (
                    step_mean is not None
                    and step_std is not None
                    and self._g_ppo_mean_buf is not None
                    and self._g_ppo_std_buf is not None
                ):
                    self._g_ppo_mean_buf[t].copy_(step_mean.detach())
                    self._g_ppo_std_buf[t].copy_(step_std.detach())
            sample = action
            if clip_actions:
                assert (
                    self._g_action_low is not None and self._g_action_high is not None
                )
                action = torch.maximum(
                    torch.minimum(action, self._g_action_high),
                    self._g_action_low,
                )
            if stats is not None and action.requires_grad:
                action.register_hook(
                    lambda grad, max_n=adjoint_max_norm, q=adjoint_quantile, st=stats, rscale=row_loss_scale: clip_batched_gradient_norm(
                        grad,
                        max_n,
                        st,
                        row_loss_scale=rscale,
                        quantile=q,
                    )
                )
            self._observe_action(t, obs_norm, sample, action)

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

        chunk_len = end_step - start_step
        if is_ac:
            assert isinstance(algo, APGActorCritic)
            succ_stacked = torch.stack(succ_norm_list, dim=0)
            all_vals = _eval_bootstrap_value(
                algo, policy, succ_stacked.reshape(chunk_len * B, -1)
            ).reshape(chunk_len, B)
        else:
            all_vals = None

        returns = torch.zeros_like(ones)
        entropy_accum = torch.zeros_like(ones)
        for local_t in range(chunk_len):
            global_t = start_step + local_t
            vt = valid_list[local_t]
            if vt is not None:
                weight = weight * vt
            self._g_critic_w_buf[global_t].copy_(weight.detach())

            returns = returns + discount * weight * rewards_list[local_t]
            step_ent = ent_list[local_t]
            if step_ent is not None:
                if ent_coef != 0.0:
                    entropy_accum = entropy_accum + discount * weight * step_ent
                else:
                    entropy_accum = (
                        entropy_accum + discount * weight * step_ent.detach()
                    )

            if is_ac:
                assert all_vals is not None
                if global_t + 1 < horizon:
                    boot_val = torch.where(done_list[local_t], all_vals[local_t], zeros)
                else:
                    boot_val = all_vals[local_t]
                returns = (
                    returns + discount * gamma * weight * cont_list[local_t] * boot_val
                )
                weight = weight * cont_list[local_t]
                discount = discount * gamma
                weight = torch.where(done_list[local_t], ones, weight)
                discount = torch.where(done_list[local_t], ones, discount)
            else:
                discount = torch.where(done_list[local_t], ones, discount * gamma)

        objective = returns.mean() / divisor
        entropy_mean = entropy_accum.mean() / divisor
        if ent_coef != 0.0:
            loss = -objective - ent_coef * entropy_mean
        else:
            loss = -objective

        if chunk_idx == 0:
            self._g_loss.copy_(loss.detach())
            self._g_obj.copy_(objective.detach())
            self._g_ent.copy_(entropy_mean.detach())
        else:
            self._g_loss.add_(loss.detach())
            self._g_obj.add_(objective.detach())
            self._g_ent.add_(entropy_mean.detach())

        if not is_last_chunk and not getattr(env, "_replaying", False):
            replay_scope = getattr(env, "checkpoint_replay", nullcontext)
            with replay_scope():
                end_tensors, end_meta = env.capture_checkpoint_state()
        else:
            end_tensors, end_meta = env.capture_checkpoint_state()
        end_meta_tensors = iter_tensor_tree(end_meta)
        if not is_last_chunk:
            next_idx = chunk_idx + 1
            for dst, src in zip(
                self._chunk_in_state[next_idx], end_tensors, strict=True
            ):
                dst.copy_(src.detach())
            for dst, src in zip(
                self._chunk_in_meta_tensors[next_idx], end_meta_tensors, strict=True
            ):
                dst.copy_(src)
            self._chunk_in_weight[next_idx].copy_(weight.detach())
            self._chunk_in_discount[next_idx].copy_(discount.detach())
        else:
            for dst, src in zip(self._out_state, end_tensors, strict=True):
                dst.copy_(src.detach())
            for dst, src in zip(self._out_meta_tensors, end_meta_tensors, strict=True):
                dst.copy_(src)
            self._out_obs.copy_(obs.detach())

        backward_loss = (
            None
            if fo_actor_coef == 0.0
            else (loss if fo_actor_coef == 1.0 else loss * fo_actor_coef)
        )
        return {
            "chunk_idx": chunk_idx,
            "state_leaf": state_leaf,
            "weight_leaf": weight_leaf,
            "end_tensors": end_tensors,
            "end_weight": weight,
            "backward_loss": backward_loss,
        }

    def _rollout_chunk_backward(
        self,
        rec: dict[str, Any],
        *,
        is_last_chunk: bool,
        state_grad_mask: tuple[bool, ...] | None,
        weight_grad_active: bool,
    ) -> tuple[tuple[bool, ...], bool]:
        """Run one reverse backward chunk and relay boundary state/weight adjoints."""
        chunk_idx = int(rec["chunk_idx"])
        backward_loss: torch.Tensor | None = rec["backward_loss"]
        end_tensors: tuple[torch.Tensor, ...] = rec["end_tensors"]
        end_weight: torch.Tensor = rec["end_weight"]
        state_leaf: tuple[torch.Tensor, ...] = rec["state_leaf"]
        weight_leaf: torch.Tensor | None = rec["weight_leaf"]

        outputs: list[torch.Tensor] = []
        grad_outputs: list[torch.Tensor] = []
        if backward_loss is not None and backward_loss.requires_grad:
            outputs.append(backward_loss)
            grad_outputs.append(torch.ones_like(backward_loss))
        if not is_last_chunk:
            out_grads = self._chunk_grad_out_state[chunk_idx]
            for i, (t_out, g_out) in enumerate(
                zip(end_tensors, out_grads, strict=True)
            ):
                if t_out.requires_grad and (
                    state_grad_mask is None or state_grad_mask[i]
                ):
                    outputs.append(t_out)
                    grad_outputs.append(g_out)
            if weight_grad_active and end_weight.requires_grad:
                outputs.append(end_weight)
                grad_outputs.append(self._chunk_grad_out_weight[chunk_idx])

        if outputs:
            torch.autograd.backward(outputs, grad_outputs)

        next_state_mask: list[bool] = []
        next_weight_active = False
        if chunk_idx > 0:
            prev_idx = chunk_idx - 1
            for s_leaf, dst in zip(
                state_leaf, self._chunk_grad_out_state[prev_idx], strict=True
            ):
                if s_leaf.grad is not None:
                    dst.copy_(s_leaf.grad)
                    next_state_mask.append(True)
                else:
                    next_state_mask.append(False)
            if weight_leaf is not None and weight_leaf.grad is not None:
                self._chunk_grad_out_weight[prev_idx].copy_(weight_leaf.grad)
                next_weight_active = True
        return tuple(next_state_mask), next_weight_active

    def _capture_critic_graph(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
        stream: torch.cuda.Stream,
    ) -> None:
        """Capture TD(lambda) targets + critic epoch/minibatch Adam loop into a CUDA Graph."""
        self._critic_graph = None
        algo = trainer.algorithm
        if not (
            self.capture_critic_update
            and isinstance(algo, APGActorCritic)
            and not self._has_weighted_critic
            and not algo.cfg.update_critic_normalization
            and not algo.uses_ppo_actor
            and algo.cfg.critic_clip_coef is None
            and isinstance(algo.critic_optimizer, torch.optim.Adam)
        ):
            return

        policy = trainer.policy
        device = algo.device
        B = int(trainer.env.num_envs)
        N = horizon * B
        n_mb = min(int(algo.cfg.critic_minibatches), max(N, 1))
        n_epochs = int(algo.cfg.critic_epochs)
        if N < n_mb or n_epochs <= 0:
            return

        assert self._g_critic_in_buf is not None
        assert self._g_critic_succ_buf is not None
        assert self._g_rew_buf is not None
        assert self._g_cont_buf is not None
        assert self._g_done_buf is not None
        assert self._g_critic_metrics_pack is not None

        obs_dim = int(self._g_critic_in_buf.shape[-1])
        slices = _tensor_split_slices(N, n_mb)
        critic_params = algo._critic_parameters
        max_gn = float(algo.cfg.critic_max_grad_norm)
        gamma = float(algo.cfg.gamma)
        gae_lambda = float(algo.cfg.gae_lambda)
        opt = algo.critic_optimizer

        # Back up critic parameters and buffers (e.g. BatchNorm stats) so
        # warmup does not perturb initial weights or running statistics.
        param_backups = tuple(p.detach().clone() for p in critic_params)
        critic_buffers_list: list[torch.Tensor] = []
        seen_buf_ids: set[int] = set()
        for mod_name in ("critic", "critic_obs_normalizer"):
            mod = getattr(policy, mod_name, None)
            if isinstance(mod, nn.Module):
                for buf in mod.buffers():
                    if isinstance(buf, torch.Tensor) and id(buf) not in seen_buf_ids:
                        seen_buf_ids.add(id(buf))
                        critic_buffers_list.append(buf)
        critic_buffers = tuple(critic_buffers_list)
        buffer_backups = tuple(b.detach().clone() for b in critic_buffers)
        had_opt_state = len(opt.state) > 0
        state_backups: dict[nn.Parameter, dict[str, torch.Tensor]] = {}
        if had_opt_state:
            for p, st in opt.state.items():
                state_backups[p] = {
                    k: v.detach().clone()
                    for k, v in st.items()
                    if isinstance(v, torch.Tensor)
                }

        # Convert critic optimizer param groups to capturable mode with 0-D CUDA lr tensors.
        lr_tensors: list[torch.Tensor] = []
        for group in opt.param_groups:
            cur_lr = group["lr"]
            if isinstance(cur_lr, torch.Tensor) and cur_lr.is_cuda and cur_lr.ndim == 0:
                lr_t = cur_lr.to(dtype=torch.float32)
            else:
                lr_t = torch.tensor(float(cur_lr), dtype=torch.float32, device=device)
            group["capturable"] = True
            group["lr"] = lr_t
            lr_tensors.append(lr_t)
        for st in opt.state.values():
            if (
                "step" in st
                and isinstance(st["step"], torch.Tensor)
                and not st["step"].is_cuda
            ):
                st["step"] = st["step"].to(device)
        self._g_critic_lrs = tuple(lr_tensors)

        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        default_gen = torch.cuda.default_generators[dev_idx]
        saved_gen_state = default_gen.get_state().clone()

        zero_scalar = torch.zeros((), dtype=torch.float32, device=device)
        inputs_flat = self._g_critic_in_buf.reshape(N, obs_dim)
        succ_flat = self._g_critic_succ_buf.reshape(N, obs_dim)
        rew_hb = self._g_rew_buf
        cont_hb = self._g_cont_buf
        done_hb = self._g_done_buf
        pack = self._g_critic_metrics_pack

        def _critic_body(
            grad_bufs: tuple[torch.Tensor, ...] | None,
            zero_bufs: tuple[torch.Tensor, ...] | None,
            guard_tensors: tuple[torch.Tensor, ...] | None,
            prev_bufs: tuple[torch.Tensor, ...] | None,
        ) -> None:
            with torch.no_grad(), algo._frozen_critic():
                # Frozen-critic target computation (matches APGActorCritic.finish_update):
                # eval mode freezes BatchNorm running stats and disables Dropout.
                next_vals = _eval_bootstrap_value(algo, policy, succ_flat).reshape(
                    horizon, B
                )
                targets_flat = differentiable_lambda_returns(
                    rew_hb,
                    next_vals,
                    cont_hb,
                    done_hb,
                    gamma=gamma,
                    gae_lambda=gae_lambda,
                ).reshape(-1)
                targets_finite = torch.isfinite(targets_flat).all()
                safe_targets = torch.where(
                    targets_finite, targets_flat, torch.zeros_like(targets_flat)
                )

            loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            norm_sum = torch.zeros((), dtype=torch.float32, device=device)
            upd_cnt = torch.zeros((), dtype=torch.float32, device=device)
            skip_cnt = torch.zeros((), dtype=torch.float32, device=device)

            for _ in range(n_epochs):
                perm = torch.randperm(N, device=device)
                for sl in slices:
                    b_idx = perm[sl]
                    if guard_tensors is not None and prev_bufs is not None:
                        with torch.no_grad():
                            for dst, src in zip(prev_bufs, guard_tensors, strict=True):
                                dst.copy_(src)
                    preds = _eval_critic_value(policy, inputs_flat[b_idx])
                    loss = (preds - safe_targets[b_idx]).square().mean()
                    if grad_bufs is not None:
                        torch._foreach_zero_(grad_bufs)
                    else:
                        for p in critic_params:
                            if p.grad is not None:
                                p.grad.zero_()
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(critic_params, max_gn)
                    valid = targets_finite & torch.isfinite(loss) & torch.isfinite(norm)
                    if grad_bufs is not None and zero_bufs is not None:
                        for gbuf, zbuf in zip(grad_bufs, zero_bufs, strict=True):
                            torch.where(valid, gbuf, zbuf, out=gbuf)
                    else:
                        for p in critic_params:
                            if p.grad is not None:
                                torch.where(
                                    valid,
                                    p.grad,
                                    torch.zeros_like(p.grad),
                                    out=p.grad,
                                )
                    opt.step()
                    if guard_tensors is not None and prev_bufs is not None:
                        with torch.no_grad():
                            for cur, prev in zip(guard_tensors, prev_bufs, strict=True):
                                torch.where(valid, cur, prev, out=cur)
                    loss_sum = loss_sum + torch.where(valid, loss.detach(), zero_scalar)
                    norm_sum = norm_sum + torch.where(valid, norm.detach(), zero_scalar)
                    upd_cnt = upd_cnt + valid.to(torch.float32)
                    skip_cnt = skip_cnt + (~valid).to(torch.float32)

            pack[0].copy_(loss_sum)
            pack[1].copy_(norm_sum)
            pack[2].copy_(upd_cnt)
            pack[3].copy_(skip_cnt)
            pack[4].copy_(targets_flat.mean())

        # Warmup pass: materialize critic p.grad buffers and Adam CUDA state tensors.
        opt.zero_grad(set_to_none=True)
        _critic_body(None, None, None, None)

        self._critic_grad_params = tuple(p for p in critic_params if p.grad is not None)
        self._critic_grad_bufs = tuple(
            p.grad for p in self._critic_grad_params  # type: ignore[misc]
        )
        self._critic_zero_bufs = tuple(
            torch.zeros_like(buf) for buf in self._critic_grad_bufs
        )
        guard_list: list[torch.Tensor] = [*critic_params, *critic_buffers]
        for p in critic_params:
            st = opt.state.get(p)
            if isinstance(st, dict):
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        guard_list.append(v)
        self._critic_guard_tensors = tuple(guard_list)
        self._critic_prev_bufs = tuple(
            torch.empty_like(t) for t in self._critic_guard_tensors
        )
        if self._critic_grad_bufs:
            torch._foreach_zero_(self._critic_grad_bufs)

        # Restore exact pre-warmup critic weights, buffers, and optimizer states IN-PLACE.
        with torch.no_grad():
            for p, bkp in zip(critic_params, param_backups, strict=True):
                p.copy_(bkp)
            for b, bkp in zip(critic_buffers, buffer_backups, strict=True):
                b.copy_(bkp)
            for p, st in opt.state.items():
                if p in state_backups:
                    for k, bkp_t in state_backups[p].items():
                        if k in st and isinstance(st[k], torch.Tensor):
                            st[k].copy_(bkp_t)
                else:
                    for v in st.values():
                        if isinstance(v, torch.Tensor):
                            v.zero_()

        stream.synchronize()
        default_gen.set_state(saved_gen_state)

        cgraph = torch.cuda.CUDAGraph()
        with coordinated_cuda_graph(
            cgraph,
            stream=stream,
            device=device,
            coordinate_capture=False,
            generators=(default_gen,),
        ):
            _critic_body(
                self._critic_grad_bufs,
                self._critic_zero_bufs,
                self._critic_guard_tensors,
                self._critic_prev_bufs,
            )
        self._critic_graph = cgraph

    def _capture_graph(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
    ) -> None:
        env: Any = trainer.env
        algo = trainer.algorithm
        device = algo.device
        if isinstance(algo, APGActorCritic):
            algo.sync_target_critic()
        stream = self._resolve_stream(env, device)
        self._stream = stream

        self._actor_params = tuple(algo._optimization_parameters())
        self._allocate_static_buffers(trainer, horizon)
        self._const_tensor_cache.clear()
        env_id = id(env)
        if self._warp_scratch_pool_env_id != env_id:
            self._warp_scratch_pool.clear()
            self._warp_scratch_pool_env_id = env_id

        generators = collect_cuda_generators(env, device)
        saved_rng_states = [(g, g.get_state().clone()) for g in generators]

        prev_graph_mode = getattr(env, "graph_capture_mode", False)
        has_graph_mode_attr = hasattr(env, "graph_capture_mode")

        caller_stream = torch.cuda.current_stream(device)
        if caller_stream != stream:
            stream.wait_stream(caller_stream)

        try:
            if has_graph_mode_attr:
                env.graph_capture_mode = True
            trainer.policy.train()

            with acquire_capture_lock(device):
                with (
                    capture_stream_context(stream, self._warp_stream),
                    algo.rollout_context(),
                    constant_tensor_cache_guard(self._const_tensor_cache),
                    warp_scratch_reuse_guard(self._warp_scratch_pool),
                    GraphSafeIndexMode(),
                ):
                    # Warmup passes: JIT-compile Warp forward/backward kernels,
                    # populate caching allocator, and materialize active actor p.grad buffers.
                    use_chunked = (
                        self.graph_chunk_steps is not None
                        and self.graph_chunk_steps < horizon
                    )
                    is_ac = isinstance(algo, APGActorCritic)
                    capture_fo_backward = (not is_ac) or algo.captures_fo_backward()
                    algo.optimizer.zero_grad(set_to_none=True)

                    if use_chunked:
                        ranges = self._chunk_ranges(horizon)
                        num_chunks = len(ranges)
                        for w_idx in range(self.warmup_steps):
                            if w_idx > 0:
                                for p in self._actor_params:
                                    if p.grad is not None:
                                        p.grad.zero_()
                            recs: list[dict[str, Any]] = []
                            for c_idx, (s_t, e_t) in enumerate(ranges):
                                recs.append(
                                    self._rollout_chunk_forward(
                                        trainer,
                                        horizon,
                                        c_idx,
                                        s_t,
                                        e_t,
                                        is_last_chunk=(c_idx + 1 == num_chunks),
                                        zero_grads_inplace=False,
                                    )
                                )
                            if capture_fo_backward:
                                cur_smask: tuple[bool, ...] | None = None
                                cur_wact = False
                                for c_idx in range(num_chunks - 1, -1, -1):
                                    is_last = c_idx + 1 == num_chunks
                                    cur_smask, cur_wact = self._rollout_chunk_backward(
                                        recs[c_idx],
                                        is_last_chunk=is_last,
                                        state_grad_mask=(
                                            None if is_last else cur_smask
                                        ),
                                        weight_grad_active=(
                                            False if is_last else cur_wact
                                        ),
                                    )
                            del recs
                    else:
                        for w_idx in range(self.warmup_steps):
                            if w_idx > 0:
                                for p in self._actor_params:
                                    if p.grad is not None:
                                        p.grad.zero_()
                            self._rollout_and_backward(
                                trainer,
                                horizon,
                                zero_grads_inplace=False,
                            )

                    self._captured_grad_params = tuple(
                        p for p in self._actor_params if p.grad is not None
                    )
                    self._captured_grad_bufs = tuple(
                        p.grad for p in self._captured_grad_params  # type: ignore[misc]
                    )
                    self._zero_captured_grads_inplace()

                    # Restore pre-warmup RNG states and release idle default-pool
                    # warmup blocks so the CUDA Graph private pool reuses VRAM.
                    stream.synchronize()
                    gc.collect()
                    torch.cuda.empty_cache()
                    for g, st in saved_rng_states:
                        g.set_state(st)

                    if use_chunked:
                        ranges = self._chunk_ranges(horizon)
                        num_chunks = len(ranges)
                        shared_pool = torch.cuda.graph_pool_handle()
                        fwd_graphs: list[torch.cuda.CUDAGraph] = []
                        bwd_graphs: list[torch.cuda.CUDAGraph] = []
                        cap_recs: list[dict[str, Any]] = []
                        for c_idx, (s_t, e_t) in enumerate(ranges):
                            fg = torch.cuda.CUDAGraph()
                            with coordinated_cuda_graph(
                                fg,
                                stream=stream,
                                device=device,
                                warp_stream=self._warp_stream,
                                pool=shared_pool,
                                coordinate_capture=False,
                                generators=generators,
                            ):
                                cap_recs.append(
                                    self._rollout_chunk_forward(
                                        trainer,
                                        horizon,
                                        c_idx,
                                        s_t,
                                        e_t,
                                        is_last_chunk=(c_idx + 1 == num_chunks),
                                        zero_grads_inplace=True,
                                    )
                                )
                            fwd_graphs.append(fg)

                        if capture_fo_backward:
                            cap_smask: tuple[bool, ...] | None = None
                            cap_wact = False
                            for c_idx in range(num_chunks - 1, -1, -1):
                                is_last = c_idx + 1 == num_chunks
                                bg = torch.cuda.CUDAGraph()
                                with coordinated_cuda_graph(
                                    bg,
                                    stream=stream,
                                    device=device,
                                    warp_stream=self._warp_stream,
                                    pool=shared_pool,
                                    coordinate_capture=False,
                                    generators=generators,
                                ):
                                    cap_smask, cap_wact = self._rollout_chunk_backward(
                                        cap_recs[c_idx],
                                        is_last_chunk=is_last,
                                        state_grad_mask=(
                                            None if is_last else cap_smask
                                        ),
                                        weight_grad_active=(
                                            False if is_last else cap_wact
                                        ),
                                    )
                                bwd_graphs.append(bg)
                        del cap_recs
                        self._graph = None
                        self._fwd_graphs = tuple(fwd_graphs)
                        self._bwd_graphs = tuple(bwd_graphs)
                    else:
                        graph = torch.cuda.CUDAGraph()
                        with coordinated_cuda_graph(
                            graph,
                            stream=stream,
                            device=device,
                            warp_stream=self._warp_stream,
                            coordinate_capture=False,
                            generators=generators,
                        ):
                            self._rollout_and_backward(
                                trainer,
                                horizon,
                                zero_grads_inplace=True,
                            )
                        self._graph = graph
                        self._fwd_graphs = ()
                        self._bwd_graphs = ()

                # Capture critic TD(lambda) + Adam regression graph while critic params
                # have requires_grad=True (outside algo.rollout_context()).
                with torch.cuda.stream(stream):
                    self._capture_critic_graph(trainer, horizon, stream)
                    # Rebind env to untouched pre-update _in_state so update #1 replays from S_0.
                    self._bind_env_to_static_state(env, obs=None)
        finally:
            if has_graph_mode_attr:
                env.graph_capture_mode = prev_graph_mode
            if caller_stream != stream:
                caller_stream.wait_stream(stream)

        self._captured_key = self._capture_key(trainer, horizon)

    def _ensure_grad_bindings(self) -> None:
        """Guarantee every captured actor parameter points to its static grad buffer."""
        for p, buf in zip(
            self._captured_grad_params, self._captured_grad_bufs, strict=True
        ):
            if p.grad is not buf:
                p.grad = buf

    def _ensure_critic_graph_bindings(self, algo: APGActorCritic) -> None:
        """Keep critic static grad buffers and live 0-D CUDA lr tensors synchronized."""
        for p, buf in zip(
            self._critic_grad_params, self._critic_grad_bufs, strict=True
        ):
            if p.grad is not buf:
                p.grad = buf
        for group, lr_t in zip(
            algo.critic_optimizer.param_groups, self._g_critic_lrs, strict=True
        ):
            cur_lr = group["lr"]
            if cur_lr is not lr_t:
                lr_t.fill_(float(cur_lr))
                group["lr"] = lr_t

    def _run_critic_update(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
    ) -> dict[str, float]:
        """Run critic regression via captured CUDA Graph (or exact eager fallback)."""
        algo = trainer.algorithm
        assert isinstance(algo, APGActorCritic)

        algo.sync_critic_learning_rate()
        if self._critic_graph is not None and self._g_critic_metrics_pack is not None:
            critic_started = time.perf_counter()
            self._ensure_critic_graph_bindings(algo)
            self._critic_graph.replay()
            algo.update_target_critic()
            loss_sum, norm_sum, upd_cnt, skip_cnt, target_mean = (
                self._g_critic_metrics_pack.tolist()
            )
            if skip_cnt > 0.0 and not algo.cfg.skip_nonfinite_updates:
                raise FloatingPointError(
                    "APGActorCritic produced non-finite critic gradients."
                )
            updates = max(int(round(upd_cnt)), 1)
            return {
                "critic_loss": float(loss_sum) / updates,
                "critic_grad_norm": float(norm_sum) / updates,
                "critic_updates": float(upd_cnt),
                "critic_skipped_updates": float(skip_cnt),
                "critic_target_mean": float(target_mean),
                "critic_weight_mean": 1.0,
                "critic_seconds": time.perf_counter() - critic_started,
            }

        return self._run_critic_update_eager(trainer, horizon)

    def _run_critic_update_eager(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
    ) -> dict[str, float]:
        """Exact eager APGActorCritic TD(lambda) critic regression fallback."""
        algo = trainer.algorithm
        assert isinstance(algo, APGActorCritic)
        policy = trainer.policy
        device = algo.device
        critic_started = time.perf_counter()

        assert self._g_critic_in_buf is not None
        assert self._g_critic_succ_buf is not None
        assert self._g_rew_buf is not None
        assert self._g_cont_buf is not None
        assert self._g_done_buf is not None
        assert self._g_critic_w_buf is not None

        B = int(trainer.env.num_envs)
        N = horizon * B
        obs_dim = int(self._g_critic_in_buf.shape[-1])
        inputs_hb = self._g_critic_in_buf
        succ_hb = self._g_critic_succ_buf
        rew_hb = self._g_rew_buf
        cont_hb = self._g_cont_buf
        done_hb = self._g_done_buf
        weights_hb = self._g_critic_w_buf

        if algo.cfg.update_critic_normalization:
            active_hb = weights_hb > 0
            missing = torch.ones_like(done_hb)
            missing[:-1] = done_hb[:-1] | ~active_hb[1:]
            bootstrap = active_hb & (cont_hb > 0) & missing
            samples = torch.cat((inputs_hb[active_hb], succ_hb[bootstrap]), dim=0)
            if samples.shape[0] > 0:
                policy.update_critic_normalization(samples)

        use_ppo = algo.uses_ppo_actor
        with torch.no_grad(), algo._frozen_critic():
            next_values = _eval_bootstrap_value(
                algo, policy, succ_hb.reshape(N, obs_dim)
            ).reshape(horizon, B)
            old_values_flat = (
                _eval_critic_value(policy, inputs_hb.reshape(N, obs_dim))
                if (use_ppo or algo.cfg.critic_clip_coef is not None)
                else None
            )
            targets_flat = differentiable_lambda_returns(
                rew_hb,
                next_values,
                cont_hb,
                done_hb,
                gamma=algo.cfg.gamma,
                gae_lambda=algo.cfg.gae_lambda,
            ).reshape(-1)

        inputs_flat = inputs_hb.reshape(N, obs_dim)
        weights_flat = weights_hb.reshape(-1)
        target_mean_t = targets_flat.mean()
        weight_mean_t = weights_flat.mean()

        active = weights_flat > 0
        inputs_flat = inputs_flat[active]
        targets_flat = targets_flat[active]
        weights_flat = weights_flat[active]
        n_active = int(inputs_flat.shape[0])

        ppo_metrics: dict[str, float] = {}
        if use_ppo:
            assert (
                old_values_flat is not None
                and self._g_ppo_act_buf is not None
                and self._g_ppo_logp_buf is not None
                and self._g_obs_raw_buf is not None
            )
            ppo_obs_src = (
                self._g_ppo_obs_buf
                if self._g_ppo_obs_buf is not None
                else self._g_obs_raw_buf
            )
            act_dim = int(self._g_ppo_act_buf.shape[-1])
            ppo_metrics = algo.run_ppo_actor_update(
                ppo_obs_src.reshape(N, obs_dim)[active],
                self._g_ppo_act_buf.reshape(N, act_dim)[active],
                self._g_ppo_logp_buf.reshape(-1)[active],
                targets_flat - old_values_flat[active],
                weights_flat,
                old_means=(
                    None
                    if self._g_ppo_mean_buf is None
                    else self._g_ppo_mean_buf.reshape(N, act_dim)[active]
                ),
                old_stds=(
                    None
                    if self._g_ppo_std_buf is None
                    else self._g_ppo_std_buf.reshape(N, act_dim)[active]
                ),
                critic_inputs=inputs_flat,
            )

        algo.sync_critic_learning_rate()
        old_vals_active = (
            old_values_flat[active]
            if (old_values_flat is not None and algo.cfg.critic_clip_coef is not None)
            else None
        )
        crit_clip = algo.cfg.critic_clip_coef
        totals = inputs_flat.new_zeros(3)
        updates = 0
        critic_params = algo._critic_parameters
        max_gn = float(algo.cfg.critic_max_grad_norm)
        n_epochs = algo.cfg.critic_epochs if n_active > 0 else 0
        n_mb = min(algo.cfg.critic_minibatches, max(n_active, 1))

        for _ in range(n_epochs):
            indices = torch.randperm(n_active, device=device)
            for batch in indices.tensor_split(n_mb):
                preds = _eval_critic_value(policy, inputs_flat[batch])
                diff_sq = (preds - targets_flat[batch]).square()
                if crit_clip is not None and old_vals_active is not None:
                    ov = old_vals_active[batch]
                    clipped = ov + (preds - ov).clamp(-crit_clip, crit_clip)
                    diff_sq = torch.maximum(
                        diff_sq, (clipped - targets_flat[batch]).square()
                    )
                wb = weights_flat[batch]
                loss = (diff_sq * wb).sum() / wb.sum().clamp_min(1.0)
                algo.critic_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(critic_params, max_gn)
                if bool(torch.isfinite(loss) & torch.isfinite(norm)):
                    algo.critic_optimizer.step()
                    totals[0] += loss.detach()
                    totals[1] += norm.detach()
                    updates += 1
                else:
                    algo.critic_optimizer.zero_grad(set_to_none=True)
                    totals[2] += 1
                    if not algo.cfg.skip_nonfinite_updates:
                        raise FloatingPointError(
                            "APGActorCritic produced non-finite critic gradients."
                        )

        algo.update_target_critic()
        t_vals = torch.stack(
            (totals[0], totals[1], totals[2], target_mean_t, weight_mean_t)
        ).tolist()
        return {
            **ppo_metrics,
            "critic_loss": float(t_vals[0]) / max(updates, 1),
            "critic_grad_norm": float(t_vals[1]) / max(updates, 1),
            "critic_updates": float(updates),
            "critic_skipped_updates": float(t_vals[2]),
            "critic_target_mean": float(t_vals[3]),
            "critic_weight_mean": float(t_vals[4]),
            "critic_seconds": time.perf_counter() - critic_started,
        }

    def _update_episode_trackers(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
    ) -> None:
        assert self._g_rew_buf is not None and self._g_done_buf is not None
        if not bool(self._g_done_buf.any()):
            trainer._episode_return += self._g_rew_buf.sum(dim=0)
            trainer._episode_length += horizon
            return
        for t in range(horizon):
            trainer._episode_return += self._g_rew_buf[t]
            trainer._episode_length += 1
            done_indices = torch.nonzero(self._g_done_buf[t], as_tuple=False).squeeze(
                -1
            )
            if done_indices.numel() == 0:
                continue
            trainer.ret_window.extend(
                float(v) for v in trainer._episode_return[done_indices].cpu().tolist()
            )
            trainer.len_window.extend(
                float(v) for v in trainer._episode_length[done_indices].cpu().tolist()
            )
            trainer._episode_return[done_indices] = 0.0
            trainer._episode_length[done_indices] = 0

    def run_update(
        self,
        trainer: DifferentiableTrainer,
        *,
        segment_length: int,
    ) -> tuple[int, dict[str, float]]:
        if trainer.collector._observation is None:
            trainer.collector.reset(seed=trainer.cfg.rollout_seed)
            if trainer.cfg.random_initial_episode_progress:
                trainer._randomize_episode_progress()

        env: Any = trainer.env
        algo = trainer.algorithm
        device = algo.device
        key = self._capture_key(trainer, segment_length)

        prev_graph_mode = getattr(env, "graph_capture_mode", False)
        has_graph_mode_attr = hasattr(env, "graph_capture_mode")

        try:
            if self._captured_key != key or (
                self._graph is None and not self._fwd_graphs
            ):
                self._capture_graph(trainer, segment_length)

            assert self._stream is not None
            assert self._graph is not None or bool(self._fwd_graphs)
            assert self._out_obs is not None
            assert self._g_obs_raw_buf is not None
            assert self._g_loss is not None
            assert self._g_obj is not None
            assert self._g_ent is not None
            assert self._g_metrics_pack is not None

            stream = self._stream
            caller_stream = torch.cuda.current_stream(device)
            if caller_stream != stream:
                stream.wait_stream(caller_stream)

            with torch.cuda.stream(stream):
                # 1. Refresh static normalizer stats and ensure input state + grad bindings.
                if isinstance(algo, APGActorCritic):
                    algo.sync_target_critic()
                self._refresh_normalizer_buffers(trainer)
                self._sync_env_into_input_buffers(env)
                self._ensure_grad_bindings()

                fo_enabled = (
                    not isinstance(algo, APGActorCritic) or algo.fo_step_active()
                )

                # 2. Replay the entire H-step forward + bootstrap + backward CUDA Graph(s).
                if self._fwd_graphs:
                    for fg in self._fwd_graphs:
                        fg.replay()
                    if fo_enabled:
                        for bg in self._bwd_graphs:
                            bg.replay()
                else:
                    assert self._graph is not None
                    self._graph.replay()

                # 3. Advance static state buffers (_out -> _in) and rebind env.
                for dst, src in zip(self._in_state, self._out_state, strict=True):
                    dst.copy_(src)
                for dst, src in zip(
                    self._in_meta_tensors, self._out_meta_tensors, strict=True
                ):
                    dst.copy_(src)
                self._bind_env_to_static_state(env, obs=self._out_obs)
                trainer.collector.set_observation(self._out_obs)
                self._on_replay_gradients_ready(trainer)

                # 4. Clip actor gradients & perform single packed finite check.
                if fo_enabled and self._captured_grad_params:
                    grad_norm_t = torch.nn.utils.clip_grad_norm_(
                        self._captured_grad_params, algo.cfg.max_grad_norm
                    )
                else:
                    grad_norm_t = torch.zeros((), dtype=torch.float32, device=device)

                self._g_metrics_pack[0].copy_(self._g_loss)
                self._g_metrics_pack[1].copy_(self._g_obj)
                self._g_metrics_pack[2].copy_(self._g_ent)
                self._g_metrics_pack[3].copy_(grad_norm_t)
                if self._grad_stats is not None:
                    self._g_metrics_pack[4].copy_(self._grad_stats.norm_sum)
                    self._g_metrics_pack[5].copy_(self._grad_stats.norm_max)
                    self._g_metrics_pack[6].copy_(self._grad_stats.finite_rows)
                    self._g_metrics_pack[7].copy_(self._grad_stats.rows)
                    self._g_metrics_pack[8].copy_(self._grad_stats.clipped_rows)
                    self._g_metrics_pack[9].copy_(self._grad_stats.nonfinite_rows)
                    self._g_metrics_pack[10].copy_(self._grad_stats.dropped_rows)
                    packed_vals = self._g_metrics_pack.tolist()
                    loss_val, obj_val, ent_val, grad_norm_val = packed_vals[:4]
                    (
                        gs_norm_sum,
                        gs_norm_max,
                        gs_finite_rows,
                        gs_rows,
                        gs_clipped_rows,
                        gs_nonfinite_rows,
                        gs_dropped_rows,
                    ) = packed_vals[4:11]
                else:
                    loss_val, obj_val, ent_val, grad_norm_val = self._g_metrics_pack[
                        :4
                    ].tolist()
                    gs_rows = 0.0
                    gs_dropped_rows = 0.0

                loss_finite = math.isfinite(loss_val)
                grad_finite = math.isfinite(grad_norm_val)
                max_before = float(algo.cfg.max_grad_norm_before_clip)
                excessive_grad = (not grad_finite) or (
                    max_before > 0.0 and grad_norm_val > max_before
                )
                dropped_all = bool(
                    self._grad_stats is not None
                    and grad_norm_val == 0.0
                    and gs_rows > 0.0
                    and gs_dropped_rows == gs_rows
                )

                use_ppo = isinstance(algo, APGActorCritic) and algo.uses_ppo_actor
                run_ppo_first = (
                    isinstance(algo, APGActorCritic) and algo.runs_ppo_before_fo
                )
                skipped_update = 0.0
                skipped_excessive = 0.0
                fo_only_spike = False
                fo_step_ready = False
                fo_kl_metrics: dict[str, float] = {}
                if not loss_finite:
                    self._zero_captured_grads_inplace()
                    skipped_update = 1.0
                    if not algo.cfg.skip_nonfinite_updates:
                        raise FloatingPointError(
                            "TruncatedBPTTStrategy(use_cuda_graph=True) produced a non-finite loss."
                        )
                elif fo_enabled and (excessive_grad or dropped_all):
                    self._zero_captured_grads_inplace()
                    skipped_update = 1.0
                    skipped_excessive = float(excessive_grad)
                    if use_ppo:
                        fo_only_spike = True
                    elif not algo.cfg.skip_nonfinite_updates:
                        if dropped_all:
                            raise FloatingPointError(
                                "TruncatedBPTTStrategy(use_cuda_graph=True) discarded all non-finite action adjoints."
                            )
                        raise FloatingPointError(
                            "TruncatedBPTTStrategy(use_cuda_graph=True) produced non-finite or excessive actor gradients."
                        )
                elif fo_enabled:
                    algo._after_gradient_clip()
                    if run_ppo_first:
                        fo_step_ready = True
                    else:
                        fo_kl_metrics: dict[str, float] = {}
                        if algo._fo_kl_enabled():
                            obs_src = (
                                self._g_ppo_obs_buf
                                if self._g_ppo_obs_buf is not None
                                else self._g_obs_raw_buf
                            )
                            sample_obs = obs_src.reshape(-1, obs_src.shape[-1])
                            if (
                                self._g_ppo_obs_buf is None
                                and self._g_obs_mean is not None
                            ):
                                with torch.no_grad():
                                    sample_obs = self._normalize_obs_static(
                                        sample_obs[:2048]
                                    )
                            pre_mean, pre_std = algo._sample_actor_mean_std(sample_obs)
                            before_params, before_opt = (
                                algo._snapshot_fo_actor_state()
                                if algo.cfg.fo_kl_hard_limit is not None
                                else (None, None)
                            )
                            algo.optimizer.step()
                            algo._step_scheduler()
                            fo_kl_metrics = algo._finish_fo_kl_control(
                                sample_obs,
                                pre_mean,
                                pre_std,
                                before_params,
                                before_opt,
                            )
                        else:
                            algo.optimizer.step()
                            algo._step_scheduler()
                else:
                    fo_kl_metrics = {}
                    algo._step_scheduler()

                if self.track_episode_stats:
                    self._update_episode_trackers(trainer, segment_length)

                # 5. Run PPO+critic updates FIRST when run_ppo_first so PPO sees exact theta_0!
                crit_metrics: dict[str, float] = {}
                if not (fo_enabled and not run_ppo_first):
                    fo_kl_metrics = {}
                if isinstance(algo, APGActorCritic):
                    if skipped_update == 0.0 or fo_only_spike:
                        crit_metrics = self._run_critic_update(trainer, segment_length)
                        if fo_only_spike and crit_metrics.get("ppo_updates", 0.0) > 0.0:
                            skipped_update = 0.0
                        algo.on_update_completed()
                    else:
                        crit_metrics["critic_seconds"] = 0.0

                # 6. Apply preserved FO step AFTER PPO (rebind static captured grad buffers).
                if fo_step_ready:
                    assert isinstance(algo, APGActorCritic)
                    ppo_obs_src = (
                        self._g_ppo_obs_buf
                        if self._g_ppo_obs_buf is not None
                        else self._g_obs_raw_buf
                    )
                    need_fo_kl = (
                        algo.cfg.fo_desired_kl is not None
                        or algo.cfg.fo_kl_hard_limit is not None
                    )
                    sample_obs = (
                        ppo_obs_src.reshape(-1, ppo_obs_src.shape[-1])
                        if ppo_obs_src is not None and need_fo_kl
                        else None
                    )
                    pre_mean, pre_std = (
                        algo._sample_actor_mean_std(sample_obs)
                        if sample_obs is not None
                        else (None, None)
                    )
                    before_params, before_opt = (
                        algo._snapshot_fo_actor_state()
                        if (
                            sample_obs is not None
                            and algo.cfg.fo_kl_hard_limit is not None
                        )
                        else (None, None)
                    )
                    self._ensure_grad_bindings()
                    algo.optimizer.step()
                    algo._step_scheduler()
                    if sample_obs is not None:
                        fo_kl_metrics = algo._finish_fo_kl_control(
                            sample_obs,
                            pre_mean,
                            pre_std,
                            before_params,
                            before_opt,
                        )

                # 7. Update observation normalizer on detached raw rollout observations.
                if trainer.observation_normalizer is not None and (
                    skipped_update == 0.0 or fo_only_spike
                ):
                    obs_flat = self._g_obs_raw_buf.reshape(
                        -1, self._g_obs_raw_buf.shape[-1]
                    )
                    if bool(torch.isfinite(obs_flat).all()):
                        trainer.observation_normalizer.update(obs_flat)

                # 8. Build metrics dict.
                metrics: dict[str, float] = {
                    "loss": float(loss_val),
                    "objective": float(obj_val),
                    "entropy": float(ent_val),
                    "grad_norm": float(grad_norm_val),
                    "skipped_update": float(skipped_update),
                    "skipped_excessive_gradient": float(skipped_excessive),
                    "learning_rate": float(algo.current_learning_rate()),
                    "bptt_current_segment_length": float(segment_length),
                    "cuda_graph_replayed": 1.0,
                }
                metrics.update(fo_kl_metrics)
                if self._grad_stats is not None:
                    metrics.update(
                        {
                            "action_adjoint_preclip_mean_norm": (
                                gs_norm_sum / gs_finite_rows
                                if gs_finite_rows > 0.0
                                else 0.0
                            ),
                            "action_adjoint_preclip_max_norm": float(gs_norm_max),
                            "action_adjoint_clipped_fraction": (
                                gs_clipped_rows / gs_rows if gs_rows > 0.0 else 0.0
                            ),
                            "action_adjoint_dropped_rows": gs_dropped_rows,
                            "action_adjoint_nonfinite_fraction": (
                                gs_nonfinite_rows / gs_rows if gs_rows > 0.0 else 0.0
                            ),
                        }
                    )
                metrics.update(crit_metrics)

            if caller_stream != stream:
                caller_stream.wait_stream(stream)
            return segment_length, metrics
        finally:
            if has_graph_mode_attr:
                env.graph_capture_mode = prev_graph_mode
