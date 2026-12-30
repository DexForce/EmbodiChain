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

"""Temporal backpropagation (BPTT) strategies decoupled from APG algorithms.

Separates *how* a differentiable trajectory is unrolled and truncated in time
(``FullBPTTStrategy``, ``TruncatedBPTTStrategy``, ``CheckpointedBPTTStrategy``,
and ``AdaptiveTruncatedBPTTStrategy`` / AHAC) from *what* objective and value
estimator an algorithm optimizes (``APG`` vs. ``APGActorCritic``).  In this
orthogonal decomposition, short-horizon actor-critic (SHAC) is simply
``TruncatedBPTTStrategy`` paired with ``APGActorCritic``, and AHAC is
``AdaptiveTruncatedBPTTStrategy`` paired with ``APGActorCritic``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, TypeAlias

import torch

from embodichain.learning.rl.collector import (
    DifferentiableRollout,
    DifferentiableTransition,
)
from embodichain.learning.rl.env import (
    CheckpointedDifferentiableEnvProtocol,
    DifferentiableEnvProtocol,
    DifferentiableRolloutSpec,
    ScheduledDifferentiableEnvProtocol,
    _differentiation_spec,
)
from embodichain.learning.rl.normalization import RunningObservationNormalizer
from embodichain.utils.cuda_graph import CUDAGraphCallable

if TYPE_CHECKING:
    from embodichain.learning.rl.differentiable_trainer import (
        DifferentiableTrainer,
        DifferentiableTrainerCfg,
    )

__all__ = [
    "AdaptiveTruncatedBPTTStrategy",
    "BPTTStrategy",
    "BPTTStrategyFactory",
    "CheckpointedBPTTStrategy",
    "DifferentiableRolloutChunk",
    "EpisodeBoundaryMode",
    "FullBPTTStrategy",
    "TruncatedBPTTStrategy",
    "build_bptt_strategy",
    "get_registered_bptt_strategy_names",
    "normalize_rollout_mode",
    "register_bptt_strategy",
]


class EpisodeBoundaryMode(str, Enum):
    """Per-environment weighting and discounting semantics after ``done``."""

    RESTART = "restart"
    """Restart discount and weight to one after ``done`` (streaming TBPTT)."""

    STOP = "stop"
    """Zero out all transitions after the first ``done`` (complete episode)."""


@dataclass(frozen=True)
class DifferentiableRolloutChunk:
    """Unified rollout payload handed from a BPTT strategy to APG / APG-AC.

    Args:
        rollout: Graph-preserving transition sequence for one backward chunk.
        episode_boundary: Whether ``done`` restarts discounting inside the
            chunk (``RESTART``) or stops accumulation at the first episode
            boundary (``STOP``).
        carry_discount: Whether a value-less algorithm (``APG``) should carry
            per-environment discounts across chunks within one optimizer
            update.  Algorithms with chunk-end value bootstrapping
            (``APGActorCritic``) ignore this flag because every chunk starts a
            self-contained bootstrapped window.
        objective_scale: Scalar or per-environment multiplier applied to
            returns and entropy terms.
        accumulation_scale: Positive loss multiplier, normally reciprocal to
            the number of accumulated microbatches in one optimizer update.
        terminal_value: Optional caller-owned, graph-connected final-state
            value (consumed by ``APG``; rejected by ``APGActorCritic`` which
            owns its own frozen critic).
        initial_discount: Optional per-environment starting discount tensor
            (used by reverse-order ``CheckpointedBPTTStrategy``).
        initial_weight: Optional per-environment starting alive/survival weight
            tensor (used by reverse-order ``CheckpointedBPTTStrategy``).
        boundary_loss: Optional graph-connected scalar added to the backward
            loss without altering logged objective metrics.
        boundary_adjoints: Optional sequence of ``(output_tensor, grad_tensor)``
            pairs differentiated via ``torch.autograd.backward`` alongside the
            chunk loss (used by ``CheckpointedBPTTStrategy`` to preserve
            per-row non-finite adjoint isolation and avoid scalar dot-product
            overflow).
        terminal_weight_grad: Optional adjoint gradient on end-of-chunk
            survival weight for differentiable soft continuation across
            checkpoint block boundaries.
        bootstrap_terminal: Whether ``APGActorCritic`` should bootstrap the
            final step of this chunk with its frozen critic (``False`` for
            non-final checkpoint blocks whose tail gradient comes via
            ``boundary_loss``).
        return_horizon: Optional denominator used by ``APGActorCritic`` when
            ``normalize_return=True``; defaults to ``rollout.num_steps``.
        objective_log_scale: Positive multiplier applied only to logged
            ``objective`` and ``loss`` metrics (never to backward gradients).
            Used by multi-chunk bootstrapped strategies such as AHAC so the
            reported objective stays step-weighted while per-step actor and
            entropy gradients keep uniform ``1 / return_horizon`` scaling.
        critic_sequence_id: Optional identifier grouping detached critic
            batches from split checkpoint blocks so ``APGActorCritic`` computes
            TD(lambda) targets over the chronological full sequence.
        critic_chunk_index: Chronological block index within
            ``critic_sequence_id``.
        metadata: Optional scalar metadata reported alongside training metrics.
    """

    rollout: DifferentiableRollout
    episode_boundary: EpisodeBoundaryMode = EpisodeBoundaryMode.RESTART
    carry_discount: bool = False
    objective_scale: float | torch.Tensor = 1.0
    accumulation_scale: float = 1.0
    terminal_value: torch.Tensor | None = None
    initial_discount: torch.Tensor | None = None
    initial_weight: torch.Tensor | None = None
    boundary_loss: torch.Tensor | None = None
    boundary_adjoints: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()
    terminal_weight_grad: torch.Tensor | None = None
    bootstrap_terminal: bool = True
    return_horizon: int | None = None
    objective_log_scale: float = 1.0
    critic_sequence_id: int | None = None
    critic_chunk_index: int = 0
    metadata: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.episode_boundary, EpisodeBoundaryMode):
            object.__setattr__(
                self,
                "episode_boundary",
                EpisodeBoundaryMode(self.episode_boundary),
            )
        if (
            isinstance(self.objective_log_scale, bool)
            or not isinstance(self.objective_log_scale, (int, float))
            or not math.isfinite(self.objective_log_scale)
            or float(self.objective_log_scale) <= 0.0
        ):
            raise ValueError("objective_log_scale must be finite and positive.")


class BPTTStrategy(ABC):
    """Controls temporal rollout unrolling, truncation boundaries, and cleanup."""

    canonical_mode: str
    supports_fixed_horizon: bool = False
    supports_cuda_graph: bool = False

    def state_dict(self) -> dict[str, Any]:
        """Return strategy progress independent of optimizer and environment state."""
        return {}

    def validate_state_dict(
        self, state: Mapping[str, Any], cfg: DifferentiableTrainerCfg
    ) -> None:
        """Check progress before checkpoint loading mutates any learning state."""
        if not isinstance(state, Mapping):
            raise ValueError(
                f"{self.canonical_mode} expected a mapping for bptt_state."
            )
        if state:
            raise ValueError(f"{self.canonical_mode} has no saved strategy state.")

    def load_state_dict(
        self, state: Mapping[str, Any], cfg: DifferentiableTrainerCfg
    ) -> None:
        """Restore progress at a fresh rollout boundary."""
        self.validate_state_dict(state, cfg)

    def validate_config(
        self,
        cfg: DifferentiableTrainerCfg,
        update_horizon: int,
    ) -> None:
        """Validate trainer settings required by this strategy."""
        if update_horizon <= 0:
            raise ValueError("update_horizon must be positive.")

    def validate_env(self, env: DifferentiableEnvProtocol) -> None:
        """Validate optional environment capabilities required by this strategy."""
        del env

    def is_scheduled_variable_horizon(
        self,
        env: DifferentiableEnvProtocol,
    ) -> bool:
        """Return whether per-rollout horizons vary dynamically with ``env``."""
        del env
        return False

    @abstractmethod
    def steps_per_update(
        self,
        cfg: DifferentiableTrainerCfg,
        env: DifferentiableEnvProtocol,
        update_horizon: int,
    ) -> int | None:
        """Return vector-env transitions per update, or ``None`` if variable."""

    @abstractmethod
    def checkpoint_trainer_config(
        self,
        cfg: DifferentiableTrainerCfg,
        env: DifferentiableEnvProtocol,
        update_horizon: int,
    ) -> dict[str, Any]:
        """Return strict resume-validation metadata for checkpoint schema v2."""

    @abstractmethod
    def run_update(
        self,
        trainer: DifferentiableTrainer,
        *,
        update_steps: int | None = None,
    ) -> tuple[int, dict[str, float]]:
        """Collect chunks, accumulate gradients, and apply one optimizer step."""


class TruncatedBPTTStrategy(BPTTStrategy):
    """Truncated BPTT over fixed-length segments with ``detach_state`` cuts.

    Paired with ``APG`` this yields Truncated-BPTT APG; paired with
    ``APGActorCritic`` this yields SHAC (Short-Horizon Actor-Critic). Set
    ``use_cuda_graph=True`` to accelerate segment rollout, frozen-critic
    bootstrapping, backward, and optional critic regression via CUDA Graphs
    (built on :mod:`embodichain.utils.cuda_graph`).

    Args:
        use_cuda_graph: Whether to capture and replay each ``segment_length``
            rollout and backward pass (plus optional critic regression) using
            CUDA Graphs (requires ``update_horizon == segment_length``, the
            default when ``update_horizon`` is unset).
        warmup_steps: Number of eager warmup rollouts before CUDA Graph
            capture (requires ``use_cuda_graph=True``; must be at least ``1``).
        capture_critic_update: Whether to capture the ``APGActorCritic``
            TD(lambda) critic regression loop in a second CUDA Graph
            (requires ``use_cuda_graph=True``).
        track_episode_stats: Whether to track per-episode return and length
            windows on host after each CUDA Graph replay (requires
            ``use_cuda_graph=True``).
    """

    canonical_mode = "segmented"
    supports_cuda_graph = True

    def __init__(
        self,
        *,
        use_cuda_graph: bool = False,
        warmup_steps: int = 2,
        capture_critic_update: bool = True,
        track_episode_stats: bool = False,
    ) -> None:
        if not isinstance(use_cuda_graph, bool):
            raise TypeError("use_cuda_graph must be a bool.")
        if not use_cuda_graph and (
            warmup_steps != 2 or not capture_critic_update or track_episode_stats
        ):
            raise ValueError(
                "CUDA Graph options (warmup_steps, capture_critic_update, "
                "track_episode_stats) require use_cuda_graph=True."
            )
        self.use_cuda_graph = use_cuda_graph
        self.warmup_steps = int(warmup_steps)
        self.capture_critic_update = bool(capture_critic_update)
        self.track_episode_stats = bool(track_episode_stats)
        self._cuda_graph_runner: Any | None = None
        if use_cuda_graph:
            from embodichain.learning.rl._truncated_bptt_cuda_graph import (
                _TruncatedBPTTCUDAGraphRunner,
            )

            self._cuda_graph_runner = _TruncatedBPTTCUDAGraphRunner(
                warmup_steps=warmup_steps,
                capture_critic_update=capture_critic_update,
                track_episode_stats=track_episode_stats,
            )

    def reset_graph(self) -> None:
        """Release any captured CUDA graphs and static buffers."""
        if self._cuda_graph_runner is not None:
            self._cuda_graph_runner.reset_graph()

    def load_state_dict(
        self, state: Mapping[str, Any], cfg: DifferentiableTrainerCfg
    ) -> None:
        super().load_state_dict(state, cfg)
        self.reset_graph()

    def validate_config(
        self,
        cfg: DifferentiableTrainerCfg,
        update_horizon: int,
    ) -> None:
        if cfg.segment_length <= 0:
            raise ValueError("segment_length must be positive.")
        if update_horizon < cfg.segment_length:
            raise ValueError("update_horizon must be at least segment_length.")
        if update_horizon % cfg.segment_length != 0:
            raise ValueError("update_horizon must be divisible by segment_length.")
        if self._cuda_graph_runner is not None:
            self._cuda_graph_runner.validate_config(cfg, update_horizon)
        super().validate_config(cfg, update_horizon)

    def validate_env(self, env: DifferentiableEnvProtocol) -> None:
        if self._cuda_graph_runner is not None:
            self._cuda_graph_runner.validate_env(env)

    def steps_per_update(
        self,
        cfg: DifferentiableTrainerCfg,
        env: DifferentiableEnvProtocol,
        update_horizon: int,
    ) -> int:
        del cfg
        return update_horizon * env.num_envs

    def checkpoint_trainer_config(
        self,
        cfg: DifferentiableTrainerCfg,
        env: DifferentiableEnvProtocol,
        update_horizon: int,
    ) -> dict[str, Any]:
        del env
        return {
            "rollout_mode": self.canonical_mode,
            "deterministic_actions": cfg.deterministic_actions,
            "clip_actions_to_space": cfg.clip_actions_to_space,
            "action_adjoint_max_norm": cfg.action_adjoint_max_norm,
            "segment_length": cfg.segment_length,
            "update_horizon": update_horizon,
        }

    def _run_update_eager(
        self,
        trainer: DifferentiableTrainer,
        steps: int,
    ) -> tuple[int, dict[str, float]]:
        collected_steps = 0
        trainer.algorithm.begin_update()
        try:
            while collected_steps < steps:
                segment_steps = min(
                    trainer.cfg.segment_length,
                    steps - collected_steps,
                )
                rollout = trainer._collect_rollout(segment_steps)
                chunk = DifferentiableRolloutChunk(
                    rollout=rollout,
                    episode_boundary=EpisodeBoundaryMode.RESTART,
                    carry_discount=True,
                    objective_scale=1.0,
                    accumulation_scale=1.0,
                )
                trainer.algorithm.accumulate(chunk)
                trainer._update_observation_normalizer(rollout)
                trainer.collector.detach_state()
                collected_steps += rollout.num_steps
                # Retire snapshots before the next collection or critic update.
                del chunk, rollout
            return collected_steps, trainer.algorithm.finish_update()
        except BaseException:
            trainer.algorithm.cancel_update()
            raise

    def run_update(
        self,
        trainer: DifferentiableTrainer,
        *,
        update_steps: int | None = None,
    ) -> tuple[int, dict[str, float]]:
        steps = trainer.update_horizon if update_steps is None else int(update_steps)
        if steps <= 0:
            raise ValueError("num_steps must be positive.")
        if self._cuda_graph_runner is not None:
            # The segmented graph implements its own loss with a single
            # discount. Complete graphs use the algorithm's backward directly.
            cfg = trainer.algorithm.cfg
            if getattr(cfg, "reward_gamma", None) not in (None, cfg.gamma):
                raise ValueError(
                    "An independent reward_gamma requires use_cuda_graph=False "
                    "for segmented rollouts or a complete rollout."
                )
            if trainer.adversarial_dr is not None:
                raise ValueError(
                    "TruncatedBPTTStrategy(use_cuda_graph=True) does not support "
                    "adversarial_dr; disable use_cuda_graph when running Grad-AdvDR."
                )
            if steps > int(trainer.cfg.segment_length):
                raise ValueError(
                    "TruncatedBPTTStrategy(use_cuda_graph=True) requires "
                    f"update_steps <= segment_length (got update_steps={steps}, "
                    f"segment_length={trainer.cfg.segment_length})."
                )
            if steps == int(trainer.cfg.segment_length):
                return self._cuda_graph_runner.run_update(trainer, segment_length=steps)
        return self._run_update_eager(trainer, steps)


class FullBPTTStrategy(BPTTStrategy):
    """Full-horizon BPTT over independent reset rollouts and microbatches.

    Supports fixed horizons as well as ``ScheduledDifferentiableEnvProtocol``
    variable-horizon rollouts with gradient accumulation across microbatches.
    With ``use_cuda_graph=True``, the environment prepares start tensors with
    ``prepare_graph_rollout`` and resets from them with ``reset_graph_rollout``.
    The algorithm computes a tensor payload in the captured backward and accepts
    it exactly once outside capture, before the ordinary optimizer step.
    """

    canonical_mode = "complete"
    supports_fixed_horizon = True
    supports_cuda_graph = True

    def __init__(self, *, use_cuda_graph: bool = False) -> None:
        if not isinstance(use_cuda_graph, bool):
            raise TypeError("use_cuda_graph must be a bool.")
        self.use_cuda_graph = use_cuda_graph
        self._actor_graph: CUDAGraphCallable | None = None
        self._graph_key: tuple[Any, ...] | None = None
        self.actor_graph_status = "not_run"

    def __getstate__(self) -> dict[str, Any]:
        return {**vars(self), "_actor_graph": None, "_graph_key": None}

    def load_state_dict(
        self, state: Mapping[str, Any], cfg: DifferentiableTrainerCfg
    ) -> None:
        super().load_state_dict(state, cfg)
        self._actor_graph = self._graph_key = None
        self.actor_graph_status = "not_run"

    def validate_env(self, env: DifferentiableEnvProtocol) -> None:
        if not self.use_cuda_graph:
            return
        spec = _differentiation_spec(env)
        if (
            spec is None
            or spec.lifecycle != "fixed_horizon"
            or not callable(getattr(env, "prepare_graph_rollout", None))
            or not callable(getattr(env, "reset_graph_rollout", None))
        ):
            raise ValueError(
                "This complete rollout environment does not support use_cuda_graph=True."
            )

    def validate_config(
        self,
        cfg: DifferentiableTrainerCfg,
        update_horizon: int,
    ) -> None:
        super().validate_config(cfg, update_horizon)
        if cfg.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive.")
        if self.use_cuda_graph and cfg.gradient_accumulation_steps != 1:
            raise ValueError("Complete CUDA Graph rollouts require one microbatch.")

    def is_scheduled_variable_horizon(
        self,
        env: DifferentiableEnvProtocol,
    ) -> bool:
        return isinstance(env, ScheduledDifferentiableEnvProtocol)

    def steps_per_update(
        self,
        cfg: DifferentiableTrainerCfg,
        env: DifferentiableEnvProtocol,
        update_horizon: int,
    ) -> int | None:
        if self.is_scheduled_variable_horizon(env):
            return None
        return update_horizon * env.num_envs * cfg.gradient_accumulation_steps

    def checkpoint_trainer_config(
        self,
        cfg: DifferentiableTrainerCfg,
        env: DifferentiableEnvProtocol,
        update_horizon: int,
    ) -> dict[str, Any]:
        config: dict[str, Any] = {
            "rollout_mode": self.canonical_mode,
            "deterministic_actions": cfg.deterministic_actions,
            "clip_actions_to_space": cfg.clip_actions_to_space,
            "action_adjoint_max_norm": cfg.action_adjoint_max_norm,
            "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        }
        if not self.is_scheduled_variable_horizon(env):
            config["update_horizon"] = update_horizon
        return config

    def run_update(
        self,
        trainer: DifferentiableTrainer,
        *,
        update_steps: int | None = None,
    ) -> tuple[int, dict[str, float]]:
        del update_steps
        accumulation_steps = trainer.cfg.gradient_accumulation_steps
        collected_steps = 0
        metadata: dict[str, list[float]] = {}
        trainer.algorithm.begin_update()
        try:
            for _ in range(accumulation_steps):
                spec = self._prepare_rollout(trainer)
                seed = trainer.cfg.rollout_seed if trainer._rollout_index == 0 else None
                if self.use_cuda_graph and trainer.algorithm.device.type == "cuda":
                    self._run_graph(trainer, spec, seed)
                else:
                    self.actor_graph_status = "eager"
                    trainer.collector.reset(seed=seed)
                    rollout = trainer._collect_rollout(spec.num_steps)
                    chunk = DifferentiableRolloutChunk(
                        rollout=rollout,
                        episode_boundary=EpisodeBoundaryMode.STOP,
                        carry_discount=False,
                        objective_scale=spec.objective_scale,
                        accumulation_scale=1.0 / accumulation_steps,
                        metadata=spec.metadata,
                    )
                    trainer.algorithm.accumulate(chunk)
                    trainer._update_observation_normalizer(rollout)
                    del chunk, rollout
                trainer.collector.detach_state()
                collected_steps += spec.num_steps
                for key, value in spec.metadata.items():
                    metadata.setdefault(str(key), []).append(float(value))
                trainer._rollout_index += 1
            metrics = trainer.algorithm.finish_update()
        except BaseException:
            trainer.algorithm.cancel_update()
            raise
        for key, values in metadata.items():
            metrics[f"rollout_{key}_mean"] = sum(values) / len(values)
        return collected_steps, metrics

    def _run_graph(
        self,
        trainer: DifferentiableTrainer,
        spec: DifferentiableRolloutSpec,
        seed: int | None,
    ) -> None:
        algo, env = trainer.algorithm, trainer.env
        fixed_backward = getattr(algo, "fixed_backward", None)
        accept_backward = getattr(algo, "accept_fixed_backward", None)
        if (
            not callable(fixed_backward)
            or not callable(accept_backward)
            or trainer.adversarial_dr is not None
            or not isinstance(spec.objective_scale, (float, int))
            or spec.objective_scale != 1.0
        ):
            raise ValueError(
                "Complete CUDA Graph rollouts require a graph-aware algorithm "
                "with unit objective scale and no adversarial DR."
            )
        inputs, generator, settings = env.prepare_graph_rollout(seed)
        # Schedules may trade batch size for horizon with an unchanged number
        # of transitions. Both axes determine the captured recurrence.
        key = (
            id(trainer),
            id(env),
            id(algo),
            id(generator),
            spec.num_steps,
            env.num_envs,
            settings,
        )
        if self._actor_graph is None or key != self._graph_key:

            def backward(starts: dict[str, torch.Tensor]) -> tuple[Any, ...]:
                trainer.collector.set_observation(env.reset_graph_rollout(starts))
                rollout = trainer._collect_rollout(spec.num_steps)
                samples = None
                if trainer.observation_normalizer is not None:
                    samples = rollout.observations.detach(), rollout.alive_mask
                return fixed_backward(rollout), samples

            self._actor_graph = CUDAGraphCallable(
                backward,
                device=algo.device,
                generators=(generator,),
                use_capture_guards=False,
                isolated_workspace=True,
            )
            self._graph_key = key
        result, samples = self._actor_graph(inputs)
        self.actor_graph_status = (
            "cuda_graph" if self._actor_graph.is_captured else "eager (warming up)"
        )
        accept_backward(result, spec.num_steps)
        if samples is not None:
            observations, alive = samples
            trainer.observation_normalizer.update(observations[alive])

    @staticmethod
    def _prepare_rollout(
        trainer: DifferentiableTrainer,
    ) -> DifferentiableRolloutSpec:
        if isinstance(trainer.env, ScheduledDifferentiableEnvProtocol):
            return trainer.env.prepare_differentiable_rollout(trainer._rollout_index)
        return DifferentiableRolloutSpec(num_steps=trainer.update_horizon)


@dataclass(frozen=True)
class _TorchRNGSnapshot:
    cpu_state: torch.Tensor
    cuda_state: torch.Tensor | None = None


def _capture_torch_rng(device: torch.device) -> _TorchRNGSnapshot:
    cuda_state = (
        torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
    )
    return _TorchRNGSnapshot(
        cpu_state=torch.get_rng_state().clone(),
        cuda_state=cuda_state,
    )


def _restore_torch_rng(snapshot: _TorchRNGSnapshot, device: torch.device) -> None:
    torch.set_rng_state(snapshot.cpu_state)
    if device.type == "cuda" and snapshot.cuda_state is not None:
        torch.cuda.set_rng_state(snapshot.cuda_state, device)


def _capture_policy_buffers(policy: torch.nn.Module) -> dict[str, torch.Tensor]:
    # Include non-persistent buffers, but never clone parameters or optimizer state.
    return {name: buf.detach().clone() for name, buf in policy.named_buffers()}


@torch.no_grad()
def _restore_policy_buffers(
    policy: torch.nn.Module, saved: Mapping[str, torch.Tensor]
) -> None:
    for name, buf in policy.named_buffers():
        buf.copy_(saved[name])


@dataclass
class _StreamingMoments:
    """O(obs_dim) Chan/Welford accumulator matching RunningObservationNormalizer."""

    count: int = 0
    mean: torch.Tensor | None = None
    m2: torch.Tensor | None = None
    all_finite: bool = True

    @torch.no_grad()
    def add(self, batch: torch.Tensor, expected_dim: int, device: torch.device) -> None:
        batch = torch.as_tensor(batch, device=device)
        if batch.ndim != 2 or batch.shape[1] != expected_dim:
            raise ValueError(
                "observations must have shape [batch, observation_dim], got "
                f"{tuple(batch.shape)}."
            )
        n = int(batch.shape[0])
        if n == 0:
            return
        if not bool(torch.isfinite(batch).all()):
            self.all_finite = False
            return
        batch_mean = batch.mean(dim=0)
        batch_m2 = batch.var(dim=0, unbiased=False) * n
        if self.count == 0 or self.mean is None or self.m2 is None:
            self.mean = batch_mean
            self.m2 = batch_m2
            self.count = n
            return
        total = self.count + n
        delta = batch_mean - self.mean
        self.mean = self.mean + delta * (n / total)
        self.m2 = self.m2 + batch_m2 + delta.square() * (self.count * n / total)
        self.count = total

    @torch.no_grad()
    def apply_to(self, normalizer: RunningObservationNormalizer) -> None:
        if not self.all_finite:
            raise ValueError("observations must contain only finite values.")
        if self.count == 0 or self.mean is None or self.m2 is None:
            return
        batch_var = self.m2 / self.count
        delta = self.mean - normalizer.mean
        total_count = normalizer.count + self.count
        normalizer.mean.add_(delta * self.count / total_count)
        merged_m2 = (
            normalizer.var * normalizer.count
            + batch_var * self.count
            + delta.square() * normalizer.count * self.count / total_count
        )
        normalizer.var.copy_(merged_m2 / total_count)
        normalizer.count = float(total_count)


@dataclass
class _BlockCheckpoint:
    block_index: int
    block_len: int
    state_tensors: tuple[torch.Tensor, ...]
    metadata: Any
    rng_state: _TorchRNGSnapshot
    policy_buffers: dict[str, torch.Tensor]
    start_discount: torch.Tensor | None
    start_weight: torch.Tensor | None


class CheckpointedBPTTStrategy(BPTTStrategy):
    """Exact full-horizon BPTT with ``O(segment_length)`` peak graph memory.

    Executes two passes over each complete rollout of length ``H`` split into
    checkpoint blocks of length ``C = cfg.segment_length``:

    1. **No-grad forward sweep**: captures detached boundary states, policy
       buffers and RNG snapshots per block, releasing each rollout immediately.
    2. **Reverse-order autograd replay** (from block ``M - 1`` down to ``0``):
       restores block ``m`` with ``requires_grad=True`` boundary tensors,
       replays ``C`` differentiable steps, couples the outgoing state with the
       incoming adjoint from block ``m + 1`` via ``chunk.boundary_adjoints``, calls
       ``algorithm.accumulate(chunk)``, and immediately frees the block graph
       and simulator tape before replaying block ``m - 1``.

    Produces gradients mathematically identical to ``FullBPTTStrategy`` for
    both ``APG`` and ``APGActorCritic`` (including stochastic reparameterized
    policies, soft continuation, and TD(lambda) critic regression).
    """

    canonical_mode = "checkpointed_bptt"
    supports_fixed_horizon = True

    def validate_config(
        self,
        cfg: DifferentiableTrainerCfg,
        update_horizon: int,
    ) -> None:
        if cfg.segment_length <= 0:
            raise ValueError("segment_length must be positive.")
        super().validate_config(cfg, update_horizon)
        if cfg.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive.")

    def validate_env(self, env: DifferentiableEnvProtocol) -> None:
        spec = _differentiation_spec(env)
        if spec is not None and not spec.checkpoint_replay:
            raise ValueError("Environment does not support checkpoint replay.")
        if not isinstance(env, CheckpointedDifferentiableEnvProtocol):
            raise TypeError(
                "CheckpointedBPTTStrategy requires an environment implementing "
                "CheckpointedDifferentiableEnvProtocol "
                "(capture_checkpoint_state / restore_checkpoint_state)."
            )

    def is_scheduled_variable_horizon(
        self,
        env: DifferentiableEnvProtocol,
    ) -> bool:
        return isinstance(env, ScheduledDifferentiableEnvProtocol)

    def steps_per_update(
        self,
        cfg: DifferentiableTrainerCfg,
        env: DifferentiableEnvProtocol,
        update_horizon: int,
    ) -> int | None:
        if self.is_scheduled_variable_horizon(env):
            return None
        return update_horizon * env.num_envs * cfg.gradient_accumulation_steps

    def checkpoint_trainer_config(
        self,
        cfg: DifferentiableTrainerCfg,
        env: DifferentiableEnvProtocol,
        update_horizon: int,
    ) -> dict[str, Any]:
        config: dict[str, Any] = {
            "rollout_mode": self.canonical_mode,
            "deterministic_actions": cfg.deterministic_actions,
            "clip_actions_to_space": cfg.clip_actions_to_space,
            "action_adjoint_max_norm": cfg.action_adjoint_max_norm,
            "segment_length": cfg.segment_length,
            "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        }
        if not self.is_scheduled_variable_horizon(env):
            config["update_horizon"] = update_horizon
        return config

    def run_update(
        self,
        trainer: DifferentiableTrainer,
        *,
        update_steps: int | None = None,
    ) -> tuple[int, dict[str, float]]:
        del update_steps
        self.validate_env(trainer.env)
        env: CheckpointedDifferentiableEnvProtocol = trainer.env  # type: ignore[assignment]
        accumulation_steps = trainer.cfg.gradient_accumulation_steps
        block_size = trainer.cfg.segment_length
        device = trainer.algorithm.device
        gamma = float(trainer.algorithm.cfg.gamma)
        collected_steps = 0
        total_blocks = 0
        metadata: dict[str, list[float]] = {}

        trainer.algorithm.begin_update()
        try:
            # A first backward can give param.grad a CUDA Graph output buffer.
            # Own it before the next graph step reuses that storage. Later
            # backwards accumulate in place, including across microbatches.
            pending_grads = {
                p
                for p in trainer.algorithm._optimization_parameters()
                if p.is_cuda and p.requires_grad
            }
            if trainer.adversarial_dr is not None:
                pending_grads.update(
                    leaf
                    for leaf in trainer.adversarial_dr.active_grad_tensors()
                    if leaf.is_cuda and leaf.requires_grad
                )
            for mb_idx in range(accumulation_steps):
                spec = FullBPTTStrategy._prepare_rollout(trainer)
                seed = trainer.cfg.rollout_seed if trainer._rollout_index == 0 else None
                trainer.collector.reset(seed=seed)

                # Pass 1: no-grad sweep recording only sparse block boundaries.
                checkpoints: list[_BlockCheckpoint] = []
                use_streaming_norm = (
                    type(trainer.observation_normalizer) is RunningObservationNormalizer
                )
                streaming_moments = _StreamingMoments() if use_streaming_norm else None
                alive_obs_chunks: list[torch.Tensor] = []
                running_discount: torch.Tensor | None = None
                running_weight: torch.Tensor | None = None
                running_alive: torch.Tensor | None = None

                block_index = 0
                offset = 0
                while offset < spec.num_steps:
                    block_len = min(block_size, spec.num_steps - offset)
                    raw_tensors, raw_meta = env.capture_checkpoint_state()
                    saved_tensors = tuple(t.detach().clone() for t in raw_tensors)
                    saved_meta = deepcopy(raw_meta)
                    block_rng = _capture_torch_rng(device)
                    block_buffers = _capture_policy_buffers(trainer.policy)
                    start_discount = (
                        None if running_discount is None else running_discount.clone()
                    )
                    start_weight = (
                        None if running_weight is None else running_weight.clone()
                    )
                    if device.type == "cuda":
                        torch.compiler.cudagraph_mark_step_begin()
                        if block_index > 0:
                            # Replace any prior-block CUDA-graph outputs held by
                            # the environment or collector with cloned inputs
                            # before launching the next graph-tree step.
                            obs = env.restore_checkpoint_state(
                                tuple(t.clone() for t in saved_tensors),
                                deepcopy(saved_meta),
                            )
                            trainer.collector.set_observation(obs)
                    with torch.no_grad():
                        rollout = trainer._collect_rollout(block_len)
                    sample_reward = rollout.transitions[0].reward
                    ones = torch.ones_like(sample_reward)
                    if running_discount is None:
                        running_discount = ones.clone()
                        running_weight = ones.clone()
                        running_alive = torch.ones(
                            sample_reward.shape,
                            dtype=torch.bool,
                            device=sample_reward.device,
                        )
                        start_discount = ones.clone()
                        start_weight = ones.clone()

                    assert running_weight is not None and running_alive is not None
                    if trainer.observation_normalizer is not None:
                        alive_steps = []
                        step_alive = running_alive.clone()
                        for tr in rollout.transitions:
                            alive_steps.append(
                                step_alive
                                if tr.valid is None
                                else step_alive & tr.valid
                            )
                            step_alive = step_alive & ~tr.done
                        alive_block = rollout.observations[
                            torch.stack(alive_steps)
                        ].detach()
                        if streaming_moments is not None:
                            streaming_moments.add(
                                alive_block,
                                trainer.observation_normalizer.observation_dim,
                                trainer.observation_normalizer.device,
                            )
                        else:
                            alive_obs_chunks.append(alive_block)
                        del alive_steps, step_alive, alive_block
                    for tr in rollout.transitions:
                        running_alive = running_alive & ~tr.done
                        if not trainer.algorithm.supports_transition_weights:
                            # Plain APG only masks done, exactly as in complete rollouts.
                            running_weight = running_weight * (~tr.done).to(ones)
                            running_discount = running_discount * gamma
                            continue
                        valid = ones if tr.valid is None else tr.valid.to(ones)
                        next_valid = (
                            ones if tr.next_valid is None else tr.next_valid.to(ones)
                        )
                        soft = (
                            ones
                            if tr.continuation is None
                            else tr.continuation.to(ones)
                        )
                        cont = soft * (~tr.terminated).to(soft) * next_valid
                        running_weight = (
                            running_weight * valid * cont * (~tr.done).to(ones)
                        )
                        running_discount = running_discount * gamma

                    checkpoints.append(
                        _BlockCheckpoint(
                            block_index=block_index,
                            block_len=rollout.num_steps,
                            state_tensors=saved_tensors,
                            metadata=saved_meta,
                            rng_state=block_rng,
                            policy_buffers=block_buffers,
                            start_discount=start_discount,
                            start_weight=start_weight,
                        )
                    )
                    collected_steps += rollout.num_steps
                    offset += rollout.num_steps
                    block_index += 1
                    del rollout

                end_tensors, end_meta = env.capture_checkpoint_state()
                post_pass1_tensors = tuple(t.detach().clone() for t in end_tensors)
                post_pass1_meta = deepcopy(end_meta)
                post_pass1_rng = _capture_torch_rng(device)
                post_pass1_buffers = _capture_policy_buffers(trainer.policy)
                del end_tensors, end_meta
                total_blocks += len(checkpoints)

                # Pass 2: reverse-order differentiable replay one block at a time.
                incoming_state_grads: tuple[torch.Tensor | None, ...] | None = None
                incoming_weight_grad: torch.Tensor | None = None
                try:
                    last_block = len(checkpoints) - 1
                    for m in range(last_block, -1, -1):
                        ckpt = checkpoints.pop()
                        if device.type == "cuda":
                            torch.compiler.cudagraph_mark_step_begin()
                        state_in = tuple(
                            t.detach().clone().requires_grad_(True)
                            for t in ckpt.state_tensors
                        )
                        obs = env.restore_checkpoint_state(
                            state_in, deepcopy(ckpt.metadata)
                        )
                        trainer.collector.set_observation(obs)
                        _restore_torch_rng(ckpt.rng_state, device)
                        _restore_policy_buffers(trainer.policy, ckpt.policy_buffers)

                        replay_scope = getattr(env, "checkpoint_replay", nullcontext)
                        with replay_scope(), trainer.algorithm.rollout_context():
                            rollout = trainer.collector.collect(
                                ckpt.block_len,
                                deterministic=trainer.cfg.deterministic_actions,
                                on_step_callback=None,
                            )
                        state_out, _ = env.capture_checkpoint_state()

                        boundary_adjoints: tuple[
                            tuple[torch.Tensor, torch.Tensor], ...
                        ] = ()
                        if incoming_state_grads is not None:
                            boundary_adjoints = tuple(
                                (s_out, grad.detach())
                                for s_out, grad in zip(
                                    state_out, incoming_state_grads, strict=True
                                )
                                if grad is not None and s_out.requires_grad
                            )

                        assert ckpt.start_weight is not None
                        weight_in = (
                            ckpt.start_weight.detach().clone().requires_grad_(True)
                            if m > 0
                            else ckpt.start_weight
                        )
                        chunk = DifferentiableRolloutChunk(
                            rollout=rollout,
                            episode_boundary=EpisodeBoundaryMode.STOP,
                            carry_discount=False,
                            objective_scale=spec.objective_scale,
                            accumulation_scale=1.0 / accumulation_steps,
                            initial_discount=ckpt.start_discount,
                            initial_weight=weight_in,
                            boundary_adjoints=boundary_adjoints,
                            terminal_weight_grad=incoming_weight_grad,
                            bootstrap_terminal=(m == last_block),
                            return_horizon=spec.num_steps,
                            critic_sequence_id=mb_idx,
                            critic_chunk_index=ckpt.block_index,
                            metadata=spec.metadata,
                        )
                        trainer.algorithm.accumulate(chunk)
                        for param in tuple(pending_grads):
                            if param.grad is not None:
                                param.grad = param.grad.detach().clone()
                                pending_grads.remove(param)
                        incoming_state_grads = tuple(
                            None if s.grad is None else s.grad.detach().clone()
                            for s in state_in
                        )
                        incoming_weight_grad = (
                            None
                            if m == 0 or weight_in.grad is None
                            else weight_in.grad.detach().clone()
                        )
                        del (
                            ckpt,
                            obs,
                            chunk,
                            rollout,
                            state_out,
                            boundary_adjoints,
                            state_in,
                            weight_in,
                        )
                finally:
                    _restore_torch_rng(post_pass1_rng, device)
                    _restore_policy_buffers(trainer.policy, post_pass1_buffers)
                    restored_obs = env.restore_checkpoint_state(
                        post_pass1_tensors, post_pass1_meta
                    )
                    trainer.collector.set_observation(restored_obs)
                    trainer.collector.detach_state()
                    del (
                        restored_obs,
                        checkpoints,
                        post_pass1_tensors,
                        post_pass1_meta,
                        post_pass1_rng,
                        post_pass1_buffers,
                        incoming_state_grads,
                        incoming_weight_grad,
                    )

                if trainer.observation_normalizer is not None:
                    if streaming_moments is not None:
                        streaming_moments.apply_to(trainer.observation_normalizer)
                        del streaming_moments
                    elif alive_obs_chunks:
                        alive_observations = torch.cat(alive_obs_chunks, dim=0)
                        del alive_obs_chunks
                        if alive_observations.numel() > 0:
                            trainer.observation_normalizer.update(alive_observations)
                        del alive_observations
                for key, value in spec.metadata.items():
                    metadata.setdefault(str(key), []).append(float(value))
                trainer._rollout_index += 1

            if device.type == "cuda":
                torch.compiler.cudagraph_mark_step_begin()
            metrics = trainer.algorithm.finish_update()
        except BaseException:
            trainer.algorithm.cancel_update()
            raise

        for key, values in metadata.items():
            metrics[f"rollout_{key}_mean"] = sum(values) / len(values)
        metrics["bptt_checkpoint_blocks"] = float(total_blocks)
        return collected_steps, metrics


class AdaptiveTruncatedBPTTStrategy(BPTTStrategy):
    """Adaptive-horizon truncated BPTT (AHAC when paired with ``APGActorCritic``).

    Combines two complementary truncation safeguards without altering ``APG``
    or ``APGActorCritic``:

    1. **Online event/contact cutting**: terminates the current differentiable
       chunk immediately when ``transition.info`` signals a discontinuity
       (``cut_info_key`` truthy, or ``contact_metric_key`` exceeding
       ``contact_threshold`` or nonfinite) once ``min_segment_length`` steps have elapsed.
    2. **Closed-loop gradient-feedback horizon control**: shrinks the active
       segment cap (down to ``min_segment_length``) whenever an update is
       skipped, adjoints are nonfinite or clipping exceeds ``max_clipped_fraction``, and
       smoothly grows it back toward ``cfg.segment_length`` on clean updates.
    """

    canonical_mode = "adaptive_truncated_bptt"

    def __init__(
        self,
        *,
        min_segment_length: int = 1,
        cut_info_key: str = "bptt_cut",
        contact_metric_key: str = "contact_impulse",
        contact_threshold: float | None = None,
        shrink_factor: float = 0.5,
        growth_step: int = 1,
        max_clipped_fraction: float = 0.25,
    ) -> None:
        if type(min_segment_length) is not int or min_segment_length <= 0:
            raise ValueError("min_segment_length must be a positive int.")
        if (
            isinstance(shrink_factor, bool)
            or not isinstance(shrink_factor, (int, float))
            or not math.isfinite(shrink_factor)
            or not 0.0 < float(shrink_factor) < 1.0
        ):
            raise ValueError("shrink_factor must lie strictly in (0, 1).")
        if type(growth_step) is not int or growth_step < 0:
            raise ValueError("growth_step must be a non-negative int.")
        if (
            isinstance(max_clipped_fraction, bool)
            or not isinstance(max_clipped_fraction, (int, float))
            or not math.isfinite(max_clipped_fraction)
            or not 0.0 <= float(max_clipped_fraction) <= 1.0
        ):
            raise ValueError("max_clipped_fraction must lie in [0, 1].")
        if contact_threshold is not None and (
            isinstance(contact_threshold, bool)
            or not isinstance(contact_threshold, (int, float))
            or not math.isfinite(contact_threshold)
            or float(contact_threshold) < 0.0
        ):
            raise ValueError("contact_threshold must be finite and non-negative.")
        self.min_segment_length = int(min_segment_length)
        self.cut_info_key = str(cut_info_key)
        self.contact_metric_key = str(contact_metric_key)
        self.contact_threshold = (
            None if contact_threshold is None else float(contact_threshold)
        )
        self.shrink_factor = float(shrink_factor)
        self.growth_step = int(growth_step)
        self.max_clipped_fraction = float(max_clipped_fraction)
        self._current_segment_length: int | None = None

    @property
    def current_segment_length(self) -> int | None:
        """Current active maximum segment length controlled by gradient feedback."""
        return self._current_segment_length

    def state_dict(self) -> dict[str, Any]:
        """Save the current adaptive segment length, including feedback cuts."""
        return {"segment_length": self.current_segment_length}

    def validate_state_dict(
        self, state: Mapping[str, Any], cfg: DifferentiableTrainerCfg
    ) -> None:
        """Require a valid segment cap within the configured interval."""
        if not isinstance(state, Mapping) or set(state.keys()) != {"segment_length"}:
            raise ValueError("Invalid adaptive segment length in checkpoint.")
        cap = state["segment_length"]
        if (
            type(cap) is not int
            or not self.min_segment_length <= cap <= cfg.segment_length
        ):
            raise ValueError("Invalid adaptive segment length in checkpoint.")

    def load_state_dict(
        self, state: Mapping[str, Any], cfg: DifferentiableTrainerCfg
    ) -> None:
        """Continue feedback control with the saved cap."""
        self.validate_state_dict(state, cfg)
        self._current_segment_length = state["segment_length"]

    def validate_config(
        self,
        cfg: DifferentiableTrainerCfg,
        update_horizon: int,
    ) -> None:
        if cfg.segment_length <= 0:
            raise ValueError("segment_length must be positive.")
        if self.min_segment_length > cfg.segment_length:
            raise ValueError(
                "min_segment_length cannot exceed trainer cfg.segment_length."
            )
        super().validate_config(cfg, update_horizon)
        if self._current_segment_length is None:
            self._current_segment_length = cfg.segment_length

    def steps_per_update(
        self,
        cfg: DifferentiableTrainerCfg,
        env: DifferentiableEnvProtocol,
        update_horizon: int,
    ) -> int:
        del cfg
        return update_horizon * env.num_envs

    def checkpoint_trainer_config(
        self,
        cfg: DifferentiableTrainerCfg,
        env: DifferentiableEnvProtocol,
        update_horizon: int,
    ) -> dict[str, Any]:
        del env
        return {
            "rollout_mode": self.canonical_mode,
            "deterministic_actions": cfg.deterministic_actions,
            "clip_actions_to_space": cfg.clip_actions_to_space,
            "action_adjoint_max_norm": cfg.action_adjoint_max_norm,
            "segment_length": cfg.segment_length,
            "update_horizon": update_horizon,
            "min_segment_length": self.min_segment_length,
            "cut_info_key": self.cut_info_key,
            "contact_threshold": self.contact_threshold,
            "contact_metric_key": self.contact_metric_key,
            "growth_step": self.growth_step,
            "shrink_factor": self.shrink_factor,
            "max_clipped_fraction": self.max_clipped_fraction,
        }

    def validate_env(self, env: DifferentiableEnvProtocol) -> None:
        """Check the signal and units selected for contact-based cuts."""
        spec = _differentiation_spec(env)
        if (
            spec is not None
            and self.contact_threshold is not None
            and self.contact_metric_key not in spec.signals
        ):
            raise ValueError(
                f"Environment does not expose {self.contact_metric_key!r}."
            )

    def _should_cut_on_transition(
        self,
        transition: DifferentiableTransition,
    ) -> bool:
        flag = transition.info.get(self.cut_info_key)
        if flag is not None:
            if isinstance(flag, torch.Tensor):
                if bool(flag.detach().to(torch.bool).any()):
                    return True
            elif bool(flag):
                return True
        if self.contact_threshold is not None:
            metric = transition.info.get(self.contact_metric_key)
            if metric is not None:
                if isinstance(metric, torch.Tensor):
                    # Test each world before reducing. An undefined impulse is
                    # itself a cut and must not hide impacts in other worlds.
                    values = metric.detach()
                    return bool(
                        (
                            ~torch.isfinite(values)
                            | (values.abs() > self.contact_threshold)
                        ).any()
                    )
                value = float(metric)
                return not math.isfinite(value) or abs(value) > self.contact_threshold
        return False

    def run_update(
        self,
        trainer: DifferentiableTrainer,
        *,
        update_steps: int | None = None,
    ) -> tuple[int, dict[str, float]]:
        steps = trainer.update_horizon if update_steps is None else update_steps
        if steps <= 0:
            raise ValueError("num_steps must be positive.")
        max_len = trainer.cfg.segment_length
        if self._current_segment_length is None:
            self._current_segment_length = max_len
        active_cap = min(
            max_len, max(self.min_segment_length, self._current_segment_length)
        )

        collected_steps = 0
        num_chunks = 0
        event_cuts = 0
        trainer.algorithm.begin_update()
        try:
            while collected_steps < steps:
                chunk_budget = min(active_cap, steps - collected_steps)
                chunk_steps = 0
                triggered_event = False

                def _stop_condition(
                    transition: DifferentiableTransition,
                ) -> bool:
                    nonlocal chunk_steps, triggered_event
                    chunk_steps += 1
                    if chunk_steps < self.min_segment_length:
                        return False
                    if self._should_cut_on_transition(transition):
                        triggered_event = True
                        return True
                    return False

                rollout = trainer._collect_rollout(
                    chunk_budget, stop_condition=_stop_condition
                )
                # Value-bootstrapped algorithms (e.g. APGActorCritic)
                # differentiate through every policy step inside each chunk;
                # dividing by one shared return_horizon keeps every step's
                # actor and entropy gradient weighted by 1 / steps across
                # contact cuts and horizon shrinks without double-scaling by
                # rollout.num_steps / steps, while objective_log_scale keeps
                # the reported bootstrapped objective step-weighted.
                bootstrapped = getattr(
                    trainer.algorithm,
                    "bootstraps_chunks",
                    trainer.algorithm.supports_transition_weights,
                )
                chunk = DifferentiableRolloutChunk(
                    rollout=rollout,
                    episode_boundary=EpisodeBoundaryMode.RESTART,
                    carry_discount=True,
                    objective_scale=1.0,
                    accumulation_scale=1.0,
                    return_horizon=steps if bootstrapped else None,
                    objective_log_scale=(
                        rollout.num_steps / steps if bootstrapped else 1.0
                    ),
                )
                trainer.algorithm.accumulate(chunk)
                trainer._update_observation_normalizer(rollout)
                trainer.collector.detach_state()
                collected_steps += rollout.num_steps
                num_chunks += 1
                if triggered_event:
                    event_cuts += 1
                # Retire snapshots before the next collection or critic update.
                del chunk, rollout
            metrics = trainer.algorithm.finish_update()
        except BaseException:
            trainer.algorithm.cancel_update()
            raise

        # Closed-loop horizon adaptation based on observed update stability.
        unstable = (
            metrics.get("skipped_update", 0.0) > 0.0
            or metrics.get("action_adjoint_nonfinite_fraction", 0.0) > 0.0
            or metrics.get("action_adjoint_clipped_fraction", 0.0)
            > self.max_clipped_fraction
        )
        if unstable:
            self._current_segment_length = max(
                self.min_segment_length,
                int(active_cap * self.shrink_factor),
            )
        elif active_cap < max_len and self.growth_step > 0:
            self._current_segment_length = min(
                max_len,
                active_cap + self.growth_step,
            )

        metrics["bptt_num_chunks"] = float(num_chunks)
        metrics["bptt_mean_chunk_length"] = float(collected_steps) / max(num_chunks, 1)
        metrics["bptt_event_cuts"] = float(event_cuts)
        metrics["bptt_current_segment_length"] = float(self._current_segment_length)
        return collected_steps, metrics


BPTTStrategyFactory: TypeAlias = Callable[..., BPTTStrategy]

_BPTT_STRATEGY_REGISTRY: dict[str, BPTTStrategyFactory] = {}
_BPTT_STRATEGY_ALIASES: dict[str, str] = {}


def register_bptt_strategy(
    name: str,
    factory: BPTTStrategyFactory | None = None,
    *,
    aliases: Sequence[str] = (),
    override: bool = False,
) -> Callable[[BPTTStrategyFactory], BPTTStrategyFactory] | BPTTStrategyFactory:
    """Register a BPTT strategy factory under a canonical mode name."""

    def decorator(strategy_factory: BPTTStrategyFactory) -> BPTTStrategyFactory:
        canonical = name.strip().lower()
        if not canonical:
            raise ValueError("BPTT strategy name must be non-empty.")
        if not override and (
            canonical in _BPTT_STRATEGY_REGISTRY or canonical in _BPTT_STRATEGY_ALIASES
        ):
            raise ValueError(f"BPTT strategy {name!r} is already registered.")
        normalized_aliases = []
        for alias in aliases:
            alias_key = alias.strip().lower()
            if (
                not alias_key
                or alias_key == canonical
                or alias_key in normalized_aliases
            ):
                raise ValueError(f"Invalid BPTT strategy alias {alias!r}.")
            if alias_key in _BPTT_STRATEGY_REGISTRY or (
                not override and alias_key in _BPTT_STRATEGY_ALIASES
            ):
                raise ValueError(
                    f"BPTT strategy alias {alias!r} is already registered."
                )
            normalized_aliases.append(alias_key)
        # Promote an alias only after all names have passed validation.
        _BPTT_STRATEGY_ALIASES.pop(canonical, None)
        _BPTT_STRATEGY_REGISTRY[canonical] = strategy_factory
        for alias_key in normalized_aliases:
            _BPTT_STRATEGY_ALIASES[alias_key] = canonical
        return strategy_factory

    if factory is None:
        return decorator
    return decorator(factory)


def get_registered_bptt_strategy_names() -> list[str]:
    """Return sorted canonical names of registered BPTT strategies."""
    return sorted(_BPTT_STRATEGY_REGISTRY)


def normalize_rollout_mode(mode: str) -> str:
    """Resolve a rollout mode name or alias to its canonical strategy name."""
    key = mode.strip().lower()
    canonical = _BPTT_STRATEGY_ALIASES.get(key, key)
    if canonical not in _BPTT_STRATEGY_REGISTRY:
        available = ", ".join(
            sorted(set(_BPTT_STRATEGY_REGISTRY) | set(_BPTT_STRATEGY_ALIASES))
        )
        raise ValueError(f"Unsupported rollout_mode {mode!r}. Available: {available}.")
    return canonical


def build_bptt_strategy(mode: str, **options: Any) -> BPTTStrategy:
    """Instantiate the registered BPTT strategy for ``mode``."""
    canonical = normalize_rollout_mode(mode)
    return _BPTT_STRATEGY_REGISTRY[canonical](**options)


register_bptt_strategy(
    "segmented",
    TruncatedBPTTStrategy,
    aliases=("truncated_bptt",),
)
register_bptt_strategy(
    "complete",
    FullBPTTStrategy,
    aliases=("full_bptt",),
)
register_bptt_strategy(
    "checkpointed_bptt",
    CheckpointedBPTTStrategy,
    aliases=("checkpointed",),
)
register_bptt_strategy(
    "adaptive_truncated_bptt",
    AdaptiveTruncatedBPTTStrategy,
    aliases=("ahac",),
)
