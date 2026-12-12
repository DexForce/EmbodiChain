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
(``FullBPTTStrategy`` vs. ``TruncatedBPTTStrategy``, plus extensible registry
hooks) from *what* objective and value estimator an algorithm optimizes
(``APG`` vs. ``APGActorCritic``).  In this 2x2 orthogonal decomposition,
short-horizon actor-critic (SHAC) is simply ``TruncatedBPTTStrategy`` paired
with ``APGActorCritic``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, TypeAlias

import torch

from embodichain.learning.rl.collector import DifferentiableRollout
from embodichain.learning.rl.env import (
    DifferentiableEnvProtocol,
    DifferentiableRolloutSpec,
    ScheduledDifferentiableEnvProtocol,
)

if TYPE_CHECKING:
    from embodichain.learning.rl.differentiable_trainer import (
        DifferentiableTrainer,
        DifferentiableTrainerCfg,
    )

__all__ = [
    "BPTTStrategy",
    "BPTTStrategyFactory",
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
        metadata: Optional scalar metadata reported alongside training metrics.
    """

    rollout: DifferentiableRollout
    episode_boundary: EpisodeBoundaryMode = EpisodeBoundaryMode.RESTART
    carry_discount: bool = False
    objective_scale: float | torch.Tensor = 1.0
    accumulation_scale: float = 1.0
    terminal_value: torch.Tensor | None = None
    metadata: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.episode_boundary, EpisodeBoundaryMode):
            object.__setattr__(
                self,
                "episode_boundary",
                EpisodeBoundaryMode(self.episode_boundary),
            )


class BPTTStrategy(ABC):
    """Controls temporal rollout unrolling, truncation boundaries, and cleanup."""

    canonical_mode: str
    prefers_update_budget: bool = False

    def validate_config(
        self,
        cfg: DifferentiableTrainerCfg,
        update_horizon: int,
    ) -> None:
        """Validate trainer settings required by this strategy."""
        if update_horizon <= 0:
            raise ValueError("update_horizon must be positive.")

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
    ``APGActorCritic`` this yields SHAC (Short-Horizon Actor-Critic).
    """

    canonical_mode = "segmented"
    prefers_update_budget = False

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
        super().validate_config(cfg, update_horizon)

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

    def run_update(
        self,
        trainer: DifferentiableTrainer,
        *,
        update_steps: int | None = None,
    ) -> tuple[int, dict[str, float]]:
        steps = trainer.update_horizon if update_steps is None else update_steps
        if steps <= 0:
            raise ValueError("num_steps must be positive.")
        collected_steps = 0
        trainer.algorithm.begin_update()
        try:
            while collected_steps < steps:
                segment_steps = min(
                    trainer.cfg.segment_length,
                    steps - collected_steps,
                )
                with trainer.algorithm.rollout_context():
                    rollout = trainer.collector.collect(
                        segment_steps,
                        deterministic=trainer.cfg.deterministic_actions,
                        on_step_callback=trainer._on_step,
                    )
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
        except Exception:
            trainer.algorithm.cancel_update()
            raise


class FullBPTTStrategy(BPTTStrategy):
    """Full-horizon BPTT over independent reset rollouts and microbatches.

    Supports fixed horizons as well as ``ScheduledDifferentiableEnvProtocol``
    variable-horizon rollouts with gradient accumulation across microbatches.
    """

    canonical_mode = "complete"
    prefers_update_budget = True

    def validate_config(
        self,
        cfg: DifferentiableTrainerCfg,
        update_horizon: int,
    ) -> None:
        super().validate_config(cfg, update_horizon)
        if cfg.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive.")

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
                seed = (
                    trainer.cfg.rollout_seed
                    if trainer._rollout_index == 0
                    else None
                )
                trainer.collector.reset(seed=seed)
                with trainer.algorithm.rollout_context():
                    rollout = trainer.collector.collect(
                        spec.num_steps,
                        deterministic=trainer.cfg.deterministic_actions,
                        on_step_callback=trainer._on_step,
                    )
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
                trainer.collector.detach_state()
                collected_steps += rollout.num_steps
                # Retire snapshots before the next collection or critic update.
                del chunk, rollout
                for key, value in spec.metadata.items():
                    metadata.setdefault(str(key), []).append(float(value))
                trainer._rollout_index += 1
            metrics = trainer.algorithm.finish_update()
        except Exception:
            trainer.algorithm.cancel_update()
            raise
        for key, values in metadata.items():
            metrics[f"rollout_{key}_mean"] = sum(values) / len(values)
        return collected_steps, metrics

    @staticmethod
    def _prepare_rollout(
        trainer: DifferentiableTrainer,
    ) -> DifferentiableRolloutSpec:
        if isinstance(trainer.env, ScheduledDifferentiableEnvProtocol):
            return trainer.env.prepare_differentiable_rollout(trainer._rollout_index)
        return DifferentiableRolloutSpec(num_steps=trainer.update_horizon)


BPTTStrategyFactory: TypeAlias = Callable[[], BPTTStrategy]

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
            canonical in _BPTT_STRATEGY_REGISTRY
            or canonical in _BPTT_STRATEGY_ALIASES
        ):
            raise ValueError(f"BPTT strategy {name!r} is already registered.")
        normalized_aliases = []
        for alias in aliases:
            alias_key = alias.strip().lower()
            if not alias_key or alias_key == canonical:
                raise ValueError(f"Invalid BPTT strategy alias {alias!r}.")
            if not override and (
                alias_key in _BPTT_STRATEGY_REGISTRY
                or alias_key in _BPTT_STRATEGY_ALIASES
            ):
                raise ValueError(
                    f"BPTT strategy alias {alias!r} is already registered."
                )
            normalized_aliases.append(alias_key)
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
        raise ValueError(
            f"Unsupported rollout_mode {mode!r}. Available: {available}."
        )
    return canonical


def build_bptt_strategy(mode: str) -> BPTTStrategy:
    """Instantiate the registered BPTT strategy for ``mode``."""
    canonical = normalize_rollout_mode(mode)
    return _BPTT_STRATEGY_REGISTRY[canonical]()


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
