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

"""Contracts and registration helpers for lightweight learning environments."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Protocol, TypeAlias, runtime_checkable

import torch
from gymnasium.spaces import Space
from tensordict import TensorDict

__all__ = [
    "DifferentiableObservation",
    "DifferentiableRolloutSpec",
    "DifferentiationSpec",
    "CheckpointedDifferentiableEnvProtocol",
    "DifferentiableEnvProtocol",
    "DifferentiablePhysicsParamsProtocol",
    "DifferentiableVecEnv",
    "LearningEnvProtocol",
    "LearningVecEnv",
    "build_learning_env",
    "get_registered_learning_env_names",
    "register_learning_env",
    "ScheduledDifferentiableEnvProtocol",
    "ScheduledDifferentiableVecEnv",
    "stratified_rollout_value",
]

_DifferentiationMode: TypeAlias = Literal["kinematics", "dynamics", "ndm"]
_DIFFERENTIATION_MODES: tuple[str, ...] = ("kinematics", "dynamics", "ndm")


@dataclass(frozen=True)
class DifferentiationSpec:
    """Describe a bound transition and its rollout semantics.

    Args:
        mode: Source of the state transition, independent of the host.
        lifecycle: Same-step row replacement, independent finite horizons,
            or a legacy tape that must finish backward before reset.
        step_dt: Duration of one policy action in seconds.
        recurrent_grad: Whether state gradients propagate across steps.
        terminal_batch: Whether truncation exposes a full pre-reset observation.
        checkpoint_replay: Whether backward replay can restore the complete state.
        physics_params: Whether physical parameters can be bound by name.
        signals: Additional per-transition info fields consumed by the algorithm.
    """

    mode: _DifferentiationMode
    lifecycle: Literal["same_step", "fixed_horizon", "deferred"]
    step_dt: float
    recurrent_grad: bool = True
    terminal_batch: bool = False
    checkpoint_replay: bool = False
    physics_params: bool = False
    signals: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.mode not in _DIFFERENTIATION_MODES or self.lifecycle not in (
            "same_step",
            "fixed_horizon",
            "deferred",
        ):
            raise ValueError("Unknown differentiation mode or lifecycle.")
        if (
            isinstance(self.step_dt, bool)
            or not math.isfinite(self.step_dt)
            or self.step_dt <= 0
        ):
            raise ValueError("step_dt must be positive and finite.")
        for flag in (
            self.recurrent_grad,
            self.terminal_batch,
            self.checkpoint_replay,
            self.physics_params,
        ):
            if type(flag) is not bool:
                raise TypeError("Differentiation capabilities must be booleans.")
        if isinstance(self.signals, str) or any(
            not isinstance(key, str) or not key for key in self.signals
        ):
            raise TypeError("signals must contain nonempty field names.")
        object.__setattr__(self, "signals", frozenset(self.signals))


DifferentiableObservation: TypeAlias = torch.Tensor | TensorDict
LearningEnvFactory: TypeAlias = Callable[..., "LearningEnvProtocol"]

_LEARNING_ENV_REGISTRY: dict[str, LearningEnvFactory] = {}


@dataclass(frozen=True)
class DifferentiableRolloutSpec:
    """Describe one independent complete rollout used for a gradient microbatch.

    Args:
        num_steps: Full rollout horizon. The trainer must not detach or truncate it.
        objective_scale: Per-environment or scalar multiplier applied to returns.
        metadata: Scalar labels recorded with training metrics.
    """

    num_steps: int
    objective_scale: float | torch.Tensor = 1.0
    metadata: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.num_steps, bool) or int(self.num_steps) != self.num_steps:
            raise TypeError("num_steps must be a positive integer.")
        if self.num_steps <= 0:
            raise ValueError("num_steps must be a positive integer.")


def stratified_rollout_value(index: int, minimum: int, maximum: int) -> int:
    """Cycle uniformly through an integer range and rotate each cycle's order.

    Args:
        index: Zero-based rollout index.
        minimum: Inclusive minimum scheduled value.
        maximum: Inclusive maximum scheduled value.

    Returns:
        Scheduled integer for ``index``.

    Raises:
        ValueError: If the inclusive range is empty.
    """
    count = int(maximum) - int(minimum) + 1
    if count < 1:
        raise ValueError("minimum must be less than or equal to maximum.")
    cycle, position = divmod(int(index), count)
    return int(minimum) + ((position + cycle) % count)


@runtime_checkable
class LearningEnvProtocol(Protocol):
    """Structural interface for batched learning environments.

    ``num_envs`` is the leading dimension of actions and observations, including
    each tensor in a structured observation. The single spaces describe one row;
    rewards, termination flags and truncation flags have shape ``[num_envs]``.
    Tensors reside on ``device``.
    """

    num_envs: int
    device: torch.device
    single_observation_space: Space
    single_action_space: Space

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[DifferentiableObservation, dict[str, Any]]:
        """Reset all environments and return the initial observation."""
        ...

    def step(self, action: torch.Tensor) -> tuple[
        DifferentiableObservation,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, Any],
    ]:
        """Advance all environments by one step."""
        ...

    def close(self) -> None:
        """Release owned resources."""
        ...


@runtime_checkable
class DifferentiableEnvProtocol(LearningEnvProtocol, Protocol):
    """Batched env that preserves the autograd path through ``step``.

    ``detach_state`` is the truncated-backpropagation boundary: detach
    differentiable internal state and return the current observation without
    resetting or resampling the episode. Continuous collection requires same-step
    row reset, returning terminal reward/done with the next initial observation.
    A fixed-horizon model can instead return validity masks throughout one
    scheduled trajectory and require a full reset before the next trajectory.
    Environments can declare these semantics with ``differentiation_spec``.

    Value-bootstrapped algorithms also consume ``info["terminal_observation"]``:
    a full observation batch captured before auto-reset, with its autograd graph
    intact. It is required when a row truncates. Optional ``continuation`` gives
    a differentiable probability in [0, 1]; ``valid`` and ``next_valid`` are
    boolean data-availability masks at current and successor states. These
    per-environment tensors have shape ``[num_envs]`` and default to one.
    Rewards and transition metadata must retain their values until backward.
    """

    def detach_state(self) -> DifferentiableObservation:
        """Detach internal state and return its current detached observation."""
        ...


def _differentiation_spec(env: Any) -> DifferentiationSpec | None:
    """Resolve optional declarations without extending the structural protocol."""
    spec = getattr(env, "differentiation_spec", None)
    if spec is None:
        return None
    if isinstance(spec, Mapping):
        return DifferentiationSpec(**spec)
    if not isinstance(spec, DifferentiationSpec):
        raise TypeError(
            "differentiation_spec must be a DifferentiationSpec or mapping."
        )
    return spec


def _check_episode_evaluation(env: Any) -> None:
    spec = _differentiation_spec(env)
    if spec is not None and spec.lifecycle != "same_step":
        raise ValueError(
            f"Episode evaluation requires same_step reset, got {spec.lifecycle}. "
            "Use a separate physical evaluation environment or a horizon evaluator."
        )


@runtime_checkable
class DifferentiablePhysicsParamsProtocol(DifferentiableEnvProtocol, Protocol):
    """Differentiable env exposing bounded, gradient-bearing physics parameters.

    Enables gradient-based adversarial domain randomization (Grad-AdvDR) and
    online system identification without coupling trainers or controllers to
    simulator internals.
    """

    def physics_param_bounds(
        self,
    ) -> Mapping[str, tuple[torch.Tensor | float, torch.Tensor | float]]:
        """Return ``{param_name: (lower, upper)}`` physical bounds."""
        ...

    def default_physics_params(
        self,
        *,
        batched: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Return detached nominal parameter tensors on ``self.device``."""
        ...

    def set_physics_params(
        self,
        params: Mapping[str, torch.Tensor] | None,
    ) -> None:
        """Bind active parameter tensors for subsequent ``step`` calls.

        Passing leaf tensors with ``requires_grad=True`` allows backward passes
        to populate ``tensor.grad`` with ``d(loss)/d(phi)``. Passing ``None``
        restores nominal defaults.
        """
        ...


@runtime_checkable
class CheckpointedDifferentiableEnvProtocol(DifferentiableEnvProtocol, Protocol):
    """Differentiable env supporting state capture/restore for checkpointed BPTT.

    ``CheckpointedBPTTStrategy`` performs a no-grad forward sweep that retains
    only sparse block-boundary snapshots and replays each block in reverse
    order with autograd enabled, reducing peak graph/tape memory from
    ``O(horizon)`` to ``O(segment_length)``.
    """

    def capture_checkpoint_state(self) -> tuple[tuple[torch.Tensor, ...], Any]:
        """Return ``(state_tensors, metadata)`` for the current simulation step.

        During a gradient-enabled replay, ``state_tensors`` must remain attached
        to the active autograd graph so reverse-order block boundaries receive
        exact adjoint gradients.
        """
        ...

    def restore_checkpoint_state(
        self,
        state_tensors: tuple[torch.Tensor, ...],
        metadata: Any,
    ) -> DifferentiableObservation:
        """Restore ``state_tensors`` and ``metadata`` and return current observation.

        When ``state_tensors`` require grad, the returned observation and
        subsequent ``step`` outputs must stay connected to ``state_tensors``.
        """
        ...


@runtime_checkable
class ScheduledDifferentiableEnvProtocol(DifferentiableEnvProtocol, Protocol):
    """Differentiable env that schedules variable independent rollouts.

    The trainer calls :meth:`prepare_differentiable_rollout` immediately before
    resetting the environment. Implementations may select task difficulty for
    the next reset, such as an ordered-waypoint count, and must return the full
    horizon and objective scaling for that selection.
    """

    def prepare_differentiable_rollout(
        self,
        rollout_index: int,
    ) -> DifferentiableRolloutSpec:
        """Configure the next reset and return its complete-rollout contract.

        Args:
            rollout_index: Zero-based independent-rollout index.

        Returns:
            Full horizon, objective scaling, and optional metric metadata.
        """
        ...


# Compatibility names preserve protocol identity for existing rollout consumers.
LearningVecEnv = LearningEnvProtocol
DifferentiableVecEnv = DifferentiableEnvProtocol
ScheduledDifferentiableVecEnv = ScheduledDifferentiableEnvProtocol


def _is_nested_package_shadow(existing: Any, candidate: Any) -> bool:
    """Return True when ``candidate`` is an editable-install nested duplicate.

    Legacy editable installs can expose both a canonical ``embodichain.extensions.tasks``
    module and a nested ``embodichain.extensions.tasks.embodichain.extensions.tasks`` duplicate.
    Prefer the shorter canonical module path already registered.
    """
    existing_module = getattr(existing, "__module__", "") or ""
    candidate_module = getattr(candidate, "__module__", "") or ""
    if not existing_module or not candidate_module:
        return False
    nested_prefix = existing_module.partition(".")[0] + "." + existing_module
    return candidate_module == nested_prefix or candidate_module.startswith(
        nested_prefix + "."
    )


def register_learning_env(
    name: str,
    factory: LearningEnvFactory | None = None,
    *,
    override: bool = False,
) -> Callable[[LearningEnvFactory], LearningEnvFactory] | LearningEnvFactory:
    """Register a lightweight vector-environment factory.

    The function supports both ``@register_learning_env("Name")`` and direct
    ``register_learning_env("Name", Factory)`` use.
    """

    def decorator(env_factory: LearningEnvFactory) -> LearningEnvFactory:
        key = name.lower()
        if key in _LEARNING_ENV_REGISTRY:
            existing = _LEARNING_ENV_REGISTRY[key]
            if _is_nested_package_shadow(existing, env_factory):
                return env_factory
            if not override:
                raise ValueError(
                    f"Learning environment '{name}' is already registered."
                )
        _LEARNING_ENV_REGISTRY[key] = env_factory
        return env_factory

    if factory is None:
        return decorator
    return decorator(factory)


def get_registered_learning_env_names() -> list[str]:
    """Return registered lightweight environment names."""
    return sorted(_LEARNING_ENV_REGISTRY)


def build_learning_env(
    name: str,
    *,
    num_envs: int,
    device: torch.device | str,
    **cfg: Any,
) -> LearningEnvProtocol:
    """Build a registered lightweight vector environment."""
    key = name.lower()
    if key not in _LEARNING_ENV_REGISTRY:
        available = ", ".join(get_registered_learning_env_names()) or "<none>"
        raise ValueError(
            f"Learning environment '{name}' is not registered. Available: {available}"
        )
    return _LEARNING_ENV_REGISTRY[key](
        num_envs=num_envs,
        device=torch.device(device),
        **cfg,
    )
