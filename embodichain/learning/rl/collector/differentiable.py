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

"""Graph-preserving rollout collection for differentiable environments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from tensordict import TensorDict

from embodichain.learning.rl.env import (
    DifferentiableObservation,
    DifferentiableEnvProtocol,
)
from embodichain.learning.rl.gradients import (
    BatchedGradientNormStats,
    clip_batched_gradient_norm,
)
from embodichain.learning.rl.policies import Policy
from embodichain.learning.rl.normalization import RunningObservationNormalizer
from embodichain.learning.rl.utils import flatten_observation_groups

__all__ = [
    "DifferentiableCollector",
    "DifferentiableRollout",
    "DifferentiableTransition",
]


@dataclass(frozen=True)
class DifferentiableTransition:
    """One graph-preserving environment transition.

    ``terminal_critic_observation`` is the full successor batch before auto-reset.
    ``next_critic_observation`` corresponds to the returned environment observation.
    ``continuation`` is a differentiable probability; hard termination is
    applied separately. ``valid`` and ``next_valid`` mark available task data
    at the current and successor states. Missing masks default to one.
    """

    observation: torch.Tensor
    policy_output: TensorDict
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    next_observation: torch.Tensor
    info: dict[str, Any]
    critic_observation: torch.Tensor | None = None
    next_critic_observation: torch.Tensor | None = None
    terminal_critic_observation: torch.Tensor | None = None
    continuation: torch.Tensor | None = None
    valid: torch.Tensor | None = None
    next_valid: torch.Tensor | None = None

    @property
    def action(self) -> torch.Tensor:
        """Return the differentiable policy action."""
        return self.policy_output["action"]

    @property
    def done(self) -> torch.Tensor:
        """Return the combined termination mask."""
        return self.terminated | self.truncated


@dataclass(frozen=True)
class DifferentiableRollout:
    """An immutable sequence of graph-preserving transitions."""

    initial_observation: torch.Tensor
    transitions: tuple[DifferentiableTransition, ...]
    action_gradient_stats: BatchedGradientNormStats | None = None

    @property
    def num_steps(self) -> int:
        """Return the number of collected transitions."""
        return len(self.transitions)

    @property
    def final_observation(self) -> torch.Tensor:
        """Return the observation after the final transition."""
        if not self.transitions:
            return self.initial_observation
        return self.transitions[-1].next_observation

    @property
    def rewards(self) -> torch.Tensor:
        """Stack rewards as ``[time, num_envs]`` without detaching them."""
        if not self.transitions:
            return self.initial_observation.new_empty(
                (0, self.initial_observation.shape[0])
            )
        return torch.stack([transition.reward for transition in self.transitions])

    @property
    def observations(self) -> torch.Tensor:
        """Stack the raw policy observations.

        Returns:
            Tensor shaped ``[time, num_envs, features]``.
        """
        if not self.transitions:
            return self.initial_observation.new_empty(
                (0,) + tuple(self.initial_observation.shape)
            )
        return torch.stack([transition.observation for transition in self.transitions])

    @property
    def alive_mask(self) -> torch.Tensor:
        """Return rows active before each step, stopping after the first done.

        Returns:
            Boolean tensor shaped ``[time, num_envs]``.
        """
        if not self.transitions:
            return torch.empty(
                (0, self.initial_observation.shape[0]),
                dtype=torch.bool,
                device=self.initial_observation.device,
            )
        alive = torch.ones_like(self.transitions[0].done, dtype=torch.bool)
        masks = []
        for transition in self.transitions:
            masks.append(
                alive if transition.valid is None else alive & transition.valid
            )
            alive = alive & ~transition.done
        return torch.stack(masks)


class DifferentiableCollector:
    """Collect graph-preserving rollouts without a preallocated buffer.

    When ``action_adjoint_max_norm > 0``, installs per-step action backward
    hooks backed by a shared :class:`BatchedGradientNormStats` whose
    ``row_loss_scale`` is set by the algorithm before ``backward()`` so the
    threshold and reported norms stay in unscaled per-environment return units.
    """

    def __init__(
        self,
        env: DifferentiableEnvProtocol,
        policy: Policy,
        device: torch.device,
        *,
        observation_normalizer: RunningObservationNormalizer | None = None,
        clip_actions_to_space: bool = False,
        action_adjoint_max_norm: float = 0.0,
    ) -> None:
        if action_adjoint_max_norm < 0.0:
            raise ValueError("action_adjoint_max_norm cannot be negative.")
        self.env = env
        self.policy = policy
        self.device = device
        self.observation_normalizer = observation_normalizer
        self.clip_actions_to_space = bool(clip_actions_to_space)
        self.action_adjoint_max_norm = float(action_adjoint_max_norm)
        self._observation: DifferentiableObservation | None = None
        self._action_lower: torch.Tensor | None = None
        self._action_upper: torch.Tensor | None = None
        if self.clip_actions_to_space:
            action_space = self.env.single_action_space
            if not hasattr(action_space, "low") or not hasattr(action_space, "high"):
                raise TypeError(
                    "clip_actions_to_space requires an action space with low/high bounds."
                )
            self._action_lower = torch.as_tensor(
                action_space.low,
                device=self.device,
                dtype=torch.float32,
            )
            self._action_upper = torch.as_tensor(
                action_space.high,
                device=self.device,
                dtype=torch.float32,
            )

    def reset(
        self, *, seed: int | None = None
    ) -> tuple[DifferentiableObservation, dict[str, Any]]:
        """Reset the environment and collector state."""
        self._observation, info = self.env.reset(seed=seed)
        return self._observation, info

    def collect(
        self,
        num_steps: int,
        *,
        deterministic: bool = False,
        on_step_callback: Callable[[DifferentiableTransition], None] | None = None,
        stop_condition: Callable[[DifferentiableTransition], bool] | None = None,
    ) -> DifferentiableRollout:
        """Collect a graph-preserving rollout segment.

        Args:
            num_steps: Number of differentiable environment steps.
            deterministic: Whether to use deterministic policy actions.
            on_step_callback: Optional callback invoked with each transition.

        Returns:
            An immutable differentiable rollout.

        Raises:
            ValueError: If ``num_steps`` is not positive.
        """
        if num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}.")
        if self._observation is None:
            self.reset()

        initial_observation = self._flatten_observation(self._observation).clone()
        transitions: list[DifferentiableTransition] = []
        gradient_stats = (
            BatchedGradientNormStats(self.device)
            if self.action_adjoint_max_norm > 0.0
            else None
        )
        sample_action = getattr(
            self.policy,
            "_collect_differentiable_action",
            self.policy.get_differentiable_action,
        )

        def act(
            policy_observation: torch.Tensor,
            critic_observation: torch.Tensor | None = None,
        ) -> TensorDict:
            policy_input = TensorDict(
                {"obs": policy_observation},
                batch_size=[self.env.num_envs],
                device=self.device,
            )
            if critic_observation is not None:
                policy_input["critic_obs"] = critic_observation
            policy_output = sample_action(
                policy_input,
                deterministic=deterministic,
            )
            action = policy_output["action"]
            if self.clip_actions_to_space:
                assert self._action_lower is not None
                assert self._action_upper is not None
                action = torch.maximum(
                    torch.minimum(action, self._action_upper),
                    self._action_lower,
                )
                policy_output["action"] = action
            if gradient_stats is not None and action.requires_grad:
                action.register_hook(
                    lambda gradient, stats=gradient_stats: clip_batched_gradient_norm(
                        gradient,
                        self.action_adjoint_max_norm,
                        stats,
                    )
                )
            return policy_output

        # Some fixed-horizon models can advance from actor observations alone
        # and score the entire trajectory at once. Only opt in when no consumer
        # needs a completed transition between actions.
        actor_steps = getattr(self.env, "_actor_steps", None)
        separate = getattr(self.policy, "uses_separate_critic_obs", False)
        batched = None
        if (
            actor_steps is not None
            and getattr(self.policy, "_defer_critic_observation", False)
            and separate
            and self.observation_normalizer is None
            and on_step_callback is None
            and stop_condition is None
        ):
            # Action-adjoint hooks must stay visible to eager autograd.
            batched = iter(
                actor_steps(num_steps, act, allow_fusion=gradient_stats is None)
            )

        for _ in range(num_steps):
            observation = self._flatten_observation(self._observation).clone()
            policy_observation = (
                self.observation_normalizer.normalize(observation)
                if self.observation_normalizer is not None
                else observation
            )
            critic_observation = (
                self._critic_observation(self._observation)
                if separate
                else policy_observation
            ).clone()
            if batched is None:
                policy_output = act(policy_observation, critic_observation)
                result = self.env.step(policy_output["action"])
            else:
                policy_output, result = next(batched)
                policy_output["critic_obs"] = critic_observation
            next_observation, reward, terminated, truncated, info = result
            if info.get("requires_reset_after_backward", False):
                raise RuntimeError(
                    "Deferred reset cannot be collected. Finish backward and reset manually."
                )
            if "terminal_observation" in info and "terminal_env_ids" in info:
                raise ValueError(
                    "Differentiable collection requires full-batch terminal_observation, without terminal_env_ids."
                )
            next_critic_observation = self._critic_observation(next_observation).clone()
            terminal_critic_observation = (
                self._critic_observation(info["terminal_observation"]).clone()
                if "terminal_observation" in info
                else None
            )
            if (
                terminal_critic_observation is not None
                and terminal_critic_observation.shape != next_critic_observation.shape
            ):
                raise ValueError(
                    "terminal_observation must cover every environment with the critic observation layout."
                )
            transition = DifferentiableTransition(
                observation=observation,
                policy_output=policy_output,
                reward=reward.to(self.device),
                terminated=terminated.to(self.device),
                truncated=truncated.to(self.device),
                next_observation=self._flatten_observation(next_observation).clone(),
                info=info,
                critic_observation=critic_observation,
                next_critic_observation=next_critic_observation,
                terminal_critic_observation=terminal_critic_observation,
                continuation=info.get("continuation"),
                valid=info.get("valid"),
                next_valid=info.get("next_valid"),
            )
            transitions.append(transition)
            self._observation = next_observation

            if on_step_callback is not None:
                on_step_callback(transition)
            if stop_condition is not None and stop_condition(transition):
                break

        return DifferentiableRollout(
            initial_observation=initial_observation,
            transitions=tuple(transitions),
            action_gradient_stats=gradient_stats,
        )

    def detach_state(self) -> torch.Tensor:
        """Start a new truncated-backpropagation segment."""
        self._observation = self.env.detach_state()
        return self._flatten_observation(self._observation)

    def set_observation(self, observation: DifferentiableObservation) -> None:
        """Replace the collector's cached current observation (e.g. after replay restore)."""
        self._observation = observation

    def _flatten_observation(
        self, observation: DifferentiableObservation | None
    ) -> torch.Tensor:
        if observation is None:
            raise RuntimeError("The differentiable collector has no observation.")
        if isinstance(observation, torch.Tensor):
            return observation.to(self.device)
        return flatten_observation_groups(
            observation.to(self.device), getattr(self.policy, "actor_obs_groups", None)
        )

    def _critic_observation(
        self, observation: DifferentiableObservation
    ) -> torch.Tensor:
        if getattr(self.policy, "uses_separate_critic_obs", False):
            if isinstance(observation, torch.Tensor):
                return observation.to(self.device)
            return flatten_observation_groups(
                observation.to(self.device),
                getattr(self.policy, "critic_obs_groups", None),
            )
        actor_observation = self._flatten_observation(observation)
        return (
            self.observation_normalizer.normalize(actor_observation)
            if self.observation_normalizer is not None
            else actor_observation
        )
