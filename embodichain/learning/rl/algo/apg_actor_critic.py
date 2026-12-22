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
        super().__init__(cfg, policy)
        cfg.critic_optimizer = coerce_optimizer_cfg(cfg.critic_optimizer)
        self.critic_optimizer = build_optimizer(
            self._critic_parameters, cfg.critic_optimizer
        )
        self._critic_batches: list[_CriticBatch] = []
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
        normalizer = getattr(self.policy, "critic_obs_normalizer", None)
        inputs = observation if normalizer is None else normalizer(observation)
        return self._target_critic(inputs).squeeze(-1)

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
        """Apply the actor scheduler's current decay factor to the critic."""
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
            loss = (-objective - self.cfg.ent_coef * entropy) * accumulation_scale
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
        """Apply the actor update, then regress the critic on detached targets."""
        metrics = super().finish_update()
        if metrics["skipped_update"]:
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
            for parts in sequences:
                if len(parts) == 1:
                    part = parts[0]
                    next_values = self._bootstrap_value(part.successors)
                    part.successors = None  # type: ignore[assignment]
                    seq_rewards = part.rewards
                    seq_continuation = part.continuation
                    seq_done = part.done
                else:
                    value_chunks = []
                    for part in parts:
                        value_chunks.append(self._bootstrap_value(part.successors))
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
            del target_parts
        weight_parts = []
        active_input_parts = []
        for parts in sequences:
            for part in parts:
                flat_w = part.weights.flatten()
                weight_parts.append(flat_w)
                active_input_parts.append(part.inputs.flatten(0, 1)[flat_w > 0])
                part.inputs = None  # type: ignore[assignment]
                part.weights = None  # type: ignore[assignment]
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
        totals = inputs.new_zeros(3)
        updates = 0
        self.sync_critic_learning_rate()
        for _ in range(self.cfg.critic_epochs if inputs.shape[0] else 0):
            indices = torch.randperm(inputs.shape[0], device=inputs.device)
            for batch in indices.tensor_split(
                min(self.cfg.critic_minibatches, inputs.shape[0])
            ):
                predictions = self._value(inputs[batch])
                loss = (
                    (predictions - targets[batch]).square() * weights[batch]
                ).sum() / weights[batch].sum().clamp_min(1.0)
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
