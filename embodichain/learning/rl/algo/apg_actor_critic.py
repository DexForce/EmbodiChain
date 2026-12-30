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

from collections import deque
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, replace
import math
from statistics import median_low
import time
from typing import Any, Iterator

import torch
from tensordict import TensorDict

from embodichain.learning.optim.parameter_groups import validate_parameter_groups
from embodichain.learning.rl.bptt import (
    DifferentiableRolloutChunk,
    EpisodeBoundaryMode,
)
from embodichain.learning.rl.collector import DifferentiableRollout
from embodichain.learning.rl.gradients import BatchedGradientNormStats
from embodichain.learning.rl.utils import (
    OptimizerCfg,
    build_optimizer,
    coerce_optimizer_cfg,
)
from embodichain.utils import configclass
from embodichain.utils.cuda_graph import CUDAGraphCallable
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

    ``reward_gamma`` weights the actor's immediate rewards (including costs)
    by ``reward_gamma**t``. It defaults to ``gamma`` and can exceed one to
    emphasize later steps. Bootstrap values, entropy and critic targets
    always use ``gamma``. Set ``normalize_return=False`` to sum the actor's
    discounted terms without dividing by the collected horizon.
    Critic targets retain unscaled discounted reward units. Critic normalization
    statistics can be updated after actor backpropagation, before forming targets.
    Set ``value_upper_bound`` to a known upper bound on the discounted return
    to cap bootstraps and lambda targets. Critic regression uses raw predictions.
    A positive ``actor_spike_scale`` attenuates already clipped actor gradients
    when their original norm exceeds that multiple of the lower median of the
    previous ``actor_spike_window`` norms. Zero disables this transform.
    A positive ``critic_target_tau`` uses Polyak-averaged parameters for the
    critic's detached lambda targets. Zero uses the live network. Both paths
    use current observation statistics and the live critic for actor gradients.
    """

    critic_optimizer: OptimizerCfg = OptimizerCfg(learning_rate=2e-4)
    critic_epochs: int = 5
    critic_minibatches: int = 4
    critic_max_grad_norm: float = 1.0
    critic_target_tau: float = 0.0
    actor_grad_value_clip: float = 0.0
    actor_spike_scale: float = 0.0
    actor_spike_window: int = 200
    normalize_return: bool = True
    update_critic_normalization: bool = False
    value_upper_bound: float | None = None
    reward_gamma: float | None = None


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


@dataclass
class _ActorBackward:
    metrics: torch.Tensor
    gradients: tuple[torch.Tensor | None, ...]
    batch: _CriticBatch
    stats: BatchedGradientNormStats | None


class _CriticTarget(torch.nn.Module):
    """Substitute just the critic parameters while sharing live normalization."""

    def __init__(
        self, policy: torch.nn.Module, parameters: tuple[torch.nn.Parameter, ...]
    ) -> None:
        super().__init__()
        self.policy = policy
        names = {id(p): name for name, p in self.named_parameters()}
        self.weights = {names[id(p)]: p.detach().clone() for p in parameters}

    def forward(self, fields: TensorDict) -> TensorDict:
        return self.policy.get_value(fields)


class APGActorCritic(APG):
    """Optimize an actor through rewards and a frozen terminal-value function.

    Policies expose disjoint actor/critic ``optimization_parameter_groups()``
    and ``get_value(TensorDict)``. Each segment bootstraps its final successor;
    complete rollouts ignore rows after their first episode boundary. Critic
    fitting uses detached inputs, lambda targets and soft-survival weights.
    An optional differentiable ``info["actor_cost"]`` is subtracted only inside
    the actor horizon. A policy may return ``actor_value`` for its bootstrap
    and ``value_heads`` for independent fits to the same scalar value target.
    A policy exposing ``value_logits`` and a ``critic_criterion(logits, target)``
    can fit a distribution while retaining scalar bootstrapped values.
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
        if cfg.reward_gamma is not None and (
            type(cfg.reward_gamma) not in (int, float)
            or not 0 <= cfg.reward_gamma < math.inf
        ):
            raise ValueError("reward_gamma must be finite and nonnegative or None.")
        if cfg.critic_epochs < 1 or cfg.critic_minibatches < 1:
            raise ValueError("Critic epochs and minibatches must be positive.")
        if cfg.critic_max_grad_norm <= 0 or cfg.actor_grad_value_clip < 0:
            raise ValueError("Invalid actor or critic gradient clipping limit.")
        if (
            type(cfg.critic_target_tau) not in (float, int)
            or not 0 <= cfg.critic_target_tau <= 1
        ):
            raise ValueError("critic_target_tau must lie in [0, 1].")
        if (
            type(cfg.actor_spike_scale) not in (int, float)
            or not 0 <= cfg.actor_spike_scale < math.inf
            or type(cfg.actor_spike_window) is not int
            or cfg.actor_spike_window < 1
        ):
            raise ValueError(
                "Expected finite nonnegative actor_spike_scale and positive integer actor_spike_window."
            )
        self._actor_norms = (
            deque(maxlen=cfg.actor_spike_window) if cfg.actor_spike_scale else None
        )
        if cfg.value_upper_bound is not None and (
            type(cfg.value_upper_bound) not in (int, float)
            or not math.isfinite(cfg.value_upper_bound)
        ):
            raise ValueError("value_upper_bound must be finite or None.")
        if cfg.update_critic_normalization and not callable(
            getattr(policy, "update_critic_normalization", None)
        ):
            raise TypeError("Policy must expose update_critic_normalization().")
        super().__init__(cfg, policy)
        cfg.critic_optimizer = coerce_optimizer_cfg(cfg.critic_optimizer)
        self.critic_optimizer = build_optimizer(
            self._critic_parameters, cfg.critic_optimizer
        )
        self._target = (
            _CriticTarget(policy, self._critic_parameters)
            if cfg.critic_target_tau
            else None
        )
        self._critic_batches: list[_CriticBatch] = []
        self._target_graph: CUDAGraphCallable | None = None
        self._target_shape: torch.Size | None = None
        self._critic_graph: CUDAGraphCallable | None = None
        self.critic_graph_status = "not_run"

    def __getstate__(self) -> dict[str, Any]:
        return {**vars(self), "_target_graph": None, "_critic_graph": None}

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

    def _value(self, observation: torch.Tensor, field: str = "value") -> torch.Tensor:
        fields = TensorDict(
            {"obs": observation, "critic_obs": observation},
            batch_size=observation.shape[:-1],
        )
        if field == "value" and self._target is not None:
            result = torch.func.functional_call(
                self._target, self._target.weights, (fields,)
            )
        else:
            result = self.policy.get_value(fields)
        if field == "value_logits":
            return result[field]
        value = result.get(field, result["value"])
        # Raw regression predictions must retain a gradient above the bound.
        if field in ("value", "actor_value") and self.cfg.value_upper_bound is not None:
            return value.clamp_max(self.cfg.value_upper_bound)
        return value

    @torch.no_grad()
    def sync_critic_target(self) -> None:
        """Refresh a Polyak target after external initialization of critic weights."""
        if self._target is not None:
            torch._foreach_copy_(
                list(self._target.weights.values()), self._critic_parameters
            )

    def begin_update(self) -> None:
        super().begin_update()
        self.critic_optimizer.zero_grad(set_to_none=True)
        self._critic_batches = []
        self._graph_update = False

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
        self._accumulate_chunk(chunk, fixed_horizon=False)

    def fixed_backward(self, rollout: DifferentiableRollout) -> _ActorBackward:
        """Compute one fixed-horizon tensor payload without advancing host counters."""
        result = self._accumulate_chunk(
            DifferentiableRolloutChunk(
                rollout, episode_boundary=EpisodeBoundaryMode.STOP
            ),
            fixed_horizon=True,
        )
        assert result is not None
        return result

    def _accumulate_chunk(
        self, chunk: DifferentiableRolloutChunk, *, fixed_horizon: bool
    ) -> _ActorBackward | None:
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
        reward_gamma = self.cfg.reward_gamma
        if reward_gamma == self.cfg.gamma:
            reward_gamma = None
        if reward_gamma is not None and chunk.initial_discount is not None:
            raise ValueError(
                "An independent reward_gamma requires a fresh window without "
                "initial_discount. Checkpointed BPTT only carries the gamma prefix."
            )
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
        if (
            not fixed_horizon
            and missing_terminal
            and bool(torch.stack(missing_terminal).any())
        ):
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
        if fixed_horizon:
            # The graph contract guarantees no auto-reset and unit scale.
            scale = 1.0
        else:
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
            # For a complete graph there are no resets. Use only the final
            # value, avoiding a full-horizon zero scatter for every time step
            # during backward. Preserve any in-window resets for streaming.
            if chunk.bootstrap_terminal and (
                fixed_horizon or not bool(done[:-1].any())
            ):
                terminal = self._value(successors[-1], "actor_value")
                values = None
            else:
                bootstrap = done.clone()
                if chunk.bootstrap_terminal:
                    bootstrap[-1] = True
                values = torch.zeros_like(rewards)
                if chunk.bootstrap_terminal or bool(bootstrap.any()):
                    values = values.masked_scatter(
                        bootstrap,
                        self._value(torch.stack(successors)[bootstrap], "actor_value"),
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
            # Complete windows share a clock across rows. Only streaming
            # segments need a per-row reward discount that restarts on done.
            reward_discount = ones
            critic_weights = []
            reward_steps = rewards.unbind()
            continuation_steps = continuation.unbind()
            for index, step in enumerate(transitions):
                weight = weight * valid[index]
                critic_weights.append(weight.detach())
                reward = reward_steps[index]
                cost = step.info.get("actor_cost")
                if cost is not None:
                    if cost.shape != reward.shape:
                        raise ValueError("Actor cost and reward shapes must match.")
                    reward = reward - cost * next_valid[index]
                if reward_gamma is None:
                    factor = discount
                elif stop_on_done:
                    factor = reward_gamma**index
                else:
                    factor = reward_discount
                    reward_discount = torch.where(
                        step.done, ones, reward_discount * reward_gamma
                    )
                returns = returns + factor * weight * reward
                if "entropy" in step.policy_output.keys():
                    entropy = (
                        entropy + discount * weight * step.policy_output["entropy"]
                    )
                last = index + 1 == rollout.num_steps
                if values is None:
                    if last:
                        returns = (
                            returns
                            + discount
                            * self.cfg.gamma
                            * weight
                            * continuation_steps[index]
                            * terminal
                        )
                else:
                    boundary = (
                        torch.ones_like(step.done)
                        if last and chunk.bootstrap_terminal
                        else step.done
                    )
                    returns = (
                        returns
                        + discount
                        * self.cfg.gamma
                        * weight
                        * continuation_steps[index]
                        * boundary
                        * values[index]
                    )
                weight = weight * continuation_steps[index]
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
            batch = _CriticBatch(
                inputs.detach(),
                critic_successors,
                rewards.detach(),
                continuation.detach(),
                done,
                torch.stack(critic_weights),
                sequence_id=chunk.critic_sequence_id,
                chunk_index=chunk.critic_chunk_index,
            )
            if rollout.action_gradient_stats is not None:
                rollout.action_gradient_stats.row_loss_scale = float(
                    accumulation_scale
                ) / float(returns.numel() * divisor)
            if fixed_horizon:
                # begin_update cleared .grad to None. Capture both autograd
                # writes and the row-wise action-adjoint hooks. Validate the
                # no-reset contract at the first host boundary on every replay.
                backward_loss.backward()
                gradients = tuple(p.grad for p in self._actor_parameters)
                finite = torch.stack(
                    [torch.isfinite(backward_loss.detach())]
                    + [torch.isfinite(g).all() for g in gradients if g is not None]
                ).all()
                metrics = torch.stack(
                    (
                        backward_loss.detach(),
                        logged_objective.detach(),
                        logged_entropy.detach(),
                        logged_loss.detach(),
                        finite,
                        done.any(),
                    )
                )
                return _ActorBackward(
                    metrics, gradients, batch, rollout.action_gradient_stats
                )
            self._critic_batches.append(batch)
            self._accumulate_loss(
                rollout,
                loss=backward_loss,
                objective=logged_objective,
                entropy=logged_entropy,
                logged_loss=logged_loss,
                boundary_adjoints=boundary_adjoints,
            )
            return None

    def accept_fixed_backward(self, result: _ActorBackward, steps: int) -> None:
        """Publish the completed backward pass exactly once before the optimizer step."""
        # Python side effects do not replay. Rebind the static gradients and
        # publish only this iteration's counters before normal optimizer checks.
        (
            loss,
            self._objective_total,
            self._entropy_total,
            self._loss_total,
            finite,
            done,
        ) = result.metrics.tolist()
        if done:
            raise ValueError(
                "Fixed-horizon CUDA Graph rollouts cannot emit episode ends."
            )
        self._num_accumulated_steps = steps
        if result.stats is not None:
            self._action_gradient_stats.append(result.stats)
        if not math.isfinite(loss) or not finite:
            if not self.cfg.skip_nonfinite_updates:
                detail = "loss" if not math.isfinite(loss) else "policy gradient"
                raise FloatingPointError(f"APG produced a non-finite {detail}.")
            self._update_valid = False
            self.optimizer.zero_grad(set_to_none=True)
            return
        for p, grad in zip(self._actor_parameters, result.gradients, strict=True):
            p.grad = grad
        # finish_update releases each field as it goes. Keep the captured
        # object's tensor bindings intact for the next replay.
        self._critic_batches.append(replace(result.batch))
        self._graph_update = True

    def finish_update(self) -> dict[str, float]:
        """Apply the actor update, then regress the critic on detached targets."""
        metrics = super().finish_update()
        self.critic_graph_status = "eager"
        if metrics["skipped_update"]:
            self.critic_graph_status = "not_run"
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
                    compute = self._single_targets
                    if self._graph_update:
                        if (
                            self._target_graph is None
                            or self._target_shape != part.successors.shape
                        ):
                            self._target_shape = part.successors.shape
                            self._critic_graph = None
                            self._target_graph = CUDAGraphCallable(
                                compute,
                                device=self.device,
                                use_capture_guards=False,
                                isolated_workspace=True,
                            )
                        compute = self._target_graph
                    target_parts.append(
                        compute(
                            part.successors, part.rewards, part.continuation, part.done
                        )
                    )
                    part.successors = None  # type: ignore[assignment]
                else:
                    value_chunks = []
                    for part in parts:
                        value_chunks.append(self._value(part.successors))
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
            if self.cfg.value_upper_bound is not None:
                targets.clamp_max_(self.cfg.value_upper_bound)
        # The complete path can gather the shuffled rows directly. Discard
        # inactive rows per chunk before concatenating longer trajectories.
        if len(sequences) == 1 and len(sequences[0]) == 1:
            inputs = sequences[0][0].inputs.flatten(0, 1)
            weights = sequences[0][0].weights.flatten()
            active = (weights > 0).nonzero().flatten()
        else:
            weight_parts, active_input_parts = [], []
            for parts in sequences:
                for part in parts:
                    flat_w = part.weights.flatten()
                    weight_parts.append(flat_w)
                    active_input_parts.append(part.inputs.flatten(0, 1)[flat_w > 0])
                    part.inputs = None  # type: ignore[assignment]
                    part.weights = None  # type: ignore[assignment]
            weights = torch.cat(weight_parts, dim=0)
            inputs = torch.cat(active_input_parts, dim=0)
            del weight_parts, active_input_parts
            active = None
        del sequences
        # Empty-weight rows must not create Adam steps: momentum can update
        # parameters even when the current minibatch gradient is zero.
        target_mean, weight_mean = targets.mean(), weights.mean()
        if active is None:
            rows = (weights > 0).nonzero().flatten()
            targets, weights = targets[rows], weights[rows]
            count = inputs.shape[0]
        else:
            count = active.numel()
        totals = inputs.new_zeros(3)
        updates = 0
        graph = None
        if (
            self._graph_update
            and count
            and getattr(self.policy, "critic_is_rowwise", False)
        ):
            # Clip tails change the number of active rows every rollout. A
            # row-independent critic permits padding *after* selection and
            # shuffle. Normalization, splits and the Adam step count still
            # depend exclusively on real samples.
            capacity = math.ceil(weights.numel() / self.cfg.critic_minibatches)
            if self._critic_graph is None:
                self._critic_graph = CUDAGraphCallable(
                    self._critic_backward,
                    device=self.device,
                    use_capture_guards=False,
                    isolated_workspace=True,
                )
            graph = self._critic_graph
        splits = min(self.cfg.critic_minibatches, count)
        for _ in range(self.cfg.critic_epochs if count else 0):
            indices = torch.randperm(count, device=inputs.device)
            if active is not None:
                indices = active[indices]
            for batch in indices.tensor_split(splits):
                self.critic_optimizer.zero_grad(set_to_none=True)
                x, y, w = inputs[batch], targets[batch], weights[batch]
                if graph is not None and (extra := capacity - batch.numel()):
                    x = torch.nn.functional.pad(x, (0, 0, 0, extra))
                    y = torch.nn.functional.pad(y, (0, extra))
                    w = torch.nn.functional.pad(w, (0, extra))
                loss, norm, finite, grads = (graph or self._critic_backward)(x, y, w)
                if graph is not None and graph.is_captured:
                    for p, grad in zip(self._critic_parameters, grads, strict=True):
                        p.grad = grad
                if bool(finite):
                    self.critic_optimizer.step()
                    if self._target is not None:
                        # The captured target graph retains these exact buffers.
                        with torch.no_grad():
                            torch._foreach_lerp_(
                                list(self._target.weights.values()),
                                self._critic_parameters,
                                self.cfg.critic_target_tau,
                            )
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
        if self._graph_update:
            if not self._target_graph.is_captured:
                self.critic_graph_status = "eager (warming up)"
            elif graph is not None and graph.is_captured:
                self.critic_graph_status = "cuda_graph"
            else:
                self.critic_graph_status = "cuda_graph (targets only)"
        total_loss, total_norm, skipped, target_mean, weight_mean = torch.stack(
            (*totals, target_mean, weight_mean)
        ).tolist()
        metrics.update(
            critic_loss=total_loss / max(updates, 1),
            critic_grad_norm=total_norm / max(updates, 1),
            critic_updates=float(updates),
            critic_skipped_updates=skipped,
            critic_target_mean=target_mean,
            critic_weight_mean=weight_mean,
        )
        metrics["critic_seconds"] = time.perf_counter() - critic_started
        return metrics

    def _single_targets(
        self,
        successors: torch.Tensor,
        rewards: torch.Tensor,
        continuation: torch.Tensor,
        done: torch.Tensor,
    ) -> torch.Tensor:
        return differentiable_lambda_returns(
            rewards,
            self._value(successors),
            continuation,
            done,
            gamma=self.cfg.gamma,
            gae_lambda=self.cfg.gae_lambda,
        ).flatten()

    def _critic_backward(
        self, inputs: torch.Tensor, target: torch.Tensor, weights: torch.Tensor
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor | None, ...]
    ]:
        criterion = getattr(self.policy, "critic_criterion", None)
        if criterion is not None:
            error = criterion(self._value(inputs, "value_logits"), target)
        else:
            predictions = self._value(inputs, "value_heads")
            if predictions.ndim == target.ndim + 1:
                error = (predictions - target.unsqueeze(-1)).square().sum(-1)
            else:
                error = (predictions - target).square()
        loss = (error * weights).sum() / weights.sum().clamp_min(1.0)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self._critic_parameters, self.cfg.critic_max_grad_norm
        )
        finite = torch.isfinite(loss) & torch.isfinite(norm)
        return (
            loss.detach(),
            norm.detach(),
            finite,
            tuple(p.grad for p in self._critic_parameters),
        )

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

    def _after_gradient_clip(self, grad_norm: float | None) -> None:
        history = self._actor_norms
        if grad_norm is None:
            # Keep a rejected step in the time window without storing NaNs.
            # Before the first finite sample the window remains empty.
            if history:
                history.append(median_low(history))
            return
        if self.cfg.actor_grad_value_clip > 0:
            torch.nn.utils.clip_grad_value_(
                self._actor_parameters, self.cfg.actor_grad_value_clip
            )
        if history is not None:
            # The finite check already read the norm. Reusing that scalar
            # avoids another device sync and keeps the history out of captures.
            if len(history) == history.maxlen:
                bound = self.cfg.actor_spike_scale * median_low(history)
                if grad_norm > bound:
                    torch._foreach_mul_(
                        [p.grad for p in self._actor_parameters if p.grad is not None],
                        bound / max(grad_norm, 1e-12),
                    )
            history.append(grad_norm)

    def cancel_update(self) -> None:
        super().cancel_update()
        self.critic_optimizer.zero_grad(set_to_none=True)
        self._critic_batches = []

    def state_dict(self) -> dict[str, Any]:
        """Include both optimizers, target critic and enabled gradient history."""
        state = super().state_dict()
        state["critic_optimizer"] = self.critic_optimizer.state_dict()
        if self._target is not None:
            state["critic_target"] = dict(
                tau=self.cfg.critic_target_tau, weights=self._target.weights.copy()
            )
        if self._actor_norms is not None:
            state["actor_spikes"] = {
                "scale": self.cfg.actor_spike_scale,
                "window": self._actor_norms.maxlen,
                "norms": list(self._actor_norms),
            }
        return state

    def validate_state_dict(
        self, state: dict[str, Any], *, resume_scheduler: str = "restore"
    ) -> None:
        """Validate both optimizer layouts before restoring live state."""
        super().validate_state_dict(state, resume_scheduler=resume_scheduler)
        if ("critic_target" in state) != (self._target is not None):
            raise ValueError("Incompatible critic target configuration.")
        if self._target is not None:
            target = state["critic_target"]
            if (
                not isinstance(target, dict)
                or target.get("tau") != self.cfg.critic_target_tau
                or not isinstance(target.get("weights"), dict)
                or target["weights"].keys() != self._target.weights.keys()
                or any(
                    not isinstance(v, torch.Tensor)
                    or v.shape != self._target.weights[name].shape
                    or v.dtype != self._target.weights[name].dtype
                    or not torch.isfinite(v).all()
                    for name, v in target["weights"].items()
                )
            ):
                raise ValueError("Incompatible critic target state.")
        if ("actor_spikes" in state) != (self._actor_norms is not None):
            raise ValueError("Incompatible actor spike configuration.")
        if self._actor_norms is not None:
            spikes = state["actor_spikes"]
            if (
                not isinstance(spikes, dict)
                or spikes.get("scale") != self.cfg.actor_spike_scale
                or spikes.get("window") != self._actor_norms.maxlen
                or not isinstance(spikes.get("norms"), list)
                or len(spikes["norms"]) > self._actor_norms.maxlen
                or any(
                    type(n) is not float or not 0 <= n < math.inf
                    for n in spikes["norms"]
                )
            ):
                raise ValueError("Incompatible actor spike history.")
        if "critic_optimizer" not in state:
            raise ValueError("Checkpoint is missing critic_optimizer")
        validate_parameter_groups(self.critic_optimizer, state["critic_optimizer"])

    def _load_state_dict(self, state: dict[str, Any], *, resume_scheduler: str) -> None:
        super()._load_state_dict(state, resume_scheduler=resume_scheduler)
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        if self._target is not None:
            for name, weight in self._target.weights.items():
                weight.copy_(state["critic_target"]["weights"][name])
        if self._actor_norms is not None:
            self._actor_norms.clear()
            self._actor_norms.extend(state["actor_spikes"]["norms"])
        self._target_graph = None
        self._critic_graph = None
        self.critic_graph_status = "not_run"
