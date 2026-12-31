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

from __future__ import annotations

import math

import torch
from tensordict import TensorDict

from embodichain.learning.rl.buffer import transition_view
from embodichain.learning.rl.policies.policy import _TrainingInputSpec

__all__ = ["compute_gae"]


def _clipped_surrogate_per_sample(
    logratio: torch.Tensor, advantages: torch.Tensor, clip_coefficient: float
) -> torch.Tensor:
    """Compute per-sample negative clipped PPO surrogate objective.

    Args:
        logratio: Per-sample log probability difference ``log pi_new - log pi_old``.
        advantages: Per-sample advantage estimates.
        clip_coefficient: PPO ratio clipping width around one.

    Returns:
        Per-sample negative surrogate tensor matching ``logratio`` shape.
    """
    if clip_coefficient < 0:
        ratio = logratio.exp()
        return -torch.minimum(
            ratio * advantages,
            ratio.clamp(1 - clip_coefficient, 1 + clip_coefficient) * advantages,
        )
    lower = math.log1p(-clip_coefficient) if clip_coefficient < 1 else -math.inf
    bounded_log_ratio = torch.where(
        advantages >= 0,
        logratio.clamp_max(math.log1p(clip_coefficient)),
        logratio.clamp_min(lower),
    )
    return -(bounded_log_ratio.exp() * advantages)


def _diagonal_gaussian_kl(
    old_mean: torch.Tensor,
    old_std: torch.Tensor,
    new_mean: torch.Tensor,
    new_std: torch.Tensor,
) -> torch.Tensor:
    """Compute exact mean diagonal-Gaussian KL divergence ``KL(old || new)``."""
    old_s = old_std.clamp_min(1e-8)
    new_s = new_std.clamp_min(1e-8)
    return torch.sum(
        torch.log(new_s / old_s)
        + (old_s.square() + (old_mean - new_mean).square()) / (2.0 * new_s.square())
        - 0.5,
        dim=-1,
    ).mean()


def _adapt_kl_learning_rate(
    learning_rate: float,
    mean_kl: float,
    desired_kl: float,
    *,
    min_lr: float,
    max_lr: float,
) -> float:
    """Adjust learning rate multiplicatively against a target KL threshold."""
    if mean_kl > desired_kl * 2.0:
        return max(min_lr, learning_rate / 1.5)
    if 0.0 < mean_kl < desired_kl * 0.5:
        return min(max_lr, learning_rate * 1.5)
    return learning_rate


def _action_bound_penalty(action_mean: torch.Tensor) -> torch.Tensor:
    """Compute per-sample squared excess of action means outside ``[-1, 1]``."""
    over = (action_mean - 1.0).clamp_min(0.0).square()
    under = (-1.0 - action_mean).clamp_min(0.0).square()
    return (over + under).sum(dim=-1)


def _resolve_training_input_spec(policy: torch.nn.Module) -> _TrainingInputSpec:
    """Read the policy's optional contract once for the current learner update."""
    policy_module = getattr(policy, "module", policy)
    get_spec = getattr(policy_module, "_training_input_spec", None)
    spec = _TrainingInputSpec() if get_spec is None else get_spec()
    if not isinstance(spec, _TrainingInputSpec):
        raise TypeError("_training_input_spec() must return _TrainingInputSpec.")
    return spec


def _training_transition_view(
    rollout: TensorDict,
    input_spec: _TrainingInputSpec,
    fields: tuple[str, ...],
    *,
    allow_zero_copy: bool = False,
) -> TensorDict:
    """Flatten declared policy/algorithm fields, preserving undeclared payloads.

    Removing the bootstrap slot makes environment-major storage noncontiguous;
    flattening therefore copies each field. Select before that copy and before
    subsequent minibatch gathers. Policies without a field declaration retain
    the complete historical payload, including derived transition fields.
    """
    if input_spec.fields is None:
        return transition_view(rollout, flatten=True)
    names = {*input_spec.fields, *fields}
    if "next_value" in names:
        # The transition API owns this derived field, including precedence over
        # any same-named rollout extra. Select before flattening its views.
        transitions = transition_view(rollout)
        return transitions.select(
            *(name for name in transitions.keys() if name in names)
        ).reshape(-1)
    # Keep source order for deterministic field traversal and retain missing-key
    # checks at their existing consumers.
    present = tuple(name for name in rollout.keys() if name in names)
    if (
        allow_zero_copy
        and not input_spec.mutates_inputs
        and input_spec.normalization_fields is not None
        and present
    ):
        first_tm = rollout[present[0]][:, :-1].transpose(0, 1)
        if first_tm.is_contiguous():
            total = first_tm.shape[0] * first_tm.shape[1]
            zero_copy_fields = {}
            all_tm = True
            for name in present:
                tm = rollout[name][:, :-1].transpose(0, 1)
                if not tm.is_contiguous():
                    all_tm = False
                    break
                zero_copy_fields[name] = tm.view(total, *tm.shape[2:])
            if all_tm:
                return TensorDict(
                    zero_copy_fields,
                    batch_size=[total],
                    device=rollout.device,
                )
    selected = rollout.select(*present)
    return selected[:, :-1].reshape(-1)


@torch.no_grad()
def _update_observation_normalization(
    policy,
    rollout: TensorDict,
    input_spec: _TrainingInputSpec,
    flat_transitions: TensorDict | None = None,
) -> None:
    """Update policy normalizers after the rollout optimization is complete."""
    policy_module = getattr(policy, "module", policy)
    update_normalization = getattr(policy_module, "update_normalization", None)
    if update_normalization is None or input_spec.normalization_fields == ():
        return

    fields = {}
    names = input_spec.normalization_fields
    reuse_flat = (
        names is not None
        and flat_transitions is not None
        and all(name in flat_transitions.keys() for name in names)
    )
    for name in ("obs", "critic_obs") if names is None else names:
        if name not in rollout.keys():
            continue
        observations = flat_transitions[name] if reuse_flat else rollout[name][:, :-1]
        fields[name] = observations.reshape(-1, observations.shape[-1])
    observations = fields["obs"] if names is None else next(iter(fields.values()))
    update_normalization(
        TensorDict(
            fields,
            batch_size=[observations.shape[0]],
            device=observations.device,
        )
    )


def compute_gae(
    rollout: TensorDict,
    gamma: float,
    gae_lambda: float,
    *,
    compile_scan: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE over a rollout stored as `[num_envs, time + 1]`.

    Args:
        rollout: Rollout TensorDict where `value[:, -1]` stores the bootstrap
            value for the final observation and transition-only fields reserve
            their last slot as padding.
        gamma: Discount factor.
        gae_lambda: GAE lambda coefficient.

    Returns:
        Tuple of `(advantages, returns)`, both shaped `[num_envs, time]`.
    """
    values = rollout["value"].float()
    rewards = rollout["reward"][:, :-1].float()
    dones = rollout["done"][:, :-1].bool()
    truncated = rollout["truncated"][:, :-1].bool()

    # Native environments preserve the terminal observation before auto-reset.
    # Retain the historical fallback for external environments that do not yet
    # publish terminal observations; never bootstrap from a reset state.
    timeout_values = values[:, :-1]
    if "timeout_value" in rollout.keys():
        terminal_values = rollout["timeout_value"][:, :-1]
        timeout_values = torch.where(
            torch.isfinite(terminal_values), terminal_values, timeout_values
        )
    truncated = truncated & ~rollout["terminated"][:, :-1].bool()
    rewards = rewards + gamma * timeout_values * truncated

    if rewards.ndim != 2:
        raise ValueError(
            f"Expected reward tensor with shape [num_envs, time], got {rewards.shape}."
        )

    num_envs, time_dim = rewards.shape
    if values.shape != (num_envs, time_dim + 1):
        raise ValueError(
            "Expected value tensor with shape [num_envs, time + 1], got "
            f"{values.shape} for rewards shape {rewards.shape}."
        )
    time_major_backing = rollout["reward"][:, :-1].transpose(0, 1).is_contiguous()
    if time_major_backing:
        advantages = torch.zeros(
            (time_dim + 1, num_envs), device=rewards.device, dtype=rewards.dtype
        ).transpose(0, 1)
        returns = torch.zeros(
            (time_dim + 1, num_envs), device=rewards.device, dtype=rewards.dtype
        ).transpose(0, 1)
    else:
        advantages = torch.zeros_like(rollout["reward"].float())
        returns = torch.zeros_like(advantages)

    if compile_scan and rewards.is_cuda:
        adv_valid, ret_valid = _compiled_gae_cuda(
            values, rewards, dones, gamma, gae_lambda
        )
        advantages[:, :-1].copy_(adv_valid)
        returns[:, :-1].copy_(ret_valid)
    else:
        last_advantage = torch.zeros(
            num_envs, device=rewards.device, dtype=rewards.dtype
        )
        not_done = (~dones).float()
        deltas = rewards + gamma * values[:, 1:] * not_done - values[:, :-1]
        continuation = gamma * gae_lambda * not_done
        for t in reversed(range(time_dim)):
            last_advantage = deltas[:, t] + continuation[:, t] * last_advantage
            advantages[:, t] = last_advantage
        returns[:, :-1] = advantages[:, :-1] + values[:, :-1]

    rollout["advantage"] = advantages
    rollout["return"] = returns
    return advantages[:, :-1], returns[:, :-1]


def _gae_scan_impl(
    values_tm: torch.Tensor,
    rewards_tm: torch.Tensor,
    dones_tm: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    time_dim, num_envs = rewards_tm.shape
    not_done = (~dones_tm).float()
    vals_curr = values_tm[:-1]
    deltas = rewards_tm + gamma * values_tm[1:] * not_done - vals_curr
    continuation = gamma * gae_lambda * not_done
    adv_tm = torch.empty_like(rewards_tm)
    last_adv = torch.zeros(num_envs, device=rewards_tm.device, dtype=rewards_tm.dtype)
    for t in range(time_dim - 1, -1, -1):
        last_adv = deltas[t] + continuation[t] * last_adv
        adv_tm[t] = last_adv
    ret_tm = adv_tm + vals_curr
    return adv_tm, ret_tm


_COMPILED_GAE_FN = None


def _compiled_gae_cuda(
    values: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    global _COMPILED_GAE_FN
    if _COMPILED_GAE_FN is None:
        _COMPILED_GAE_FN = torch.compile(_gae_scan_impl, dynamic=True)
    adv_tm, ret_tm = _COMPILED_GAE_FN(
        values.transpose(0, 1),
        rewards.transpose(0, 1),
        dones.transpose(0, 1),
        gamma,
        gae_lambda,
    )
    return adv_tm.transpose(0, 1), ret_tm.transpose(0, 1)
