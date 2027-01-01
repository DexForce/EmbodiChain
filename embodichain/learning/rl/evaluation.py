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

"""Shared deterministic episode evaluation for all RL trainers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from copy import deepcopy
from typing import Any, Literal

import numpy as np
import torch
from tensordict import TensorDict

from embodichain.learning.rl._module_modes import _restore_module_modes
from embodichain.learning.rl.utils import (
    dict_to_tensordict,
    flatten_observation_groups,
)

__all__ = [
    "convert_policy_action_for_env",
    "evaluate_episodes",
    "infer_policy_action",
    "prepare_policy_observation",
]


def prepare_policy_observation(
    observation: Any,
    device: torch.device | str,
    groups: tuple[str, ...] | None = None,
) -> torch.Tensor:
    """Snapshot one Environment observation in the configured input order.

    Custom transforms and policy modules may preprocess their input in place;
    their writes must not reach an environment's reusable observation buffers.
    """
    device = torch.device(device)
    tensor_dict = dict_to_tensordict(observation, device)
    return flatten_observation_groups(tensor_dict, groups).clone()


def infer_policy_action(
    policy: torch.nn.Module,
    observation: Any,
    *,
    device: torch.device | str,
    num_envs: int,
    observation_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run the same deterministic Policy call used by RL evaluation."""
    device = torch.device(device)
    policy_module = getattr(policy, "module", policy)
    actor_obs = prepare_policy_observation(
        observation,
        device,
        getattr(policy_module, "actor_obs_groups", None),
    )
    if observation_transform is not None:
        actor_obs = observation_transform(actor_obs)
    fields = {"obs": actor_obs}
    if getattr(policy_module, "uses_separate_critic_obs", False):
        fields["critic_obs"] = prepare_policy_observation(
            observation,
            device,
            getattr(policy_module, "critic_obs_groups", None),
        )
    policy_input = TensorDict(fields, batch_size=[num_envs], device=device)
    return policy.get_action(policy_input, deterministic=True)["action"]


def convert_policy_action_for_env(env: Any, action: torch.Tensor) -> Any:
    """Move a flat policy action to the task environment's device.

    Args:
        env: Environment that owns action preprocessing and simulation state.
        action: Flat action produced on the Policy inference device.

    Returns:
        Action on the Environment device.  The environment owns action-term
        processing so that policy actions are validated and applied exactly
        once inside :meth:`EmbodiedEnv.step`.
    """
    env_device = getattr(env, "device", None)
    if env_device is None and hasattr(env, "get_wrapper_attr"):
        try:
            env_device = env.get_wrapper_attr("device")
        except AttributeError:
            env_device = None
    if env_device is not None:
        action = action.to(env_device)
    return action


def _selected_values(value: Any, indices: torch.Tensor) -> list[float]:
    if isinstance(value, torch.Tensor):
        selected = value.detach().reshape(-1)[indices.to(value.device)]
        return [float(item) for item in selected.cpu().tolist()]
    array = np.asarray(value).reshape(-1)
    return [float(array[index]) for index in indices.cpu().tolist()]


def _is_per_env_scalar_metric(value: Any, num_envs: int) -> bool:
    """Return True for metrics with one scalar per env (shape ``[N]`` / ``[N, 1]``)."""
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return False
        if value.ndim == 0:
            return num_envs == 1
        if value.shape[0] != num_envs:
            return False
        return value.ndim == 1 or value.shape[1:] in {(1,)}
    array = np.asarray(value)
    if array.size == 0:
        return False
    if array.ndim == 0:
        return num_envs == 1
    if array.shape[0] != num_envs:
        return False
    return array.ndim == 1 or array.shape[1:] in {(1,)}


def _terminal_episode_outcome(
    info: Mapping[str, Any], env_id: int
) -> dict[str, Any] | None:
    outcomes = info.get("terminal_outcomes")
    if isinstance(outcomes, Mapping) and env_id in outcomes:
        return deepcopy(outcomes[env_id])
    return None


@torch.no_grad()
def evaluate_episodes(
    *,
    policy: torch.nn.Module,
    env: Any,
    num_episodes: int,
    device: torch.device | str,
    seed: int | None = None,
    on_step: Callable[[dict[str, Any]], None] | None = None,
    on_episode: Callable[[dict[str, Any]], None] | None = None,
    observation_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    episode_allocation: Literal["first_completed", "balanced"] = "first_completed",
    on_scored_episode: Callable[[dict[str, Any]], None] | None = None,
    clip_actions_to_space: bool = False,
) -> dict[str, float]:
    """Evaluate exactly ``num_episodes`` completed asynchronous episodes.

    Args:
        policy: Policy evaluated with deterministic actions.
        env: Vector environment with automatic row reset. If it provides an
            ``evaluation_mode()`` context manager, enter it before reset and
            keep it active throughout scoring (e.g. to disable a curriculum).
        num_episodes: Exact number of completed episodes to collect.
        device: Policy device.
        seed: Optional environment reset seed.
        on_step: Optional callback for raw step info.
        on_episode: Optional callback for each selected environment-owned terminal
            outcome when the environment provides one.
        observation_transform: Optional frozen preprocessing transform, such as
            a running observation normalizer.
        episode_allocation: ``first_completed`` preserves the legacy completion
            order. ``balanced`` scores a fixed quota for every environment:
            ``num_episodes // num_envs``, plus one for the first remainder rows.
            Finished-quota rows keep stepping and resetting naturally, but their
            additional episodes are unscored. Equal quotas avoid censoring slow
            episodes when parallel successes and failures have different lengths.
        on_scored_episode: Optional callback invoked once for each scored episode,
            after allocation filtering. Receives plain Python values with
            zero-based ``global_episode_index``, ``env_id``, ``return``, integer
            ``length``, optional numeric ``success`` and scalar ``metrics``.
            Unscored completions and vector/matrix metrics are excluded.
            Exceptions propagate after restoring the policy's training mode.
        clip_actions_to_space: When ``True`` and the environment exposes a
            finite ``Box`` action space, clamp deterministic evaluation actions
            to ``[low, high]`` before stepping, matching training-time clamping.

    Returns:
        Completed-episode metrics and recorded-success confidence intervals.
        Balanced allocation also reports the minimum and maximum scored
        episode counts per environment.
    """
    from .env import _check_episode_evaluation

    _check_episode_evaluation(env)
    if num_episodes <= 0:
        raise ValueError("num_episodes must be positive.")
    if episode_allocation not in {"first_completed", "balanced"}:
        raise ValueError("episode_allocation must be 'first_completed' or 'balanced'.")
    device = torch.device(device)
    num_envs = int(env.num_envs)
    if num_envs <= 0:
        raise ValueError("Environment num_envs must be positive.")
    targets = completed_per_env = None
    if episode_allocation == "balanced":
        targets = torch.full(
            (num_envs,), num_episodes // num_envs, dtype=torch.long, device=device
        )
        targets[: num_episodes % num_envs] += 1
        completed_per_env = torch.zeros_like(targets)
    returns: list[float] = []
    lengths: list[float] = []
    successes: list[float] = []
    metric_values: dict[str, list[float]] = {}
    current_return = torch.zeros(num_envs, dtype=torch.float32, device=device)
    current_length = torch.zeros(num_envs, dtype=torch.long, device=device)

    action_low: torch.Tensor | None = None
    action_high: torch.Tensor | None = None
    if clip_actions_to_space:
        action_space = getattr(env, "single_action_space", None)
        if (
            action_space is not None
            and hasattr(action_space, "low")
            and hasattr(action_space, "high")
        ):
            action_low = torch.as_tensor(
                action_space.low, dtype=torch.float32, device=device
            )
            action_high = torch.as_tensor(
                action_space.high, dtype=torch.float32, device=device
            )

    previous_modes = [(module, module.training) for module in policy.modules()]
    with ExitStack() as stack:
        stack.callback(_restore_module_modes, previous_modes)
        policy.eval()
        evaluation_mode = getattr(env, "evaluation_mode", None)
        if callable(evaluation_mode):
            stack.enter_context(evaluation_mode())
        observation, _ = env.reset(seed=seed)
        while len(returns) < num_episodes:
            action = infer_policy_action(
                policy,
                observation,
                device=device,
                num_envs=num_envs,
                observation_transform=observation_transform,
            )
            if action_low is not None and action_high is not None:
                action = torch.maximum(
                    torch.minimum(
                        action, action_high.to(dtype=action.dtype, device=action.device)
                    ),
                    action_low.to(dtype=action.dtype, device=action.device),
                )
            observation, reward, terminated, truncated, info = env.step(
                convert_policy_action_for_env(env, action)
            )
            reward = torch.as_tensor(reward, device=device).reshape(num_envs)
            done = (
                torch.as_tensor(terminated, device=device, dtype=torch.bool)
                | torch.as_tensor(truncated, device=device, dtype=torch.bool)
            ).reshape(num_envs)
            current_return += reward.float()
            current_length += 1

            if on_step is not None:
                on_step(info)

            done_indices = torch.nonzero(done, as_tuple=False).squeeze(-1)
            if done_indices.numel() == 0:
                continue
            if completed_per_env is not None:
                selected = done_indices[
                    completed_per_env[done_indices] < targets[done_indices]
                ]
                completed_per_env[selected] += 1
            else:
                remaining = num_episodes - len(returns)
                selected = done_indices[:remaining]
            first_episode_index = len(returns)
            selected_returns = _selected_values(current_return, selected)
            selected_lengths = _selected_values(current_length, selected)
            returns.extend(selected_returns)
            lengths.extend(selected_lengths)
            selected_successes = None
            selected_metrics: dict[str, list[float]] = {}

            if isinstance(info, Mapping):
                if on_episode is not None:
                    for env_id in selected.tolist():
                        outcome = _terminal_episode_outcome(info, env_id)
                        if outcome is not None:
                            on_episode(outcome)
                if "success" in info:
                    selected_successes = _selected_values(info["success"], selected)
                    successes.extend(selected_successes)
                metrics = info.get("metrics", {})
                if isinstance(metrics, Mapping):
                    for name, value in metrics.items():
                        # Skip vector/matrix metrics: reshape(-1) would break env indexing.
                        if not _is_per_env_scalar_metric(value, num_envs):
                            continue
                        values = _selected_values(value, selected)
                        metric_values.setdefault(str(name), []).extend(values)
                        if on_scored_episode is not None:
                            selected_metrics[str(name)] = values

            if on_scored_episode is not None and selected_returns:
                selected_env_ids = selected.detach().cpu().tolist()
                for index, env_id in enumerate(selected_env_ids):
                    record = {
                        "global_episode_index": first_episode_index + index,
                        "env_id": int(env_id),
                        "return": selected_returns[index],
                        "length": int(selected_lengths[index]),
                        "metrics": {
                            name: values[index]
                            for name, values in selected_metrics.items()
                        },
                    }
                    if selected_successes is not None:
                        record["success"] = selected_successes[index]
                    on_scored_episode(record)

            current_return[done_indices] = 0.0
            current_length[done_indices] = 0

    result = {
        "eval/avg_reward": float(np.mean(returns)),
        "eval/avg_length": float(np.mean(lengths)),
        "eval/success_rate": (float(np.mean(successes)) if successes else float("nan")),
        "eval/completed_episodes": float(len(returns)),
        "eval/success_samples": float(len(successes)),
    }
    if completed_per_env is not None:
        result["eval/episodes_per_env_min"] = float(completed_per_env.min())
        result["eval/episodes_per_env_max"] = float(completed_per_env.max())
    if successes and all(value in (0.0, 1.0) for value in successes):
        # Wilson's 95% score interval remains informative at 0% and 100%.
        # The denominator is completed episodes carrying a success label.
        z = 1.959963984540054
        count = len(successes)
        proportion = sum(successes) / count
        denominator = 1 + z * z / count
        center = (proportion + z * z / (2 * count)) / denominator
        radius = (
            z
            * np.sqrt(
                proportion * (1 - proportion) / count + z * z / (4 * count * count)
            )
            / denominator
        )
        result["eval/success_ci95_low"] = max(0.0, float(center - radius))
        result["eval/success_ci95_high"] = min(1.0, float(center + radius))
    for name, values in metric_values.items():
        if values:
            result[f"eval/metrics/{name}"] = float(np.mean(values))
    return result
