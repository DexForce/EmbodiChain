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

"""Shared environment and Policy construction for RL training and evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from embodichain.lab.gym.envs.managers.cfg import EventCfg
    from embodichain.lab.gym.utils.profiler import EnvProfilerCfg
    from embodichain.lab.visualization import VisualizationCfg

from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from copy import deepcopy
from types import TracebackType
from dataclasses import dataclass
from inspect import Parameter, signature
from pathlib import Path
from typing import Any

from gymnasium import spaces
import torch

from embodichain.learning.rl.env import build_learning_env
from embodichain.learning.models import build_mlp_from_cfg
from embodichain.learning.rl.policies import build_policy, resolve_policy_obs_groups
from embodichain.learning.rl.utils import (
    dict_to_tensordict,
    flatten_observation_groups,
)
from embodichain.utils import logger
from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config

__all__ = [
    "PolicyRuntime",
    "build_gym_policy_runtime",
    "build_learning_policy_runtime",
]


@dataclass(frozen=True)
class _GymEnvironmentRuntime:
    """A simulator task reconstructed from one training configuration."""

    env: Any
    env_id: str
    env_cfg: Any
    gym_config: dict[str, Any]
    gym_config_path: Path


@dataclass(frozen=True)
class PolicyRuntime:
    """An Environment and Policy reconstructed from one training configuration."""

    env: Any
    policy: torch.nn.Module
    device: torch.device
    env_id: str
    env_cfg: Any | None = None
    gym_config: dict[str, Any] | None = None
    gym_config_path: Path | None = None

    def close(self) -> None:
        """Close the Environment without terminating the current process."""
        _close_environment(self.env)


def _manage_resource(
    resources: ExitStack,
    close: Callable[[], object],
    name: str,
    *,
    ignore_failure: bool = False,
) -> None:
    """Register owned cleanup without hiding an existing construction/run error."""

    def release(
        exc_type: type[BaseException] | None,
        _error: BaseException | None,
        _traceback: TracebackType | None,
    ) -> bool:
        try:
            close()
        except Exception as exc:
            if exc_type is None and not ignore_failure:
                raise
            logger.log_warning(f"Failed to close {name}: {exc}")
        return False

    resources.push(release)


def _resolve_config_reference(
    value: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> Path:
    """Locate the Gym config while retaining its filename and component directory."""
    path = Path(value).expanduser()
    if not path.is_absolute() and base_dir is not None:
        candidate = Path(base_dir).expanduser() / path
        if candidate.exists():
            return candidate.absolute()
    return resolve_config_path(path).absolute()


def _build_learning_environment(
    config: dict[str, Any],
    *,
    device: torch.device,
    num_envs: int,
    resources: Mapping[str, Any] | None = None,
) -> tuple[str, Any]:
    """Build the lightweight Environment declared by a training config."""
    env_block = config["trainer"]["learning_env"]
    if isinstance(env_block, str):
        env_name = env_block
        env_config: dict[str, Any] = {}
    else:
        env_name = env_block["name"]
        env_config = dict(env_block.get("cfg", {}))
    if resources is not None:
        duplicate = env_config.keys() & resources.keys()
        if duplicate:
            raise ValueError(
                f"Learning environment config and resources overlap: {sorted(duplicate)}"
            )
        env_config.update(resources)
    return str(env_name), build_learning_env(
        str(env_name),
        num_envs=num_envs,
        device=device,
        **env_config,
    )


def _observation_space_dim(
    observation_space: spaces.Space,
    groups: tuple[str, ...] | None,
) -> int:
    """Return the flattened size of selected observation groups."""
    if groups is None:
        return int(spaces.utils.flatdim(observation_space))

    total = 0
    for group in groups:
        selected_space = observation_space
        for key in group.split("."):
            if not isinstance(selected_space, spaces.Dict):
                raise TypeError(
                    f"Observation group '{group}' requires a Dict space at '{key}'."
                )
            if key not in selected_space.spaces:
                raise KeyError(
                    f"Observation group '{group}' was not found in the environment space."
                )
            selected_space = selected_space.spaces[key]
        total += int(spaces.utils.flatdim(selected_space))
    return total


def _is_differentiable_algorithm_block(
    algorithm_block: Mapping[str, Any] | None,
) -> bool:
    if not isinstance(algorithm_block, Mapping):
        return False
    name = algorithm_block.get("name")
    if not isinstance(name, str) or not name:
        return False
    from embodichain.learning.rl.algo import _ALGO_REGISTRY
    from embodichain.learning.rl.algo.base import RolloutKind

    entry = _ALGO_REGISTRY.get(name.lower())
    if entry is None:
        return False
    _, algo_cls = entry
    return getattr(algo_cls, "rollout_kind", None) is RolloutKind.DIFFERENTIABLE


def _resolve_policy_block_for_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the policy config with differentiable-RL init defaults applied.

    For differentiable algorithms (``apg`` / ``apg_actor_critic``), plain MLPs
    without an explicit ``orthogonal_init`` setting default to depth-agnostic
    small-output orthogonal initialization (``sqrt(2)`` hidden, ``0.01`` output,
    zero bias), matching ``ImageMLP`` and eliminating closed-loop BPTT spectral
    radius blow-up across random seeds (see issue #1473). Setting
    ``orthogonal_init: false`` explicitly opts out. The caller's ``config``
    mapping is never mutated in place.
    """
    policy_block = config["policy"]
    if not _is_differentiable_algorithm_block(config.get("algorithm")):
        return policy_block
    resolved = dict(policy_block)
    for key in ("actor", "critic"):
        sub = resolved.get(key)
        if not isinstance(sub, Mapping):
            continue
        if str(sub.get("type", "")).lower() != "mlp":
            continue
        network_cfg = sub.get("network_cfg")
        if not isinstance(network_cfg, Mapping) or "orthogonal_init" in network_cfg:
            continue
        sub_copy = dict(sub)
        net_copy = dict(network_cfg)
        net_copy["orthogonal_init"] = True
        sub_copy["network_cfg"] = net_copy
        resolved[key] = sub_copy
    return resolved


def _seed_policy_init(policy_seed: int, device: torch.device) -> None:
    torch.manual_seed(int(policy_seed))
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed(int(policy_seed))


def build_learning_policy_runtime(
    config: dict[str, Any],
    *,
    device: torch.device,
    num_envs: int,
    resources: Mapping[str, Any] | None = None,
    policy_seed: int | None = None,
) -> PolicyRuntime:
    """Build a configured learning Environment and Policy.

    Args:
        config: Training configuration with trainer and policy blocks.
        device: Device shared by the environment and policy.
        num_envs: Learning rollout batch size.
        resources: Workflow-owned objects injected into the environment factory,
            such as a trained model and replay start provider. Keys must not
            overlap the environment configuration. Objects are shared by reference.
        policy_seed: Optional isolated RNG seed applied immediately before
            constructing the policy weights.

    Returns:
        Environment and policy constructed through their registries.
    """
    env_name, env = _build_learning_environment(
        config,
        device=device,
        num_envs=num_envs,
        resources=resources,
    )
    with ExitStack() as resources:
        _manage_resource(
            resources, lambda: _close_environment(env), "learning environment"
        )
        if policy_seed is not None:
            _seed_policy_init(policy_seed, device)
        policy = _build_learning_policy(
            _resolve_policy_block_for_config(config), env, device
        )
        runtime = PolicyRuntime(env, policy, device, env_name)
        resources.pop_all()
        return runtime


def _trainer_events_need_renderer(events: Sequence[EventCfg]) -> bool:
    """Inspect active, resolved event classes without constructing functors."""
    from embodichain.lab.gym.envs.managers.record import (
        record_camera_data,
        validation_cameras,
    )

    for event in events:
        func = event.func
        if not isinstance(func, type):
            continue
        if issubclass(func, record_camera_data):
            return True
        if issubclass(func, validation_cameras) and event.params.get("cameras", []):
            return True
    return False


def _build_gym_environment(
    config: dict[str, Any],
    *,
    simulation_device: torch.device,
    num_envs: int | None,
    headless: bool,
    visualization: VisualizationCfg | None = None,
    renderer: str | None,
    gpu_id: int,
    seed: int | None = None,
    config_dir: str | Path | None = None,
    profiler: EnvProfilerCfg | None = None,
    trainer_events: Sequence[EventCfg] = (),
) -> _GymEnvironmentRuntime:
    """Build a Gym environment for training or policy-only inference."""
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg, get_manager_modules
    from embodichain.lab.gym.utils.registration import build_env
    from embodichain.lab.sim import SimulationManagerCfg
    from embodichain.lab.sim.cfg import RenderCfg

    trainer_cfg = config["trainer"]
    gym_config_path = _resolve_config_reference(
        trainer_cfg["gym_config"],
        base_dir=config_dir,
    )
    gym_config = load_config(gym_config_path)
    env_cfg = config_to_cfg(
        gym_config, manager_modules=get_manager_modules(), source_path=gym_config_path
    )
    composition = getattr(getattr(env_cfg, "rl_task", None), "reward_composition", None)
    algorithm = config.get("algorithm")
    if composition is not None and algorithm is not None:
        from embodichain.learning.rl.algo import (
            _ALGO_REGISTRY,
            _normalize_algo_cfg_kwargs,
        )

        cfg_type, _ = _ALGO_REGISTRY[algorithm["name"].lower()]
        algorithm_cfg = cfg_type(**_normalize_algo_cfg_kwargs(algorithm.get("cfg", {})))
        if composition["discount"] != algorithm_cfg.gamma:
            raise ValueError(
                "Reward composition discount must equal the algorithm gamma"
            )
    if num_envs is not None:
        env_cfg.num_envs = int(num_envs)
    if seed is not None:
        env_cfg.seed = int(seed)
    if env_cfg.sim_cfg is None:
        env_cfg.sim_cfg = SimulationManagerCfg()
    env_cfg.sim_cfg.sim_device = simulation_device
    env_cfg.sim_cfg.headless = headless
    if renderer is not None:
        env_cfg.sim_cfg.render_cfg = RenderCfg(renderer=renderer)
    if visualization is not None:
        env_cfg.sim_cfg.visualization = visualization
        env_cfg.sim_cfg.__post_init__()
    env_cfg.sim_cfg.gpu_id = (
        simulation_device.index
        if simulation_device.type == "cuda" and simulation_device.index is not None
        else gpu_id
    )
    if env_cfg.sim_cfg.render_cfg.renderer == "auto" and _trainer_events_need_renderer(
        trainer_events
    ):
        from embodichain.lab.sim import SimulationManager, cfg as sim_cfg
        from embodichain.lab.sim.utility.render_utils import select_default_renderer

        process_renderer = SimulationManager._get_process_renderer()
        env_cfg.sim_cfg.render_cfg.renderer = (
            process_renderer
            if sim_cfg.DEFAULT_RENDERER == "auto"
            and process_renderer not in (None, "no-render")
            else select_default_renderer(env_cfg.sim_cfg.gpu_id)
        )
    env_cfg.profiler = profiler
    if getattr(env_cfg, "differentiation", None) is not None:
        from embodichain.lab.gym.utils.registration import get_env_spec

        if not get_env_spec(gym_config["id"]).supports_rl:
            raise ValueError(
                "Differentiable Gym training requires a task registered with supports_rl=True."
            )
    env = build_env(gym_config["id"], base_env_cfg=env_cfg)
    return _GymEnvironmentRuntime(
        env=env,
        env_id=str(gym_config["id"]),
        env_cfg=env_cfg,
        gym_config=gym_config,
        gym_config_path=gym_config_path,
    )


def build_gym_policy_runtime(
    config: dict[str, Any],
    *,
    device: torch.device,
    num_envs: int | None,
    headless: bool,
    visualization: VisualizationCfg | None = None,
    renderer: str | None,
    gpu_id: int,
    seed: int | None = None,
    policy_seed: int | None = None,
    config_dir: str | Path | None = None,
    profiler: EnvProfilerCfg | None = None,
    simulation_device: torch.device | None = None,
    trainer_events: Sequence[EventCfg] = (),
) -> PolicyRuntime:
    """Build a simulator task and the Policy declared by its training config.

    Args:
        config: Training configuration containing trainer and policy blocks.
        device: Policy tensor device.
        num_envs: Optional override for the number of environments.
        headless: Whether to suppress the native window.
        visualization: Optional browser presentation override applied before World creation.
        renderer: Explicit renderer override; None preserves the task's render
            configuration, including demand-based auto selection.
        gpu_id: Renderer GPU index when the simulation device has no CUDA index.
        seed: Optional environment seed override.
        policy_seed: Optional isolated RNG seed applied immediately before
            constructing the policy weights.
        config_dir: Directory used to resolve the referenced task configuration.
        profiler: Optional environment profiler configuration.
        simulation_device: Optional simulation device distinct from the policy.
        trainer_events: Active training and evaluation events, resolved before
            the first World so their cameras can reserve the process renderer.

    Returns:
        The constructed environment, policy and resolved task configuration.
    """
    task = _build_gym_environment(
        config,
        simulation_device=simulation_device or device,
        num_envs=num_envs,
        headless=headless,
        **({"visualization": visualization} if visualization is not None else {}),
        renderer=renderer,
        gpu_id=gpu_id,
        seed=seed,
        config_dir=config_dir,
        profiler=profiler,
        trainer_events=trainer_events,
    )
    env = task.env
    with ExitStack() as resources:
        _manage_resource(
            resources, lambda: _close_environment(env), "simulation environment"
        )
        sample_observation, _ = env.reset()
        resolved_policy = _resolve_policy_block_for_config(config)
        if getattr(task.env_cfg, "differentiation", None) is not None:
            if policy_seed is not None:
                _seed_policy_init(policy_seed, device)
            policy = _build_learning_policy(resolved_policy, env, device)
            runtime = PolicyRuntime(
                env=env,
                policy=policy,
                device=device,
                env_id=task.env_id,
                env_cfg=task.env_cfg,
                gym_config=task.gym_config,
                gym_config_path=task.gym_config_path,
            )
            resources.pop_all()
            return runtime
        sample_observation_td = dict_to_tensordict(sample_observation, device)
        actor_obs_groups, critic_obs_groups = resolve_policy_obs_groups(resolved_policy)
        actor_observation_dim = int(
            flatten_observation_groups(
                sample_observation_td,
                actor_obs_groups,
            ).shape[-1]
        )
        uses_separate_critic_obs = actor_obs_groups != critic_obs_groups
        critic_observation_dim = (
            int(
                flatten_observation_groups(
                    sample_observation_td,
                    critic_obs_groups,
                ).shape[-1]
            )
            if uses_separate_critic_obs
            else actor_observation_dim
        )
        environment_action_dim = int(env.action_space.shape[-1])
        if policy_seed is not None:
            _seed_policy_init(policy_seed, device)
        policy = _build_gym_policy(
            resolved_policy,
            env=env,
            device=device,
            actor_observation_dim=actor_observation_dim,
            critic_observation_dim=critic_observation_dim,
            uses_separate_critic_obs=uses_separate_critic_obs,
            action_dim=environment_action_dim,
        )
        runtime = PolicyRuntime(
            env=env,
            policy=policy,
            device=device,
            env_id=task.env_id,
            env_cfg=task.env_cfg,
            gym_config=task.gym_config,
            gym_config_path=task.gym_config_path,
        )
        resources.pop_all()
        return runtime


def _build_gym_policy(
    policy_block: dict[str, Any],
    *,
    env: Any,
    device: torch.device,
    actor_observation_dim: int,
    critic_observation_dim: int,
    uses_separate_critic_obs: bool,
    action_dim: int,
) -> torch.nn.Module:
    configured_action_dim = int(policy_block.get("action_dim", action_dim))
    if configured_action_dim != action_dim:
        raise ValueError(
            f"Configured policy.action_dim={configured_action_dim} does not match "
            f"env action dim {action_dim}."
        )
    policy_name = str(policy_block["name"]).lower()
    if policy_name == "actor_critic":
        actor_cfg = policy_block.get("actor")
        critic_cfg = policy_block.get("critic")
        if actor_cfg is None or critic_cfg is None:
            raise ValueError(
                "ActorCritic requires policy.actor and policy.critic definitions."
            )
        return build_policy(
            policy_block,
            actor_observation_dim,
            env.action_space,
            device,
            critic_obs_space=(
                critic_observation_dim if uses_separate_critic_obs else None
            ),
        )
    if policy_name == "actor_only":
        actor_cfg = policy_block.get("actor")
        if actor_cfg is None:
            raise ValueError("ActorOnly requires a policy.actor definition.")
        return build_policy(
            policy_block,
            actor_observation_dim,
            env.action_space,
            device,
            actor=build_mlp_from_cfg(actor_cfg, actor_observation_dim, action_dim),
        )
    return build_policy(
        policy_block,
        env.observation_space,
        env.action_space,
        device,
        critic_obs_space=(critic_observation_dim if uses_separate_critic_obs else None),
    )


def _build_learning_policy(
    policy_block: dict[str, Any],
    env: Any,
    device: torch.device,
) -> torch.nn.Module:
    actor_obs_groups, critic_obs_groups = resolve_policy_obs_groups(policy_block)
    actor_observation_dim = _observation_space_dim(
        env.single_observation_space,
        actor_obs_groups,
    )
    uses_separate_critic_obs = actor_obs_groups != critic_obs_groups
    critic_observation_dim = (
        _observation_space_dim(env.single_observation_space, critic_obs_groups)
        if uses_separate_critic_obs
        else actor_observation_dim
    )
    action_dim = int(env.single_action_space.shape[-1])
    actor_cfg = policy_block.get("actor")
    critic_cfg = policy_block.get("critic")
    policy = build_policy(
        policy_block,
        (
            actor_observation_dim
            if policy_block["name"].lower() in {"actor_critic", "actor_only"}
            else env.single_observation_space
        ),
        env.single_action_space,
        device,
        actor=(
            build_mlp_from_cfg(actor_cfg, actor_observation_dim, action_dim)
            if actor_cfg is not None and policy_block["name"].lower() != "actor_critic"
            else None
        ),
        critic=(
            build_mlp_from_cfg(critic_cfg, critic_observation_dim, 1)
            if critic_cfg is not None and policy_block["name"].lower() != "actor_critic"
            else None
        ),
        critic_obs_space=(critic_observation_dim if uses_separate_critic_obs else None),
    )
    if "initial_log_std" in policy_block and hasattr(policy, "log_std"):
        with torch.no_grad():
            policy.log_std.fill_(float(policy_block["initial_log_std"]))
    return policy


def _close_environment(env: Any) -> None:
    target = getattr(env, "unwrapped", env)
    try:
        close_parameters = signature(target.close).parameters
    except (TypeError, ValueError):
        close_parameters = {}
    # A lightweight backend may also expose `sim`; only an explicit close API
    # grants the native host's process-exit control.
    exit_parameter = close_parameters.get("exit_process")
    if exit_parameter is not None and exit_parameter.kind in (
        Parameter.POSITIONAL_OR_KEYWORD,
        Parameter.KEYWORD_ONLY,
    ):
        target.close(exit_process=False)
    else:
        env.close()
