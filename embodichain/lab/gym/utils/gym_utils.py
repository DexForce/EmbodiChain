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

import os
import math
import hashlib
import json
from threading import Lock
from pathlib import Path
import numpy as np
import torch
import argparse
import gymnasium as gym

from collections.abc import Mapping
from typing import TYPE_CHECKING, Callable, Dict, Any, List, Tuple, Union, Sequence
from gymnasium import spaces
from copy import deepcopy
from tensordict import TensorDict, TensorDictBase

from embodichain.lab.sim.types import Device, Array
from embodichain.lab.sim.objects import Robot
from embodichain.utils.module_utils import find_function_from_modules
from dexsim.utility import log_debug, log_error

if TYPE_CHECKING:
    from embodichain.lab.gym.envs.embodied_env import EmbodiedEnvCfg
    from embodichain.lab.evaluation import PredicateRegistry
    from embodichain.lab.gym.envs.managers.cfg import RLTaskCfg
    from embodichain.lab.sim.cfg import DefaultPhysicsCfg, NewtonPhysicsCfg, RobotCfg
    from embodichain.lab.sim.sensors import SensorCfg

# Default manager modules for config parsing
DEFAULT_MANAGER_MODULES = [
    "embodichain.lab.gym.envs.managers.actions",
    "embodichain.lab.gym.envs.managers.conditions",
    "embodichain.lab.gym.envs.managers.datasets",
    "embodichain.lab.gym.envs.managers.async_datasets",
    "embodichain.lab.gym.envs.managers.randomization",
    "embodichain.lab.gym.envs.managers.record",
    "embodichain.lab.gym.envs.managers.events",
    "embodichain.lab.gym.envs.managers.observations",
    "embodichain.lab.gym.envs.managers.rewards",
]

# Extra manager modules registered by third-party packages via init hooks
_EXTRA_MANAGER_MODULES: list[str] = []
_PHYSICS_BACKENDS = frozenset({"default", "newton"})
_DEFAULT_MAX_EPISODE_STEPS = 300
_RL_REGISTRATION_LOCK = Lock()

# Pretrained policy bundles keep the training and Gym configuration snapshots
# that were used to produce their checkpoints.  The published locomotion
# bundles predate stable action contracts and still contain this implementation
# name.  Keep the migration narrow: unsupported legacy protocols must continue
# to fail instead of being guessed at.
_LEGACY_ACTION_CONTRACTS = {
    "DefaultJointPositionTerm": "joint_position.default_offset@1",
}


def _declared_physics_backend(config: Mapping[str, object]) -> str:
    """Return the single physics backend explicitly owned by a Gym config."""
    if "physics" not in config:
        raise ValueError(
            "Gym config must explicitly declare physics as 'default' or 'newton'."
        )
    backend = config["physics"]
    if type(backend) is not str or backend not in _PHYSICS_BACKENDS:
        raise ValueError(
            "Gym config physics must be exactly 'default' or 'newton', "
            f"got {backend!r}."
        )
    return backend


def _physics_cfg_from_dict(
    physics_backend: str, value: object
) -> DefaultPhysicsCfg | NewtonPhysicsCfg:
    """Decode file-owned physics settings for both composition and execution."""
    from embodichain.lab.sim.cfg import physics_cfg_for_backend

    if not isinstance(value, Mapping):
        raise TypeError("Gym config physics_config must be a mapping.")
    if not all(type(key) is str for key in value):
        raise TypeError("Gym config physics_config keys must be exact strings.")
    options = deepcopy(dict(value))
    if "gravity" in options:
        options["gravity"] = np.asarray(options["gravity"])
    cfg_type = type(physics_cfg_for_backend(physics_backend))
    try:
        return cfg_type(**options)
    except TypeError as exc:
        raise ValueError(
            f"physics_config does not match declared physics backend "
            f"{physics_backend!r}: {exc}"
        ) from exc


def configure_fluid_spacing(cfg: EmbodiedEnvCfg, spacing: float) -> None:
    """Apply one procedural-fluid spacing override to an assembled Gym config.

    Args:
        cfg: Environment configuration owning the fluid and DexUni solver.
        spacing: Positive particle spacing in metres.

    Raises:
        ValueError: If the source or solver cannot be resampled consistently.
    """
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("particle spacing must be finite and positive")
    if len(cfg.fluid_object) != 1:
        raise ValueError("particle spacing override requires one fluid object")
    fluid = cfg.fluid_object[0]
    if fluid.spawn.kind == "points":
        raise ValueError("particle spacing requires a procedural volume source")
    solver = cfg.sim_cfg.physics_cfg.solver_cfg
    if solver.get("solver_type") != "dexuni" or not isinstance(
        solver.get("sph_cfg"), dict
    ):
        raise ValueError("fluid spacing override requires DexUni with sph_cfg")
    scale = spacing / fluid.particle_spacing
    if fluid.render.render_radius is not None:
        fluid.render.render_radius *= scale
    for key in ("cell_size", "kernel_radius"):
        if key in fluid.render.mesh_surface:
            fluid.render.mesh_surface[key] *= scale
    fluid.particle_spacing = spacing
    fluid.particle_radius = 0.3 * spacing
    solver["sph_cfg"]["particle_support_radius"] = 2.25 * spacing


def register_manager_modules(modules: list[str]) -> None:
    """Register additional manager modules for functor resolution.

    These modules are searched when resolving functor function names from
    config strings, in addition to the built-in ``DEFAULT_MANAGER_MODULES``.
    Call this from an ``embodichain.init`` entry point hook.

    Args:
        modules: List of fully-qualified module path strings.
    """
    for m in modules:
        if m not in _EXTRA_MANAGER_MODULES:
            _EXTRA_MANAGER_MODULES.append(m)


def get_manager_modules() -> list[str]:
    """Get all registered manager modules (built-in + extensions).

    Returns:
        Combined list of default and extra manager module paths.
    """
    return DEFAULT_MANAGER_MODULES + _EXTRA_MANAGER_MODULES


def get_dtype_bounds(dtype: np.dtype):
    """Gets the min and max values of a given numpy type"""
    if np.issubdtype(dtype, np.floating):
        info = np.finfo(dtype)
        return info.min, info.max
    elif np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return info.min, info.max
    elif np.issubdtype(dtype, np.bool_):
        return 0, 1
    else:
        raise TypeError(dtype)


def convert_observation_to_space(
    observation: Any, prefix: str = "", unbatched: bool = False
) -> spaces.Space:
    """Convert observation to OpenAI gym observation space (recursively).
    Modified from `gym.envs.mujoco_env`
    """
    if isinstance(observation, (dict, TensorDict)):
        # CATUION: Explicitly create a list of key-value tuples
        # Otherwise, spaces.Dict will sort keys if a dict is provided
        space = spaces.Dict(
            [
                (
                    k,
                    convert_observation_to_space(
                        v, prefix + "/" + k, unbatched=unbatched
                    ),
                )
                for k, v in observation.items()
            ]
        )
    elif isinstance(observation, (list, tuple)):
        array = np.array(observation)
        dtype = array.dtype
        space = spaces.Box(-np.inf, np.inf, shape=array.shape, dtype=dtype)
    elif isinstance(observation, torch.Tensor):
        if unbatched:
            shape = observation.shape[1:]
        else:
            shape = observation.shape
        dtype = observation.dtype
        # Map torch dtype to numpy dtype and reuse get_dtype_bounds for consistency
        torch_to_numpy_dtype = {
            torch.float16: np.float16,
            torch.float32: np.float32,
            torch.float64: np.float64,
            torch.int8: np.int8,
            torch.uint8: np.uint8,
            torch.int16: np.int16,
            torch.uint16: np.uint16,
            torch.int32: np.int32,
            torch.int64: np.int64,
            torch.bool: np.bool_,
        }
        np_dtype = torch_to_numpy_dtype.get(dtype, np.float32)
        low, high = get_dtype_bounds(np_dtype)
        if np.issubdtype(np_dtype, np.floating):
            low, high = -np.inf, np.inf
        space = spaces.Box(low, high, shape=shape, dtype=np_dtype)
    elif isinstance(observation, np.ndarray):
        if unbatched:
            shape = observation.shape[1:]
        else:
            shape = observation.shape
        dtype = observation.dtype
        low, high = get_dtype_bounds(dtype)
        if np.issubdtype(dtype, np.floating):
            low, high = -np.inf, np.inf
        space = spaces.Box(low, high, shape=shape, dtype=dtype)
    elif isinstance(observation, (float, np.float32, np.float64)):
        log_debug(f"The observation ({prefix}) is a (float) scalar")
        space = spaces.Box(-np.inf, np.inf, shape=[1], dtype=np.float32)
    elif isinstance(observation, (int, np.int32, np.int64)):
        log_debug(f"The observation ({prefix}) is a (integer) scalar")
        space = spaces.Box(-np.inf, np.inf, shape=[1], dtype=int)
    elif isinstance(observation, (bool, np.bool_)):
        log_debug(f"The observation ({prefix}) is a (bool) scalar")
        space = spaces.Box(0, 1, shape=[1], dtype=np.bool_)
    else:
        raise NotImplementedError(type(observation), observation)

    return space


def _batch(array: Union[np.ndarray, Sequence]):
    if isinstance(array, (dict)):
        return {k: _batch(v) for k, v in array.items()}
    if isinstance(array, str):
        return array
    if isinstance(array, np.ndarray):
        if array.shape == ():
            return array.reshape(1, 1)
        return array[None, :]
    if isinstance(array, list):
        if len(array) == 1:
            return [array]
    if (
        isinstance(array, float)
        or isinstance(array, int)
        or isinstance(array, bool)
        or isinstance(array, np.bool_)
    ):
        return np.array([[array]])
    return array


def batch(*args: Tuple[Union[np.ndarray, Dict]]):
    """Adds one dimension in front of everything. If given a dictionary, every leaf in the dictionary
    has a new dimension. If given a tuple, returns the same tuple with each element batched
    """
    x = [_batch(x) for x in args]
    if len(args) == 1:
        return x[0]
    return tuple(x)


def to_tensor(array: Array, device: Device | None = None):
    """
    Maps any given sequence to a torch tensor on the CPU/GPU. If physics gpu is not enabled then we use CPU, otherwise GPU, unless specified
    by the device argument

    Args:
        array: The data to map to a tensor
        device: The device to put the tensor on. By default this is None and to_tensor will put the device on the GPU if physics is enabled
            and CPU otherwise

    """
    if isinstance(array, (dict)):
        return {k: to_tensor(v) for k, v in array.items()}
    if torch.cuda.is_available():
        if isinstance(array, np.ndarray):
            if array.dtype == np.uint16:
                array = array.astype(np.int32)
            ret = torch.from_numpy(array)
            if ret.dtype == torch.float64:
                ret = ret.float()
        elif isinstance(array, torch.Tensor):
            ret = array
        else:
            ret = torch.tensor(array)
        if device is None:
            if ret.device.type == "cpu":
                return ret.cuda()
            # keep same device if already on GPU
            return ret
        else:
            return ret.to(device)
    else:
        if isinstance(array, np.ndarray):
            if array.dtype == np.uint16:
                array = array.astype(np.int32)
            if array.dtype == np.uint32:
                array = array.astype(np.int64)
            ret = torch.from_numpy(array)
            if ret.dtype == torch.float64:
                ret = ret.float()
        elif isinstance(array, list) and isinstance(array[0], np.ndarray):
            ret = torch.from_numpy(np.array(array))
            if ret.dtype == torch.float64:
                ret = ret.float()
        elif np.iterable(array):
            ret = torch.Tensor(array)
        else:
            ret = torch.Tensor(array)
        if device is None:
            return ret
        else:
            return ret.to(device)


def to_cpu_tensor(array: Array):
    """
    Maps any given sequence to a torch tensor on the CPU.
    """
    if isinstance(array, (dict)):
        return {k: to_tensor(v) for k, v in array.items()}
    if isinstance(array, np.ndarray):
        ret = torch.from_numpy(array)
        if ret.dtype == torch.float64:
            ret = ret.float()
        return ret
    elif isinstance(array, torch.Tensor):
        return array.cpu()
    else:
        return torch.tensor(array).cpu()


def flatten_state_dict(
    state_dict: dict, use_torch=False, device: Device = None
) -> Array:
    """Flatten a dictionary containing states recursively. Expects all data to be either torch or numpy

    Args:
        state_dict: a dictionary containing scalars or 1-dim vectors.
        use_torch (bool): Whether to convert the data to torch tensors.

    Raises:
        AssertionError: If a value of @state_dict is an ndarray with ndim > 2.

    Returns:
        np.ndarray | torch.Tensor: flattened states.

    Notes:
        The input is recommended to be ordered (e.g. dict).
        However, since python 3.7, dictionary order is guaranteed to be insertion order.
    """
    states = []

    for key, value in state_dict.items():
        if isinstance(value, dict):
            state = flatten_state_dict(value, use_torch=use_torch)
            if state.size == 0:
                state = None
            if use_torch:
                state = to_tensor(state)
        elif isinstance(value, (tuple, list)):
            state = None if len(value) == 0 else value
            if use_torch:
                state = to_tensor(state)
        elif isinstance(value, (bool, np.bool_, int, np.int32, np.int64)):
            # x = np.array(1) > 0 is np.bool_ instead of ndarray
            state = int(value)
            if use_torch:
                state = to_tensor(state)
        elif isinstance(value, (float, np.float32, np.float64)):
            state = np.float32(value)
            if use_torch:
                state = to_tensor(state)
        elif isinstance(value, np.ndarray):
            if value.ndim > 2:
                raise AssertionError(
                    "The dimension of {} should not be more than 2.".format(key)
                )
            state = value if value.size > 0 else None
            if use_torch:
                state = to_tensor(state)

        elif isinstance(value, torch.Tensor):
            state = value
            if len(state.shape) == 1:
                state = state[:, None]
        else:
            raise TypeError("Unsupported type: {}".format(type(value)))
        if state is not None:
            states.append(state)

    if use_torch:
        if len(states) == 0:
            return torch.empty(0, device=device)
        else:
            return torch.hstack(states)
    else:
        if len(states) == 0:
            return np.empty(0)
        else:
            return np.hstack(states)


def clip_and_scale_action(
    action: Union[np.ndarray, torch.Tensor], low: float, high: float
):
    """Clip action to [-1, 1] and scale according to a range [low, high]."""
    if isinstance(action, np.ndarray):
        action = np.clip(action, -1, 1)
    elif isinstance(action, torch.Tensor):
        action = torch.clip(action, -1, 1)
    else:
        log_error("Unsupported type: {}".format(type(action)))
    return 0.5 * (high + low) + 0.5 * (high - low) * action


def dict_array_to_torch_inplace(
    data: Dict[str, Any], device: Union[str, torch.device] = "cpu"
) -> None:
    """
    Convert arrays in a dictionary to torch tensors in-place.

    Args:
        data (Dict[str, Any]): Dictionary to modify in-place
        device (Union[str, torch.device]): Device to place the tensors on
    """
    for key, value in data.items():
        if isinstance(value, np.ndarray):
            item: torch.Tensor = torch.from_numpy(value).to(device)
            if len(item.shape) == 1:
                item.unsqueeze_(0)
            data[key] = item
        elif isinstance(value, dict):
            dict_array_to_torch_inplace(value, device)


def cat_tensor_with_ids(
    tensors: List[torch.Tensor], ids: List[List[int]], dim: int
) -> torch.Tensor:
    """
    Concatenate tensors along a new dimension specified by `dim`, using the provided `ids` to index into the tensors.

    Args:
        tensors (List[torch.Tensor]): List of tensors to concatenate.
        ids (List[List[int]]): List of lists, where each inner list contains the indices to select from the corresponding tensor.
        dim (int): The dimension along which to concatenate the tensors.

    Returns:
        torch.Tensor: The concatenated tensor.
    """
    out = torch.zeros(
        (tensors[0].shape[0], dim), dtype=tensors[0].dtype, device=tensors[0].device
    )

    for i, tensor in enumerate(tensors):
        out[:, ids[i]] = tensor

    return out


def _robot_cfg_from_dict(config: dict) -> RobotCfg:
    """Decode the shared robot declaration without constructing an environment."""
    from embodichain.lab.sim.cfg import RobotCfg

    robot_config = deepcopy(config)
    robot_class_type = robot_config.pop("class_type", None)
    if robot_class_type is None and "robot_type" in robot_config:
        robot_class_type = robot_config.pop("robot_type")
    if robot_class_type is not None:
        from embodichain.robot_registry import resolve_robot_cfg

        return resolve_robot_cfg(robot_class_type, robot_config)
    return RobotCfg.from_dict(robot_config)


def _robot_declarations(declaration: dict) -> list[RobotCfg]:
    """Use the same robots and mounted sensors for live and shared rollouts."""
    if "robots" in declaration:
        if (
            set(declaration) != {"robots"}
            or not isinstance(declaration["robots"], list)
            or not declaration["robots"]
        ):
            raise ValueError(
                "simulation.robots must be a nonempty list without inline robot fields"
            )
        return [_robot_cfg_from_dict(row) for row in declaration["robots"]]
    return [_robot_cfg_from_dict(declaration)]


def _collect_sensor_cfgs(
    robot_cfg: RobotCfg | None, sensors: Sequence[SensorCfg]
) -> list[SensorCfg]:
    """Collect independent then mounted declarations, rejecting duplicate UIDs."""
    combined = [*sensors, *getattr(robot_cfg, "sensors", [])]
    seen = set()
    for sensor in combined:
        if sensor.uid is not None:
            if sensor.uid in seen:
                raise ValueError(f"Duplicate sensor uid {sensor.uid!r}.")
            seen.add(sensor.uid)
    return combined


def _decode_rl_task(value: object, modules: Sequence[str]) -> RLTaskCfg:
    from embodichain.lab.gym.envs.managers.cfg import (
        ConditionCfg,
        RLTaskCfg,
        SceneEntityCfg,
    )

    if not isinstance(value, Mapping) or set(value) - {
        "success",
        "failure",
        "truncation",
        "reward_composition",
        "skill",
    }:
        raise ValueError(
            "rl_task accepts success, failure, truncation, skill and reward_composition mappings."
        )
    groups = {}
    for group in ("success", "failure", "truncation"):
        entries = value.get(group, {})
        if not isinstance(entries, Mapping):
            raise TypeError(f"rl_task.{group} must be a mapping.")
        groups[group] = {}
        for name, declaration in entries.items():
            if not isinstance(name, str) or not name or name != name.strip():
                raise ValueError("Condition names must be nonempty strings.")
            if (
                not isinstance(declaration, Mapping)
                or set(declaration) - {"func", "params"}
                or "func" not in declaration
            ):
                raise ValueError(
                    f"rl_task.{group}.{name} requires func and optional params."
                )
            func_name = declaration["func"]
            if not isinstance(func_name, str):
                raise TypeError(
                    "Condition func must name a registered function or class."
                )
            params = deepcopy(declaration.get("params", {}))
            if not isinstance(params, dict):
                raise TypeError("Condition params must be a mapping.")
            for key in tuple(params):
                if key.endswith("entity_cfg") and isinstance(params[key], Mapping):
                    params[key] = SceneEntityCfg(**params[key])
            groups[group][name] = ConditionCfg(
                func=find_function_from_modules(
                    func_name, list(modules), raise_if_not_found=True
                ),
                params=params,
            )
    return RLTaskCfg(
        **groups,
        reward_composition=deepcopy(value.get("reward_composition")),
        skill=deepcopy(value.get("skill")),
    )


def _canonicalize_registration_value(value: Any) -> Any:
    """Convert array-backed scene fields into deterministic JSON-safe values."""
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return _canonicalize_registration_value(value.tolist())
        if np.issubdtype(value.dtype, np.floating) and not np.isfinite(value).all():
            raise ValueError(
                "Configured RL registration signature cannot contain NaN or Inf values."
            )
        normalized = value
        if np.issubdtype(normalized.dtype, np.floating):
            normalized = np.where(normalized == 0, 0, normalized)
        canonical_dtype = normalized.dtype.newbyteorder("<")
        contiguous = np.ascontiguousarray(normalized, dtype=canonical_dtype)
        return {
            "__ndarray__": True,
            "dtype": str(canonical_dtype),
            "shape": list(contiguous.shape),
            "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
        }
    if isinstance(value, np.generic):
        scalar = value.item()
        if isinstance(scalar, float) and not math.isfinite(scalar):
            raise ValueError(
                "Configured RL registration signature cannot contain NaN or Inf values."
            )
        return scalar
    if isinstance(value, Mapping):
        return {
            key: _canonicalize_registration_value(item) for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_canonicalize_registration_value(item) for item in value]
    return value


def _register_configured_rl(
    config: Mapping[str, Any],
    max_episode_steps: int,
    *,
    integration=None,
    program_identity=None,
) -> None:
    from gymnasium.envs.registration import registry as gym_registry
    from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv
    from embodichain.lab.gym.utils.registration import (
        REGISTERED_ENVS,
        register_env_function,
    )

    env_id = config["id"]
    if not isinstance(env_id, str) or not env_id or env_id != env_id.strip():
        raise ValueError("Configured RL id must be a nonempty string.")
    if type(max_episode_steps) is not int or max_episode_steps <= 0:
        raise ValueError("Configured RL max_episode_steps must be a positive integer.")
    signature = {
        "rl_task": config["rl_task"],
        "env": {
            key: value
            for key, value in config["env"].items()
            if key
            in {
                "events",
                "observations",
                "rewards",
                "actions",
                "extensions",
                "scene_preparation",
                "resource_export",
                "control_parts",
                "active_joint_ids",
                "sim_steps_per_control",
                "target_control_frequency",
            }
        },
        "physics": config["physics"],
        "max_episode_steps": max_episode_steps,
    }
    if integration is not None:
        signature["task_program"] = {
            "integration": integration.integration_fingerprint,
            "program": program_identity,
            "execution": config["task_program"].get("execution", "expert"),
            "action_owners": config["task_program"].get("action_owners"),
        }
    signature["manager_order"] = {
        name: list(config["env"].get(name, {}))
        for name in ("events", "observations", "rewards", "actions")
    }
    signature["condition_order"] = {
        name: list(config["rl_task"].get(name, {}))
        for name in ("success", "failure", "truncation")
    }
    signature["scene"] = {
        key: config[key]
        for key in (
            "robot",
            "sensor",
            "light",
            "background",
            "visual_object",
            "rigid_object",
            "rigid_object_group",
            "rigid_constraint",
            "articulation",
            "physics_config",
        )
        if key in config
    }
    canonical_signature = _canonicalize_registration_value(signature)
    fingerprint = hashlib.sha256(
        json.dumps(canonical_signature, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    with _RL_REGISTRATION_LOCK:
        existing = REGISTERED_ENVS.get(env_id)
        if existing is not None:
            if (
                existing.cls is not EmbodiedEnv
                or getattr(existing, "_configured_rl_fingerprint", None) != fingerprint
            ):
                raise ValueError(
                    f"Configured RL environment ID {env_id!r} already has a different declaration."
                )
            if env_id not in gym_registry:
                raise RuntimeError(
                    f"Configured RL environment {env_id!r} lost its Gym registration."
                )
            return
        if env_id in gym_registry:
            raise ValueError(f"Gymnasium already owns configured RL ID {env_id!r}.")
        register_env_function(
            EmbodiedEnv,
            env_id,
            max_episode_steps=max_episode_steps,
            supports_rl=True,
            task_program_adapter_factory=(
                None if integration is None else integration.adapter_factory
            ),
        )
        REGISTERED_ENVS[env_id]._configured_rl_fingerprint = fingerprint


def config_to_cfg(
    config: dict,
    manager_modules: list | None = None,
    *,
    source_path: str | os.PathLike[str] | None = None,
    task_program_path_override: str | os.PathLike[str] | None = None,
    component_sources: Mapping[str, Mapping[str, object]] | None = None,
    evaluation_registry: PredicateRegistry | None = None,
    default_headless: bool = False,
    _register_env: bool = True,
) -> "EmbodiedEnvCfg":
    """Parser configuration file into cfgs for env initialization.

    Any config may select reusable ``environment.component``,
    ``embodiment.component``, and ``scene.component`` files before the remaining
    environment values parse. An environment component owns only reusable Gym
    and physical-scene values. A runnable deployment independently selects its
    embodiment and, when used, its Task Program components and execution
    policy. Inline ``robot``, ``sensor``, and scene fields remain valid when
    their corresponding component selector is absent. A resolved config
    containing ``task_program`` composes its semantic and policy components.
    Explicit ``task_program.execution: policy`` loads those declarations with
    complete policy action ownership and an ``rl_task``, without activating the
    expert adapter. The default expert execution remains exclusive with RL.
    Set ``enable_sensor`` to ``False`` to keep an embodiment's sensor
    declaration while skipping sensor acquisition.
    Every resolved environment explicitly owns one ``physics`` backend and an
    optional ``physics_config`` mapping whose fields must belong to that backend.
    The existing
    :class:`~embodichain.lab.gym.envs.EmbodiedEnv` class is registered under
    the config's ``id`` with the decoded integration factory.
    Re-loading an identical declaration is idempotent; an ID collision with a
    different declaration fails closed.

    Args:
        config (dict): The configuration dictionary containing an optional
            environment component plus an embodiment component or inline robot.
        evaluation_registry: Optional trusted registry for the selected rule library.
        default_headless: Fallback when neither deployment nor component sets headless.
        _register_env: Internal preflight switch; False validates without registering.
        manager_modules (list): List of module paths for dataset, event, observation, and reward managers.
            If not provided, uses default module paths.
        source_path: Optional path of the Gym configuration source file.
            Relative component paths resolve from this file's directory.
            Without it, relative paths use the current working directory.
        task_program_path_override: Optional explicit program path. This is
            selected instead of the Gym-config path and resolves from the
            process working directory.
        component_sources: Optional verified physical component snapshot passed
            to the public component resolver. Selected component files are not
            reopened; external asset resolution keeps its existing owner rules.

    Returns:
        EmbodiedEnvCfg: A configuration object for initializing the environment.
    """

    from embodichain.lab.sim.cfg import (
        RigidObjectCfg,
        VisualObjectCfg,
        MeshCfg,
        RigidObjectGroupCfg,
        ArticulationCfg,
        CableObjectCfg,
        DeformableAttachmentCfg,
        RigidConstraintCfg,
        ParticleCurveDriveCfg,
        ParticleSeamReleaseCfg,
        LightCfg,
        RenderCfg,
    )
    from embodichain.lab.sim import SimulationManagerCfg
    from embodichain.lab.visualization import VisualizationCfg, ViserServerCfg
    from embodichain.lab.sim.sensors import SensorCfg
    from embodichain.lab.gym.envs import EmbodiedEnvCfg
    from embodichain.lab.gym.envs.managers import (
        SceneEntityCfg,
        EventCfg,
        ObservationCfg,
        RewardCfg,
        ActionTermCfg,
        DatasetFunctorCfg,
    )
    from embodichain.utils import configclass
    from embodichain.data import get_data_path
    from embodichain.lab.sim.cfg.source import _asset_file_path
    from embodichain.lab.sim.shapes import CompoundShapeCfg

    def resolve_shape_paths(shape: object) -> None:
        if (
            isinstance(shape, MeshCfg)
            and isinstance(shape.fpath, (str, Path))
            and shape.fpath
        ):
            shape.fpath = get_data_path(shape.fpath)
        elif isinstance(shape, CompoundShapeCfg):
            for part in shape.parts:
                resolve_shape_paths(part.shape)

    def resolve_asset_paths(
        asset: RigidObjectCfg | VisualObjectCfg | ArticulationCfg,
    ) -> None:
        path = _asset_file_path(asset)
        if getattr(asset, "source", None) is not None:
            asset.source.file_path = get_data_path(path)
        elif isinstance(getattr(asset, "shape", None), MeshCfg) and path is not None:
            asset.shape.fpath = get_data_path(path)
        elif isinstance(asset, ArticulationCfg) and path is not None:
            asset.fpath = get_data_path(path)
        if isinstance(asset, RigidObjectCfg):
            if isinstance(asset.shape, CompoundShapeCfg):
                resolve_shape_paths(asset.shape)
            resolve_shape_paths(asset.particle_collision_shape)
            for variant in (asset.env_variants or {}).values():
                resolve_asset_paths(variant)

    def _resolve_mesh_asset_paths(obj_dict: dict[str, Any]) -> None:
        for key in ("visual_shape",):
            shape = obj_dict.get(key)
            if (
                shape is not None
                and shape.get("shape_type") == "Mesh"
                and shape.get("fpath") is not None
            ):
                shape["fpath"] = get_data_path(shape["fpath"])

    @configclass
    class ComponentCfg:
        """Configuration for env events.

        This class is used to define various events that can occur in the environment,
        """

        pass

    from embodichain.lab.gym.utils._component_composition import (
        _resolve_gym_components,
        _validate_scene_binding_targets,
        _validate_task_modes,
    )

    _validate_task_modes(
        config, program_override=task_program_path_override is not None
    )

    env_cfg = EmbodiedEnvCfg()
    if isinstance(config.get("task_program"), Mapping):
        env_cfg.task_program_execution = config["task_program"].get(
            "execution", "expert"
        )
        env_cfg.task_program_action_owners = deepcopy(
            config["task_program"].get("action_owners", {})
        )

    base_dir = (
        Path.cwd() if source_path is None else Path(source_path).expanduser().parent
    )
    component_resolution = _resolve_gym_components(
        config, base_dir=base_dir, component_sources=component_sources
    )
    config = component_resolution.config
    if "objective" in config:
        from embodichain.lab.gym.envs.objectives.config import load_objective_component

        env_cfg.objective = load_objective_component(
            config["objective"], base_dir=base_dir
        )

    physics_backend = _declared_physics_backend(config)
    physics_cfg = _physics_cfg_from_dict(
        physics_backend, config.get("physics_config", {})
    )

    # Check required fields after reusable task expansion.
    required_keys = ["id", "env"]
    for key in required_keys:
        if key not in config:
            log_error(f"Missing required config key: {key}")

    configured_task_program_integration = None
    configured_task_program_deployment = None
    task_program_path_text = None
    if task_program_path_override is not None:
        if not isinstance(task_program_path_override, (str, os.PathLike)):
            raise TypeError("task_program_path must be a string or path.")
        task_program_path_text = os.fspath(task_program_path_override)
        if not task_program_path_text or (
            task_program_path_text != task_program_path_text.strip()
        ):
            raise ValueError(
                "task_program_path must be a non-empty string without outer whitespace."
            )
    if "task_program" in config:
        if not component_resolution.embodiment_selected:
            raise ValueError(
                "A configured Task Program environment must declare "
                "embodiment.component."
            )
        if component_resolution.embodiment_skill_profile is None:
            raise ValueError(
                "A configured Task Program embodiment component must declare "
                "skill_profile metadata."
            )
        if not component_resolution.scene_selected:
            raise ValueError(
                "A configured Task Program deployment must declare a physical "
                "environment."
            )
        if component_resolution.scene_config is None:
            raise ValueError(
                "A configured Task Program deployment must resolve a physical "
                "environment."
            )
        from embodichain.lab.task_program.integrations._configured_composition import (
            _load_configured_task_program_deployment,
        )

        program_selectors = deepcopy(config["task_program"])
        if task_program_path_text is not None:
            program_selectors["program"] = str(
                Path(task_program_path_text).expanduser().resolve()
            )
        deployment = _load_configured_task_program_deployment(
            task_program=program_selectors,
            skill_profile=component_resolution.embodiment_skill_profile,
            evaluation=component_resolution.evaluation,
            evaluation_registry=evaluation_registry,
            base_dir=base_dir,
        )
        from embodichain.lab.task_program.integrations.demo_skill import (
            _ConfiguredDemoSkillSource,
        )

        if (
            any(
                isinstance(source, _ConfiguredDemoSkillSource)
                for source in deployment.integration.adapter_factory.nominal_motion_sources
            )
            and config.get("num_envs", 1) != 1
        ):
            raise ValueError("configured Demo Skills require num_envs == 1")
        _validate_scene_binding_targets(
            deployment.scene_binding,
            simulation=component_resolution.scene_config,
            usd_scene_inventory=component_resolution.usd_scene_inventory,
        )
        configured_task_program_deployment = deployment
        configured_task_program_integration = deployment.integration

    elif "robot" not in config:
        log_error("Missing required config key: robot")

    if "acceptance" in config:
        raise ValueError("Use evaluation.component for measured final rules.")
    if "replay" in config:
        from embodichain.lab.gym.utils._replay import _decode_authored_joint_stream

        env_cfg.replay = _decode_authored_joint_stream(
            config["replay"], base_dir=base_dir
        )
    if "replay_surface" in config:
        from embodichain.lab.gym.envs._physical_replay import _load_replay_surface

        if env_cfg.replay is None:
            raise ValueError("replay_surface requires explicit simulation.replay.")
        env_cfg.replay_surface = _load_replay_surface(config["replay_surface"])
    if env_cfg.objective is not None and env_cfg.objective.condition is not None:
        from embodichain.lab.gym.envs.objectives.ordered_placement import (
            _objective_fields,
            _objective_rule,
        )

        registration = getattr(
            configured_task_program_integration, "registration", None
        )
        rule = _objective_rule(
            env_cfg.objective,
            getattr(registration, "evaluation_conditions", {}),
        )
        _objective_fields(env_cfg.objective.object_uid, rule)

    if configured_task_program_deployment is not None:
        env_cfg.task_program = configured_task_program_deployment.load_program()
    elif task_program_path_text is not None:
        from embodichain.lab.gym.utils.registration import get_env_spec
        from embodichain.lab.task_program.language.loader import (
            load_task_program,
        )

        registration = get_env_spec(config["id"]).task_program_registration
        if registration is not None:
            registration.assert_unchanged()
        task_program = load_task_program(
            task_program_path_text,
            validation_context=None if registration is None else registration.catalog,
        )
        if registration is not None:
            registration.catalog.preflight(task_program)
        env_cfg.task_program = task_program

    env_cfg.max_episode_steps = config.get(
        "max_episode_steps", _DEFAULT_MAX_EPISODE_STEPS
    )
    env_cfg.num_envs = config.get("num_envs", 1)
    env_cfg.seed = config.get("seed", None)
    env_cfg.enable_sensor = config.get("enable_sensor", True)
    from embodichain.lab.sim.cfg import UsdImportCfg

    env_cfg.usd_scene = (
        UsdImportCfg.from_dict(config["usd_scene"]) if "usd_scene" in config else None
    )
    # Resource exporters need the owner of relative references after component
    # expansion. Keep this runtime metadata out of the saved deployment.
    env_cfg.__env_owner_dir__ = component_resolution.env_owner_dir
    env_cfg._usd_scene_inventory = component_resolution.usd_scene_inventory
    env_cfg.enable_ground_plane = config.get("enable_ground_plane")
    if (
        env_cfg.enable_ground_plane is not None
        and type(env_cfg.enable_ground_plane) is not bool
    ):
        raise TypeError("enable_ground_plane must be a bool or None.")
    ground_plane_visible = config.get("ground_plane_visible")
    if ground_plane_visible is not None and type(ground_plane_visible) is not bool:
        raise TypeError("ground_plane_visible must be a bool or None.")
    env_cfg.ground_plane_visible = ground_plane_visible

    render_config = deepcopy(config.get("render_cfg", {}))
    if "renderer" in config:
        # Keep the existing flat renderer option as the command-line override.
        render_config["renderer"] = config["renderer"]

    visualization_config = deepcopy(config.get("visualization", {}))
    legacy_server_config = visualization_config.pop("server", None)
    viser_server_config = visualization_config.pop(
        "viser_server",
        legacy_server_config if legacy_server_config is not None else {},
    )
    if isinstance(viser_server_config, ViserServerCfg):
        viser_server = viser_server_config
    else:
        viser_server = ViserServerCfg(**viser_server_config)

    env_cfg.sim_cfg = SimulationManagerCfg(
        enable_ground_plane=(
            env_cfg.usd_scene is None
            if env_cfg.enable_ground_plane is None
            else env_cfg.enable_ground_plane
        ),
        startup_summary=config.get("startup_summary", "compact"),
        dexsim_startup_info=config.get("dexsim_startup_info", False),
        scene_node_capacity=config.get("scene_node_capacity"),
        headless=config.get("headless", default_headless),
        web=config.get("web", False),
        enable_entity_gizmo=config.get("enable_entity_gizmo", True),
        robot_ik_gizmo=config.get("robot_ik_gizmo", {}),
        device=config.get("device"),
        render_cfg=RenderCfg.from_dict(render_config),
        gpu_id=config.get("gpu_id", 0),
        arena_space=config.get("arena_space", 5.0),
        physics_cfg=physics_cfg,
        visualization=VisualizationCfg(
            **visualization_config,
            viser_server=viser_server,
        ),
    )

    robots = _robot_declarations(config["robot"])
    for robot in robots:
        robot.enable_sensor = env_cfg.enable_sensor
        if getattr(robot, "source", None) is not None:
            resolve_asset_paths(robot)
    env_cfg.robot, *env_cfg.additional_robots = robots

    # Parse source-neutral expert trajectory settings owned by the environment.
    # Keep this under ``env`` so deployment configs do not duplicate runtime
    # fields at the top level.
    if "expert_trajectory" in config.get("env", {}):
        from embodichain.lab.gym.envs.expert_trajectory import ExpertTrajectoryCfg

        env_cfg.expert_trajectory = ExpertTrajectoryCfg(
            **config["env"]["expert_trajectory"]
        )

    # parser sensor config
    env_cfg.sensor = [SensorCfg.from_dict(s) for s in config.get("sensor", [])]
    _collect_sensor_cfgs(
        None, [*env_cfg.sensor, *(s for r in robots for s in getattr(r, "sensors", ()))]
    )

    # parser light config
    if "light" in config:
        env_cfg.light = EmbodiedEnvCfg.EnvLightCfg()
        env_cfg.light.direct = [
            LightCfg.from_dict(light) for light in config["light"].get("direct", [])
        ]
        env_cfg.light.indirect = config["light"].get("indirect", None)

    # Fluids use one typed declaration path for inline and component scenes.
    from embodichain.lab.sim.cfg import (
        FluidObjectCfg,
        SurfaceDeformableObjectCfg,
        VolumeDeformableObjectCfg,
    )

    env_cfg.fluid_object = [
        FluidObjectCfg.from_dict(item) for item in config.get("fluid_object", [])
    ]
    deformable_types = {
        "volume": VolumeDeformableObjectCfg,
        "surface": SurfaceDeformableObjectCfg,
    }
    for item in config.get("deformable_object", []):
        kind = item.get("deformable_type", "volume")
        if kind not in deformable_types:
            raise ValueError(f"Unknown deformable object type {kind!r}.")
        deformable = deformable_types[kind].from_dict(item)
        if deformable.source is not None:
            deformable.source.file_path = get_data_path(deformable.source.file_path)
        model = deformable.model or deformable
        resolve_shape_paths(getattr(model, "shape", None))
        resolve_shape_paths(getattr(model, "visual_shape", None))
        env_cfg.deformable_object.append(deformable)
    env_cfg.rigid_constraint = [
        RigidConstraintCfg(**item) for item in config.get("rigid_constraint", ())
    ]
    for constraint in env_cfg.rigid_constraint:
        constraint.validate()
    env_cfg.deformable_attachment = [
        DeformableAttachmentCfg(**item)
        for item in config.get("deformable_attachment", ())
    ]
    env_cfg.particle_seam_release = [
        ParticleSeamReleaseCfg(**item)
        for item in config.get("particle_seam_release", ())
    ]
    env_cfg.particle_curve_drive = [
        ParticleCurveDriveCfg(**item) for item in config.get("particle_curve_drive", ())
    ]
    if "mpm_metrics" in config:
        from embodichain.lab.gym.envs.task_program._material_points import (
            _decode_metrics,
        )
        from embodichain.lab.sim.cfg.deformable import MaterialPointModelCfg

        env_cfg.mpm_metrics = _decode_metrics(
            config["mpm_metrics"],
            uids={
                asset.uid
                for asset in env_cfg.deformable_object
                if isinstance(asset.model, MaterialPointModelCfg)
            },
        )
    for visual_dict in config.get("visual_object", []):
        visual = VisualObjectCfg.from_dict(visual_dict)
        resolve_asset_paths(visual)
        env_cfg.visual_object.append(visual)

    # parser background objects config
    if "background" in config:
        for obj_dict in config["background"]:
            _resolve_mesh_asset_paths(obj_dict)
            # Set to static object if not specified.
            obj_dict["body_type"] = (
                "static" if "body_type" not in obj_dict else obj_dict["body_type"]
            )
            cfg = RigidObjectCfg.from_dict(obj_dict)
            resolve_asset_paths(cfg)
            env_cfg.background.append(cfg)

    # parser scene objects config
    if "rigid_object" in config:
        for obj_dict in config["rigid_object"]:
            _resolve_mesh_asset_paths(obj_dict)
            cfg = RigidObjectCfg.from_dict(obj_dict)
            resolve_asset_paths(cfg)
            env_cfg.rigid_object.append(cfg)

    if "rigid_object_group" in config:
        for obj_dict in config["rigid_object_group"]:
            if "folder_path" in obj_dict:
                obj_dict["folder_path"] = get_data_path(obj_dict["folder_path"])
            for rigid_obj in obj_dict["rigid_objects"].values():
                _resolve_mesh_asset_paths(rigid_obj)
            cfg = RigidObjectGroupCfg.from_dict(obj_dict)
            for member in cfg.rigid_objects.values():
                resolve_asset_paths(member)
            env_cfg.rigid_object_group.append(cfg)

    if "articulation" in config:
        for obj_dict in config["articulation"]:
            cfg = ArticulationCfg.from_dict(obj_dict)
            resolve_asset_paths(cfg)
            env_cfg.articulation.append(cfg)

    env_cfg.cable_object = []
    for value in config.get("cable_object", []):
        cable = CableObjectCfg.from_dict(value)
        if (
            isinstance(cable.visual_shape, MeshCfg)
            and cable.visual_shape.fpath is not None
        ):
            cable.visual_shape.fpath = get_data_path(cable.visual_shape.fpath)
        env_cfg.cable_object.append(cable)

    if "differentiation" in config["env"]:
        from embodichain.lab.differentiation import DifferentiationCfg

        block = config["env"]["differentiation"]
        if not isinstance(block, Mapping):
            raise TypeError("env.differentiation must be a mapping.")
        if "rl_task" in config or "task_program" in config:
            raise ValueError(
                "env.differentiation requires a registered DifferentiableEnv task."
            )
        env_cfg.differentiation = DifferentiationCfg(**block)
        env_cfg.differentiation.validate()

    env_cfg.control_parts = config["env"].get("control_parts", None)
    env_cfg.sim_steps_per_control = config["env"].get("sim_steps_per_control", 4)
    ignore_terminations = config["env"].get(
        "ignore_terminations", env_cfg.ignore_terminations
    )
    if type(ignore_terminations) is not bool:
        raise TypeError("env.ignore_terminations must be a bool.")
    env_cfg.ignore_terminations = ignore_terminations
    episode_context_in_info = config["env"].get(
        "episode_context_in_info", env_cfg.episode_context_in_info
    )
    if type(episode_context_in_info) is not bool:
        raise TypeError("env.episode_context_in_info must be a bool.")
    env_cfg.episode_context_in_info = episode_context_in_info
    record_episode_outcomes = config["env"].get(
        "record_episode_outcomes", env_cfg.record_episode_outcomes
    )
    if (
        record_episode_outcomes is not None
        and type(record_episode_outcomes) is not bool
    ):
        raise TypeError("env.record_episode_outcomes must be a bool or None.")
    env_cfg.record_episode_outcomes = record_episode_outcomes
    task_instruction = config["env"].get("task_instruction")
    if task_instruction is not None and (
        type(task_instruction) is not str
        or not task_instruction
        or task_instruction != task_instruction.strip()
    ):
        raise ValueError(
            "env.task_instruction must be a non-empty string without outer whitespace or None."
        )
    env_cfg.task_instruction = task_instruction
    env_cfg.target_control_frequency = config["env"].get(
        "target_control_frequency", None
    )
    env_cfg.extensions = deepcopy(config.get("env", {}).get("extensions", {}))
    from embodichain.lab.gym.envs.managers.cfg import FunctorCfg

    for name in ("scene_preparation", "resource_export"):
        declaration = config["env"].get(name)
        if declaration is not None:
            if not isinstance(declaration, dict):
                raise TypeError(f"env.{name} must be a functor mapping.")
            operation = FunctorCfg(**deepcopy(declaration))
            operation.validate()
            setattr(env_cfg, name, operation)

    # Initialize manager_modules with defaults + registered extensions
    default_manager_modules = get_manager_modules().copy()

    # Extend with user-provided modules, skipping duplicates
    if manager_modules is not None:
        for module in manager_modules:
            if module not in default_manager_modules:
                default_manager_modules.append(module)

    manager_modules = default_manager_modules

    env_cfg.dataset = ComponentCfg()
    if "dataset" in config["env"]:
        for dataset_name, dataset_params in config["env"]["dataset"].items():
            dataset_params_modified = deepcopy(dataset_params)

            # Check if this is a functor configuration (has "func" field) or a plain config
            if "func" in dataset_params:
                # Find the function from multiple modules using the utility function
                dataset_func = find_function_from_modules(
                    dataset_params["func"],
                    manager_modules,
                    raise_if_not_found=True,
                )

                from embodichain.lab.gym.envs.managers import DatasetFunctorCfg

                dataset = DatasetFunctorCfg(
                    func=dataset_func,
                    mode=dataset_params_modified["mode"],
                    save_failed_episodes=dataset_params_modified.get(
                        "save_failed_episodes", False
                    ),
                    params=dataset_params_modified["params"],
                )

                setattr(env_cfg.dataset, dataset_name, dataset)
            else:
                # Plain configuration (e.g., robot_meta), set directly
                setattr(env_cfg.dataset, dataset_name, dataset_params_modified)

    env_cfg.events = ComponentCfg()
    if "events" in config["env"]:
        # parser env events config
        for event_name, event_params in config["env"]["events"].items():
            event_params_modified = deepcopy(event_params)
            for key in ("entity_cfg", "reference_entity_cfg"):
                if key in event_params["params"]:
                    event_params_modified["params"][key] = SceneEntityCfg(
                        **event_params_modified["params"][key]
                    )
            if "entity_cfgs" in event_params["params"]:
                entity_cfgs = [
                    SceneEntityCfg(**cfg)
                    for cfg in event_params_modified["params"]["entity_cfgs"]
                ]
                event_params_modified["params"]["entity_cfgs"] = entity_cfgs

            # Find the function from multiple modules using the utility function
            event_func = find_function_from_modules(
                event_params["func"], manager_modules, raise_if_not_found=True
            )
            interval_step = event_params_modified.get("interval_step", 10)

            event = EventCfg(
                func=event_func,
                mode=event_params_modified["mode"],
                params=event_params_modified["params"],
                interval_step=interval_step,
                is_global=event_params_modified.get("is_global", False),
            )
            setattr(env_cfg.events, event_name, event)

    env_cfg.observations = ComponentCfg()
    if "observations" in config["env"]:
        for obs_name, obs_params in config["env"]["observations"].items():
            obs_params_modified = deepcopy(obs_params)

            if "entity_cfg" in obs_params["params"]:
                entity_cfg = SceneEntityCfg(
                    **obs_params_modified["params"]["entity_cfg"]
                )
                obs_params_modified["params"]["entity_cfg"] = entity_cfg

            if "entity_cfgs" in obs_params_modified["params"]:
                obs_params_modified["params"]["entity_cfgs"] = [
                    SceneEntityCfg(**item)
                    for item in obs_params_modified["params"]["entity_cfgs"]
                ]

            # Find the function from multiple modules using the utility function
            obs_func = find_function_from_modules(
                obs_params["func"],
                manager_modules,
                raise_if_not_found=True,
            )

            consumers = obs_params_modified.get("consumers", ("policy",))
            if (
                not isinstance(consumers, (list, tuple))
                or not consumers
                or any(
                    not isinstance(value, str) or value not in {"policy", "recording"}
                    for value in consumers
                )
                or len(set(consumers)) != len(consumers)
            ):
                raise ValueError(f"Invalid observation consumers for {obs_name!r}.")
            if obs_params_modified["mode"] == "modify" and tuple(consumers) != (
                "policy",
            ):
                raise ValueError("Modify functors apply only to policy observations.")
            observation = ObservationCfg(
                func=obs_func,
                mode=obs_params_modified["mode"],
                name=obs_params_modified["name"],
                params=obs_params_modified["params"],
                consumers=tuple(consumers),
                extra=deepcopy(obs_params_modified.get("extra", {})),
            )

            setattr(env_cfg.observations, obs_name, observation)

    env_cfg.rewards = ComponentCfg()
    if "rewards" in config["env"]:
        for reward_name, reward_params in config["env"]["rewards"].items():
            reward_params_modified = deepcopy(reward_params)

            # Handle entity_cfg parameters
            for param_key in [
                "entity_cfg",
                "source_entity_cfg",
                "target_entity_cfg",
                "end_effector_cfg",
                "object_cfg",
                "goal_cfg",
                "reference_entity_cfg",
            ]:
                if param_key in reward_params["params"]:
                    entity_cfg = SceneEntityCfg(
                        **reward_params_modified["params"][param_key]
                    )
                    reward_params_modified["params"][param_key] = entity_cfg

            # Find the function from multiple modules using the utility function
            reward_func = find_function_from_modules(
                reward_params["func"],
                manager_modules,
                raise_if_not_found=True,
            )

            reward = RewardCfg(
                func=reward_func,
                mode=reward_params_modified["mode"],
                weight=float(reward_params_modified.get("weight", 1.0)),
                params=reward_params_modified["params"],
            )

            setattr(env_cfg.rewards, reward_name, reward)

    # parse actions config (ActionManager)
    env_cfg.actions = None
    env_config = config["env"]
    if "actions" in env_config:
        env_cfg.actions = ComponentCfg()
        for term_name, term_params in env_config["actions"].items():
            if "mode" in term_params:
                raise ValueError(
                    f"Action term {term_name!r} uses removed field 'mode'; "
                    "action terms now process and apply in configuration order."
                )
            if term_params.get("contract") is not None and "func" in term_params:
                raise ValueError(
                    f"Action term {term_name!r} cannot declare both 'func' and "
                    "'contract'; choose one action declaration."
                )
            term_contract = term_params.get("contract")
            term_class_name = term_params.get("func")
            is_legacy_default_position = term_class_name == "DefaultJointPositionTerm"
            if term_contract is None and isinstance(term_class_name, str):
                term_contract = _LEGACY_ACTION_CONTRACTS.get(term_class_name)
            if term_contract is not None:
                if not isinstance(term_contract, str):
                    raise TypeError(
                        f"Action term {term_name!r} contract must be a string."
                    )
                from embodichain.lab.gym.envs.managers.actions import (
                    resolve_action_contract,
                )

                term_func = resolve_action_contract(term_contract)
            else:
                if not isinstance(term_class_name, str):
                    raise ValueError(
                        f"Action term {term_name!r} must declare a contract or "
                        "implementation class."
                    )
                if term_class_name.endswith("Term"):
                    raise ValueError(
                        f"Action term {term_name!r} uses removed class "
                        f"{term_class_name!r}; declare a stable action contract "
                        "or use the new *Action protocol and naming."
                    )
                term_func = find_function_from_modules(
                    term_class_name,
                    manager_modules,
                    raise_if_not_found=True,
                )
            term_params_modified = deepcopy(term_params)
            term_params_modified.pop("contract", None)
            term_params_modified.pop("func", None)
            if is_legacy_default_position:
                legacy_params = term_params_modified.get("params", {})
                if not isinstance(legacy_params, dict):
                    raise TypeError(
                        f"Action term {term_name!r} params must be a mapping."
                    )
                # The removed term treated an omitted or null clip as unbounded.
                # Preserve that behavior when loading persisted policy snapshots.
                legacy_params.setdefault("clip", None)
                term_params_modified["params"] = legacy_params
            action_term = ActionTermCfg(
                func=term_func,
                params=term_params_modified.get("params", {}),
                contract=term_contract,
            )
            setattr(env_cfg.actions, term_name, action_term)

    if "rl_task" in config:
        env_cfg.rl_task = _decode_rl_task(config["rl_task"], manager_modules)
        if env_cfg.rl_task.skill is not None:
            if env_cfg.task_program is not None:
                raise ValueError(
                    "Standalone skill and Task Program targets are mutually exclusive"
                )
            if env_cfg.rl_task.reward_composition is None:
                raise ValueError(
                    "Standalone skill requires reward_composition with an explicit discount"
                )
        program_rewards = getattr(env_cfg.task_program, "rewards", None)
        if program_rewards is not None:
            combined = deepcopy(program_rewards)
            combined.update(env_cfg.rl_task.reward_composition or {})
            # Declarative snapshots store sequences as tuples.
            if "skills" in combined:
                combined["skills"] = list(combined["skills"])
            env_cfg.rl_task.reward_composition = combined
            config["rl_task"]["reward_composition"] = deepcopy(combined)
        if env_cfg.rl_task.reward_composition is not None:
            if env_cfg.ignore_terminations:
                raise ValueError(
                    "Composed rewards require active termination on invalid measurements"
                )
            from embodichain.lab.gym.envs.managers.reward_composition import (
                _bind_skill_objectives,
            )

            _bind_skill_objectives(env_cfg)
            from embodichain.lab.gym.envs.managers.reward_composition import (
                compose_reward_terms,
            )

            generated = compose_reward_terms(
                env_cfg.rl_task.reward_composition,
                program=env_cfg.task_program is not None,
            )
            from embodichain.lab.gym.envs.managers.reward_composition import (
                _add_common_rewards,
            )
            from embodichain.lab.task_program.integrations.progress import (
                _policy_stages,
            )
            from embodichain.lab.gym.envs.managers.skill_objective import (
                _program_objective_conditions,
            )

            stages = (
                ()
                if env_cfg.task_program is None
                else _policy_stages(
                    configured_task_program_integration.registration.catalog.preflight(
                        env_cfg.task_program, strict_contracts=True
                    ),
                    _program_objective_conditions(env_cfg),
                )
            )
            _add_common_rewards(env_cfg, generated, stages)
            if any(
                term.mode != "add"
                for term in vars(env_cfg.rewards).values()
                if isinstance(term, RewardCfg)
            ):
                raise ValueError(
                    "Automatic reward composition requires additive rewards"
                )
            for name, term in generated.items():
                if hasattr(env_cfg.rewards, name):
                    raise ValueError(f"Duplicate generated reward {name!r}")
                setattr(env_cfg.rewards, name, term)

        target_keys = {
            cfg.params["target_pose_key"]
            for group in ("success", "failure", "truncation")
            for cfg in getattr(env_cfg.rl_task, group).values()
            if "target_pose_key" in cfg.params
        }
        for event in config["env"].get("events", {}).values():
            if (
                event.get("params", {}).get("store_key", "target_pose") in target_keys
                and event.get("func") == "randomize_target_pose"
                and event.get("mode") != "reset"
            ):
                raise ValueError(
                    "Configured RL virtual targets must be sampled in reset mode."
                )
        if env_cfg.task_program_execution == "policy":
            from embodichain.lab.task_program.integrations.progress import (
                _validate_policy_deployment,
            )
            from embodichain.lab.task_program.integrations import (
                task_program_fingerprint,
            )

            compiled_policy_program = _validate_policy_deployment(
                env_cfg, configured_task_program_integration.registration
            )
            if _register_env:
                _register_configured_rl(
                    config,
                    env_cfg.max_episode_steps,
                    integration=configured_task_program_integration,
                    program_identity=task_program_fingerprint(compiled_policy_program),
                )
        elif _register_env:
            _register_configured_rl(config, env_cfg.max_episode_steps)

    if (
        _register_env
        and configured_task_program_integration is not None
        and "rl_task" not in config
    ):
        from embodichain.lab.gym.envs.task_program.registration import (
            _register_configured_task_program_integration,
        )

        _register_configured_task_program_integration(
            config["id"],
            configured_task_program_integration,
            max_episode_steps=env_cfg.max_episode_steps,
        )

    if env_cfg.differentiation is not None:
        # Empty decoder containers carry no manager operations.
        for key in ("actions", "events", "observations", "rewards", "dataset"):
            group = getattr(env_cfg, key)
            if isinstance(group, ComponentCfg) and not vars(group):
                setattr(env_cfg, key, None)
    return env_cfg


def map_qpos_to_eef_pose(
    robot: Robot, qpos: torch.Tensor, control_parts: List[str]
) -> Dict[str, torch.Tensor]:
    """Map qpos to end-effector pose.

    Note:
        The computed eef pose will be in the base frame of the control part.

    Args:
        robot (Robot): The robot instance.
        qpos (torch.Tensor): The qpos tensor of shape (N, num_joints).
        control_parts (List[str]): List of control part names.
        to_dict (bool): Whether to return the result as a dictionary.

    Returns:
        Dict[str, torch.Tensor]: A dictionary containing the end-effector poses for each control part.
    """

    eef_pose_dict = {}
    for i, name in enumerate(control_parts):
        eef_pose = torch.zeros(
            (qpos.shape[0], 9), dtype=torch.float32, device=qpos.device
        )

        # TODO: need to be configurable.
        control_ids = robot.get_joint_ids(name)
        current_qpos = qpos[:, control_ids]
        part_eef_pose = (
            robot.pk_serial_chain[name]
            .forward_kinematics(current_qpos, end_only=True)
            .get_matrix()
        )

        eef_pose[:, :3] = part_eef_pose[:, :3, 3]
        eef_pose[:, 3:6] = part_eef_pose[:, :3, 0]
        eef_pose[:, 6:9] = part_eef_pose[:, :3, 1]

        eef_pose_dict[name] = eef_pose

    return eef_pose_dict


def fetch_data_from_dict(
    data_dict: Dict[str, Union[Any, Dict[str, Any]]], name: str
) -> Any:
    """Fetch data from a nested dictionary using a '/' separated key.

    Args:
        data_dict (Dict[str, Union[Any, Dict[str, Any]]]): The nested dictionary to fetch data from.
        name (str): The '/' separated key string.

    Returns:
        Any: The fetched data.

    Raises:
        KeyError: If the specified key does not exist in the dictionary.
    """
    keys = name.split("/")
    current_data = data_dict

    for key in keys:
        if key in current_data:
            current_data = current_data[key]
        else:
            raise KeyError(f"Key '{key}' not found in the dictionary.")

    return current_data


def assign_data_to_dict(data_dict: TensorDict, name: str, value: Any) -> None:
    """Assign data to a TensorDict using a '/' separated key.
    Missing intermediate TensorDicts will be created automatically.

    Args:
        data_dict (TensorDict): The TensorDict to assign data to.
        name (str): The '/' separated key string.
        value (Any): The value to assign.
    """
    keys = name.split("/")
    current_data = data_dict
    batch_size = current_data.batch_size

    for key in keys[:-1]:
        if key not in current_data or not isinstance(current_data.get(key), TensorDict):
            current_data[key] = TensorDict(
                {}, batch_size=current_data.batch_size, device=current_data.device
            )
        current_data = current_data[key]

    last_key = keys[-1]
    current_data.batch_size = batch_size  # Ensure the batch size is consistent
    current_data[last_key] = value


def add_env_launcher_args_to_parser(
    parser: argparse.ArgumentParser,
    *,
    require_gym_config: bool = False,
) -> None:
    """Add common environment launcher arguments to an existing argparse parser.

    This function adds the following arguments to the provided parser:
        --num_envs: Number of environments to run in parallel (default: 1)
        --seed: Task-environment seed. The task config is used when omitted.
        --device: Runtime device override. When omitted, the selected backend
            supplies its own default (CPU for Default, CUDA for Newton).
        --headless: Whether to perform the simulation in headless mode (default: False)
        --renderer: Renderer backend to use for the simulation. Options are 'hybrid', 'fast-rt', and 'rt'. (default: 'hybrid')
        --physics: Physics backend configuration to use. Options are 'default' and 'newton'. (default: 'default')
        --gpu_id: The GPU ID to use for the simulation (default: 0)
        --gym_config: Path to gym config file (default: '')
        --action_config: Path to action config file (default: None)
        --preview: Whether to preview the environment after launching (default: False)
        --filter_visual_rand: Whether to filter out visual randomization (default: False)
        --filter_dataset_saving: Whether to filter out dataset saving (default: False)
        --disable_sensor: Whether to skip configured sensor acquisition (default: False)
        --viser: Whether to expose the environment through Viser (default: False)
        --viser-*: Viser server, update-rate, and environment selection options

    Note:
        1. In preview mode, the environment will be launched and keep running in a loop for user interaction.

    Args:
        parser: The parser to which arguments will be added.
        require_gym_config: Whether ``--gym_config`` is required. Environment
            runners should enable this to preserve omitted config overrides.
            Standalone simulation scripts should instead use
            :func:`embodichain.cli.sim.add_sim_args_to_parser`.
    """
    from embodichain.cli.sim import add_sim_args_to_parser, add_seed_arg_to_parser

    add_sim_args_to_parser(parser)
    add_seed_arg_to_parser(parser, default=None, scope="task environment")
    if require_gym_config:
        parser.set_defaults(
            num_envs=None,
            device=None,
            headless=None,
            renderer=None,
            physics=None,
            arena_space=None,
            gpu_id=None,
        )

    parser.add_argument(
        "--gym_config",
        "--gym-config",
        type=str,
        help="Path to gym config file (.json, .yaml, or .yml).",
        default="",
        required=require_gym_config,
    )
    parser.add_argument(
        "--action_config",
        type=str,
        help="Path to action config file (.json, .yaml, or .yml).",
        default=None,
    )
    parser.add_argument(
        "--preview",
        help="Whether to preview the environment after launching.",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--filter_visual_rand",
        help="Whether to filter out visual randomization.",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--filter_dataset_saving",
        "--filter-dataset-saving",
        help="Whether to filter out dataset saving.",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--disable_sensor",
        "--disable-sensor",
        dest="disable_sensor",
        help=(
            "Disable configured sensor acquisition. Sensors declared by an "
            "embodiment are not instantiated."
        ),
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--max_episodes",
        help="Override the max_episodes value from the gym config.",
        default=None,
        type=int,
    )
    parser.add_argument(
        "--record_trajectory",
        "--record-trajectory",
        help="Whether to record per-object kinematic trajectories (for replay). "
        "Episodes auto-save to --trajectory_save_dir (or "
        "~/.cache/embodichain_data/trajectories/<run_id>/ by default).",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--trajectory_save_dir",
        "--trajectory-save-dir",
        help="Directory for auto-saved trajectories (default: "
        "~/.cache/embodichain_data/trajectories/<run_id>/).",
        default=None,
        type=str,
    )
    parser.add_argument(
        "--profile",
        help="Enable per-section time profiling of reset/step (prints a report "
        "on env.close()).",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--profile_output",
        help="If set, also dump the profiling report as JSON to this path on "
        "env.close().",
        default=None,
        type=str,
    )


def merge_args_with_gym_config(args: argparse.Namespace, gym_config: dict) -> dict:
    """Merge command-line arguments with gym configuration.

    Command-line arguments override runtime values in the Gym configuration.
    The physics backend is file-owned and cannot be changed by the launcher.

    Args:
        args (argparse.Namespace): The parsed command-line arguments.
        gym_config (dict): The original gym configuration dictionary.

    Returns:
        dict: The merged gym configuration dictionary.
    """
    merged_config = deepcopy(gym_config)
    configured_physics = _declared_physics_backend(merged_config)
    if args.num_envs is not None:
        merged_config["num_envs"] = args.num_envs
    if getattr(args, "seed", None) is not None:
        merged_config["seed"] = args.seed
    if args.device is not None:
        merged_config["device"] = args.device
    viser_enabled = bool(getattr(args, "viser", False))
    web_enabled = bool(getattr(args, "web", False))
    if web_enabled and viser_enabled:
        raise ValueError("--web and --viser are mutually exclusive.")
    if args.headless is not None or viser_enabled or web_enabled:
        merged_config["headless"] = bool(args.headless or viser_enabled or web_enabled)
    if web_enabled:
        merged_config["web"] = True
    if web_enabled or (
        not viser_enabled
        and (
            merged_config.get("web", False)
            or merged_config.get("visualization", {}).get("backend") == "dexsim-web"
        )
    ):
        visualization = deepcopy(merged_config.get("visualization", {}))
        if web_enabled:
            visualization.update(backend="dexsim-web", allow_commands=False)
        web = deepcopy(visualization.get("web", {}))
        for name in ("port", "fps"):
            value = getattr(args, f"web_{name}", None)
            if value is not None:
                web[name] = value
        visualization["web"] = web
        merged_config["visualization"] = visualization
    if args.renderer is not None:
        merged_config["renderer"] = args.renderer
    requested_physics = getattr(args, "physics", None)
    if requested_physics is not None and requested_physics != configured_physics:
        raise ValueError(
            f"Gym config declares physics={configured_physics!r}; "
            f"--physics={requested_physics!r} cannot override a file-owned "
            "backend. Select a Gym config for the requested backend."
        )
    if args.gpu_id is not None:
        merged_config["gpu_id"] = args.gpu_id
    if args.arena_space is not None:
        merged_config["arena_space"] = args.arena_space
    if args.max_episodes is not None:
        merged_config["max_episodes"] = args.max_episodes
    if getattr(args, "disable_sensor", False):
        merged_config["enable_sensor"] = False
    dataset_dir = getattr(args, "expansion_dataset_dir", None)
    if (
        dataset_dir is not None
        and getattr(args, "real2sim_profile", None) is None
        and "real2sim" not in merged_config
    ):
        if type(dataset_dir) is not str or not dataset_dir.strip():
            raise ValueError("--dataset-dir must be a nonempty path")
        env_config = merged_config.get("env")
        if not isinstance(env_config, Mapping):
            raise ValueError("--dataset-dir requires an env.dataset configuration")
        datasets = env_config.get("dataset")
        if not isinstance(datasets, Mapping) or not datasets:
            raise ValueError("--dataset-dir requires at least one dataset manager")
        updated_datasets = deepcopy(dict(datasets))
        for dataset_name, dataset_config in updated_datasets.items():
            if not isinstance(dataset_config, Mapping):
                raise ValueError(
                    f"env.dataset.{dataset_name} must be a mapping when using "
                    "--dataset-dir"
                )
            params = deepcopy(dict(dataset_config.get("params", {})))
            params["save_path"] = dataset_dir
            dataset_config = deepcopy(dict(dataset_config))
            dataset_config["params"] = params
            updated_datasets[dataset_name] = dataset_config
        merged_config["env"] = deepcopy(dict(env_config))
        merged_config["env"]["dataset"] = updated_datasets
    if viser_enabled:
        merged_config["web"] = False
        from embodichain.lab.visualization.cli import visualization_cfg_from_args

        cli_visualization = visualization_cfg_from_args(args)
        visualization = deepcopy(merged_config.get("visualization", {}))
        visualization["backend"] = cli_visualization.backend
        visualization["scene_fps"] = cli_visualization.scene_fps
        if (
            cli_visualization.sensor_image_fps is not None
            or "sensor_image_fps" not in visualization
        ):
            visualization["sensor_image_fps"] = cli_visualization.sensor_image_fps
        visualization["soft_body_fps"] = cli_visualization.soft_body_fps
        visualization["env_ids"] = (
            None
            if cli_visualization.env_ids is None
            else list(cli_visualization.env_ids)
        )
        # Enabling the viewer must preserve a deployment's explicit read-only
        # policy, especially while an expert owns the robot drive targets.
        visualization.setdefault("allow_commands", cli_visualization.allow_commands)
        legacy_server = visualization.pop("server", {})
        viser_server = deepcopy(visualization.get("viser_server", legacy_server))
        viser_server["host"] = cli_visualization.viser_server.host
        viser_server["port"] = cli_visualization.viser_server.port
        visualization["viser_server"] = viser_server
        merged_config["visualization"] = visualization
    return merged_config


def _apply_expansion_runtime_overlay(
    config: dict[str, Any], *, base_dir: Path | None = None
) -> tuple[dict[str, Any], bool]:
    """Apply task-owned runtime values and indicate an episode limit override.

    Physical scene and backend values remain owned by the selected environment
    component. Expansion deployments may add recorder/reset managers and
    batch runtime values without maintaining a duplicate expansion-owned
    physical scene file.
    """
    expansion = config.get("expansion")
    if not isinstance(expansion, Mapping):
        return config, False
    from embodichain.lab.expansion._job_config import _load_expansion_declaration

    expansion, _ = _load_expansion_declaration(
        expansion,
        base_dir=Path.cwd() if base_dir is None else base_dir,
    )
    runtime = expansion.get("runtime")
    if runtime is None:
        return config, False
    if not isinstance(runtime, Mapping):
        raise ValueError("expansion.runtime must be a mapping")
    allowed = {
        "max_episodes",
        "max_episode_steps",
        "num_envs",
        "arena_space",
        "ground_plane_visible",
        "env",
    }
    unknown = set(runtime) - allowed
    if unknown:
        raise ValueError(
            f"expansion.runtime contains unsupported fields: {sorted(unknown)}"
        )

    def merge(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
        merged = deepcopy(dict(base))
        for key, value in patch.items():
            if isinstance(value, Mapping):
                current = merged.get(key, {})
                if not isinstance(current, Mapping):
                    raise ValueError(f"expansion.runtime.{key} cannot replace a scalar")
                merged[key] = merge(current, value)
            else:
                merged[key] = deepcopy(value)
        return merged

    resolved = deepcopy(config)
    for key in (
        "max_episodes",
        "max_episode_steps",
        "num_envs",
        "arena_space",
        "ground_plane_visible",
    ):
        if key in runtime:
            resolved[key] = deepcopy(runtime[key])
    for key in ("env",):
        if key in runtime:
            current = resolved.get(key, {})
            if not isinstance(current, Mapping) or not isinstance(
                runtime[key], Mapping
            ):
                raise ValueError(f"expansion.runtime.{key} must be a mapping")
            resolved[key] = merge(current, runtime[key])
    return resolved, "max_episode_steps" in runtime


def build_env_cfg_from_args(
    args: argparse.Namespace,
    gym_config_modifier: Callable[[dict], None] | None = None,
) -> tuple["EmbodiedEnvCfg", dict, dict]:
    """Build environment configuration from command-line arguments.

    A deployment's ``real2sim.profile`` resolves from its source directory and
    remains in the returned launcher metadata, outside ``EmbodiedEnvCfg``.

    Args:
        args (argparse.Namespace): The parsed command-line arguments.
        gym_config_modifier: Optional callback that mutates the merged gym configuration
            before it is parsed into an environment configuration.

    Returns:
        tuple[EmbodiedEnvCfg, dict, dict]: A tuple containing the environment configuration object,
            the merged gym configuration, and keyword arguments for Gymnasium
            construction, including action configuration and any episode limit override.
    """
    from embodichain.utils.config_paths import resolve_config_path
    from embodichain.utils.utility import load_config

    gym_config_source_path = resolve_config_path(args.gym_config)
    gym_config = load_config(gym_config_source_path)
    if "real2sim" in gym_config:
        binding = gym_config["real2sim"]
        if not isinstance(binding, Mapping) or set(binding) != {"profile"}:
            raise ValueError("real2sim must declare exactly one profile path")
        profile = binding["profile"]
        if not isinstance(profile, str) or not profile.strip():
            raise ValueError("real2sim.profile must be a nonempty path")
        gym_config["real2sim"] = {
            "profile": str(
                resolve_config_path(
                    profile, base_dir=gym_config_source_path.parent
                ).resolve()
            )
        }
    env_owner_dir = gym_config_source_path.parent
    if "environment" in gym_config:
        from embodichain.lab.gym.utils._component_composition import (
            _resolve_environment_component,
        )

        gym_config, env_owner_dir = _resolve_environment_component(
            gym_config,
            base_dir=gym_config_source_path.parent,
            selected_backend=getattr(args, "physics", None),
        )
    declared_step_limit = gym_config.get(
        "max_episode_steps", _DEFAULT_MAX_EPISODE_STEPS
    )
    gym_config, overrides_step_limit = _apply_expansion_runtime_overlay(
        gym_config, base_dir=gym_config_source_path.parent
    )
    gym_config = merge_args_with_gym_config(args, gym_config)
    if gym_config_modifier is not None:
        gym_config_modifier(gym_config)

    collection_config = gym_config.pop("collection", None)
    real2sim_config = gym_config.pop("real2sim", None)
    config_for_registration = gym_config
    runtime_step_limit = None
    if overrides_step_limit and (
        "task_program" in gym_config or "rl_task" in gym_config
    ):
        runtime_step_limit = gym_config.get(
            "max_episode_steps", _DEFAULT_MAX_EPISODE_STEPS
        )
        if type(runtime_step_limit) is not int or runtime_step_limit < 1:
            raise ValueError("Expansion max_episode_steps must be a positive integer.")
        # Gym's registered spec belongs to the deployment. An expansion can
        # give an individual environment instance a different time limit.
        config_for_registration = {
            **gym_config,
            "max_episode_steps": declared_step_limit,
        }
    try:
        cfg: EmbodiedEnvCfg = config_to_cfg(
            config_for_registration,
            manager_modules=get_manager_modules(),
            source_path=gym_config_source_path,
            task_program_path_override=getattr(args, "task_program", None),
        )
    finally:
        if collection_config is not None:
            gym_config["collection"] = collection_config
        if real2sim_config is not None:
            gym_config["real2sim"] = real2sim_config
    cfg.__env_owner_dir__ = env_owner_dir
    cfg.filter_visual_rand = args.filter_visual_rand
    cfg.filter_dataset_saving = args.filter_dataset_saving
    if getattr(args, "disable_sensor", False):
        cfg.enable_sensor = False
    cfg.record_trajectory = getattr(args, "record_trajectory", False)
    if getattr(args, "trajectory_save_dir", None):
        cfg.trajectory_save_dir = args.trajectory_save_dir

    if getattr(args, "profile", False):
        from embodichain.lab.gym.utils.profiler import EnvProfilerCfg

        cfg.profiler = EnvProfilerCfg(
            enable_time=True,
            output_path=getattr(args, "profile_output", None),
        )

    if args.preview:
        # In preview mode, we typically don't want to save data
        cfg.filter_dataset_saving = True
    if (
        getattr(args, "replay", False)
        and getattr(args, "replay_mode", None) == "control"
    ):
        # Interactive replay only reads recorded states. Disable dataset
        # functors before environment construction so recorders do not create
        # empty output datasets.
        cfg.filter_dataset_saving = True

    action_config = {}
    if args.action_config is not None:
        action_config = load_config(args.action_config)
        action_config["action_config"] = action_config

    if runtime_step_limit is not None and runtime_step_limit != cfg.max_episode_steps:
        cfg.max_episode_steps = runtime_step_limit
        action_config = {"max_episode_steps": runtime_step_limit, **action_config}

    return cfg, gym_config, action_config


def init_rollout_buffer_from_gym_space(
    obs_space: spaces.Space,
    action_space: spaces.Space,
    max_episode_steps: int,
    num_envs: int,
    device: Union[str, torch.device] = "cpu",
) -> TensorDict:
    """Initialize a rollout buffer based on the observation and action spaces.

    Args:
        obs_space (spaces.Space): The observation space of the environment.
        action_space (spaces.Space): The action space of the environment.
        max_episode_steps (int): The number of steps in an episode.
        num_envs (int): The number of parallel environments.

    Returns:
        TensorDict: A TensorDict containing the initialized rollout buffer with keys 'obs', 'actions' and 'rewards'.

    Note:
        Observation and action payloads are allocated without initialization.
        Only entries marked by ``valid`` may be consumed; invalid payload
        contents are unspecified. Avoiding a full image-buffer fill keeps CPU
        recording startup proportional to written frames rather than the
        configured episode capacity. Annotation and validity fields remain
        initialized independently of the payloads.
    """

    def _convert_space_dtype_to_torch_dtype(space: spaces.Space) -> torch.dtype:
        if isinstance(space, spaces.Dict):
            return {k: _convert_space_dtype_to_torch_dtype(v) for k, v in space.items()}
        elif isinstance(space, spaces.Box):
            if np.issubdtype(space.dtype, np.floating):
                return torch.float32
            elif np.issubdtype(space.dtype, np.int64):
                return torch.int64
            elif np.issubdtype(space.dtype, np.int32):
                return torch.int32
            elif np.issubdtype(space.dtype, np.uint16):
                return torch.uint16
            elif np.issubdtype(space.dtype, np.uint8):
                return torch.uint8
            elif np.issubdtype(space.dtype, np.bool_):
                return torch.bool
            else:
                log_error(f"Unsupported space dtype: {space.dtype}")
        else:
            log_error(f"Space type {type(space)} is not supported yet.")

    def _init_buffer_from_space(
        space: spaces.Space, num_envs: int
    ) -> Union[torch.Tensor, TensorDict]:
        if isinstance(space, spaces.Dict):
            return TensorDict(
                {k: _init_buffer_from_space(v, num_envs) for k, v in space.items()},
                batch_size=[num_envs],
                device=device,
            )
        elif isinstance(space, spaces.Box):
            return torch.empty(
                (num_envs, max_episode_steps, *space.shape[1:]),
                dtype=_convert_space_dtype_to_torch_dtype(space),
                device=device,
            )
        else:
            log_error(f"Space type {type(space)} is not supported yet.")

    rollout_buffer = TensorDict(
        {
            "obs": _init_buffer_from_space(obs_space, num_envs),
            "actions": _init_buffer_from_space(action_space, num_envs),
            "rewards": torch.zeros(
                (num_envs, max_episode_steps), dtype=torch.float32, device=device
            ),
            "valid": torch.zeros(
                (num_envs, max_episode_steps), dtype=torch.bool, device=device
            ),
            "episode_step": torch.full(
                (num_envs, max_episode_steps),
                -1,
                dtype=torch.int64,
                device=device,
            ),
            "segment_id": torch.full(
                (num_envs, max_episode_steps),
                -1,
                dtype=torch.int64,
                device=device,
            ),
            "segment_step": torch.full(
                (num_envs, max_episode_steps),
                -1,
                dtype=torch.int64,
                device=device,
            ),
            "segment_start": torch.zeros(
                (num_envs, max_episode_steps), dtype=torch.bool, device=device
            ),
            "segment_end": torch.zeros(
                (num_envs, max_episode_steps), dtype=torch.bool, device=device
            ),
            "segment_accepted": torch.zeros(
                (num_envs, max_episode_steps), dtype=torch.bool, device=device
            ),
            "segment_attempt_id": torch.full(
                (num_envs, max_episode_steps),
                -1,
                dtype=torch.int64,
                device=device,
            ),
            "continuity_id": torch.full(
                (num_envs, max_episode_steps),
                -1,
                dtype=torch.int64,
                device=device,
            ),
            "terminated": torch.zeros(
                (num_envs, max_episode_steps), dtype=torch.bool, device=device
            ),
            "truncated": torch.zeros(
                (num_envs, max_episode_steps), dtype=torch.bool, device=device
            ),
        },
        batch_size=[num_envs, max_episode_steps],
        device=device,
    )
    return rollout_buffer


__all__ = [
    "DEFAULT_MANAGER_MODULES",
    "add_env_launcher_args_to_parser",
    "assign_data_to_dict",
    "batch",
    "build_env_cfg_from_args",
    "cat_tensor_with_ids",
    "clip_and_scale_action",
    "config_to_cfg",
    "configure_fluid_spacing",
    "convert_observation_to_space",
    "dict_array_to_torch_inplace",
    "fetch_data_from_dict",
    "flatten_state_dict",
    "get_dtype_bounds",
    "get_manager_modules",
    "init_rollout_buffer_from_config",
    "init_rollout_buffer_from_gym_space",
    "map_qpos_to_eef_pose",
    "merge_args_with_gym_config",
    "register_manager_modules",
    "to_cpu_tensor",
    "to_tensor",
]


def init_rollout_buffer_from_config(
    config: dict,
    max_episode_steps: int,
    batch_size: int,
    state_dim: int,
    device: Union[str, torch.device] = "cpu",
    action_dim: int | None = None,
    *,
    source_path: str | os.PathLike[str] | None = None,
    camera_color_channels: int = 4,
) -> TensorDict:
    """Initialize a rollout buffer based on the environment configuration.

    The function creates a rollout buffer containing:
        - Basic observations: ``robot/qpos``, ``robot/qvel``, ``robot/qf``
        - Sensor observations: ``sensor/<uid>`` for each sensor in config
          (omitted when ``enable_sensor`` is ``False``)
        - Extra observations: Custom observations from observation functors in ``add`` mode
            that have a ``shape`` specified in their ``extra`` parameter

    Args:
        config (dict): The environment configuration dictionary.
        max_episode_steps (int): The number of steps in an episode.
        batch_size (int): The batch size for the rollout buffer.
        state_dim (int): The dimension of the flattened state vector.
        action_dim: Stored action width, defaulting to state_dim.
        camera_color_channels: Store RGB (3) or RGBA (4) for each camera eye.
        source_path: Owning Gym configuration file for relative component paths.
            None preserves resolution from the current working directory.

    Returns:
        TensorDict: A TensorDict containing the initialized rollout buffer with keys 'obs', 'actions' and 'rewards'.
    """

    from embodichain.lab.gym.utils._component_composition import _resolve_gym_components
    from embodichain.lab.sim.sensors import SensorCfg

    if type(camera_color_channels) is not int or camera_color_channels not in (3, 4):
        raise ValueError("camera_color_channels must be 3 or 4")
    if action_dim is not None and (type(action_dim) is not int or action_dim < 1):
        raise ValueError("action_dim must be a positive integer or None")

    from embodichain.utils.config_paths import resolve_config_path

    base_dir = (
        resolve_config_path(source_path).resolve().parent if source_path else Path.cwd()
    )
    config = _resolve_gym_components(config, base_dir=base_dir).config

    # TODO: Currently we use this method to pre-allocate a rollout buffer with fixed size for simplicity.
    # Parse extra observations from observation functors in 'add' mode
    extra_obs_desc = {}
    env_config = config.get("env", {})
    if "observations" in env_config:
        for obs_name, obs_params in env_config["observations"].items():
            obs_mode = obs_params.get("mode", "modify")
            if obs_mode == "add" and "policy" in obs_params.get(
                "consumers", ("policy",)
            ):
                obs_extra = obs_params.get("extra", {})
                shape = obs_extra.get("shape", None)
                if shape is not None:
                    # Ensure shape is a tuple
                    if isinstance(shape, list):
                        shape = tuple(shape)

                    key = obs_params.get(
                        "name", obs_name
                    )  # Use 'name' if provided, otherwise use obs_name

                    # Create buffer with shape (batch_size, max_episode_steps, *shape)
                    extra_obs_desc[key] = torch.zeros(
                        (batch_size, max_episode_steps, *shape),
                        dtype=torch.float32,
                        device=device,
                    )

    # Parse sensor
    sensor_desc = {}
    if config.get("enable_sensor", True):
        robots = _robot_declarations(config["robot"]) if "robot" in config else []
        independent = [
            SensorCfg.from_dict({"sensor_type": "Camera", **s})
            for s in config.get("sensor", [])
        ]
        sensor_cfgs = _collect_sensor_cfgs(
            None,
            [
                *independent,
                *(s for robot in robots for s in getattr(robot, "sensors", ())),
            ],
        )
        for sensor_cfg in sensor_cfgs:
            cfg = sensor_cfg.to_dict()
            desc = {}
            width = cfg.get("width", 640)
            height = cfg.get("height", 480)
            desc["color"] = torch.zeros(
                (
                    batch_size,
                    max_episode_steps,
                    height,
                    width,
                    camera_color_channels,
                ),
                dtype=torch.uint8,
                device=device,
            )
            if cfg.get("enable_mask", False):
                desc["mask"] = torch.zeros(
                    (
                        batch_size,
                        max_episode_steps,
                        height,
                        width,
                    ),
                    dtype=torch.int32,
                    device=device,
                )
            if cfg.get("enable_depth", False):
                desc["depth"] = torch.zeros(
                    (
                        batch_size,
                        max_episode_steps,
                        height,
                        width,
                    ),
                    dtype=torch.float32,
                    device=device,
                )

            if cfg.get("sensor_type", "Camera") == "StereoCamera":
                desc["color_right"] = torch.zeros(
                    (
                        batch_size,
                        max_episode_steps,
                        height,
                        width,
                        camera_color_channels,
                    ),
                    dtype=torch.uint8,
                    device=device,
                )
                if "mask" in desc:
                    desc["mask_right"] = torch.zeros(
                        (
                            batch_size,
                            max_episode_steps,
                            height,
                            width,
                        ),
                        dtype=torch.int32,
                        device=device,
                    )
                if "depth" in desc:
                    desc["depth_right"] = torch.zeros(
                        (
                            batch_size,
                            max_episode_steps,
                            height,
                            width,
                        ),
                        dtype=torch.float32,
                        device=device,
                    )

            sensor_desc[cfg.get("uid", "camera")] = desc

    # For simplicity, we initialize the observation buffer as a flat vector with dimension state_dim.
    # In practice, you may want to initialize it according to the actual observation space structure.
    rollout_buffer = TensorDict(
        {
            "obs": {
                "robot": {
                    "qpos": torch.zeros(
                        (batch_size, max_episode_steps, state_dim),
                        dtype=torch.float32,
                        device=device,
                    ),
                    "qvel": torch.zeros(
                        (batch_size, max_episode_steps, state_dim),
                        dtype=torch.float32,
                        device=device,
                    ),
                    "qf": torch.zeros(
                        (batch_size, max_episode_steps, state_dim),
                        dtype=torch.float32,
                        device=device,
                    ),
                },
            },
            # TODO: For action, we may support TensorDict structure in the future, which may include
            # qpos, qvel and qf.
            "actions": torch.zeros(
                (
                    batch_size,
                    max_episode_steps,
                    state_dim if action_dim is None else action_dim,
                ),
                dtype=torch.float32,
                device=device,
            ),
            "rewards": torch.zeros(
                (batch_size, max_episode_steps), dtype=torch.float32, device=device
            ),
            "valid": torch.zeros(
                (batch_size, max_episode_steps), dtype=torch.bool, device=device
            ),
            "episode_step": torch.full(
                (batch_size, max_episode_steps),
                -1,
                dtype=torch.int64,
                device=device,
            ),
            "segment_id": torch.full(
                (batch_size, max_episode_steps),
                -1,
                dtype=torch.int64,
                device=device,
            ),
            "segment_step": torch.full(
                (batch_size, max_episode_steps),
                -1,
                dtype=torch.int64,
                device=device,
            ),
            "segment_start": torch.zeros(
                (batch_size, max_episode_steps), dtype=torch.bool, device=device
            ),
            "segment_end": torch.zeros(
                (batch_size, max_episode_steps), dtype=torch.bool, device=device
            ),
            "segment_accepted": torch.zeros(
                (batch_size, max_episode_steps), dtype=torch.bool, device=device
            ),
            "segment_attempt_id": torch.full(
                (batch_size, max_episode_steps),
                -1,
                dtype=torch.int64,
                device=device,
            ),
            "continuity_id": torch.full(
                (batch_size, max_episode_steps),
                -1,
                dtype=torch.int64,
                device=device,
            ),
            "terminated": torch.zeros(
                (batch_size, max_episode_steps), dtype=torch.bool, device=device
            ),
            "truncated": torch.zeros(
                (batch_size, max_episode_steps), dtype=torch.bool, device=device
            ),
        },
        batch_size=[batch_size, max_episode_steps],
        device=device,
    )

    if sensor_desc:
        rollout_buffer["obs"]["sensor"] = TensorDict(
            sensor_desc, batch_size=[batch_size, max_episode_steps], device=device
        )

    # Add extra observations from functors in 'add' mode
    if extra_obs_desc:
        for obs_name, obs_tensor in extra_obs_desc.items():
            assign_data_to_dict(rollout_buffer["obs"], obs_name, obs_tensor)

    return rollout_buffer


def build_trajectory_buffer(
    env,
    max_steps: int,
    num_envs: int,
    device: str | torch.device,
    uids: list[str] | None = None,
    action_space: "gym.Space" | None = None,
) -> TensorDict:
    """Preallocate a nested trajectory buffer for per-env recording.

    Records per-object state over time (the robot always, plus all
    non-robot articulations and rigid objects unless ``uids`` restricts the
    non-robot set) and, when ``action_space`` is provided, pre-process actions.
    Layout is ``[num_envs, max_steps, ...]``.

    Args:
        env: An environment exposing ``robot`` and ``sim._articulations`` /
            ``sim._rigid_objects`` registries.
        max_steps: Number of per-env timesteps to preallocate.
        num_envs: Number of parallel environments.
        device: Torch device for the buffers.
        uids: Optional allow-list of non-robot object uids to record.
        action_space: Optional batched action space. If supplied, an ``actions``
            field is allocated with shape ``[num_envs, max_steps, *action_shape]``
            where ``action_shape`` is ``action_space.shape[1:]``.

    Returns:
        A nested ``TensorDict`` with ``states`` and optionally ``actions`` fields
        and batch size ``[num_envs, max_steps]``.
    """

    def _zeros(*shape: int) -> torch.Tensor:
        return torch.zeros(*shape, dtype=torch.float32, device=device)

    states: dict = {}

    def robot_state(dof: int) -> TensorDict:
        return TensorDict(
            {
                "root_pose": _zeros(num_envs, max_steps, 7),
                "qpos": _zeros(num_envs, max_steps, dof),
                "qvel": _zeros(num_envs, max_steps, dof),
            },
            batch_size=[num_envs, max_steps],
            device=device,
        )

    session = getattr(env, "calibration", None)
    if session is None:
        states["robot"] = robot_state(env.robot.dof)
    else:
        states["robots"] = TensorDict(
            {uid: robot_state(r.dof) for uid, r in session.robots.items()},
            batch_size=[num_envs, max_steps],
            device=device,
        )

    art_items = {
        uid: art
        for uid, art in env.sim._articulations.items()
        if uids is None or uid in uids
    }
    if art_items:
        states["articulations"] = TensorDict(
            {
                uid: TensorDict(
                    {
                        "root_pose": _zeros(num_envs, max_steps, 7),
                        "qpos": _zeros(num_envs, max_steps, art.dof),
                        "qvel": _zeros(num_envs, max_steps, art.dof),
                    },
                    batch_size=[num_envs, max_steps],
                    device=device,
                )
                for uid, art in art_items.items()
            },
            batch_size=[num_envs, max_steps],
            device=device,
        )

    rigid_items = {
        uid: obj
        for uid, obj in env.sim._rigid_objects.items()
        if uids is None or uid in uids
    }
    if rigid_items:
        states["rigid_objects"] = TensorDict(
            {
                uid: TensorDict(
                    {
                        "pose": _zeros(num_envs, max_steps, 7),
                        "lin_vel": _zeros(num_envs, max_steps, 3),
                        "ang_vel": _zeros(num_envs, max_steps, 3),
                    },
                    batch_size=[num_envs, max_steps],
                    device=device,
                )
                for uid, obj in rigid_items.items()
            },
            batch_size=[num_envs, max_steps],
            device=device,
        )

    cables = {
        uid: obj
        for uid, obj in getattr(env.sim, "_cable_objects", {}).items()
        if uids is None or uid in uids
    }
    if cables:
        states["cables"] = TensorDict(
            {
                uid: TensorDict(
                    {
                        "segment_state_w": _zeros(
                            num_envs, max_steps, obj.data.num_segments, 13
                        )
                    },
                    batch_size=[num_envs, max_steps],
                    device=device,
                )
                for uid, obj in cables.items()
            },
            batch_size=[num_envs, max_steps],
            device=device,
        )

    td: dict = {
        "states": TensorDict(states, batch_size=[num_envs, max_steps], device=device)
    }
    if action_space is not None and hasattr(action_space, "shape"):
        # action_space is the batched space (shape[0] == num_envs).
        action_shape = tuple(action_space.shape[1:])
        td["actions"] = torch.zeros(
            (num_envs, max_steps, *action_shape), dtype=torch.float32, device=device
        )
    return TensorDict(td, batch_size=[num_envs, max_steps], device=device)


def load_trajectory(trajectory: str | os.PathLike[str] | dict) -> dict:
    """Load a recorded trajectory from a path or pass through an in-memory dict.

    Args:
        trajectory: A ``.pt`` path produced by :meth:`EmbodiedEnv.save_trajectory`
            or an already-loaded dict.

    Returns:
        A dict with keys ``states`` (TensorDict), ``actions`` (Tensor) and
        ``meta`` (dict). ``states[t]`` and ``actions[t]`` form a causal pair.

    Raises:
        ValueError: If required top-level or ``meta`` keys are missing.
    """
    if isinstance(trajectory, dict):
        data = trajectory
    else:
        data = torch.load(trajectory, weights_only=False)
    for key in ("states", "actions", "meta"):
        if key not in data:
            raise ValueError(f"Trajectory is missing required key: {key!r}")
    meta = data["meta"]
    for key in ("num_steps", "num_envs", "lengths"):
        if key not in meta:
            raise ValueError(f"Trajectory meta is missing key: {key!r}")

    try:
        num_steps = int(meta["num_steps"])
        num_envs = int(meta["num_envs"])
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Trajectory metadata contains non-integer dimensions."
        ) from error
    if num_steps < 0 or num_envs <= 0:
        raise ValueError(
            f"Invalid trajectory dimensions: num_envs={num_envs}, "
            f"num_steps={num_steps}."
        )

    states = data["states"]
    actions = data["actions"]
    if not isinstance(states, TensorDict) or len(states.batch_size) != 2:
        raise ValueError("Trajectory states must be a 2D TensorDict [env, step].")
    if tuple(states.batch_size[:2]) != (num_envs, num_steps):
        raise ValueError(
            "Trajectory states batch size does not match metadata: "
            f"got {tuple(states.batch_size)}, expected ({num_envs}, {num_steps})."
        )
    if not isinstance(actions, torch.Tensor) or actions.ndim < 2:
        raise ValueError("Trajectory actions must be a tensor with [env, step, ...].")
    if tuple(actions.shape[:2]) != (num_envs, num_steps):
        raise ValueError(
            "Trajectory actions shape does not match metadata: "
            f"got {tuple(actions.shape[:2])}, expected ({num_envs}, {num_steps})."
        )

    lengths = meta["lengths"]
    if len(lengths) != num_envs:
        raise ValueError(
            f"Trajectory has {len(lengths)} lengths for {num_envs} environments."
        )
    if any(int(length) < 0 or int(length) > num_steps for length in lengths):
        raise ValueError(
            f"Trajectory lengths must be within [0, {num_steps}], got {lengths}."
        )

    return data


# Raw observations are fields of the existing rollout store. These operations
# deliberately keep their state in that TensorDict, not in a second manager.
def _init_raw_rollout(
    storage: TensorDictBase,
    context: Any,
    fields: Mapping[str, torch.Tensor],
    actions: torch.Tensor,
) -> None:
    count, capacity = actions.shape[:2]
    if len(context.episode_ids) != count or tuple(storage.batch_size) != (count,):
        raise ValueError("Raw rollout rows must match their episode owner.")
    if "raw_obs" in storage.keys():
        raise ValueError("Raw rollout observations are already initialized.")
    if storage.device not in (None, actions.device):
        raise ValueError("Raw rollout storage has another device policy.")
    for values in fields.values():
        if (
            tuple(values.shape[:2]) != (count, capacity + 1)
            or values.device != actions.device
        ):
            raise ValueError(
                "Raw observations require T+1 state slots on the action device."
            )
    storage["raw_actions"] = actions
    storage["raw_obs"] = TensorDict(
        dict(fields), batch_size=[count, capacity + 1], device=actions.device
    )
    storage["raw_valid"] = TensorDict(
        {}, batch_size=[count, capacity + 1], device=actions.device
    )
    storage["raw_steps"] = torch.zeros(count, dtype=torch.long, device=actions.device)
    storage["raw_revision"] = torch.full(
        (count, capacity + 1), -1, dtype=torch.long, device=actions.device
    )
    storage["raw_timestamp"] = torch.full(
        (count, capacity + 1), float("nan"), dtype=torch.float64, device=actions.device
    )
    storage.set_non_tensor("raw_acquisition_errors", {})
    storage.set_non_tensor(
        "raw_state",
        {
            "context": context,
            "episodes": (-1,) * count,
            "latest_revision": -1,
            "closed": False,
            "layout": None,
        },
    )


def _raw_rollout_state(storage: TensorDictBase | None, context: Any) -> dict[str, Any]:
    if storage is None or "raw_state" not in storage.keys():
        raise RuntimeError("Raw rollout observations are unavailable.")
    state = storage.get_non_tensor("raw_state")
    if state["closed"]:
        raise RuntimeError("Raw observations are unavailable after close.")
    if state["context"] is not context:
        raise ValueError("Raw rollout belongs to another episode owner.")
    return state


def _write_raw_rollout(
    storage, context, frame, *, field_ids=(), env_ids=None, action=None, active=None
) -> None:
    state = _raw_rollout_state(storage, context)
    if frame.episode_owner is not context:
        raise ValueError("Observation frame belongs to another episode owner.")
    if frame.episode_ids != context.episode_ids:
        raise ValueError("Observation frame belongs to another episode.")
    if frame.revision < 0 or frame.clock_domain not in (
        "simulation_time",
        "unavailable",
    ):
        raise ValueError("Raw rollout requires an explicit observation boundary.")
    actions = storage["raw_actions"]
    steps, revisions, timestamps = (
        storage["raw_steps"],
        storage["raw_revision"],
        storage["raw_timestamp"],
    )
    count, capacity = actions.shape[:2]
    device = actions.device
    if action is None:
        values, valid = storage["raw_obs"], storage["raw_valid"]
        errors = storage.get_non_tensor("raw_acquisition_errors")
        if state["layout"] is None:
            if values.keys() - set(field_ids):
                raise ValueError(
                    "Observation boundary is missing required rollout fields."
                )
            layout = []
            for name in field_ids:
                sample = frame.fields[name]
                if name not in values.keys():
                    values[name] = torch.zeros(
                        (count, capacity + 1, *sample.values.shape[1:]),
                        dtype=sample.values.dtype,
                        device=device,
                    )
                valid[name] = torch.zeros(
                    (count, capacity + 1), dtype=torch.bool, device=device
                )
                errors[name] = {}
                layout.append(
                    (
                        name,
                        values[name],
                        valid[name],
                        errors[name],
                        (count, *values[name].shape[2:]),
                        values[name].dtype,
                    )
                )
            state["layout"] = tuple(layout)
        ids = context._ids(env_ids).to(device)
        rows = set(ids.cpu().tolist())
        if not all(row["initialized"] for row in context.snapshot(sorted(rows))):
            raise ValueError("Raw rollout requires initialized episode rows.")
    else:
        if tuple(action.shape) != (count, *actions.shape[2:]):
            raise ValueError("Action does not match the raw rollout layout.")
        mask = steps < capacity
        if active is not None:
            if active.shape != (count,) or active.dtype != torch.bool:
                raise ValueError("Raw recording selection requires one bool per row.")
            mask &= active.to(device)
        ids = mask.nonzero(as_tuple=False).flatten()
        if not ids.numel():
            return
        if state["episodes"] != frame.episode_ids:
            for row in ids.cpu().tolist():
                if state["episodes"][row] < 0:
                    raise ValueError("Raw rollout requires an initial observation.")
                if state["episodes"][row] != frame.episode_ids[row]:
                    raise ValueError("Raw rollout belongs to another episode.")
    if state["layout"] is None:
        raise RuntimeError("Raw rollout fields have not been initialized.")
    for name, target, _, _, shape, dtype in state["layout"]:
        sample = frame.fields[name].values
        if sample.shape != shape or sample.device != device or sample.dtype != dtype:
            raise ValueError(f"Raw rollout values differ from storage for {name!r}.")
    if action is None:
        epochs = list(state["episodes"])
        for row in rows:
            epochs[row] = frame.episode_ids[row]
        state["episodes"] = tuple(epochs)
        steps[ids] = 0
        revisions[ids] = -1
        timestamps[ids] = float("nan")
        for _, _, availability, reasons, _, _ in state["layout"]:
            availability[ids] = False
            for key in list(reasons):
                if key[0] in rows:
                    del reasons[key]
        slots = steps[ids]
    else:
        slots = steps[ids] + 1
        if frame.revision <= state["latest_revision"] and bool(
            (revisions[ids, slots - 1] >= frame.revision).any()
        ):
            raise ValueError("Each transition requires a new observation acquisition.")
    selected_rows = selected_slots = None
    for name, target, availability, reasons, _, _ in state["layout"]:
        sample = frame.fields[name]
        target[ids, slots] = sample.values[ids]
        availability[ids, slots] = sample.valid[ids]
        if any(error is not None for error in sample.acquisition_errors):
            if selected_rows is None:
                selected_rows, selected_slots = ids.cpu().tolist(), slots.cpu().tolist()
            for row, slot in zip(selected_rows, selected_slots, strict=True):
                if sample.acquisition_errors[row] is not None:
                    reasons[row, slot] = sample.acquisition_errors[row]
    revisions[ids, slots] = frame.revision
    timestamps[ids, slots] = (
        frame.timestamp if frame.timestamp is not None else float("nan")
    )
    if action is not None:
        actions[ids, slots - 1] = action[ids].to(device)
        steps[ids] += 1
    state["latest_revision"] = max(state["latest_revision"], frame.revision)


def _read_raw_rollout(
    storage,
    context,
    frame_indices=None,
    *,
    fields=None,
    episode_ids=None,
    env_ids=None,
    device="cpu",
):
    from embodichain.lab.gym.envs.managers.observation_types import (
        ObservationHistorySnapshot,
    )

    state = _raw_rollout_state(storage, context)
    ids = context._ids(env_ids).to(storage["raw_actions"].device)
    rows = tuple(ids.cpu().tolist())
    episodes = (
        tuple(state["episodes"][row] for row in rows)
        if episode_ids is None
        else tuple(episode_ids)
    )
    if (
        not rows
        or len(episodes) != len(rows)
        or any(type(episode) is not int or episode < 0 for episode in episodes)
    ):
        raise ValueError("Raw rollout queries require exact episode IDs per row.")

    def check():
        _raw_rollout_state(storage, context)
        current = context.snapshot(rows)
        if (
            tuple(row["episode"] for row in current) != episodes
            or not all(row["initialized"] for row in current)
            or tuple(state["episodes"][row] for row in rows) != episodes
        ):
            raise ValueError(
                "Raw observations belong to another or uninitialized episode."
            )

    check()
    lengths = storage["raw_steps"][ids].detach().cpu()
    errors = storage.get_non_tensor("raw_acquisition_errors")
    if frame_indices is None:
        size = int(lengths.max()) + 1
        revisions = storage["raw_revision"][ids, :size].detach().to(device)
        timestamps = storage["raw_timestamp"][ids, :size].detach().to(device)
        written = revisions >= 0
        exported = {}
        for name, values, valid, reasons, _, _ in state["layout"] or ():
            data = values[ids, :size].detach().to(device)
            data.masked_fill_(
                ~written.reshape(*written.shape, *((1,) * (data.ndim - 2))), 0
            )
            availability = valid[ids, :size].detach().to(device) & written
            cpu_valid = availability.cpu().tolist()
            exported[name] = {
                "values": data,
                "valid": availability,
                "acquisition_errors": [
                    {
                        slot: reasons.get(
                            (row, slot),
                            "Raw observation acquisition is unavailable or nonfinite.",
                        )
                        for slot in range(int(lengths[index]) + 1)
                        if not cpu_valid[index][slot]
                    }
                    for index, row in enumerate(rows)
                ],
            }
        check()
        return {
            "schema_version": 1,
            "env_ids": rows,
            "episode_ids": episodes,
            "lengths": lengths,
            "revisions": revisions,
            "timestamps": timestamps,
            "clock_domain": (
                "simulation_time"
                if bool(torch.isfinite(timestamps[written]).all())
                else "unavailable"
            ),
            "timestamp_valid": torch.isfinite(timestamps) & written,
            "fields": exported,
        }
    frames, names = tuple(frame_indices), tuple(fields or ())
    capacity = storage["raw_actions"].shape[1]
    if (
        len(frames) != len(rows)
        or any(
            type(frame) is not int or frame < 0 or frame > capacity for frame in frames
        )
        or not names
        or len(set(names)) != len(names)
    ):
        raise ValueError("Raw rollout queries require exact fields and frames per row.")
    slots = torch.tensor(frames, dtype=torch.long, device=ids.device)
    if bool((slots > storage["raw_steps"][ids]).any()) or bool(
        (storage["raw_revision"][ids, slots] < 0).any()
    ):
        raise ValueError("The requested boundary is not fully recorded.")
    values, validity, reasons = {}, {}, {}
    for name in names:
        valid = storage["raw_valid"][name][ids, slots].detach().cpu()
        values[name] = storage["raw_obs"][name][ids, slots].detach().cpu()
        validity[name] = valid
        reasons[name] = tuple(
            (
                None
                if ok
                else errors[name].get(
                    (row, slot),
                    "Raw observation acquisition is unavailable or nonfinite.",
                )
            )
            for row, slot, ok in zip(rows, frames, valid.tolist(), strict=True)
        )
    revisions = tuple(storage["raw_revision"][ids, slots].cpu().tolist())
    times = tuple(
        None if value != value else value
        for value in storage["raw_timestamp"][ids, slots].cpu().tolist()
    )
    check()
    return ObservationHistorySnapshot(
        values,
        validity,
        reasons,
        rows,
        episodes,
        frames,
        revisions,
        times,
        "simulation_time" if all(time is not None for time in times) else "unavailable",
    )


def _read_raw_rollout_step_counts(
    storage: TensorDictBase | None,
    context: Any,
    *,
    episode_ids: Sequence[int],
    env_ids: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Copy completed boundaries from the raw owner without copying field history."""
    state = _raw_rollout_state(storage, context)
    ids = context._ids(env_ids).to(storage["raw_actions"].device)
    rows, episodes = tuple(ids.cpu().tolist()), tuple(episode_ids)
    if (
        not rows
        or len(episodes) != len(rows)
        or any(type(value) is not int or value < 0 for value in episodes)
    ):
        raise ValueError("Raw history boundaries require exact episode IDs per row.")

    def check() -> None:
        _raw_rollout_state(storage, context)
        current = context.snapshot(rows)
        _raw_rollout_state(storage, context)
        if (
            tuple(row["episode"] for row in current) != episodes
            or not all(row["initialized"] for row in current)
            or tuple(state["episodes"][row] for row in rows) != episodes
        ):
            raise ValueError(
                "Raw observations belong to another or uninitialized episode."
            )

    check()
    counts = tuple(storage["raw_steps"][ids].detach().cpu().tolist())
    capacity = storage["raw_actions"].shape[1]
    if any(type(value) is not int or not 0 <= value <= capacity for value in counts):
        raise ValueError("Raw history completed boundaries exceed their storage.")
    slots = torch.tensor(counts, dtype=torch.long, device=ids.device)
    if bool((storage["raw_revision"][ids, slots] < 0).any()):
        raise ValueError("The requested boundary is not fully recorded.")
    check()
    return counts


def _read_raw_rollout_window(
    storage: TensorDictBase | None,
    context: Any,
    start_frames: Sequence[int],
    end_frames: Sequence[int],
    *,
    fields: Sequence[str],
    episode_ids: Sequence[int],
    env_ids: Sequence[int] | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Copy selected inclusive slices from the existing raw observation owner."""
    state = _raw_rollout_state(storage, context)
    ids = context._ids(env_ids).to(storage["raw_actions"].device)
    rows = tuple(ids.cpu().tolist())
    starts, ends, episodes, names = (
        tuple(start_frames),
        tuple(end_frames),
        tuple(episode_ids),
        tuple(fields),
    )
    capacity = storage["raw_actions"].shape[1]
    if (
        not rows
        or any(len(values) != len(rows) for values in (starts, ends, episodes))
        or any(
            type(value) is not int or value < 0
            for values in (starts, ends, episodes)
            for value in values
        )
        or any(
            start > end or end > capacity
            for start, end in zip(starts, ends, strict=True)
        )
        or not names
        or len(set(names)) != len(names)
    ):
        raise ValueError(
            "Raw history windows require exact fields and inclusive boundaries per row."
        )

    def check() -> None:
        _raw_rollout_state(storage, context)
        current = context.snapshot(rows)
        _raw_rollout_state(storage, context)
        if (
            tuple(row["episode"] for row in current) != episodes
            or not all(row["initialized"] for row in current)
            or tuple(state["episodes"][row] for row in rows) != episodes
        ):
            raise ValueError(
                "Raw observations belong to another or uninitialized episode."
            )

    check()
    completed = storage["raw_steps"][ids].detach().cpu().tolist()
    if any(end > complete for end, complete in zip(ends, completed, strict=True)):
        raise ValueError("The requested window is not fully recorded.")
    selections = tuple(
        slice(start, end + 1) for start, end in zip(starts, ends, strict=True)
    )
    revisions, timestamps = [], []
    for row, slots in zip(rows, selections, strict=True):
        revision = (
            storage["raw_revision"][row, slots].detach().to(device=device, copy=True)
        )
        if bool((revision < 0).any()):
            raise ValueError("The requested window is not fully recorded.")
        revisions.append(revision)
        timestamps.append(
            storage["raw_timestamp"][row, slots].detach().to(device=device, copy=True)
        )
    errors = storage.get_non_tensor("raw_acquisition_errors")
    result = {}
    for name in names:
        values, validity, reasons = [], [], []
        for row, start, slots in zip(rows, starts, selections, strict=True):
            values.append(
                storage["raw_obs"][name][row, slots]
                .detach()
                .to(device=device, copy=True)
            )
            valid = (
                storage["raw_valid"][name][row, slots]
                .detach()
                .to(device=device, copy=True)
            )
            validity.append(valid)
            row_errors: list[str | None] = [None] * valid.numel()
            for offset in (~valid).nonzero(as_tuple=False).flatten().cpu().tolist():
                row_errors[offset] = errors[name].get(
                    (row, start + offset),
                    "Raw observation acquisition is unavailable or nonfinite.",
                )
            reasons.append(tuple(row_errors))
        result[name] = {
            "values": tuple(values),
            "valid": tuple(validity),
            "acquisition_errors": tuple(reasons),
        }
    check()
    timestamp_valid = tuple(torch.isfinite(times) for times in timestamps)
    return {
        "fields": result,
        "env_ids": rows,
        "episode_ids": episodes,
        "start_frames": starts,
        "end_frames": ends,
        "revisions": tuple(revisions),
        "timestamps": tuple(timestamps),
        "timestamp_valid": timestamp_valid,
        "clock_domain": (
            "simulation_time"
            if all(bool(valid.all()) for valid in timestamp_valid)
            else "unavailable"
        ),
    }


def _close_raw_rollout(storage: TensorDictBase | None) -> None:
    if storage is not None and "raw_state" in storage.keys():
        storage.get_non_tensor("raw_state")["closed"] = True
