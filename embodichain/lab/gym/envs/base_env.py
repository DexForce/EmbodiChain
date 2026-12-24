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

import sys
import threading
import zlib

import inspect
from contextlib import nullcontext
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from collections.abc import Callable, Iterator, Mapping
from numbers import Real

import torch
import numpy as np
import gymnasium as gym

from typing import Dict, List, Union, Tuple, Any, Sequence
from functools import cached_property
from tensordict import TensorDict

from embodichain.lab.sim.types import EnvObs, EnvAction
from embodichain.lab.sim import SimulationManagerCfg, SimulationManager
from embodichain.lab.sim._lifecycle import _clear_failure_frames
from embodichain.lab.sim._startup_summary import (
    format_summary,
    scene_rows,
    simulation_rows,
)
from embodichain.lab.sim.objects import Robot
from embodichain.lab.sim.sensors import BaseSensor, Camera
from embodichain.lab.gym.utils import gym_utils
from embodichain.lab.gym.utils.profiler import EnvProfilerCfg
from embodichain.utils import configclass
from embodichain.utils import logger, set_seed
from .episode_context import EpisodeContext
from embodichain.lab.gym.envs.managers.observation_types import (
    ObservationFrame,
)

__all__ = ["BaseEnv", "EnvCfg"]


@dataclass
class _StepObservationRequest:
    env: BaseEnv
    allow_partial: bool
    live: EnvObs | None = None
    before_reset: EnvObs | None = None

    def preserve_before_reset(self, obs: EnvObs) -> None:
        if self.before_reset is None:
            self.before_reset = torch.utils._pytree.tree_map(
                lambda value: value.clone(), obs
            )


_step_observation_request: ContextVar[_StepObservationRequest | None] = ContextVar(
    "step_observation_request", default=None
)


@configclass
class EnvCfg:
    """Configuration for an Robot Learning Environment."""

    num_envs: int = 1
    """The number of sub environments (arena in dexsim context) to be simulated in parallel."""

    sim_cfg: SimulationManagerCfg = SimulationManagerCfg()
    """Simulation configuration for the environment."""

    seed: int | None = None
    """The task-environment seed. Defaults to None, in which case the seed is not set.

    Note:
      The seed is set before scene initialization and controls process RNGs and
      deterministic event-functor streams.
    """

    sim_steps_per_control: int = 4
    """Number of simulation steps per control (env) step.

    For instance, if the simulation dt is 0.01s and the control dt is 0.1s, then the `sim_steps_per_control` is 10.
    This means that the control action is updated every 10 simulation steps.
    """

    target_control_frequency: float | None = None
    """Optional requested control frequency in hertz.

    When set, the environment resolves this value to an integer
    :attr:`sim_steps_per_control` using the configured physics timestep and
    takes precedence over the directly configured step count. The requested
    frequency must be exactly representable; the physics timestep is never
    changed and the frequency is never silently approximated.
    """

    ignore_terminations: bool = False
    """Whether to ignore terminations when deciding when to auto reset. Terminations can be caused by
    the task reaching a success or fail state as defined in a task's evaluation function. 

    If set to False, meaning there is early stop in episode rollouts. 
    If set to True, this would generally for situations where you may want to model a task as infinite horizon where a task
    stops only due to the timelimit.
    """

    max_episode_steps: int = 300
    """The maximum number of steps per episode. If set to -1, there is no limit on the episode length, and the episode will
    only end when the task is successfully completed or failed.
    """

    episode_context_in_info: bool = True
    """Include owned episode-context snapshots in step and reset info.

    Disable for batched RL consumers that do not read per-row provenance.
    Episode lifecycle tracking, recorder metadata, and explicit
    ``episode_context.snapshot()`` calls remain available.
    """

    record_episode_outcomes: bool | None = field(
        default=None,
        kw_only=True,
        metadata={"omit_none_from_provenance": True},
    )
    """Emit structured episode-outcome reports on step and reset boundaries.

    ``None`` (default) enables structured reports while preserving historical
    ``config_hash`` provenance for configurations that omit this field. Set
    explicitly to ``False`` for pure batched RL training that only consumes
    tensor terminal observations and does not enable dataset, trajectory,
    camera, rollout-buffer, or task-program recording.
    """

    profiler: EnvProfilerCfg | None = None
    """Optional profiler for reset/step wall-time breakdown. ``None`` keeps
    the profiler disabled unless one is configured directly on ``sim_cfg``.
    See :class:`EnvProfilerCfg` for the available options."""


def _done_env_ids(dones: torch.Tensor) -> torch.Tensor:
    # A reset override can edit these IDs. Keep their version counter during PPO inference.
    with torch.inference_mode(False):
        return dones.nonzero(as_tuple=False).squeeze(-1)


class _AutoResetOptions(dict[str, Any]):
    """Keep detached step reports with the internal reset that consumes them."""

    def __init__(
        self,
        reset_ids: torch.Tensor,
        outcomes: dict[int, dict[str, Any]] | None,
        sealed_rows: tuple[torch.Tensor, int, tuple[int, ...]] | None,
    ) -> None:
        super().__init__(reset_ids=reset_ids)
        self.outcomes = outcomes
        self.sealed_rows = sealed_rows

    def cached_host_ids(self) -> tuple[int, ...] | None:
        if self.sealed_rows is None:
            return None
        ids, version, rows = self.sealed_rows
        if ids is self.get("reset_ids") and ids._version == version:
            return rows
        return None


class BaseEnv(gym.Env):
    """Base environment for robot learning.

    Args:
        cfg (EnvCfg): The environment configuration.
        **kwargs: Additional keyword arguments.
    """

    # placeholder contains any meta information about the environment.
    metadata: Dict = {}

    # The simulator manager instance.
    sim: SimulationManager = None

    # The robot agent instance.
    robot: Robot = None

    active_joint_ids: List[int] = []

    # The sensors used in the environment.
    sensors: Dict[str, BaseSensor] = {}

    # The action space is determined by the robot agent and the task the environment is used for.
    action_space: gym.spaces.Space = None
    # The observation space is determined by the sensors used in the environment and the task the environment is used for.
    observation_space: gym.spaces.Space = None

    single_action_space: gym.spaces.Space = None
    single_observation_space: gym.spaces.Space = None

    # EmbodiedEnv defers the summary until all managers and recording buffers
    # have been initialized.
    _defer_initialization_summary: bool = False

    def __init__(
        self,
        cfg: EnvCfg,
        *,
        _initialization_seed: int | None = None,
        **kwargs,
    ):
        self._close_lock = threading.RLock()
        self._closed = False
        self._close_error: BaseException | None = None
        # Renderer resolution and manager filtering belong to this instance.
        # Reusing the authored configuration must still start from auto.
        self.cfg = deepcopy(cfg)
        self._initialization_summary_logged = False

        # the number of envs to be simulated in parallel.
        self._num_envs = self.cfg.num_envs

        if self.cfg.sim_cfg is None:
            self.sim_cfg = SimulationManagerCfg(headless=True)
        else:
            self.sim_cfg = self.cfg.sim_cfg
            self.sim_cfg.num_envs = self._num_envs

        # Preserve EnvCfg.profiler as the environment-facing configuration
        # entry point while letting SimulationManager own the profiler. A
        # profiler configured directly on sim_cfg is also supported when the
        # legacy env-level field is left unset.
        if self.cfg.profiler is not None:
            self.sim_cfg.profiler = self.cfg.profiler

        if self.cfg.seed is not None:
            # Preparation may have already seeded process RNGs. Preserve that
            # stream and its resolved -1 seed through the remaining setup.
            effective_seed = (
                self._set_seed(self.cfg.seed)
                if _initialization_seed is None
                else _initialization_seed
            )
            self.cfg.seed = effective_seed
            super().reset(seed=effective_seed)
        else:
            logger.log_info(f"No seed is set for the environment.")

        BaseEnv._cfg_record_episode_outcomes(self.cfg)
        self._configure_timing()

        try:
            # Phase 1 only declares scene topology. Spawn-backed assets intentionally
            # remain metadata-light until the single prepare boundary below.
            self._setup_scene(**kwargs)

            # Keep the established env._profiler API while sharing the single
            # profiler instance owned by SimulationManager.
            self._profiler = self.sim.profiler

            # Materialize every physical declaration in one transaction. DexSim's
            # articulation adapter parses each source while finalizing, then the
            # resulting handles bind the existing EmbodiChain facades in place.
            self.sim.prepare()

            # Phase 2 may now consume link/joint metadata, construct action spaces,
            # and create render-only resources such as CameraGroup instances.
            configured_robot = self._setup_robot(**kwargs)
            if configured_robot is not None:
                self.robot = configured_robot

            if self.robot is None:
                logger.log_error(
                    f"The robot instance must be initialized in :meth:`_setup_robot` function."
                )
            if len(self.active_joint_ids) == 0:
                self.active_joint_ids = self.robot.active_joint_ids
            if self.single_action_space is None:
                logger.log_error(
                    f":attr:`single_action_space` must be defined in the :meth:`_setup_robot` function."
                )

            self.sensors = self._setup_sensors(**kwargs)
            self._camera_group_ids = list(
                dict.fromkeys(
                    group_id
                    for sensor in self.sensors.values()
                    if isinstance(sensor, Camera)
                    for group_id in sensor.group_ids
                )
            )

            if not self.sim_cfg.headless or self.sim_cfg.web:
                self.sim.open_viewer()

            self._elapsed_steps = torch.zeros(
                self._num_envs, dtype=torch.int32, device=self.sim_cfg.device
            )

            # -1 means no limit on episode length, and the episode will only end when the task is successfully completed or failed.
            self.max_episode_steps = (
                self.cfg.max_episode_steps
                if self.cfg.max_episode_steps > 0
                else 2**31 - 1
            )

            self._task_success = torch.zeros(
                self._num_envs, dtype=torch.bool, device=self.device
            )
            # The UIDs of objects that are detached from automatic reset.
            self._detached_uids_for_reset: List[str] = []

            self.episode_context = EpisodeContext(self.num_envs, self.device)
            self._init_sim_state(**kwargs)

            self.sim.capture_visualization_safely(force=True)

            self._init_raw_obs: Dict = self.get_obs(**kwargs)

            if not self._defer_initialization_summary:
                self._log_initialization_summary()
        except BaseException as error:
            self._cleanup_failed_initialization(error)
            raise

    def _cleanup_failed_initialization(self, error: BaseException) -> None:
        """Roll back resources acquired before the environment could be returned."""
        if self.sim is not None:
            self._close_owned_resources(error, initializing=True)

    def _log_initialization_summary(self) -> None:
        """Log the complete startup table once after the environment is ready."""
        if self.sim_cfg.startup_summary == "off" or getattr(
            self, "_initialization_summary_logged", False
        ):
            return
        logger.log_info("\n".join(self._initialization_summary_lines()), prefix=False)
        if self.sim_cfg.web:
            self.sim._web_initialization_summary = {
                "title": f"Environment initialized: {type(self).__name__}",
                "rows": self._initialization_summary_rows(),
            }
        self._initialization_summary_logged = True
        self.sim._startup_summary_logged = True
        self.sim._scene_summary_logged = True

    def _initialization_summary_lines(self) -> list[str]:
        """Combine the shared simulation snapshot with environment details."""
        if self.sim_cfg.startup_summary == "off":
            return []
        return format_summary(
            f"Environment initialized: {type(self).__name__}",
            self._initialization_summary_rows(),
        ).splitlines()

    def _initialization_summary_rows(self) -> list[tuple[str, str, str]]:
        """Share initialization data between terminal and Web information tables."""
        robot_description = type(self.robot).__name__
        robot_uid = getattr(self.robot, "uid", None)
        if robot_uid:
            robot_description = f"{robot_description} (uid={robot_uid})"

        sensor_names = [str(name) for name in self.sensors]
        sensor_description = (
            f"{len(sensor_names)} ({', '.join(sensor_names)})"
            if sensor_names
            else "none"
        )
        episode_limit = (
            f"{self.cfg.max_episode_steps} control steps"
            if self.cfg.max_episode_steps > 0
            else "unlimited"
        )
        rows = simulation_rows(self.sim) + scene_rows(self.sim)
        rows.extend(
            [
                ("Environment", "Config", type(self.cfg).__name__),
                (
                    "Environment",
                    "Seed",
                    str(self.cfg.seed) if self.cfg.seed is not None else "not set",
                ),
                ("Environment", "Robot", robot_description),
                ("Environment", "Sensors", sensor_description),
                (
                    "Environment",
                    "Control timestep",
                    f"{self.step_dt:g} s ({self.control_frequency:g} Hz, "
                    f"{self.cfg.sim_steps_per_control} physics steps)",
                ),
                ("Environment", "Episode limit", episode_limit),
            ]
        )
        summary_metadata = [
            (name, value)
            for name, value in self.metadata.items()
            if name != "render_fps"
        ]
        for name, value in sorted(summary_metadata, key=lambda item: str(item[0])):
            rows.append(
                (
                    "Metadata",
                    str(name),
                    self._format_initialization_metadata_value(value),
                )
            )
        rows.extend(self._extra_initialization_summary_rows())
        return rows

    def _extra_initialization_summary_rows(self) -> list[tuple[str, str, str]]:
        """Return subclass-specific startup table rows."""
        return []

    @staticmethod
    def _format_initialization_metadata_value(value: object) -> str:
        """Format metadata without expanding large nested structures."""
        if value is None:
            return "none"
        if isinstance(value, bool):
            return str(value).lower()
        if isinstance(value, Real):
            return f"{value:g}"
        if isinstance(value, str):
            return value if len(value) <= 80 else f"{value[:77]}..."
        if isinstance(value, Mapping):
            keys = ", ".join(sorted(str(key) for key in value))
            noun = "key" if len(value) == 1 else "keys"
            return f"{len(value)} {noun}" + (f" ({keys})" if keys else "")
        if isinstance(value, (list, tuple, set, frozenset)):
            noun = "item" if len(value) == 1 else "items"
            return f"{len(value)} {noun}"
        return type(value).__name__

    def _configure_timing(self) -> None:
        """Validate and expose the environment's simulation-derived timing."""
        from embodichain.lab.gym.utils.control_timing import resolve_control_timing

        timing = resolve_control_timing(
            self.sim_cfg.physics_dt,
            self.cfg.sim_steps_per_control,
            target_control_frequency=self.cfg.target_control_frequency,
        )
        if self.cfg.target_control_frequency is not None:
            self.cfg.sim_steps_per_control = timing.sim_steps_per_control

        # Backwards-compatible aliases. Unlike the previous integer division,
        # these values preserve the exact rate implied by the simulation.
        self.sim_freq = self.physics_frequency
        self.control_freq = self.control_frequency

        # Gym consumers (for example video recorders) should observe the same
        # cadence as environment and dataset steps.
        self.metadata = dict(self.metadata)
        self.metadata["render_fps"] = self.control_frequency

    @property
    def num_envs(self) -> int:
        """Return the number of environments simulated in parallel."""
        return self._num_envs

    @property
    def physics_dt(self) -> float:
        """Return the duration of one physics simulation step.

        Returns:
            Physics simulation step duration in seconds.
        """
        return float(self.sim_cfg.physics_dt)

    @property
    def step_dt(self) -> float:
        """Return the duration of one environment control step.

        Returns:
            Environment control step duration in seconds.
        """
        return self.physics_dt * int(self.cfg.sim_steps_per_control)

    @property
    def physics_frequency(self) -> float:
        """Return the physics simulation frequency.

        Returns:
            Physics simulation frequency in hertz.
        """
        return 1.0 / self.physics_dt

    @property
    def control_frequency(self) -> float:
        """Return the environment control frequency.

        Returns:
            Environment control frequency in hertz.
        """
        return 1.0 / self.step_dt

    @property
    def device(self) -> torch.device:
        """Return the device used by the environment."""
        return self.sim.device

    @cached_property
    def single_observation_space(self) -> gym.spaces.Space:
        return gym_utils.convert_observation_to_space(
            self._init_raw_obs, unbatched=True
        )

    @cached_property
    def observation_space(self) -> gym.spaces.Space:
        return gym_utils.convert_observation_to_space(
            self._init_raw_obs, unbatched=False
        )

    @cached_property
    def flattened_observation_space(self) -> gym.spaces.Box:
        """Flattened observation space for RL training.

        Returns a Box space by computing total dimensions from nested dict observations.
        This is needed because RL algorithms (PPO, SAC, etc.) require flat vector inputs.
        """
        from embodichain.learning.rl.utils.helper import flatten_dict_observation

        flattened_obs = flatten_dict_observation(self._init_raw_obs)
        total_dim = flattened_obs.shape[-1]
        return gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(total_dim,), dtype=np.float32
        )

    @cached_property
    def action_space(self) -> gym.spaces.Space:
        return gym.vector.utils.batch_space(self.single_action_space, n=self.num_envs)

    @property
    def elapsed_steps(self) -> Union[int, torch.Tensor]:
        return self._elapsed_steps

    @property
    def has_sensors(self) -> bool:
        """Return whether the environment has sensors."""
        return len(self.sensors) > 0

    def get_sensor(self, name: str, **kwargs) -> BaseSensor:
        """Get the sensor instance by name.

        Args:
            name: The name of the sensor.
            kwargs: Additional keyword arguments.

        Returns:
            The sensor instance.
        """
        if name not in self.sensors:
            logger.log_error(
                f"Sensor '{name}' not found in the environment. Available sensors: {list(self.sensors.keys())}"
            )

        return self.sensors[name]

    def add_camera_group_id(self, group_id: int) -> None:
        """Add a camera group ID for rendering.

        Args:
            group_id: The camera group ID to be added.
        """
        if not hasattr(self, "_camera_group_ids"):
            self._camera_group_ids: List[int] = []
        if group_id not in self._camera_group_ids:
            self._camera_group_ids.append(group_id)

    def _requires_native_renderer(self) -> bool:
        """Predict native render consumers before constructing the World.

        Subclasses should extend this hook for cameras created by custom code.
        It must not construct sensors or consume scene metadata.

        Returns:
            Whether the environment needs native rendering.
        """
        return (
            not self.sim_cfg.headless
            or self.sim_cfg.visualization.backend != "none"
            or getattr(self.sim_cfg.physics_cfg, "sync_to_renderer", None) is True
        )

    def _setup_scene(self, **kwargs):
        """Declare physical scene topology without consuming runtime metadata."""
        # Init sim manager. We want to open the GUI window after the scene is
        # materialized, so construct the manager in headless mode first.
        requires_native_renderer = self._requires_native_renderer()
        headless = self.sim_cfg.headless
        self.sim_cfg.headless = True
        try:
            self.sim = SimulationManager(
                self.sim_cfg,
                defer_startup_summary=True,
                requires_native_renderer=requires_native_renderer,
            )
        finally:
            self.sim_cfg.headless = headless

        logger.log_info(
            f"Initializing {self.num_envs} environments on {self.sim_cfg.device}."
        )

        # Config-driven environments can declare their robot here while
        # deferring all link/joint queries until the post-prepare phase. Generic
        # BaseEnv subclasses may keep returning None and add a runtime robot in
        # _setup_robot() for backwards compatibility.
        self.robot = self._declare_robot(**kwargs)

        self._prepare_scene(**kwargs)

    def _declare_robot(self, **kwargs) -> Robot | None:
        """Optionally declare a robot before the scene prepare boundary.

        Config-driven environments should override this hook and call
        :meth:`SimulationManager.add_robot` without querying link/joint data.
        The returned facade is bound in place by :meth:`SimulationManager.prepare`.

        Generic subclasses that only implement the historical
        :meth:`_setup_robot` hook remain supported: their robot is added after
        the initial prepare boundary and is prepared immediately by the manager.
        """
        del kwargs
        return None

    def _setup_robot(self, **kwargs) -> Robot:
        """Configure the bound robot, controller, and action space.

        Note:
            This hook runs after :meth:`SimulationManager.prepare`, so link,
            joint, and limit metadata are available. It must return the robot
            instance and define ``self.single_action_space``.
        """

        # TODO: single_action_space may be configured in config?
        pass

    def _prepare_scene(self, **kwargs) -> None:
        """Prepare the scene assets into the environment.

        This function can be customized to performed different scene creation ways, such as loading from file.
        """
        pass

    def _setup_sensors(self, **kwargs) -> Dict[str, BaseSensor]:
        """Setup the sensors used in the environment.

        The sensors to be setup could be binding to the robot or the environment.

        Note:
            If the function is overridden, it must return a dictionary of sensors with the sensor name as the key
                and the sensor instance as the value.
        """
        return {}

    def _init_sim_state(self, **kwargs):
        """Initialize the simulation state at the beginning of scene creation."""
        pass

    def _advance_physics(self) -> None:
        """Advance physics and sample opted-in sensors after each substep."""
        sensors = [
            sensor
            for sensor in self.sensors.values()
            if sensor.requires_substep_update
            and getattr(getattr(sensor, "cfg", None), "sample_phase", None) is None
        ]
        if not sensors:
            self.sim.update(
                self.physics_dt,
                self.cfg.sim_steps_per_control,
                render_final_step=False,
            )
            return
        for sensor in sensors:
            sensor.begin_control_step()

        def sample_substep(dt: float) -> None:
            for sensor in sensors:
                sensor.update_physics_step(dt)

        self.sim.update(
            self.physics_dt,
            self.cfg.sim_steps_per_control,
            after_substep=sample_substep,
            render_final_step=False,
        )

    def _update_sim_state(self, **kwargs):
        """Update the simulation state at each step.

        The function is called internally by the environment in :meth:`step` after update the physics simulation.

        Note:
            Currently, the interface is designed to perform randomization of lighting, textures at each simulation step.

        Args:
            **kwargs: Additional keyword arguments to be passed to the :meth:`_update_sim_state` function.
        """
        # TODO: Add randomization event here.
        pass

    def _update_physical_objective(self) -> None:
        """Observe optional physical objectives after all per-step state updates."""

    def _reset_physical_objective(self, env_ids: Sequence[int] | torch.Tensor) -> None:
        """Reset optional objective rows after episode initialization and recording."""

    def _hook_after_sim_step(
        self,
        obs: EnvObs,
        action: EnvAction,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        info: Dict,
        **kwargs,
    ) -> None:
        """Hook function called after each simulation step.

        Args:
            obs: The observation dictionary.
            action: The action taken by the agent.
            rewards: The reward tensor for the current step.
            dones: A tensor indicating which environments are done.
            info: A dictionary containing additional information.
            **kwargs: Additional keyword arguments to be passed to the :meth:`_hook_after_sim_step` function.
        """
        pass

    def _initialize_episode(self, env_ids: Sequence[int] | None = None, **kwargs):
        """Initialize the simulation assets before each episode. Randomization can be performed at this stage.

        Args:
            env_ids: The environment IDs to be initialized. If None, all environments are initialized.
                This is useful for vectorized environments to reset only the specified environments.
            **kwargs: Additional keyword arguments to be passed to the :meth:`_initialize_episode` function.
        """
        pass

    @property
    def sensor_capture_metadata(self) -> dict[str, dict[str, object]]:
        """Return capture identities and calibration separately from image tensors.

        Recorders may serialize this snapshot beside observations. Gaussian
        render/update failures propagate before an observation is returned.

        Returns:
            Sensor names mapped to their owned, nonempty capture metadata.
        """
        snapshots = {}
        for name, sensor in self.sensors.items():
            metadata = getattr(sensor, "capture_metadata", None)
            if metadata:
                snapshots[name] = metadata
        return snapshots

    def _get_sensor_obs(self, **kwargs) -> TensorDict[str, any]:
        """Get the sensor observation from the environment.

        Args:
            **kwargs: Additional keyword arguments to be passed to the :meth:`_get_sensor_obs` function.

        Returns:
            The sensor observation dictionary.
        """
        obs = TensorDict({}, batch_size=[self.num_envs], device=self.device)

        fetch_only = True
        with self._profiler.section("render_camera_group"):
            self.sim.render_camera_group(self._camera_group_ids)

        with self._profiler.section("sensor_fetch"):
            for sensor_name, sensor in self.sensors.items():
                with self._profiler.section(f"sensor_update.{sensor_name}"):
                    if (
                        not sensor.requires_substep_update
                        and getattr(getattr(sensor, "cfg", None), "sample_phase", None)
                        is None
                    ):
                        sensor.update(fetch_only=fetch_only)
                with self._profiler.section(f"sensor_get_data.{sensor_name}"):
                    obs[sensor_name] = sensor.get_data()
        return obs

    def _extend_obs(self, obs: EnvObs, **kwargs) -> EnvObs:
        """Extend the observation dictionary.

        Overwrite this function to extend or modify extra observation to the existing keys (robot, sensor, extra).

        Args:
            obs: The observation dictionary.
            **kwargs: Additional keyword arguments to be passed to the :meth:`_extend_obs` function.

        Returns:
            The extended observation dictionary.
        """
        return obs

    def get_obs(self, **kwargs) -> EnvObs:
        """Get the observation from the robot agent and the environment.

        The default observation are:
            - robot: the robot proprioception.
            - sensor (optional): the sensor readings.
            - extra (optional): any extra information.

        Args:
            **kwargs: Additional keyword arguments to be passed to the :meth:`_get_sensor_obs` functions.

        Returns:
            The observation dictionary.
        """

        obs = _get_proprio_obs(self)
        with self._profiler.section("sensor"):
            sensor_obs = self._get_sensor_obs(**kwargs)
        if len(sensor_obs.keys()) > 0:
            obs["sensor"] = sensor_obs

        with self._profiler.section("extend"):
            obs = self._extend_obs(obs=obs, **kwargs)

        return obs

    def _can_skip_step_sensors(self) -> bool:
        """Whether every internal consumer can advance using only proprioception."""
        return False

    def _capture_observation(self, **kwargs: Any) -> ObservationFrame:
        """Capture one explicit control boundary without advancing history."""
        manager = getattr(self, "observation_manager", None)
        enabled = manager is not None and (
            manager.has_history or manager.has_raw_channels
        )
        episodes = self.episode_context.episode_ids
        if not enabled:
            return ObservationFrame(self.get_obs(**kwargs), {}, episodes, -1)
        timestamp = getattr(self.sim, "simulation_time", None)
        timestamp = float(timestamp) if isinstance(timestamp, (int, float)) else None
        return manager.capture(
            lambda: self.get_obs(**kwargs),
            episode_context=self.episode_context,
            timestamp=timestamp,
        )

    def _record_initial_observation(
        self, frame: ObservationFrame, env_ids: torch.Tensor
    ) -> None:
        """Dispatch a final post-reset boundary to optional recording consumers."""

    def _after_observation(self, frame: ObservationFrame) -> None:
        """Publish transition measurements before reward and termination consumers."""

    def evaluate(self, **kwargs) -> Dict[str, Any]:
        """
        Evaluate whether the environment is currently in a success state by returning a dictionary with a "success" key or
        a failure state via a "fail" key

        This function may also return additional data that has been computed (e.g. is the robot grasping some object) that may be
        reused when generating observations and rewards.

        By default if not overridden, this function returns an empty dictionary

        Args:
            **kwargs: Additional keyword arguments to be passed to the :meth:`evaluate` function.

        Returns:
            The evaluation dictionary.
        """
        return dict()

    def get_info(self, **kwargs) -> TensorDict[str, Any]:
        """Get info about the current environment state, include elapsed steps, success, fail, etc.

        The returned info dictionary must contain at the success and fail status of the current step.

        Args:
            **kwargs: Additional keyword arguments to be passed to the :meth:`get_info` function.

        Returns:
            The info dictionary.
        """
        info = TensorDict(
            dict(elapsed_steps=self._elapsed_steps),
            batch_size=[self.num_envs],
            device=self.device,
        )

        evaluate = self.evaluate(**kwargs)
        if evaluate:
            info.update(evaluate)
        if getattr(self.cfg, "episode_context_in_info", True):
            info["episode_context"] = self.episode_context.snapshot()
        return info

    def check_truncated(self, obs: EnvObs, info: TensorDict[str, Any]) -> torch.Tensor:
        """Check if the episode is truncated.

        Args:
            obs: The observation from the environment.
            info: The info dictionary.

        Returns:
            A boolean tensor indicating truncation for each environment in the batch.
        """
        return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _get_termination_flags(
        self, obs: EnvObs, info: Dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve Gym flags after advancing this transition's elapsed steps.

        Hosts with conditions evaluated before rewards can return their cached
        flags here. The default keeps the legacy info and truncation contract.
        """
        terminated = torch.logical_or(
            info.get(
                "success",
                torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            ),
            info.get(
                "fail",
                torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            ),
        )
        truncated = self.check_truncated(obs=obs, info=info)
        truncated = truncated | (self._elapsed_steps >= self.max_episode_steps)
        if self.cfg.ignore_terminations:
            terminated[:] = False
        return terminated, truncated

    def _extend_reward(
        self,
        rewards: torch.Tensor,
        obs: EnvObs,
        action: EnvAction,
        info: Dict[str, Any],
        **kwargs,
    ) -> torch.Tensor:
        """Extend the reward computation.

        Overwrite this function to extend or modify the reward computation.

        Args:
            rewards: The base reward tensor.
            obs: The observation from the environment.
            action: The action applied to the robot agent.
            info: The info dictionary.
            **kwargs: Additional keyword arguments.

        Returns:
            The extended reward tensor.
        """
        return rewards

    def get_reward(
        self,
        obs: EnvObs,
        action: EnvAction,
        info: Dict[str, Any],
    ) -> float:
        """Get the reward for the current step.

        Each SimulationManager env must implement its own get_reward function to define the reward function for the task, If the
        env is considered for RL/IL training.

        Args:
            obs: The observation from the environment.
            action: The action applied to the robot agent.
            info: The info dictionary.

        Returns:
            The reward for the current step.
        """

        rewards = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        return rewards

    def is_task_success(self, **kwargs) -> torch.Tensor:
        """
        Determine if the task is successfully completed. This is mainly used in the data generation process
        of the imitation learning.

        Args:
            **kwargs: Additional arguments for task-specific success criteria.

        Returns:
            torch.Tensor: A boolean tensor indicating success for each environment in the batch.
        """

        return torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def _preprocess_action(self, action: EnvAction) -> EnvAction:
        """Preprocess action before sending to robot.

        Override this method to add custom preprocessing like:
        - Action scaling
        - Coordinate transformation (e.g., EEF pose to joint positions)
        - Action space conversion

        Args:
            action: Raw action from policy

        Returns:
            Preprocessed action
        """
        return action

    def _postprocess_action(self, action: EnvAction) -> EnvAction:
        """Postprocess action after applying to robot.

        Post processing is usually used to modify the action after it has been applied to the robot,
        performing normalization, noise addition, or any other modifications that need to be applied
        for policy learning or evaluation purposes.

        Args:
            action: Action after preprocessing and robot control command generation

        Returns:
            Final action to be applied in the simulation
        """
        return action

    def _step_action(self, action: EnvAction) -> EnvAction:
        """Set action control command into simulation.

        Args:
            action: The action applied to the robot agent.

        Returns:
            The action return.
        """
        pass

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> Tuple[EnvObs, Dict]:
        """Reset the SimulationManager environment and return the observation and info.

        Args:
            seed: The seed for the random number generator. Defaults to None, in which case the seed is not set.
            options: Additional reset options. A trusted host may supply a
                zero-argument ``episode_prepare`` callback.
                It runs after reset events and before objective initialization
                and the final observation. The callback is not forwarded to
                observation or event functors.

        Returns:
            The observations and info. Hosts that publish terminal reports
            include consumed rows under `reset_episode_outcomes`.
        """
        request = _step_observation_request.get()
        if request is not None and request.env is self and request.live is not None:
            # An outer same-step autoreset may recycle the sensor buffers.
            request.preserve_before_reset(request.live)
        is_auto_reset = isinstance(options, _AutoResetOptions)
        step_outcomes = options.outcomes if is_auto_reset else None
        auto_host_ids = options.cached_host_ids() if is_auto_reset else None
        options = {} if options is None else dict(options)
        options.pop("_step_outcomes", None)
        prepare = options.pop("episode_prepare", None)
        calibration = getattr(self, "calibration", None)
        replay = options.pop("calibration_replay", None)
        if replay is not None and calibration is None:
            raise ValueError("Calibration replay requires a calibrated environment")
        if prepare is not None:
            if not callable(prepare):
                raise TypeError("episode_prepare must be callable.")
            try:
                inspect.signature(prepare).bind()
            except (TypeError, ValueError) as error:
                raise TypeError(
                    "episode_prepare must accept zero arguments."
                ) from error
        context = self.episode_context
        raw_reset_ids = options.pop("reset_ids", None)
        ids_scope = (
            context._validated_ids_scope(raw_reset_ids, rows=auto_host_ids)
            if hasattr(context, "_validated_ids_scope") and auto_host_ids is not None
            else (
                context._validated_ids_scope(raw_reset_ids)
                if hasattr(context, "_validated_ids_scope")
                else nullcontext(context._ids(raw_reset_ids))
            )
        )
        with ids_scope as reset_ids:
            if replay is not None:
                if not isinstance(replay, Mapping) or set(replay) != set(
                    reset_ids.tolist()
                ):
                    raise ValueError("Replay keys must match reset IDs")
                # Reject a stale snapshot before consuming the current episode
                # or resetting physical objects, event counters and sensors.
                for record in replay.values():
                    calibration.validate_record(record)
            if "commit_env_ids" in options:
                commit_ids = context._ids(options["commit_env_ids"])
                if not bool(torch.isin(commit_ids, reset_ids).all()):
                    raise ValueError(
                        "commit_env_ids must be a subset of the rows being reset."
                    )
                options["commit_env_ids"] = commit_ids
            if seed is not None:
                seed = self._set_seed(seed)
            super().reset(seed=seed)

            with self._profiler.section("reset", is_root=True):
                with self._profiler.section("is_task_success"):
                    self._task_success = self._task_success_before_reset(reset_ids)
                # Consume old buffers before any physical state or eligibility changes.
                before_reset = options
                if step_outcomes is not None:
                    before_reset = dict(options, _step_outcomes=step_outcomes)
                reset_outcomes = self._before_episode_reset(reset_ids, **before_reset)
                context._begin_episode(reset_ids)
                try:
                    with self._profiler.section("reset_objects_state"):
                        self.sim.reset_objects_state(
                            env_ids=reset_ids,
                            excluded_uids=self._detached_uids_for_reset,
                            excluded_sensor_uids=[
                                sensor.uid for sensor in self.sensors.values()
                            ],
                        )
                    for sensor in self.sensors.values():
                        sensor.reset(env_ids=reset_ids)
                        if isinstance(sensor, BaseSensor):
                            sensor._invalidate_samples(reset_ids)
                    with self._profiler.section("initialize_episode"):
                        if calibration is not None:
                            self._calibration_replay = replay
                        self._initialize_episode(reset_ids, **options)
                    if prepare is not None:
                        with self._profiler.section("episode_prepare"):
                            prepare()
                    if calibration is not None and (
                        prepare is not None or self._verify_calibration_on_reset
                    ):
                        calibration.verify(reset_ids)
                    self._reset_physical_objective(reset_ids)
                    self._elapsed_steps.index_fill_(
                        0, reset_ids.to(self._elapsed_steps.device), 0
                    )
                    with self.sim.render_frame(force_visualization=True):
                        with self._profiler.section("get_obs"):
                            observation_frame = self._capture_observation(**options)
                            obs = observation_frame.policy
                    reward_manager = getattr(self, "reward_manager", None)
                    if reward_manager is not None:
                        reward_manager.initialize_observation(
                            observation_frame, reset_ids
                        )
                    self._after_episode_reset(obs, reset_ids)
                    context._finish_initialization(reset_ids)
                    self._record_initial_observation(observation_frame, reset_ids)
                    if is_auto_reset:
                        # BaseEnv.step() consumes only reset_episode_outcomes.
                        info = {}
                    else:
                        with self._profiler.section("get_info"):
                            info = self.get_info(**options)
                        if (
                            getattr(self.cfg, "episode_context_in_info", True)
                            and "episode_context" not in info
                        ):
                            info["episode_context"] = context.snapshot()
                    if reset_outcomes:
                        info["reset_episode_outcomes"] = reset_outcomes
                except BaseException as error:
                    if calibration is not None:
                        calibration.invalidate(reset_ids)
                    context._abort_initialization(reset_ids, error)
                    raise
                finally:
                    if calibration is not None:
                        self._calibration_replay = None
        if request is not None and request.env is self:
            request.live = obs
        return obs, info

    def _task_success_before_reset(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Return task acceptance for recording the rows about to be reset."""
        return self.is_task_success()

    def _before_episode_reset(
        self, env_ids: torch.Tensor, **kwargs: Any
    ) -> dict[int, dict[str, Any]] | None:
        """Consume old recording buffers before the selected physical rows change."""

    @staticmethod
    def _cfg_record_episode_outcomes(cfg: Any) -> bool:
        """Resolve whether structured episode-outcome sealing is enabled."""
        value = getattr(cfg, "record_episode_outcomes", None)
        if value is None:
            return True
        if type(value) is not bool:
            raise TypeError("cfg.record_episode_outcomes must be a bool or None.")
        return value

    def _seal_step_outcomes(
        self,
        env_ids: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        info: dict[str, Any],
    ) -> dict[int, dict[str, Any]] | None:
        """Return the detached reports published before the selected rows reset."""

    def _after_episode_reset(self, obs: EnvObs, env_ids: torch.Tensor) -> None:
        """Seed selected recorders from the authoritative post-reset observation."""

    @staticmethod
    def _component_seed(name: str, seed: int) -> int:
        return (seed + zlib.crc32(name.encode("utf-8"))) % (2**63 - 1)

    def get_generator(self, name: str) -> torch.Generator:
        """Return a named component RNG rewound by explicit reset seeds.

        Each name has its own stream on the environment device. Ordinary
        selective resets consume the existing stream without rewinding it.

        Args:
            name: Stable name identifying the owning component.

        Returns:
            Persistent Torch generator for this component.
        """
        if not hasattr(self, "_component_generators"):
            self._component_generators: dict[str, torch.Generator] = {}
        if name not in self._component_generators:
            generator = torch.Generator(device=self.device)
            if self.cfg.seed is None:
                generator.seed()
            else:
                generator.manual_seed(self._component_seed(name, self.cfg.seed))
            self._component_generators[name] = generator
        return self._component_generators[name]

    @staticmethod
    def _apply_process_seed(seed: int) -> int:
        """Seed process RNGs without changing the caller's kernel policy."""
        cudnn_benchmark = torch.backends.cudnn.benchmark
        cudnn_deterministic = torch.backends.cudnn.deterministic
        try:
            effective_seed = set_seed(seed)
        finally:
            # Seeding selects random streams; it must not silently change the
            # caller's deterministic-kernel policy.
            torch.backends.cudnn.benchmark = cudnn_benchmark
            torch.backends.cudnn.deterministic = cudnn_deterministic
        return effective_seed

    def _set_seed(self, seed: int) -> int:
        """Set the effective environment seed and rewind seeded managers."""
        effective_seed = self._apply_process_seed(seed)
        self.cfg.seed = effective_seed
        for name, generator in getattr(self, "_component_generators", {}).items():
            generator.manual_seed(self._component_seed(name, effective_seed))
        event_manager = getattr(self, "event_manager", None)
        if event_manager is not None:
            event_manager.set_seed(effective_seed)
        return effective_seed

    def step(
        self,
        action: EnvAction,
        *,
        recording_active_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> Tuple[EnvObs, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Step the environment with the given action.

        Args:
            action: The action applied to the robot agent.
            recording_active_mask: Optional row selection for raw episode
                recording, independent of demonstration/rollout activity. The
                default uses the host's demonstration mask. This allows an
                explicit diagnostic settling tail without extending accepted
                rollout or segment boundaries.

        Returns:
            Observation, reward, terminated, truncated, and an info mapping.
            Completed rows may carry environment-owned ``terminal_outcomes``.
            Auto-reset also preserves owned ``terminal_observation`` rows,
            ``terminal_env_ids`` and a full ``terminal_observation_mask`` for
            time-limit bootstrapping; live observations contain reset states.
            Rewards and termination flags retain their pre-reset values even
            when a task returns views into state cleared by reset.
        """

        if recording_active_mask is not None:
            if (
                not isinstance(recording_active_mask, torch.Tensor)
                or recording_active_mask.shape != (self.num_envs,)
                or recording_active_mask.dtype != torch.bool
            ):
                raise ValueError(
                    "recording_active_mask requires one bool per environment row."
                )
            if (
                getattr(getattr(self, "observation_manager", None), "history", None)
                is None
            ):
                raise RuntimeError("recording_active_mask requires episode recording.")
            recording_active_mask = recording_active_mask.to(self.device).clone()

        request = _step_observation_request.get()
        if request is not None and request.env is not self:
            request = None
        if request is not None:
            request.live = None
            request.before_reset = None

        with self._profiler.section("step", is_root=True):
            with self._profiler.section("preprocess_action"):
                action = self._preprocess_action(action=action)
            with self._profiler.section("step_action"):
                action = self._step_action(action=action)

            with self._profiler.section("sim_update"):
                self._advance_physics()
            with self._profiler.section("update_sim_state"):
                self._update_sim_state(**kwargs)
            self._update_physical_objective()

            skip_sensors = (
                request is not None
                and request.allow_partial
                and self._can_skip_step_sensors()
            )
            with self.sim.render_frame():
                with self._profiler.section("get_obs"):
                    if skip_sensors:
                        observation_frame = ObservationFrame(
                            _get_proprio_obs(self),
                            {},
                            self.episode_context.episode_ids,
                            -1,
                        )
                    else:
                        observation_frame = self._capture_observation(**kwargs)
                    obs = observation_frame.policy
            self._after_observation(observation_frame)
            with self._profiler.section("get_info"):
                info = self.get_info(**kwargs)
            with self._profiler.section("reward"):
                rewards = self.get_reward(obs=obs, action=action, info=info)
                rewards = self._extend_reward(
                    rewards=rewards, obs=obs, action=action, info=info
                )

            # Apply postprocessing to the action after all computations are done.
            with self._profiler.section("postprocess_action"):
                action = self._postprocess_action(action=action)

            self._elapsed_steps += 1

            terminateds, truncateds = self._get_termination_flags(obs, info)

            dones = terminateds | truncateds

            reset_env_ids = None
            if skip_sensors:
                reset_env_ids = _done_env_ids(dones)
                if reset_env_ids.numel():
                    # Physics is still at the terminal boundary. Complete the
                    # same frame before hooks or selective reset reuse buffers.
                    sensors = self._get_sensor_obs(**kwargs)
                    if len(sensors.keys()):
                        obs["sensor"] = sensors

            with self._profiler.section("hook_after"):
                self._hook_after_sim_step(
                    observation_frame=observation_frame,
                    recording_active_mask=recording_active_mask,
                    obs=obs,
                    action=action,
                    rewards=rewards,
                    dones=dones,
                    info=info,
                    terminateds=terminateds,
                    truncateds=truncateds,
                    **kwargs,
                )

            replay = getattr(self, "_replay_no_auto_reset", False)
            no_auto_reset = getattr(self, "_demo_no_auto_reset", False)
            # The demo executor owns completion after its segment validators run.
            if not replay and getattr(self, "_demo_instruction_snapshot", None) is None:
                if reset_env_ids is None:
                    reset_env_ids = _done_env_ids(dones)
                if len(reset_env_ids) > 0:
                    if isinstance(info, TensorDict):
                        info = info.to_dict()
                    step_outcomes = (
                        self._seal_step_outcomes(
                            reset_env_ids, terminateds, truncateds, info
                        )
                        if BaseEnv._cfg_record_episode_outcomes(
                            getattr(self, "cfg", None)
                        )
                        else None
                    )
                    sealed_rows = getattr(self, "_last_sealed_step_rows", None)
                    if sealed_rows is not None:
                        self._last_sealed_step_rows = None
                    if not no_auto_reset:
                        # Task implementations may return reset-owned buffers.
                        rewards = rewards.clone()
                        terminateds = terminateds.clone()
                        truncateds = truncateds.clone()
                        # Snapshot completed rows before reset reuses buffers.
                        info["terminal_env_ids"] = reset_env_ids.clone()
                        info["terminal_observation_mask"] = (
                            truncateds & ~terminateds
                        ).clone()
                        info["terminal_observation"] = self._terminal_observation(
                            obs, reset_env_ids, **kwargs
                        )
                        with self._profiler.section("auto_reset"):
                            if (
                                request is not None
                                and not request.allow_partial
                                and len(reset_env_ids) < self.num_envs
                            ):
                                # An outer wrapper may truncate the remaining rows.
                                request.preserve_before_reset(obs)
                            obs, reset_info = self.reset(
                                options=_AutoResetOptions(
                                    reset_env_ids, step_outcomes, sealed_rows
                                )
                            )
                        if reset_info.get("reset_episode_outcomes"):
                            info.setdefault("terminal_outcomes", {}).update(
                                reset_info["reset_episode_outcomes"]
                            )

        if request is not None:
            request.live = obs
        return obs, rewards, terminateds, truncateds, info

    def _terminal_observation(
        self, obs: EnvObs, env_ids: torch.Tensor, **kwargs: Any
    ) -> EnvObs:
        """Snapshot the finished transition rows before reset reuses their buffers."""
        if isinstance(obs, TensorDict):
            return obs[env_ids]
        return torch.utils._pytree.tree_map(lambda value: value[env_ids], obs)

    def add_detached_uids_for_reset(self, uids: List[str]) -> None:
        """Add the UIDs of objects that are detached from automatic reset.

        Args:
            uids: The list of UIDs to be detached from automatic reset.
        """
        self._detached_uids_for_reset.extend(uids)

    def _shutdown_steps(self, *, initializing: bool) -> Iterator[Callable[[], None]]:
        """Yield environment cleanup operations while the World is still alive."""
        if not initializing:
            yield self._profiler.report

    def close(self, *, exit_process: bool | None = None) -> None:
        """Finalize the environment and synchronously close its simulation.

        Gymnasium also calls this on context exit. Repeated calls do not write
        data or tear down native resources twice. A previous failure is reported
        again. Normal closure returns to the caller regardless of the legacy
        simulator exit setting.

        Args:
            exit_process: Only an explicit True requests legacy process exit
                after successful environment cleanup. Omit for normal use.
        """
        # Gymnasium wrappers call close() from their own __exit__. Preserve the
        # active exception there as well as when closing an unwrapped environment.
        self._close_owned_resources(sys.exception(), exit_process=exit_process)

    def _close_owned_resources(
        self,
        failure: BaseException | None,
        *,
        exit_process: bool | None = None,
        initializing: bool = False,
    ) -> None:
        with self._close_lock:
            if self._closed:
                if self._close_error is not None and self._close_error is not failure:
                    raise self._close_error
                return
            self._closed = True
            if failure is not None:
                _clear_failure_frames(failure)

            errors: list[BaseException] = []
            try:
                for release in self._shutdown_steps(initializing=initializing):
                    try:
                        release()
                    except BaseException as error:
                        _clear_failure_frames(error)
                        errors.append(error)
            except BaseException as error:
                # Even incomplete initialization must reach the simulator.
                _clear_failure_frames(error)
                errors.append(error)

            if errors and isinstance(errors[0], Exception):
                cause = errors[0]
                errors[0] = RuntimeError(
                    f"Failed to close {type(self).__name__} cleanly: {cause}"
                )
                errors[0].__cause__ = cause

            try:
                if exit_process is True and not errors and failure is None:
                    self.sim.destroy(exit_process=True)
                else:
                    self.sim.close()
            except BaseException as error:
                errors.append(error)

            if not errors:
                return
            first = errors[0]
            for extra in errors[1:]:
                first.add_note(f"Additional cleanup failure: {extra!r}")
            self._close_error = first
            if failure is not None and not (
                isinstance(failure, SystemExit) and failure.code in (None, 0)
            ):
                for error in errors:
                    failure.add_note(f"Environment cleanup also failed: {error!r}")
                return
            raise first


def _get_proprio_obs(env: BaseEnv) -> TensorDict:
    """Read the current robot state using the policy's joint selection."""
    with env._profiler.section("proprio"):
        # A Python index list makes each proprioception field upload its
        # own indices. Reuse the device index until the selection changes.
        selection = (tuple(env.active_joint_ids), env.device)
        cached = getattr(env, "_proprio_joint_index_cache", None)
        if cached is None or cached[0] != selection:
            cached = (
                selection,
                torch.tensor(selection[0], dtype=torch.long, device=env.device),
            )
            env._proprio_joint_index_cache = cached
        proprioception = env.robot.get_proprioception()
        manager = getattr(env, "observation_manager", None)
        if manager is not None and manager.is_capturing:
            from .managers.observations import _capture_proprioception

            _capture_proprioception(env, proprioception)
        return TensorDict(
            dict(robot=proprioception.apply(lambda x: x[:, cached[1]])),
            batch_size=[env.num_envs],
            device=env.device,
        )
