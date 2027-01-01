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
"""Gym host for legacy Warp callbacks and graph-connected functional transitions."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Callable, ClassVar, TYPE_CHECKING

import torch
from tensordict import TensorDict

from embodichain.lab.differentiation import DifferentiationSpec
from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv, EmbodiedEnvCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg
from embodichain.lab.sim.diff import NewtonStepFunc
from embodichain.utils import logger

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from embodichain.lab.sim.diff import DifferentiableDynamicsView

__all__ = ["DifferentiableEnv"]


class DifferentiableEnv(EmbodiedEnv):
    """Simulation base with an APG-ready :meth:`step`.

    Set ``cfg.differentiation`` for explicit kinematics, physics or learned
    dynamics. Implement _map_action, _observe and _evaluate_transition on
    read-only functional tensors. Tasks that omit this field retain the
    original Warp callback and deferred-reset contract.

    A task whose control changes inside one control step, for example through
    actuator dynamics, sets ``_interval_control`` and implements
    :meth:`_map_interval_action` instead of :meth:`_map_action`.
    """

    #: Evaluate the control at every physics interval instead of holding one
    #: control for the whole control step.
    _interval_control: ClassVar[bool] = False

    def __init__(
        self,
        cfg: EmbodiedEnvCfg,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._validate_diff_cfg(cfg)
        self.graph_capture_mode = False
        super().__init__(cfg, *args, **kwargs)
        self._truncate_backward_at: int | None = getattr(
            cfg, "truncate_backward_at", None
        )

    @staticmethod
    def _validate_diff_cfg(cfg: EmbodiedEnvCfg) -> None:
        physics_cfg = cfg.sim_cfg.physics_cfg
        if not isinstance(physics_cfg, NewtonPhysicsCfg):
            logger.log_error(
                "DifferentiableEnv requires NewtonPhysicsCfg, "
                f"got {type(physics_cfg).__name__}."
            )
        if not physics_cfg.requires_grad:
            logger.log_error(
                "DifferentiableEnv requires requires_grad=True on "
                "the NewtonPhysicsCfg."
            )

    _supports_differentiation = True
    #: Managed tasks set this to read detached images of the configured sensors
    #: through :meth:`_camera_observation`. A deployment of such a task that
    #: configures sensors runs with a native renderer instead of NoRender and
    #: cannot be captured in a CUDA graph; one without sensors is unchanged.
    _camera_observations = False
    _reads_cameras = False
    _managed = False
    _replaying = False
    _supports_replay = False
    _graph_capture_mode = False

    @property
    def graph_capture_mode(self) -> bool:
        """Whether the transition is being captured in or replayed from a CUDA graph."""
        return self._graph_capture_mode

    @graph_capture_mode.setter
    def graph_capture_mode(self, value: bool) -> None:
        if value and self._reads_cameras:
            # A replayed graph would not render again and would reuse the
            # images of the captured rollout.
            raise RuntimeError(
                "Camera observations cannot be captured in a CUDA graph; use an "
                "eager update."
            )
        self._graph_capture_mode = bool(value)

    def _setup_scene(self, **kwargs: Any) -> None:
        cfg = self.cfg
        self._validate_diff_cfg(cfg)
        option = cfg.differentiation
        self._managed = option is not None
        native = cfg.sim_cfg.physics_cfg.to_dexsim_cfg(
            cfg.sim_cfg.gpu_id, num_envs=cfg.num_envs
        )
        adjoint = getattr(native.solver_cfg, "adjoint", None)
        if (
            adjoint is not None
            and adjoint.enabled
            and (option is None or option.mode != "dynamics")
        ):
            raise ValueError(
                "An enabled DexUni adjoint requires env.differentiation.mode=dynamics."
            )
        if self._managed:
            option.validate()
            if option.mode != "dynamics" and (option.params or option.actuator_names):
                raise ValueError(
                    "Named physics parameters and actuators require dynamics mode."
                )
            if option.mode == "kinematics" and self._interval_control:
                raise ValueError(
                    "Kinematics mode does not support per-interval control."
                )
            if cfg.sim_cfg.arena_collision_policy != "isolated":
                raise ValueError(
                    "Per-environment gradients require isolated arena collisions."
                )
            if option.mode == "dynamics" and not (
                adjoint is not None and adjoint.enabled
            ):
                raise ValueError("dynamics requires an enabled DexUni MuJoCo adjoint.")
            if option.mode == "ndm" and (
                native.num_substeps != 1 or native.collision_pipeline_cfg is not None
            ):
                raise ValueError("NeRD requires num_substeps=1 and collision_cfg=None.")
            unsupported = [
                name
                for name in (
                    "actions",
                    "events",
                    "rewards",
                    "observations",
                    "dataset",
                    "objective",
                    "rl_task",
                    "task_program",
                    "record_trajectory",
                    "init_rollout_buffer",
                    "record_episode_outcomes",
                    "replay",
                )
                if getattr(cfg, name, None)
            ]
            cameras = self._reads_cameras = bool(
                cfg.enable_sensor and self._sensor_configs()
            )
            if cameras and not self._camera_observations:
                unsupported.append("sensor")
            if unsupported:
                raise ValueError(
                    f"Isolated differentiable steps cannot consume {unsupported}."
                )
            if cameras and option.mode == "kinematics":
                raise ValueError(
                    "Camera observations are not supported in kinematics mode."
                )
            renderer = cfg.sim_cfg.render_cfg.renderer
            if (
                not cfg.sim_cfg.headless
                or cfg.sim_cfg.web
                or cfg.sim_cfg.visualization.backend != "none"
                or cfg.sim_cfg.physics_cfg.sync_to_renderer is True
                or (not cameras and renderer not in ("auto", "no-render"))
            ):
                raise ValueError("Functional training requires headless NoRender.")
            if cameras and renderer == "no-render":
                raise ValueError("Camera observations require a native renderer.")
            cfg.record_episode_outcomes = False
            if (
                type(self).step is not DifferentiableEnv.step
                or type(self).reset is not DifferentiableEnv.reset
            ):
                raise ValueError(
                    "Managed tasks must use the DifferentiableEnv step and reset hooks."
                )
        super()._setup_scene(**kwargs)
        if (
            self._managed
            and not self._reads_cameras
            and getattr(self.sim, "has_native_renderer", False)
        ):
            raise ValueError("Functional training requires headless NoRender.")

    def _init_sim_state(self, **kwargs: Any) -> None:
        super()._init_sim_state(**kwargs)
        if not self._managed:
            self.differentiation_spec = DifferentiationSpec(
                "kinematics", "deferred", self.step_dt, recurrent_grad=False
            )
            return
        from embodichain.lab.sim.diff._transition import _SceneTransition

        cfg = self.cfg.differentiation
        self._executor = _SceneTransition(self.sim, cfg, self.cfg.sim_steps_per_control)
        self.differentiation_spec = DifferentiationSpec(
            cfg.mode,
            "same_step",
            self.step_dt,
            terminal_batch=True,
            checkpoint_replay=self._supports_replay,
            physics_params=bool(cfg.params),
            signals=self._differentiation_signals(),
        )
        self._started = False
        self._state = self._executor.initial
        self._all_env_ids = torch.arange(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._setup_differentiation()
        # BaseEnv asks for the space before the first user reset.
        with torch.no_grad():
            preview_rng = torch.Generator(device=self.device).manual_seed(0)
            custom_phys = self._initial_physical_state(
                self._all_env_ids, preview_rng, self._executor.initial
            )
            if custom_phys is not None:
                self._state = custom_phys
            self._task_state = self._initial_task_state(self._all_env_ids, preview_rng)
            self._obs = self._observe(self._state, self._task_state)

    def _setup_differentiation(self) -> None:
        """Optional hook run after transition binding and before preview reset.

        Override to resolve joint/body handles from :attr:`dynamics_view` or
        configure task-owned buffers without repeating preview resets.
        """

    @property
    def dynamics_view(self) -> DifferentiableDynamicsView:
        """Read-only view over DexUni differentiable MuJoCo dynamics state."""
        if not self._managed or self.cfg.differentiation.mode != "dynamics":
            raise RuntimeError(
                "dynamics_view is only available in managed dynamics mode."
            )
        self._require_active_managed()
        return self._executor.dynamics_view

    def _differentiation_signals(self) -> frozenset[str]:
        """Declare per-transition info signal names exposed by this managed task."""
        if (
            self._managed
            and self.cfg.differentiation.mode == "dynamics"
            and self.sim_cfg.physics_cfg.num_substeps == 1
        ):
            return frozenset({"contact_impulse"})
        return frozenset()

    def _require_active_managed(self) -> None:
        if getattr(self, "_closed", False):
            raise RuntimeError("DifferentiableEnv is closed.")
        self._executor.check_current()

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        """Return an optional full-batch physical reset state for selected rows.

        Returning ``None`` resets selected environments to ``base`` (the
        detached scene initial state). Subclasses that randomize initial joint
        or body states return a full-batch ``FunctionalSolverState`` matching
        ``base``; only rows corresponding to ``ids`` are applied on partial
        resets.
        """
        return None

    def _functional_state_from_mujoco(
        self, mj_state: torch.Tensor
    ) -> FunctionalSolverState:
        """Build a detached ``FunctionalSolverState`` from batched MuJoCo ``(B, nq + nv)``."""
        if not self._managed:
            raise RuntimeError(
                "_functional_state_from_mujoco requires a managed DifferentiableEnv."
            )
        self._require_active_managed()
        return self._executor.functional_state_from_mujoco(mj_state)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        """Return fresh task memory for selected rows, in the supplied order."""
        return {}

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Encode one control as full Newton coordinates, targets/wrenches or joint_f."""
        raise NotImplementedError

    def _map_interval_action(
        self,
        state: FunctionalSolverState,
        action: torch.Tensor,
        task: dict[str, torch.Tensor],
        interval: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Encode the control of one physics interval and carry task memory.

        Used instead of :meth:`_map_action` when ``_interval_control`` is set.
        The hook runs once per ``sim_steps_per_control`` interval, in order.
        ``state`` is the functional state at the start of that interval and
        ``task`` is the memory returned for the previous interval, starting
        from the current task memory. The memory returned for the last
        interval is the ``task`` passed to :meth:`_evaluate_transition`.

        Args:
            state: Functional state at the start of the interval.
            action: Policy action of the enclosing control step.
            task: Task memory carried from the previous interval.
            interval: Zero-based interval index inside the control step.

        Returns:
            The interval control, in the same format as :meth:`_map_action`,
            and the task memory carried to the next interval.
        """
        raise NotImplementedError

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor | TensorDict:
        """Read an observation from the functional state without sampling or mutation."""
        raise NotImplementedError

    def _camera_observation(self, state: FunctionalSolverState) -> TensorDict:
        """Render the configured sensors at ``state`` and return their data.

        Available to managed dynamics tasks that set
        :attr:`_camera_observations`, in deployments that configure sensors.
        The detached state is copied to the live
        scene, published to the renderer once and every configured sensor is
        read, so the images belong to ``state`` whether it is a successor, a
        reset state or the construction preview. The images carry no gradient:
        a policy that consumes them still receives the gradient of the return
        with respect to its actions through the differentiable transition. Such
        a deployment refuses CUDA graph capture, because a replayed graph would
        not render again.

        Args:
            state: Functional state to observe.

        Returns:
            Sensor names mapped to their data, as :meth:`_get_sensor_obs`
            returns them. The tensors are owned by the sensors and are
            overwritten by the next call.

        Raises:
            RuntimeError: If the task did not opt in or configures no sensor.
        """
        if not self._reads_cameras:
            raise RuntimeError(
                "_camera_observation requires a managed task that sets "
                "_camera_observations and configures sensors."
            )
        with torch.no_grad():
            self._executor.publish(state)
            self.sim.sync_render_state()
            return self._get_sensor_obs()

    def _evaluate_transition(
        self,
        previous: FunctionalSolverState,
        action: torch.Tensor,
        successor: FunctionalSolverState,
        task: dict[str, torch.Tensor],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        dict[str, Any],
    ]:
        """Return reward, termination, truncation, successor task memory and info."""
        raise NotImplementedError

    def add_events(self, named_cfg: object) -> None:
        """Reject event additions on isolated managed differentiable scenes."""
        if not self._managed:
            super().add_events(named_cfg)
            return
        if named_cfg is None:
            return
        additions = dict(
            named_cfg if isinstance(named_cfg, Mapping) else vars(named_cfg)
        )
        if additions:
            raise ValueError("Isolated differentiable steps cannot consume ['events'].")

    def get_obs(self, **kwargs: Any) -> torch.Tensor | TensorDict:
        """Read the cached functional observation or the legacy Gym observation."""
        return self._obs if self._managed else super().get_obs(**kwargs)

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[torch.Tensor | TensorDict, dict[str, Any]]:
        """Reset selected rows without changing any peer's computation graph.

        Args:
            seed: Optional seed for a full reset.
            options: Optional unique environment indices under ``reset_ids``.

        Returns:
            Full observation batch and reset information.
        """
        if not self._managed:
            return super().reset(seed=seed, options=options)
        if self._closed:
            raise RuntimeError("DifferentiableEnv is closed.")
        options = dict(options or {})
        reset_ids = options.pop("reset_ids", None)
        if options:
            raise ValueError(
                f"Unsupported functional reset options: {sorted(options)}."
            )
        context = self.episode_context
        with context._validated_ids_scope(reset_ids) as ids:
            rows = context._rows(ids)
            full = len(rows) == self.num_envs
            if not full and (not self._started or seed is not None):
                raise ValueError(
                    "Initial and seeded resets must cover the whole batch."
                )
            if not rows:
                return self._obs, {}
            if seed is not None:
                self._set_seed(seed)
            rng = self.get_generator("differentiation")
            base = getattr(self._executor, "initial", None)
            reset_phys = None
            if base is not None:
                with torch.no_grad():
                    reset_phys = self._initial_physical_state(ids, rng, base)
            if reset_phys is None:
                state = self._executor.reset_rows(self._state, ids, rows)
            else:
                state = self._executor.reset_rows(
                    self._state, ids, rows, reset_state=reset_phys
                )
            if not self._replaying:
                context._begin_episode(ids)
            try:
                with torch.no_grad():
                    fresh = self._initial_task_state(ids, rng)
                if fresh.keys() != self._task_state.keys():
                    raise ValueError("Task state layout changed during reset.")
                task = {}
                for key, old in self._task_state.items():
                    value = fresh[key]
                    if value.shape != (len(rows), *old.shape[1:]):
                        raise ValueError(f"Invalid reset layout for {key!r}.")
                    if full:
                        task[key] = torch.empty_like(old).index_copy_(
                            0, ids, value.detach()
                        )
                    else:
                        task[key] = old.index_copy(0, ids, value.detach())
                fresh_obs = self._observe(state, task)
                if not full:
                    mask = torch.zeros(
                        self.num_envs, device=self.device, dtype=torch.bool
                    )
                    mask[ids] = True
                    fresh_obs = torch.where(
                        mask.reshape((-1,) + (1,) * (fresh_obs.ndim - 1)),
                        fresh_obs,
                        self._obs,
                    )
                self._state, self._task_state, self._obs = state, task, fresh_obs
                self._elapsed_steps.index_fill_(0, ids, 0)
                self._started = True
                if not self._replaying:
                    context._finish_initialization(ids)
            except BaseException as exc:
                self._started = False
                if not self._replaying:
                    context._abort_initialization(ids, exc)
                raise
        return self._obs, {}

    def _functional_step(self, action: torch.Tensor) -> tuple[
        torch.Tensor | TensorDict,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, Any],
    ]:
        if self._closed:
            raise RuntimeError("DifferentiableEnv is closed.")
        if not self._started:
            raise RuntimeError("Call reset() before a functional step.")
        action = torch.as_tensor(action, device=self.device, dtype=torch.float32)
        if action.shape != (self.num_envs, *self.single_action_space.shape):
            raise ValueError(f"Incorrect action shape {action.shape}.")
        task_state = self._task_state
        if self._interval_control:
            memory = [task_state]

            def interval_control(
                interval_state: FunctionalSolverState, interval: int
            ) -> Mapping[str, torch.Tensor]:
                control, memory[0] = self._map_interval_action(
                    interval_state, action, memory[0], interval
                )
                return control

            successor, signals = self._executor.advance(self._state, interval_control)
            task_state = memory[0]
        else:
            control = self._map_action(self._state, action)
            successor, signals = self._executor.advance(self._state, control)
        reward, terminated, truncated, task, info = self._evaluate_transition(
            self._state, action, successor, task_state
        )
        if (
            any(
                v.shape != (self.num_envs,) or v.device != action.device
                for v in (reward, terminated, truncated)
            )
            or not reward.is_floating_point()
            or terminated.dtype != torch.bool
            or truncated.dtype != torch.bool
        ):
            raise ValueError(
                "Expected device-local floating rewards and boolean flags of shape [num_envs]."
            )
        obs = self._observe(successor, task)
        self._state, self._task_state, self._obs = successor, task, obs
        self._elapsed_steps += 1
        truncated = truncated | (self._elapsed_steps >= self.max_episode_steps)
        if self.cfg.ignore_terminations:
            terminated = torch.zeros_like(terminated)
        info = {**info, **signals}
        done = terminated | truncated
        if self.graph_capture_mode:
            info["terminal_observation"] = obs
            info["terminal_observation_mask"] = truncated & ~terminated
            obs = self._branchless_auto_reset(done)
        else:
            ids = done.nonzero().flatten()
            if ids.numel():
                info["terminal_observation"] = obs.clone()
                info["terminal_observation_mask"] = truncated & ~terminated
                obs, _ = self.reset(options={"reset_ids": ids})
        return obs, reward, terminated, truncated, info

    def _branchless_auto_reset(self, done: torch.Tensor) -> torch.Tensor | TensorDict:
        """Reset completed environments purely on-device without CPU-GPU syncs."""
        ids = self._all_env_ids
        rng = self.get_generator("differentiation")
        with torch.no_grad():
            reset_phys = self._initial_physical_state(ids, rng, self._executor.initial)
            fresh_task = self._initial_task_state(ids, rng)
        state = self._executor.reset_rows_branchless(
            self._state, done, reset_state=reset_phys
        )
        if fresh_task.keys() != self._task_state.keys():
            raise ValueError("Task state layout changed during reset.")
        task: dict[str, torch.Tensor] = {}
        for key, old in self._task_state.items():
            value = fresh_task[key]
            if value.shape != old.shape:
                raise ValueError(f"Invalid reset layout for {key!r}.")
            mask = done.reshape((-1,) + (1,) * (old.ndim - 1))
            task[key] = torch.where(mask, value.detach(), old)
        fresh_obs = self._observe(state, task)
        if isinstance(fresh_obs, TensorDict):
            obs: torch.Tensor | TensorDict = TensorDict(
                {
                    k: torch.where(
                        done.reshape((-1,) + (1,) * (v.ndim - 1)), v, self._obs[k]
                    )
                    for k, v in fresh_obs.items()
                },
                batch_size=fresh_obs.batch_size,
                device=fresh_obs.device,
            )
        else:
            obs_mask = done.reshape((-1,) + (1,) * (fresh_obs.ndim - 1))
            obs = torch.where(obs_mask, fresh_obs, self._obs)
        self._state, self._task_state, self._obs = state, task, obs
        self._elapsed_steps = torch.where(
            done, torch.zeros_like(self._elapsed_steps), self._elapsed_steps
        )
        return self._obs

    def detach_state(self) -> torch.Tensor | TensorDict:
        """Detach recurrent tensors while keeping episode progress and parameters."""
        if not self._managed:
            raise RuntimeError("Legacy Warp tasks own their recurrent state.")
        self._require_active_managed()
        s = self._state
        self._state = type(s)(
            {k: v.detach() for k, v in s.physical.items()},
            {k: v.detach() for k, v in s.history.items()},
            s.valid_history_lengths,
        )
        self._task_state = {k: v.detach() for k, v in self._task_state.items()}
        self._obs = self._obs.detach()
        return self._obs

    def physics_param_bounds(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Return bounds for the selected physical parameters."""
        if self._managed:
            self._require_active_managed()
        return (
            self._executor.binding.physics_param_bounds()
            if self.differentiation_spec.physics_params
            else {}
        )

    def default_physics_params(
        self, *, batched: bool = True
    ) -> dict[str, torch.Tensor]:
        """Return detached nominal values, optionally batched by world."""
        if self._managed:
            self._require_active_managed()
        return (
            self._executor.binding.default_physics_params(batched=batched)
            if self.differentiation_spec.physics_params
            else {}
        )

    def set_physics_params(self, params: Mapping[str, torch.Tensor] | None) -> None:
        """Bind named parameters to future steps without detaching their gradients."""
        if self._managed:
            self._require_active_managed()
        if not self.differentiation_spec.physics_params:
            raise ValueError("This task exposes no differentiable physics parameters.")
        self._executor.binding.set_physics_params(params)

    @contextmanager
    def checkpoint_replay(self) -> Iterator[None]:
        """Isolate synthetic backward steps from the host episode ledger."""
        if self._replaying or not self.differentiation_spec.checkpoint_replay:
            raise RuntimeError("Cannot begin a checkpoint replay for this task.")
        self._replaying = True
        try:
            yield
        finally:
            self._replaying = False

    def capture_checkpoint_state(
        self,
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, Any]]:
        """Return connected continuous tensors plus discrete state for replay."""
        if self._closed:
            raise RuntimeError("DifferentiableEnv is closed.")
        if not self.differentiation_spec.checkpoint_replay or not self._started:
            raise RuntimeError("Task is not ready for checkpoint replay.")
        self._executor.check_current()
        s = self._state
        tensors = []
        fields = []
        for group in (s.physical, s.history, self._task_state):
            layout = {}
            for key, value in group.items():
                if value.is_floating_point():
                    layout[key] = len(tensors)
                    tensors.append(value)
                else:
                    layout[key] = value.clone()
            fields.append(layout)
        return tuple(tensors), {
            "binding": id(self._executor),
            "fields": fields,
            "lengths": (
                None
                if s.valid_history_lengths is None
                else s.valid_history_lengths.clone()
            ),
            "elapsed": self._elapsed_steps.clone(),
            "rng": (
                None
                if self.graph_capture_mode
                else self.get_generator("differentiation").get_state()
            ),
        }

    def restore_checkpoint_state(
        self, state_tensors: tuple[torch.Tensor, ...], metadata: dict[str, Any]
    ) -> torch.Tensor | TensorDict:
        """Restore a functional block within its owning Scene.

        Args:
            state_tensors: Connected physical, history and task inputs.
            metadata: Layout, counter and reset-generator state.

        Returns:
            The reconstructed current observation, without resampling.
        """
        if self._closed:
            raise RuntimeError("DifferentiableEnv is closed.")
        if not self.differentiation_spec.checkpoint_replay or metadata["binding"] != id(
            self._executor
        ):
            raise ValueError("Incompatible functional checkpoint.")
        self._executor.check_current()
        physical, history, task = (
            {
                k: state_tensors[v] if isinstance(v, int) else v.clone()
                for k, v in group.items()
            }
            for group in metadata["fields"]
        )
        lengths = None if metadata["lengths"] is None else metadata["lengths"].clone()
        state = type(self._state)(physical, history, lengths)
        self._elapsed_steps = metadata["elapsed"].clone()
        rng_state = metadata.get("rng")
        if rng_state is not None and not self.graph_capture_mode:
            self.get_generator("differentiation").set_state(rng_state.cpu())
        self._state, self._task_state = state, task
        self._obs = self._observe(state, task)
        return self._obs

    def close(self) -> None:
        """Release functional tensors and Scene references before native teardown."""
        if self._managed:
            self._started = False
            self._executor = self._state = self._task_state = self._obs = None
        super().close()

    # -- subclass contract ------------------------------------------------ #

    def _functional_state_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return recurrent state tensors forwarded through autograd.

        The default environment has no functional state. Subclasses that keep
        differentiable state between steps return it here in the same order as
        the Warp arrays accepted by :meth:`_apply_action_kernel`. Their output
        hook must expose each next-state tensor through ``_order`` and
        ``_grad_track`` before retaining that same tensor for the next step.

        Returns:
            Functional state tensors for the current control step.
        """
        return ()

    def _apply_action_kernel(
        self,
        action_wp: Any,
        *state_wps: Any,
        tape: Any,
    ) -> None:
        """Write an action for the task-defined kinematics callback.

        Functional state arrays follow ``action_wp`` and ``tape`` is always
        keyword-only, so state cannot collide with the tape argument. The hook
        receives no solver control because :class:`DifferentiableEnv` never
        advances Newton dynamics.
        """
        del state_wps
        raise NotImplementedError(
            "DifferentiableEnv subclasses must implement "
            "_apply_action_kernel(action_wp, *state_wps, tape=tape)."
        )

    def _read_outputs(self, final_state: Any) -> dict:
        """Read the post-step observation and reward as torch tensors.

        Must return a dict with keys ``"obs"``, ``"reward"``,
        ``"terminated"``, ``"truncated"``, plus the ``_order`` and
        ``_grad_track`` metadata expected by
        :class:`NewtonStepFunc`. ``obs`` and ``reward`` should be torch
        tensors backed by ``wp.to_torch`` of grad-tracked Warp arrays.
        """
        raise NotImplementedError(
            "DifferentiableEnv subclasses must implement _read_outputs(final_state)."
        )

    def _make_kinematic_step_fn(self) -> Callable[[], Any]:
        """Return the task-defined kinematics callback.

        Raises:
            NotImplementedError: If the subclass has no kinematics hook.
        """
        raise NotImplementedError(
            "DifferentiableEnv requires _make_kinematic_step_fn()."
        )

    # -- gym surface ------------------------------------------------------ #

    def step(self, action: torch.Tensor) -> tuple[
        torch.Tensor | TensorDict,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, Any],
    ]:
        """Advance one differentiable control step.

        Managed transitions return reset observations and a graph-connected
        full terminal batch. On the legacy callback path terminal rows
        auto-reset only when the call cannot retain
        a Warp tape for backward. A grad-tracked step returns terminal
        observations unchanged and records ``deferred_reset_ids`` in ``info``;
        callers must run backward before resetting those environments.
        """
        if self._managed:
            return self._functional_step(action)
        if not isinstance(action, torch.Tensor):
            action = torch.as_tensor(action, dtype=torch.float32)
        functional_state = tuple(self._functional_state_tensors())
        retains_tape_for_backward = bool(
            torch.is_grad_enabled()
            and (
                action.requires_grad
                or any(
                    bool(getattr(state, "requires_grad", False))
                    for state in functional_state
                )
            )
        )
        sim_state = self._build_sim_state_dict(action)
        outputs = NewtonStepFunc.apply(action, sim_state, *functional_state)
        obs, reward, terminated, truncated = outputs[:4]
        info = sim_state["last_info"]

        done_mask = terminated | truncated
        if done_mask.any():
            reset_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)
            if retains_tape_for_backward:
                info["requires_reset_after_backward"] = True
                info["deferred_reset_ids"] = reset_ids.detach().clone()
            else:
                fresh_obs, _ = self.reset(options={"reset_ids": reset_ids})
                obs = torch.where(
                    done_mask.unsqueeze(-1).expand_as(obs),
                    fresh_obs.detach(),
                    obs,
                )
        return obs, reward, terminated, truncated, info

    def _build_sim_state_dict(self, action: torch.Tensor) -> dict:
        del action
        return {
            "manager": self.sim,
            "action_kernel": self._wrap_action_kernel(),
            "kernel_args": (),
            "obs_reward_fn": self._read_outputs,
            "last_info": {},
            "step_fn": self._make_kinematic_step_fn(),
        }

    def _wrap_action_kernel(self) -> Callable[..., None]:
        """Adapt the task action hook to :class:`NewtonStepFunc`."""
        env = self

        def _inner(action_wp: Any, tape: Any, *state_wps: Any) -> None:
            env._apply_action_kernel(action_wp, *state_wps, tape=tape)

        return _inner
