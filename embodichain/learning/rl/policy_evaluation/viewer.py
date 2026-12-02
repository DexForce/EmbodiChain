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

"""Connect an EmbodiChain task Viewer to Motion Policy Evaluator."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from dexsim.kit.motion_policy import (
    EvaluationFrame,
    PolicyContext,
    PolicyOutput,
    RunOptions,
    create_motion_policy_evaluator,
)
from dexsim.kit.motion_policy.controls import KeyboardControls, print_controls
from dexsim.kit.motion_policy.types import EnvironmentStep

from embodichain.learning.rl._module_modes import _restore_module_modes
from embodichain.learning.rl.evaluation import (
    _terminal_episode_outcome,
    convert_policy_action_for_env,
    infer_policy_action,
)
from embodichain.learning.rl.runtime import PolicyRuntime

from ._viewer_camera import _ViewerCamera
from .camera import PolicyViewerCameraCfg

__all__ = [
    "EmbodiChainTaskEnvironment",
    "EmbodiChainTaskPolicyAdapter",
    "NativeViewerResult",
    "evaluate_native_viewer",
]

_MISSING = object()


@dataclass(frozen=True)
class NativeViewerResult:
    """Result of visualizing one Policy in its EmbodiChain task."""

    task_id: str
    reason: str
    simulation_time: float
    simulation_steps: int
    control_steps: int
    effective_duration: float
    requested_duration: float | None
    episodes: tuple[Mapping[str, Any], ...]
    metrics: Mapping[str, float]


class EmbodiChainTaskPolicyAdapter:
    """Run an EmbodiChain Policy from the task observation in each frame."""

    def __init__(self, policy: torch.nn.Module, device: torch.device):
        self.policy = policy
        self.device = device
        self._previous_modes: list[tuple[torch.nn.Module, bool]] | None = None

    def setup(self, context: PolicyContext) -> None:
        """Select deterministic inference for this evaluation."""
        del context
        if self._previous_modes is None:
            self._previous_modes = [
                (module, module.training) for module in self.policy.modules()
            ]
        self.policy.eval()

    def reset(self, frame: EvaluationFrame) -> None:
        """Validate that the Environment supplied the next observation."""
        if frame.observation is None:
            raise RuntimeError("EmbodiChain task frame has no observation")

    @torch.no_grad()
    def infer(self, frame: EvaluationFrame) -> PolicyOutput:
        """Run the same observation and deterministic Policy path as RL evaluation."""
        if frame.observation is None:
            raise RuntimeError("EmbodiChain task frame has no observation")
        action = infer_policy_action(
            self.policy,
            frame.observation,
            device=self.device,
            num_envs=1,
        )
        return PolicyOutput(action=action)

    def metrics(self) -> dict[str, float]:
        """Return Policy-side metrics."""
        return {}

    def close(self) -> None:
        """Restore each module's mode from before evaluation, once."""
        if self._previous_modes is not None:
            _restore_module_modes(self._previous_modes)
            self._previous_modes = None


class EmbodiChainTaskEnvironment:
    """Expose one original EmbodiChain RL Environment to the Evaluator."""

    def __init__(
        self,
        env: Any,
        *,
        seed: int,
        command: Sequence[float] | None = None,
        keymap: str = "wasd",
    ) -> None:
        if int(env.num_envs) != 1:
            raise ValueError("Visual task evaluation requires num_envs=1")
        self.env = env
        self._base_env = getattr(env, "unwrapped", env)
        world = self._world()
        if world is None or not self._base_env.sim.is_viewer_open:
            raise ValueError(
                "Viewer evaluation requires an initialized simulator window"
            )
        self._seed = seed
        self._first_reset = True
        self._reset_key_down = False
        self._tracking_key_down = False
        self._camera: _ViewerCamera | None = None
        self._control_step = 0
        self._frame: EvaluationFrame | None = None
        self._episode_return = 0.0
        self._episode_length = 0
        self._episodes: list[dict[str, Any]] = []
        self._reported_metrics: dict[str, float] = {}
        self._closed = False
        self._policy_context = _policy_context_from_env(self._base_env)
        self._command, self._keyboard = self._create_velocity_controls(
            command,
            keymap,
        )
        self._previous_no_auto_reset = getattr(
            self._base_env,
            "_demo_no_auto_reset",
            _MISSING,
        )
        self._base_env._demo_no_auto_reset = True

    @property
    def policy_context(self) -> PolicyContext:
        """Return the timing used by the original task Environment."""
        return self._policy_context

    @property
    def physics_backend(self) -> str:
        """Return the backend selected by the original task Environment."""
        return "default"

    @property
    def viewer_is_open(self) -> bool:
        """Return whether the original task Viewer remains open."""
        world = self._world()
        return bool(world is not None and self._base_env.sim.is_viewer_open)

    @property
    def current_frame(self) -> EvaluationFrame:
        """Return the latest observation and task state."""
        if self._frame is None:
            raise RuntimeError("Environment has not been reset")
        return self._frame

    @property
    def episodes(self) -> tuple[Mapping[str, Any], ...]:
        """Return completed episode summaries."""
        return tuple(self._episodes)

    def open_viewer(self, title: str) -> None:
        """Apply the evaluation title to the task Viewer."""
        from dexsim.types import InputKey

        window = self._base_env.sim.viewer
        window.set_window_title(title)
        cfg = getattr(self._base_env, "policy_viewer_camera_cfg", None)
        if cfg is not None:
            target_pose = getattr(self._base_env, "get_policy_viewer_target_pose", None)
            task_name = type(self._base_env).__name__
            if not isinstance(cfg, PolicyViewerCameraCfg) or not callable(target_pose):
                raise ValueError(
                    f"{task_name} camera tracking requires PolicyViewerCameraCfg "
                    "and get_policy_viewer_target_pose()"
                )
            self._camera = _ViewerCamera(window, cfg, target_pose)
            self._tracking_key_down = bool(
                window.native().key_state(InputKey.SCANCODE_T)
            )
        if self._keyboard is not None:
            print_controls(
                self._keyboard.keymap, tracking_toggle=self._camera is not None
            )

    def reset(self) -> EvaluationFrame:
        """Run the task's original reset and return its observation."""
        kwargs = {"seed": self._seed} if self._first_reset else {}
        observation, info = self.env.reset(**kwargs)
        if self._command is not None:
            self._apply_velocity_command()
            observation = self._base_env.get_obs()
        self._first_reset = False
        self._control_step = 0
        self._episode_return = 0.0
        self._episode_length = 0
        self._frame = self._make_frame(observation, {"info": info})
        if self._camera is not None:
            self._camera.reset()
        return self._frame

    def poll(self) -> str | None:
        """Report when the native Viewer is closed or Escape is pressed."""
        world = self._world()
        if world is None or not self._base_env.sim.is_viewer_open:
            return "viewer closed"
        from dexsim.types import InputKey

        self._base_env.sim.poll_viewer()
        native = self._base_env.sim.viewer.native()
        if self._keyboard is not None:
            self._keyboard.poll(
                native, self._command, tracking_toggle=self._camera is not None
            )
            self._apply_velocity_command()
        if native.key_state(InputKey.SCANCODE_ESCAPE):
            return "viewer closed"
        if self._camera is not None:
            tracking_down = bool(native.key_state(InputKey.SCANCODE_T))
            if tracking_down and not self._tracking_key_down:
                self._camera.toggle()
            self._tracking_key_down = tracking_down
        reset_down = bool(native.key_state(InputKey.SCANCODE_BACKSPACE))
        reset_pressed = reset_down and not self._reset_key_down
        self._reset_key_down = reset_down
        if reset_pressed:
            return "manual reset"
        return None

    def step(self, action: object) -> EnvironmentStep:
        """Apply one raw Policy action through the task's original action path."""
        if not isinstance(action, torch.Tensor):
            raise TypeError("EmbodiChain Policy action must be a torch.Tensor")
        started = time.perf_counter()
        self._apply_velocity_command()
        env_action = convert_policy_action_for_env(self.env, action)
        observation, reward, terminated, truncated, info = self.env.step(env_action)
        reward_value = _single_float(reward, "reward")
        terminated_value = _single_bool(terminated, "terminated")
        truncated_value = _single_bool(truncated, "truncated")
        self._control_step += 1
        self._episode_return += reward_value
        self._episode_length += 1
        task_state = {
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "info": info,
        }
        self._frame = self._make_frame(observation, task_state)
        if self._camera is not None:
            self._camera.update()
        reason = _termination_reason(info, terminated_value, truncated_value)
        metrics = _step_metrics(info, reward_value)
        self._reported_metrics.update(metrics)
        if reason is not None:
            episode: dict[str, Any] = {
                "index": len(self._episodes),
                "reason": reason,
                "reward": self._episode_return,
                "length": self._episode_length,
                "success": _info_bool(info, "success"),
            }
            outcome = _terminal_episode_outcome(info, 0)
            if outcome is not None:
                episode["episode_outcome"] = outcome
            self._episodes.append(episode)
        remaining = self._policy_context.policy_dt - (time.perf_counter() - started)
        if remaining > 0.0:
            time.sleep(remaining)
        return EnvironmentStep(
            frame=self._frame,
            termination_reason=reason,
            metrics=metrics,
        )

    def metrics(self) -> dict[str, float]:
        """Return task metrics and completed episode aggregates."""
        result = dict(self._reported_metrics)
        if self._episodes:
            count = len(self._episodes)
            result.update(
                {
                    "eval/avg_reward": sum(
                        float(episode["reward"]) for episode in self._episodes
                    )
                    / count,
                    "eval/avg_length": sum(
                        float(episode["length"]) for episode in self._episodes
                    )
                    / count,
                    "eval/success_rate": sum(
                        bool(episode["success"]) for episode in self._episodes
                    )
                    / count,
                }
            )
        return result

    def wait_for_reset_or_close(self) -> str:
        """Keep a paused Viewer responsive until it is closed.

        ``MotionPolicyEvaluator`` calls this method after a task termination
        when the selected behavior is ``pause``.
        """
        while self.viewer_is_open:
            event = self.poll()
            if event is not None:
                return event
            world = self._world()
            if world is not None:
                world.update(0.0)
            time.sleep(0.01)
        return "viewer closed"

    def close(self) -> None:
        """Close the original task Environment."""
        if self._closed:
            return
        self._camera = None
        if self._previous_no_auto_reset is _MISSING:
            delattr(self._base_env, "_demo_no_auto_reset")
        else:
            self._base_env._demo_no_auto_reset = self._previous_no_auto_reset
        if getattr(self._base_env, "sim", None) is not None:
            self._base_env.close(exit_process=False)
        else:
            self.env.close()
        self._closed = True

    def _make_frame(
        self,
        observation: object,
        task_state: Mapping[str, object],
    ) -> EvaluationFrame:
        simulation_step = (
            self._control_step * self._policy_context.sim_steps_per_control
        )
        return EvaluationFrame(
            control_step=self._control_step,
            policy_time=self._control_step * self._policy_context.policy_dt,
            simulation_step=simulation_step,
            simulation_time=simulation_step * self._policy_context.physics_dt,
            observation=observation,
            task_state=task_state,
            controls=(
                {} if self._command is None else {"command": self._command.copy()}
            ),
        )

    def _create_velocity_controls(
        self,
        command: Sequence[float] | None,
        keymap: str,
    ) -> tuple[np.ndarray | None, KeyboardControls | None]:
        setter = getattr(self._base_env, "set_velocity_command", None)
        bounds = getattr(self._base_env, "velocity_command_bounds", None)
        if not callable(setter) or not callable(bounds):
            if command is not None:
                raise ValueError("This task does not expose a velocity command")
            return None, None
        minimum, maximum = (np.asarray(value, dtype=np.float32) for value in bounds())
        if minimum.shape != (3,) or maximum.shape != (3,):
            raise ValueError("Velocity command bounds must contain three values")
        value = np.zeros(3, dtype=np.float32)
        if command is not None:
            value = np.asarray(tuple(command), dtype=np.float32)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError("Velocity command must contain finite vx, vy, yaw_rate")
        np.clip(value, minimum, maximum, out=value)
        return value, KeyboardControls(maximum, keymap, minimum=minimum)

    def _apply_velocity_command(self) -> None:
        if self._command is not None:
            self._base_env.set_velocity_command(self._command)

    def _world(self) -> Any | None:
        sim = getattr(self._base_env, "sim", None)
        return None if sim is None else sim.get_world()


def evaluate_native_viewer(
    runtime: PolicyRuntime,
    *,
    seed: int,
    episodes: int | None,
    control_steps: int | None,
    duration: float | None,
    command: Sequence[float] | None = None,
    keymap: str = "wasd",
    termination_behavior: str = "auto_reset",
) -> NativeViewerResult:
    """Visualize an EmbodiChain Policy in the task used for training."""
    if episodes is not None and episodes <= 0:
        raise ValueError("episodes must be positive")
    if control_steps is not None and control_steps <= 0:
        raise ValueError("control_steps must be positive")
    if duration is not None and (duration <= 0.0 or not math.isfinite(duration)):
        raise ValueError("duration must be finite and positive")
    if control_steps is not None and duration is not None:
        raise ValueError("control_steps and duration are mutually exclusive")
    if termination_behavior == "continue":
        raise ValueError("Native task evaluation supports pause or auto_reset")

    environment = None
    adapter = None
    evaluator = None
    try:
        environment = EmbodiChainTaskEnvironment(
            runtime.env,
            seed=seed,
            command=command,
            keymap=keymap,
        )
        adapter = EmbodiChainTaskPolicyAdapter(
            runtime.policy,
            runtime.device,
        )
        if duration is not None:
            control_steps = math.ceil(
                duration / environment.policy_context.policy_dt - 1e-12
            )
        total_steps = 0
        reason = "viewer closed"
        options = RunOptions(
            headless=False,
            keymap=keymap,
            termination_behavior=(
                "continue" if termination_behavior == "auto_reset" else "pause"
            ),
        )
        evaluator = create_motion_policy_evaluator(
            options=options,
            adapter=adapter,
            environment=environment,
            title=f"{runtime.env_id} - EmbodiChain",
        )
        evaluator.reset()
        while True:
            if control_steps is not None and total_steps >= control_steps:
                reason = "control steps reached"
                break
            if episodes is not None and len(environment.episodes) >= episodes:
                reason = "episode target reached"
                break
            completed_before = len(environment.episodes)
            result = evaluator.step()
            if result.advanced:
                total_steps += 1
            if len(environment.episodes) > completed_before:
                if episodes is not None and len(environment.episodes) >= episodes:
                    reason = "episode target reached"
                    break
                if termination_behavior == "auto_reset":
                    evaluator.reset()
                    continue
            if result.reason is not None and not result.reset_performed:
                reason = result.reason
                break
        episode_results = environment.episodes
        metrics = environment.metrics()
        context = environment.policy_context
    finally:
        if evaluator is not None:
            evaluator.close()
        elif environment is not None:
            if adapter is not None:
                adapter.close()
            environment.close()
        else:
            runtime.close()

    simulation_steps = total_steps * context.sim_steps_per_control
    return NativeViewerResult(
        task_id=runtime.env_id,
        reason=reason,
        simulation_time=simulation_steps * context.physics_dt,
        simulation_steps=simulation_steps,
        control_steps=total_steps,
        effective_duration=total_steps * context.policy_dt,
        requested_duration=duration,
        episodes=episode_results,
        metrics=metrics,
    )


def _single_float(value: object, name: str) -> float:
    tensor = torch.as_tensor(value).reshape(-1)
    if tensor.numel() != 1:
        raise ValueError(f"Native task {name} must contain one value")
    return float(tensor.item())


def _single_bool(value: object, name: str) -> bool:
    tensor = torch.as_tensor(value, dtype=torch.bool).reshape(-1)
    if tensor.numel() != 1:
        raise ValueError(f"Native task {name} must contain one value")
    return bool(tensor.item())


def _info_bool(info: object, name: str) -> bool:
    if not isinstance(info, Mapping) or name not in info:
        return False
    return _single_bool(info[name], f"info.{name}")


def _termination_reason(
    info: object,
    terminated: bool,
    truncated: bool,
) -> str | None:
    if _info_bool(info, "success"):
        return "success"
    if _info_bool(info, "fail"):
        return "failure"
    if truncated:
        return "time limit"
    if terminated:
        return "terminated"
    return None


def _step_metrics(info: object, reward: float) -> dict[str, float]:
    result = {"reward": reward}
    if not isinstance(info, Mapping):
        return result
    metrics = info.get("metrics")
    if not isinstance(metrics, Mapping):
        return result
    for name, value in metrics.items():
        tensor = torch.as_tensor(value).reshape(-1)
        if tensor.numel() == 1:
            result[str(name)] = float(tensor.item())
    return result


def _policy_context_from_env(env: Any) -> PolicyContext:
    """Read timing from the simulator task."""
    return PolicyContext(
        robot=None,
        physics_dt=float(env.physics_dt),
        sim_steps_per_control=int(env.cfg.sim_steps_per_control),
        policy_dt=float(env.step_dt),
    )
