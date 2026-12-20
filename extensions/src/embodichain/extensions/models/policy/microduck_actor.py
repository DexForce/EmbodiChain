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

"""MicroDuck actor execution shared by replay and robot controllers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
import torch

from embodichain.learning.inference import (
    TensorGraphExecutor,
    TensorSignature,
    TensorSpec,
)

if TYPE_CHECKING:
    from dexsim.kit.motion_policy import (
        AdapterRequest,
        EvaluationFrame,
        JointMap,
        PolicyContext,
        PolicyOutput,
    )

__all__ = [
    "MICRODUCK_HOME",
    "MICRODUCK_JOINTS",
    "MicroDuckActor",
    "MicroDuckSessionAdapter",
    "microduck_command_at",
]

MICRODUCK_JOINTS: tuple[str, ...] = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)

MICRODUCK_HOME = np.asarray(
    (
        0.0,
        -0.0873,
        -0.4579,
        -0.0049,
        0.453,
        0.3491,
        0.3491,
        0.0,
        0.0,
        0.0,
        0.0873,
        0.4579,
        0.0049,
        -0.453,
    ),
    dtype=np.float32,
)

_CONTROL_HZ = 50.0


def microduck_command_at(motion: str, seconds: float) -> tuple[np.ndarray, bool]:
    """Return the 13-D Pollen command vector and fallback handoff flag."""
    command = np.zeros(13, dtype=np.float32)
    fallback = False
    if motion == "walk":
        command[0] = 0.15 if seconds >= 0.4 else 0.0
    elif motion == "velstand":
        command[0] = 0.18 if 2.2 <= seconds < 5.4 else 0.0
    elif motion == "sit":
        command[0] = float(0.8 <= seconds < 4.3)
    elif motion == "pick":
        phase = (seconds - 0.45) / 4.0
        fallback = not 0.0 <= phase < 0.7
        if not fallback:
            command[:2] = math.cos(math.tau * phase), math.sin(math.tau * phase)
    elif motion in {"roll", "kick-left", "kick-right"}:
        active = {"roll": 1.0, "kick-left": 0.5, "kick-right": 0.5}
        fallback = not 0.45 <= seconds < 0.45 + active[motion]
    return command, fallback


def _initial_state(signature: TensorSignature) -> dict[str, NDArray[np.float32]]:
    inputs, outputs = dict(signature.inputs), dict(signature.outputs)
    if inputs.pop("obs", None) != TensorSpec(torch.float32, (1, 61)) or outputs.pop(
        "actions", None
    ) != TensorSpec(torch.float32, (1, 14)):
        raise ValueError("MicroDuck requires float32 obs [1,61] and actions [1,14]")
    if not inputs and not outputs:
        return {}
    if set(inputs) != {"h_in", "c_in"} or set(outputs) != {"h_out", "c_out"}:
        raise ValueError("Unrecognized recurrent MicroDuck signature")
    state = {}
    for name, spec in inputs.items():
        shape = spec.shape
        if (
            spec.dtype != torch.float32
            or len(shape) != 3
            or shape[:2] != (1, 1)
            or not isinstance(shape[2], int)
            or shape[2] < 1
            or outputs[name.replace("_in", "_out")] != spec
        ):
            raise ValueError(f"Invalid recurrent state for {name}: {spec}")
        state[name] = np.zeros((1, 1, shape[2]), dtype=np.float32)
    return state


class MicroDuckActor:
    """Execute one exported actor with optional LSTM memory and a standby policy.

    The controller builds the observation and converts raw actions into joint
    commands. Use one actor per independent stream and reset between episodes.

    Args:
        checkpoint: Main MicroDuck ONNX file.
        fallback: Optional feed-forward ONNX actor for a temporary handoff.
    """

    def __init__(
        self, checkpoint: str | Path, fallback: str | Path | None = None
    ) -> None:
        self._actor = TensorGraphExecutor(checkpoint, format="onnx")
        self._fallback: TensorGraphExecutor | None = None
        try:
            self._state = _initial_state(self._actor.signature)
            if fallback is not None:
                self._fallback = TensorGraphExecutor(fallback, format="onnx")
                if _initial_state(self._fallback.signature):
                    raise ValueError("MicroDuck fallback actor must be feed-forward")
        except Exception:
            self.close()
            raise

    def reset(self) -> None:
        """Clear the main actor's recurrent state."""
        for value in self._state.values():
            value.fill(0)

    def step(
        self, observation: ArrayLike, *, use_fallback: bool = False
    ) -> NDArray[np.float32]:
        """Map 61 observation values to 14 raw actions.

        A standby step leaves the main actor's memory unchanged. When no
        standby actor is configured, the main actor handles every step.
        """
        obs = np.asarray(observation, dtype=np.float32).reshape(1, 61)
        if not np.isfinite(obs).all():
            raise ValueError("Non-finite MicroDuck observation")
        standby = self._fallback if use_fallback else None
        if standby is not None:
            result = standby.run_numpy({"obs": obs})
        else:
            result = self._actor.run_numpy({"obs": obs, **self._state})
        action = result["actions"][0]
        if not np.isfinite(action).all():
            raise ValueError("Non-finite MicroDuck action")
        if standby is None and self._state:
            self._state = {"h_in": result["h_out"], "c_in": result["c_out"]}
        return action

    def close(self) -> None:
        """Release both graphs."""
        self._actor.close()
        if self._fallback is not None:
            self._fallback.close()


class MicroDuckSessionAdapter:
    """Run a Pollen Robotics 50 Hz MicroDuck ONNX policy in ControlHub or SimulationManager."""

    command_enabled = True
    command_step = (0.05, 0.05, 0.1)
    command_limits = (0.35, 0.15, 0.5)

    def __init__(self, request: AdapterRequest) -> None:
        cfg = dict(request.config)
        self.checkpoint = Path(request.models["actor"]).expanduser().resolve()
        fallback_path = request.models.get("fallback")
        self.fallback_path = (
            None
            if fallback_path is None
            else Path(fallback_path).expanduser().resolve()
        )
        self.motion = str(cfg.get("motion", "walk"))
        self.duration_s = float(cfg.get("seconds", 4.0))
        self.execution_mode = str(cfg.get("execution_mode", "continuous"))
        self.action_scale = float(cfg.get("action_scale", 1.0))
        self._total_steps = max(1, round(self.duration_s * _CONTROL_HZ))

        self.joints: JointMap | None = None
        self.actor: MicroDuckActor | None = None
        self.previous_action = np.zeros(len(MICRODUCK_JOINTS), dtype=np.float32)
        self.step_count = 0
        self._terminated_reason: str | None = None
        self._last_metrics: dict[str, float] = {}

    def setup(self, context: PolicyContext) -> None:
        """Bind 14 MicroDuck joints, validate 50 Hz cadence, and open the actor."""
        from dexsim.kit.motion_policy import JointMap

        if context.robot is None:
            raise ValueError("MicroDuckSessionAdapter requires a bound robot.")
        if not math.isclose(float(context.policy_dt), 1.0 / _CONTROL_HZ, rel_tol=1e-3):
            raise ValueError(
                f"MicroDuck ONNX requires 50 Hz control (0.02 s), got {context.policy_dt} s."
            )
        self.joints = JointMap.from_joint_names(
            context.robot.joint_names, MICRODUCK_JOINTS
        )
        if self.actor is not None:
            self.actor.close()
            self.actor = None
        try:
            self.actor = MicroDuckActor(self.checkpoint, self.fallback_path)
        except ImportError as exc:
            raise ImportError(
                "MicroDuck ONNX policies require onnxruntime. "
                "Install with: pip install 'embodichain[policy-deploy]'"
            ) from exc

    def reset(self, frame: EvaluationFrame) -> None:
        """Clear previous action, recurrent state, and step counter."""
        del frame
        self.previous_action.fill(0.0)
        self.step_count = 0
        self._terminated_reason = None
        if self.actor is not None:
            self.actor.reset()
        self._last_metrics = {}

    def build_observation(self, frame: EvaluationFrame) -> tuple[np.ndarray, bool]:
        """Build the 61-D MicroDuck observation and fallback handoff flag."""
        if self.joints is None:
            raise RuntimeError("Call setup() before build_observation().")
        state = frame.robot_state
        if state is None:
            raise ValueError("MicroDuckSessionAdapter requires frame.robot_state.")
        pose = np.asarray(state.root_pose, dtype=np.float32)
        velocity = np.asarray(state.root_velocity, dtype=np.float32)
        rotation = pose[:3, :3]
        gyro = rotation.T @ velocity[3:]
        projected_gravity = rotation.T @ np.asarray((0.0, 0.0, -1.0), dtype=np.float32)
        qpos = self.joints.to_model(state.qpos)
        qvel = self.joints.to_model(state.qvel)

        elapsed_s = self.step_count / _CONTROL_HZ
        command, fallback = microduck_command_at(self.motion, elapsed_s)
        explicit_cmd = frame.controls.get("command")
        if explicit_cmd is not None and self.motion in {"walk", "velstand"}:
            arr = np.asarray(explicit_cmd, dtype=np.float32).reshape(-1)
            command[: min(3, len(arr))] = arr[: min(3, len(arr))]

        obs = np.concatenate(
            (
                gyro,
                projected_gravity,
                qpos - MICRODUCK_HOME,
                qvel,
                self.previous_action,
                command,
            ),
            dtype=np.float32,
        )
        return obs, fallback

    def infer(self, frame: EvaluationFrame) -> PolicyOutput:
        """Run one 50 Hz ONNX inference step and return 14 joint targets."""
        from dexsim.kit.motion_policy import PolicyOutput, require_finite

        if self.actor is None or self.joints is None:
            raise RuntimeError("Call setup() before infer().")
        if self.execution_mode == "episodic" and self.step_count >= self._total_steps:
            self._terminated_reason = "behavior complete"
            return PolicyOutput(None, termination_reason=self._terminated_reason)

        obs, use_fallback = self.build_observation(frame)
        action = require_finite(
            "MicroDuck action",
            np.asarray(
                self.actor.step(obs, use_fallback=use_fallback), dtype=np.float32
            ),
        )
        self.previous_action = action.copy()
        self.step_count += 1

        pose = np.asarray(frame.robot_state.root_pose, dtype=np.float64)
        self._last_metrics = {
            "root_height_m": float(pose[2, 3]),
            "step_count": float(self.step_count),
        }
        targets = MICRODUCK_HOME + self.action_scale * action
        return PolicyOutput(
            action=self.joints.command(position=targets.astype(np.float32))
        )

    def busy(self) -> bool:
        """Return whether an episodic MicroDuck behavior still has steps remaining."""
        return self.execution_mode == "episodic" and self._terminated_reason is None

    def report(self) -> dict[str, Any]:
        """Return structured progress for ControlHub and DexPilot callers."""
        if self.execution_mode != "episodic":
            return {
                "state": "running",
                "step_count": self.step_count,
                "outcome": dict(self._last_metrics),
            }
        done = self._terminated_reason is not None
        return {
            "state": "done" if done else "running",
            "step_count": self.step_count,
            "total_steps": self._total_steps,
            "progress": min(1.0, self.step_count / self._total_steps),
            "reason": self._terminated_reason,
            "outcome": dict(self._last_metrics),
        }

    def metrics(self) -> dict[str, float]:
        """Return latest MicroDuck height and step count."""
        return dict(self._last_metrics)

    def close(self) -> None:
        """Release the underlying MicroDuck actor."""
        if self.actor is not None:
            self.actor.close()
            self.actor = None
