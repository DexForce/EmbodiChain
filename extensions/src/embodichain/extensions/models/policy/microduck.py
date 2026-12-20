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

"""Standalone DexSim / ControlHub session adapter for MicroDuck 50 Hz ONNX policies."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from dexsim.kit.motion_policy import (
    AdapterRequest,
    EvaluationFrame,
    JointMap,
    PolicyContext,
    PolicyOutput,
    require_finite,
)

if TYPE_CHECKING:
    from onnxruntime import InferenceSession

__all__ = [
    "MICRODUCK_HOME",
    "MICRODUCK_JOINTS",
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
        self.session: InferenceSession | None = None
        self.fallback_session: InferenceSession | None = None
        self.recurrent_state: dict[str, np.ndarray] = {}
        self.previous_action = np.zeros(len(MICRODUCK_JOINTS), dtype=np.float32)
        self.step_count = 0
        self._terminated_reason: str | None = None
        self._last_metrics: dict[str, float] = {}

    @staticmethod
    def _validate_session(session: Any) -> dict[str, np.ndarray]:
        inputs = {item.name: tuple(item.shape) for item in session.get_inputs()}
        outputs = {item.name: tuple(item.shape) for item in session.get_outputs()}
        if inputs.pop("obs", None) != (1, 61) or outputs.pop("actions", None) != (
            1,
            14,
        ):
            raise ValueError("MicroDuck ONNX requires obs [1, 61] and actions [1, 14].")
        if not inputs and not outputs:
            return {}
        if inputs.keys() != {"h_in", "c_in"} or outputs.keys() != {"h_out", "c_out"}:
            raise ValueError("Unrecognized recurrent MicroDuck ONNX signature.")
        return {
            name: np.zeros(shape, dtype=np.float32) for name, shape in inputs.items()
        }

    def setup(self, context: PolicyContext) -> None:
        """Bind 14 MicroDuck joints, validate 50 Hz cadence, and open ONNX sessions."""
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "MicroDuck ONNX policies require onnxruntime. "
                "Install with: pip install 'embodichain[policy-deploy]'"
            ) from exc

        if context.robot is None:
            raise ValueError("MicroDuckSessionAdapter requires a bound robot.")
        if not math.isclose(float(context.policy_dt), 1.0 / _CONTROL_HZ, rel_tol=1e-3):
            raise ValueError(
                f"MicroDuck ONNX requires 50 Hz control (0.02 s), got {context.policy_dt} s."
            )
        self.joints = JointMap.from_joint_names(
            context.robot.joint_names, MICRODUCK_JOINTS
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.checkpoint), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.recurrent_state = self._validate_session(self.session)
        if self.fallback_path is not None:
            self.fallback_session = ort.InferenceSession(
                str(self.fallback_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            if self._validate_session(self.fallback_session):
                raise ValueError("MicroDuck fallback actor must be feed-forward.")

    def reset(self, frame: EvaluationFrame) -> None:
        """Clear previous action, recurrent state, and step counter."""
        del frame
        self.previous_action.fill(0.0)
        self.step_count = 0
        self._terminated_reason = None
        for buf in self.recurrent_state.values():
            buf.fill(0.0)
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
        if self.session is None or self.joints is None:
            raise RuntimeError("Call setup() before infer().")
        if self.execution_mode == "episodic" and self.step_count >= self._total_steps:
            self._terminated_reason = "behavior complete"
            return PolicyOutput(None, termination_reason=self._terminated_reason)

        obs, use_fallback = self.build_observation(frame)
        obs_2d = obs.reshape(1, 61)
        if use_fallback and self.fallback_session is not None:
            action = self.fallback_session.run(["actions"], {"obs": obs_2d})[0][0]
        else:
            output_names = [
                "actions",
                *(name.replace("_in", "_out") for name in self.recurrent_state),
            ]
            result = self.session.run(
                output_names, {"obs": obs_2d, **self.recurrent_state}
            )
            action = result[0][0]
            for key, value in zip(self.recurrent_state, result[1:], strict=True):
                self.recurrent_state[key] = value
        action = require_finite(
            "MicroDuck action", np.asarray(action, dtype=np.float32)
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
        """Release ONNX Runtime sessions."""
        self.session = None
        self.fallback_session = None
