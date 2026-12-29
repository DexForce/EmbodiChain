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

"""ANYmal-C velocity policy adapter for a public TorchScript checkpoint."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from dexsim.kit.motion_policy import (
    AdapterRequest,
    EvaluationFrame,
    JointMap,
    PolicyContext,
    PolicyOutput,
    require_finite,
)

__all__ = ["DEFAULT_POSITION", "JOINT_NAMES", "AnymalCVelocityAdapter"]

JOINT_NAMES = (
    "LF_HAA",
    "LF_HFE",
    "LF_KFE",
    "LH_HAA",
    "LH_HFE",
    "LH_KFE",
    "RF_HAA",
    "RF_HFE",
    "RF_KFE",
    "RH_HAA",
    "RH_HFE",
    "RH_KFE",
)
#: Nominal joint angles in radians, ordered by :data:`JOINT_NAMES`.
DEFAULT_POSITION = np.asarray(
    (0.0, 0.4, -0.8, 0.0, -0.4, 0.8, 0.0, 0.4, -0.8, 0.0, -0.4, 0.8),
    dtype=np.float32,
)


class AnymalCVelocityAdapter:
    """Reproduce the upstream command locomotion observation and action path."""

    command_enabled = True
    command_step = (0.1, 0.05, 0.1)
    command_limits = (1.0, 0.5, 1.0)

    def __init__(self, request: AdapterRequest) -> None:
        config = dict(request.config)
        self.device = torch.device(str(config["device"]))
        self.joint_names = tuple(config["joint_names"])
        self.checkpoint = request.models["actor"]
        self.previous_action = np.zeros(12, dtype=np.float32)
        self.joints: JointMap | None = None
        self.model: torch.jit.ScriptModule | None = None

    def setup(self, context: PolicyContext) -> None:
        """Load the model and bind the runtime joint order."""
        self.joints = JointMap.from_joint_names(
            context.robot.joint_names, self.joint_names
        )
        self.model = torch.jit.load(
            str(self.checkpoint), map_location=self.device
        ).eval()

    def reset(self, frame: EvaluationFrame) -> None:
        """Reset the previous action used by the policy observation."""
        self.previous_action.fill(0.0)

    def infer(self, frame: EvaluationFrame) -> PolicyOutput:
        """Build one 48-D observation and return 12 joint targets."""
        observation = self._build_observation(frame)
        tensor = torch.from_numpy(observation).to(self.device).unsqueeze(0)
        with torch.inference_mode():
            output = self.model(tensor)
        action = require_finite(
            "ANYmal-C action",
            output[0].detach().cpu().numpy(),
        )
        self.previous_action = action.copy()
        return PolicyOutput(
            action=self.joints.command(
                position=DEFAULT_POSITION + 0.5 * action,
            ),
            termination_reason=_fall_reason(frame.robot_state.root_pose),
        )

    def plan(self, controls: Mapping[str, Any]) -> dict[str, Any]:
        return {"planned": False, "error": "dry_run not supported"}

    def metrics(self) -> dict[str, float]:
        """Return the metrics produced by this velocity example."""
        return {}

    def close(self) -> None:
        """Release the loaded TorchScript model."""
        self.model = None

    def _build_observation(self, frame: EvaluationFrame) -> np.ndarray:
        state = frame.robot_state
        pose = np.asarray(state.root_pose, dtype=np.float32)
        velocity = np.asarray(state.root_velocity, dtype=np.float32)
        rotation = pose[:3, :3]
        qpos = self.joints.to_model(state.qpos)
        qvel = self.joints.to_model(state.qvel)
        command = np.asarray(frame.controls["command"], dtype=np.float32)
        return np.concatenate(
            (
                rotation.T @ velocity[:3],
                rotation.T @ velocity[3:],
                rotation.T @ np.asarray((0.0, 0.0, -1.0), dtype=np.float32),
                command,
                qpos - DEFAULT_POSITION,
                qvel,
                self.previous_action,
            ),
            dtype=np.float32,
        )


def _fall_reason(root_pose: np.ndarray) -> str | None:
    pose = np.asarray(root_pose, dtype=np.float64)
    height = float(pose[2, 3])
    tilt = math.acos(float(np.clip(pose[2, 2], -1.0, 1.0)))
    reasons = []
    if height < 0.25:
        reasons.append(f"base_height_below_minimum: {height:.3f} m")
    if tilt > math.pi * 0.4:
        reasons.append(f"bad_orientation: {tilt:.3f} rad")
    return "; ".join(reasons) or None
