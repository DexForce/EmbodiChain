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

"""A native LeRobot ACT policy as a DexSim ControlHub controller.

:class:`ACTAdapter` follows DexSim's Policy Adapter protocol and reproduces the
visual ACT example's observation and action contract inside a Runtime session:

- observation: one RGB frame from a session camera placed like the training
  sensor, and the measured joint positions in the manifest's state order;
- action: the manifest's action names. A joint name is an absolute joint
  target, clipped to the joint's position limits; ``gripper`` is a normalized
  parallel-gripper command in [-1, 1] mapped linearly onto
  ``[lower, upper]`` of the configured gripper joints, as
  ``gripper.parallel@1`` does in continuous mode.

DexSim creates and renders the camera for the adapter. Its configuration
mirrors an EmbodiChain camera sensor: ``width``, ``height``, ``intrinsics``
``[fx, fy, cx, cy]`` and ``extrinsics`` ``{eye, target, up}`` in world
coordinates.

Adapter configuration::

    policy:  native ACT directory (or models["policy"])
    device:  inference device, e.g. "cuda:0"
    camera:  {name?, width, height, intrinsics, extrinsics: {eye, target, up}}
    gripper: {joints: [...], lower: float | [...], upper: float | [...]}

Attach it with the training control period, the manifest's ``action.step_dt``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from dexsim.kit.motion_policy import JointCommand, PolicyOutput

from embodichain.extensions.models.policy.act.runtime import load_act_policy
from embodichain.utils.math import look_at_to_pose

if TYPE_CHECKING:
    from dexsim.kit.motion_policy import (
        AdapterRequest,
        EvaluationFrame,
        PolicyContext,
    )

__all__ = ["ACTAdapter"]


class ACTAdapter:
    """Run a trained LeRobot ACT visuomotor policy on one arm: every control
    step it maps a session camera's RGB frame and the measured joints to arm
    joint targets and a parallel-gripper command. It needs a trained ACT
    directory and takes no goal; the task is the one it was trained on.

    Configuration and camera placement are described in the module
    documentation.
    """

    def __init__(self, request: AdapterRequest) -> None:
        config = dict(request.config)
        self.path = config.get("policy") or request.models["policy"]
        self.device = str(config.get("device", "cpu"))
        self.camera_cfg = dict(config["camera"])
        self.gripper_cfg = dict(config.get("gripper", {}))
        self.last: dict[str, float] = {}

    def setup(self, context: PolicyContext) -> None:
        self.context = context
        self.observe_cameras = {"camera": _camera_spec(self.camera_cfg)}
        self.model = load_act_policy(self.path, self.device)
        schema = self.model.metadata["schema"]
        if not np.isclose(context.policy_dt, schema["action"]["step_dt"]):
            raise ValueError(
                f"ACT was trained at step_dt={schema['action']['step_dt']}, "
                f"attached at policy_dt={context.policy_dt}"
            )
        self.joint_names = context.robot.joint_names
        self.state_index = [
            self.joint_names.index(name) for name in schema["observation"]["names"]
        ]
        self.action_names = list(schema["action"]["names"])
        self.arm = [
            (column, self.joint_names.index(name))
            for column, name in enumerate(self.action_names)
            if name != "gripper"
        ]
        self.gripper_column = (
            self.action_names.index("gripper")
            if "gripper" in self.action_names
            else None
        )
        if self.gripper_column is not None:
            joints = tuple(self.gripper_cfg["joints"])
            self.gripper_joints = joints
            self.gripper_lower = np.broadcast_to(
                np.asarray(self.gripper_cfg["lower"], np.float32), (len(joints),)
            )
            self.gripper_upper = np.broadcast_to(
                np.asarray(self.gripper_cfg["upper"], np.float32), (len(joints),)
            )

    def bind(self, scene: Any) -> None:
        robot = scene.get_articulation(self.context.robot.path)
        limits = np.asarray(robot.get_joint_position_limits(), np.float32)
        self.arm_low = np.asarray([limits[j, 0] for _, j in self.arm], np.float32)
        self.arm_high = np.asarray([limits[j, 1] for _, j in self.arm], np.float32)

    def reset(self, frame: EvaluationFrame) -> None:
        self.model.reset()

    def infer(self, frame: EvaluationFrame) -> PolicyOutput:
        pixels = np.asarray(frame.observation["camera"]["rgb"])[..., :3]
        rgb = torch.from_numpy(np.ascontiguousarray(pixels)).permute(2, 0, 1)
        rgb = rgb.unsqueeze(0).to(self.device)
        state = torch.as_tensor(
            frame.robot_state.qpos[self.state_index], device=self.device
        ).unsqueeze(0)
        action = self.model.select_action(rgb, state)[0].detach().cpu().numpy()
        self.last = {"image_mean": float(pixels.mean())}
        self.last.update(
            {f"action/{name}": float(v) for name, v in zip(self.action_names, action)}
        )

        names = [self.joint_names[j] for _, j in self.arm]
        values = np.clip(
            action[[column for column, _ in self.arm]], self.arm_low, self.arm_high
        )
        if self.gripper_column is not None:
            weight = (np.clip(action[self.gripper_column], -1.0, 1.0) + 1.0) * 0.5
            opening = (
                self.gripper_lower + (self.gripper_upper - self.gripper_lower) * weight
            )
            names += list(self.gripper_joints)
            values = np.concatenate((values, opening))
        return PolicyOutput(
            JointCommand(tuple(names), position=values.astype(np.float32))
        )

    def metrics(self) -> dict[str, float]:
        """Mean intensity of the last camera frame and the last raw action."""
        return dict(self.last)

    def close(self) -> None:
        self.model = None


def _camera_spec(cfg: dict[str, Any]):
    """A headless camera aimed like an EmbodiChain sensor, as the CameraDesc
    and world pose DexSim creates it from."""
    from dexsim.spawn import CameraDesc

    fx, fy, cx, cy = (float(value) for value in cfg["intrinsics"])
    desc = CameraDesc(
        name=str(cfg.get("name", "act_camera")),
        width=int(cfg["width"]),
        height=int(cfg["height"]),
        headless=True,
        intrinsic=np.asarray(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], np.float32
        ),
    )
    # Same pose as an EmbodiChain Camera sensor's look_at: the view frame
    # from look_at_to_pose, converted to the OpenGL camera convention.
    extrinsics = cfg["extrinsics"]
    pose = look_at_to_pose(
        extrinsics["eye"], extrinsics["target"], extrinsics.get("up", (0.0, 0.0, 1.0))
    )[0]
    pose[:3, 1] = -pose[:3, 1]
    pose[:3, 2] = -pose[:3, 2]
    return desc, pose.numpy()
