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

"""One active joint waypoint per row of a deployed NMG policy."""

from __future__ import annotations

import math

import torch

from embodichain.lab.gs_world import JointFeedback

from ._nmg_observation import _OnnxObservationDimensions, _WaypointObservationLayout
from .nmg import NeuralMotionGenerator

__all__ = ["NMGJointMotion"]


class NMGJointMotion:
    """Adapt NMG v1 joint-waypoint observations to bounded joint position targets.

    One instance owns the previous action for one batch of episodes. Reference
    and feedback follow the joint ordering and policy frame of the bound actor.
    """

    def __init__(
        self, actor: NeuralMotionGenerator, *, action_scale: float, max_delta: float
    ) -> None:
        if any(not math.isfinite(v) or v <= 0 for v in (action_scale, max_delta)):
            raise ValueError(
                "Action scale and maximum per-tick joint delta must be positive and finite"
            )
        dims = _OnnxObservationDimensions.from_metadata(actor.observation_metadata)
        self._layout = _WaypointObservationLayout(
            dims.num_waypoints, dims.num_controlled_joints, True
        )
        if any(
            actor.observation_metadata.get(k) != v
            for k, v in self._layout.onnx_metadata.items()
        ):
            raise ValueError(
                "NMG observation metadata is incompatible with the relative joint-waypoint layout"
            )
        self._actor = actor
        self._scale = action_scale
        self._max_delta = max_delta
        self.reset()

    def reset(self) -> None:
        """Start a new batch of episodes with zero action history."""
        self._last: torch.Tensor | None = None
        self._tick = -1

    def act(
        self, reference: torch.Tensor, observation: JointFeedback, tick: int
    ) -> torch.Tensor:
        """Return [B,J] position targets from the current measurements and joint waypoint."""
        q, tcp = observation.qpos, observation.tcp_pose
        if type(tick) is not int or tick <= self._tick:
            raise ValueError("NMG control ticks must increase within an episode")
        if (
            q.ndim != 2
            or q.shape[0] == 0
            or q.shape[1] != self._layout.num_controlled_joints
            or reference.shape != q.shape
        ):
            raise ValueError(
                "Joint measurements and reference must have shape [batch, controlled joints]"
            )
        if tcp.shape != (len(q), 7) or any(
            x.device != q.device or x.dtype != torch.float32
            for x in (q, tcp, reference)
        ):
            raise ValueError(
                "NMG requires float32 feedback and references on the same device, with a [batch,7] TCP pose"
            )
        if self._last is not None and (
            self._last.shape != q.shape or self._last.device != q.device
        ):
            raise ValueError(
                "Reset the motion adapter before changing its batch or device"
            )
        blocks = {
            name: q.new_zeros((len(q), width))
            for name, width in self._layout.block_widths
        }
        for name in ("waypoint_quat", "waypoint_rel_quat"):
            blocks[name].view(len(q), self._layout.num_waypoints, 4)[:, :, 3] = 1
        for name in ("active_onehot", "valid_mask", "joint_mask"):
            blocks[name][:, 0] = 1
        delta = reference - q
        blocks["joint"] = q
        blocks["eef"] = tcp
        blocks["waypoint_joint"][:, : q.shape[1]] = reference
        blocks["waypoint_joint_err"][:, : q.shape[1]] = delta
        blocks["last_action"] = (
            torch.zeros_like(q) if self._last is None else self._last
        )
        action = self._actor(self._layout.concatenate(blocks)).clamp(-1, 1)
        move = self._scale * action
        move = move * (
            delta.norm(dim=-1, keepdim=True) / (move.norm(dim=-1, keepdim=True) + 1e-9)
        ).clamp(max=1)
        command = q + move.clamp(-self._max_delta, self._max_delta)
        self._last = action.detach()
        self._tick = tick
        return command
