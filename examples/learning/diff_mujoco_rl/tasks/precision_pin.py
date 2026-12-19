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
"""Paired fixed-gain and depth-sensitive free-pin insertion experiments."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any

import torch

from ..core.base_env import DiffMuJoCoBaseEnv
from .gradient_study import StudyPin, _pin_forces, _pin_tip_mm
from .pin_model import CLEARANCE

__all__ = ["PrecisionPin"]

# Global sliding scales use the same world rows as R13. Selective changes are
# applied in the source MJCF so they do not depend on compiled geometry order.
_EVAL_SCALES = {
    "nominal": (1.0,),
    "pads": (1.0,),
    "fixture": (1.0,),
    "all08": (0.8,),
    "all12": (1.2,),
}


def _socket_xml(xml: str, condition: str, offset_mm: tuple[float, float]) -> str:
    if condition not in ("pads", "fixture") and offset_mm == (0.0, 0.0):
        return xml
    root = ET.fromstring(xml)
    geoms = {g.get("name"): g for g in root.iter("geom")}
    walls = [geoms[f"wall{i}"] for i in range(32)]
    if offset_mm != (0.0, 0.0):
        for wall in walls:
            x, y, z = map(float, wall.attrib["pos"].split())
            wall.set("pos", f"{x + offset_mm[0] / 1000} {y + offset_mm[1] / 1000} {z}")
    selected = []
    if condition == "pads":
        selected = [geoms["left_finger_pad"], geoms["right_finger_pad"]]
    elif condition == "fixture":
        selected = [*walls, geoms["pin"]]
    for geom in selected:
        slide, spin, roll = geom.attrib["friction"].split()
        geom.set("friction", f"{float(slide) * 0.8} {spin} {roll}")
    return ET.tostring(root, encoding="unicode")


class _SocketScene(DiffMuJoCoBaseEnv):
    """Intercept PandaPin's cooperative init before the solver builds its BVH."""

    condition: str
    bore_offset_mm: tuple[float, float]

    def __init__(self, *, xml: str, **kwargs: Any) -> None:
        self.obs_dim += 4  # Extend R13 before the base sizes its Gym space.
        super().__init__(
            xml=_socket_xml(xml, self.condition, self.bore_offset_mm), **kwargs
        )


class PrecisionPin(StudyPin, _SocketScene):
    """Compare controllers with one observation, reward and 150-step criterion.

    Training assigns sliding friction by world index. Each evaluation condition
    overrides that schedule. The fixed socket displacement is in world XY (mm)
    and the optional initial pin rotation is about world Y (rad). Neither
    consumes random numbers. The last four observations contain the normalized
    lateral command and socket displacement in mm. Friction is unobserved.
    """

    def __init__(
        self,
        num_envs: int,
        *,
        seed: int = 11,
        controller: str = "c0",
        friction_scales: tuple[float, ...] = (1.0, 0.8, 0.9, 1.1),
        condition: str = "train",
        bore_offset_mm: tuple[float, float] = (0.0, 0.0),
        tilt_rad: float = 0.0,
        precision_mode: str = "fp32_refined",
        device: str = "cuda:0",
    ) -> None:
        if controller not in ("c0", "c1"):
            raise ValueError("Expected c0 or c1")
        if condition != "train" and condition not in _EVAL_SCALES:
            raise ValueError(f"Unknown friction condition {condition!r}")
        if len(bore_offset_mm) != 2 or not all(
            math.isfinite(x) for x in (*bore_offset_mm, tilt_rad)
        ):
            raise ValueError("Expected finite XY offset and initial tilt")
        self.controller = controller
        self.condition = condition
        self.bore_offset_mm = tuple(bore_offset_mm)
        self.tilt_rad = tilt_rad
        super().__init__(
            num_envs,
            seed=seed,
            device=device,
            precision_mode=precision_mode,
            variant="r13",
            friction_scales=_EVAL_SCALES.get(condition, friction_scales),
        )
        self.offset_mm = self.target.new_tensor(self.bore_offset_mm)
        self.target[:2] += self.offset_mm / 1000
        self.xy_command = self.feed.new_zeros((num_envs, 2))

    def _sample_initial_state(self, count, generator=None):
        x = super()._sample_initial_state(count, generator)
        if self.tilt_rad:
            x[:, 12] = math.cos(self.tilt_rad / 2)
            x[:, 14] = math.sin(self.tilt_rad / 2)
        return x

    def _reset_task_buffers(self, reset_mask):
        super()._reset_task_buffers(reset_mask)
        # The hand starts at nominal X and shares the pin's randomized Y.
        y = self._phys_state[:, 10].detach() / 0.0006
        start = torch.stack((torch.zeros_like(y), y), dim=1)
        self.xy_command = (
            start
            if reset_mask is None
            else torch.where(reset_mask[:, None], start, self.xy_command)
        )

    def _extra_checkpoint_tensors(self):
        return (*super()._extra_checkpoint_tensors(), self.xy_command)

    def _restore_extra_checkpoint_tensors(self, extra):
        super()._restore_extra_checkpoint_tensors(extra[:-1])
        self.xy_command = extra[-1]

    def detach_state(self) -> torch.Tensor:
        """Truncate both lateral and axial integrators together."""
        self.xy_command = self.xy_command.detach()
        return super().detach_state()

    def _cmd(self, a):
        if self.controller == "c1":
            return super()._cmd(a)
        return (self.feed + 0.24 * a[:, 2]).clamp(0, 26.6)

    def _action_to_ctrl(self, action):
        # PandaPin.step calls this once per control tick. Integrate only in
        # command space, leaving PPO samples and applied action history intact.
        a = action.clamp(-1, 1)
        if self.controller == "c0":
            self.xy_command = (self.xy_command + 0.1 * a[:, :2]).clamp(-1, 1)
            a = torch.cat((self.xy_command, a[:, 2:]), 1)
        else:
            self.xy_command = a[:, :2]
        return super()._action_to_ctrl(a)

    def _obs(self, x, feed, t, prev):
        return torch.cat(
            (
                super()._obs(x, feed, t, prev),
                self.xy_command,
                self.offset_mm.expand(len(x), -1),
            ),
            1,
        )

    def _control_reward(self, x, st, a, prev, contacts):
        # Use the prior physical travel command for both controllers. No
        # prediction of the next command or controller-dependent gain here.
        support = _pin_forces(contacts, st)
        if not self.force_grad:
            support = support.detach()
        grip = support[:, 0] * support[:, 1]
        depth = (0.05 - st[:, 11]) * 1000
        lateral = (st[:, 9:11] - self.target[:2]).norm(dim=1) * 1000
        seat = torch.exp(-2 * lateral) * torch.exp(-(depth - 25.0).abs())
        tip = _pin_tip_mm(st, self.target)
        entry = torch.sigmoid((0.6 - depth) / 0.25)
        eccentricity = torch.log1p((tip / 0.257).square().sum(1))
        stall = torch.nn.functional.softplus((self.feed - (depth + 2) - 2.5) / 0.4)
        advance = (x[:, 11] - st[:, 11]) * 1000
        # Scale the smooth centering bonus by radial clearance, without
        # changing any acceptance threshold or rewarding a centered free pin.
        centered = (1 + (tip / (CLEARANCE * 1000)).square().sum(1)).reciprocal()
        return (
            self._reward(x, st, a, prev)
            + (0.35 + 1.5 * seat) * grip
            - 0.40 * support[:, 2]
            - 2.5 * entry * eccentricity
            - 0.8 * torch.log1p(stall.square())
            + 1.5 * torch.tanh(advance / 0.25)
            + 2.0 * depth / 25
            + 2.0 * seat * grip * centered
        )
