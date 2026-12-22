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
"""Factory PegInsert scoring on the free-pin MuJoCo precision fixture."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from functools import lru_cache
from typing import Any

import mujoco
import numpy as np
import torch

from ..core.base_env import DiffMuJoCoBaseEnv
from .gradient_study import StudyPin, _pin_tip_mm
from .pin_model import pin_reference, pin_scene

__all__ = ["P0Pin"]


def _factory_xml(xml: str) -> str:
    """Match Factory's materials and closed finger drives on the existing MJCF."""
    root = ET.fromstring(xml)
    # PegInsert disables gravity on both moving assets. The socket is static.
    root.find("option").set("gravity", "0 0 0")
    for geom in root.findall(".//geom"):
        geom.set("friction", ".75 .005 .0001")
    for motor in root.findall("actuator/position"):
        if motor.get("joint").startswith("finger"):
            motor.attrib.update(kp="7500", kv="173", forcerange="-40 40")
        else:
            # Match the nominal decay time across the seven position drives.
            # Include the existing joint damping (1 N m s/rad) exactly once.
            kp = 2 * float(motor.get("kp"))
            motor.attrib.update(kp=str(kp), kv=str(0.04 * kp - 1))
    return ET.tostring(root, encoding="unicode")


@lru_cache(maxsize=2)
def _upright_knots(intervals: int = 266) -> np.ndarray:
    """Tabulate upright IK at 0.1 mm spacing without gravity feedforward."""
    model = mujoco.MjModel.from_xml_string(pin_scene())
    data = mujoco.MjData(model)
    jac = np.zeros((6, model.nv))
    site = model.site("tcp").id

    def increment(q: np.ndarray) -> np.ndarray:
        data.qpos[:7] = q
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_jacSite(model, data, jac[:3], jac[3:], site)
        return -0.0001 * np.linalg.pinv(jac[:, :7])[:, 2]

    initial, _ = pin_reference()
    data.qpos[:] = initial[:16]
    knots = [initial[:7]]
    for _ in range(intervals):
        q = knots[-1]
        knots.append(q + increment(q + 0.5 * increment(q)))
    return np.array(knots)


def _factory_score(
    state: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return instantaneous Factory validity and the four-keypoint reward."""
    w, x, y, z = state[:, 12:16].unbind(1)
    # n - e_z for the pin axis n. The MJCF frame and target are both
    # expressed at shaft mid-height. Factory uses the bottom of the shaft.
    delta = 2 * torch.stack((x * z + w * y, y * z - w * x, -x * x - y * y), 1)
    base = state[:, 9:12] - target - 0.025 * delta
    centered = base[:, :2].norm(dim=1) < 0.0025
    valid = centered & (base[:, 2] < 0.001)
    engaged = centered & (base[:, 2] < 0.0225)
    offsets = torch.stack(
        (-0.075 * delta, -0.025 * delta, 0.025 * delta, 0.075 * delta), 1
    )
    dist = (base[:, None] + offsets).norm(dim=2).mean(1)

    # Equivalent to 1 / (2 cosh(a*d) + b), including for distant failures.
    def score(a: float, b: float) -> torch.Tensor:
        t = torch.exp(-a * dist)
        return t / (1 + b * t + t.square())

    return valid, score(5, 4) + score(50, 2) + score(100, 0) + engaged + valid


class _FactoryScene(DiffMuJoCoBaseEnv):
    """Adapt the scene before solver construction and friction replication."""

    def __init__(self, *, xml: str, **kwargs: Any) -> None:
        self.obs_dim += 6
        super().__init__(xml=_factory_xml(xml), gravity=(0.0, 0.0, 0.0), **kwargs)


class P0Pin(StudyPin, _FactoryScene):
    """Drive a free peg with two closed physical fingers and four policy inputs.

    At the existing 14 ms control cadence the filtered actions request lateral
    displacement from the initial hand position, signed axial advance (positive
    down) and wrist yaw. Zero commands never center or advance the initial grip.
    The controller does not inspect shaft depth, pose, contacts or episode time.
    The compact precision reset and joint PD backend of StudyPin are retained.

    With refinement=True the hand has 26.9 mm of travel, leaving 0.1 mm
    before the nominal end of the 2 mm approach and 25 mm insertion.
    Only the travel limit changes. The signed command, rewards and original
    26.6 mm observation scale are preserved.

    The isaac_valid info entry is the instantaneous Isaac Lab v3.0.0 PegInsert
    criterion. The isaac_success entry scores it at timeout and success keeps the
    original eight-tick strict criterion. The isaac_reward entry excludes the
    optional tip alignment term. Friction factors cycle by world index.
    """

    def __init__(
        self,
        num_envs: int,
        seed: int = 11,
        device: str = "cuda:0",
        friction_scales: tuple[float, ...] = (1.0,),
        *,
        precision_mode: str = "fp32_refined",
        align_tip: bool = True,
        refinement: bool = False,
    ) -> None:
        super().__init__(
            num_envs,
            seed=seed,
            device=device,
            precision_mode=precision_mode,
            variant="r13",
            friction_scales=friction_scales,
        )
        self.align_tip = align_tip
        self.refinement = refinement
        self.knots = self.initial.new_tensor(_upright_knots(269 if refinement else 266))
        self.filtered = torch.zeros_like(self._prev_action)
        self.origin = self.filtered[:, :2].clone()

    def _reset_task_buffers(self, reset_mask):
        super()._reset_task_buffers(reset_mask)
        # In the paired precision reset the hand follows only the Y offset.
        y = self._phys_state[:, 10].detach()
        origin = torch.stack((torch.zeros_like(y), y), dim=1)
        if reset_mask is None:
            self.origin = origin
            self.filtered = torch.zeros_like(self.filtered)
        else:
            self.origin = torch.where(reset_mask[:, None], origin, self.origin)
            self.filtered = torch.where(reset_mask[:, None], 0.0, self.filtered)

    def _extra_checkpoint_tensors(self):
        return (*super()._extra_checkpoint_tensors(), self.origin, self.filtered)

    def _restore_extra_checkpoint_tensors(self, extra):
        super()._restore_extra_checkpoint_tensors(extra[:-2])
        self.origin, self.filtered = extra[-2:]

    def detach_state(self) -> torch.Tensor:
        """Detach the action filter as well as the axial command accumulator."""
        self.filtered = self.filtered.detach()
        return super().detach_state()

    def _cmd(self, a):
        travel_mm = (self.knots.shape[0] - 1) / 10
        return (self.feed + 0.25 * self.filtered[:, 2]).clamp(0, travel_mm)

    def _action_to_ctrl(self, action):
        self.filtered = torch.lerp(self.filtered, action.clamp(-1, 1), 0.2)
        u = self._cmd(action) * 10
        k = u.long().clamp(0, self.knots.shape[0] - 2)
        ref = torch.lerp(self.knots[k], self.knots[k + 1], (u - k)[:, None])
        q = ref + (self.origin + 0.0006 * self.filtered[:, :2]) @ self.lateral
        wrist = q[:, 6:7] - 0.097 * self.filtered[:, 3:4]
        # Closed position targets only. Contact transmits the entire motion.
        ctrl = torch.cat((q[:, :6], wrist, torch.zeros_like(self.origin)), 1)
        return ctrl.clamp(self.ranges[:, 0], self.ranges[:, 1])

    def _obs(self, x, feed, t, prev):
        return torch.cat(
            (super()._obs(x, feed, t, prev), self.filtered, self.origin * 1000), 1
        )

    def _control_reward(self, x, st, a, prev, contacts):
        valid, reward = _factory_score(st, self.target)
        self._isaac_valid = valid
        self._isaac_reward = reward.detach()
        if self.align_tip:
            # Resolve the 57 um clearance plus the 200 um lead-in. Factory's
            # keypoint distance alone is dominated by Z before the peg enters.
            radial = _pin_tip_mm(st, self.target).square().sum(1)
            reward = reward + 0.03 / (1 + radial / 0.257**2)
        return reward

    def step(self, action: torch.Tensor) -> tuple:
        """Report both pre-reset verdicts and the unshaped Factory score."""
        obs, reward, term, tr, info = super().step(action)
        info.update(
            isaac_valid=self._isaac_valid,
            isaac_success=self._isaac_valid & tr,
            isaac_reward=self._isaac_reward,
        )
        return obs, reward, term, tr, info
