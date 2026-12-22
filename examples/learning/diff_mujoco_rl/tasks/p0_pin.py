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

    With clearance=True the stroke is 26.6 mm even with refinement enabled.
    A positive curriculum_steps counts training transitions across all worlds.
    It changes only reset poses and the matching command, never the controller.
    Use zero for evaluation. Contact diagnostics use the original collisions.

    The isaac_valid info entry is the instantaneous Isaac Lab v3.0.0 PegInsert
    criterion. The isaac_success entry scores it at timeout and success keeps the
    original eight-tick strict criterion. The isaac_reward entry excludes the
    optional tip alignment term. Friction factors cycle by world index.
    """

    clearance = False
    curriculum_steps = 0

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
        clearance: bool = False,
        curriculum_steps: int = 0,
    ) -> None:
        if curriculum_steps < 0 or (curriculum_steps and not clearance):
            raise ValueError(
                "Pin curriculum requires clearance and a nonnegative budget"
            )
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
        self.clearance = self.record_pin_geoms = clearance
        self.curriculum_steps = curriculum_steps
        if clearance:
            if not hasattr(self.adjoint, "record_contact_geoms"):
                raise RuntimeError("Pin clearance requires packed contact geometry IDs")
            self.adjoint.record_contact_geoms = True
            # Newton may add a path prefix and numeric suffix to each name.
            names = [
                self.mj_model.geom(i).name.split("/")[-1]
                for i in range(self.mj_model.ngeom)
            ]
            expected = [
                "table",
                *(f"wall{i}" for i in range(32)),
                "palm",
                "left_finger_pad",
                "right_finger_pad",
                "pin",
            ]
            if len(names) != len(expected) or not all(
                n == e or n.startswith(e + "_") for n, e in zip(names, expected)
            ):
                raise ValueError("Unexpected pin collision geometry ordering")
        intervals = 269 if refinement and not clearance else 266
        self.knots = self.initial.new_tensor(_upright_knots(intervals))
        self.filtered = torch.zeros_like(self._prev_action)
        self.origin = self.filtered[:, :2].clone()

    def _start_feed_mm(self) -> float:
        # The bottom starts 2 mm above the mouth. Start 40 um into the
        # 200 um chamfer so initial grip settling clears the straight walls.
        if self.interactions >= self.curriculum_steps:
            return 0.0
        return 2.04 * (1 - self.interactions / self.curriculum_steps)

    def _sample_initial_state(self, count, generator=None):
        state = super()._sample_initial_state(count, generator)
        feed = self._start_feed_mm()
        if not feed:
            return state
        # Reuse both random draws. Keep radial spread below 28 um inside the
        # 57 um clearance and widen only after the bottom exits the mouth.
        spread = 0.075 + 0.925 * max(0.0, 1 - feed / 2)
        state[:, 9:11] = torch.lerp(self.target[:2], state[:, 9:11], spread)
        state[:, 11] -= 0.001 * feed
        u = 10 * feed
        k = int(u)
        ref = torch.lerp(self.knots[k], self.knots[k + 1], u - k)
        state[:, :7] = ref + state[:, 10:11] * self.lateral[1]
        return state

    def _reset_task_buffers(self, reset_mask):
        super()._reset_task_buffers(reset_mask)
        feed = self._start_feed_mm()
        if feed:
            if reset_mask is None:
                self.feed = torch.full_like(self.feed, feed)
            else:
                self.feed = torch.where(reset_mask, feed, self.feed)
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

    def _load_metrics(self, samples: torch.Tensor) -> dict[str, torch.Tensor]:
        if not self.clearance:
            return {}
        dist, _, force, a, b = samples.unbind(-1)
        low, high = torch.minimum(a, b), torch.maximum(a, b)
        wall = (low >= 1) & (low <= 32)
        pad = wall & ((high == 34) | (high == 35))
        overlap = pad & (dist < 0)
        # The last substep must have both pad-to-pin reactions at once.
        grip = torch.stack(
            [
                torch.where((low[-1] == i) & (high[-1] == 36), force[-1], 0.0).sum(-1)
                for i in (34, 35)
            ],
            1,
        )
        hits = overlap.any(-1).T
        return dict(
            pad_wall=hits.any(1),
            pad_wall_substeps=hits,
            pad_wall_loaded=(overlap & (force > 0.01)).any((0, 2)),
            pad_wall_um=torch.where(overlap, -dist, 0.0).amax((0, 2)) * 1e6,
            pad_wall_n=torch.where(pad, force, 0.0).sum(-1).amax(0),
            pin_wall_um=torch.where(wall & (high == 36), -dist, 0.0)
            .clamp_min(0)
            .amax((0, 2))
            * 1e6,
            pad_grip=(grip > 0.01).all(1),
            pad_grip_n=grip,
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
            if self.clearance:
                # Measured bottom relative to the mouth, including shaft tilt.
                # Reward actual insertion through the lead-in, not command travel
                # or force against the fixture. Saturate once engaged.
                depth = (0.05 - st[:, 11]) * 1000 - 50 * st[:, 13:15].square().sum(1)
                center = ((st[:, 9:11] - self.target[:2]) * 1000).square().sum(1)
                alignment = 1 / (1 + radial / 0.257**2 + center / 0.6**2)
                reward = reward + 0.55 * torch.sigmoid((depth + 0.5) / 1.5) * alignment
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
