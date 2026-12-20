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

"""Task 2: Lemon — exact port from emoPointer/supermimic_manipulation/tasks/lemon.

Faithful primitive-geom geometry:
- Free 80 g lemon: horizontal capsule (radius 0.020 m, half-length 0.012 m -> 64 mm x 40 mm x 40 mm,
  matching ``held_width = 0.0199 m``, ``LEMON_MASS = 0.080 kg``)
- Fixed plate: 5-box shallow dish (flat base + 4 low rim walls, matching 5-piece plate)
- 4 OmniReset categories:
  0. ObjectAnywhereEEAnywhere
  1. ObjectRestingEEGrasped
  2. ObjectAirborneEEGrasped
  3. ObjectNearGoalEEGrasped
"""

from __future__ import annotations

from typing import Any

import torch

from ..arx5_base import (
    ARX5_FINGER_OPEN,
    build_arx5_arm_xml,
    topdown_grasp_rot,
    yaw_to_quat_wxyz,
)
from ._rigid_common import ARX5RigidObjectEnv, _rand_u

LEMON_RADIUS = 0.020
LEMON_HALF_LEN = 0.012
LEMON_REST_Z = LEMON_RADIUS + 0.001
PLATE_POS = (0.28, 0.08, 0.006)
GOAL_HEIGHT = (
    0.025  # lemon center height above plate center when resting on plate floor
)
GOAL_POS = (PLATE_POS[0], PLATE_POS[1], PLATE_POS[2] + GOAL_HEIGHT)


def build_lemon_xml() -> str:
    arm_body, arm_act = build_arx5_arm_xml(finger_friction=1.9)
    px, py, pz = PLATE_POS
    return f"""<mujoco model="supermimic_lemon">
  <compiler angle="radian" autolimits="true"/>
  <default><geom margin="0" gap="0"/></default>
  <option timestep="0.005" integrator="implicitfast" solver="Newton" cone="pyramidal"
          iterations="50" tolerance="1e-10">
    <flag nativeccd="disable"/>
  </option>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 0" size="2 2 0.05" margin="0" gap="0"
          contype="1" conaffinity="14" condim="3" friction="0.8 0.8 0.005" solref="0.016 1.0"/>
    {arm_body}
    <!-- 5-box shallow plate dish centered at PLATE_POS -->
    <geom name="plate_floor" type="box" pos="{px:.4f} {py:.4f} {pz - 0.002:.4f}" size="0.068 0.068 0.004"
          contype="4" conaffinity="10" condim="3" margin="0" gap="0" friction="1.1 1.1 0.005" solref="0.016 1.0"/>
    <geom name="plate_rim_px" type="box" pos="{px + 0.068:.4f} {py:.4f} {pz + 0.006:.4f}" size="0.006 0.072 0.008"
          contype="4" conaffinity="10" condim="3" margin="0" gap="0" friction="1.0 1.0 0.005" solref="0.016 1.0"/>
    <geom name="plate_rim_nx" type="box" pos="{px - 0.068:.4f} {py:.4f} {pz + 0.006:.4f}" size="0.006 0.072 0.008"
          contype="4" conaffinity="10" condim="3" margin="0" gap="0" friction="1.0 1.0 0.005" solref="0.016 1.0"/>
    <geom name="plate_rim_py" type="box" pos="{px:.4f} {py + 0.068:.4f} {pz + 0.006:.4f}" size="0.072 0.006 0.008"
          contype="4" conaffinity="10" condim="3" margin="0" gap="0" friction="1.0 1.0 0.005" solref="0.016 1.0"/>
    <geom name="plate_rim_ny" type="box" pos="{px:.4f} {py - 0.068:.4f} {pz + 0.006:.4f}" size="0.072 0.006 0.008"
          contype="4" conaffinity="10" condim="3" margin="0" gap="0" friction="1.0 1.0 0.005" solref="0.016 1.0"/>

    <body name="lemon" pos="0.25 -0.09 {LEMON_REST_Z:.4f}">
      <freejoint name="lemon_free"/>
      <!-- Horizontal capsule along local X: diameter 40 mm along Y/Z, length 64 mm along X -->
      <geom name="lemon_collision" type="capsule" fromto="{-LEMON_HALF_LEN:.4f} 0 0 {LEMON_HALF_LEN:.4f} 0 0"
            size="{LEMON_RADIUS:.4f}" mass="0.080"
            contype="2" conaffinity="13" condim="3" margin="0" gap="0"
            friction="1.6 1.6 0.005" solref="0.016 1.0" solimp="0.92 0.96 0.002 0.5 2"/>
    </body>
  </worldbody>
  <actuator>
    {arm_act}
  </actuator>
</mujoco>"""


class LemonEnv(ARX5RigidObjectEnv):
    TASK_NAME = "lemon"
    OBJ_BODY_NAME = "lemon"
    OBJ_JOINT_NAME = "lemon_free"
    GOAL_POS = GOAL_POS
    HELD_WIDTH = 0.0199
    RELEASE_OPENING = 0.024
    RESET_CATEGORIES = (
        "ObjectAnywhereEEAnywhere",
        "ObjectRestingEEGrasped",
        "ObjectAirborneEEGrasped",
        "ObjectNearGoalEEGrasped",
    )

    def __init__(
        self,
        num_envs: int = 128,
        *,
        precision_mode: str = "fp32_refined",
        device: str | torch.device = "cuda:0",
        seed: int = 0,
        bank_seed: int | None = None,
    ) -> None:
        super().__init__(
            xml=build_lemon_xml(),
            num_envs=num_envs,
            max_episode_steps=120,
            nconmax=48,
            njmax=192,
            precision_mode=precision_mode,
            device=device,
            seed=seed,
            bank_seed=bank_seed,
        )
        self._plate_pos_t = torch.tensor(
            PLATE_POS, dtype=torch.float32, device=self.device
        )
        self._above_plate_t = torch.tensor(
            [PLATE_POS[0], PLATE_POS[1], 0.115], dtype=torch.float32, device=self.device
        )
        self._init_reset_bank()

    def _generate_category_states(
        self, category: int, count: int, gen: torch.Generator
    ) -> torch.Tensor:
        dev = self.device
        st = torch.zeros((count, self.nq + self.nv), dtype=torch.float32, device=dev)
        st[:, : self.nq] = self._qpos0.unsqueeze(0)

        if category == 0:
            ox = _rand_u((count,), 0.20, 0.31, gen, dev)
            oy = _rand_u((count,), -0.13, -0.04, gen, dev)
            oz = torch.full((count,), LEMON_REST_Z, device=dev)
            yaw = _rand_u((count,), -0.40, 0.40, gen, dev)
            st[:, self._obj_qadr : self._obj_qadr + 3] = torch.stack(
                (ox, oy, oz), dim=-1
            )
            st[:, self._obj_qadr + 3 : self._obj_qadr + 7] = yaw_to_quat_wxyz(yaw)
            st[:, self._arm_qadr] = self._home_arm_q.unsqueeze(0) + _rand_u(
                (count, 6), -0.06, 0.06, gen, dev
            )
            st[:, self._fin_qadr] = ARX5_FINGER_OPEN
            return st

        if category == 1:
            ox = _rand_u((count,), 0.20, 0.31, gen, dev)
            oy = _rand_u((count,), -0.13, -0.04, gen, dev)
            oz = torch.full((count,), LEMON_REST_Z, device=dev)
            yaw = _rand_u((count,), -0.35, 0.35, gen, dev)
        elif category == 2:
            ox = _rand_u((count,), 0.22, 0.32, gen, dev)
            oy = _rand_u((count,), -0.08, 0.05, gen, dev)
            oz = _rand_u((count,), 0.09, 0.16, gen, dev)
            yaw = _rand_u((count,), -0.35, 0.35, gen, dev)
        else:
            ox = PLATE_POS[0] + _rand_u((count,), -0.025, 0.025, gen, dev)
            oy = PLATE_POS[1] + _rand_u((count,), -0.025, 0.025, gen, dev)
            oz = _rand_u((count,), 0.045, 0.085, gen, dev)
            yaw = _rand_u((count,), -0.30, 0.30, gen, dev)

        obj_pos = torch.stack((ox, oy, oz), dim=-1)
        R_tgt = topdown_grasp_rot(yaw)
        q_arm = self._arx_kin.solve_ik(obj_pos, R_tgt)
        st[:, self._arm_qadr] = q_arm
        st[:, self._fin_qadr] = self.HELD_WIDTH - 0.001
        st[:, self._obj_qadr : self._obj_qadr + 3] = obj_pos
        st[:, self._obj_qadr + 3 : self._obj_qadr + 7] = yaw_to_quat_wxyz(yaw)
        return self._settle_grasped_states(
            st, q_fin_close=self.HELD_WIDTH - 0.005, settle_substeps=8
        )

    def _eval_reward_from_state_components(
        self,
        rq: torch.Tensor,
        rdq: torch.Tensor,
        grasp_pos: torch.Tensor,
        ee_R: torch.Tensor,
        obj_pos: torch.Tensor,
        obj_R: torch.Tensor,
        obj_vel: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        del ee_R, obj_R, obj_vel
        # Native LemonMDP criteria: XY < 45mm, height diff in (5, 120)mm & resting on plate, released
        delta = obj_pos - self._plate_pos_t.unsqueeze(0)
        xy_dist = torch.sqrt((delta[:, :2] ** 2).sum(-1) + 1e-8)
        height = delta[:, 2]
        resting_soft = (
            torch.sigmoid((0.045 - xy_dist) / 0.012)
            * torch.sigmoid((height - 0.005) / 0.008)
            * torch.sigmoid((GOAL_HEIGHT + 0.015 - height) / 0.010)
        )
        resting_hard = (
            (xy_dist < 0.045) & (height > 0.005) & (height < GOAL_HEIGHT + 0.015)
        )

        fin = rq[:, 6:8]
        released_hard = (fin > self.RELEASE_OPENING).all(dim=-1)
        candidate = resting_hard & released_hard

        fin_mean = fin.mean(dim=-1)
        d_reach = torch.sqrt(((grasp_pos - obj_pos) ** 2).sum(-1) + 1e-6)
        near_obj = torch.sigmoid((0.030 - d_reach) / 0.010)
        open_pre = torch.sigmoid((fin_mean - (self.HELD_WIDTH + 0.008)) / 0.006)
        closed_on = torch.sigmoid((self.HELD_WIDTH + 0.005 - fin_mean) / 0.005)
        held_soft = near_obj * closed_on
        over_plate = torch.sigmoid((0.052 - xy_dist) / 0.020)

        r_reach = 0.8 * torch.maximum(
            (1.0 - torch.tanh(4.5 * d_reach))
            * (0.4 + 0.6 * torch.maximum(open_pre, held_soft)),
            resting_soft,
        )
        r_grasp = 0.8 * torch.maximum(
            held_soft, torch.maximum(over_plate, resting_soft)
        )
        lift_prog = torch.sigmoid((obj_pos[:, 2] - (LEMON_REST_Z + 0.040)) / 0.022)
        r_lift = 1.0 * torch.maximum(
            held_soft * lift_prog, torch.maximum(over_plate, resting_soft)
        )

        d_above = torch.sqrt(
            ((obj_pos - self._above_plate_t.unsqueeze(0)) ** 2).sum(-1) + 1e-6
        )
        d_place = torch.sqrt(
            ((obj_pos - self._goal_pos_t.unsqueeze(0)) ** 2).sum(-1) + 1e-6
        )
        d_carry = torch.minimum(d_above, d_place)
        r_place = (
            2.0 * torch.exp(-5.0 * d_carry)
            + 2.2 * torch.exp(-7.0 * d_place) * (0.3 + 0.7 * over_plate)
            + 1.8 * resting_soft
        )

        open_frac = torch.sigmoid((fin - (self.HELD_WIDTH + 0.003)) / 0.004).mean(
            dim=-1
        )
        rel_f = torch.sigmoid((fin - self.RELEASE_OPENING) / 0.004)
        rel_soft = rel_f[:, 0] * rel_f[:, 1]
        cand_soft = resting_soft * rel_soft
        r_release = 2.2 * resting_soft * open_frac + 2.8 * cand_soft

        r_cost = (
            -0.025 * (action**2).mean(dim=-1)
            - 0.04 * ((action - prev_action) ** 2).mean(dim=-1)
            - 0.005 * (rdq[:, :6] ** 2).mean(dim=-1)
        )
        reward = r_reach + r_grasp + r_lift + r_place + r_release + r_cost
        return (
            reward,
            candidate,
            {"lemon_xy": xy_dist.detach(), "resting": resting_hard.float().detach()},
        )


TASK_SPEC: dict[str, Any] = {
    "name": "lemon",
    "num_envs": 128,
    "eval_envs": 64,
    "horizon": 16,
    "actor_lr": 4.5e-4,
    "critic_lr": 1.5e-3,
    "ppo_lr": 3e-4,
    "hidden": (256, 256, 128),
}


def make_env(
    num_envs: int = 128,
    precision_mode: str = "fp32_refined",
    seed: int = 0,
    bank_seed: int | None = None,
) -> LemonEnv:
    return LemonEnv(
        num_envs=num_envs,
        precision_mode=precision_mode,
        seed=seed,
        bank_seed=bank_seed,
    )
