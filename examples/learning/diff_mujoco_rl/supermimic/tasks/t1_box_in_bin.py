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

"""Task 1: BoxInBin — exact port from emoPointer/supermimic_manipulation/tasks/box_in_bin.

Exact geometry from ``tasks/box_in_bin/props.py``:
- Free box: half-extents (0.0565, 0.0225, 0.0505) m, mass 0.10 kg
- Fixed open bin: 5 box geoms (floor + 4 walls), inner half-extents (0.097, 0.062) m
- 4 OmniReset categories:
  0. ObjectAnywhereEEAnywhere
  1. ObjectRestingEEGrasped
  2. ObjectAnywhereEEGrasped
  3. ObjectPartiallyAssembledEEGrasped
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

BOX_HALF = (0.0565, 0.0225, 0.0505)
BOX_REST_Z = 0.0505
BIN_POS = (0.27, 0.09, 0.0205)
BIN_INNER = (0.097, 0.062)
GOAL_POS = (
    BIN_POS[0],
    BIN_POS[1],
    0.0565,
)  # box center resting on bin floor (z=0.006+0.0505)


def build_box_in_bin_xml() -> str:
    arm_body, arm_act = build_arx5_arm_xml(finger_friction=1.8)
    bx, by, bz = BIN_POS
    return f"""<mujoco model="supermimic_box_in_bin">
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
    <!-- Exact 5-box open bin from supermimic_manipulation/tasks/box_in_bin/props.py -->
    <geom name="bin_floor" type="box" pos="{bx:.4f} {by:.4f} {bz - 0.01475:.5f}" size="0.10725 0.07225 0.00475"
          contype="4" conaffinity="10" condim="3" margin="0" gap="0" friction="1.0 1.0 0.005" solref="0.016 1.0"/>
    <geom name="bin_wall_ny" type="box" pos="{bx:.4f} {by - 0.07225:.5f} {bz:.5f}" size="0.112 0.00475 0.0195"
          contype="4" conaffinity="10" condim="3" margin="0" gap="0" friction="1.0 1.0 0.005" solref="0.016 1.0"/>
    <geom name="bin_wall_nx" type="box" pos="{bx - 0.10725:.5f} {by:.4f} {bz:.5f}" size="0.00475 0.077 0.0195"
          contype="4" conaffinity="10" condim="3" margin="0" gap="0" friction="1.0 1.0 0.005" solref="0.016 1.0"/>
    <geom name="bin_wall_py" type="box" pos="{bx:.4f} {by + 0.07225:.5f} {bz:.5f}" size="0.112 0.00475 0.0195"
          contype="4" conaffinity="10" condim="3" margin="0" gap="0" friction="1.0 1.0 0.005" solref="0.016 1.0"/>
    <geom name="bin_wall_px" type="box" pos="{bx + 0.10725:.5f} {by:.4f} {bz:.5f}" size="0.00475 0.077 0.0195"
          contype="4" conaffinity="10" condim="3" margin="0" gap="0" friction="1.0 1.0 0.005" solref="0.016 1.0"/>

    <body name="box" pos="0.24 -0.10 {BOX_REST_Z:.4f}">
      <freejoint name="box_free"/>
      <geom name="box_collision" type="box" size="{BOX_HALF[0]:.4f} {BOX_HALF[1]:.4f} {BOX_HALF[2]:.4f}"
            mass="0.10" contype="2" conaffinity="13" condim="3" margin="0" gap="0"
            friction="1.2 1.2 0.005" solref="0.016 1.0" solimp="0.92 0.96 0.002 0.5 2"/>
    </body>
  </worldbody>
  <actuator>
    {arm_act}
  </actuator>
</mujoco>"""


class BoxInBinEnv(ARX5RigidObjectEnv):
    TASK_NAME = "box_in_bin"
    OBJ_BODY_NAME = "box"
    OBJ_JOINT_NAME = "box_free"
    GOAL_POS = GOAL_POS
    HELD_WIDTH = 0.0225
    RELEASE_OPENING = 0.028
    RESET_CATEGORIES = (
        "ObjectAnywhereEEAnywhere",
        "ObjectRestingEEGrasped",
        "ObjectAnywhereEEGrasped",
        "ObjectPartiallyAssembledEEGrasped",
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
            xml=build_box_in_bin_xml(),
            num_envs=num_envs,
            max_episode_steps=120,
            nconmax=48,
            njmax=192,
            precision_mode=precision_mode,
            device=device,
            seed=seed,
            bank_seed=bank_seed,
        )
        self._box_half_t = torch.tensor(
            BOX_HALF, dtype=torch.float32, device=self.device
        )
        self._bin_pos_t = torch.tensor(BIN_POS, dtype=torch.float32, device=self.device)
        self._above_bin_t = torch.tensor(
            [BIN_POS[0], BIN_POS[1], 0.145], dtype=torch.float32, device=self.device
        )
        self._reach_off_t = torch.tensor(
            [0.0, 0.0, 0.01], dtype=torch.float32, device=self.device
        )
        self._init_reset_bank()

    def _generate_category_states(
        self, category: int, count: int, gen: torch.Generator
    ) -> torch.Tensor:
        dev = self.device
        st = torch.zeros((count, self.nq + self.nv), dtype=torch.float32, device=dev)
        st[:, : self.nq] = self._qpos0.unsqueeze(0)

        if category == 0:
            # Cat 0: Box resting on table in pickup zone, arm at home pose with open fingers
            ox = _rand_u((count,), 0.19, 0.30, gen, dev)
            oy = _rand_u((count,), -0.14, -0.05, gen, dev)
            oz = torch.full((count,), BOX_REST_Z + 0.001, device=dev)
            yaw = _rand_u((count,), -0.35, 0.35, gen, dev)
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
            # Cat 1: Box resting on table, gripped cleanly by both fingers
            ox = _rand_u((count,), 0.19, 0.30, gen, dev)
            oy = _rand_u((count,), -0.14, -0.05, gen, dev)
            oz = torch.full((count,), BOX_REST_Z + 0.001, device=dev)
            yaw = _rand_u((count,), -0.35, 0.35, gen, dev)
        elif category == 2:
            # Cat 2: Box lifted in air halfway toward bin
            ox = _rand_u((count,), 0.21, 0.31, gen, dev)
            oy = _rand_u((count,), -0.09, 0.05, gen, dev)
            oz = _rand_u((count,), 0.11, 0.18, gen, dev)
            yaw = _rand_u((count,), -0.30, 0.30, gen, dev)
        else:
            # Cat 3: Box grasped directly over/entering the bin
            ox = BIN_POS[0] + _rand_u((count,), -0.030, 0.030, gen, dev)
            oy = BIN_POS[1] + _rand_u((count,), -0.022, 0.022, gen, dev)
            oz = _rand_u((count,), 0.072, 0.115, gen, dev)
            yaw = _rand_u((count,), -0.20, 0.20, gen, dev)

        obj_pos = torch.stack((ox, oy, oz), dim=-1)
        grasp_tgt = obj_pos + torch.tensor([0.0, 0.0, 0.010], device=dev)
        R_tgt = topdown_grasp_rot(yaw)
        q_arm = self._arx_kin.solve_ik(grasp_tgt, R_tgt)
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
        del ee_R
        # Native placement check from BoxInBinMDP
        delta = obj_pos - self._bin_pos_t.unsqueeze(0)
        ext = (obj_R.abs() * self._box_half_t[None, None, :]).sum(dim=-1)  # (B, 3)
        in_x = BIN_INNER[0] - delta[:, 0].abs() - ext[:, 0]
        in_y = BIN_INNER[1] - delta[:, 1].abs() - ext[:, 1]
        floor_z = BIN_POS[2] - 0.010  # bin floor top = 0.0105
        bottom_z = obj_pos[:, 2] - ext[:, 2]
        on_floor = 0.012 - (bottom_z - floor_z).abs()
        placed_soft = (
            torch.sigmoid(in_x / 0.015)
            * torch.sigmoid(in_y / 0.015)
            * torch.sigmoid(on_floor / 0.012)
        )
        placed_hard = (
            (in_x > -0.004)
            & (in_y > -0.004)
            & (on_floor > 0.0)
            & (obj_pos[:, 2] < 0.095)
        )

        fin = rq[:, 6:8]
        released_hard = (fin > self.RELEASE_OPENING).all(dim=-1)
        speed_lin = torch.sqrt((obj_vel[:, :3] ** 2).sum(dim=-1) + 1e-8)
        speed_ang = torch.sqrt((obj_vel[:, 3:6] ** 2).sum(dim=-1) + 1e-8)
        stable_hard = (speed_lin < 0.06) & (speed_ang < 0.5)
        candidate = placed_hard & released_hard & stable_hard

        # Strictly monotonic smooth differentiable reward (zero hover cliff between stages!)
        fin_mean = fin.mean(dim=-1)
        d_reach = torch.sqrt(
            ((grasp_pos - (obj_pos + self._reach_off_t.unsqueeze(0))) ** 2).sum(-1)
            + 1e-6
        )
        near_obj = torch.sigmoid((0.032 - d_reach) / 0.012)
        open_pre = torch.sigmoid((fin_mean - (self.HELD_WIDTH + 0.008)) / 0.006)
        closed_on = torch.sigmoid((self.HELD_WIDTH + 0.006 - fin_mean) / 0.005)
        held_soft = near_obj * closed_on
        xy_to_bin = torch.sqrt((delta[:, :2] ** 2).sum(-1) + 1e-8)
        over_bin = torch.sigmoid((0.060 - xy_to_bin) / 0.022)

        # Stage 1: Open-hand approach (never drops once box enters bin)
        r_reach = 0.8 * torch.maximum(
            (1.0 - torch.tanh(4.5 * d_reach))
            * (0.4 + 0.6 * torch.maximum(open_pre, held_soft)),
            placed_soft,
        )
        # Stage 2: Grasp engagement (monotonic: over_bin/placed preserves credit so releasing never loses points!)
        r_grasp = 0.8 * torch.maximum(held_soft, torch.maximum(over_bin, placed_soft))
        # Stage 3: Wall-clearance lift (monotonic: moving over bin keeps full lift credit -> zero cliff!)
        lift_prog = torch.sigmoid((obj_pos[:, 2] - (BOX_REST_Z + 0.050)) / 0.025)
        r_lift = 1.0 * torch.maximum(
            held_soft * lift_prog, torch.maximum(over_bin, placed_soft)
        )

        # Stage 4: Carry over bin wall & lower into bin
        d_above = torch.sqrt(
            ((obj_pos - self._above_bin_t.unsqueeze(0)) ** 2).sum(-1) + 1e-6
        )
        d_place = torch.sqrt(
            ((obj_pos - self._goal_pos_t.unsqueeze(0)) ** 2).sum(-1) + 1e-6
        )
        d_carry = torch.minimum(d_above, d_place)
        r_place = (
            2.0 * torch.exp(-4.5 * d_carry)
            + 2.2 * torch.exp(-6.5 * d_place) * (0.3 + 0.7 * over_bin)
            + 1.8 * placed_soft
        )

        # Stage 5: Release & settle cleanly inside bin
        open_frac = torch.sigmoid((fin - (self.HELD_WIDTH + 0.004)) / 0.004).mean(
            dim=-1
        )
        rel_f = torch.sigmoid((fin - self.RELEASE_OPENING) / 0.004)
        rel_soft = rel_f[:, 0] * rel_f[:, 1]
        stab_soft = torch.sigmoid((0.06 - speed_lin) / 0.03) * torch.sigmoid(
            (0.5 - speed_ang) / 0.25
        )
        cand_soft = placed_soft * rel_soft * stab_soft
        r_release = 2.2 * placed_soft * open_frac + 2.8 * cand_soft

        # Smoothness costs
        r_cost = (
            -0.02 * (action**2).mean(dim=-1)
            - 0.03 * ((action - prev_action) ** 2).mean(dim=-1)
            - 0.003 * (rdq[:, :6] ** 2).mean(dim=-1)
        )
        reward = r_reach + r_grasp + r_lift + r_place + r_release + r_cost
        return (
            reward,
            candidate,
            {"box_dist": d_place.detach(), "placed": placed_hard.float().detach()},
        )


TASK_SPEC: dict[str, Any] = {
    "name": "box_in_bin",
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
) -> BoxInBinEnv:
    return BoxInBinEnv(
        num_envs=num_envs,
        precision_mode=precision_mode,
        seed=seed,
        bank_seed=bank_seed,
    )
