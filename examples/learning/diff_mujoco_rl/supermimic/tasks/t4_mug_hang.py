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

"""Task 4: MugHang — exact port from emoPointer/supermimic_manipulation/tasks/mug_hang.

Faithful primitive-geom compound rigid body:
- Free compound primitive mug (0.11 kg): 5-box cup body + 3-box U-shaped hollow handle
  with a real physical 26 x 44 mm hole that hooks onto the tree branch under gravity!
- Fixed tree: 100% exact 3-box geometry from ``tasks/mug_hang/props.py`` (base + post + branch)
- 4 OmniReset categories:
  0. ObjectAnywhereEEAnywhere
  1. ObjectRestingEEGrasped
  2. ObjectAirborneEEGrasped
  3. HandleThreadedEEGrasped
"""

from __future__ import annotations

import math
from typing import Any

import torch

from ..arx5_base import (
    ARX5_FINGER_OPEN,
    build_arx5_arm_xml,
    topdown_grasp_rot,
    yaw_to_quat_wxyz,
)
from ._rigid_common import ARX5RigidObjectEnv, _rand_u

MUG_REST_Z = 0.043
MUG_GRASP_LOCAL = (0.0, -0.026, 0.024)  # -Y cup rim wall (half-thickness 0.004 m)
HANDLE_ANCHOR_LOCAL = (0.0, 0.044, 0.008)  # center of hollow handle loop

# Tree placed at (0.25, 0.14, 0.095) rotated yaw = -pi/2 so branch extends along -Y from y=0.125 to y=0.045 at z=0.150
TREE_POS = (0.25, 0.14, 0.095)
BRANCH_INNER_W = (0.25, 0.125, 0.150)
BRANCH_OUTER_W = (0.25, 0.045, 0.150)
BRANCH_DIR_W = (0.0, -1.0, 0.0)
BRANCH_LENGTH = 0.080
HANG_TARGET_W = (0.25, 0.085, 0.150)  # branch midpoint


def build_mug_hang_xml() -> str:
    arm_body, arm_act = build_arx5_arm_xml(
        finger_pad_length=0.042,
        finger_pad_half_y=0.0045,
        finger_pad_half_z=0.009,
        finger_friction=2.0,
    )
    tx, ty, tz = TREE_POS
    # Tree rotated yaw = -90 deg: x_w = tx + y_l, y_w = ty - x_l, z_w = tz + z_l
    return f"""<mujoco model="supermimic_mug_hang">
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
    <!-- Exact 3-box mug tree from supermimic_manipulation/tasks/mug_hang/props.py (yaw=-90 deg) -->
    <geom name="tree_base" type="box" pos="{tx:.4f} {ty:.4f} {tz - 0.080:.4f}" size="0.080 0.080 0.015"
          contype="4" conaffinity="10" condim="3" margin="0" gap="0" friction="0.8 0.8 0.005" solref="0.016 1.0"/>
    <geom name="tree_post" type="box" pos="{tx:.4f} {ty:.4f} {tz + 0.015:.4f}" size="0.015 0.015 0.080"
          contype="4" conaffinity="10" condim="3" margin="0" gap="0" friction="0.8 0.8 0.005" solref="0.016 1.0"/>
    <geom name="tree_branch" type="box" pos="{tx:.4f} {ty - 0.055:.4f} {tz + 0.055:.4f}" size="0.0025 0.040 0.0075"
          contype="4" conaffinity="10" condim="3" margin="0" gap="0" friction="0.9 0.9 0.005" solref="0.016 1.0"/>

    <!-- Compound primitive mug with hollow cup walls + real 26x44 mm U-handle loop on +Y -->
    <body name="mug" pos="0.22 -0.10 {MUG_REST_Z:.4f}">
      <freejoint name="mug_free"/>
      <geom name="mug_bottom" type="box" pos="0 0 -0.036" size="0.028 0.028 0.006" mass="0.030"
            contype="2" conaffinity="13" condim="3" margin="0" gap="0" friction="1.4 1.4 0.005" solref="0.016 1.0" solimp="0.92 0.96 0.002 0.5 2"/>
      <geom name="mug_wall_px" type="box" pos="0.024 0 0" size="0.004 0.028 0.036" mass="0.015"
            contype="2" conaffinity="13" condim="3" margin="0" gap="0" friction="1.4 1.4 0.005" solref="0.016 1.0" solimp="0.92 0.96 0.002 0.5 2"/>
      <geom name="mug_wall_nx" type="box" pos="-0.024 0 0" size="0.004 0.028 0.036" mass="0.015"
            contype="2" conaffinity="13" condim="3" margin="0" gap="0" friction="1.4 1.4 0.005" solref="0.016 1.0" solimp="0.92 0.96 0.002 0.5 2"/>
      <geom name="mug_wall_py" type="box" pos="0 0.024 0" size="0.024 0.004 0.036" mass="0.015"
            contype="2" conaffinity="13" condim="3" margin="0" gap="0" friction="1.4 1.4 0.005" solref="0.016 1.0" solimp="0.92 0.96 0.002 0.5 2"/>
      <geom name="mug_wall_ny" type="box" pos="0 -0.024 0" size="0.024 0.004 0.036" mass="0.015"
            contype="2" conaffinity="13" condim="3" margin="0" gap="0" friction="1.6 1.6 0.005" solref="0.016 1.0" solimp="0.92 0.96 0.002 0.5 2"/>
      <!-- U-shaped handle on +Y with open hole along local X (passes tree branch!) -->
      <geom name="mug_handle_top" type="box" pos="0 0.044 0.026" size="0.005 0.017 0.004" mass="0.007"
            contype="2" conaffinity="13" condim="3" margin="0" gap="0" friction="1.4 1.4 0.005" solref="0.016 1.0" solimp="0.92 0.96 0.002 0.5 2"/>
      <geom name="mug_handle_bot" type="box" pos="0 0.044 -0.026" size="0.005 0.017 0.004" mass="0.007"
            contype="2" conaffinity="13" condim="3" margin="0" gap="0" friction="1.4 1.4 0.005" solref="0.016 1.0" solimp="0.92 0.96 0.002 0.5 2"/>
      <geom name="mug_handle_outer" type="box" pos="0 0.059 0" size="0.005 0.004 0.030" mass="0.006"
            contype="2" conaffinity="13" condim="3" margin="0" gap="0" friction="1.4 1.4 0.005" solref="0.016 1.0" solimp="0.92 0.96 0.002 0.5 2"/>
    </body>
  </worldbody>
  <actuator>
    {arm_act}
  </actuator>
</mujoco>"""


class MugHangEnv(ARX5RigidObjectEnv):
    TASK_NAME = "mug_hang"
    OBJ_BODY_NAME = "mug"
    OBJ_JOINT_NAME = "mug_free"
    GOAL_POS = HANG_TARGET_W
    HELD_WIDTH = 0.0042
    RELEASE_OPENING = 0.016
    RESET_CATEGORIES = (
        "ObjectAnywhereEEAnywhere",
        "ObjectRestingEEGrasped",
        "ObjectAirborneEEGrasped",
        "HandleThreadedEEGrasped",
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
            xml=build_mug_hang_xml(),
            num_envs=num_envs,
            max_episode_steps=120,
            nconmax=52,
            njmax=208,
            precision_mode=precision_mode,
            device=device,
            seed=seed,
            bank_seed=bank_seed,
        )
        self._grasp_local_t = torch.tensor(
            MUG_GRASP_LOCAL, dtype=torch.float32, device=self.device
        )
        self._handle_local_t = torch.tensor(
            HANDLE_ANCHOR_LOCAL, dtype=torch.float32, device=self.device
        )
        self._branch_in_t = torch.tensor(
            BRANCH_INNER_W, dtype=torch.float32, device=self.device
        )
        self._branch_dir_t = torch.tensor(
            BRANCH_DIR_W, dtype=torch.float32, device=self.device
        )
        self._hang_tgt_t = torch.tensor(
            HANG_TARGET_W, dtype=torch.float32, device=self.device
        )
        self._init_reset_bank()

    @property
    def obs_dim(self) -> int:
        return 59  # 56 + handle_to_hang_target (3) matching MugHangMDP!

    def _obs_from_components(
        self,
        rq: torch.Tensor,
        rdq: torch.Tensor,
        grasp_pos: torch.Tensor,
        ee_R: torch.Tensor,
        obj_pos: torch.Tensor,
        obj_R: torch.Tensor,
        obj_vel: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        base_obs = super()._obs_from_components(
            rq, rdq, grasp_pos, ee_R, obj_pos, obj_R, obj_vel, prev_action
        )
        handle_w = obj_pos + torch.einsum("bij,j->bi", obj_R, self._handle_local_t)
        return torch.cat((base_obs, self._hang_tgt_t.unsqueeze(0) - handle_w), dim=-1)

    def _generate_category_states(
        self, category: int, count: int, gen: torch.Generator
    ) -> torch.Tensor:
        dev = self.device
        st = torch.zeros((count, self.nq + self.nv), dtype=torch.float32, device=dev)
        st[:, : self.nq] = self._qpos0.unsqueeze(0)

        # Nominal mug yaw = -pi/2 puts +X_mug along -Y_w (aligned with branch!) and +Y_mug handle along +X_w!
        nom_yaw = -0.5 * math.pi

        if category == 0:
            ox = _rand_u((count,), 0.19, 0.25, gen, dev)
            oy = _rand_u((count,), -0.14, -0.08, gen, dev)
            oz = torch.full((count,), MUG_REST_Z, device=dev)
            yaw = nom_yaw + _rand_u((count,), -0.25, 0.25, gen, dev)
            st[:, self._obj_qadr : self._obj_qadr + 3] = torch.stack(
                (ox, oy, oz), dim=-1
            )
            st[:, self._obj_qadr + 3 : self._obj_qadr + 7] = yaw_to_quat_wxyz(yaw)
            st[:, self._arm_qadr] = self._home_arm_q.unsqueeze(0) + _rand_u(
                (count, 6), -0.05, 0.05, gen, dev
            )
            st[:, self._fin_qadr] = ARX5_FINGER_OPEN
            return st

        if category == 1:
            ox = _rand_u((count,), 0.19, 0.25, gen, dev)
            oy = _rand_u((count,), -0.14, -0.08, gen, dev)
            oz = torch.full((count,), MUG_REST_Z, device=dev)
            yaw = nom_yaw + _rand_u((count,), -0.20, 0.20, gen, dev)
        elif category == 2:
            ox = _rand_u((count,), 0.19, 0.24, gen, dev)
            oy = _rand_u((count,), -0.08, 0.02, gen, dev)
            oz = _rand_u((count,), 0.11, 0.17, gen, dev)
            yaw = nom_yaw + _rand_u((count,), -0.18, 0.18, gen, dev)
        else:
            # Cat 3: Handle physically threaded onto the tree branch, gripped on -Y rim!
            # At yaw=-pi/2, HANDLE_ANCHOR_LOCAL (0, 0.044, 0.008) maps to world (+0.044, 0, 0.008) from mug center!
            # So mug center = (BRANCH_X - 0.044, y_on_branch, BRANCH_Z - 0.008)
            yaw = nom_yaw + _rand_u((count,), -0.08, 0.08, gen, dev)
            ox = torch.full((count,), HANG_TARGET_W[0] - 0.044, device=dev) + _rand_u(
                (count,), -0.004, 0.004, gen, dev
            )
            oy = HANG_TARGET_W[1] + _rand_u((count,), -0.018, 0.018, gen, dev)
            oz = torch.full((count,), HANG_TARGET_W[2] - 0.008, device=dev) + _rand_u(
                (count,), -0.005, 0.005, gen, dev
            )

        obj_pos = torch.stack((ox, oy, oz), dim=-1)
        # Rotate grasp point MUG_GRASP_LOCAL = (0, -0.026, 0.024) by mug yaw
        c, s = torch.cos(yaw), torch.sin(yaw)
        gx = ox - MUG_GRASP_LOCAL[1] * s
        gy = oy + MUG_GRASP_LOCAL[1] * c
        gz = oz + MUG_GRASP_LOCAL[2]
        grasp_w = torch.stack((gx, gy, gz), dim=-1)
        # Gripper fingers close along Y_ee -> align Y_ee with Y_mug (normal to -Y rim wall) -> gripper yaw = mug yaw!
        st[:, self._arm_qadr] = self._arx_kin.solve_ik(grasp_w, topdown_grasp_rot(yaw))
        st[:, self._fin_qadr] = self.HELD_WIDTH
        st[:, self._obj_qadr : self._obj_qadr + 3] = obj_pos
        st[:, self._obj_qadr + 3 : self._obj_qadr + 7] = yaw_to_quat_wxyz(yaw)
        return self._settle_grasped_states(st, q_fin_close=0.002, settle_substeps=8)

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
        grasp_tgt = obj_pos + torch.einsum("bij,j->bi", obj_R, self._grasp_local_t)
        handle_w = obj_pos + torch.einsum("bij,j->bi", obj_R, self._handle_local_t)

        # Native MugHangMDP handle-on-branch geometry
        rel_in = handle_w - self._branch_in_t.unsqueeze(0)
        proj = (rel_in * self._branch_dir_t.unsqueeze(0)).sum(dim=-1)
        closest = self._branch_in_t.unsqueeze(0) + proj.clamp(
            0.0, BRANCH_LENGTH
        ).unsqueeze(-1) * self._branch_dir_t.unsqueeze(0)
        radial = torch.sqrt(((handle_w - closest) ** 2).sum(-1) + 1e-8)
        # Mug +X axis aligned with branch direction (-Y_w)
        align = (obj_R[:, :, 0] * self._branch_dir_t.unsqueeze(0)).sum(dim=-1)

        hung_soft = (
            torch.sigmoid((0.022 - radial) / 0.008)
            * torch.sigmoid((proj + 0.006) / 0.008)
            * torch.sigmoid((BRANCH_LENGTH + 0.006 - proj) / 0.008)
            * torch.sigmoid((align - 0.70) / 0.12)
            * torch.sigmoid((obj_pos[:, 2] - 0.095) / 0.015)
        )
        hung_hard = (
            (radial < 0.022)
            & (proj >= -0.006)
            & (proj <= BRANCH_LENGTH + 0.006)
            & (align >= 0.70)
            & (obj_pos[:, 2] > 0.095)
        )
        fin = rq[:, 6:8]
        released_hard = (fin > self.RELEASE_OPENING).all(dim=-1)
        speed_lin = torch.sqrt((obj_vel[:, :3] ** 2).sum(dim=-1) + 1e-8)
        candidate = hung_hard & released_hard & (speed_lin < 0.08)

        # Smooth differentiable MugHangMDP-aligned reward (open-approach + grasp + lift + carry + thread + release)
        fin_mean = fin.mean(dim=-1)
        d_reach = torch.sqrt(((grasp_pos - grasp_tgt) ** 2).sum(-1) + 1e-6)
        near_rim = torch.sigmoid((0.028 - d_reach) / 0.010)
        open_pre = torch.sigmoid((fin_mean - (self.HELD_WIDTH + 0.010)) / 0.006)
        closed_on = torch.sigmoid((self.HELD_WIDTH + 0.006 - fin_mean) / 0.005)
        held_soft = near_rim * closed_on

        r_reach = 0.8 * torch.maximum(
            (1.0 - torch.tanh(6.0 * d_reach))
            * (0.4 + 0.6 * torch.maximum(open_pre, held_soft)),
            hung_soft,
        )
        r_grasp = 0.8 * torch.maximum(held_soft, hung_soft)
        lift_prog = torch.sigmoid((obj_pos[:, 2] - (MUG_REST_Z + 0.060)) / 0.025)
        r_lift = 1.0 * torch.maximum(held_soft * lift_prog, hung_soft)

        d_hang = torch.sqrt(
            ((handle_w - self._hang_tgt_t.unsqueeze(0)) ** 2).sum(-1) + 1e-6
        )
        r_carry = 2.0 * torch.exp(-4.5 * d_hang)
        r_thread = (
            2.2 * torch.exp(-10.0 * d_hang) * align.clamp(0.0, 1.0) + 1.6 * hung_soft
        )

        open_frac = torch.sigmoid((fin - (self.HELD_WIDTH + 0.005)) / 0.004).mean(
            dim=-1
        )
        rel_f = torch.sigmoid((fin - self.RELEASE_OPENING) / 0.004)
        rel_soft = rel_f[:, 0] * rel_f[:, 1]
        cand_soft = hung_soft * rel_soft * torch.sigmoid((0.08 - speed_lin) / 0.04)
        r_release = 2.2 * hung_soft * open_frac + 2.8 * cand_soft

        r_cost = (
            -0.02 * (action**2).mean(dim=-1)
            - 0.03 * ((action - prev_action) ** 2).mean(dim=-1)
            - 0.003 * (rdq[:, :6] ** 2).mean(dim=-1)
        )
        reward = r_reach + r_grasp + r_lift + r_carry + r_thread + r_release + r_cost
        return (
            reward,
            candidate,
            {"handle_dist": d_hang.detach(), "hung": hung_hard.float().detach()},
        )


TASK_SPEC: dict[str, Any] = {
    "name": "mug_hang",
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
) -> MugHangEnv:
    return MugHangEnv(
        num_envs=num_envs,
        precision_mode=precision_mode,
        seed=seed,
        bank_seed=bank_seed,
    )
