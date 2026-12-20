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

"""Task 3: Square — exact port from emoPointer/supermimic_manipulation/tasks/square.

100% exact box geometry from ``tasks/square/props.py``:
- Free square nut: 5 boxes (4-wall hollow ring, inner hole 45.5 mm + protruding handle at +X=0.054)
- Fixed peg with base: 2 boxes (base 100x100x30 mm + vertical square peg 30x30x60 mm)
- All 5 OmniReset categories from ``tasks/square/settings.py`` (incl. Pregrasp!):
  0. NutRestingEEAnywhere
  1. NutRestingHandleGrasped
  2. NutAirborneHandleGrasped
  3. NutPartiallyInsertedHandleGrasped
  4. NutRestingEEPregrasp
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

# Exact boxes from supermimic_manipulation/tasks/square/props.py
NUT_BOXES = (
    ((-0.03325, 0.0, 0.0), (0.0105, 0.04375, 0.01)),
    ((0.0, 0.03325, 0.0), (0.03125, 0.0105, 0.01)),
    ((0.0, -0.03325, 0.0), (0.03125, 0.0105, 0.01)),
    ((0.03325, 0.0, 0.0), (0.0105, 0.04375, 0.01)),
    ((0.054, 0.0, 0.0), (0.02525, 0.015875, 0.01)),
)
NUT_GRASP_LOCAL = (0.064, 0.0, 0.004)
PEG_POS = (
    0.27,
    0.08,
    0.060,
)  # base bottom at z=0.0, top of base at z=0.030, peg top at z=0.090
NUT_SEATED_Z = PEG_POS[2] - 0.020  # 0.040 m (nut bottom on peg base top 0.030)
NUT_REST_Z = 0.0105
GOAL_POS = (PEG_POS[0], PEG_POS[1], NUT_SEATED_Z)


def build_square_xml() -> str:
    arm_body, arm_act = build_arx5_arm_xml(
        finger_pad_length=0.044,
        finger_pad_half_y=0.0055,
        finger_pad_half_z=0.009,
        finger_friction=1.8,
    )
    px, py, pz = PEG_POS
    nut_geoms = "\n".join(
        f'      <geom name="nut_col_{i}" type="box" pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" '
        f'size="{s[0]:.5f} {s[1]:.5f} {s[2]:.5f}" mass="{0.050 / 5:.5f}" '
        f'contype="2" conaffinity="13" condim="3" margin="0" gap="0" friction="1.3 1.3 0.005" solref="0.016 1.0" solimp="0.92 0.96 0.002 0.5 2"/>'
        for i, (p, s) in enumerate(NUT_BOXES)
    )
    return f"""<mujoco model="supermimic_square">
  <compiler angle="radian" autolimits="true"/>
  <default><geom margin="0" gap="0"/></default>
  <option timestep="0.005" integrator="implicitfast" solver="Newton" cone="pyramidal"
          iterations="50" tolerance="1e-10">
    <flag nativeccd="disable"/>
  </option>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 0" size="2 2 0.05" margin="0" gap="0"
          contype="1" conaffinity="14" condim="3" friction="0.7 0.7 0.005" solref="0.016 1.0"/>
    {arm_body}
    <!-- Exact 2-box peg + base from supermimic_manipulation/tasks/square/props.py -->
    <geom name="peg_base" type="box" pos="{px:.4f} {py:.4f} {pz - 0.045:.4f}" size="0.050 0.050 0.015"
          contype="4" conaffinity="10" condim="3" margin="0" gap="0" friction="0.8 0.8 0.005" solref="0.016 1.0"/>
    <geom name="peg_shaft" type="box" pos="{px:.4f} {py:.4f} {pz:.4f}" size="0.015 0.015 0.030"
          contype="4" conaffinity="10" condim="3" margin="0" gap="0" friction="0.4 0.4 0.005" solref="0.016 1.0"/>

    <body name="nut" pos="0.25 -0.07 {NUT_REST_Z:.4f}">
      <freejoint name="nut_free"/>
{nut_geoms}
    </body>
  </worldbody>
  <actuator>
    {arm_act}
  </actuator>
</mujoco>"""


class SquareEnv(ARX5RigidObjectEnv):
    TASK_NAME = "square"
    OBJ_BODY_NAME = "nut"
    OBJ_JOINT_NAME = "nut_free"
    GOAL_POS = GOAL_POS
    HELD_WIDTH = 0.0158
    RELEASE_OPENING = 0.025
    RESET_CATEGORIES = (
        "NutRestingEEAnywhere",
        "NutRestingHandleGrasped",
        "NutAirborneHandleGrasped",
        "NutPartiallyInsertedHandleGrasped",
        "NutRestingEEPregrasp",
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
            xml=build_square_xml(),
            num_envs=num_envs,
            max_episode_steps=120,
            nconmax=52,
            njmax=208,
            precision_mode=precision_mode,
            device=device,
            seed=seed,
            bank_seed=bank_seed,
        )
        self._peg_pos_t = torch.tensor(PEG_POS, dtype=torch.float32, device=self.device)
        self._handle_local_t = torch.tensor(
            NUT_GRASP_LOCAL, dtype=torch.float32, device=self.device
        )
        self._above_peg_t = torch.tensor(
            [PEG_POS[0], PEG_POS[1], PEG_POS[2] + 0.055],
            dtype=torch.float32,
            device=self.device,
        )
        self._init_reset_bank()

    def _generate_category_states(
        self, category: int, count: int, gen: torch.Generator
    ) -> torch.Tensor:
        dev = self.device
        st = torch.zeros((count, self.nq + self.nv), dtype=torch.float32, device=dev)
        st[:, : self.nq] = self._qpos0.unsqueeze(0)

        if category == 0:
            # Cat 0: Nut resting on table, arm at home
            ox = _rand_u((count,), 0.22, 0.28, gen, dev)
            oy = _rand_u((count,), -0.11, -0.05, gen, dev)
            oz = torch.full((count,), NUT_REST_Z, device=dev)
            yaw = _rand_u((count,), -0.35, 0.35, gen, dev)
            st[:, self._obj_qadr : self._obj_qadr + 3] = torch.stack(
                (ox, oy, oz), dim=-1
            )
            st[:, self._obj_qadr + 3 : self._obj_qadr + 7] = yaw_to_quat_wxyz(yaw)
            st[:, self._arm_qadr] = self._home_arm_q.unsqueeze(0) + _rand_u(
                (count, 6), -0.05, 0.05, gen, dev
            )
            st[:, self._fin_qadr] = ARX5_FINGER_OPEN
            return st

        if category == 4:
            # Cat 4: Pregrasp — open hand 1.5–5.0 cm directly above handle of resting nut!
            ox = _rand_u((count,), 0.22, 0.28, gen, dev)
            oy = _rand_u((count,), -0.11, -0.05, gen, dev)
            oz = torch.full((count,), NUT_REST_Z, device=dev)
            yaw = _rand_u((count,), -0.30, 0.30, gen, dev)
            obj_pos = torch.stack((ox, oy, oz), dim=-1)
            c, s = torch.cos(yaw), torch.sin(yaw)
            hx = ox + NUT_GRASP_LOCAL[0] * c
            hy = oy + NUT_GRASP_LOCAL[0] * s
            hz = oz + _rand_u((count,), 0.020, 0.055, gen, dev)
            grasp_tgt = torch.stack((hx, hy, hz), dim=-1)
            st[:, self._arm_qadr] = self._arx_kin.solve_ik(
                grasp_tgt, topdown_grasp_rot(yaw)
            )
            st[:, self._fin_qadr] = ARX5_FINGER_OPEN
            st[:, self._obj_qadr : self._obj_qadr + 3] = obj_pos
            st[:, self._obj_qadr + 3 : self._obj_qadr + 7] = yaw_to_quat_wxyz(yaw)
            return st

        if category == 1:
            ox = _rand_u((count,), 0.22, 0.28, gen, dev)
            oy = _rand_u((count,), -0.11, -0.05, gen, dev)
            oz = torch.full((count,), NUT_REST_Z, device=dev)
            yaw = _rand_u((count,), -0.30, 0.30, gen, dev)
        elif category == 2:
            ox = _rand_u((count,), 0.23, 0.29, gen, dev)
            oy = _rand_u((count,), -0.06, 0.04, gen, dev)
            oz = _rand_u((count,), 0.095, 0.145, gen, dev)
            yaw = _rand_u((count,), -0.25, 0.25, gen, dev)
        else:
            # Cat 3: Partially inserted / directly above or threaded on peg!
            half = count // 2
            ox = PEG_POS[0] + _rand_u((count,), -0.008, 0.008, gen, dev)
            oy = PEG_POS[1] + _rand_u((count,), -0.008, 0.008, gen, dev)
            oz = torch.cat(
                (
                    _rand_u(
                        (half,), PEG_POS[2] + 0.042, PEG_POS[2] + 0.070, gen, dev
                    ),  # above peg
                    _rand_u(
                        (count - half,),
                        NUT_SEATED_Z + 0.008,
                        PEG_POS[2] + 0.020,
                        gen,
                        dev,
                    ),  # threaded
                )
            )
            yaw = _rand_u((count,), -0.12, 0.12, gen, dev)

        obj_pos = torch.stack((ox, oy, oz), dim=-1)
        c, s = torch.cos(yaw), torch.sin(yaw)
        handle_w = torch.stack(
            (ox + NUT_GRASP_LOCAL[0] * c, oy + NUT_GRASP_LOCAL[0] * s, oz + 0.004),
            dim=-1,
        )
        st[:, self._arm_qadr] = self._arx_kin.solve_ik(handle_w, topdown_grasp_rot(yaw))
        st[:, self._fin_qadr] = self.HELD_WIDTH - 0.001
        st[:, self._obj_qadr : self._obj_qadr + 3] = obj_pos
        st[:, self._obj_qadr + 3 : self._obj_qadr + 7] = yaw_to_quat_wxyz(yaw)
        return self._settle_grasped_states(
            st, q_fin_close=self.HELD_WIDTH - 0.004, settle_substeps=8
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
        handle_w = obj_pos + torch.einsum("bij,j->bi", obj_R, self._handle_local_t)
        rel = obj_pos - self._peg_pos_t.unsqueeze(0)
        xy_err = torch.sqrt((rel[:, :2] ** 2).sum(-1) + 1e-8)
        r22 = obj_R[:, 2, 2].abs()
        tilt_ok = r22 > math.cos(math.radians(8.0))

        threaded_hard = (
            (xy_err < 0.011) & (rel[:, 2] < 0.032) & (rel[:, 2] > -0.028) & tilt_ok
        )
        seated_hard = threaded_hard & ((obj_pos[:, 2] - NUT_SEATED_Z).abs() < 0.007)

        fin = rq[:, 6:8]
        released_hard = (fin > self.RELEASE_OPENING).all(dim=-1)
        speed_lin = torch.sqrt((obj_vel[:, :3] ** 2).sum(dim=-1) + 1e-8)
        candidate = seated_hard & released_hard & (speed_lin < 0.06)

        # Smooth differentiable SquareMDP-aligned reward
        seated_soft = (
            torch.sigmoid((0.012 - xy_err) / 0.006)
            * torch.sigmoid((0.010 - (obj_pos[:, 2] - NUT_SEATED_Z).abs()) / 0.008)
            * torch.sigmoid((r22 - 0.97) / 0.03)
        )
        threaded_soft = torch.sigmoid((0.014 - xy_err) / 0.008) * torch.sigmoid(
            (0.035 - rel[:, 2]) / 0.012
        )

        fin_mean = fin.mean(dim=-1)
        d_handle = torch.sqrt(((grasp_pos - handle_w) ** 2).sum(-1) + 1e-6)
        near_h = torch.sigmoid((0.028 - d_handle) / 0.010)
        open_pre = torch.sigmoid((fin_mean - (self.HELD_WIDTH + 0.008)) / 0.006)
        closed_on = torch.sigmoid((self.HELD_WIDTH + 0.005 - fin_mean) / 0.005)
        held_soft = near_h * closed_on
        over_peg = torch.sigmoid((0.030 - xy_err) / 0.012)

        r_reach = 0.8 * torch.maximum(
            (1.0 - torch.tanh(5.0 * d_handle))
            * (0.4 + 0.6 * torch.maximum(open_pre, held_soft)),
            torch.maximum(threaded_soft, seated_soft),
        )
        r_grasp = 0.8 * torch.maximum(
            held_soft,
            torch.maximum(over_peg, torch.maximum(threaded_soft, seated_soft)),
        )
        lift_prog = torch.sigmoid((obj_pos[:, 2] - (NUT_REST_Z + 0.065)) / 0.025)
        r_lift = 1.0 * torch.maximum(
            held_soft * lift_prog,
            torch.maximum(over_peg, torch.maximum(threaded_soft, seated_soft)),
        )

        # Carry toward nearer of above-peg and seated pose (exact SquareMDP idea!)
        d_above = torch.sqrt(
            ((obj_pos - self._above_peg_t.unsqueeze(0)) ** 2).sum(-1) + 1e-6
        )
        d_seat = torch.sqrt(
            ((obj_pos - self._goal_pos_t.unsqueeze(0)) ** 2).sum(-1) + 1e-6
        )
        d_min = torch.minimum(d_above, d_seat)
        r_carry = (
            2.0 * torch.exp(-5.0 * d_min) + 2.2 * torch.exp(-12.0 * d_seat) * over_peg
        )
        r_align = 1.0 * torch.exp(-((xy_err / 0.025) ** 2)) * (r22**2)

        # Smooth release shaping once threaded/seated or in drop zone above peg
        open_frac = torch.sigmoid((fin - (self.HELD_WIDTH + 0.004)) / 0.004).mean(
            dim=-1
        )
        rel_f = torch.sigmoid((fin - self.RELEASE_OPENING) / 0.004)
        rel_soft = rel_f[:, 0] * rel_f[:, 1]
        in_drop = (
            torch.sigmoid((0.012 - xy_err) / 0.006)
            * torch.sigmoid((rel[:, 2] - 0.025) / 0.010)
            * torch.sigmoid((0.095 - rel[:, 2]) / 0.010)
        )
        release_gate = torch.maximum(threaded_soft, in_drop)
        cand_soft = seated_soft * rel_soft * torch.sigmoid((0.06 - speed_lin) / 0.03)
        r_release = 2.2 * release_gate * open_frac + 2.8 * cand_soft

        r_cost = (
            -0.02 * (action**2).mean(dim=-1)
            - 0.03 * ((action - prev_action) ** 2).mean(dim=-1)
            - 0.003 * (rdq[:, :6] ** 2).mean(dim=-1)
        )
        reward = r_reach + r_grasp + r_lift + r_carry + r_align + r_release + r_cost
        return (
            reward,
            candidate,
            {"nut_xy": xy_err.detach(), "seated": seated_hard.float().detach()},
        )


TASK_SPEC: dict[str, Any] = {
    "name": "square",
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
) -> SquareEnv:
    return SquareEnv(
        num_envs=num_envs,
        precision_mode=precision_mode,
        seed=seed,
        bank_seed=bank_seed,
    )
