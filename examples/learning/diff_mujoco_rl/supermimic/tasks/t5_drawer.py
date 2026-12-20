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

"""Task 5: Drawer — exact port from emoPointer/supermimic_manipulation/tasks/drawer.

100% exact housing & sliding drawer geometry from ``tasks/drawer/props.py``:
- Fixed housing (6 boxes) + passive sliding drawer (4 boxes, slide joint in [0, 0.14] m, starts at 0.13 m)
- Free coffee pod: cylinder (radius 0.022 m, half-height 0.023 m, mass 0.055 kg, matching ``held_width=0.024``)
- All 7 OmniReset categories from ``tasks/drawer/settings.py``:
  0. DrawerOpenedPodOnTable
  1. DrawerOpenedPodGraspedOnTable
  2. DrawerOpenedPodAirborneGrasped
  3. PodHeldAboveOpenDrawer
  4. PodReleasedInOpenDrawer
  5. DrawerHalfClosed
  6. DrawerOpenedPodPregrasp
- Exact 33-D World-Model state (+ slide_q, slide_dq) & 30-D delta matching ``docs/supermimic.md``!
"""

from __future__ import annotations

from typing import Any

import mujoco
import torch

from ..arx5_base import (
    ARX5_FINGER_OPEN,
    ARX5ManipulationEnv,
    build_arx5_arm_xml,
    quat_conj_wxyz,
    quat_mul_wxyz,
    quat_to_rotvec_wxyz,
    quat_to_six_wxyz,
    resolve_mj_id,
    rotvec_to_quat_wxyz,
    six_to_mat,
    six_to_quat_wxyz,
    topdown_grasp_rot,
    yaw_to_quat_wxyz,
)
from ._rigid_common import _rand_u

# Exact housing & drawer boxes from supermimic_manipulation/tasks/drawer/props.py
HOUSING_BOXES = (
    ((0.0, 0.0, -0.001), (0.100, 0.095, 0.002)),
    ((-0.099, 0.0, 0.0375), (0.002, 0.093, 0.0375)),
    ((0.0, 0.094, 0.0375), (0.100, 0.002, 0.0375)),
    ((0.0, -0.094, 0.0375), (0.100, 0.002, 0.0375)),
    ((0.0, 0.0, 0.074), (0.100, 0.093, 0.002)),
    ((0.0, 0.0, 0.001), (0.100, 0.093, 0.002)),
)
DRAWER_BOXES = (
    ((0.099, 0.0, 0.0375), (0.004, 0.093, 0.0355)),
    ((0.0, 0.092, 0.032), (0.098, 0.002, 0.030)),
    ((0.0, -0.092, 0.032), (0.098, 0.002, 0.030)),
    ((0.0, 0.0, 0.003), (0.098, 0.091, 0.002)),
)

# Housing rotated 180 deg around Z at (0.34, -0.07, 0.003) -> drawer opens along -X toward robot!
HOUSING_POS = (0.34, -0.07, 0.003)
SLIDE_OPEN = 0.13
SLIDE_HALF = 0.07
POD_RADIUS = 0.022
POD_HALF_H = 0.023
POD_REST_Z = POD_HALF_H + 0.001


def build_drawer_xml() -> str:
    arm_body, arm_act = build_arx5_arm_xml(finger_friction=1.8)
    hx, hy, hz = HOUSING_POS
    h_geoms = "\n".join(
        f'    <geom name="housing_col_{i}" type="box" pos="{hx - p[0]:.4f} {hy - p[1]:.4f} {hz + p[2]:.4f}" '
        f'size="{s[0]:.4f} {s[1]:.4f} {s[2]:.4f}" contype="4" conaffinity="10" condim="3" margin="0" gap="0" '
        f'friction="0.5 0.5 0.005" solref="0.016 1.0"/>'
        for i, (p, s) in enumerate(HOUSING_BOXES)
    )
    d_geoms = "\n".join(
        f'      <geom name="drawer_col_{i}" type="box" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" '
        f'size="{s[0]:.4f} {s[1]:.4f} {s[2]:.4f}" mass="0.05" contype="4" conaffinity="10" condim="3" margin="0" gap="0" '
        f'friction="0.7 0.7 0.005" solref="0.016 1.0"/>'
        for i, (p, s) in enumerate(DRAWER_BOXES)
    )
    return f"""<mujoco model="supermimic_drawer">
  <compiler angle="radian" autolimits="true"/>
  <default><geom margin="0" gap="0"/></default>
  <option timestep="0.005" integrator="implicitfast" solver="Newton" cone="pyramidal"
          iterations="50" tolerance="1e-10">
    <flag nativeccd="disable"/>
  </option>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 0" size="2 2 0.05" margin="0" gap="0"
          contype="1" conaffinity="10" condim="3" friction="0.7 0.7 0.005" solref="0.016 1.0"/>
    {arm_body}
    <!-- Static housing geoms rotated 180 deg around Z directly on worldbody (zero mocap!) -->
{h_geoms}
    <!-- Passive sliding drawer body rotated 180 deg around Z: slide +X_local moves drawer along -X_world -->
    <body name="drawer" pos="{hx:.4f} {hy:.4f} {hz:.4f}" quat="0 0 0 1">
      <joint name="slide" type="slide" axis="1 0 0" limited="true" range="0.0 0.14" damping="0.8" armature="0.02"/>
      <inertial pos="0 0 0.0375" mass="0.20" diaginertia="0.005 0.005 0.005"/>
{d_geoms}
    </body>

    <body name="pod" pos="0.20 0.11 {POD_REST_Z:.4f}">
      <freejoint name="pod_free"/>
      <geom name="pod_collision" type="box" size="{POD_RADIUS:.4f} {POD_RADIUS:.4f} {POD_HALF_H:.4f}" mass="0.055"
            contype="2" conaffinity="13" condim="3" margin="0" gap="0"
            friction="1.6 1.6 0.005" solref="0.016 1.0" solimp="0.92 0.96 0.002 0.5 2"/>
    </body>
  </worldbody>
  <actuator>
    {arm_act}
  </actuator>
</mujoco>"""


class DrawerEnv(ARX5ManipulationEnv):
    TASK_NAME = "drawer"
    HELD_WIDTH = 0.022
    RELEASE_OPENING = 0.032
    RESET_CATEGORIES = (
        "DrawerOpenedPodOnTable",
        "DrawerOpenedPodGraspedOnTable",
        "DrawerOpenedPodAirborneGrasped",
        "PodHeldAboveOpenDrawer",
        "PodReleasedInOpenDrawer",
        "DrawerHalfClosed",
        "DrawerOpenedPodPregrasp",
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
            xml=build_drawer_xml(),
            num_envs=num_envs,
            max_episode_steps=160,
            nconmax=52,
            njmax=208,
            precision_mode=precision_mode,
            device=device,
            seed=seed,
            bank_seed=bank_seed,
        )
        m = self.mj_model
        self._pod_bid = resolve_mj_id(m, mujoco.mjtObj.mjOBJ_BODY, int(m.nbody), "pod")
        self._pod_jid = resolve_mj_id(
            m, mujoco.mjtObj.mjOBJ_JOINT, int(m.njnt), "pod_free"
        )
        self._pod_qadr = int(m.jnt_qposadr[self._pod_jid])
        self._pod_dadr = int(m.jnt_dofadr[self._pod_jid])

        self._slide_jid = resolve_mj_id(
            m, mujoco.mjtObj.mjOBJ_JOINT, int(m.njnt), "slide"
        )
        self._slide_qadr = int(m.jnt_qposadr[self._slide_jid])
        self._slide_dadr = int(m.jnt_dofadr[self._slide_jid])

        self._housing_pos_t = torch.tensor(
            HOUSING_POS, dtype=torch.float32, device=self.device
        )
        self._init_reset_bank()

    @property
    def wm_state_dim(self) -> int:
        return 33  # 31 + slide_q(1) + slide_dq(1)

    @property
    def wm_delta_dim(self) -> int:
        return 30  # 28 + d_slide_q(1) + d_slide_dq(1)

    @property
    def obs_dim(self) -> int:
        return 61  # 56 + slide_q, slide_dq + panel_to_grasp(3)

    def extract_wm_state(self, phys_state: torch.Tensor) -> torch.Tensor:
        qpos = phys_state[:, : self.nq]
        qvel = phys_state[:, self.nq :]
        rq = qpos[:, :8]
        rdq = qvel[:, :8]
        pq = qpos[:, self._pod_qadr : self._pod_qadr + 7]
        pv = qvel[:, self._pod_dadr : self._pod_dadr + 6]
        sq = qpos[:, self._slide_qadr : self._slide_qadr + 1]
        sdq = qvel[:, self._slide_dadr : self._slide_dadr + 1]
        return torch.cat(
            (rq, rdq, pq[:, :3], quat_to_six_wxyz(pq[:, 3:7]), pv, sq, sdq), dim=-1
        )

    def wm_targets(self, s: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        dq_r = s1[:, 0:16] - s[:, 0:16]
        dp_o = s1[:, 16:19] - s[:, 16:19]
        q0 = six_to_quat_wxyz(s[:, 19:25])
        q1 = six_to_quat_wxyz(s1[:, 19:25])
        drv = quat_to_rotvec_wxyz(quat_mul_wxyz(q1, quat_conj_wxyz(q0)))
        dv_o = s1[:, 25:31] - s[:, 25:31]
        ds = s1[:, 31:33] - s[:, 31:33]
        return torch.cat((dq_r, dp_o, drv, dv_o, ds), dim=-1)

    def wm_integrate(self, s: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        r_next = s[:, 0:16] + delta[:, 0:16]
        p_next = s[:, 16:19] + delta[:, 16:19]
        q_cur = six_to_quat_wxyz(s[:, 19:25])
        q_next = quat_mul_wxyz(rotvec_to_quat_wxyz(delta[:, 19:22]), q_cur)
        rot6_next = quat_to_six_wxyz(q_next)
        v_next = s[:, 25:31] + delta[:, 22:28]
        s_next = torch.cat(
            (
                (s[:, 31:32] + delta[:, 28:29]).clamp(0.0, 0.14),
                s[:, 32:33] + delta[:, 29:30],
            ),
            dim=-1,
        )
        return torch.cat((r_next, p_next, rot6_next, v_next, s_next), dim=-1)

    def _drawer_center_and_panel(
        self, slide_q: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """World-frame drawer interior center & front push panel point (housing yaw=180 deg)."""
        hx, hy, hz = HOUSING_POS
        # Housing rotated 180 deg: x_w = hx - x_local
        dc = torch.stack(
            (
                hx - slide_q,
                torch.full_like(slide_q, hy),
                torch.full_like(slide_q, hz + 0.032),
            ),
            dim=-1,
        )
        # Front panel outer face sits at x_local = slide + 0.10 -> x_w = hx - slide - 0.115
        panel = torch.stack(
            (
                hx - slide_q - 0.115,
                torch.full_like(slide_q, hy),
                torch.full_like(slide_q, hz + 0.042),
            ),
            dim=-1,
        )
        return dc, panel

    def _obs_from_components(
        self,
        rq: torch.Tensor,
        rdq: torch.Tensor,
        grasp_pos: torch.Tensor,
        ee_R: torch.Tensor,
        pod_pos: torch.Tensor,
        pod_R: torch.Tensor,
        pod_vel: torch.Tensor,
        slide_q: torch.Tensor,
        slide_dq: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        ee_rot6 = torch.cat((ee_R[:, :, 0], ee_R[:, :, 1]), dim=-1)
        pod_rot6 = torch.cat((pod_R[:, :, 0], pod_R[:, :, 1]), dim=-1)
        dc, panel = self._drawer_center_and_panel(slide_q)
        return torch.cat(
            (
                rq,  # 8
                0.1 * rdq,  # 8
                grasp_pos,  # 3
                ee_rot6,  # 6
                pod_pos,  # 3
                pod_rot6,  # 6
                0.2 * pod_vel,  # 6
                pod_pos - grasp_pos,  # 3
                dc - pod_pos,  # 3
                dc - grasp_pos,  # 3
                prev_action,  # 7
                slide_q.unsqueeze(-1),  # 1
                0.2 * slide_dq.unsqueeze(-1),  # 1
                panel - grasp_pos,  # 3
            ),
            dim=-1,
        )

    def _compute_obs(
        self,
        phys_state: torch.Tensor,
        xpos: torch.Tensor,
        xmat: torch.Tensor,
        con_out: torch.Tensor,
    ) -> torch.Tensor:
        del con_out
        qpos = phys_state[:, : self.nq]
        qvel = phys_state[:, self.nq :]
        rq = qpos[:, :8]
        rdq = qvel[:, :8]
        grasp_pos, ee_R = self._grasp_pos_and_rot(xpos, xmat)
        pod_pos = qpos[:, self._pod_qadr : self._pod_qadr + 3]
        pod_R = xmat[:, self._pod_bid]
        pod_vel = qvel[:, self._pod_dadr : self._pod_dadr + 6]
        sq = qpos[:, self._slide_qadr]
        sdq = qvel[:, self._slide_dadr]
        return self._obs_from_components(
            rq,
            rdq,
            grasp_pos,
            ee_R,
            pod_pos,
            pod_R,
            pod_vel,
            sq,
            sdq,
            self._prev_action,
        )

    def _generate_category_states(
        self, category: int, count: int, gen: torch.Generator
    ) -> torch.Tensor:
        dev = self.device
        st = torch.zeros((count, self.nq + self.nv), dtype=torch.float32, device=dev)
        st[:, : self.nq] = self._qpos0.unsqueeze(0)
        hx, hy, hz = HOUSING_POS
        zero_yaw = torch.zeros(count, device=dev)

        if category == 0:
            # Cat 0: Drawer open (0.13), pod on table, arm free
            st[:, self._slide_qadr] = SLIDE_OPEN
            px = _rand_u((count,), 0.16, 0.24, gen, dev)
            py = _rand_u((count,), 0.08, 0.15, gen, dev)
            pz = torch.full((count,), POD_REST_Z, device=dev)
            st[:, self._pod_qadr : self._pod_qadr + 3] = torch.stack(
                (px, py, pz), dim=-1
            )
            st[:, self._pod_qadr + 3 : self._pod_qadr + 7] = yaw_to_quat_wxyz(zero_yaw)
            st[:, self._arm_qadr] = self._home_arm_q.unsqueeze(0) + _rand_u(
                (count, 6), -0.05, 0.05, gen, dev
            )
            st[:, self._fin_qadr] = ARX5_FINGER_OPEN
            return st

        if category == 6:
            # Cat 6: Pregrasp — open hand 2–5 cm directly above resting pod
            st[:, self._slide_qadr] = SLIDE_OPEN
            px = _rand_u((count,), 0.16, 0.24, gen, dev)
            py = _rand_u((count,), 0.08, 0.15, gen, dev)
            pz = torch.full((count,), POD_REST_Z, device=dev)
            pod_pos = torch.stack((px, py, pz), dim=-1)
            grasp_tgt = torch.stack(
                (px, py, pz + _rand_u((count,), 0.022, 0.052, gen, dev)), dim=-1
            )
            st[:, self._arm_qadr] = self._arx_kin.solve_ik(
                grasp_tgt, topdown_grasp_rot(zero_yaw)
            )
            st[:, self._fin_qadr] = ARX5_FINGER_OPEN
            st[:, self._pod_qadr : self._pod_qadr + 3] = pod_pos
            st[:, self._pod_qadr + 3 : self._pod_qadr + 7] = yaw_to_quat_wxyz(zero_yaw)
            return st

        if category in (4, 5):
            # Cat 4: Pod released inside open drawer; Cat 5: Drawer half-closed (0.07), hand positioned to push!
            slide_val = SLIDE_OPEN if category == 4 else SLIDE_HALF
            st[:, self._slide_qadr] = slide_val
            px = (hx - slide_val) + _rand_u((count,), -0.025, 0.025, gen, dev)
            py = hy + _rand_u((count,), -0.025, 0.025, gen, dev)
            pz = torch.full((count,), hz + 0.007 + POD_HALF_H, device=dev)
            st[:, self._pod_qadr : self._pod_qadr + 3] = torch.stack(
                (px, py, pz), dim=-1
            )
            st[:, self._pod_qadr + 3 : self._pod_qadr + 7] = yaw_to_quat_wxyz(zero_yaw)
            # Hand poised cleanly in front of drawer panel ready to push closed!
            gx = torch.full((count,), hx - slide_val - 0.125, device=dev) + _rand_u(
                (count,), -0.015, 0.005, gen, dev
            )
            gy = torch.full((count,), hy, device=dev) + _rand_u(
                (count,), -0.025, 0.025, gen, dev
            )
            gz = (
                _rand_u((count,), 0.045, 0.085, gen, dev)
                if category == 4
                else _rand_u((count,), 0.035, 0.060, gen, dev)
            )
            st[:, self._arm_qadr] = self._arx_kin.solve_ik(
                torch.stack((gx, gy, gz), dim=-1), topdown_grasp_rot(zero_yaw)
            )
            st[:, self._fin_qadr] = ARX5_FINGER_OPEN if category == 4 else 0.008
            return st

        # Grasped categories (1, 2, 3)
        st[:, self._slide_qadr] = SLIDE_OPEN
        if category == 1:
            px = _rand_u((count,), 0.16, 0.24, gen, dev)
            py = _rand_u((count,), 0.08, 0.15, gen, dev)
            pz = torch.full((count,), POD_REST_Z, device=dev)
        elif category == 2:
            px = _rand_u((count,), 0.17, 0.25, gen, dev)
            py = _rand_u((count,), 0.00, 0.10, gen, dev)
            pz = _rand_u((count,), 0.085, 0.145, gen, dev)
        else:
            # Cat 3: Pod held directly above open drawer opening!
            px = (hx - SLIDE_OPEN) + _rand_u((count,), -0.030, 0.030, gen, dev)
            py = hy + _rand_u((count,), -0.030, 0.030, gen, dev)
            pz = _rand_u((count,), 0.090, 0.135, gen, dev)

        pod_pos = torch.stack((px, py, pz), dim=-1)
        st[:, self._arm_qadr] = self._arx_kin.solve_ik(
            pod_pos, topdown_grasp_rot(zero_yaw)
        )
        st[:, self._fin_qadr] = self.HELD_WIDTH - 0.001
        st[:, self._pod_qadr : self._pod_qadr + 3] = pod_pos
        st[:, self._pod_qadr + 3 : self._pod_qadr + 7] = yaw_to_quat_wxyz(zero_yaw)
        return self._settle_grasped_states(
            st, q_fin_close=self.HELD_WIDTH - 0.005, settle_substeps=8
        )

    def _eval_reward_from_state(
        self,
        rq: torch.Tensor,
        rdq: torch.Tensor,
        grasp_pos: torch.Tensor,
        pod_pos: torch.Tensor,
        slide_q: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        dc, panel = self._drawer_center_and_panel(slide_q)
        hx, hy, _ = HOUSING_POS
        # Pod inside drawer (housing yaw=180 deg -> local_x = hx - pod_x)
        dx_drawer = (hx - pod_pos[:, 0]) - slide_q
        dy_drawer = pod_pos[:, 1] - hy
        in_xy = (dx_drawer.abs() < 0.080) & (dy_drawer.abs() < 0.080)
        inside_hard = in_xy & (pod_pos[:, 2] < 0.068)
        inside_soft = (
            torch.sigmoid((0.080 - dx_drawer.abs()) / 0.015)
            * torch.sigmoid((0.080 - dy_drawer.abs()) / 0.015)
            * torch.sigmoid((0.068 - pod_pos[:, 2]) / 0.012)
        )

        fin = rq[:, 6:8]
        released_hard = (fin > self.RELEASE_OPENING).all(dim=-1)
        pod_done_soft = inside_soft * torch.sigmoid(
            (fin.min(dim=-1).values - 0.028) / 0.006
        )
        closed_hard = slide_q < 0.035
        candidate = inside_hard & closed_hard & (grasp_pos[:, 0] < hx - slide_q - 0.08)

        # Stage-monotonic smooth differentiable DrawerMDP reward with open-approach, grasp & wall-clearance lift
        fin_mean = fin.mean(dim=-1)
        d_pod_grasp = torch.sqrt(((grasp_pos - pod_pos) ** 2).sum(-1) + 1e-6)
        near_pod = torch.sigmoid((0.030 - d_pod_grasp) / 0.010)
        open_pre = torch.sigmoid((fin_mean - (self.HELD_WIDTH + 0.008)) / 0.006)
        closed_on = torch.sigmoid((self.HELD_WIDTH + 0.006 - fin_mean) / 0.005)
        held_soft = near_pod * closed_on
        over_drawer = torch.sigmoid((0.065 - dx_drawer.abs()) / 0.020) * torch.sigmoid(
            (0.065 - dy_drawer.abs()) / 0.020
        )

        dc_above = torch.stack((dc[:, 0], dc[:, 1], dc[:, 2] + 0.090), dim=-1)
        d_pod_above = torch.sqrt(((pod_pos - dc_above) ** 2).sum(-1) + 1e-6)
        d_pod_drawer = torch.sqrt(((pod_pos - dc) ** 2).sum(-1) + 1e-6)
        d_pod_carry = torch.minimum(d_pod_above, d_pod_drawer)

        lift_prog = torch.sigmoid((pod_pos[:, 2] - (POD_REST_Z + 0.060)) / 0.022)
        r_stage_a = (
            0.8
            * torch.maximum(
                (1.0 - torch.tanh(4.5 * d_pod_grasp))
                * (0.4 + 0.6 * torch.maximum(open_pre, held_soft)),
                inside_soft,
            )
            + 0.8 * torch.maximum(held_soft, torch.maximum(over_drawer, inside_soft))
            + 1.0
            * torch.maximum(
                held_soft * lift_prog, torch.maximum(over_drawer, inside_soft)
            )
            + 2.0 * torch.exp(-5.0 * d_pod_carry)
            + 1.8 * torch.exp(-6.5 * d_pod_drawer) * (0.3 + 0.7 * over_drawer)
            + 1.6 * inside_soft
        )
        closed_soft = torch.sigmoid((0.035 - slide_q) / 0.012)
        open_frac = torch.sigmoid((fin - (self.HELD_WIDTH + 0.004)) / 0.004).mean(
            dim=-1
        )
        r_release = 1.6 * inside_soft * torch.maximum(open_frac, closed_soft)

        d_panel = torch.sqrt(((grasp_pos - panel) ** 2).sum(-1) + 1e-6)
        close_prog = 1.0 - (slide_q / SLIDE_OPEN).clamp(0.0, 1.0)
        r_stage_b = inside_soft * (
            1.6 * torch.maximum(1.0 - torch.tanh(5.0 * d_panel), closed_soft)
            + 3.6 * close_prog
            + 2.2 * closed_soft
        )
        clear_soft = torch.sigmoid((hx - slide_q - 0.08 - grasp_pos[:, 0]) / 0.015)
        r_bonus = 2.8 * inside_soft * closed_soft * clear_soft
        r_cost = (
            -0.02 * (action**2).mean(dim=-1)
            - 0.03 * ((action - prev_action) ** 2).mean(dim=-1)
            - 0.003 * (rdq[:, :6] ** 2).mean(dim=-1)
        )
        reward = r_stage_a + r_release + r_stage_b + r_bonus + r_cost
        return (
            reward,
            candidate,
            {
                "slide_q": slide_q.detach(),
                "pod_inside": inside_hard.float().detach(),
                "closed": closed_hard.float().detach(),
            },
        )

    def _compute_reward_and_done(
        self,
        prev_state: torch.Tensor,
        next_state: torch.Tensor,
        xpos: torch.Tensor,
        xmat: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        con_out: torch.Tensor,
        step_count: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        del prev_state, con_out, step_count
        qpos = next_state[:, : self.nq]
        qvel = next_state[:, self.nq :]
        rq = qpos[:, :8]
        rdq = qvel[:, :8]
        grasp_pos, _ = self._grasp_pos_and_rot(xpos, xmat)
        pod_pos = qpos[:, self._pod_qadr : self._pod_qadr + 3]
        sq = qpos[:, self._slide_qadr]

        reward, candidate, extra = self._eval_reward_from_state(
            rq, rdq, grasp_pos, pod_pos, sq, action, prev_action
        )
        self._hold_count = torch.where(
            candidate.detach(),
            self._hold_count + 1.0,
            torch.zeros_like(self._hold_count),
        )
        success = (self._hold_count >= float(self.required_hold_steps)).detach()
        terminated = (pod_pos[:, 2] < -0.15) | (pod_pos[:, :2].norm(dim=-1) > 0.90)
        truncated = torch.zeros_like(terminated)
        return (
            reward,
            terminated,
            truncated,
            {"success": success, "candidate": candidate.float().detach(), **extra},
        )

    def wm_obs_and_reward(
        self,
        s: torch.Tensor,
        a: torch.Tensor,
        prev_a: torch.Tensor,
        s1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del s
        rq = s1[:, 0:8]
        rdq = s1[:, 8:16]
        pod_pos = s1[:, 16:19]
        pod_R = six_to_mat(s1[:, 19:25])
        pod_vel = s1[:, 25:31]
        sq = s1[:, 31]
        sdq = s1[:, 32]
        grasp_pos, ee_R, _ = self._arx_kin.fk_and_jacobian(rq[:, :6])
        obs = self._obs_from_components(
            rq, rdq, grasp_pos, ee_R, pod_pos, pod_R, pod_vel, sq, sdq, a
        )
        reward, _, _ = self._eval_reward_from_state(
            rq, rdq, grasp_pos, pod_pos, sq, a, prev_a
        )
        done = ((pod_pos[:, 2] < -0.15) | (pod_pos[:, :2].norm(dim=-1) > 0.90)).float()
        return obs, reward, done


TASK_SPEC: dict[str, Any] = {
    "name": "drawer",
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
) -> DrawerEnv:
    return DrawerEnv(
        num_envs=num_envs,
        precision_mode=precision_mode,
        seed=seed,
        bank_seed=bank_seed,
    )
