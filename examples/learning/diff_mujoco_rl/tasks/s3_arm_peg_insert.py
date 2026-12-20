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

"""Task S3: 6-DOF Arm Square Peg-in-Hole Precision Insertion.

Aligned with ``emoPointer/supermimic_manipulation`` (``Square`` peg/nut insertion
with OmniReset) and ``EmbodiChain/blind_assembly`` (tight-clearance contact-rich
compliant insertion): a 6-DOF compliant Cartesian + orientation impedance wrist
(3 slide + 3 hinge nested single-joint bodies, zero kinematic singularities)
inserts a 40 x 40 x 84 mm square peg into a static 48 x 48 x 60 mm square socket
(4.0 mm total clearance per axis) using 100% native ``box-box`` and ``plane-box``
primitives backed by ``PureMuJoCoForestGPUAdjoint``.
"""

from __future__ import annotations

from typing import Any

import mujoco
import torch
import torch.nn.functional as F

from ..core.base_env import DiffMuJoCoBaseEnv

# Socket & peg geometric constants (meters)
HOLE_HALF_WIDTH: float = 0.024
HOLE_BOTTOM_Z: float = 0.005
HOLE_RIM_Z: float = 0.065
PEG_HALF_XY: float = 0.020
PEG_HALF_Z: float = 0.042

# Joint / actuator soft-clamp bounds (strictly inside MJCF ctrlrange so gradients
# stay smooth and MuJoCo hard actuator clamps never trigger during normal control)
XY_BOUNDS: tuple[float, float] = (-0.085, 0.085)
Z_BOUNDS: tuple[float, float] = (0.040, 0.205)
RP_BOUNDS: tuple[float, float] = (-0.55, 0.55)
YAW_BOUNDS: tuple[float, float] = (-0.90, 0.90)

# Incremental target scales per control step
DELTA_XY: float = 0.02
DELTA_Z: float = 0.02
DELTA_RPY: float = 0.15


ARM_PEG_INSERT_XML = """
<mujoco model="arm_peg_insert_6dof">
  <compiler angle="radian" autolimits="true"/>
  <default>
    <geom margin="0" gap="0" condim="3" friction="0.15 0.15 0.005"
          solref="0.018 1.0" solimp="0.9 0.9 0.002 0.5 2"/>
  </default>
  <option timestep="0.005" integrator="implicitfast" solver="Newton" cone="pyramidal"
          iterations="60" tolerance="1e-10">
    <flag nativeccd="disable"/>
  </option>

  <worldbody>
    <!-- Static floor plane at z = 0.0 -->
    <geom name="floor" type="plane" pos="0 0 0" size="2 2 0.05"
          friction="0.15 0.15 0.005" solref="0.018 1.0" solimp="0.9 0.9 0.002 0.5 2"/>

    <!-- Static square socket: inner opening [-0.024, +0.024]^2, floor z=0.005, rim z=0.065.
         Bottom plate extends below z=0 (40 mm thick, top face strictly at z=0.005)
         to prevent thin-box midplane crossing under downward load. -->
    <geom name="socket_bottom" type="box" pos="0 0 -0.015" size="0.064 0.064 0.020"
          friction="0.15 0.15 0.005" solref="0.018 1.0" solimp="0.9 0.9 0.002 0.5 2"/>
    <geom name="socket_wall_px" type="box" pos="0.044 0 0.035" size="0.020 0.044 0.030"
          friction="0.15 0.15 0.005" solref="0.018 1.0" solimp="0.9 0.9 0.002 0.5 2"/>
    <geom name="socket_wall_nx" type="box" pos="-0.044 0 0.035" size="0.020 0.044 0.030"
          friction="0.15 0.15 0.005" solref="0.018 1.0" solimp="0.9 0.9 0.002 0.5 2"/>
    <geom name="socket_wall_py" type="box" pos="0 0.044 0.035" size="0.044 0.020 0.030"
          friction="0.15 0.15 0.005" solref="0.018 1.0" solimp="0.9 0.9 0.002 0.5 2"/>
    <geom name="socket_wall_ny" type="box" pos="0 -0.044 0.035" size="0.044 0.020 0.030"
          friction="0.15 0.15 0.005" solref="0.018 1.0" solimp="0.9 0.9 0.002 0.5 2"/>

    <!-- 6-DOF compliant peg-holding end-effector (3 slide + 3 hinge nested single-joint bodies) -->
    <body name="ee_x" pos="0 0 0">
      <joint name="slide_x" type="slide" axis="1 0 0" limited="true" range="-0.10 0.10"
             damping="0.8" armature="0.02" solreflimit="0.018 1.0" solimplimit="0.9 0.9 0.002 0.5 2"/>
      <inertial pos="0 0 0" mass="0.05" diaginertia="0.0005 0.0005 0.0005"/>
      <body name="ee_y" pos="0 0 0">
        <joint name="slide_y" type="slide" axis="0 1 0" limited="true" range="-0.10 0.10"
               damping="0.8" armature="0.02" solreflimit="0.018 1.0" solimplimit="0.9 0.9 0.002 0.5 2"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="0.0005 0.0005 0.0005"/>
        <body name="ee_z" pos="0 0 0">
          <joint name="slide_z" type="slide" axis="0 0 1" limited="true" range="0.035 0.210"
                 damping="0.8" armature="0.02" solreflimit="0.018 1.0" solimplimit="0.9 0.9 0.002 0.5 2"/>
          <inertial pos="0 0 0" mass="0.05" diaginertia="0.0005 0.0005 0.0005"/>
          <body name="ee_yaw" pos="0 0 0">
            <joint name="hinge_yaw" type="hinge" axis="0 0 1" limited="true" range="-1.0 1.0"
                   damping="0.15" armature="0.004" solreflimit="0.018 1.0" solimplimit="0.9 0.9 0.002 0.5 2"/>
            <inertial pos="0 0 0" mass="0.03" diaginertia="0.0005 0.0005 0.0005"/>
            <body name="ee_pitch" pos="0 0 0">
              <joint name="hinge_pitch" type="hinge" axis="0 1 0" limited="true" range="-0.60 0.60"
                     damping="0.15" armature="0.004" solreflimit="0.018 1.0" solimplimit="0.9 0.9 0.002 0.5 2"/>
              <inertial pos="0 0 0" mass="0.03" diaginertia="0.0005 0.0005 0.0005"/>
              <body name="ee_peg" pos="0 0 0">
                <joint name="hinge_roll" type="hinge" axis="1 0 0" limited="true" range="-0.60 0.60"
                       damping="0.15" armature="0.004" solreflimit="0.018 1.0" solimplimit="0.9 0.9 0.002 0.5 2"/>
                <geom name="peg_geom" type="box" pos="0 0 0" size="0.020 0.020 0.042" mass="0.25"
                      friction="0.15 0.15 0.005" solref="0.018 1.0" solimp="0.9 0.9 0.002 0.5 2"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="act_x" joint="slide_x" kp="180" kv="14" ctrlrange="-0.10 0.10" forcerange="-30 30"/>
    <position name="act_y" joint="slide_y" kp="180" kv="14" ctrlrange="-0.10 0.10" forcerange="-30 30"/>
    <position name="act_z" joint="slide_z" kp="180" kv="14" ctrlrange="0.035 0.210" forcerange="-30 30"/>
    <position name="act_roll" joint="hinge_roll" kp="25" kv="2.5" ctrlrange="-0.60 0.60" forcerange="-6 6"/>
    <position name="act_pitch" joint="hinge_pitch" kp="25" kv="2.5" ctrlrange="-0.60 0.60" forcerange="-6 6"/>
    <position name="act_yaw" joint="hinge_yaw" kp="25" kv="2.5" ctrlrange="-1.0 1.0" forcerange="-6 6"/>
  </actuator>
</mujoco>
"""


def _resolve_mj_id(
    mj_model: mujoco.MjModel, obj_type: mujoco.mjtObj, count: int, name: str
) -> int:
    """Resolve a MuJoCo object id by exact name or Newton path-prefixed suffix."""
    exact = int(mujoco.mj_name2id(mj_model, obj_type, name))
    if exact >= 0:
        return exact
    matches: list[int] = []
    for idx in range(count):
        full = mujoco.mj_id2name(mj_model, obj_type, idx) or ""
        if (
            full == name
            or full.endswith(f"_{name}")
            or full.endswith(f"/{name}")
            or f"/{name}_" in full
        ):
            matches.append(idx)
    if len(matches) != 1:
        names = [mujoco.mj_id2name(mj_model, obj_type, i) for i in range(count)]
        raise KeyError(
            f"Expected unique match for {obj_type} {name!r}, found {matches} in {names}"
        )
    return matches[0]


def _resolve_actuator_for_joint(mj_model: mujoco.MjModel, jnt_id: int) -> int:
    """Resolve actuator index driving ``jnt_id`` via ``actuator_trnid``."""
    matches = [
        a
        for a in range(int(mj_model.nu))
        if int(mj_model.actuator_trnid[a, 0]) == jnt_id
    ]
    if len(matches) != 1:
        raise KeyError(f"Expected unique actuator for joint {jnt_id}, found {matches}")
    return matches[0]


class ArmPegInsertEnv(DiffMuJoCoBaseEnv):
    """6-DOF Arm Square Peg-in-Hole Precision Insertion (4 mm tight clearance)."""

    def __init__(
        self,
        num_envs: int = 128,
        *,
        precision_mode: str = "fp32_refined",
        device: str | torch.device = "cuda:0",
        seed: int = 0,
    ) -> None:
        self._obs_action_override: torch.Tensor | None = None
        super().__init__(
            xml=ARM_PEG_INSERT_XML,
            num_envs=num_envs,
            dt=0.005,
            control_substeps=2,
            max_episode_steps=100,
            nconmax=24,
            njmax=96,
            precision_mode=precision_mode,
            device=device,
            solver_iterations=60,
            seed=seed,
        )

        # Dynamically resolve all joint, DOF, actuator, and body indices from mj_model.
        m = self.mj_model
        joint_names = (
            "slide_x",
            "slide_y",
            "slide_z",
            "hinge_roll",
            "hinge_pitch",
            "hinge_yaw",
        )
        jids = [
            _resolve_mj_id(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.njnt), nm)
            for nm in joint_names
        ]
        (
            self._jnt_x,
            self._jnt_y,
            self._jnt_z,
            self._jnt_r,
            self._jnt_p,
            self._jnt_yw,
        ) = jids

        qadrs = [int(m.jnt_qposadr[j]) for j in jids]
        dadrs = [int(m.jnt_dofadr[j]) for j in jids]
        act_ids = [_resolve_actuator_for_joint(m, j) for j in jids]

        self._qx, self._qy, self._qz, self._qr, self._qp, self._qyw = qadrs
        self._dx, self._dy, self._dz, self._dr, self._dp, self._dyw = dadrs
        (
            self._act_x,
            self._act_y,
            self._act_z,
            self._act_r,
            self._act_p,
            self._act_yw,
        ) = act_ids

        self._qadr_vec = torch.tensor(qadrs, dtype=torch.long, device=self.device)
        self._dadr_vec = torch.tensor(dadrs, dtype=torch.long, device=self.device)
        self._peg_bid = _resolve_mj_id(
            m, mujoco.mjtObj.mjOBJ_BODY, int(m.nbody), "ee_peg"
        )

        # Compute exact gravity compensation offset along slide_z so a=0 holds a
        # compliant hover (standard gravity-compensated 6-DOF impedance wrist).
        z_bid = int(m.jnt_bodyid[self._jnt_z])
        z_subtree_mass = 0.0
        for b in range(1, int(m.nbody)):
            cur = b
            while cur > 0:
                if cur == z_bid:
                    z_subtree_mass += float(m.body_mass[b])
                    break
                cur = int(m.body_parentid[cur])
        kp_z = float(m.actuator_gainprm[self._act_z, 0])
        g_z = abs(float(m.opt.gravity[2]))
        self._z_grav_comp: float = (z_subtree_mass * g_z / kp_z) if kp_z > 0.0 else 0.0

        self._hole_bottom = torch.tensor(
            [0.0, 0.0, HOLE_BOTTOM_Z], dtype=torch.float32, device=self.device
        )
        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(int(seed))

    @property
    def obs_dim(self) -> int:
        # peg_pos (3) + tip_rel (3) + R_col0 (3) + R_col2 (3) + qvel (6)
        # + fn_tot/20 (1) + f_net/20 (3) + prev_action (6) = 28
        return 28

    @property
    def action_dim(self) -> int:
        return 6

    @staticmethod
    def _soft_clamp(
        x: torch.Tensor, lo: float, hi: float, beta: float = 50.0
    ) -> torch.Tensor:
        """C-infinity soft clamp preserving smooth non-zero gradients near bounds."""
        x = lo + F.softplus(beta * (x - lo)) / beta
        x = hi - F.softplus(beta * (hi - x)) / beta
        return x

    @staticmethod
    def _peg_z_half_extent(roll: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
        """Exact vertical half-extent of the rotated box peg (Z-Y-X Euler order).

        Row 2 of R = R_z(yaw) @ R_y(pitch) @ R_x(roll) is independent of yaw:
        ``R_20 = -sin(pitch)``, ``R_21 = cos(pitch)*sin(roll)``, ``R_22 = cos(pitch)*cos(roll)``.
        """
        sp = torch.sin(pitch)
        cp = torch.cos(pitch)
        sr = torch.sin(roll)
        cr = torch.cos(roll)
        r20 = -sp
        r21 = cp * sr
        r22 = cp * cr
        return (
            PEG_HALF_XY * r20.abs() + PEG_HALF_XY * r21.abs() + PEG_HALF_Z * r22.abs()
        )

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """OmniReset stratified initial state distribution with guaranteed zero penetration.

        - 45% Above socket with XY / tilt / yaw misalignment (lowest corner in [0.068, 0.085])
        - 35% Rim-grazing / edge-tilted approach (lowest corner in [0.0658, 0.0668])
        - 20% Partially inserted inside cavity with tight alignment (tip_z in [0.028, 0.048])
        """
        g = self._rng if generator is None else generator
        st = torch.zeros(
            (count, self.nq + self.nv), dtype=torch.float32, device=self.device
        )

        n_above = int(round(0.45 * count))
        n_rim = int(round(0.35 * count))
        n_part = count - n_above - n_rim

        def _u(n: int, lo: float, hi: float) -> torch.Tensor:
            return lo + (hi - lo) * torch.rand(
                (n,), dtype=torch.float32, device=self.device, generator=g
            )

        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        zs: list[torch.Tensor] = []
        rs: list[torch.Tensor] = []
        ps: list[torch.Tensor] = []
        yws: list[torch.Tensor] = []

        # Stratum 0 (45%): Above socket with XY / tilt / yaw misalignment
        if n_above > 0:
            x0 = _u(n_above, -0.028, 0.028)
            y0 = _u(n_above, -0.028, 0.028)
            r0 = _u(n_above, -0.18, 0.18)
            p0 = _u(n_above, -0.18, 0.18)
            yw0 = _u(n_above, -0.30, 0.30)
            z_low0 = _u(n_above, 0.068, 0.085)
            z0 = z_low0 + self._peg_z_half_extent(r0, p0)
            xs.append(x0)
            ys.append(y0)
            zs.append(z0)
            rs.append(r0)
            ps.append(p0)
            yws.append(yw0)

        # Stratum 1 (35%): Rim-grazing / edge-tilted approach (immediate box-box rim contact)
        if n_rim > 0:
            axis_is_x = (
                torch.rand(
                    (n_rim,), dtype=torch.float32, device=self.device, generator=g
                )
                < 0.5
            )
            sign_main = torch.where(
                torch.rand(
                    (n_rim,), dtype=torch.float32, device=self.device, generator=g
                )
                < 0.5,
                1.0,
                -1.0,
            )
            sign_tilt = torch.where(
                torch.rand(
                    (n_rim,), dtype=torch.float32, device=self.device, generator=g
                )
                < 0.5,
                1.0,
                -1.0,
            )
            off_main = sign_main * _u(n_rim, 0.010, 0.022)
            off_orth = _u(n_rim, -0.014, 0.014)
            x1 = torch.where(axis_is_x, off_main, off_orth)
            y1 = torch.where(axis_is_x, off_orth, off_main)

            tilt_main = sign_tilt * _u(n_rim, 0.10, 0.18)
            tilt_orth = _u(n_rim, -0.06, 0.06)
            r1 = torch.where(axis_is_x, tilt_orth, tilt_main)
            p1 = torch.where(axis_is_x, tilt_main, tilt_orth)
            yw1 = _u(n_rim, -0.18, 0.18)
            # Lowest corner 0.8-1.8 mm above rim (z=0.065): zero penetration at t=0,
            # immediate box-box contact on first downward step.
            z_low1 = _u(n_rim, 0.0658, 0.0668)
            z1 = z_low1 + self._peg_z_half_extent(r1, p1)
            xs.append(x1)
            ys.append(y1)
            zs.append(z1)
            rs.append(r1)
            ps.append(p1)
            yws.append(yw1)

        # Stratum 2 (20%): Partially inserted inside cavity (teaches smooth bottom seating)
        if n_part > 0:
            x2 = _u(n_part, -0.002, 0.002)
            y2 = _u(n_part, -0.002, 0.002)
            r2 = _u(n_part, -0.010, 0.010)
            p2 = _u(n_part, -0.010, 0.010)
            yw2 = _u(n_part, -0.04, 0.04)
            tip_z2 = _u(n_part, 0.028, 0.048)
            z2 = tip_z2 + PEG_HALF_Z
            xs.append(x2)
            ys.append(y2)
            zs.append(z2)
            rs.append(r2)
            ps.append(p2)
            yws.append(yw2)

        x_all = torch.cat(xs, dim=0)
        y_all = torch.cat(ys, dim=0)
        z_all = torch.cat(zs, dim=0)
        r_all = torch.cat(rs, dim=0)
        p_all = torch.cat(ps, dim=0)
        yw_all = torch.cat(yws, dim=0)

        perm = torch.randperm(count, generator=g, device=self.device)
        st[:, self._qx] = x_all[perm]
        st[:, self._qy] = y_all[perm]
        st[:, self._qz] = z_all[perm]
        st[:, self._qr] = r_all[perm]
        st[:, self._qp] = p_all[perm]
        st[:, self._qyw] = yw_all[perm]
        return st

    def _reset_task_buffers(self, reset_mask: torch.Tensor | None) -> None:
        if reset_mask is not None:
            # BaseEnv calls _reset_task_buffers(done) right before computing fresh_obs.
            self._obs_action_override = torch.zeros(
                (self.num_envs, self.action_dim),
                dtype=torch.float32,
                device=self.device,
            )

    def step(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        # Ensure pre_reset_obs sees the action just executed (matching detach_state
        # and restore_checkpoint_state identically) while _compute_reward_and_done
        # still sees the previous step's action via self._prev_action.
        self._obs_action_override = action.to(device=self.device, dtype=torch.float32)
        try:
            return super().step(action)
        finally:
            self._obs_action_override = None

    def _action_to_ctrl(self, action: torch.Tensor) -> torch.Tensor:
        cur_x = self._phys_state[:, self._qx]
        cur_y = self._phys_state[:, self._qy]
        cur_z = self._phys_state[:, self._qz]
        cur_r = self._phys_state[:, self._qr]
        cur_p = self._phys_state[:, self._qp]
        cur_yw = self._phys_state[:, self._qyw]

        u_x = self._soft_clamp(cur_x + DELTA_XY * action[:, 0], *XY_BOUNDS, beta=120.0)
        u_y = self._soft_clamp(cur_y + DELTA_XY * action[:, 1], *XY_BOUNDS, beta=120.0)
        u_z = self._soft_clamp(
            cur_z + DELTA_Z * action[:, 2] + self._z_grav_comp, *Z_BOUNDS, beta=120.0
        )
        u_r = self._soft_clamp(cur_r + DELTA_RPY * action[:, 3], *RP_BOUNDS, beta=25.0)
        u_p = self._soft_clamp(cur_p + DELTA_RPY * action[:, 4], *RP_BOUNDS, beta=25.0)
        u_yw = self._soft_clamp(
            cur_yw + DELTA_RPY * action[:, 5], *YAW_BOUNDS, beta=25.0
        )

        ctrl_cols: list[torch.Tensor] = [
            torch.zeros(action.shape[0], dtype=action.dtype, device=action.device)
            for _ in range(self.nu)
        ]
        ctrl_cols[self._act_x] = u_x
        ctrl_cols[self._act_y] = u_y
        ctrl_cols[self._act_z] = u_z
        ctrl_cols[self._act_r] = u_r
        ctrl_cols[self._act_p] = u_p
        ctrl_cols[self._act_yw] = u_yw
        return torch.stack(ctrl_cols, dim=-1)

    def _compute_obs(
        self,
        phys_state: torch.Tensor,
        xpos: torch.Tensor,
        xmat: torch.Tensor,
        con_out: torch.Tensor,
    ) -> torch.Tensor:
        peg_pos = xpos[:, self._peg_bid]  # (B, 3)
        peg_R = xmat[:, self._peg_bid]  # (B, 3, 3)
        rot_c0 = peg_R[:, :, 0]  # (B, 3)
        rot_c2 = peg_R[:, :, 2]  # (B, 3)
        tip_pos = peg_pos - PEG_HALF_Z * rot_c2  # bottom-face center (B, 3)
        tip_rel = tip_pos - self._hole_bottom.unsqueeze(0)  # (B, 3)

        qvel = phys_state[:, self.nq + self._dadr_vec]  # (B, 6)
        fn_tot = con_out[:, :, 16].abs().sum(dim=-1, keepdim=True) / 20.0  # (B, 1)
        f_net = con_out[:, :, 13:16].sum(dim=1) / 20.0  # (B, 3)

        prev_act = (
            self._obs_action_override
            if self._obs_action_override is not None
            else self._prev_action
        )

        return torch.cat(
            (
                peg_pos,  # 3
                tip_rel,  # 3
                rot_c0,  # 3
                rot_c2,  # 3
                qvel,  # 6
                fn_tot,  # 1
                f_net,  # 3
                prev_act,  # 6
            ),
            dim=-1,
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
        del prev_state, next_state, step_count

        peg_pos = xpos[:, self._peg_bid]
        peg_R = xmat[:, self._peg_bid]
        rot_c2 = peg_R[:, :, 2]
        tip_pos = peg_pos - PEG_HALF_Z * rot_c2

        tip_x = tip_pos[:, 0]
        tip_y = tip_pos[:, 1]
        tip_z = tip_pos[:, 2]
        r_00 = peg_R[:, 0, 0]
        r_22 = peg_R[:, 2, 2]

        # 1. Coarse XY + orientation alignment (exact 1-R_00 + 1-R_22, unambiguous upright/yaw=0;
        #    centered around 0 at perfect alignment to avoid constant offset in fp32 FD & critic value)
        d_xy = torch.sqrt(tip_x * tip_x + tip_y * tip_y + 1e-6)
        r_align = (
            2.0 * torch.exp(-((d_xy / 0.022) ** 2))
            - 18.0 * d_xy
            - 1.2 * (1.0 - r_22)
            - 0.8 * (1.0 - r_00)
        )

        # 2. Smoothly alignment-gated depth insertion reward
        #    Ramps smoothly from z=0.095 m (above all OmniReset heights) down to hole floor z=0.005 m
        #    so aligned pegs above the rim always receive a live downward insertion gradient.
        w_aligned = (
            torch.exp(-((d_xy / 0.014) ** 2))
            * torch.sigmoid((r_22 - 0.92) / 0.03)
            * torch.sigmoid((r_00 - 0.95) / 0.025)
        )
        depth_prog = ((0.095 - tip_z) / 0.090).clamp(0.0, 1.0)
        r_insert = (
            4.0 * w_aligned * depth_prog
            + 2.5 * torch.exp(-(((tip_z - 0.007) / 0.015) ** 2)) * w_aligned
        )

        # 3. Differentiable jamming-force penalty via con_out[..., 16] (>12 N wedging)
        fn_tot = con_out[:, :, 16].abs().sum(dim=-1)
        r_jam = -0.015 * (F.softplus(fn_tot - 12.0) ** 2)

        # 4. Action smoothness
        r_act = -0.03 * ((action - prev_action) ** 2).mean(dim=-1)

        reward = r_align + r_insert + r_jam + r_act

        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        success = ((tip_z < 0.020) & (d_xy < 0.006) & (r_22 > 0.96)).detach()
        metrics: dict[str, Any] = {
            "tip_z": tip_z.detach(),
            "d_xy": d_xy.detach(),
            "fn_tot": fn_tot.detach(),
            "jam_rate": (fn_tot > 12.0).float().detach(),
            "success": success,
        }
        return reward, terminated, truncated, metrics


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> ArmPegInsertEnv:
    """Factory function matching the benchmark runner interface."""
    return ArmPegInsertEnv(
        num_envs=num_envs,
        precision_mode=precision_mode,
        device="cuda:0",
        seed=seed,
    )


TASK_SPEC: dict[str, Any] = {
    "name": "s3_arm_peg_insert",
    "description": "6-DOF compliant arm square peg-in-hole precision insertion (4 mm clearance).",
    "num_envs": 128,
    "eval_envs": 64,
    "total_steps": 250_000,
    "eval_interval_steps": 25_000,
    "ppo_total_steps": 1_500_000,
    "ppo_eval_interval_steps": 50_000,
    "horizon": 16,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "actor_lr": 1.5e-3,
    "critic_lr": 4e-3,
    "ppo_lr": 5e-4,
    "ppo_horizon": 32,
    "ppo_epochs": 5,
    "ppo_minibatches": 4,
    "ppo_ent_coef": 0.005,
    "ppo_desired_kl": 0.015,
    "shac_ent_coef": 0.0,
    "shac_critic_epochs": 8,
    "action_adjoint_max_norm": 10.0,
    "ahac_min_segment": 4,
    "ahac_contact_threshold": None,
    "hidden": (256, 128),
}
