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

"""Exact ARX5 6-DOF + 2-finger parallel gripper differentiable MuJoCo base environment.

Faithfully mirrors ``emoPointer/supermimic_manipulation``:
- Exact ARX5 serial 6-hinge kinematic chain + 2 symmetric prismatic fingers
  (``joint7``, ``joint8`` in ``[0.0, 0.044]``, grasp point at ``(0.145, 0, 0)`` in ``link6``)
- 100% primitive collision geoms compatible with ``PureMuJoCoForestGPUAdjoint``
- 7-D Operational-Space relative EE pose + gripper action via differentiable DLS-IK
- Pre-settled GPU OmniReset multi-category reset bank (O(1) CUDA-Graph-safe gather!)
- Exact task-owned SuperMimic physical state / SO(3) integration / analytic obs & reward hooks
  so CG-SHAC (exact physics adjoint), SuperMimic (WM + imagined APG), and PPO run on the
  100% identical environment, reset bank, and success predicate.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from examples.learning.diff_mujoco_rl.core.base_env import DiffMuJoCoBaseEnv

# --------------------------------------------------------------------------- #
# Exact ARX5 kinematic constants (from supermimic_manipulation/arx5.xml)
# --------------------------------------------------------------------------- #
ARX5_BASE_POS: tuple[float, float, float] = (0.0, 0.0, 0.0104)
ARX5_GRASP_OFFSET: tuple[float, float, float] = (0.145, 0.0, 0.0)
ARX5_ARM_LOW: tuple[float, ...] = (-3.14, -0.05, -0.10, -1.60, -1.57, -2.00)
ARX5_ARM_HIGH: tuple[float, ...] = (2.618, 3.50, 3.20, 1.55, 1.57, 2.00)
ARX5_FINGER_CLOSED: float = 0.002
ARX5_FINGER_OPEN: float = 0.044
ARX5_HOME_Q: tuple[float, ...] = (-0.17, 1.433, 1.326, -1.463, 0.0, -0.17)
ARX5_IK_INIT_Q: tuple[float, ...] = (0.0, 1.75, 1.35, -0.95, 0.0, 0.0)


def quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def quat_conj_wxyz(q: torch.Tensor) -> torch.Tensor:
    return torch.stack((q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]), dim=-1)


def quat_apply_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qvec = q[..., 1:]
    uv = torch.cross(qvec, v, dim=-1)
    uuv = torch.cross(qvec, uv, dim=-1)
    return v + 2.0 * (q[..., :1] * uv + uuv)


def mat_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
    r00, r01, r02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    r10, r11, r12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    r20, r21, r22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    t0 = 1.0 + r00 + r11 + r22
    t1 = 1.0 + r00 - r11 - r22
    t2 = 1.0 - r00 + r11 - r22
    t3 = 1.0 - r00 - r11 + r22

    s0 = torch.sqrt(t0.clamp_min(1e-8)) * 2.0
    q0 = torch.stack(
        (0.25 * s0, (r21 - r12) / s0, (r02 - r20) / s0, (r10 - r01) / s0), dim=-1
    )

    s1 = torch.sqrt(t1.clamp_min(1e-8)) * 2.0
    q1 = torch.stack(
        ((r21 - r12) / s1, 0.25 * s1, (r01 + r10) / s1, (r02 + r20) / s1), dim=-1
    )

    s2 = torch.sqrt(t2.clamp_min(1e-8)) * 2.0
    q2 = torch.stack(
        ((r02 - r20) / s2, (r01 + r10) / s2, 0.25 * s2, (r12 + r21) / s2), dim=-1
    )

    s3 = torch.sqrt(t3.clamp_min(1e-8)) * 2.0
    q3 = torch.stack(
        ((r10 - r01) / s3, (r02 + r20) / s3, (r12 + r21) / s3, 0.25 * s3), dim=-1
    )

    c0 = (t0 >= t1) & (t0 >= t2) & (t0 >= t3)
    c1 = (~c0) & (t1 >= t2) & (t1 >= t3)
    c2 = (~c0) & (~c1) & (t2 >= t3)
    q = torch.where(
        c0.unsqueeze(-1),
        q0,
        torch.where(c1.unsqueeze(-1), q1, torch.where(c2.unsqueeze(-1), q2, q3)),
    )
    q = torch.where(q[..., :1] < 0, -q, q)
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def quat_to_mat_wxyz(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q.unbind(-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


def quat_to_six_wxyz(q: torch.Tensor) -> torch.Tensor:
    R = quat_to_mat_wxyz(q)
    return torch.cat((R[..., :, 0], R[..., :, 1]), dim=-1)


def six_to_mat(six: torch.Tensor) -> torch.Tensor:
    c0 = six[..., :3]
    c0 = c0 / c0.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    c1 = six[..., 3:6]
    c1 = c1 - (c0 * c1).sum(dim=-1, keepdim=True) * c0
    c1 = c1 / c1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    c2 = torch.cross(c0, c1, dim=-1)
    return torch.stack((c0, c1, c2), dim=-1)


def six_to_quat_wxyz(six: torch.Tensor) -> torch.Tensor:
    return mat_to_quat_wxyz(six_to_mat(six))


def rotvec_to_quat_wxyz(rv: torch.Tensor) -> torch.Tensor:
    angle = torch.sqrt((rv * rv).sum(dim=-1, keepdim=True) + 1e-12)
    half = 0.5 * angle
    scale = torch.where(
        angle > 1e-4, torch.sin(half) / angle, 0.5 - angle * angle / 48.0
    )
    return torch.cat((torch.cos(half), rv * scale), dim=-1)


def quat_to_rotvec_wxyz(q: torch.Tensor) -> torch.Tensor:
    q = torch.where(q[..., :1] < 0, -q, q)
    w = q[..., :1].clamp(-1.0, 1.0)
    xyz = q[..., 1:]
    sin_half = torch.sqrt((xyz * xyz).sum(dim=-1, keepdim=True) + 1e-12)
    half_angle = torch.atan2(sin_half, w)
    scale = torch.where(
        sin_half > 1e-4, 2.0 * half_angle / sin_half, 2.0 * torch.ones_like(sin_half)
    )
    return xyz * scale


def rot_error_vec(R_cur: torch.Tensor, R_des: torch.Tensor) -> torch.Tensor:
    R_err = torch.matmul(R_des, R_cur.transpose(-1, -2))
    return 0.5 * torch.stack(
        (
            R_err[..., 2, 1] - R_err[..., 1, 2],
            R_err[..., 0, 2] - R_err[..., 2, 0],
            R_err[..., 1, 0] - R_err[..., 0, 1],
        ),
        dim=-1,
    )


def yaw_to_quat_wxyz(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    z = torch.zeros_like(yaw)
    return torch.stack((torch.cos(half), z, z, torch.sin(half)), dim=-1)


def build_arx5_arm_xml(
    *,
    finger_pad_length: float = 0.056,
    finger_pad_half_y: float = 0.006,
    finger_pad_half_z: float = 0.011,
    finger_friction: float = 1.8,
) -> tuple[str, str]:
    """Return (body_xml, actuator_xml) for exact 6-DOF ARX5 + 2-slide primitive gripper.

    Inner surface of link7 pad lies at ``y = +joint7`` and link8 pad at ``y = -joint8``
    in ``link6`` frame, straddling ``grasp_point = (0.145, 0, 0)``.
    Collision bitmasks:
      bit 0 (1): table
      bit 1 (2): movable object
      bit 2 (4): target fixture (bin / plate / peg / tree / drawer)
      bit 3 (8): finger pads (collide with table + object + target, NOT each other!)
    """
    bx, by, bz = ARX5_BASE_POS
    pad_hx = 0.5 * finger_pad_length
    pad_cx = 0.140 - 0.08657
    body_xml = f"""
    <body name="link1" pos="{bx:.4f} {by:.4f} {bz + 0.0605:.4f}">
        <joint name="joint1" type="hinge" axis="0 0 1" limited="true" range="-3.14 2.618" damping="0.35" armature="0.012"/>
        <inertial pos="0.005 -0.008 0.017" mass="0.067" diaginertia="0.0002 0.0002 0.0002"/>
        <geom name="arx_l1_vis" type="cylinder" pos="0 0 0.02" size="0.035 0.025" contype="0" conaffinity="0"/>
        <body name="link2" pos="0.02 0.0 0.04">
          <joint name="joint2" type="hinge" axis="0 1 0" limited="true" range="-0.05 3.5" damping="0.45" armature="0.025"/>
          <inertial pos="-0.132 0.002 0.0" mass="1.08" diaginertia="0.001 0.016 0.016"/>
          <geom name="arx_l2_vis" type="capsule" fromto="0 0 0 -0.264 0 0" size="0.026" contype="0" conaffinity="0"/>
          <body name="link3" pos="-0.264 0.0 0.0" euler="3.14159265 0 0">
            <joint name="joint3" type="hinge" axis="0 1 0" limited="true" range="-0.1 3.2" damping="0.35" armature="0.020"/>
            <inertial pos="0.185 0.0 -0.052" mass="0.545" diaginertia="0.0006 0.0042 0.0042"/>
            <geom name="arx_l3_vis" type="capsule" fromto="0 0 0 0.245 0 -0.056" size="0.022" contype="0" conaffinity="0"/>
            <body name="link4" pos="0.245 0.0 -0.056">
              <joint name="joint4" type="hinge" axis="0 1 0" limited="true" range="-1.6 1.55" damping="0.25" armature="0.012"/>
              <inertial pos="0.040 0.004 -0.035" mass="0.117" diaginertia="0.0003 0.0003 0.0003"/>
              <geom name="arx_l4_vis" type="capsule" fromto="0 0 0 0.06775 0.0005 -0.0865" size="0.020" contype="0" conaffinity="0"/>
              <body name="link5" pos="0.06775 0.0005 -0.0865">
                <joint name="joint5" type="hinge" axis="0 0 1" limited="true" range="-1.57 1.57" damping="0.22" armature="0.012"/>
                <inertial pos="0.004 0.0 0.055" mass="0.635" diaginertia="0.0008 0.0008 0.0003"/>
                <geom name="arx_l5_vis" type="capsule" fromto="0 0 0 0.02895 0 0.0865" size="0.020" contype="0" conaffinity="0"/>
                <body name="link6" pos="0.02895 0.0 0.0865" euler="-3.14159265 0 0">
                  <joint name="joint6" type="hinge" axis="1 0 0" limited="true" range="-2.0 2.0" damping="0.20" armature="0.010"/>
                  <inertial pos="0.042 0.0 0.0" mass="0.441" diaginertia="0.0004 0.0003 0.0005"/>
                  <geom name="arx_palm_vis" type="box" pos="0.065 0 0" size="0.022 0.045 0.015" contype="0" conaffinity="0"/>
                  <body name="link7" pos="0.08657 0.0 0.0">
                    <joint name="joint7" type="slide" axis="0 1 0" limited="true" range="0.0 0.044" damping="0.30" armature="0.006"/>
                    <inertial pos="{pad_cx:.4f} {finger_pad_half_y:.4f} 0" mass="0.065" diaginertia="0.0001 0.0001 0.0001"/>
                    <geom name="finger_left_pad" type="box" pos="{pad_cx:.4f} {finger_pad_half_y:.4f} 0"
                          size="{pad_hx:.4f} {finger_pad_half_y:.4f} {finger_pad_half_z:.4f}"
                          contype="8" conaffinity="7" condim="3" margin="0" gap="0"
                          friction="{finger_friction:.2f} {finger_friction:.2f} 0.005"
                          solref="0.016 1.0" solimp="0.92 0.96 0.002 0.5 2"/>
                  </body>
                  <body name="link8" pos="0.08657 0.0 0.0">
                    <joint name="joint8" type="slide" axis="0 -1 0" limited="true" range="0.0 0.044" damping="0.30" armature="0.006"/>
                    <inertial pos="{pad_cx:.4f} {-finger_pad_half_y:.4f} 0" mass="0.065" diaginertia="0.0001 0.0001 0.0001"/>
                    <geom name="finger_right_pad" type="box" pos="{pad_cx:.4f} {-finger_pad_half_y:.4f} 0"
                          size="{pad_hx:.4f} {finger_pad_half_y:.4f} {finger_pad_half_z:.4f}"
                          contype="8" conaffinity="7" condim="3" margin="0" gap="0"
                          friction="{finger_friction:.2f} {finger_friction:.2f} 0.005"
                          solref="0.016 1.0" solimp="0.92 0.96 0.002 0.5 2"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
    </body>"""

    act_xml = """
    <position name="act_j1" joint="joint1" kp="240" kv="20" ctrlrange="-3.14 2.618" forcerange="-50 50"/>
    <position name="act_j2" joint="joint2" kp="300" kv="24" ctrlrange="-0.05 3.5" forcerange="-50 50"/>
    <position name="act_j3" joint="joint3" kp="280" kv="22" ctrlrange="-0.1 3.2" forcerange="-50 50"/>
    <position name="act_j4" joint="joint4" kp="200" kv="16" ctrlrange="-1.6 1.55" forcerange="-50 50"/>
    <position name="act_j5" joint="joint5" kp="160" kv="14" ctrlrange="-1.57 1.57" forcerange="-50 50"/>
    <position name="act_j6" joint="joint6" kp="160" kv="14" ctrlrange="-2.0 2.0" forcerange="-50 50"/>
    <position name="act_j7" joint="joint7" kp="180" kv="14" ctrlrange="0.002 0.044" forcerange="-15 15"/>
    <position name="act_j8" joint="joint8" kp="180" kv="14" ctrlrange="0.002 0.044" forcerange="-15 15"/>"""
    return body_xml, act_xml


def resolve_mj_id(
    mj_model: mujoco.MjModel, obj_type: mujoco.mjtObj, count: int, short_name: str
) -> int:
    exact = int(mujoco.mj_name2id(mj_model, obj_type, short_name))
    if exact >= 0:
        return exact
    matches = []
    for i in range(count):
        nm = mujoco.mj_id2name(mj_model, obj_type, i) or ""
        if (
            nm == short_name
            or nm.endswith(f"_{short_name}")
            or nm.endswith(f"/{short_name}")
        ):
            matches.append(i)
    if len(matches) != 1:
        raise KeyError(
            f"Expected unique {obj_type} matching {short_name!r}, found {matches}"
        )
    return int(matches[0])


def resolve_actuator_for_joint(mj_model: mujoco.MjModel, jnt_id: int) -> int:
    matches = [
        a
        for a in range(int(mj_model.nu))
        if int(mj_model.actuator_trnid[a, 0]) == jnt_id
    ]
    if len(matches) != 1:
        raise KeyError(f"Expected unique actuator for joint {jnt_id}, got {matches}")
    return int(matches[0])


class ARX5Kinematics(torch.nn.Module):
    """Pure-PyTorch batched differentiable ARX5 6-DOF FK & geometric Jacobian."""

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        arm_jids: list[int],
        ee_bid: int,
        device: torch.device,
    ):
        super().__init__()
        chain_bids: list[int] = []
        cur = int(ee_bid)
        while cur > 0:
            chain_bids.append(cur)
            cur = int(mj_model.body_parentid[cur])
        chain_bids.reverse()

        pos_list, rot_list, j_idx_list, axis_list = [], [], [], []
        jid_to_arm = {int(j): idx for idx, j in enumerate(arm_jids)}

        for b in chain_bids:
            pos_list.append(np.array(mj_model.body_pos[b], dtype=np.float32))
            q = np.array(mj_model.body_quat[b], dtype=np.float32)
            R = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(R, q.astype(np.float64))
            rot_list.append(R.reshape(3, 3).astype(np.float32))
            if int(mj_model.body_jntnum[b]) == 1:
                j = int(mj_model.body_jntadr[b])
                if j in jid_to_arm:
                    j_idx_list.append(jid_to_arm[j])
                    axis_list.append(np.array(mj_model.jnt_axis[j], dtype=np.float32))
                else:
                    j_idx_list.append(-1)
                    axis_list.append(np.array([0.0, 0.0, 1.0], dtype=np.float32))
            else:
                j_idx_list.append(-1)
                axis_list.append(np.array([0.0, 0.0, 1.0], dtype=np.float32))

        self.chain_len = len(chain_bids)
        self.j_idx = tuple(j_idx_list)
        self.register_buffer(
            "body_pos", torch.tensor(np.stack(pos_list), device=device)
        )
        self.register_buffer(
            "body_rot", torch.tensor(np.stack(rot_list), device=device)
        )
        self.register_buffer(
            "jnt_axis", torch.tensor(np.stack(axis_list), device=device)
        )
        self.register_buffer(
            "grasp_off",
            torch.tensor(ARX5_GRASP_OFFSET, dtype=torch.float32, device=device),
        )
        self.register_buffer("eye3", torch.eye(3, dtype=torch.float32, device=device))

    @staticmethod
    def _rodrigues(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
        c = torch.cos(angle)
        s = torch.sin(angle)
        omc = 1.0 - c
        ux, uy, uz = axis[0], axis[1], axis[2]
        return torch.stack(
            (
                torch.stack(
                    (c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s),
                    dim=-1,
                ),
                torch.stack(
                    (uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s),
                    dim=-1,
                ),
                torch.stack(
                    (uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc),
                    dim=-1,
                ),
            ),
            dim=-2,
        )

    def fk_and_jacobian(
        self, arm_q: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = arm_q.shape[0]
        p = torch.zeros((B, 3), dtype=arm_q.dtype, device=arm_q.device)
        R = self.eye3.unsqueeze(0).expand(B, 3, 3)

        j_pos: list[torch.Tensor | None] = [None] * 6
        j_axis_w: list[torch.Tensor | None] = [None] * 6
        for i in range(self.chain_len):
            p = p + torch.einsum("bij,j->bi", R, self.body_pos[i])
            R = torch.matmul(R, self.body_rot[i])
            ji = self.j_idx[i]
            if ji >= 0:
                ax_w = torch.einsum("bij,j->bi", R, self.jnt_axis[i])
                j_pos[ji] = p
                j_axis_w[ji] = ax_w
                R = torch.matmul(R, self._rodrigues(self.jnt_axis[i], arm_q[:, ji]))

        grasp_pos = p + torch.einsum("bij,j->bi", R, self.grasp_off)
        cols_v, cols_w = [], []
        for k in range(6):
            ax, jp = j_axis_w[k], j_pos[k]
            assert ax is not None and jp is not None
            cols_v.append(torch.cross(ax, grasp_pos - jp, dim=-1))
            cols_w.append(ax)
        J = torch.cat((torch.stack(cols_v, dim=-1), torch.stack(cols_w, dim=-1)), dim=1)
        return grasp_pos, R, J

    @torch.no_grad()
    def solve_ik(
        self,
        target_pos: torch.Tensor,
        target_R: torch.Tensor,
        q_init: torch.Tensor | None = None,
        *,
        iters: int = 45,
        damping: float = 0.04,
    ) -> torch.Tensor:
        B = target_pos.shape[0]
        dev = target_pos.device
        q_lo = torch.tensor(ARX5_ARM_LOW, dtype=torch.float32, device=dev) + 0.03
        q_hi = torch.tensor(ARX5_ARM_HIGH, dtype=torch.float32, device=dev) - 0.03
        if q_init is None:
            q = (
                torch.tensor(ARX5_IK_INIT_Q, dtype=torch.float32, device=dev)
                .unsqueeze(0)
                .expand(B, 6)
                .clone()
            )
            # Warm-start yaw (joint1) toward target XY
            q[:, 0] = torch.atan2(
                target_pos[:, 1], target_pos[:, 0].clamp_min(0.05)
            ).clamp(q_lo[0], q_hi[0])
        else:
            q = q_init.clone()
        eye6 = torch.eye(6, dtype=torch.float32, device=dev).unsqueeze(0)
        lam2 = damping * damping
        for _ in range(iters):
            pos, R, J = self.fk_and_jacobian(q)
            err = torch.cat((target_pos - pos, rot_error_vec(R, target_R)), dim=-1)
            JJt = torch.matmul(J, J.transpose(-1, -2)) + lam2 * eye6
            dq = torch.matmul(
                J.transpose(-1, -2), _cholesky_solve_6x6(JJt, err).unsqueeze(-1)
            ).squeeze(-1)
            q = (q + 0.65 * dq.clamp(-0.35, 0.35)).clamp(q_lo, q_hi)
        return q


def _cholesky_solve_6x6(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch batched 6x6 SPD Cholesky solve (CUDA-Graph & autograd safe, zero cuSOLVER)."""
    L: list[list[torch.Tensor | None]] = [[None] * 6 for _ in range(6)]
    for i in range(6):
        for j in range(i + 1):
            s = A[:, i, j]
            for k in range(j):
                s = s - L[i][k] * L[j][k]  # type: ignore[operator]
            if i == j:
                L[i][i] = torch.sqrt(s.clamp_min(1e-10))
            else:
                L[i][j] = s / L[j][j]  # type: ignore[operator]
    y: list[torch.Tensor] = []
    for i in range(6):
        s = b[:, i]
        for k in range(i):
            s = s - L[i][k] * y[k]  # type: ignore[operator]
        y.append(s / L[i][i])  # type: ignore[operator]
    x: list[torch.Tensor | None] = [None] * 6
    for i in range(5, -1, -1):
        s = y[i]
        for k in range(i + 1, 6):
            s = s - L[k][i] * x[k]  # type: ignore[operator]
        x[i] = s / L[i][i]  # type: ignore[operator]
    return torch.stack(x, dim=-1)  # type: ignore[arg-type]


def topdown_grasp_rot(yaw: torch.Tensor) -> torch.Tensor:
    """Right-handed ``R_ee`` with fingers pointing straight down (``+X_l6 = -Z_w``) and finger axis rotated by ``yaw``."""
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    col0 = torch.stack((z, z, -o), dim=-1)
    col1 = torch.stack((-s, c, z), dim=-1)
    col2 = torch.stack((c, s, z), dim=-1)
    return torch.stack((col0, col1, col2), dim=-1)


class ARX5ManipulationEnv(DiffMuJoCoBaseEnv):
    """Shared differentiable ARX5 manipulation base for all 5 ``supermimic_manipulation`` tasks."""

    TASK_NAME: str = "base"
    RESET_CATEGORIES: tuple[str, ...] = ("Cat0",)
    HELD_WIDTH: float = 0.020
    RELEASE_OPENING: float = 0.028

    # 7-D Operational-Space scales at 50 Hz (step_dt = 0.02s)
    POS_SCALE: float = 0.032
    ROT_SCALE: float = 0.16
    IK_DAMPING: float = 0.06
    BANK_PER_CAT: int = 128

    def __init__(
        self,
        *,
        xml: str,
        num_envs: int,
        max_episode_steps: int = 120,
        nconmax: int = 40,
        njmax: int = 144,
        precision_mode: str = "fp32_refined",
        device: str | torch.device = "cuda:0",
        seed: int = 0,
        bank_seed: int | None = None,
    ) -> None:
        self._forced_reset_category: int | None = None
        self._bank_seed = int(seed if bank_seed is None else bank_seed)
        super().__init__(
            xml=xml,
            num_envs=num_envs,
            dt=0.005,
            control_substeps=4,  # 50 Hz policy (step_dt = 0.02 s)
            max_episode_steps=max_episode_steps,
            nconmax=nconmax,
            njmax=njmax,
            precision_mode=precision_mode,
            device=device,
            solver_iterations=50,
            seed=seed,
        )
        m = self.mj_model
        arm_jids = [
            resolve_mj_id(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.njnt), f"joint{k}")
            for k in range(1, 7)
        ]
        fin_jids = [
            resolve_mj_id(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.njnt), f"joint{k}")
            for k in (7, 8)
        ]
        self._arm_jids = arm_jids
        self._fin_jids = fin_jids
        arm_q_ids = tuple(int(m.jnt_qposadr[j]) for j in arm_jids)
        arm_d_ids = tuple(int(m.jnt_dofadr[j]) for j in arm_jids)
        fin_q_ids = tuple(int(m.jnt_qposadr[j]) for j in fin_jids)
        fin_d_ids = tuple(int(m.jnt_dofadr[j]) for j in fin_jids)
        assert arm_q_ids == (0, 1, 2, 3, 4, 5) and fin_q_ids == (
            6,
            7,
        ), f"qadr={arm_q_ids},{fin_q_ids}"
        assert arm_d_ids == (0, 1, 2, 3, 4, 5) and fin_d_ids == (
            6,
            7,
        ), f"dadr={arm_d_ids},{fin_d_ids}"
        self._arm_qadr = torch.tensor(arm_q_ids, dtype=torch.long, device=self.device)
        self._arm_dadr = torch.tensor(arm_d_ids, dtype=torch.long, device=self.device)
        self._fin_qadr = torch.tensor(fin_q_ids, dtype=torch.long, device=self.device)
        self._fin_dadr = torch.tensor(fin_d_ids, dtype=torch.long, device=self.device)
        self._robot_qadr = torch.cat((self._arm_qadr, self._fin_qadr), dim=0)
        self._robot_dadr = torch.cat((self._arm_dadr, self._fin_dadr), dim=0)
        self._arm_act_ids = tuple(resolve_actuator_for_joint(m, j) for j in arm_jids)
        self._fin_act_ids = tuple(resolve_actuator_for_joint(m, j) for j in fin_jids)
        assert self._arm_act_ids == (0, 1, 2, 3, 4, 5) and self._fin_act_ids == (
            6,
            7,
        ), f"Unexpected ARX5 actuator layout: arm={self._arm_act_ids}, fin={self._fin_act_ids}"
        self._arm_act = torch.tensor(
            self._arm_act_ids, dtype=torch.long, device=self.device
        )
        self._fin_act = torch.tensor(
            self._fin_act_ids, dtype=torch.long, device=self.device
        )

        self._ee_bid = resolve_mj_id(m, mujoco.mjtObj.mjOBJ_BODY, int(m.nbody), "link6")
        self._arx_kin = ARX5Kinematics(m, arm_jids, self._ee_bid, self.device)

        self._arm_low = torch.tensor(
            ARX5_ARM_LOW, dtype=torch.float32, device=self.device
        )
        self._arm_high = torch.tensor(
            ARX5_ARM_HIGH, dtype=torch.float32, device=self.device
        )
        self._home_arm_q = torch.tensor(
            ARX5_HOME_Q, dtype=torch.float32, device=self.device
        )
        self._eye6 = torch.eye(6, dtype=torch.float32, device=self.device)
        self._qpos0 = torch.tensor(
            np.array(m.qpos0, dtype=np.float32), device=self.device
        )

        # Success hold counter (0.24s = 12 consecutive checks at 50 Hz)
        self.required_hold_steps: int = 12
        self._hold_count = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(int(seed) + 17)

        # Subclass populates _reset_bank via self._init_reset_bank() after resolving its own joints/bodies!
        self._reset_bank: torch.Tensor | None = None  # (K, M, nq + nv)

    def _init_reset_bank(self) -> None:
        """Build GPU-resident OmniReset bank once (with physical settling for grasped rows)."""
        K = len(self.RESET_CATEGORIES)
        M = self.BANK_PER_CAT
        gen = torch.Generator(device=self.device)
        gen.manual_seed(self._bank_seed + 4242)
        bank = torch.zeros(
            (K, M, self.nq + self.nv), dtype=torch.float32, device=self.device
        )
        for cat in range(K):
            st = self._generate_category_states(cat, M, gen)
            bank[cat] = st.detach()
        self._reset_bank = bank

    @torch.no_grad()
    def _settle_grasped_states(
        self, states: torch.Tensor, q_fin_close: float, settle_substeps: int = 8
    ) -> torch.Tensor:
        """Physically settle grasped OmniReset states in chunks of ``num_envs`` so fingers pinch cleanly."""
        M = states.shape[0]
        B = self.num_envs
        out = states.clone()
        for start in range(0, M, B):
            end = min(M, start + B)
            n = end - start
            chunk = torch.zeros(
                (B, self.nq + self.nv), dtype=torch.float32, device=self.device
            )
            chunk[:n] = states[start:end]
            if n < B:
                chunk[n:] = states[start : start + 1]
            ctrl = torch.zeros((B, self.nu), dtype=torch.float32, device=self.device)
            ctrl[:, self._arm_act] = chunk[:, self._arm_qadr]
            ctrl[:, self._fin_act[0]] = float(q_fin_close)
            ctrl[:, self._fin_act[1]] = float(q_fin_close)
            st = chunk
            for _ in range(settle_substeps):
                st, _ = self.adjoint.step(st, ctrl, None, params=None)
            # Zero tiny residual velocities so episode starts quiescent
            st = st.clone()
            st[:, self.nq :] = 0.0
            out[start:end] = st[:n]
        return out

    @abstractmethod
    def _generate_category_states(
        self, category: int, count: int, gen: torch.Generator
    ) -> torch.Tensor:
        """Return ``(count, nq + nv)`` states for OmniReset category ``category``."""
        ...

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        assert (
            self._reset_bank is not None
        ), "Subclass must call self._init_reset_bank() in __init__!"
        K, M, _ = self._reset_bank.shape
        gen = (
            None
            if (generator is None and self.graph_capture_mode)
            else (self._rng if generator is None else generator)
        )
        if self._forced_reset_category is not None:
            cats = torch.full(
                (count,),
                int(self._forced_reset_category),
                dtype=torch.long,
                device=self.device,
            )
        else:
            cats = torch.randint(0, K, (count,), generator=gen, device=self.device)
        rows = torch.randint(0, M, (count,), generator=gen, device=self.device)
        return self._reset_bank[cats, rows]

    @property
    def action_dim(self) -> int:
        return 7

    def set_reset_category(self, category: int | None) -> None:
        self._forced_reset_category = category

    def _grasp_pos_and_rot(
        self, xpos: torch.Tensor, xmat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ee_p = xpos[:, self._ee_bid]
        ee_R = xmat[:, self._ee_bid]
        grasp_p = ee_p + torch.einsum("bij,j->bi", ee_R, self._arx_kin.grasp_off)
        return grasp_p, ee_R

    def _action_to_ctrl(self, action: torch.Tensor) -> torch.Tensor:
        """Differentiable 7-D Operational-Space relative pose + smooth gripper -> 8-D PD targets."""
        a = action.clamp(-1.0, 1.0)
        q_arm = self._phys_state[:, :6]
        _, _, J = self._arx_kin.fk_and_jacobian(q_arm)

        dx = torch.cat((a[:, :3] * self.POS_SCALE, a[:, 3:6] * self.ROT_SCALE), dim=-1)
        JJt = torch.matmul(J, J.transpose(-1, -2)) + (
            self.IK_DAMPING**2
        ) * self._eye6.unsqueeze(0)
        sol = _cholesky_solve_6x6(JJt, dx).unsqueeze(-1)
        dq = torch.matmul(J.transpose(-1, -2), sol).squeeze(-1)
        dq = 0.25 * torch.tanh(dq / 0.25)
        q_arm_tgt = (q_arm + dq).clamp(self._arm_low, self._arm_high)

        g_frac = torch.sigmoid(3.5 * a[:, 6:7])
        q_fin_tgt = (
            ARX5_FINGER_CLOSED + (ARX5_FINGER_OPEN - ARX5_FINGER_CLOSED) * g_frac
        )
        return torch.cat((q_arm_tgt, q_fin_tgt, q_fin_tgt), dim=-1)

    def _reset_task_buffers(self, reset_mask: torch.Tensor | None) -> None:
        if reset_mask is None:
            self._hold_count = torch.zeros(
                self.num_envs, dtype=torch.float32, device=self.device
            )
        else:
            self._hold_count = torch.where(
                reset_mask, torch.zeros_like(self._hold_count), self._hold_count
            )

    def _extra_checkpoint_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self._hold_count,)

    def _restore_extra_checkpoint_tensors(
        self, extra: tuple[torch.Tensor, ...]
    ) -> None:
        self._hold_count = extra[0]

    def detach_state(self) -> torch.Tensor:
        self._hold_count = self._hold_count.detach()
        return super().detach_state()

    # ----------------------------------------------------------------------- #
    # SuperMimic World-Model Contract (Exact Task-Owned State/Obs/Reward)
    # ----------------------------------------------------------------------- #
    @property
    @abstractmethod
    def wm_state_dim(self) -> int: ...

    @property
    @abstractmethod
    def wm_delta_dim(self) -> int: ...

    @abstractmethod
    def extract_wm_state(self, phys_state: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def wm_targets(self, s: torch.Tensor, s1: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def wm_integrate(self, s: torch.Tensor, delta: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def wm_obs_and_reward(
        self,
        s: torch.Tensor,
        a: torch.Tensor,
        prev_a: torch.Tensor,
        s1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...
