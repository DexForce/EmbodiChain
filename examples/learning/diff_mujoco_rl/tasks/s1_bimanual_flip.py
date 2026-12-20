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

"""Task S1: Dual-Arm Piper Bimanual Parcel Flip & Transport (MR Engine/embodichain!1478).

Two 6-DOF Songling Piper-like manipulators with symmetric parallel jaw grippers
(16 articulated DOFs, no equality constraints) flip a flat 0.15 x 0.20 x 0.055 m,
0.30 kg cardboard parcel from label-down (R_22 = -1) to label-up (R_22 = +1) and
transport it toward the +y outfeed conveyor while avoiding table slam and
inter-arm collision.
"""

from __future__ import annotations

import math
from typing import Any

import mujoco
import torch
import torch.nn.functional as F

from ..core.base_env import DiffMuJoCoBaseEnv

# Kinematic & workspace constants (matched to MR Engine/embodichain!1478)
ARM_SPACING_Y = 0.295  # arm_spacing_m = 0.590 m
BASE_Z = 0.06
SHOULDER_HEIGHT = 0.12
SHOULDER_Z = BASE_Z + SHOULDER_HEIGHT  # 0.18 m
UPPER_ARM_LEN = 0.29
FOREARM_UPPER_LEN = 0.13
FOREARM_LOWER_LEN = 0.14
FOREARM_LEN = FOREARM_UPPER_LEN + FOREARM_LOWER_LEN  # 0.27 m
WRIST_LEN = 0.055
PAD_Z_OFFSET = 0.045
TOOL_LEN = WRIST_LEN + PAD_Z_OFFSET  # 0.10 m

PARCEL_NOMINAL_X = 0.34
PARCEL_NOMINAL_Y = 0.0
PARCEL_HX = 0.075
PARCEL_HY = 0.10
PARCEL_HZ = 0.0275
OUTFEED_TARGET_Y = 0.20

# Finger pad geometry (box size="0.012 0.045 0.025", slide offset +/-0.014)
PAD_BASE_OFFSET = 0.014
PAD_HALF_X = 0.012
PAD_HALF_Y = 0.045
PAD_HALF_Z = 0.025

# Default tool approach pitch from +z (2.95 rad ~ 11 deg from straight down)
READY_TOOL_PITCH = 2.95
READY_JAW_OPEN = 0.004
READY_JAW_BIAS = -2.8332133  # sigmoid(bias) = 1/18 -> 0.002 + 0.036*(1/18) = 0.0040
READY_YAW_TOEIN = (
    0.14  # ~8 deg ergonomic cradle toe-in (avoids degenerate parallel box-edge liftoff)
)

# Joint limits matching Songling Piper
JNT_LIMITS_LOW = (-2.6, 0.0, -2.95, -1.75, -1.22, -2.09)
JNT_LIMITS_HIGH = (2.2, 3.14, 0.0, 1.75, 1.22, 2.09)

ARM_ACTION_SCALE = (0.65, 0.55, 0.65, 0.60, 0.55, 0.70)


def _make_arm_xml(side: str, base_y: float, contype: int, conaffinity: int) -> str:
    """Build one 6-DOF Piper-like arm + 2-slide parallel gripper XML subtree."""
    return f"""
    <body name="{side}_link1" pos="0.0 {base_y:.4f} {SHOULDER_Z:.4f}">
      <joint name="{side}_j1" type="hinge" axis="0 0 1" range="-2.6 2.2" damping="0.30"/>
      <inertial pos="0 0 0" mass="0.45" diaginertia="0.0025 0.0025 0.0025"/>
      <geom name="{side}_l1_vis" type="cylinder" size="0.040 0.050" contype="0" conaffinity="0"/>
      <body name="{side}_link2" pos="0 0 0">
        <joint name="{side}_j2" type="hinge" axis="0 1 0" range="0.0 3.14" damping="0.35"/>
        <inertial pos="0 0 {0.5 * UPPER_ARM_LEN:.4f}" mass="0.55" diaginertia="0.0040 0.0040 0.0020"/>
        <geom name="{side}_l2_vis" type="capsule" fromto="0 0 0 0 0 {UPPER_ARM_LEN:.4f}" size="0.032" contype="0" conaffinity="0"/>
        <body name="{side}_link3" pos="0 0 {UPPER_ARM_LEN:.4f}">
          <joint name="{side}_j3" type="hinge" axis="0 -1 0" range="-2.95 0.0" damping="0.30"/>
          <inertial pos="0 0 {0.5 * FOREARM_UPPER_LEN:.4f}" mass="0.35" diaginertia="0.0025 0.0025 0.0018"/>
          <geom name="{side}_l3_vis" type="capsule" fromto="0 0 0 0 0 {FOREARM_UPPER_LEN:.4f}" size="0.028" contype="0" conaffinity="0"/>
          <body name="{side}_link4" pos="0 0 {FOREARM_UPPER_LEN:.4f}">
            <joint name="{side}_j4" type="hinge" axis="0 0 1" range="-1.75 1.75" damping="0.22"/>
            <inertial pos="0 0 {0.5 * FOREARM_LOWER_LEN:.4f}" mass="0.28" diaginertia="0.0020 0.0020 0.0022"/>
            <geom name="{side}_forearm" type="capsule" fromto="0 0 0.015 0 0 {FOREARM_LOWER_LEN - 0.015:.4f}" size="0.025"
                  contype="{contype}" conaffinity="{conaffinity}" margin="0" gap="0" friction="0.6 0.6 0.005" solref="0.02 1.0"/>
            <body name="{side}_link5" pos="0 0 {FOREARM_LOWER_LEN:.4f}">
              <joint name="{side}_j5" type="hinge" axis="0 1 0" range="-1.22 1.22" damping="0.20"/>
              <inertial pos="0 0 {0.5 * WRIST_LEN:.4f}" mass="0.20" diaginertia="0.0018 0.0018 0.0018"/>
              <geom name="{side}_l5_vis" type="capsule" fromto="0 0 0 0 0 {WRIST_LEN:.4f}" size="0.022" contype="0" conaffinity="0"/>
              <body name="{side}_link6" pos="0 0 {WRIST_LEN:.4f}">
                <joint name="{side}_j6" type="hinge" axis="0 0 1" range="-2.09 2.09" damping="0.18"/>
                <inertial pos="0 0 0.015" mass="0.15" diaginertia="0.0018 0.0018 0.0025"/>
                <geom name="{side}_palm_vis" type="box" pos="0 0 0.010" size="0.024 0.040 0.012" contype="0" conaffinity="0"/>
                <body name="{side}_finger_pos" pos="{PAD_BASE_OFFSET:.4f} 0 {PAD_Z_OFFSET:.4f}">
                  <joint name="{side}_fpos" type="slide" axis="1 0 0" range="0.0 0.04" damping="0.18"/>
                  <inertial pos="0 0 0" mass="0.08" diaginertia="0.0006 0.0006 0.0006"/>
                  <geom name="{side}_fpos_pad" type="box" size="{PAD_HALF_X:.4f} {PAD_HALF_Y:.4f} {PAD_HALF_Z:.4f}"
                        contype="{contype}" conaffinity="{conaffinity}" margin="0" gap="0" friction="0.9 0.9 0.005" solref="0.018 1.0"/>
                </body>
                <body name="{side}_finger_neg" pos="{-PAD_BASE_OFFSET:.4f} 0 {PAD_Z_OFFSET:.4f}">
                  <joint name="{side}_fneg" type="slide" axis="1 0 0" range="-0.04 0.0" damping="0.18"/>
                  <inertial pos="0 0 0" mass="0.08" diaginertia="0.0006 0.0006 0.0006"/>
                  <geom name="{side}_fneg_pad" type="box" size="{PAD_HALF_X:.4f} {PAD_HALF_Y:.4f} {PAD_HALF_Z:.4f}"
                        contype="{contype}" conaffinity="{conaffinity}" margin="0" gap="0" friction="0.9 0.9 0.005" solref="0.018 1.0"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>"""


def _make_arm_actuators_xml(side: str) -> str:
    """Build 8 PD position actuators for one arm (6 revolute + 2 slide fingers)."""
    return f"""
    <position name="act_{side}_j1" joint="{side}_j1" kp="105" kv="7.0" ctrlrange="-2.6 2.2" forcerange="-80 80"/>
    <position name="act_{side}_j2" joint="{side}_j2" kp="120" kv="8.0" ctrlrange="0.0 3.14" forcerange="-80 80"/>
    <position name="act_{side}_j3" joint="{side}_j3" kp="110" kv="7.0" ctrlrange="-2.95 0.0" forcerange="-80 80"/>
    <position name="act_{side}_j4" joint="{side}_j4" kp="90" kv="5.5" ctrlrange="-1.75 1.75" forcerange="-60 60"/>
    <position name="act_{side}_j5" joint="{side}_j5" kp="90" kv="5.5" ctrlrange="-1.22 1.22" forcerange="-60 60"/>
    <position name="act_{side}_j6" joint="{side}_j6" kp="85" kv="5.0" ctrlrange="-2.09 2.09" forcerange="-60 60"/>
    <position name="act_{side}_fpos" joint="{side}_fpos" kp="60" kv="3.0" ctrlrange="0.0 0.04" forcerange="-30 30"/>
    <position name="act_{side}_fneg" joint="{side}_fneg" kp="60" kv="3.0" ctrlrange="-0.04 0.0" forcerange="-30 30"/>"""


def build_bimanual_piper_xml() -> str:
    """Construct the self-contained 100% primitive-geom MJCF for Task S1."""
    left_arm = _make_arm_xml("left", +ARM_SPACING_Y, contype=2, conaffinity=5)
    right_arm = _make_arm_xml("right", -ARM_SPACING_Y, contype=4, conaffinity=3)
    left_act = _make_arm_actuators_xml("left")
    right_act = _make_arm_actuators_xml("right")
    return f"""<mujoco model="bimanual_piper_flip">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.005" integrator="implicitfast" solver="Newton" cone="pyramidal">
    <flag nativeccd="disable"/>
  </option>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 0" size="2.0 2.0 0.05"
          contype="1" conaffinity="7" margin="0" gap="0" friction="0.45 0.45 0.005" solref="0.02 1.0"/>{left_arm}{right_arm}
    <body name="parcel" pos="{PARCEL_NOMINAL_X:.4f} {PARCEL_NOMINAL_Y:.4f} 0.0300">
      <freejoint name="parcel_free"/>
      <geom name="parcel_box" type="box" size="{PARCEL_HX:.4f} {PARCEL_HY:.4f} {PARCEL_HZ:.4f}" mass="0.30"
            contype="1" conaffinity="7" margin="0" gap="0" friction="0.45 0.45 0.005" solref="0.02 1.0"/>
    </body>
  </worldbody>
  <actuator>{left_act}{right_act}
  </actuator>
</mujoco>
"""


def _resolve_joint_id(mj_model: mujoco.MjModel, short_name: str) -> int:
    """Resolve joint id by exact match or Newton-prefixed suffix match."""
    exact = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, short_name)
    if exact >= 0:
        return int(exact)
    matches = []
    suffix = f"_{short_name}"
    for j in range(int(mj_model.njnt)):
        nm = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if nm == short_name or nm.endswith(suffix):
            matches.append(j)
    if len(matches) != 1:
        raise KeyError(
            f"Expected unique joint matching {short_name!r}, found {matches}"
        )
    return int(matches[0])


def _resolve_body_id(mj_model: mujoco.MjModel, short_name: str) -> int:
    """Resolve body id by exact match or Newton-prefixed suffix match."""
    exact = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, short_name)
    if exact >= 0:
        return int(exact)
    matches = []
    suffix = f"_{short_name}"
    for b in range(int(mj_model.nbody)):
        nm = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if nm == short_name or nm.endswith(suffix):
            matches.append(b)
    if len(matches) != 1:
        raise KeyError(f"Expected unique body matching {short_name!r}, found {matches}")
    return int(matches[0])


def _resolve_geom_name(geom_names: list[str], short_name: str) -> str:
    """Resolve compiled geom name by exact match or Newton path token."""
    if short_name in geom_names:
        return short_name
    matches = [
        nm
        for nm in geom_names
        if nm.endswith(f"/{short_name}")
        or f"/{short_name}_" in nm
        or nm.endswith(f"_{short_name}")
    ]
    if len(matches) != 1:
        raise KeyError(
            f"Expected unique geom matching {short_name!r} in {geom_names}, found {matches}"
        )
    return matches[0]


def _parcel_y_band_bounds(
    roll: torch.Tensor,
    py: torch.Tensor,
    pz: torch.Tensor,
    z_lo: torch.Tensor,
    z_hi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact world [y_min, y_max] of rotated parcel cross-section within z in [z_lo, z_hi]."""
    c = torch.cos(roll)
    s = torch.sin(roll)
    # 4 corners in cyclic order around the (y, z) rectangle
    signs = ((1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0))
    cy = [py + sy * PARCEL_HY * c - sz * PARCEL_HZ * s for sy, sz in signs]
    cz = [pz + sy * PARCEL_HY * s + sz * PARCEL_HZ * c for sy, sz in signs]

    big = torch.full_like(py, 1e6)
    y_min = big.clone()
    y_max = -big.clone()

    for i in range(4):
        ya, za = cy[i], cz[i]
        yb, zb = cy[(i + 1) % 4], cz[(i + 1) % 4]
        # Vertex inside slab
        in_a = (za >= z_lo) & (za <= z_hi)
        y_min = torch.where(in_a, torch.minimum(y_min, ya), y_min)
        y_max = torch.where(in_a, torch.maximum(y_max, ya), y_max)
        # Intersections with z_lo and z_hi
        dz = zb - za
        safe_dz = torch.where(dz.abs() > 1e-7, dz, torch.ones_like(dz))
        for z_cut in (z_lo, z_hi):
            cross = ((za - z_cut) * (zb - z_cut) <= 0.0) & (dz.abs() > 1e-7)
            t = ((z_cut - za) / safe_dz).clamp(0.0, 1.0)
            y_int = ya + t * (yb - ya)
            y_min = torch.where(cross, torch.minimum(y_min, y_int), y_min)
            y_max = torch.where(cross, torch.maximum(y_max, y_int), y_max)

    # Fallback to bounding half-width if slab missed rectangle
    y_half = PARCEL_HY * c.abs() + PARCEL_HZ * s.abs()
    valid = y_min < 1e5
    y_min = torch.where(valid, y_min, py - y_half)
    y_max = torch.where(valid, y_max, py + y_half)
    return y_min, y_max


def _piper_ik_batch(
    target_xyz: torch.Tensor,
    *,
    base_y: float,
    side_sign: float,
    tool_pitch: float = READY_TOOL_PITCH,
) -> torch.Tensor:
    """Closed-form batched analytical IK for our 6-DOF Piper arm.

    Args:
        target_xyz: Desired fingertip midpoint `(B, 3)` in world frame.
        base_y: Arm shoulder y mount (+0.295 left, -0.295 right).
        side_sign: +1.0 for left arm, -1.0 for right arm (sets J6 jaw alignment).
        tool_pitch: Tool approach angle from +z (rad).

    Returns:
        Joint angles `(B, 6)` clamped safely within Piper joint limits.
    """
    dx = target_xyz[:, 0]
    dy = target_xyz[:, 1] - float(base_y)
    tz = target_xyz[:, 2]

    r_tip = torch.sqrt(dx * dx + dy * dy + 1e-12)
    j1 = torch.atan2(dy, dx)

    sin_t = math.sin(tool_pitch)
    cos_t = math.cos(tool_pitch)
    r_w = r_tip - TOOL_LEN * sin_t
    z_w = tz - TOOL_LEN * cos_t

    dr = r_w
    dz = z_w - SHOULDER_Z
    d = torch.sqrt(dr * dr + dz * dz + 1e-12)
    # Clamp reach within geometric envelope of (L1, L2)
    d_max = UPPER_ARM_LEN + FOREARM_LEN - 0.005
    d_min = abs(UPPER_ARM_LEN - FOREARM_LEN) + 0.005
    d_clamped = d.clamp(min=d_min, max=d_max)

    l1, l2 = UPPER_ARM_LEN, FOREARM_LEN
    cos_beta = ((l1 * l1 + l2 * l2 - d_clamped * d_clamped) / (2.0 * l1 * l2)).clamp(
        -0.999, 0.999
    )
    beta = torch.acos(cos_beta)
    j3 = -(math.pi - beta)

    cos_gamma = (
        (l1 * l1 + d_clamped * d_clamped - l2 * l2) / (2.0 * l1 * d_clamped)
    ).clamp(-0.999, 0.999)
    gamma = torch.acos(cos_gamma)
    j2 = torch.atan2(dr, dz) - gamma

    j4 = torch.zeros_like(j1)
    j5 = float(tool_pitch) - (j2 - j3)
    # Align local +x jaw axis with world +/-y (with slight ergonomic cradle toe-in).
    j6 = j1 + side_sign * (0.5 * math.pi - READY_YAW_TOEIN)

    q = torch.stack((j1, j2, j3, j4, j5, j6), dim=-1)
    low = torch.tensor(JNT_LIMITS_LOW, dtype=q.dtype, device=q.device) + 0.03
    high = torch.tensor(JNT_LIMITS_HIGH, dtype=q.dtype, device=q.device) - 0.03
    return q.clamp(min=low, max=high)


class BimanualParcelFlipEnv(DiffMuJoCoBaseEnv):
    """Dual-arm Piper bimanual parcel flip & +y outfeed transport task (S1)."""

    def __init__(
        self,
        *,
        num_envs: int = 256,
        dt: float = 0.005,
        control_substeps: int = 2,
        max_episode_steps: int = 120,
        nconmax: int = 32,
        njmax: int = 128,
        precision_mode: str = "fp32_refined",
        device: str | torch.device = "cuda:0",
        solver_iterations: int = 60,
        seed: int = 0,
    ) -> None:
        self._xml = build_bimanual_piper_xml()
        super().__init__(
            xml=self._xml,
            num_envs=num_envs,
            dt=dt,
            control_substeps=control_substeps,
            max_episode_steps=max_episode_steps,
            nconmax=nconmax,
            njmax=njmax,
            precision_mode=precision_mode,
            device=device,
            solver_iterations=solver_iterations,
            seed=seed,
        )

        # Dynamically resolve all joint, body, geom, and actuator indices from mj_model
        m = self.mj_model
        self._left_arm_jnames = [f"left_j{i}" for i in range(1, 7)]
        self._right_arm_jnames = [f"right_j{i}" for i in range(1, 7)]
        self._left_finger_jnames = ["left_fpos", "left_fneg"]
        self._right_finger_jnames = ["right_fpos", "right_fneg"]

        all_art_jnames = (
            self._left_arm_jnames
            + self._left_finger_jnames
            + self._right_arm_jnames
            + self._right_finger_jnames
        )
        self._jnt_id: dict[str, int] = {
            nm: _resolve_joint_id(m, nm) for nm in all_art_jnames + ["parcel_free"]
        }

        # Map joint id -> actuator id via actuator_trnid
        jnt_to_act: dict[int, int] = {}
        for a in range(self.nu):
            jid = int(m.actuator_trnid[a, 0])
            jnt_to_act[jid] = a

        self._left_arm_qadr = torch.tensor(
            [int(m.jnt_qposadr[self._jnt_id[nm]]) for nm in self._left_arm_jnames],
            dtype=torch.long,
            device=self.device,
        )
        self._right_arm_qadr = torch.tensor(
            [int(m.jnt_qposadr[self._jnt_id[nm]]) for nm in self._right_arm_jnames],
            dtype=torch.long,
            device=self.device,
        )
        self._left_finger_qadr = torch.tensor(
            [int(m.jnt_qposadr[self._jnt_id[nm]]) for nm in self._left_finger_jnames],
            dtype=torch.long,
            device=self.device,
        )
        self._right_finger_qadr = torch.tensor(
            [int(m.jnt_qposadr[self._jnt_id[nm]]) for nm in self._right_finger_jnames],
            dtype=torch.long,
            device=self.device,
        )
        self._art_qadr = torch.tensor(
            [int(m.jnt_qposadr[self._jnt_id[nm]]) for nm in all_art_jnames],
            dtype=torch.long,
            device=self.device,
        )
        self._art_dadr = torch.tensor(
            [int(m.jnt_dofadr[self._jnt_id[nm]]) for nm in all_art_jnames],
            dtype=torch.long,
            device=self.device,
        )
        self._arm12_dadr = torch.tensor(
            [
                int(m.jnt_dofadr[self._jnt_id[nm]])
                for nm in (self._left_arm_jnames + self._right_arm_jnames)
            ],
            dtype=torch.long,
            device=self.device,
        )

        # Actuator index mapping (16 actuators)
        self._left_arm_act = torch.tensor(
            [jnt_to_act[self._jnt_id[nm]] for nm in self._left_arm_jnames],
            dtype=torch.long,
            device=self.device,
        )
        self._right_arm_act = torch.tensor(
            [jnt_to_act[self._jnt_id[nm]] for nm in self._right_arm_jnames],
            dtype=torch.long,
            device=self.device,
        )
        self._left_fpos_act = int(jnt_to_act[self._jnt_id["left_fpos"]])
        self._left_fneg_act = int(jnt_to_act[self._jnt_id["left_fneg"]])
        self._right_fpos_act = int(jnt_to_act[self._jnt_id["right_fpos"]])
        self._right_fneg_act = int(jnt_to_act[self._jnt_id["right_fneg"]])

        # Parcel joint / body / geom indices
        parcel_jid = self._jnt_id["parcel_free"]
        self._parcel_qadr = int(m.jnt_qposadr[parcel_jid])
        self._parcel_dadr = int(m.jnt_dofadr[parcel_jid])
        self._parcel_bid = _resolve_body_id(m, "parcel")

        # Resolve colliding finger pad geom names for differentiable FK fingertip midpoint
        self._left_fpos_geom = _resolve_geom_name(self.fk.geom_names, "left_fpos_pad")
        self._left_fneg_geom = _resolve_geom_name(self.fk.geom_names, "left_fneg_pad")
        self._right_fpos_geom = _resolve_geom_name(self.fk.geom_names, "right_fpos_pad")
        self._right_fneg_geom = _resolve_geom_name(self.fk.geom_names, "right_fneg_pad")

        # Nominal ready posture: Right (-y) arm leans gently inward to lift/push the parcel
        # toward +y without wedging, while Left (+y) arm frames the +y outfeed side with enough
        # span (> parcel width) so action=0 never crushes the flat parcel between both arms.
        left_ready_xyz = torch.tensor(
            [[PARCEL_NOMINAL_X, +0.215, 0.058]], dtype=torch.float32, device=self.device
        )
        right_ready_xyz = torch.tensor(
            [[PARCEL_NOMINAL_X, -0.058, 0.066]], dtype=torch.float32, device=self.device
        )
        self._left_ready_q = _piper_ik_batch(
            left_ready_xyz, base_y=+ARM_SPACING_Y, side_sign=+1.0
        )[0]
        self._right_ready_q = _piper_ik_batch(
            right_ready_xyz, base_y=-ARM_SPACING_Y, side_sign=-1.0
        )[0]
        self._arm_scale = torch.tensor(
            ARM_ACTION_SCALE, dtype=torch.float32, device=self.device
        )
        self._art_qref = torch.cat(
            (
                self._left_ready_q,
                torch.tensor(
                    [READY_JAW_OPEN, -READY_JAW_OPEN],
                    dtype=torch.float32,
                    device=self.device,
                ),
                self._right_ready_q,
                torch.tensor(
                    [READY_JAW_OPEN, -READY_JAW_OPEN],
                    dtype=torch.float32,
                    device=self.device,
                ),
            ),
            dim=0,
        )

        # Actuator ctrlrange bounds for safety (soft-safe linear region)
        self._act_ctrl_low = torch.as_tensor(
            m.actuator_ctrlrange[:, 0], dtype=torch.float32, device=self.device
        )
        self._act_ctrl_high = torch.as_tensor(
            m.actuator_ctrlrange[:, 1], dtype=torch.float32, device=self.device
        )

        # Precompute exact effective pad half-width along world y for zero-penetration reset
        self._pad_y_half = (
            (PAD_BASE_OFFSET + READY_JAW_OPEN + PAD_HALF_X)
            * abs(math.cos(math.pi - READY_TOOL_PITCH))
            * abs(math.cos(READY_YAW_TOEIN))
            + PAD_HALF_Y * abs(math.sin(READY_YAW_TOEIN))
            + PAD_HALF_Z * abs(math.sin(math.pi - READY_TOOL_PITCH))
        )

        # Build an index scatter map from canonical [L6, Lf2, R6, Rf2] -> actuator slot
        canonical_act_ids = (
            [int(x) for x in self._left_arm_act.tolist()]
            + [self._left_fpos_act, self._left_fneg_act]
            + [int(x) for x in self._right_arm_act.tolist()]
            + [self._right_fpos_act, self._right_fneg_act]
        )
        inv_perm = [0] * self.nu
        for canon_i, act_i in enumerate(canonical_act_ids):
            inv_perm[act_i] = canon_i
        self._act_from_canon = torch.tensor(
            inv_perm, dtype=torch.long, device=self.device
        )

    @property
    def obs_dim(self) -> int:
        return 55

    @property
    def action_dim(self) -> int:
        return 14

    def _fingertip_midpoints(
        self, xpos: torch.Tensor, xmat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute differentiable left & right parallel gripper midpoints `(B, 3)`."""
        l_pos = self.fk.geom_world_pos(xpos, xmat, self._left_fpos_geom)
        l_neg = self.fk.geom_world_pos(xpos, xmat, self._left_fneg_geom)
        r_pos = self.fk.geom_world_pos(xpos, xmat, self._right_fpos_geom)
        r_neg = self.fk.geom_world_pos(xpos, xmat, self._right_fneg_geom)
        return 0.5 * (l_pos + l_neg), 0.5 * (r_pos + r_neg)

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """OmniReset 3-mode physically valid, zero-interpenetration state distribution.

        - 40% Mode 0: label_down flat (roll ~ pi, R_22 ~ -1), tips ~2-4 cm from edges.
        - 35% Mode 1: side-tilted (roll ~ 0.65..0.85*pi), tips ~4-9 mm from parcel faces.
        - 25% Mode 2: mid-flip (roll ~ 0.35..0.60*pi), tips assisting completion + +y push.
        """
        dev = self.device

        def rand_u(lo: float, hi: float) -> torch.Tensor:
            return lo + (hi - lo) * torch.rand(
                count, dtype=torch.float32, device=dev, generator=generator
            )

        # Stratified 40 / 35 / 25 split with random permutation so both training and eval
        # receive the exact balanced OmniReset distribution.
        n0 = int(round(0.40 * count))
        n1 = int(round(0.35 * count))
        n2 = max(0, count - n0 - n1)
        modes = torch.cat(
            (
                torch.zeros(n0, dtype=torch.int64, device=dev),
                torch.ones(n1, dtype=torch.int64, device=dev),
                torch.full((n2,), 2, dtype=torch.int64, device=dev),
            ),
            dim=0,
        )[:count]
        perm = torch.randperm(count, generator=generator, device=dev)
        modes = modes[perm]

        m0 = modes == 0
        m1 = modes == 1

        # Sample roll angle around world +x (R_22 = cos(roll))
        roll_0 = math.pi + rand_u(-0.02, 0.02)
        roll_1 = math.pi * rand_u(0.65, 0.85)
        roll_2 = math.pi * rand_u(0.35, 0.60)
        roll = torch.where(m0, roll_0, torch.where(m1, roll_1, roll_2))

        # Exact vertical & lateral bounding half-extents of rotated parcel box
        abs_sin = torch.sin(roll).abs()
        abs_cos = torch.cos(roll).abs()
        z_half = PARCEL_HY * abs_sin + PARCEL_HZ * abs_cos
        y_half = PARCEL_HY * abs_cos + PARCEL_HZ * abs_sin

        px = PARCEL_NOMINAL_X + rand_u(-0.015, 0.015)
        py_01 = rand_u(-0.015, 0.015)
        py_2 = rand_u(0.00, 0.04)
        py = torch.where(m0 | m1, py_01, py_2)
        pz = (
            z_half + 0.0006
        )  # 0.6 mm table clearance -> zero initial penetration & gentle settle

        # WXYZ quaternion for rotation Rx(roll)
        half_r = 0.5 * roll
        qw = torch.cos(half_r)
        qx = torch.sin(half_r)
        qy = torch.zeros_like(qw)
        qz = torch.zeros_like(qw)

        # Finger heights: centered on parcel faces (avoids sharp top/bottom corner grazing & table slam)
        lz_0 = torch.full_like(pz, 0.052) + rand_u(-0.002, 0.004)
        rz_0 = torch.full_like(pz, 0.052) + rand_u(-0.002, 0.004)
        lz_1 = (pz - 0.005).clamp(min=0.054, max=0.105)
        rz_1 = (pz - 0.005).clamp(min=0.054, max=0.105)
        lz_2 = pz.clamp(min=0.058, max=0.115)
        rz_2 = pz.clamp(min=0.058, max=0.115)

        lz = torch.where(m0, lz_0, torch.where(m1, lz_1, lz_2))
        rz = torch.where(m0, rz_0, torch.where(m1, rz_1, rz_2))

        # Exact polygon-slab y-bounds at each gripper's vertical pad span [z - pad_z, z + pad_z]
        pad_z_eff = PAD_HALF_Z * abs(math.cos(math.pi - READY_TOOL_PITCH)) + (
            PAD_BASE_OFFSET + READY_JAW_OPEN + PAD_HALF_X
        ) * abs(math.sin(math.pi - READY_TOOL_PITCH))
        _, y_max_l = _parcel_y_band_bounds(roll, py, pz, lz - pad_z_eff, lz + pad_z_eff)
        y_min_r, _ = _parcel_y_band_bounds(roll, py, pz, rz - pad_z_eff, rz + pad_z_eff)

        # Fingertip targets with exact zero-interpenetration clearance to true tilted parcel faces:
        # Right (-y) arm sits right against the lifted underside/face (immediate clean contact
        # gradient without table wedging); Left (+y) arm braces/catches cleanly on the +y side.
        clear_l_0 = rand_u(0.018, 0.032)
        clear_r_0 = rand_u(0.018, 0.032)
        clear_l_1 = rand_u(0.014, 0.022)
        clear_r_1 = rand_u(0.0005, 0.0018)
        clear_l_2 = rand_u(0.016, 0.026)
        clear_r_2 = rand_u(0.0005, 0.0018)

        clear_l = torch.where(m0, clear_l_0, torch.where(m1, clear_l_1, clear_l_2))
        clear_r = torch.where(m0, clear_r_0, torch.where(m1, clear_r_1, clear_r_2))

        ly = y_max_l + self._pad_y_half + clear_l
        ry = y_min_r - self._pad_y_half - clear_r

        lx = px + rand_u(-0.006, 0.006)
        rx = px + rand_u(-0.006, 0.006)

        left_target = torch.stack((lx, ly, lz), dim=-1)
        right_target = torch.stack((rx, ry, rz), dim=-1)

        left_q = _piper_ik_batch(left_target, base_y=+ARM_SPACING_Y, side_sign=+1.0)
        right_q = _piper_ik_batch(right_target, base_y=-ARM_SPACING_Y, side_sign=-1.0)

        jaw = torch.full((count,), READY_JAW_OPEN, dtype=torch.float32, device=dev)

        state = torch.zeros((count, self.nq + self.nv), dtype=torch.float32, device=dev)
        state[:, self._left_arm_qadr] = left_q
        state[:, self._left_finger_qadr[0]] = jaw
        state[:, self._left_finger_qadr[1]] = -jaw
        state[:, self._right_arm_qadr] = right_q
        state[:, self._right_finger_qadr[0]] = jaw
        state[:, self._right_finger_qadr[1]] = -jaw

        pq = self._parcel_qadr
        state[:, pq + 0] = px
        state[:, pq + 1] = py
        state[:, pq + 2] = pz
        state[:, pq + 3] = qw
        state[:, pq + 4] = qx
        state[:, pq + 5] = qy
        state[:, pq + 6] = qz
        return state

    def _action_to_ctrl(self, action: torch.Tensor) -> torch.Tensor:
        """Map 14D normalized policy action -> 16D MuJoCo PD targets.

        Action layout:
            action[:, 0:6]  -> left arm joint offsets around ready_q
            action[:, 6:12] -> right arm joint offsets around ready_q
            action[:, 12]   -> left symmetric gripper jaw opening (u_pos = jaw, u_neg = -jaw)
            action[:, 13]   -> right symmetric gripper jaw opening (u_pos = jaw, u_neg = -jaw)
        """
        left_q_t = (
            self._left_ready_q.unsqueeze(0)
            + self._arm_scale.unsqueeze(0) * action[:, 0:6]
        )
        right_q_t = (
            self._right_ready_q.unsqueeze(0)
            + self._arm_scale.unsqueeze(0) * action[:, 6:12]
        )

        # Smoothly map jaw command strictly inside (0.002, 0.038) with action=0 -> READY_JAW_OPEN
        left_jaw = 0.002 + 0.036 * torch.sigmoid(
            3.2 * action[:, 12:13] + READY_JAW_BIAS
        )
        right_jaw = 0.002 + 0.036 * torch.sigmoid(
            3.2 * action[:, 13:14] + READY_JAW_BIAS
        )

        canon = torch.cat(
            (left_q_t, left_jaw, -left_jaw, right_q_t, right_jaw, -right_jaw), dim=-1
        )
        return canon[:, self._act_from_canon]

    def _compute_obs(
        self,
        phys_state: torch.Tensor,
        xpos: torch.Tensor,
        xmat: torch.Tensor,
        con_out: torch.Tensor,
    ) -> torch.Tensor:
        qpos = phys_state[:, : self.nq]
        qvel = phys_state[:, self.nq :]

        art_q = qpos[:, self._art_qadr] - self._art_qref.unsqueeze(0)
        art_qd = qvel[:, self._art_dadr] * 0.2

        pq = self._parcel_qadr
        pd = self._parcel_dadr
        parcel_pos = qpos[:, pq : pq + 3]
        parcel_rel_pos = parcel_pos - torch.tensor(
            [PARCEL_NOMINAL_X, PARCEL_NOMINAL_Y, 0.03],
            dtype=phys_state.dtype,
            device=phys_state.device,
        )

        # Differentiable 6D parcel orientation (local y-axis and z-axis in world frame)
        p_mat = xmat[:, self._parcel_bid]  # (B, 3, 3)
        p_yaxis = p_mat[:, :, 1]
        p_zaxis = p_mat[:, :, 2]

        parcel_linvel = qvel[:, pd : pd + 3]
        parcel_angvel = qvel[:, pd + 3 : pd + 6] * 0.2

        left_tip, right_tip = self._fingertip_midpoints(xpos, xmat)
        l_rel = left_tip - parcel_pos
        r_rel = right_tip - parcel_pos

        outfeed_err = OUTFEED_TARGET_Y - parcel_pos[:, 1:2]
        f_tot = con_out[:, :, 16].abs().sum(dim=-1, keepdim=True)
        f_feat = torch.tanh(0.05 * f_tot)

        return torch.cat(
            (
                art_q,  # 16
                art_qd,  # 16
                parcel_rel_pos,  # 3
                p_yaxis,  # 3
                p_zaxis,  # 3
                parcel_linvel,  # 3
                parcel_angvel,  # 3
                l_rel,  # 3
                r_rel,  # 3
                outfeed_err,  # 1
                f_feat,  # 1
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
        del prev_state, step_count
        qpos = next_state[:, : self.nq]
        qvel = next_state[:, self.nq :]

        pq = self._parcel_qadr
        parcel_pos = qpos[:, pq : pq + 3]
        parcel_x = parcel_pos[:, 0]
        parcel_y = parcel_pos[:, 1]
        parcel_z = parcel_pos[:, 2]

        # Parcel up-axis alignment R_22 in [-1, +1] (-1 = label_down, +1 = label_up)
        r22 = xmat[:, self._parcel_bid, 2, 2]

        # 1. Flip progress (continuous R_22 from -1 to +1)
        r_flip = 3.0 * (r22 + 1.0) * 0.5 + 1.5 * torch.sigmoid((r22 - 0.5) / 0.2)

        # 2. Outfeed +y transport (gated smoothly as parcel flips upright)
        w_up = torch.sigmoid((r22 - 0.2) / 0.3)
        r_push = 1.5 * w_up * torch.exp(-(((parcel_y - OUTFEED_TARGET_Y) / 0.18) ** 2))

        # 3. Center workspace retention & anti-launch height penalty
        r_center = (
            -1.0 * (parcel_x - PARCEL_NOMINAL_X) ** 2
            - 0.5 * (parcel_z - 0.06).clamp_min(0.0) ** 2
        )

        # 4. Smooth fingertip engagement to parcel center
        left_tip, right_tip = self._fingertip_midpoints(xpos, xmat)
        d_left_tip = torch.sqrt(((left_tip - parcel_pos) ** 2).sum(dim=-1) + 1e-6)
        d_right_tip = torch.sqrt(((right_tip - parcel_pos) ** 2).sum(dim=-1) + 1e-6)
        r_engage = -1.8 * (d_left_tip + d_right_tip)

        # 5. Differentiable anti-slam & overload penalty via total normal force
        f_tot = con_out[:, :, 16].abs().sum(dim=-1)
        r_force = -0.005 * F.softplus(f_tot - 25.0) ** 2

        # 6. Action smoothness & joint velocity damping
        arm_qvel = qvel[:, self._arm12_dadr]
        r_smooth = -0.02 * ((action - prev_action) ** 2).mean(dim=-1) - 0.002 * (
            arm_qvel**2
        ).mean(dim=-1)

        reward = r_flip + r_push + r_center + r_engage + r_force + r_smooth

        # Terminate only if parcel leaves the reachable workspace completely
        terminated = (
            ((parcel_x - PARCEL_NOMINAL_X).abs() > 0.45)
            | (parcel_y.abs() > 0.55)
            | (parcel_z > 0.50)
        )
        truncated = torch.zeros_like(terminated)

        metrics = {
            "ldot": r22.detach(),
            "parcel_y": parcel_y.detach(),
            "success": (r22 > 0.75),
        }
        return reward, terminated, truncated, metrics


TASK_SPEC: dict[str, Any] = {
    "num_envs": 256,
    "eval_envs": 64,
    "total_steps": 300_000,
    "eval_interval_steps": 25_000,
    "horizon": 16,
    "actor_lr": 1.5e-3,
    "critic_lr": 4e-3,
    "ppo_lr": 3e-4,
}


def make_env(
    num_envs: int,
    precision_mode: str = "fp32_refined",
    seed: int = 0,
) -> BimanualParcelFlipEnv:
    """Factory matching run_bench.py contract."""
    return BimanualParcelFlipEnv(
        num_envs=num_envs,
        dt=0.005,
        control_substeps=2,
        max_episode_steps=120,
        nconmax=32,
        njmax=128,
        precision_mode=precision_mode,
        seed=seed,
    )
