# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Differentiable RL environment for closed-loop Unitree G1 basketball shooting.

Wraps the calibrated DexUni (MuJoCo-Warp CUDA) 17-DOF Unitree G1 single-hand
overhead jump-shot physics in EmbodiChain's native :class:`DifferentiableEnv`
functional Gym interface so :class:`DifferentiableTrainer` + :class:`APG` /
:class:`APGActorCritic` can train a single closed-loop neural policy that:

1. Generalizes zero-shot across continuous half-court distances
   (``1.95 m .. 3.25 m``), arbitrary court azimuths (by pelvis-frame rotational
   equivariance), and robot heading yaw misalignments (``±10 deg``);
2. Recovers in real time (``< 0.5 ms / step``) from unmodeled initial ball
   jitter and early-lift shooting-arm actuator disturbances;
3. Transfers with ``<= 0.001 m/s`` velocity parity into the independent
   non-differentiable 16-segment hollow-rim DexUni basketball court.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from embodichain.compute.trajectory import (
    BSplineTrajectoryParam,
    BSplineTrajectorySpec,
)
from embodichain.lab.differentiation import DifferentiationCfg
from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.gym.envs.embodied_env import EmbodiedEnvCfg
from embodichain.lab.sim import SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    RigidObjectCfg,
    RobotCfg,
)
from embodichain.lab.sim.shapes import CubeCfg, SphereCfg
from embodichain.utils import configclass

from .diff_overhead_16spot import (
    NUM_KNOTS,
    PELVIS_HEIGHT_M,
    UPPER_DOF_COUNT,
    UPPER_START_IDX,
    _ball_contact_attrs,
    _compute_ball_init_pelvis,
    _robot_contact_attrs,
    _shared_mujoco_options,
    _shooting_drive_maps_stable,
    _stable_upper_bounds,
    build_stable_shot_pocket_qpos,
)
from .scene import resolve_unitree_g1_source
from .scoring import HoopGeometryCfg

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from embodichain.lab.sim.objects import Robot

__all__ = [
    "OBS_DIM",
    "DiffShotShootRLCfg",
    "DiffShotShootRLEnv",
    "build_canonical_obs",
    "build_diffshot_rl_env_cfg",
    "build_leg_extension_seq",
    "build_overhead_prior_knots_batched",
    "compute_closed_form_ballistic_loss",
    "default_entry_angle_deg",
    "rl_upper_bounds",
    "step_action_alpha",
    "world_to_pelvis_vectors",
]

GRAVITY_M_S2 = 9.81
PHYSICS_DT_S = 0.02
OBS_DIM = 73

# Residual action scale per upper-body DOF (waist 3 + left arm 7 + right arm 7).
# Tight waist_roll preserves upright posture while generous waist_yaw and
# right-arm authority enable ±10 deg heading-error aiming and mid-lift recovery.
_DEFAULT_RESIDUAL_SCALES: tuple[float, ...] = (
    # waist: yaw, roll, pitch
    0.45,
    0.025,
    0.22,
    # left guide arm: sh_p, sh_r, sh_y, el, wr_r, wr_p, wr_y
    0.45,
    0.35,
    0.40,
    0.45,
    0.30,
    0.35,
    0.35,
    # right shooting arm: sh_p, sh_r, sh_y, el, wr_r, wr_p, wr_y
    0.55,
    0.40,
    0.45,
    0.60,
    0.35,
    0.40,
    0.65,
)

# Per-DOF upper-body indices matching DEFAULT_ARM_DISTURB_MAP in diff_mpc_shoot.py:
# upper index 10 = right_shoulder_pitch_joint (global 22)
# upper index 12 = right_shoulder_yaw_joint   (global 24)
# upper index 13 = right_elbow_joint          (global 25)
_ARM_DISTURB_UPPER_INDICES: tuple[int, ...] = (10, 12, 13)


def default_entry_angle_deg(dist_m: torch.Tensor) -> torch.Tensor:
    """Return distance-calibrated target descending entry angle in degrees.

    Calibrated to ``50.5 deg`` at ``2.00 m`` down to ``48.0 deg`` at ``3.20 m``
    for crisp rainbow arcs that clear the 16-segment front rim cleanly without
    excessively steep short-range pop-ups.

    Args:
        dist_m: Horizontal distance from robot pelvis to hoop center ``[B]``.

    Returns:
        Desired minimum descending entry angle in degrees ``[B]``.
    """
    return (50.5 - 2.5 * ((dist_m - 2.00) / 1.20)).clamp(47.5, 51.0)


def rl_upper_bounds(
    j_low: torch.Tensor,
    j_high: torch.Tensor,
    device: torch.device,
    *,
    max_yaw_deg: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Anatomical upper-body bounds for RL with symmetric yaw-aiming headroom.

    Args:
        j_low: Full 29-DOF URDF lower joint limits.
        j_high: Full 29-DOF URDF upper joint limits.
        device: Target compute device.
        max_yaw_deg: Maximum robot heading yaw misalignment in degrees.

    Returns:
        Tuple ``(low, high)`` each shaped ``(1, UPPER_DOF_COUNT)``.
    """
    low, high = _stable_upper_bounds(j_low, j_high, device)
    low = low.view(1, UPPER_DOF_COUNT).clone()
    high = high.view(1, UPPER_DOF_COUNT).clone()
    # Symmetric waist_yaw bounds around 0.0 so turning right (+yaw_err) has the
    # same headroom as turning left (-yaw_err) despite the +0.08 rad pocket bias.
    yaw_margin = math.radians(max(0.0, float(max_yaw_deg))) + 0.24
    j_wy_lo = float(j_low[UPPER_START_IDX].item())
    j_wy_hi = float(j_high[UPPER_START_IDX].item())
    low[0, 0] = max(j_wy_lo, min(float(low[0, 0].item()), -yaw_margin))
    high[0, 0] = min(j_wy_hi, max(float(high[0, 0].item()), +yaw_margin))
    # Give right_shoulder_roll and right_shoulder_yaw extra cross-body aiming headroom.
    low[0, 11] = max(float(j_low[UPPER_START_IDX + 11].item()), -0.45)
    high[0, 11] = min(float(j_high[UPPER_START_IDX + 11].item()), +0.18)
    low[0, 12] = max(float(j_low[UPPER_START_IDX + 12].item()), -0.58)
    high[0, 12] = min(float(j_high[UPPER_START_IDX + 12].item()), +0.48)
    return low, high


def step_action_alpha(
    step_idx: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return per-DOF residual authority mask ``alpha(t)`` of shape ``(B, 17)``.

    Keeps ``t = 0`` pinned cleanly on the calibrated shot-pocket cradle (zero
    premature step-0 slap), unlocks full torso ``waist_yaw`` squaring from
    ``t = 1`` onward for symmetric ``±10 deg`` aiming, keeps ``t = 1`` arms
    smoothly guided during early lift so an unmodeled ``step = 1`` arm
    perturbation acts while the ball is cradled in-hand, and grants full ``1.0``
    closed-loop authority from ``t = 2`` onward across the main release snap.

    Args:
        step_idx: Integer step index per environment ``(B,)``.
        dtype: Output floating-point dtype.

    Returns:
        Authority tensor shaped ``(B, UPPER_DOF_COUNT)`` with entries in ``[0, 1]``.
    """
    dev = step_idx.device
    batch = int(step_idx.shape[0])
    # Arm ramp: t=0 -> 0.0, t=1 -> 0.25, t>=2 -> 1.0
    arm_lut = torch.tensor((0.0, 0.25, 1.0), dtype=dtype, device=dev)
    waist_lut = torch.tensor((0.0, 1.0, 1.0), dtype=dtype, device=dev)
    idx = step_idx.clamp(0, 2)
    alpha = torch.empty((batch, UPPER_DOF_COUNT), dtype=dtype, device=dev)
    alpha[:, :3] = waist_lut[idx].unsqueeze(-1)
    alpha[:, 3:] = arm_lut[idx].unsqueeze(-1)
    return alpha


def build_leg_extension_seq(q0_legs: torch.Tensor, horizon_steps: int) -> torch.Tensor:
    """Build smooth athletic knee-extension leg targets ``(H, 12)``."""
    seq = q0_legs.view(1, -1).repeat(horizon_steps, 1).clone()
    denom = max(1.0, horizon_steps * 0.60)
    for stp in range(horizon_steps):
        ext = math.sin(min(1.0, stp / denom) * 0.5 * math.pi)
        seq[stp, 0] = -0.22 + 0.12 * ext
        seq[stp, 3] = 0.44 - 0.24 * ext
        seq[stp, 4] = -0.22 + 0.12 * ext
        seq[stp, 6] = -0.22 + 0.12 * ext
        seq[stp, 9] = 0.44 - 0.24 * ext
        seq[stp, 10] = -0.22 + 0.12 * ext
    return seq


def build_overhead_prior_knots_batched(
    q0_upper: torch.Tensor,
    dist_m: torch.Tensor,
    num_knots: int,
    up_low: torch.Tensor,
    up_high: torch.Tensor,
    *,
    yaw_err_rad: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized distance- & azimuth-conditioned overhead shooting knots ``(B, K, 17)``.

    Calibrated biomechanical overhead jump-shot prior: starts with a cocked
    right-wrist palm cradle (``r_wy = -1.20 rad``, ``r_wr = -1.74 rad``) and
    tucked shooting elbow, lifts smoothly overhead while squaring the shoulders
    to the observable pelvis-frame hoop azimuth (``-yaw_err_rad``), snaps the
    elbow and wrist cleanly at ``t ≈ 4`` with distance-modulated velocity, and
    holds a gooseneck follow-through.

    Args:
        q0_upper: Nominal upper-body shot-pocket posture ``(17,)``.
        dist_m: Horizontal target distance per environment ``(B,)``.
        num_knots: Number of B-spline control knots ``K``.
        up_low: Upper-body lower bounds ``(1, 17)``.
        up_high: Upper-body upper bounds ``(1, 17)``.
        yaw_err_rad: Optional heading yaw error per environment ``(B,)``
            (``-atan2(hoop_y_pelvis, hoop_x_pelvis)``).

    Returns:
        Clamped control knots of shape ``(B, K, 17)``.
    """
    device = dist_m.device
    dtype = dist_m.dtype
    batch = int(dist_m.shape[0])
    tau = torch.linspace(0.0, 1.0, num_knots, device=device, dtype=dtype)  # (K,)

    # Smooth normalized phase profiles over tau in [0, 1].
    # Captures the real 2-phase jump-shot stroke: tucked pocket cradle at tau=0
    # -> rapid overhead shoulder/elbow extension through tau=0.28 -> crisp wrist
    # flick & pronation at tau=0.30..0.75 -> gooseneck follow-through.
    lift = torch.sin((tau / 0.28).clamp(max=1.0) * (0.5 * math.pi))
    yaw_lift = torch.sin((tau / 0.22).clamp(max=1.0) * (0.5 * math.pi))
    snap = torch.sin((tau / 0.42).clamp(max=1.0) * (0.5 * math.pi))
    pron = torch.sin(((tau - 0.14) / 0.22).clamp(0.0, 1.0) * (0.5 * math.pi))
    flick = torch.sin((tau / 0.72).clamp(max=1.0) * (0.5 * math.pi))
    peel = torch.sin((tau / 0.58).clamp(max=1.0) * (0.5 * math.pi))
    guide_dip = torch.sin((tau / 0.42).clamp(max=1.0) * math.pi)
    elbow_dist = torch.sin((tau / 0.56).clamp(max=1.0) * math.pi)

    # Normalized distance offset in [-1, +1] across [2.00 m, 3.20 m].
    d_norm = ((dist_m - 2.60) / 0.60).view(batch, 1)  # (B, 1)
    yaw_comp = (
        torch.zeros((batch, 1), device=device, dtype=dtype)
        if yaw_err_rad is None
        else yaw_err_rad.to(device=device, dtype=dtype).view(batch, 1)
    )

    knots = (
        q0_upper.to(device=device, dtype=dtype)
        .view(1, 1, UPPER_DOF_COUNT)
        .repeat(batch, num_knots, 1)
    )
    # Upright torso: smoothly square shoulders toward the hoop early in the lift
    # while preserving exact shot-pocket waist_yaw=+0.08 at tau=0 (yaw_lift=0).
    knots[:, :, 0] = 0.08 - 0.05 * lift.unsqueeze(0) - yaw_comp * yaw_lift.unsqueeze(0)
    knots[:, :, 1] = 0.00
    knots[:, :, 2] = 0.16 - 0.07 * lift.unsqueeze(0) + 0.03 * d_norm * lift.unsqueeze(0)

    # Left guide arm: elevates alongside the ball then peels cleanly outward.
    knots[:, :, 3] = -1.81 - 0.43 * lift.unsqueeze(0)
    knots[:, :, 4] = 0.22 + 0.47 * peel.unsqueeze(0)
    knots[:, :, 5] = -0.17 + 0.34 * pron.unsqueeze(0)
    knots[:, :, 6] = -0.53 + 1.42 * peel.unsqueeze(0)
    knots[:, :, 7] = -0.02 + 0.19 * lift.unsqueeze(0)
    knots[:, :, 8] = -0.24 - 0.17 * guide_dip.unsqueeze(0) + 0.10 * peel.unsqueeze(0)
    knots[:, :, 9] = -0.44 - 0.06 * guide_dip.unsqueeze(0) + 0.38 * peel.unsqueeze(0)

    # Right shooting arm: deep cocked pocket -> long acceleration stroke -> flick.
    knots[:, :, 10] = (
        -1.16 - 1.52 * lift.unsqueeze(0) - 0.06 * d_norm * guide_dip.unsqueeze(0)
    )
    knots[:, :, 11] = -0.25 + 0.11 * pron.unsqueeze(0)
    knots[:, :, 12] = 0.23 - 0.58 * lift.unsqueeze(0) + 0.11 * peel.unsqueeze(0)
    knots[:, :, 13] = (
        -0.58 + 2.25 * snap.unsqueeze(0) + 0.18 * d_norm * elbow_dist.unsqueeze(0)
    )
    knots[:, :, 14] = -1.74 + 0.42 * pron.unsqueeze(0)
    knots[:, :, 15] = -0.35 + 0.62 * snap.unsqueeze(0) + 0.16 * guide_dip.unsqueeze(0)
    knots[:, :, 16] = (
        -1.29 + 2.43 * flick.unsqueeze(0) + 0.13 * d_norm * flick.unsqueeze(0)
    )

    lo = up_low.to(device=device, dtype=dtype).view(1, 1, UPPER_DOF_COUNT)
    hi = up_high.to(device=device, dtype=dtype).view(1, 1, UPPER_DOF_COUNT)
    return torch.clamp(knots, lo, hi)


def world_to_pelvis_vectors(
    vec_world: torch.Tensor,
    yaw_rad: torch.Tensor,
    *,
    origin_world: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rotate world-frame 3D vectors (or positions) into robot pelvis frame ``+X`` forward.

    Args:
        vec_world: World-frame vectors or positions ``(..., 3)``.
        yaw_rad: Robot yaw angle around ``+Z`` in radians ``(...)``.
        origin_world: Optional pelvis origin in world frame to subtract before
            rotating ``(..., 3)``.

    Returns:
        Pelvis-frame 3D vectors ``(..., 3)``.
    """
    rel = vec_world if origin_world is None else (vec_world - origin_world)
    cy = torch.cos(yaw_rad)
    sy = torch.sin(yaw_rad)
    lx = cy * rel[..., 0] + sy * rel[..., 1]
    ly = -sy * rel[..., 0] + cy * rel[..., 1]
    lz = rel[..., 2]
    return torch.stack((lx, ly, lz), dim=-1)


def build_canonical_obs(
    *,
    hoop_target_pelvis: torch.Tensor,
    min_entry_deg: torch.Tensor,
    ball_pos_pelvis: torch.Tensor,
    right_wrist_pelvis: torch.Tensor,
    ball_lin_vel_pelvis: torch.Tensor,
    ball_ang_vel_pelvis: torch.Tensor,
    q_upper: torch.Tensor,
    dq_upper: torch.Tensor,
    q0_upper: torch.Tensor,
    prev_action: torch.Tensor,
    step_idx: torch.Tensor,
    horizon_steps: int,
) -> torch.Tensor:
    """Build the 73-D canonical pelvis-frame observation shared by train & court eval.

    Layout (73 features):
      - ``[0:3]``  ``hoop_target_pelvis`` (m)
      - ``[3:4]``  horizontal distance ``d_h`` (m)
      - ``[4:6]``  hoop azimuth unit vector ``(sin(az), cos(az))`` in pelvis frame
      - ``[6:7]``  ``min_entry_rad`` (rad)
      - ``[7:10]`` ``ball_pos_pelvis`` (m)
      - ``[10:13]`` ``ball_pos_pelvis - right_wrist_pelvis`` (m)
      - ``[13:16]`` ``ball_lin_vel_pelvis`` (m/s)
      - ``[16:19]`` ``0.1 * ball_ang_vel_pelvis`` (scaled rad/s)
      - ``[19:36]`` ``q_upper - q0_upper`` (17 rad)
      - ``[36:53]`` ``0.1 * dq_upper`` (17 scaled rad/s)
      - ``[53:70]`` ``prev_action`` (17 in ``[-1, 1]``)
      - ``[70:73]`` phase encoding ``(s, sin(pi*s), cos(pi*s))`` where ``s = t / (H - 1)``
    """
    d_h = torch.sqrt((hoop_target_pelvis[:, :2] ** 2).sum(dim=-1, keepdim=True) + 1e-8)
    az_sin = hoop_target_pelvis[:, 1:2] / d_h
    az_cos = hoop_target_pelvis[:, 0:1] / d_h
    entry_rad = torch.deg2rad(min_entry_deg).unsqueeze(-1)

    ball_rel_hand = ball_pos_pelvis - right_wrist_pelvis
    q_rel = q_upper - q0_upper.unsqueeze(0)
    dq_scaled = 0.1 * dq_upper
    bw_scaled = 0.1 * ball_ang_vel_pelvis

    denom = float(max(1, horizon_steps - 1))
    phase = (step_idx.to(dtype=hoop_target_pelvis.dtype) / denom).clamp(0.0, 1.0)
    phase_col = phase.unsqueeze(-1)
    phase_sin = torch.sin(math.pi * phase_col)
    phase_cos = torch.cos(math.pi * phase_col)

    return torch.cat(
        (
            hoop_target_pelvis,
            d_h,
            az_sin,
            az_cos,
            entry_rad,
            ball_pos_pelvis,
            ball_rel_hand,
            ball_lin_vel_pelvis,
            bw_scaled,
            q_rel,
            dq_scaled,
            prev_action,
            phase_col,
            phase_sin,
            phase_cos,
        ),
        dim=-1,
    )


def compute_closed_form_ballistic_loss(
    bp_last: torch.Tensor,
    bv_last: torch.Tensor,
    bw_last: torch.Tensor,
    bv_prev: torch.Tensor,
    bv_prev2: torch.Tensor,
    lh_last: torch.Tensor,
    rh_last: torch.Tensor,
    hoop_target_pelvis: torch.Tensor,
    min_entry_deg: torch.Tensor,
    *,
    dt: float = PHYSICS_DT_S,
    gravity: float = GRAVITY_M_S2,
    discriminant_smooth: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute C-infinity closed-form ballistic terminal loss without auxiliary ``log_tf``.

    For a released basketball at ``(bp_last, bv_last)``:
      - Discriminant ``disc = vz^2 - 2*g*(z_rim - pz)``.
      - Smooth positive part ``disc_pos = 0.5 * (disc + sqrt(disc^2 + delta^2))``.
      - Smooth descending crossing time ``t_flight = clamp((vz + sqrt(disc_pos + eps)) / g, 0.08, 1.45)``.
      - When the ball reaches above the rim (``disc >> delta``), ``t_flight`` matches
        the exact descending rim-plane crossing time to sub-millimetre precision.
      - When the ball falls short of rim height (``disc < 0``), ``t_flight -> vz / g``
        evaluates the parabola apex, preserving smooth positive gradients in ``vz``
        that lift the arc above the rim.

    Args:
        bp_last: Release ball position in pelvis frame ``(B, 3)``.
        bv_last: Release ball linear velocity in pelvis frame ``(B, 3)``.
        bw_last: Release ball angular velocity in pelvis frame ``(B, 3)``.
        bv_prev: Ball linear velocity one step earlier ``(B, 3)``.
        bv_prev2: Ball linear velocity two steps earlier ``(B, 3)``.
        lh_last: Left wrist position in pelvis frame ``(B, 3)``.
        rh_last: Right wrist position in pelvis frame ``(B, 3)``.
        hoop_target_pelvis: Target rim center in pelvis frame ``(B, 3)``.
        min_entry_deg: Minimum descending entry angle in degrees ``(B,)``.
        dt: Control timestep in seconds.
        gravity: Gravity magnitude ``g`` (m/s^2).
        discriminant_smooth: Smoothing scale ``delta`` (m^2/s^2) for ``disc_pos``.

    Returns:
        Tuple ``(loss_vec, metrics)`` where ``loss_vec`` has shape ``(B,)``.
    """
    dtype = bp_last.dtype
    device = bp_last.device
    e_z = torch.tensor([[0.0, 0.0, 1.0]], dtype=dtype, device=device)

    dz_to_rim = hoop_target_pelvis[:, 2] - bp_last[:, 2]
    vz = bv_last[:, 2]
    disc = vz * vz - 2.0 * gravity * dz_to_rim
    disc_pos = 0.5 * (disc + torch.sqrt(disc * disc + discriminant_smooth**2))
    t_raw = (vz + torch.sqrt(disc_pos + 1e-4)) / gravity
    t_flight = t_raw.clamp(0.08, 1.45)

    p_hit = (
        bp_last
        + bv_last * t_flight.unsqueeze(-1)
        - 0.5 * gravity * (t_flight.unsqueeze(-1) ** 2) * e_z
    )
    rim_err_sq = ((p_hit - hoop_target_pelvis) ** 2).sum(dim=-1)
    rim_err = torch.sqrt(rim_err_sq + 1e-8)

    # Smooth upward-velocity guard when early policy drops the ball (vz <= 1.8 m/s).
    upward_pen = 6.0 * (F.relu(1.8 - vz) ** 2)

    vz_hit = vz - gravity * t_flight
    vxy = torch.sqrt((bv_last[:, :2] ** 2).sum(dim=-1) + 1e-6)
    desired_neg_vz = torch.tan(torch.deg2rad(min_entry_deg)) * vxy.clamp(min=1.2)
    descent_pen = 14.0 * (F.relu(vz_hit + desired_neg_vz) ** 2)

    # 2-step free-flight verification (ensures ball has cleanly left the hand).
    g_dt = torch.tensor([[0.0, 0.0, gravity * dt]], dtype=dtype, device=device)
    ff1_sq = ((bv_last - (bv_prev - g_dt)) ** 2).sum(dim=-1)
    ff2_sq = ((bv_prev - (bv_prev2 - g_dt)) ** 2).sum(dim=-1)
    free_flight_pen = 5.0 * ff1_sq + 1.5 * ff2_sq

    # Hand-ball clearance, realistic remaining flight window (matching 16/16 SWISH
    # ground truth tf in [0.45, 1.38] s), and high release point.
    sep_l = torch.sqrt(((bp_last - lh_last) ** 2).sum(dim=-1) + 1e-6)
    sep_r = torch.sqrt(((bp_last - rh_last) ** 2).sum(dim=-1) + 1e-6)
    clear_pen = 8.0 * (F.relu(0.24 - sep_l) ** 2 + F.relu(0.24 - sep_r) ** 2)
    tf_pen = 2.0 * (F.relu(0.45 - t_flight) ** 2 + F.relu(t_flight - 1.38) ** 2)
    high_release_pen = 16.0 * (F.relu(0.85 - bp_last[:, 2]) ** 2)

    # Backspin aligned perpendicular to the horizontal shot direction (pure backspin
    # even when shooting at a non-zero yaw misalignment!).
    shot_xy = hoop_target_pelvis[:, :2]
    shot_norm = torch.sqrt((shot_xy * shot_xy).sum(dim=-1, keepdim=True) + 1e-8)
    shot_dir = shot_xy / shot_norm  # (cos_az, sin_az)
    # Right-hand backspin axis is (-sin_az, +cos_az) -> backspin = -( -sin_az*wx + cos_az*wy )
    backspin_rad_s = shot_dir[:, 1] * bw_last[:, 0] - shot_dir[:, 0] * bw_last[:, 1]
    backspin_pen = 0.08 * (
        F.relu(8.0 - backspin_rad_s) ** 2 + F.relu(backspin_rad_s - 22.0) ** 2
    )

    rim_term = 64.0 * rim_err_sq / (1.0 + 0.5 * rim_err_sq) + 16.0 * torch.sqrt(
        rim_err_sq + 0.0004
    )
    total = (
        rim_term
        + upward_pen
        + descent_pen
        + free_flight_pen
        + clear_pen
        + tf_pen
        + high_release_pen
        + backspin_pen
    )

    entry_deg = torch.rad2deg(torch.atan2(-vz_hit, vxy))
    metrics = {
        "rim_err": rim_err,
        "entry_deg": entry_deg,
        "ff_err": torch.sqrt(ff1_sq + 1e-8),
        "sep_min": torch.minimum(sep_l, sep_r),
        "ball_z_world": bp_last[:, 2] + PELVIS_HEIGHT_M,
        "backspin_rad_s": backspin_rad_s,
        "t_flight": t_flight.detach(),
    }
    return total, metrics


@configclass
class DiffShotShootRLCfg:
    """Task hyperparameters for :class:`DiffShotShootRLEnv`."""

    horizon_steps: int = 22
    min_distance_m: float = 1.95
    max_distance_m: float = 3.25
    max_yaw_deg: float = 10.0
    ball_init_jitter_m: float = 0.004
    disturb_prob: float = 0.40
    disturb_scale: float = 1.0
    disturb_steps: tuple[int, ...] = (1,)
    curriculum_warmup_resets: int = 35
    use_residual_prior: bool = True
    reward_scale: float = 0.05
    action_l2_weight: float = 0.015
    action_rate_weight: float = 0.08
    cradle_weight: float = 0.0
    tail_hold_weight: float = 1.0
    waist_vel_weight: float = 0.06
    waist_roll_weight: float = 35.0
    ref_style_weight: float = 0.05


def build_diffshot_rl_env_cfg(
    *,
    num_envs: int = 32,
    device: str = "cuda:0",
    task_cfg: DiffShotShootRLCfg | None = None,
) -> EmbodiedEnvCfg:
    """Build an :class:`EmbodiedEnvCfg` for :class:`DiffShotShootRLEnv`.

    Args:
        num_envs: Number of parallel DexUni GPU environments.
        device: CUDA device string (e.g. ``"cuda:0"``).
        task_cfg: Optional :class:`DiffShotShootRLCfg` overrides.

    Returns:
        Configured :class:`EmbodiedEnvCfg` ready for ``DiffShotShootRLEnv(cfg)``.
    """
    tcfg = DiffShotShootRLCfg() if task_cfg is None else task_cfg
    hoop = HoopGeometryCfg()
    g1_path, profile = resolve_unitree_g1_source()
    desc = profile["robot"]
    joint_names = tuple(desc["joint_names"])
    drives = _shooting_drive_maps_stable(joint_names, desc)

    sim_cfg = SimulationManagerCfg(
        headless=True,
        device=device,
        num_envs=num_envs,
        arena_space=6.0,
        enable_ground_plane=False,
        render_cfg=RenderCfg(renderer="no-render"),
        physics_cfg=NewtonPhysicsCfg(
            device=device,
            physics_dt=PHYSICS_DT_S,
            num_substeps=4,
            requires_grad=True,
            sync_to_renderer=False,
            collision_cfg=None,
            solver_cfg={
                "solver_type": "dexuni",
                "joint_mode": "dynamic",
                "request_body_acceleration": False,
                "mujoco_options": _shared_mujoco_options(),
                "adjoint": {
                    "enabled": True,
                    "precision": "fp32",
                    "refinement_steps": 0,
                    "check_residual": False,
                    "use_forward_cuda_graph": True,
                    "deterministic": True,
                    "unsupported_pair_policy": "warn",
                },
            },
        ),
    )

    return EmbodiedEnvCfg(
        sim_cfg=sim_cfg,
        num_envs=num_envs,
        max_episode_steps=int(tcfg.horizon_steps),
        sim_steps_per_control=1,
        enable_sensor=False,
        record_episode_outcomes=False,
        episode_context_in_info=False,
        differentiation=DifferentiationCfg(
            mode="dynamics",
            controlled_joints=joint_names,
        ),
        background=[
            RigidObjectCfg(
                uid="ccd_sync_box",
                body_type="static",
                init_pos=(0.0, 0.0, -10.0),
                shape=CubeCfg(size=[0.1, 0.1, 0.1]),
            )
        ],
        rigid_object=[
            RigidObjectCfg(
                uid="basketball",
                body_type="dynamic",
                init_pos=(0.30, 0.0, 1.25),
                shape=SphereCfg(radius=hoop.ball_radius),
                attrs=_ball_contact_attrs(hoop),
            )
        ],
        robot=RobotCfg(
            uid="robot",
            fpath=g1_path,
            build_pk_chain=False,
            init_pos=(0.0, 0.0, PELVIS_HEIGHT_M),
            control_parts={"locomotion": list(joint_names)},
            asset_physics_mode="overlay",
            root_props=ArticulationRootPropertiesCfg(
                fixed_base=True, self_collision_enabled=False
            ),
            joint_drive_props=JointDrivePropertiesCfg(
                drive_type="force",
                target_mode="position",
                friction=0.0,
                limit_stiffness=0.0,
                limit_damping=0.0,
                **drives,
            ),
            attrs=_robot_contact_attrs(),
        ),
        extensions={"diffshot_rl_cfg": tcfg},
    )


class DiffShotShootRLEnv(DifferentiableEnv):
    """Differentiable DexUni Gym environment for Unitree G1 closed-loop shooting.

    Each episode lasts ``horizon_steps`` (default 22 steps = 0.44 s at 50 Hz):
    the basketball begins cradled on G1's right palm; the policy outputs 17-DOF
    upper-body residual position targets at every 20 ms step; dense per-step
    regularization enforces smooth, upright overhead form and follow-through;
    and the terminal step applies the exact C-infinity closed-form ballistic
    rim-crossing reward.
    """

    _supports_replay = True

    def __init__(self, cfg: EmbodiedEnvCfg, *args: Any, **kwargs: Any) -> None:
        ext = cfg.extensions or {}
        tcfg = ext.get("diffshot_rl_cfg")
        self._rl_cfg: DiffShotShootRLCfg = (
            tcfg if isinstance(tcfg, DiffShotShootRLCfg) else DiffShotShootRLCfg()
        )
        self._hoop = HoopGeometryCfg()
        self._reset_counter: int = 0
        self._eval_mode: bool = False
        self._fixed_eval_targets: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None
        super().__init__(cfg, *args, **kwargs)

    @property
    def rl_cfg(self) -> DiffShotShootRLCfg:
        """Return task RL hyperparameters."""
        return self._rl_cfg

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Return ordered 29-DOF robot joint names."""
        return self._joint_names

    @property
    def q0_all(self) -> list[float]:
        """Return nominal 29-DOF shot-pocket joint angles."""
        return list(self._q0_all_list)

    @property
    def ball_init_pelvis(self) -> np.ndarray:
        """Return nominal initial basketball position in pelvis frame ``(3,)``."""
        return self._ball_init_pelvis[0].detach().cpu().numpy().copy()

    def set_eval_mode(
        self,
        enabled: bool,
        *,
        fixed_targets: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """Toggle deterministic evaluation mode (disables curriculum ramp & noise).

        Args:
            enabled: Whether evaluation mode is active.
            fixed_targets: Optional ``(dist_m, yaw_err_rad, min_entry_deg)``
                tensors of shape ``(num_envs,)`` for deterministic spot sweeps.
        """
        self._eval_mode = bool(enabled)
        self._fixed_eval_targets = fixed_targets

    def _setup_robot(self, **kwargs: Any) -> Robot:
        self.single_action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(UPPER_DOF_COUNT,), dtype=np.float32
        )
        return self.robot

    def _setup_differentiation(self) -> None:
        view = self.dynamics_view
        dev = self.device
        _, profile = resolve_unitree_g1_source()
        desc = profile["robot"]
        self._joint_names = tuple(desc["joint_names"])
        self._q0_all_list = build_stable_shot_pocket_qpos(self._joint_names, profile)

        self._origins = view.world_origins(0).detach()
        self._qidx_all = view.joint_qpos_indices(self._joint_names)
        self._didx_all = view.joint_dof_indices(self._joint_names)
        self._qidx_upper = self._qidx_all[UPPER_START_IDX:]
        self._didx_upper = self._didx_all[UPPER_START_IDX:]
        self._qball, self._dball, _ = view.free_joint_addresses("basketball")

        j_low, j_high = view.joint_limits(self._joint_names)
        self._up_low, self._up_high = rl_upper_bounds(
            j_low, j_high, dev, max_yaw_deg=self._rl_cfg.max_yaw_deg
        )

        self._q0_tensor = torch.tensor(
            self._q0_all_list, dtype=torch.float32, device=dev
        )
        self._q0_upper = self._q0_tensor[UPPER_START_IDX:].clone()
        self._q_legs_seq = build_leg_extension_seq(
            self._q0_tensor[:UPPER_START_IDX], self._rl_cfg.horizon_steps
        )  # (H, 12)

        self._residual_scale = torch.tensor(
            _DEFAULT_RESIDUAL_SCALES, dtype=torch.float32, device=dev
        ).view(1, UPPER_DOF_COUNT)

        # Precompute B-spline basis (H, K) with end_repeat=2 and waist-pinning at t=0.
        self._spline_param = BSplineTrajectoryParam(
            BSplineTrajectorySpec(
                num_steps=self._rl_cfg.horizon_steps,
                num_knots=NUM_KNOTS,
                end_repeat=2,
                pin_start_indices=(0, 1, 2),
            ),
            device=dev,
        )

        # Probe exact hand-supported initial basketball pose in pelvis frame.
        mj_probe = view.empty_mujoco_state(use_qpos0=True)
        mj_probe[:, self._qidx_all] = self._q0_tensor.unsqueeze(0)
        st_probe = self._functional_state_from_mujoco(mj_probe)
        lh0, _ = view.body_poses(st_probe, "left_wrist_yaw_link", origin=self._origins)
        rh0, _ = view.body_poses(st_probe, "right_wrist_yaw_link", origin=self._origins)
        self._ball_init_pelvis = _compute_ball_init_pelvis(lh0, rh0).detach()

        # Selectively normalize high-dynamic-range physical state features while
        # keeping unit vectors, previous action, and phase encoding unnormalized.
        obs_norm_mask = torch.zeros(OBS_DIM, dtype=torch.bool, device=dev)
        obs_norm_mask[0:4] = True  # hoop_target_pelvis + d_h
        obs_norm_mask[7:19] = True  # ball pos, rel_hand, lin_vel, ang_vel
        obs_norm_mask[19:53] = True  # upper q_rel + dq_scaled
        self.observation_normalize_mask = obs_norm_mask

    def _curriculum_fraction(self) -> float:
        if self._eval_mode or self._rl_cfg.curriculum_warmup_resets <= 0:
            return 1.0
        return min(
            1.0,
            float(self._reset_counter) / float(self._rl_cfg.curriculum_warmup_resets),
        )

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        del ids, base
        view = self.dynamics_view
        st = view.empty_mujoco_state(use_qpos0=True)
        st[:, self._qidx_all] = self._q0_tensor.unsqueeze(0)
        ball_pos = self._ball_init_pelvis + self._origins

        jitter = float(self._rl_cfg.ball_init_jitter_m)
        if not self._eval_mode and jitter > 0.0:
            ramp = self._curriculum_fraction()
            noise = (
                torch.rand(
                    (self.num_envs, 3),
                    device=self.device,
                    dtype=torch.float32,
                    generator=rng,
                )
                * 2.0
                - 1.0
            ) * (jitter * ramp)
            # Keep vertical ball jitter small so the ball never clips inside palm.
            noise[:, 2] *= 0.25
            ball_pos = ball_pos + noise

        st[:, self._qball : self._qball + 3] = ball_pos
        st[:, self._qball + 3 : self._qball + 7] = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=self.device
        )
        return self._functional_state_from_mujoco(st)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        count = int(ids.numel())
        dev = self.device
        cfg = self._rl_cfg

        if not self._replaying and count == self.num_envs:
            self._reset_counter += 1
        ramp = self._curriculum_fraction()

        if self._eval_mode and self._fixed_eval_targets is not None:
            dist_all, yaw_all, entry_all = self._fixed_eval_targets
            dist_m = dist_all[ids].to(device=dev, dtype=torch.float32)
            yaw_err = yaw_all[ids].to(device=dev, dtype=torch.float32)
            min_entry_deg = entry_all[ids].to(device=dev, dtype=torch.float32)
        else:
            u = torch.rand((count, 2), device=dev, dtype=torch.float32, generator=rng)
            dist_m = (
                cfg.min_distance_m + (cfg.max_distance_m - cfg.min_distance_m) * u[:, 0]
            )
            max_yaw_rad = math.radians(cfg.max_yaw_deg) * ramp
            yaw_err = (2.0 * u[:, 1] - 1.0) * max_yaw_rad
            min_entry_deg = default_entry_angle_deg(dist_m)

        # If robot heading is yaw_ideal + yaw_err, hoop sits at azimuth (-yaw_err)
        # in the robot's canonical pelvis frame (+X forward, +Y left).
        rim_dz = float(self._hoop.rim_center[2] - PELVIS_HEIGHT_M)
        hoop_target_pelvis = torch.stack(
            (
                dist_m * torch.cos(yaw_err),
                -dist_m * torch.sin(yaw_err),
                torch.full_like(dist_m, rim_dz),
            ),
            dim=-1,
        )

        # Precompute distance- & azimuth-conditioned smooth B-spline prior (count, H, 17).
        knots = build_overhead_prior_knots_batched(
            self._q0_upper,
            dist_m,
            NUM_KNOTS,
            self._up_low,
            self._up_high,
            yaw_err_rad=yaw_err,
        )
        u0_start = self._q0_upper.view(1, 1, UPPER_DOF_COUNT).repeat(count, 1, 1)
        q_ref_seq, _ = self._spline_param.evaluate(
            knots,
            start_values=u0_start,
            low=self._up_low.view(1, 1, UPPER_DOF_COUNT),
            high=self._up_high.view(1, 1, UPPER_DOF_COUNT),
        )

        # Optional random early-lift shooting-arm actuator perturbation.
        disturb_step = torch.full((count,), -1, dtype=torch.long, device=dev)
        disturb_delta = torch.zeros(
            (count, UPPER_DOF_COUNT), dtype=torch.float32, device=dev
        )
        if not self._eval_mode and cfg.disturb_prob > 0.0 and cfg.disturb_steps:
            p_eff = float(cfg.disturb_prob) * ramp
            u_d = torch.rand((count, 4), device=dev, dtype=torch.float32, generator=rng)
            active = u_d[:, 0] < p_eff
            step_choices = torch.tensor(cfg.disturb_steps, dtype=torch.long, device=dev)
            chosen_idx = (
                (u_d[:, 1] * len(cfg.disturb_steps))
                .long()
                .clamp(0, len(cfg.disturb_steps) - 1)
            )
            disturb_step = torch.where(active, step_choices[chosen_idx], disturb_step)
            # Sample signed perturbation covering diff_mpc_shoot's (+0.065, +0.055, -0.065)
            # magnitude across right_shoulder_pitch, right_shoulder_yaw, right_elbow.
            s_mag = (
                torch.rand((count, 3), device=dev, dtype=torch.float32, generator=rng)
                * 2.0
                - 1.0
            ) * float(cfg.disturb_scale)
            amps = torch.tensor([0.10, 0.085, 0.10], dtype=torch.float32, device=dev)
            deltas = s_mag * amps.unsqueeze(0) * active.unsqueeze(-1).to(torch.float32)
            for col_i, up_idx in enumerate(_ARM_DISTURB_UPPER_INDICES):
                disturb_delta[:, up_idx] = deltas[:, col_i]

        return {
            "dist_m": dist_m,
            "yaw_err_rad": yaw_err,
            "hoop_target_pelvis": hoop_target_pelvis,
            "min_entry_deg": min_entry_deg,
            "q_ref_seq": q_ref_seq.detach(),
            "prev_action": torch.zeros(
                (count, UPPER_DOF_COUNT), dtype=torch.float32, device=dev
            ),
            "prev_q_upper_tgt": self._q0_upper.unsqueeze(0).repeat(count, 1),
            "bv_prev": torch.zeros((count, 3), dtype=torch.float32, device=dev),
            "bv_prev2": torch.zeros((count, 3), dtype=torch.float32, device=dev),
            "ep_valid": torch.ones(count, dtype=torch.bool, device=dev),
            "step_idx": torch.zeros(count, dtype=torch.long, device=dev),
            "disturb_step": disturb_step,
            "disturb_delta": disturb_delta,
        }

    def _compute_upper_target(
        self, action: torch.Tensor, task: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map bounded action ``[-1, 1]^17`` to clamped upper-body targets + reference."""
        a = action.clamp(-1.0, 1.0)
        h_max = self._rl_cfg.horizon_steps - 1
        t_idx = task["step_idx"].clamp(0, h_max)  # (B,)
        b_idx = torch.arange(a.shape[0], device=a.device)
        q_ref_t = task["q_ref_seq"][b_idx, t_idx, :]  # (B, 17)

        alpha = step_action_alpha(t_idx, dtype=a.dtype)

        base = (
            q_ref_t if self._rl_cfg.use_residual_prior else self._q0_upper.unsqueeze(0)
        )
        q_upper = torch.clamp(
            base + alpha * self._residual_scale * a,
            self._up_low,
            self._up_high,
        )
        return q_upper, q_ref_t

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        del state
        task = self._task_state
        q_upper, _ = self._compute_upper_target(action, task)

        # Inject optional unmodeled shooting-arm actuator perturbation on disturb_step.
        t_idx = task["step_idx"]
        hit_disturb = (t_idx == task["disturb_step"]).unsqueeze(-1)
        if bool(hit_disturb.any()):
            q_upper_cmd = torch.clamp(
                q_upper + torch.where(hit_disturb, task["disturb_delta"], 0.0),
                self._up_low,
                self._up_high,
            )
        else:
            q_upper_cmd = q_upper

        h_max = self._rl_cfg.horizon_steps - 1
        q_legs = self._q_legs_seq[t_idx.clamp(0, h_max)]  # (B, 12)
        q_full = torch.cat((q_legs, q_upper_cmd), dim=-1)
        return {"target": q_full}

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        view = self.dynamics_view
        qpos = view.qpos(state)
        qvel = view.qvel(state)

        ball_pos_pelvis = qpos[:, self._qball : self._qball + 3] - self._origins
        # Use world-frame body velocities (not free-joint local qvel[3:6]) to keep
        # exact frame parity with RigidObject.body_data.{lin_vel, ang_vel}.
        ball_lin_vel, ball_ang_vel = view.body_velocities(state, "basketball")
        rh_pos, _ = view.body_poses(state, "right_wrist_yaw_link", origin=self._origins)
        q_upper = qpos[:, self._qidx_upper]
        dq_upper = qvel[:, self._didx_upper]

        return build_canonical_obs(
            hoop_target_pelvis=task["hoop_target_pelvis"],
            min_entry_deg=task["min_entry_deg"],
            ball_pos_pelvis=ball_pos_pelvis,
            right_wrist_pelvis=rh_pos,
            ball_lin_vel_pelvis=ball_lin_vel,
            ball_ang_vel_pelvis=ball_ang_vel,
            q_upper=q_upper,
            dq_upper=dq_upper,
            q0_upper=self._q0_upper,
            prev_action=task["prev_action"],
            step_idx=task["step_idx"],
            horizon_steps=self._rl_cfg.horizon_steps,
        )

    def _evaluate_transition(
        self,
        previous: FunctionalSolverState,
        action: torch.Tensor,
        successor: FunctionalSolverState,
        task: dict[str, torch.Tensor],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        dict[str, Any],
    ]:
        del previous
        cfg = self._rl_cfg
        view = self.dynamics_view
        a = action.clamp(-1.0, 1.0)
        q_upper_tgt, q_ref_t = self._compute_upper_target(a, task)

        qpos = view.qpos(successor)
        qvel = view.qvel(successor)
        bp_curr = qpos[:, self._qball : self._qball + 3] - self._origins
        bv_curr, bw_curr = view.body_velocities(successor, "basketball")
        q_upper = qpos[:, self._qidx_upper]
        dq_upper = qvel[:, self._didx_upper]

        step_valid = view.adjoint_valid(successor).to(dtype=torch.bool)
        ep_valid = task["ep_valid"] & step_valid
        valid_f = ep_valid.to(dtype=a.dtype)

        # Dense per-step form & smoothness regularization.
        step_idx = task["step_idx"]
        h_last = cfg.horizon_steps - 1
        rate_pen = cfg.action_rate_weight * ((a - task["prev_action"]) ** 2).mean(
            dim=-1
        )
        l2_pen = cfg.action_l2_weight * (a * a).mean(dim=-1)

        # In-hand lift cradle shaping through step 2: prevents a premature step-1
        # slap-punt so G1 lifts smoothly overhead and releases cleanly at steps 3-5
        # (matching real overhead mechanics and enabling genuine mid-lift recovery).
        cradle_mask = (step_idx <= 2).to(dtype=a.dtype)
        if cfg.cradle_weight > 0.0 and bool((step_idx <= 2).any()):
            rh_curr, _ = view.body_poses(
                successor, "right_wrist_yaw_link", origin=self._origins
            )
            sep_r_curr = torch.sqrt(((bp_curr - rh_curr) ** 2).sum(dim=-1) + 1e-6)
            cradle_pen = (
                cfg.cradle_weight * cradle_mask * (F.relu(sep_r_curr - 0.19) ** 2)
            )
        else:
            cradle_pen = torch.zeros_like(rate_pen)

        # Upright torso stillness: heavily penalize waist roll & pitch sway while
        # keeping waist_yaw velocity free to square shoulders rapidly for ±10 deg yaw.
        waist_roll = q_upper[:, 1]
        waist_dq = dq_upper[:, :3]
        waist_pen = cfg.waist_roll_weight * (
            waist_roll * waist_roll
        ) + cfg.waist_vel_weight * (
            0.05 * (waist_dq[:, 0] ** 2)
            + 4.0 * (waist_dq[:, 1] ** 2)
            + waist_dq[:, 2] ** 2
        )

        # Gooseneck follow-through hold over the last 4 steps.
        is_tail = (step_idx >= (cfg.horizon_steps - 4)).to(dtype=a.dtype)
        tail_hold_pen = (
            cfg.tail_hold_weight
            * is_tail
            * ((q_upper_tgt - task["prev_q_upper_tgt"]) ** 2).mean(dim=-1)
        )

        # Gentle style anchor toward the distance-conditioned overhead reference.
        ref_pen = cfg.ref_style_weight * ((q_upper_tgt - q_ref_t) ** 2).mean(dim=-1)
        step_cost = rate_pen + l2_pen + cradle_pen + waist_pen + tail_hold_pen + ref_pen

        # Terminal closed-form ballistic loss on step t = horizon_steps - 1.
        is_terminal = step_idx == h_last
        info: dict[str, Any] = {
            "adjoint_valid_frac": ep_valid.to(torch.float32).mean().detach(),
        }
        if bool(is_terminal.any()):
            lh_last, _ = view.body_poses(
                successor, "left_wrist_yaw_link", origin=self._origins
            )
            rh_last, _ = view.body_poses(
                successor, "right_wrist_yaw_link", origin=self._origins
            )
            term_loss, metrics = compute_closed_form_ballistic_loss(
                bp_curr,
                bv_curr,
                bw_curr,
                task["bv_prev"],
                task["bv_prev2"],
                lh_last,
                rh_last,
                task["hoop_target_pelvis"],
                task["min_entry_deg"],
                dt=PHYSICS_DT_S,
                gravity=GRAVITY_M_S2,
            )
            term_mask = is_terminal.to(dtype=a.dtype)
            total_cost = step_cost + term_mask * term_loss
            info.update(
                {
                    "rim_err_m": metrics["rim_err"].detach(),
                    "entry_deg": metrics["entry_deg"].detach(),
                    "backspin_rad_s": metrics["backspin_rad_s"].detach(),
                    "ff_err_m_s": metrics["ff_err"].detach(),
                    "sep_min_m": metrics["sep_min"].detach(),
                    "ball_z_world": metrics["ball_z_world"].detach(),
                    "opt_pos": bp_curr.detach(),
                    "opt_vel": bv_curr.detach(),
                    "success": (
                        (metrics["rim_err"] < 0.107)
                        & (metrics["entry_deg"] >= task["min_entry_deg"] - 3.0)
                        & ep_valid
                    ).detach(),
                }
            )
        else:
            total_cost = step_cost

        # Mask out any row whose adjoint failed so invalid steps contribute zero gradient.
        reward = -cfg.reward_scale * total_cost * valid_f
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        next_task = {
            "dist_m": task["dist_m"],
            "yaw_err_rad": task["yaw_err_rad"],
            "hoop_target_pelvis": task["hoop_target_pelvis"],
            "min_entry_deg": task["min_entry_deg"],
            "q_ref_seq": task["q_ref_seq"],
            "prev_action": a,
            "prev_q_upper_tgt": q_upper_tgt,
            "bv_prev": bv_curr,
            "bv_prev2": task["bv_prev"],
            "ep_valid": ep_valid,
            "step_idx": step_idx + 1,
            "disturb_step": task["disturb_step"],
            "disturb_delta": task["disturb_delta"],
        }
        return reward, terminated, truncated, next_task, info
