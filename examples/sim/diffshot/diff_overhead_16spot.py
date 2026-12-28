# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers.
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

"""16-spot simultaneous differentiable optimization for rock-steady overhead jump shots.

Scales the validated v2 asymmetric 17-DOF single-hand overhead shooting
formulation (pinned upright waist, end-clamped cubic B-spline follow-through
hold, heavily damped waist PD paired with crisp right-arm shooting authority,
and per-env NaN-safe gradient guarding) across 16 half-court spots
(``2.00 m .. 3.20 m``, ``-62 deg .. +62 deg``) in one batched DexSim 0.7.1+
DexUni GPU analytic adjoint pass, recording physical 16-segment hollow-rim
DexUni rollouts across optimization snapshots for the Director's Cut demo.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

from embodichain.compute.trajectory import (
    BSplineTrajectoryParam,
    BSplineTrajectorySpec,
    knot_hold_penalty,
    knot_smoothness_penalty,
    trajectory_velocity_penalty,
)
from embodichain.lab.differentiation import DifferentiationCfg
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    MassPropertiesCfg,
    NewtonCollisionPropertiesCfg,
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    RobotCfg,
)
from embodichain.lab.sim.diff import (
    BatchedOptGuardCfg,
    DifferentiableDynamicsSession,
    DifferentiableRollout,
    DifferentiableTrajOptCfg,
    DifferentiableTrajectoryOptimizer,
    TrajOptProblem,
    verify_trajectory_parity,
)
from embodichain.lab.sim.sensors import ContactSensorCfg
from embodichain.lab.sim.shapes import CubeCfg, PlaneCfg, SphereCfg

from .scene import (
    DiffShotSceneCfg,
    build_backboard_cfg,
    build_hoop_rim_cfg,
    make_g1_posture_qpos,
    resolve_unitree_g1_source,
)
from .scoring import (
    HoopGeometryCfg,
    SHOT_TYPE_BANK,
    SHOT_TYPE_NONE,
    SHOT_TYPE_RIM_IN,
    SHOT_TYPE_SWISH,
    ShotScoreTracker,
    compute_min_rim_clearance_m,
)

__all__ = [
    "DiffShotSpot",
    "OVERHEAD_16_SPOTS",
    "PELVIS_HEIGHT_M",
    "UPPER_START_IDX",
    "build_stable_shot_pocket_qpos",
    "replay_and_record_overhead_16spots",
    "run_overhead_16spot_optimization",
]

PELVIS_HEIGHT_M = 0.80
UPPER_START_IDX = 12
UPPER_DOF_COUNT = 17  # indices 12..28 inclusive
NUM_KNOTS = 8  # [uk_0..uk_7, uk_7, uk_7] end-clamped cubic B-spline


@dataclass(frozen=True)
class DiffShotSpot:
    """One court shooting spot relative to the regulation hoop."""

    label: str
    distance_m: float
    azimuth_deg: float
    lateral_aim_offset_m: float = 0.0
    entry_angle_deg: float = 48.0


def _shared_mujoco_options() -> dict[str, Any]:
    """MuJoCo-Warp solver options shared verbatim by optimizer and court replay.

    Uses ``cone="elliptic"`` so hand-ball friction is rotationally invariant
    across all court azimuth angles (giving ``< 3e-4 m/s`` velocity parity
    between robot-local optimization and full rotated court replay).
    """
    return {
        "njmax": 512,
        "nconmax": 128,
        "integrator": "implicitfast",
        "solver": "newton",
        "cone": "elliptic",
        "separate_worlds": True,
        "use_mujoco_contacts": True,
        "update_data_interval": 1,
        "iterations": 35,
        "ls_iterations": 18,
    }


def _robot_contact_attrs() -> RigidBodyPhysicsCfg:
    """High-priority damped hand-ball contact properties shared by opt & replay."""
    return RigidBodyPhysicsCfg(
        collision_props=NewtonCollisionPropertiesCfg(condim=4, priority=2),
        material_props=NewtonRigidBodyMaterialCfg(
            dynamic_friction=1.25,
            torsional_friction=0.03,
            rolling_friction=0.004,
            solref=(0.015, 0.90),
            solimp=(0.95, 0.99, 0.001, 0.5, 2.0),
            solmix=10.0,
        ),
    )


def _ball_contact_attrs(hoop: HoopGeometryCfg) -> RigidBodyPhysicsCfg:
    """Priority-1 basketball contact properties shared by opt & court replay.

    Robot hands (priority 2) override hand-ball contact with damped grip;
    floor/rim/backboard (priority 0) inherit basketball's lively ``solref=(0.015, 0.225)``.
    """
    return RigidBodyPhysicsCfg(
        mass_props=MassPropertiesCfg(mass=hoop.ball_mass),
        collision_props=NewtonCollisionPropertiesCfg(condim=4, priority=1),
        material_props=NewtonRigidBodyMaterialCfg(
            dynamic_friction=1.05,
            torsional_friction=0.02,
            rolling_friction=0.002,
            solref=(0.015, 0.225),
            solimp=(0.95, 0.99, 0.001, 0.5, 2.0),
            solmix=10.0,
        ),
    )


def _shooting_drive_maps(
    joint_names: tuple[str, ...], desc: dict[str, Any]
) -> dict[str, dict[str, float]]:
    """Shared base PD drive properties used identically in optimization and court replay."""
    kp_base = dict(zip(joint_names, map(float, desc["stiffness"])))
    kd_base = dict(zip(joint_names, map(float, desc["damping"])))
    arm_base = dict(zip(joint_names, map(float, desc["armature"])))
    eff_base = dict(zip(joint_names, map(float, desc["effort_limit"])))
    vel_base = dict(zip(joint_names, map(float, desc["velocity_limit"])))

    stiffness: dict[str, float] = {}
    damping: dict[str, float] = {}
    max_effort: dict[str, float] = {}
    for idx, n in enumerate(joint_names):
        if idx < UPPER_START_IDX:
            stiffness[n] = kp_base[n] * 2.5
            damping[n] = kd_base[n] * 2.0
            max_effort[n] = eff_base[n]
        elif idx < 15:
            stiffness[n] = 240.0
            damping[n] = 5.5
            max_effort[n] = 200.0
        elif "shoulder_pitch" in n or "elbow" in n:
            stiffness[n] = 240.0
            damping[n] = 3.8
            max_effort[n] = 160.0
        elif "shoulder" in n:
            stiffness[n] = 140.0
            damping[n] = 3.5
            max_effort[n] = 100.0
        else:
            stiffness[n] = 80.0
            damping[n] = 1.8
            max_effort[n] = 50.0

    return {
        "stiffness": stiffness,
        "damping": damping,
        "armature": arm_base,
        "max_effort": max_effort,
        "max_velocity": vel_base,
    }


_SHOT_LABELS = {
    SHOT_TYPE_NONE: "MISS",
    SHOT_TYPE_SWISH: "SWISH",
    SHOT_TYPE_RIM_IN: "RIM-IN",
    SHOT_TYPE_BANK: "BANK SHOT",
}

# 16 half-court spots within the single-hand overhead power envelope (2.00m..3.20m, -62..+62 deg)
OVERHEAD_16_SPOTS: tuple[DiffShotSpot, ...] = (
    # Inner mid-range tier (8 spots, left -> right)
    DiffShotSpot("L-Baseline (2.25m, +62 deg)", 2.25, 62.0, 0.0, 50.0),
    DiffShotSpot("L-ShortWing (2.05m, +46 deg)", 2.05, 46.0, 0.0, 50.5),
    DiffShotSpot("L-MidWing (2.35m, +32 deg)", 2.35, 32.0, 0.0, 49.5),
    DiffShotSpot("L-Elbow (2.15m, +16 deg)", 2.15, 16.0, 0.0, 50.0),
    DiffShotSpot("Free-Throw (2.00m, 0 deg)", 2.00, 0.0, 0.0, 50.5),
    DiffShotSpot("R-Elbow (2.20m, -16 deg)", 2.20, -16.0, 0.0, 50.0),
    DiffShotSpot("R-MidWing (2.40m, -34 deg)", 2.40, -34.0, 0.0, 49.0),
    DiffShotSpot("R-Baseline (2.25m, -62 deg)", 2.25, -62.0, 0.0, 50.0),
    # Outer perimeter tier (8 spots, left -> right)
    DiffShotSpot("L-DeepCorner (2.75m, +56 deg)", 2.75, 56.0, 0.0, 48.0),
    DiffShotSpot("L-DeepWing (2.95m, +40 deg)", 2.95, 40.0, 0.0, 47.5),
    DiffShotSpot("L-Slot (3.10m, +22 deg)", 3.10, 22.0, 0.0, 47.0),
    DiffShotSpot("Top-Key L (3.20m, +6 deg)", 3.20, 6.0, 0.0, 46.8),
    DiffShotSpot("Top-Key R (3.15m, -8 deg)", 3.15, -8.0, 0.0, 47.0),
    DiffShotSpot("R-Slot (3.05m, -24 deg)", 3.05, -24.0, 0.0, 47.2),
    DiffShotSpot("R-DeepWing (2.90m, -40 deg)", 2.90, -40.0, 0.0, 47.5),
    DiffShotSpot("R-DeepCorner (2.75m, -56 deg)", 2.75, -56.0, 0.0, 48.0),
)


def build_stable_shot_pocket_qpos(
    joint_names: tuple[str, ...], profile: dict[str, Any]
) -> list[float]:
    """Upright athletic overhead shooting set-point with minimal torso lean."""
    q = dict(
        zip(joint_names, make_g1_posture_qpos(joint_names, "standing", profile=profile))
    )
    q.update(
        {
            # Athletic ready stance (knees softly bent, feet planted cleanly)
            "left_hip_pitch_joint": -0.22,
            "right_hip_pitch_joint": -0.22,
            "left_knee_joint": 0.44,
            "right_knee_joint": 0.44,
            "left_ankle_pitch_joint": -0.22,
            "right_ankle_pitch_joint": -0.22,
            # Rock-steady upright torso
            "waist_yaw_joint": 0.08,
            "waist_roll_joint": 0.00,
            "waist_pitch_joint": 0.16,
            # Left guide hand: lateral stabilization beside the ball (+Y)
            "left_shoulder_pitch_joint": -1.28,
            "left_shoulder_roll_joint": 0.20,
            "left_shoulder_yaw_joint": 0.22,
            "left_elbow_joint": -0.30,
            "left_wrist_roll_joint": 0.15,
            "left_wrist_pitch_joint": -0.10,
            "left_wrist_yaw_joint": -0.15,
            # Right shooting arm: elbow tucked under, palm supinated face-up
            "right_shoulder_pitch_joint": -1.12,
            "right_shoulder_roll_joint": -0.05,
            "right_shoulder_yaw_joint": -0.04,
            "right_elbow_joint": -0.35,
            "right_wrist_roll_joint": -1.52,
            "right_wrist_pitch_joint": 0.00,
            "right_wrist_yaw_joint": -0.65,
        }
    )
    return [float(q[n]) for n in joint_names]


def _stable_upper_bounds(
    j_low: torch.Tensor, j_high: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tight anatomical upper-body bounds preventing torso wobble and arm hyperextension."""
    bio_low = torch.tensor(
        [
            -0.08,
            -0.04,
            -0.08,
            -2.35,
            +0.12,
            -0.20,
            -0.55,
            -0.45,
            -0.45,
            -0.55,
            -2.68,
            -0.25,
            -0.35,
            -0.60,
            -1.75,
            -0.40,
            -1.35,
        ],
        dtype=torch.float32,
        device=device,
    )
    bio_high = torch.tensor(
        [
            +0.16,
            +0.04,
            +0.20,
            -0.80,
            +0.70,
            +0.45,
            +1.15,
            +0.45,
            +0.40,
            +0.45,
            -0.80,
            +0.12,
            +0.28,
            +1.68,
            -1.25,
            +0.40,
            +1.45,
        ],
        dtype=torch.float32,
        device=device,
    )
    low = torch.maximum(j_low[UPPER_START_IDX:], bio_low).view(1, 1, UPPER_DOF_COUNT)
    high = torch.minimum(j_high[UPPER_START_IDX:], bio_high).view(1, 1, UPPER_DOF_COUNT)
    return low, high


def _build_stable_warmstart_knots(
    q0_tensor: torch.Tensor,
    spots: tuple[DiffShotSpot, ...],
    num_knots: int,
    device: torch.device,
) -> torch.Tensor:
    """Build asymmetric overhead shooting warm-start knots ``(B, K, 17)`` with upright torso."""
    num_envs = len(spots)
    u0 = q0_tensor[UPPER_START_IDX:].clone()
    knots = u0.view(1, 1, UPPER_DOF_COUNT).repeat(num_envs, num_knots, 1).clone()
    tau = torch.linspace(0.0, 1.0, num_knots, device=device)

    for b, spot in enumerate(spots):
        dist_scale = 0.92 + 0.16 * ((spot.distance_m - 2.05) / 1.10)
        for k in range(num_knots):
            s = float(tau[k].item())
            lift = math.sin(min(1.0, s / 0.45) * 0.5 * math.pi)
            snap = math.sin(min(1.0, s / 0.45) * 0.5 * math.pi) ** 1.05
            flick = math.sin(min(1.0, max(0.0, (s - 0.26) / 0.36)) * 0.5 * math.pi)
            guide_lift = math.sin(min(1.0, s / 0.42) * 0.5 * math.pi)
            peel = max(0.0, min(1.0, (s - 0.24) / 0.26))

            # Rock-steady upright torso
            knots[b, k, 0] = 0.08 - 0.06 * lift
            knots[b, k, 1] = 0.00
            knots[b, k, 2] = 0.16 - 0.20 * lift

            # Left guide arm: rides smoothly up beside ball, then peels gently to +Y & holds
            knots[b, k, 3] = -1.28 - 0.78 * guide_lift
            knots[b, k, 4] = 0.20 + 0.45 * peel
            knots[b, k, 5] = 0.22 + 0.10 * guide_lift
            knots[b, k, 6] = -0.30 + 0.85 * guide_lift
            knots[b, k, 7] = 0.15
            knots[b, k, 8] = -0.10 + 0.15 * peel
            knots[b, k, 9] = -0.15 + 0.30 * peel

            # Right shooting arm: crisp upward overhead push + clean gooseneck hold
            knots[b, k, 10] = -1.12 - 1.48 * dist_scale * lift
            knots[b, k, 11] = -0.05 - 0.04 * lift
            knots[b, k, 12] = -0.04 - 0.04 * lift
            knots[b, k, 13] = -0.35 + 1.85 * dist_scale * snap
            knots[b, k, 14] = -1.52
            knots[b, k, 15] = 0.00
            knots[b, k, 16] = -0.65 + 1.80 * flick
    return knots


def _shooting_drive_maps_stable(
    joint_names: tuple[str, ...], desc: dict[str, Any]
) -> dict[str, dict[str, float]]:
    """Heavily damped waist PD + crisp shooting-arm PD (identical between opt & validate)."""
    maps = _shooting_drive_maps(joint_names, desc)
    for n in joint_names:
        if "waist" in n:
            maps["stiffness"][n] = 220.0
            maps["damping"][n] = 10.0
            maps["max_effort"][n] = 100.0
        elif n in ("right_shoulder_pitch_joint", "right_elbow_joint"):
            maps["stiffness"][n] = 310.0
            maps["damping"][n] = 4.2
            maps["max_effort"][n] = 240.0
        elif n == "right_wrist_yaw_joint":
            maps["stiffness"][n] = 110.0
            maps["damping"][n] = 2.0
            maps["max_effort"][n] = 65.0
        elif n == "right_wrist_roll_joint":
            maps["stiffness"][n] = 120.0
            maps["damping"][n] = 2.5
            maps["max_effort"][n] = 65.0
    return maps


def _compute_ball_init_pelvis(lh0: torch.Tensor, rh0: torch.Tensor) -> torch.Tensor:
    bx = rh0[:, 0:1] + 0.025
    by = rh0[:, 1:2] + 0.032
    bz = rh0[:, 2:3] + 0.142
    return torch.cat([bx, by, bz], dim=-1)


def _compute_stable_overhead_loss(
    bp_last: torch.Tensor,
    bv_last: torch.Tensor,
    bw_last: torch.Tensor,
    bv_prev: torch.Tensor,
    bv_prev2: torch.Tensor,
    lh_last: torch.Tensor,
    rh_last: torch.Tensor,
    hoop_target_pelvis: torch.Tensor,
    entry_angles_deg: torch.Tensor,
    t_flight: torch.Tensor,
    up_traj: torch.Tensor,
    uk_eff: torch.Tensor,
    uk_ref: torch.Tensor,
    u0_q: torch.Tensor,
    *,
    dt: float = 0.02,
    gravity: float = 9.81,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Rim accuracy + rock-steady upright torso + smooth follow-through hold loss."""
    e_z = torch.tensor([[0.0, 0.0, 1.0]], dtype=bp_last.dtype, device=bp_last.device)
    p_hit = (
        bp_last
        + bv_last * t_flight.unsqueeze(-1)
        - 0.5 * gravity * (t_flight.unsqueeze(-1) ** 2) * e_z
    )
    rim_err_sq = ((p_hit - hoop_target_pelvis) ** 2).sum(dim=-1)
    rim_err = torch.sqrt(rim_err_sq + 1e-8)

    vz_hit = bv_last[:, 2] - gravity * t_flight
    vxy = torch.sqrt((bv_last[:, :2] ** 2).sum(dim=-1) + 1e-6)
    desired_neg_vz = torch.tan(torch.deg2rad(entry_angles_deg)) * vxy.clamp(min=1.2)
    descent_pen = torch.relu(vz_hit + desired_neg_vz) ** 2

    g_dt = torch.tensor(
        [[0.0, 0.0, gravity * dt]], dtype=bp_last.dtype, device=bp_last.device
    )
    ff1_sq = ((bv_last - (bv_prev - g_dt)) ** 2).sum(dim=-1)
    ff2_sq = ((bv_prev - (bv_prev2 - g_dt)) ** 2).sum(dim=-1)
    free_flight_pen = 5.0 * ff1_sq + 1.5 * ff2_sq

    sep_l = torch.sqrt(((bp_last - lh_last) ** 2).sum(dim=-1) + 1e-6)
    sep_r = torch.sqrt(((bp_last - rh_last) ** 2).sum(dim=-1) + 1e-6)
    clear_pen = 8.0 * (torch.relu(0.24 - sep_l) ** 2 + torch.relu(0.24 - sep_r) ** 2)
    tf_pen = 2.0 * (torch.relu(0.52 - t_flight) ** 2 + torch.relu(t_flight - 1.38) ** 2)

    high_release_pen = 16.0 * (torch.relu(0.85 - bp_last[:, 2]) ** 2)

    backspin_rad_s = -bw_last[:, 1]
    backspin_pen = 0.08 * (
        torch.relu(8.0 - backspin_rad_s) ** 2 + torch.relu(backspin_rad_s - 22.0) ** 2
    )

    waist_vel_weights = torch.tensor(
        [1.0, 8.0, 2.0], dtype=up_traj.dtype, device=up_traj.device
    )
    waist_vel_pen = 0.08 * trajectory_velocity_penalty(
        up_traj[:, :, :3], dt, weights=waist_vel_weights
    )
    start_pen = 0.55 * ((uk_eff[:, 0, 3:] - u0_q[:, 0, 3:]) ** 2).sum(dim=-1)
    hold_pen = 3.0 * knot_hold_penalty(uk_eff, tail_knots=3)
    smooth_pen = 0.035 * knot_smoothness_penalty(uk_eff)

    w_ch = torch.tensor(
        [
            2.0,
            8.0,
            2.0,
            0.40,
            0.45,
            0.50,
            0.40,
            0.60,
            0.50,
            0.50,
            0.12,
            0.45,
            0.45,
            0.12,
            0.85,
            0.60,
            0.12,
        ],
        dtype=uk_eff.dtype,
        device=uk_eff.device,
    ).view(1, 1, UPPER_DOF_COUNT)
    style_pen = 0.35 * (w_ch * (uk_eff - uk_ref) ** 2).mean(dim=(1, 2))

    rim_term = 48.0 * rim_err_sq / (1.0 + 0.5 * rim_err_sq) + 7.5 * torch.sqrt(
        rim_err_sq + 0.0025
    )
    total = (
        rim_term
        + 5.0 * descent_pen
        + free_flight_pen
        + clear_pen
        + tf_pen
        + high_release_pen
        + backspin_pen
        + waist_vel_pen
        + start_pen
        + hold_pen
        + smooth_pen
        + style_pen
    )

    entry_deg = torch.rad2deg(torch.atan2(-vz_hit, vxy))
    metrics = {
        "rim_err": rim_err,
        "entry_deg": entry_deg,
        "ff_err": torch.sqrt(ff1_sq + 1e-8),
        "sep_min": torch.minimum(sep_l, sep_r),
        "ball_z_world": bp_last[:, 2] + PELVIS_HEIGHT_M,
        "backspin_rad_s": backspin_rad_s,
        "waist_roll_span_deg": torch.rad2deg(
            up_traj[:, :, 1].max(dim=1).values - up_traj[:, :, 1].min(dim=1).values
        ),
        "waist_pitch_span_deg": torch.rad2deg(
            up_traj[:, :, 2].max(dim=1).values - up_traj[:, :, 2].min(dim=1).values
        ),
        "t_flight": t_flight.detach(),
    }
    return total, metrics


def _rank_repair_spot(
    row: dict[str, Any], *, opt_valid: bool = True
) -> tuple[int, float]:
    """Rank a spot replay outcome for repair selection (lower is better)."""
    if not opt_valid:
        return (3, float("inf"))
    dr = row.get("crossing_radial_error_m")
    if row.get("shot_type") == "SWISH":
        return (0, float(dr) if dr is not None else float("inf"))
    if row.get("scored"):
        return (1, float(dr) if dr is not None else float("inf"))
    min_d = row.get("min_rim_dist_m")
    return (2, float(min_d) if min_d is not None else float("inf"))


def run_overhead_16spot_optimization(
    spots: tuple[DiffShotSpot, ...] = OVERHEAD_16_SPOTS,
    *,
    num_iters: int = 180,
    horizon_steps: int = 22,
    lr: float = 0.025,
    snapshot_iters: tuple[int, ...] = (0, 15, 35, 70, 115, 179),
    warmstart_jitter_std: float = 0.0,
    seed: int = 42,
    check_fd: bool = False,
    output_dir: Path,
) -> dict[str, Any]:
    """Optimize 16 diverse half-court overhead jump shots simultaneously via DexUni adjoint."""
    if horizon_steps < 3:
        raise ValueError(
            f"horizon_steps must be >= 3 to evaluate tail_states=3, got {horizon_steps}."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    hoop = HoopGeometryCfg()
    num_envs = len(spots)
    g1_path, profile = resolve_unitree_g1_source()
    desc = profile["robot"]
    joint_names = tuple(desc["joint_names"])
    q0_all = build_stable_shot_pocket_qpos(joint_names, profile)
    drives = _shooting_drive_maps_stable(joint_names, desc)

    hoop_targets = [
        [
            spot.distance_m,
            spot.lateral_aim_offset_m,
            hoop.rim_center[2] - PELVIS_HEIGHT_M,
        ]
        for spot in spots
    ]
    entry_angles_list = [spot.entry_angle_deg for spot in spots]

    snap_set = sorted({min(num_iters - 1, max(0, int(s))) for s in snapshot_iters})
    if (num_iters - 1) not in snap_set:
        snap_set.append(num_iters - 1)

    sim_cfg = SimulationManagerCfg(
        headless=True,
        device="cuda:0",
        num_envs=num_envs,
        arena_space=6.0,
        enable_ground_plane=False,
        render_cfg=RenderCfg(renderer="no-render"),
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=0.02,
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

    t0 = time.perf_counter()
    with SimulationManager(sim_cfg) as sim:
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="ccd_sync_box",
                body_type="static",
                init_pos=(0.0, 0.0, -10.0),
                shape=CubeCfg(size=[0.1, 0.1, 0.1]),
            )
        )
        sim.add_robot(
            RobotCfg(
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
            )
        )
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="basketball",
                body_type="dynamic",
                init_pos=(0.30, 0.0, 1.25),
                shape=SphereCfg(radius=hoop.ball_radius),
                attrs=_ball_contact_attrs(hoop),
            )
        )
        sim.prepare()
        session = DifferentiableDynamicsSession(
            sim,
            DifferentiationCfg(mode="dynamics", controlled_joints=joint_names),
            intervals=1,
        )
        view = session.dynamics_view
        device = view.device
        origins = view.world_origins(0)
        qidx_all = view.joint_qpos_indices(joint_names)
        qball, dball, _ = view.free_joint_addresses("basketball")
        j_low, j_high = view.joint_limits(joint_names)
        up_low, up_high = _stable_upper_bounds(j_low, j_high, device)

        q0_tensor = torch.tensor(q0_all, dtype=torch.float32, device=device)
        u0_q = (
            q0_tensor[UPPER_START_IDX:]
            .view(1, 1, UPPER_DOF_COUNT)
            .repeat(num_envs, 1, 1)
        )

        # Smooth athletic knee extension (0.44 -> 0.20) synced with overhead shot rise
        q_legs_seq = (
            q0_tensor[:UPPER_START_IDX]
            .view(1, 1, -1)
            .repeat(num_envs, horizon_steps, 1)
        )
        for stp in range(horizon_steps):
            ext = math.sin(min(1.0, stp / max(1, horizon_steps * 0.60)) * 0.5 * math.pi)
            q_legs_seq[:, stp, 0] = -0.22 + 0.12 * ext
            q_legs_seq[:, stp, 3] = 0.44 - 0.24 * ext
            q_legs_seq[:, stp, 4] = -0.22 + 0.12 * ext
            q_legs_seq[:, stp, 6] = -0.22 + 0.12 * ext
            q_legs_seq[:, stp, 9] = 0.44 - 0.24 * ext
            q_legs_seq[:, stp, 10] = -0.22 + 0.12 * ext

        mj_init = view.empty_mujoco_state(use_qpos0=True)
        mj_init[:, qidx_all] = q0_tensor.unsqueeze(0)
        st_probe = session.state_from_mujoco(mj_init)
        lh0, _ = view.body_poses(st_probe, "left_wrist_yaw_link", origin=origins)
        rh0, _ = view.body_poses(st_probe, "right_wrist_yaw_link", origin=origins)
        ball_init_pelvis = _compute_ball_init_pelvis(lh0, rh0)
        mj_init[:, qball : qball + 3] = ball_init_pelvis + origins
        mj_init[:, qball + 3 : qball + 7] = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]], device=device
        )
        initial_state = session.state_from_mujoco(mj_init)

        hoop_target_pelvis = torch.tensor(
            hoop_targets, dtype=torch.float32, device=device
        )
        entry_angles = torch.tensor(
            entry_angles_list, dtype=torch.float32, device=device
        )
        spline_param = BSplineTrajectoryParam(
            BSplineTrajectorySpec(
                num_steps=horizon_steps,
                num_knots=NUM_KNOTS,
                start_repeat=2,
                end_repeat=2,
                pin_start_indices=(0, 1, 2),
            ),
            device=device,
        )

        uk_ref = _build_stable_warmstart_knots(q0_tensor, spots, NUM_KNOTS, device)
        uk_ref = torch.clamp(uk_ref, up_low, up_high).detach()
        u_init = uk_ref.clone()
        if warmstart_jitter_std > 0.0:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            noise = torch.randn(u_init.shape, generator=gen, dtype=torch.float32).to(
                device
            ) * float(warmstart_jitter_std)
            noise[:, 0, :] = 0.0
            noise[:, :, :3] = 0.0
            u_init = torch.clamp(u_init + noise, up_low, up_high)

        init_tf = torch.tensor(
            [0.74 + 0.14 * ((s.distance_m - 2.05) / 1.10) for s in spots],
            dtype=torch.float32,
            device=device,
        )

        def _decode(
            u_knots: torch.Tensor,
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            up_traj, uk_eff = spline_param.evaluate(
                u_knots, start_values=u0_q, low=up_low, high=up_high
            )
            return torch.cat([q_legs_seq, up_traj], dim=-1), (up_traj, uk_eff)

        def _evaluate(
            rollout: DifferentiableRollout,
            decoded_aux: tuple[torch.Tensor, torch.Tensor],
            aux_vars: dict[str, torch.Tensor],
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            up_traj, uk_eff = decoded_aux
            st_prev2, st_prev, st_last = rollout.states
            bp_last = view.qpos(st_last)[:, qball : qball + 3] - origins
            bv_prev2 = view.qvel(st_prev2)[:, dball : dball + 3]
            bv_prev = view.qvel(st_prev)[:, dball : dball + 3]
            bv_last = view.qvel(st_last)[:, dball : dball + 3]
            _, bw_last = view.body_velocities(st_last, "basketball")
            lh_last, _ = view.body_poses(st_last, "left_wrist_yaw_link", origin=origins)
            rh_last, _ = view.body_poses(
                st_last, "right_wrist_yaw_link", origin=origins
            )
            t_flight = torch.exp(aux_vars["log_tf"]).clamp(0.48, 1.42)
            loss_vec, metrics = _compute_stable_overhead_loss(
                bp_last,
                bv_last,
                bw_last,
                bv_prev,
                bv_prev2,
                lh_last,
                rh_last,
                hoop_target_pelvis,
                entry_angles,
                t_flight,
                up_traj,
                uk_eff,
                uk_ref,
                u0_q,
            )
            metrics["opt_pos"] = bp_last.detach()
            metrics["opt_vel"] = bv_last.detach()
            return loss_vec, metrics

        opt_cfg = DifferentiableTrajOptCfg(
            num_iters=num_iters,
            lr=lr,
            aux_lr_scale=0.55,
            lr_schedule="cosine",
            eta_min_scale=0.04,
            snapshot_iters=tuple(snap_set),
            tail_states=3,
            guard=BatchedOptGuardCfg(
                max_grad_norm=2.2,
                aux_grad_clip=1.5,
                rollback_on_invalid=True,
                rollback_after_iter=12,
                rollback_metric_key="rim_err",
                rollback_abs_threshold=2.2,
                rollback_delta_threshold=0.7,
            ),
        )
        problem = TrajOptProblem(
            initial_state=initial_state,
            initial_params=u_init,
            decode_controls=_decode,
            evaluate_rollout=_evaluate,
            param_low=up_low,
            param_high=up_high,
            aux_params={"log_tf": torch.log(init_tf)},
            aux_bounds={"log_tf": (math.log(0.48), math.log(1.42))},
            history_metric_keys=("rim_err",),
        )

        def _log_progress(
            it: int, metrics: dict[str, torch.Tensor], _best_loss: torch.Tensor
        ) -> None:
            if it % 15 == 0 or it == num_iters - 1:
                cur_cm = [
                    round(100.0 * float(x), 1)
                    for x in metrics["rim_err"].detach().cpu()
                ]
                max_roll = float(metrics["waist_roll_span_deg"].detach().max().item())
                mean_spin = float(metrics["backspin_rad_s"].detach().mean().item())
                print(
                    f"[16-spot overhead v2 iter {it:3d}/{num_iters}] "
                    f"cur_cm min={min(cur_cm):.1f} mean={sum(cur_cm)/len(cur_cm):.1f} max={max(cur_cm):.1f} "
                    f"| max_roll={max_roll:.2f}deg | mean_spin={mean_spin:+.1f}rad/s ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

        res = DifferentiableTrajectoryOptimizer(session, opt_cfg).optimize(
            problem, on_iter=_log_progress
        )

        # Optional 1-DOF central finite-difference gradient check on shooting elbow knot
        fd_check: dict[str, float] | None = None
        if check_fd:
            fd_eps = 1.0e-3
            u_probe = u_init.detach().clone().requires_grad_(True)
            aux_probe = {"log_tf": torch.log(init_tf).detach().clone()}
            ctrl_p, aux_dec = _decode(u_probe)
            ro_p = session.rollout(initial_state, ctrl_p, tail_states=3)
            loss_p, _ = _evaluate(ro_p, aux_dec, aux_probe)
            g_analytic = float(
                torch.autograd.grad(loss_p[0], u_probe)[0][0, 3, 13].item()
            )
            with torch.no_grad():
                u_plus = u_init.detach().clone()
                u_plus[0, 3, 13] += fd_eps
                c_plus, d_plus = _decode(u_plus)
                l_plus, _ = _evaluate(
                    session.rollout(initial_state, c_plus, tail_states=3),
                    d_plus,
                    aux_probe,
                )
                u_minus = u_init.detach().clone()
                u_minus[0, 3, 13] -= fd_eps
                c_minus, d_minus = _decode(u_minus)
                l_minus, _ = _evaluate(
                    session.rollout(initial_state, c_minus, tail_states=3),
                    d_minus,
                    aux_probe,
                )
            g_fd = float((l_plus[0] - l_minus[0]).item() / (2.0 * fd_eps))
            rel = abs(1.0 - g_analytic / g_fd) if abs(g_fd) > 1e-8 else float("nan")
            fd_check = {
                "knot_index": 3,
                "upper_dof_index": 13,
                "eps_rad": fd_eps,
                "analytic_grad": g_analytic,
                "fd_grad": g_fd,
                "relative_difference": rel,
            }
            print(
                f"[FD CHECK spot 0 right_elbow knot 3] analytic={g_analytic:.6f} "
                f"fd={g_fd:.6f} rel_diff={rel * 100.0:.3f}%",
                flush=True,
            )

        valid_mask_np = res.valid_mask.detach().cpu().numpy().astype(bool)
        valid_count = int(valid_mask_np.sum())
        if valid_count < num_envs:
            print(
                f"[WARN] {num_envs - valid_count}/{num_envs} spots had no valid iteration "
                f"(valid_mask={valid_mask_np.tolist()}).",
                flush=True,
            )

        history = [
            {
                "iter": row["iter"],
                "rim_err_m": [round(float(x), 4) for x in row.get("rim_err", [])],
                "best_rim_err_m": [
                    round(float(x), 4) for x in row.get("best_rim_err", [])
                ],
            }
            for row in res.history
        ]
        elapsed = res.elapsed_s
        assert res.best_controls is not None and res.snapshot_controls is not None
        best_traj_np = res.best_controls.detach().cpu().numpy().astype(np.float32)
        snapshot_trajs_np = np.asarray(res.snapshot_controls, dtype=np.float32).copy()
        need_fallback = (
            (not bool(valid_mask_np.all()))
            or (not bool(np.isfinite(best_traj_np).all()))
            or (not bool(np.isfinite(snapshot_trajs_np).all()))
        )
        if need_fallback:
            with torch.no_grad():
                warm_ctrl, _ = _decode(u_init)
            warm_np = warm_ctrl.detach().cpu().numpy().astype(np.float32)
            bad_best = (~valid_mask_np) | (
                ~np.isfinite(best_traj_np).all(axis=(-2, -1))
            )
            if bool(bad_best.any()):
                best_traj_np[bad_best] = warm_np[bad_best]
            for s_i in range(snapshot_trajs_np.shape[0]):
                bad_snap = ~np.isfinite(snapshot_trajs_np[s_i]).all(axis=(-2, -1))
                if s_i == snapshot_trajs_np.shape[0] - 1:
                    bad_snap = bad_snap | (~valid_mask_np)
                if bool(bad_snap.any()):
                    snapshot_trajs_np[s_i, bad_snap] = warm_np[bad_snap]
        np.savez_compressed(
            output_dir / "level1_16spots.npz",
            q0_all=np.asarray(q0_all, dtype=np.float32),
            ball_init_pelvis=ball_init_pelvis[0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32),
            valid_mask=valid_mask_np,
            best_traj=best_traj_np,
            best_rim_err=res.best_metrics["rim_err"]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32),
            best_opt_pos=res.best_metrics["opt_pos"]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32),
            best_opt_vel=res.best_metrics["opt_vel"]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32),
            best_opt_spin=res.best_metrics["backspin_rad_s"]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32),
            snapshot_iters=np.asarray(res.snapshot_iters, dtype=np.int32),
            snapshot_trajs=snapshot_trajs_np,  # (S, N, H, 29)
        )
        meta: dict[str, Any] = {
            "shot_style": "overhead_jumpshot_v2",
            "spots": [s.__dict__ for s in spots],
            "joint_names": list(joint_names),
            "horizon_steps": horizon_steps,
            "num_iters": num_iters,
            "valid_count": valid_count,
            "valid_mask": valid_mask_np.tolist(),
            "optimization_time_s": round(elapsed, 2),
            "snapshot_iters": list(res.snapshot_iters),
            "fd_gradient_check": fd_check,
            "history": history,
        }
        (output_dir / "level1_16spots_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        print(
            f"[OVERHEAD 16-SPOT OPT DONE] {elapsed:.1f}s -> {output_dir / 'level1_16spots.npz'}",
            flush=True,
        )
        return meta


def replay_and_record_overhead_16spots(
    output_dir: Path,
    *,
    total_steps: int = 92,
) -> dict[str, Any]:
    """Validate all saved snapshots in the full 16-segment hollow-rim DexUni court and record rollouts."""
    npz = np.load(output_dir / "level1_16spots.npz", allow_pickle=False)
    meta = json.loads(
        (output_dir / "level1_16spots_meta.json").read_text(encoding="utf-8")
    )
    spots = tuple(DiffShotSpot(**s) for s in meta["spots"])
    joint_names = tuple(meta["joint_names"])
    q0_all = npz["q0_all"]
    ball_init_pelvis = npz["ball_init_pelvis"]
    opt_vel = npz["best_opt_vel"]
    snapshot_iters = npz["snapshot_iters"].tolist()
    snapshot_trajs = npz["snapshot_trajs"]  # (S, N, H, 29)
    num_snaps, num_envs, horizon_steps, _ = snapshot_trajs.shape
    if len(spots) != num_envs:
        raise ValueError(
            f"Metadata spots count ({len(spots)}) does not match snapshot batch size ({num_envs})."
        )
    valid_mask = (
        np.asarray(npz["valid_mask"], dtype=bool)
        if "valid_mask" in npz
        else np.ones(num_envs, dtype=bool)
    )
    if valid_mask.shape != (num_envs,):
        raise ValueError(
            f"valid_mask shape {valid_mask.shape} does not match batch size ({num_envs},)."
        )

    hoop = HoopGeometryCfg()
    scene_cfg = DiffShotSceneCfg(hoop=hoop)
    g1_path, profile = resolve_unitree_g1_source()
    drives = _shooting_drive_maps_stable(joint_names, profile["robot"])

    sim_cfg = SimulationManagerCfg(
        headless=True,
        device="cuda:0",
        num_envs=num_envs,
        arena_space=16.0,
        enable_ground_plane=False,
        render_cfg=RenderCfg(renderer="no-render"),
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=0.02,
            num_substeps=4,
            use_cuda_graph=False,
            sync_to_renderer=False,
            collision_cfg=None,
            solver_cfg={
                "solver_type": "dexuni",
                "joint_mode": "dynamic",
                "request_body_acceleration": False,
                "mujoco_options": _shared_mujoco_options(),
            },
        ),
    )

    rec_ball_all = np.zeros((num_snaps, total_steps + 1, num_envs, 7), dtype=np.float32)
    rec_qpos_all = np.zeros(
        (num_snaps, total_steps + 1, num_envs, len(joint_names)), dtype=np.float32
    )
    score_steps_all = np.full((num_snaps, num_envs), -1, dtype=np.int32)
    level1_reports: list[dict[str, Any]] = []

    with SimulationManager(sim_cfg) as sim:
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="court_floor",
                body_type="static",
                init_pos=(0.0, 0.0, 0.0),
                shape=PlaneCfg(size=[14.0, 14.0]),
            )
        )
        sim.add_rigid_object(build_backboard_cfg(scene_cfg))
        sim.add_rigid_object(build_hoop_rim_cfg(scene_cfg))

        robot = sim.add_robot(
            RobotCfg(
                uid="robot",
                fpath=g1_path,
                build_pk_chain=False,
                init_pos=(-2.2, 0.0, PELVIS_HEIGHT_M),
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
            )
        )
        ball = sim.add_rigid_object(
            RigidObjectCfg(
                uid="basketball",
                body_type="dynamic",
                init_pos=(-1.9, 0.0, 1.25),
                shape=SphereCfg(radius=hoop.ball_radius),
                attrs=_ball_contact_attrs(hoop),
            )
        )
        rim_sensor = sim.add_sensor(
            ContactSensorCfg(
                uid="ball_rim_contact",
                rigid_uid_list=["basketball", "hoop_rim"],
                filter_need_both_actor=True,
                max_contacts_per_env=32,
            )
        )
        bb_sensor = sim.add_sensor(
            ContactSensorCfg(
                uid="ball_backboard_contact",
                rigid_uid_list=["basketball", "backboard"],
                filter_need_both_actor=True,
                max_contacts_per_env=32,
            )
        )
        sim.prepare()
        dev = torch.device(sim.device)
        tracker = ShotScoreTracker(num_envs=num_envs, device=dev, hoop=hoop)
        robot_joint_names = tuple(robot.joint_names)
        j_map = torch.tensor(
            [joint_names.index(n) for n in robot_joint_names], device=dev
        )
        rec_waist_roll_idx = robot_joint_names.index("waist_roll_joint")
        rec_waist_pitch_idx = robot_joint_names.index("waist_pitch_joint")
        rec_upper_indices = [
            robot_joint_names.index(n) for n in joint_names[UPPER_START_IDX:]
        ]
        cmd_waist_roll_idx = joint_names.index("waist_roll_joint")
        cmd_waist_pitch_idx = joint_names.index("waist_pitch_joint")

        root_poses = np.zeros((num_envs, 7), dtype=np.float32)
        ball_poses = np.zeros((num_envs, 7), dtype=np.float32)
        yaws: list[float] = []
        for i, spot in enumerate(spots):
            az = math.radians(spot.azimuth_deg)
            rx = hoop.rim_center[0] - spot.distance_m * math.cos(az)
            ry = hoop.rim_center[1] + spot.distance_m * math.sin(az)
            yaw = math.atan2(hoop.rim_center[1] - ry, hoop.rim_center[0] - rx)
            yaws.append(yaw)
            root_poses[i] = [
                rx,
                ry,
                PELVIS_HEIGHT_M,
                0.0,
                0.0,
                math.sin(0.5 * yaw),
                math.cos(0.5 * yaw),
            ]
            cy, sy = math.cos(yaw), math.sin(yaw)
            bx = rx + cy * ball_init_pelvis[0] - sy * ball_init_pelvis[1]
            by = ry + sy * ball_init_pelvis[0] + cy * ball_init_pelvis[1]
            bz = PELVIS_HEIGHT_M + ball_init_pelvis[2]
            ball_poses[i] = [bx, by, bz, 0.0, 0.0, 0.0, 1.0]

        env_ids = list(range(num_envs))
        root_t = torch.as_tensor(root_poses, dtype=torch.float32, device=dev)
        ball_t = torch.as_tensor(ball_poses, dtype=torch.float32, device=dev)
        q0_robot = torch.as_tensor(q0_all, dtype=torch.float32, device=dev)[j_map]
        q0_t = q0_robot.unsqueeze(0).repeat(num_envs, 1)
        zero_v = torch.zeros((num_envs, 3), dtype=torch.float32, device=dev)
        rim_c = np.asarray(hoop.rim_center, dtype=np.float32)

        for s_idx in range(num_snaps):
            it_num = int(snapshot_iters[s_idx])
            is_final_snap = s_idx == num_snaps - 1
            traj_np = snapshot_trajs[s_idx]  # (N, H, 29)
            snap_finite = np.isfinite(traj_np).all(axis=(-2, -1))
            row_valid = snap_finite & valid_mask
            traj_exec = np.array(traj_np, dtype=np.float32, copy=True)
            if not bool(snap_finite.all()):
                traj_exec[~snap_finite] = q0_all[None, None, :]
            traj_t = torch.as_tensor(traj_exec, dtype=torch.float32, device=dev)[
                ..., j_map
            ]

            robot.set_state(
                env_ids=env_ids,
                root_pose=root_t,
                qpos=q0_t,
                target_qpos=q0_t,
                clear_dynamics=True,
            )
            ball.set_local_pose(ball_t)
            ball.set_velocity(zero_v, zero_v)
            tracker.reset()

            rec_ball_all[s_idx, 0] = ball_poses
            rec_qpos_all[s_idx, 0] = q0_t.cpu().numpy()

            peak_z = np.zeros(num_envs, dtype=np.float32)
            min_rim_d = np.full(num_envs, 99.0, dtype=np.float32)
            rel_backspin = np.zeros(num_envs, dtype=np.float32)
            parity_vel_err = np.full(num_envs, np.nan, dtype=np.float32)
            parity_pos_err = np.full(num_envs, np.nan, dtype=np.float32)

            for step in range(total_steps):
                tgt_q = traj_t[:, min(step, horizon_steps - 1), :]
                robot.set_qpos(tgt_q, target=True)
                sim.update(step=1, render_final_step=False)

                b_pose = ball.get_local_pose()
                bp = b_pose[:, :3]
                bv = ball.body_data.lin_vel
                bw = ball.body_data.ang_vel
                rim_sensor.update()
                bb_sensor.update()
                r_hit = rim_sensor.get_data()["is_valid"].to(device=dev).any(dim=-1)
                b_hit = bb_sensor.get_data()["is_valid"].to(device=dev).any(dim=-1)
                prev_scored = tracker.scored.clone()
                tracker.update(bp, bv, rim_contact=r_hit, backboard_contact=b_hit)
                newly = tracker.scored & (~prev_scored)
                for idx_e in torch.nonzero(newly, as_tuple=False).flatten().tolist():
                    if score_steps_all[s_idx, idx_e] < 0:
                        score_steps_all[s_idx, idx_e] = step + 1

                rec_ball_all[s_idx, step + 1] = b_pose.cpu().numpy()
                rec_qpos_all[s_idx, step + 1] = robot.get_qpos().cpu().numpy()

                bp_np = bp.cpu().numpy()
                peak_z = np.maximum(peak_z, bp_np[:, 2])
                min_rim_d = np.minimum(
                    min_rim_d, np.linalg.norm(bp_np - rim_c[None, :], axis=-1)
                )

                if step == horizon_steps - 1:
                    bv_np = bv.detach().cpu().numpy()
                    bw_np = bw.detach().cpu().numpy()
                    if is_final_snap and bool(row_valid.any()):
                        has_opt_pos = "best_opt_pos" in npz
                        valid_idx = np.flatnonzero(row_valid)
                        opt_pos_ref = (
                            npz["best_opt_pos"][valid_idx]
                            if has_opt_pos
                            else np.zeros((len(valid_idx), 3), dtype=np.float32)
                        )
                        parity = verify_trajectory_parity(
                            opt_pos_ref,
                            opt_vel[valid_idx],
                            (
                                bp_np[valid_idx]
                                if has_opt_pos
                                else np.zeros((len(valid_idx), 3), dtype=np.float32)
                            ),
                            bv_np[valid_idx],
                            yaw_rad=[yaws[int(i)] for i in valid_idx],
                            replay_origin=(
                                root_poses[valid_idx, :3] if has_opt_pos else None
                            ),
                        )
                        parity_vel_err[valid_idx] = parity.vel_err_m_s.astype(
                            np.float32
                        )
                        if has_opt_pos:
                            parity_pos_err[valid_idx] = parity.pos_err_m.astype(
                                np.float32
                            )
                    for i in range(num_envs):
                        cy, sy = math.cos(-yaws[i]), math.sin(-yaws[i])
                        w_loc = np.array(
                            [
                                cy * bw_np[i, 0] - sy * bw_np[i, 1],
                                sy * bw_np[i, 0] + cy * bw_np[i, 1],
                                bw_np[i, 2],
                            ]
                        )
                        rel_backspin[i] = -float(w_loc[1])

            scored = tracker.scored.cpu().numpy() & row_valid
            shot_types = np.where(
                row_valid, tracker.shot_type.cpu().numpy(), SHOT_TYPE_NONE
            )
            score_steps_all[s_idx, ~row_valid] = -1
            rad_err = tracker.crossing_radial_error.cpu().numpy()
            ent_ang = tracker.entry_angle_deg.cpu().numpy()
            makes = int(scored.sum())
            swishes = int((shot_types == SHOT_TYPE_SWISH).sum())

            spot_rows = []
            for i, spot in enumerate(spots):
                rec_q_i = rec_qpos_all[s_idx, : horizon_steps + 1, i, :]
                wr_span = math.degrees(
                    float(
                        rec_q_i[:, rec_waist_roll_idx].max()
                        - rec_q_i[:, rec_waist_roll_idx].min()
                    )
                )
                wp_span = math.degrees(
                    float(
                        rec_q_i[:, rec_waist_pitch_idx].max()
                        - rec_q_i[:, rec_waist_pitch_idx].min()
                    )
                )
                tail_start = max(0, len(rec_q_i) - 5)
                tail_drift = math.degrees(
                    float(
                        np.abs(
                            rec_q_i[-1, rec_upper_indices]
                            - rec_q_i[tail_start, rec_upper_indices]
                        ).max()
                    )
                )
                cmd_q_i = traj_exec[i]
                cmd_wr_span = math.degrees(
                    float(
                        cmd_q_i[:, cmd_waist_roll_idx].max()
                        - cmd_q_i[:, cmd_waist_roll_idx].min()
                    )
                )
                cmd_wp_span = math.degrees(
                    float(
                        cmd_q_i[:, cmd_waist_pitch_idx].max()
                        - cmd_q_i[:, cmd_waist_pitch_idx].min()
                    )
                )
                st_lbl = (
                    _SHOT_LABELS.get(int(shot_types[i]), "MISS")
                    if row_valid[i]
                    else "FAILED"
                )
                rim_clear_mm = round(
                    compute_min_rim_clearance_m(rec_ball_all[s_idx, :, i, :3], hoop)
                    * 1000.0,
                    2,
                )
                p_vel_val = (
                    round(float(parity_vel_err[i]), 4)
                    if np.isfinite(parity_vel_err[i])
                    else None
                )
                p_pos_val = (
                    round(float(parity_pos_err[i]), 5)
                    if np.isfinite(parity_pos_err[i])
                    else None
                )
                spot_rows.append(
                    {
                        "env": i,
                        "label": spot.label,
                        "distance_m": spot.distance_m,
                        "azimuth_deg": spot.azimuth_deg,
                        "opt_valid": bool(row_valid[i]),
                        "scored": bool(scored[i]),
                        "shot_type": st_lbl,
                        "score_step": int(score_steps_all[s_idx, i]),
                        "apex_z_m": round(float(peak_z[i]), 3),
                        "min_rim_dist_m": round(float(min_rim_d[i]), 4),
                        "min_rim_clearance_mm": rim_clear_mm,
                        "crossing_radial_error_m": (
                            round(float(rad_err[i]), 4) if scored[i] else None
                        ),
                        "entry_angle_deg": (
                            round(float(ent_ang[i]), 1) if scored[i] else None
                        ),
                        "backspin_rad_s": round(float(rel_backspin[i]), 2),
                        "waist_roll_span_deg": round(wr_span, 2),
                        "waist_pitch_span_deg": round(wp_span, 2),
                        "command_waist_roll_span_deg": round(cmd_wr_span, 2),
                        "command_waist_pitch_span_deg": round(cmd_wp_span, 2),
                        "tail_drift_deg": round(tail_drift, 2),
                        "parity_pos_err_m": p_pos_val,
                        "parity_vel_err_m_s": p_vel_val,
                    }
                )
            level1_reports.append(
                {
                    "iter": it_num,
                    "makes": makes,
                    "swishes": swishes,
                    "accuracy": round(makes / max(1, num_envs), 3),
                    "spots": spot_rows,
                }
            )
            print(
                f"[OVERHEAD VALIDATE iter {it_num:3d}] makes={makes:2d}/{num_envs} | swishes={swishes:2d}/{num_envs}",
                flush=True,
            )

    final_spots = level1_reports[-1]["spots"]
    print("\n=== FINAL 16-SPOT OVERHEAD v2 PHYSICAL VALIDATION ===", flush=True)
    for row in final_spots:
        dr_s = (
            f"{row['crossing_radial_error_m']*100:.2f}cm"
            if row["crossing_radial_error_m"] is not None
            else "N/A"
        )
        ea_s = (
            f"{row['entry_angle_deg']:.1f}deg"
            if row["entry_angle_deg"] is not None
            else "N/A"
        )
        par_s = (
            f"{row['parity_vel_err_m_s']:.4f}m/s"
            if row["parity_vel_err_m_s"] is not None
            else "N/A"
        )
        print(
            f"  [{row['env']:2d}] {row['label']:30s} | {row['shot_type']:6s} | "
            f"dr={dr_s:7s} | entry={ea_s:7s} | apex={row['apex_z_m']:.2f}m | "
            f"spin={row['backspin_rad_s']:+5.1f} | roll={row['waist_roll_span_deg']:.2f}deg | "
            f"parity={par_s}",
            flush=True,
        )

    np.savez_compressed(
        output_dir / "level1_16spots_recordings.npz",
        snapshot_iters=np.asarray(snapshot_iters, dtype=np.int32),
        snapshot_rec_ball=rec_ball_all,
        snapshot_rec_qpos=rec_qpos_all,
        snapshot_score_step=score_steps_all,
        robot_root_pose=root_poses,
        robot_joint_names=np.asarray(robot_joint_names),
    )
    report = {"level1": level1_reports}
    (output_dir / "generalization_validation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        f"[RECORDING DONE] Saved {output_dir / 'level1_16spots_recordings.npz'}",
        flush=True,
    )
    return report


def repair_missed_overhead_spots(
    output_dir: Path,
    *,
    num_iters: int = 140,
    candidates_per_spot: int = 6,
    lr: float = 0.028,
    warmstart_jitter_std: float = 0.055,
) -> dict[str, Any]:
    """Re-optimize any missed spots with multi-seed diversity and patch npz."""
    rep_path = output_dir / "generalization_validation_report.json"
    npz_path = output_dir / "level1_16spots.npz"
    meta_path = output_dir / "level1_16spots_meta.json"
    report = json.loads(rep_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    npz = dict(np.load(npz_path, allow_pickle=False))
    all_spots = tuple(DiffShotSpot(**s) for s in meta["spots"])
    final_rows = report["level1"][-1]["spots"]
    missed_ids = [
        int(r["env"])
        for r in final_rows
        if (not r["scored"]) or (r["shot_type"] != "SWISH")
    ]
    if not missed_ids:
        print("[REPAIR] All 16 spots are already pure SWISH!", flush=True)
        return report

    print(
        f"[REPAIR] Multi-seed polishing spots {missed_ids} ({candidates_per_spot} seeds each, jitter={warmstart_jitter_std})...",
        flush=True,
    )
    # Diverse entry-angle + arm warm-start perturbations escape grazing fingertip basins
    angle_deltas = (-2.0, -0.8, 0.4, 1.4, 2.4, 3.4)[:candidates_per_spot]
    cand_spots: list[DiffShotSpot] = []
    cand_owner: list[int] = []
    for idx in missed_ids:
        sp = all_spots[idx]
        for da in angle_deltas:
            cand_spots.append(
                DiffShotSpot(
                    f"{sp.label} [da={da:+.1f}]",
                    sp.distance_m,
                    sp.azimuth_deg,
                    sp.lateral_aim_offset_m,
                    sp.entry_angle_deg + da,
                )
            )
            cand_owner.append(idx)

    saved_horizon = int(meta.get("horizon_steps", npz["best_traj"].shape[1]))
    tmp_dir = output_dir / "_repair_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    run_overhead_16spot_optimization(
        tuple(cand_spots),
        num_iters=num_iters,
        horizon_steps=saved_horizon,
        lr=lr,
        snapshot_iters=(num_iters - 1,),
        warmstart_jitter_std=warmstart_jitter_std,
        seed=137,
        output_dir=tmp_dir,
    )
    rep_cand = replay_and_record_overhead_16spots(tmp_dir)
    cand_npz = np.load(tmp_dir / "level1_16spots.npz", allow_pickle=False)
    cand_rows = rep_cand["level1"][-1]["spots"]

    best_traj = npz["best_traj"].copy()
    best_rim_err = npz["best_rim_err"].copy()
    best_opt_vel = npz["best_opt_vel"].copy()
    best_opt_spin = npz["best_opt_spin"].copy()
    best_opt_pos = npz["best_opt_pos"].copy() if "best_opt_pos" in npz else None
    snapshot_trajs = npz["snapshot_trajs"].copy()
    valid_mask = (
        np.asarray(npz["valid_mask"], dtype=bool).copy()
        if "valid_mask" in npz
        else np.ones(len(all_spots), dtype=bool)
    )
    cand_valid_mask = (
        np.asarray(cand_npz["valid_mask"], dtype=bool)
        if "valid_mask" in cand_npz
        else np.ones(len(cand_rows), dtype=bool)
    )

    if cand_npz["best_traj"].shape[1:] != best_traj.shape[1:]:
        raise ValueError(
            f"Repair candidate trajectory shape {cand_npz['best_traj'].shape[1:]} does not match "
            f"archive best_traj shape {best_traj.shape[1:]}."
        )
    if cand_npz["best_traj"].shape[1:] != snapshot_trajs.shape[2:]:
        raise ValueError(
            f"Repair candidate trajectory shape {cand_npz['best_traj'].shape[1:]} does not match "
            f"archive snapshot_trajs shape {snapshot_trajs.shape[2:]}."
        )

    replaced_any = False
    for idx in missed_ids:
        c_indices = [ci for ci, owner in enumerate(cand_owner) if owner == idx]
        incumbent_rank = _rank_repair_spot(
            final_rows[idx], opt_valid=bool(valid_mask[idx])
        )
        winner = min(
            c_indices,
            key=lambda ci: _rank_repair_spot(
                cand_rows[ci], opt_valid=bool(cand_valid_mask[ci])
            ),
        )
        winner_rank = _rank_repair_spot(
            cand_rows[winner], opt_valid=bool(cand_valid_mask[winner])
        )
        wr = cand_rows[winner]
        if not bool(cand_valid_mask[winner]) or not (winner_rank < incumbent_rank):
            print(
                f"  [REPAIR KEEP INCUMBENT spot {idx:2d}] incumbent={final_rows[idx]['shot_type']} "
                f"(dr={final_rows[idx]['crossing_radial_error_m']}) >= best cand={winner} "
                f"({wr['shot_type']}, dr={wr['crossing_radial_error_m']}, valid={bool(cand_valid_mask[winner])})",
                flush=True,
            )
            continue

        print(
            f"  [REPAIR WINNER spot {idx:2d}] cand={winner} ({wr['shot_type']}, "
            f"dr={wr['crossing_radial_error_m']}, parity={wr['parity_vel_err_m_s']})",
            flush=True,
        )
        best_traj[idx] = cand_npz["best_traj"][winner]
        best_rim_err[idx] = cand_npz["best_rim_err"][winner]
        best_opt_vel[idx] = cand_npz["best_opt_vel"][winner]
        best_opt_spin[idx] = cand_npz["best_opt_spin"][winner]
        if best_opt_pos is not None and "best_opt_pos" in cand_npz:
            best_opt_pos[idx] = cand_npz["best_opt_pos"][winner]
        snapshot_trajs[-1, idx] = cand_npz["best_traj"][winner]
        valid_mask[idx] = bool(cand_valid_mask[winner])
        replaced_any = True

    shutil.rmtree(tmp_dir, ignore_errors=True)
    if not replaced_any:
        print(
            "[REPAIR] No candidate improved on incumbents; archive unchanged.",
            flush=True,
        )
        return report

    npz["best_traj"] = best_traj
    npz["best_rim_err"] = best_rim_err
    npz["best_opt_vel"] = best_opt_vel
    npz["best_opt_spin"] = best_opt_spin
    if best_opt_pos is not None:
        npz["best_opt_pos"] = best_opt_pos
    npz["snapshot_trajs"] = snapshot_trajs
    npz["valid_mask"] = valid_mask
    np.savez_compressed(npz_path, **npz)
    meta["valid_mask"] = valid_mask.tolist()
    meta["valid_count"] = int(valid_mask.sum())
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return replay_and_record_overhead_16spots(output_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="16-spot simultaneous rock-steady overhead jump-shot optimization & validation."
    )
    parser.add_argument(
        "--stage",
        choices=("all", "opt", "validate", "repair"),
        default="all",
    )
    parser.add_argument("--iters", type=int, default=180)
    parser.add_argument(
        "--check-fd",
        action="store_true",
        help="Run a 1-DOF central finite-difference gradient check against the DexUni adjoint.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/diffshot_overhead_v2_data"),
    )
    args = parser.parse_args(argv)

    if args.stage == "opt":
        run_overhead_16spot_optimization(
            num_iters=args.iters, check_fd=args.check_fd, output_dir=args.output
        )
    elif args.stage == "validate":
        replay_and_record_overhead_16spots(args.output)
    elif args.stage == "repair":
        repair_missed_overhead_spots(args.output, num_iters=args.iters)
    elif args.stage == "all":
        for sub in ("opt", "validate"):
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "embodichain",
                "run-example",
                "sim/diffshot/diff_overhead_16spot",
                "--stage",
                sub,
                "--iters",
                str(args.iters),
                "--output",
                str(args.output),
            ]
            if sub == "opt" and args.check_fd:
                cmd.append("--check-fd")
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
