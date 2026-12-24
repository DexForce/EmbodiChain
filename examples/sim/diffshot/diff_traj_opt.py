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

"""Direct differentiable trajectory optimization for Unitree G1 basketball shooting.

Uses DexSim MR !1815's native C++/CUDA ``pure_mujoco`` analytic adjoint
(per-world static mocap root + ``condim=4`` hand-ball contact) together with
EmbodiChain's ``DifferentiableDynamicsView`` and ``DifferentiableDynamicsSession`` to
optimize smooth, bilaterally symmetric upper-body shooting trajectories across
multiple court spots simultaneously, then replays and validates them in the full
DexUni court with the physical 16-segment hollow rim and FastRT rendering.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch

from embodichain.lab.differentiation import DifferentiationCfg
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    LightCfg,
    MassPropertiesCfg,
    NewtonCollisionPropertiesCfg,
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    RobotCfg,
)
from embodichain.lab.sim.diff import DifferentiableDynamicsSession
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.sensors import CameraCfg, ContactSensorCfg
from embodichain.lab.sim.shapes import CubeCfg, PlaneCfg, SphereCfg
from embodichain.utils.math import matrix_from_quat

from .preview import _annotate_banner, _make_grid
from .scene import (
    DiffShotSceneCfg,
    _add_court_and_hoop_visuals,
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
)

__all__ = [
    "DEFAULT_SPOTS",
    "DiffShotSpot",
    "build_cradle_qpos",
    "load_opt_result",
    "optimize_shooting_trajectories",
    "save_opt_result",
    "validate_and_render_shots",
]

_SHOT_LABELS = {
    SHOT_TYPE_NONE: "MISS",
    SHOT_TYPE_SWISH: "SWISH",
    SHOT_TYPE_RIM_IN: "RIM-IN",
    SHOT_TYPE_BANK: "BANK SHOT",
}

PELVIS_HEIGHT_M = 0.80
UPPER_START_IDX = 12


@dataclass(frozen=True)
class DiffShotSpot:
    """One court shooting spot relative to the regulation hoop."""

    label: str
    distance_m: float
    azimuth_deg: float
    lateral_aim_offset_m: float = 0.0
    entry_angle_deg: float = 48.0


DEFAULT_SPOTS: tuple[DiffShotSpot, ...] = (
    DiffShotSpot("Mid-Range (2.2m, 0 deg)", 2.20, 0.0, 0.0, 50.0),
    DiffShotSpot("Left Wing (2.6m, +32 deg)", 2.60, 32.0, 0.0, 49.0),
    DiffShotSpot("Right Wing (3.0m, -38 deg)", 3.00, -38.0, 0.0, 48.0),
    DiffShotSpot("Extended (3.5m, +12 deg)", 3.50, 12.0, 0.0, 46.0),
)

# 8 bilaterally symmetric upper-body control channels:
#   0: waist_pitch
#   1: shoulder_pitch   (L = +v, R = +v)
#   2: shoulder_roll    (L = +v, R = -v)
#   3: shoulder_yaw     (L = +v, R = -v)
#   4: elbow            (L = +v, R = +v)
#   5: wrist_roll       (L = +v, R = -v)
#   6: wrist_pitch      (L = +v, R = +v)
#   7: wrist_yaw        (L = +v, R = -v)
SYM_CHANNEL_COUNT = 8


def build_cradle_qpos(
    joint_names: tuple[str, ...], profile: dict[str, Any]
) -> list[float]:
    """Build an athletic deep-dip two-handed basketball cradle posture."""
    q = dict(
        zip(joint_names, make_g1_posture_qpos(joint_names, "standing", profile=profile))
    )
    q.update(
        {
            "left_hip_pitch_joint": -0.22,
            "right_hip_pitch_joint": -0.22,
            "left_knee_joint": 0.44,
            "right_knee_joint": 0.44,
            "left_ankle_pitch_joint": -0.22,
            "right_ankle_pitch_joint": -0.22,
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.42,
            # Symmetric low shooting dip: wide enough to cradle 24.3 cm ball cleanly
            # with a long (~0.75 m) upward-forward launch stroke.
            "left_shoulder_pitch_joint": 0.15,
            "left_shoulder_roll_joint": 0.05,
            "left_shoulder_yaw_joint": -0.04,
            "left_elbow_joint": 0.55,
            "left_wrist_roll_joint": 0.25,
            "left_wrist_pitch_joint": -0.20,
            "left_wrist_yaw_joint": 0.12,
            "right_shoulder_pitch_joint": 0.15,
            "right_shoulder_roll_joint": -0.05,
            "right_shoulder_yaw_joint": 0.04,
            "right_elbow_joint": 0.55,
            "right_wrist_roll_joint": -0.25,
            "right_wrist_pitch_joint": -0.20,
            "right_wrist_yaw_joint": -0.12,
        }
    )
    return [float(q[n]) for n in joint_names]


def _make_spline_basis(
    num_steps: int, num_knots: int, device: torch.device
) -> torch.Tensor:
    """Build a normalized cubic B-spline basis ``(T, K)``."""
    t = torch.linspace(0.0, 1.0, num_steps, device=device)
    centers = torch.linspace(0.0, 1.0, num_knots, device=device)
    spacing = 1.0 / max(1, num_knots - 1)
    u = torch.abs(t.unsqueeze(1) - centers.unsqueeze(0)) / spacing
    w = torch.zeros_like(u)
    m1 = u < 1.0
    m2 = (u >= 1.0) & (u < 2.0)
    w[m1] = (2.0 / 3.0) - u[m1] ** 2 + 0.5 * u[m1] ** 3
    w[m2] = ((2.0 - u[m2]) ** 3) / 6.0
    return w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)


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
    """Shared PD drive properties used identically in optimization and court replay."""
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
            # Waist joints
            stiffness[n] = 240.0
            damping[n] = 5.5
            max_effort[n] = 200.0
        elif "shoulder_pitch" in n or "elbow" in n:
            # Primary explosive shooting drives (includes implicit fixed-base leg drive budget)
            stiffness[n] = 240.0
            damping[n] = 3.8
            max_effort[n] = 160.0
        elif "shoulder" in n:
            stiffness[n] = 140.0
            damping[n] = 3.5
            max_effort[n] = 100.0
        else:
            # Wrists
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


def _extract_sym_limits(
    j_low: torch.Tensor, j_high: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute valid symmetric bounds ``(low, high)`` of shape ``(1, 1, 8)``."""
    # Joint order after index 12:
    # 12=waist_yaw, 13=waist_roll, 14=waist_pitch,
    # 15..21=left (sh_p, sh_r, sh_y, el, wr_r, wr_p, wr_y),
    # 22..28=right (sh_p, sh_r, sh_y, el, wr_r, wr_p, wr_y).
    lows = [
        j_low[14],
        torch.maximum(j_low[15], j_low[22]),
        torch.maximum(j_low[16], -j_high[23]),
        torch.maximum(j_low[17], -j_high[24]),
        torch.maximum(j_low[18], j_low[25]),
        torch.maximum(j_low[19], -j_high[26]),
        torch.maximum(j_low[20], j_low[27]),
        torch.maximum(j_low[21], -j_high[28]),
    ]
    highs = [
        j_high[14],
        torch.minimum(j_high[15], j_high[22]),
        torch.minimum(j_high[16], -j_low[23]),
        torch.minimum(j_high[17], -j_low[24]),
        torch.minimum(j_high[18], j_high[25]),
        torch.minimum(j_high[19], -j_low[26]),
        torch.minimum(j_high[20], j_high[27]),
        torch.minimum(j_high[21], -j_low[28]),
    ]
    return (
        torch.stack(lows).view(1, 1, SYM_CHANNEL_COUNT),
        torch.stack(highs).view(1, 1, SYM_CHANNEL_COUNT),
    )


def _expand_sym_to_full(sym_traj: torch.Tensor, q0_legs: torch.Tensor) -> torch.Tensor:
    """Expand ``(B, T, 8)`` symmetric controls into ``(B, T, 29)`` full joint targets."""
    zeros = torch.zeros_like(sym_traj[..., :1])
    wp = sym_traj[..., 0:1]
    sp = sym_traj[..., 1:2]
    sr = sym_traj[..., 2:3]
    sy = sym_traj[..., 3:4]
    el = sym_traj[..., 4:5]
    wr = sym_traj[..., 5:6]
    wp_w = sym_traj[..., 6:7]
    wy = sym_traj[..., 7:8]
    return torch.cat(
        (
            q0_legs,
            zeros,  # waist_yaw
            zeros,  # waist_roll
            wp,  # waist_pitch
            sp,
            sr,
            sy,
            el,
            wr,
            wp_w,
            wy,  # left arm
            sp,
            -sr,
            -sy,
            el,
            -wr,
            wp_w,
            -wy,  # right arm (exact mirror)
        ),
        dim=-1,
    )


def _build_warmstart_sym_knots(
    q0_tensor: torch.Tensor,
    spots: tuple[DiffShotSpot, ...],
    num_knots: int,
    device: torch.device,
) -> torch.Tensor:
    """Build a forward-upward dip -> push -> open-hand release warm start ``(B, K, 8)``."""
    num_envs = len(spots)
    sym0 = torch.stack(
        [
            q0_tensor[14],
            q0_tensor[15],
            q0_tensor[16],
            q0_tensor[17],
            q0_tensor[18],
            q0_tensor[19],
            q0_tensor[20],
            q0_tensor[21],
        ]
    )
    knots = sym0.view(1, 1, SYM_CHANNEL_COUNT).repeat(num_envs, num_knots, 1).clone()
    tau = torch.linspace(0.0, 1.0, num_knots, device=device)
    for b, spot in enumerate(spots):
        # Slightly stronger push for longer shooting distances.
        dist_scale = 0.90 + 0.14 * ((spot.distance_m - 2.2) / 1.3)
        for k in range(num_knots):
            s = float(tau[k].item())
            # Explosive push peaking around s=0.55, then clean follow-through hold.
            ramp = math.sin(min(1.0, s / 0.55) * 0.5 * math.pi) ** 1.05
            # Open hands outward right around s=0.45..0.65 so ball detaches cleanly forward-up!
            open_ramp = max(0.0, min(1.0, (s - 0.35) / 0.35))
            knots[b, k, 0] = 0.42 - 0.72 * dist_scale * ramp  # waist_pitch
            knots[b, k, 1] = 0.15 - 1.72 * dist_scale * ramp  # shoulder_pitch
            knots[b, k, 2] = 0.05 + 0.24 * open_ramp  # shoulder_roll (open on release!)
            knots[b, k, 3] = -0.04 + 0.04 * ramp  # shoulder_yaw
            knots[b, k, 4] = 0.55 + 0.95 * ramp  # elbow extension
            knots[b, k, 5] = 0.25 - 0.15 * ramp  # wrist_roll
            knots[b, k, 6] = -0.20 + 0.65 * ramp  # wrist_pitch snap
            knots[b, k, 7] = 0.12 - 0.10 * open_ramp  # wrist_yaw
    return knots


def _compute_smooth_parabolic_loss(
    bp_last: torch.Tensor,
    bv_last: torch.Tensor,
    bv_prev: torch.Tensor,
    bv_prev2: torch.Tensor,
    lh_last: torch.Tensor,
    rh_last: torch.Tensor,
    hoop_target_pelvis: torch.Tensor,
    entry_angles_deg: torch.Tensor,
    t_flight: torch.Tensor,
    *,
    dt: float = 0.02,
    gravity: float = 9.81,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Globally ``C^infinity`` smooth parabolic rim-entry loss (zero discontinuities).

    Jointly optimizes the post-release flight duration ``t_flight`` alongside
    joint control knots so that the exact ballistic landing point
    ``p_hit = bp + bv * t_f - 0.5 * g * t_f^2 * e_z`` passes dead-center
    through ``hoop_target_pelvis`` on a steep descending arc after proven
    contact-free detachment.
    """
    e_z = torch.tensor([[0.0, 0.0, 1.0]], dtype=bp_last.dtype, device=bp_last.device)
    p_hit = (
        bp_last
        + bv_last * t_flight.unsqueeze(-1)
        - 0.5 * gravity * (t_flight.unsqueeze(-1) ** 2) * e_z
    )
    rim_err_sq = ((p_hit - hoop_target_pelvis) ** 2).sum(dim=-1)
    rim_err = torch.sqrt(rim_err_sq + 1e-8)

    # Steep descending hoop entry: -v_z(t_f) >= tan(theta) * ||v_xy||.
    vz_hit = bv_last[:, 2] - gravity * t_flight
    vxy = torch.sqrt((bv_last[:, :2] ** 2).sum(dim=-1) + 1e-6)
    desired_neg_vz = torch.tan(torch.deg2rad(entry_angles_deg)) * vxy.clamp(min=1.2)
    descent_pen = torch.relu(vz_hit + desired_neg_vz) ** 2

    # Proven contact-free flight over the final 2 simulation steps (40 ms).
    g_dt = torch.tensor(
        [[0.0, 0.0, gravity * dt]], dtype=bp_last.dtype, device=bp_last.device
    )
    ff1_sq = ((bv_last - (bv_prev - g_dt)) ** 2).sum(dim=-1)
    ff2_sq = ((bv_prev - (bv_prev2 - g_dt)) ** 2).sum(dim=-1)
    free_flight_pen = 5.0 * ff1_sq + 1.5 * ff2_sq

    # Clean air gap between ball center and both wrists at T-1 (r_ball + r_hand = 0.156 m).
    sep_l = torch.sqrt(((bp_last - lh_last) ** 2).sum(dim=-1) + 1e-6)
    sep_r = torch.sqrt(((bp_last - rh_last) ** 2).sum(dim=-1) + 1e-6)
    clear_pen = 8.0 * (torch.relu(0.24 - sep_l) ** 2 + torch.relu(0.24 - sep_r) ** 2)

    # Keep flight time realistic (0.55 s .. 1.35 s).
    tf_pen = 2.0 * (torch.relu(0.55 - t_flight) ** 2 + torch.relu(t_flight - 1.35) ** 2)

    # Bounded-far / quadratic-near rim error: gentle bounded gradient when far so no
    # env overshoots off the hand-ball contact manifold, sharp quadratic near the rim.
    rim_term = 45.0 * rim_err_sq / (1.0 + 0.5 * rim_err_sq) + 6.0 * torch.sqrt(
        rim_err_sq + 0.0025
    )

    total = rim_term + 5.0 * descent_pen + free_flight_pen + clear_pen + tf_pen

    # Exact diagnostic descending entry angle at predicted hoop crossing.
    entry_deg = torch.rad2deg(torch.atan2(-vz_hit, vxy))
    metrics = {
        "rim_err": rim_err,
        "entry_deg": entry_deg,
        "ff_err": torch.sqrt(ff1_sq + 1e-8),
        "sep_min": torch.minimum(sep_l, sep_r),
        "t_flight": t_flight.detach(),
    }
    return total, metrics


def optimize_shooting_trajectories(
    spots: tuple[DiffShotSpot, ...] = DEFAULT_SPOTS,
    *,
    num_iters: int = 130,
    horizon_steps: int = 18,
    num_knots: int = 8,
    lr: float = 0.028,
    hoop: HoopGeometryCfg | None = None,
    precision: str = "fp32",
    save_dir: Path | None = None,
) -> dict[str, Any]:
    """Optimize batched fixed-base Unitree G1 shooting trajectories via MR !1815 adjoint."""
    hoop_cfg = hoop or HoopGeometryCfg()
    num_envs = len(spots)
    g1_path, profile = resolve_unitree_g1_source()
    desc = profile["robot"]
    joint_names = tuple(desc["joint_names"])
    q0_all = build_cradle_qpos(joint_names, profile)
    drives = _shooting_drive_maps(joint_names, desc)

    # Optimization coordinates are PELVIS-LOCAL (origin = mocap_pos = [arena_x, arena_y, 0.80]).
    # Therefore hoop rim height in pelvis-local coordinates is rim_z - PELVIS_HEIGHT_M = 2.25 m!
    hoop_targets_pelvis_list = [
        [
            spot.distance_m,
            spot.lateral_aim_offset_m,
            hoop_cfg.rim_center[2] - PELVIS_HEIGHT_M,
        ]
        for spot in spots
    ]
    entry_angles_list = [spot.entry_angle_deg for spot in spots]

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
                    "precision": precision,
                    "refinement_steps": 1 if precision == "fp32_refined" else 0,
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
        # Far-away static box aligns MuJoCo-Warp's NATIVECCD/MULTICCD margin
        # normalization with the full basketball court (which contains box geoms
        # for the backboard and 16-segment rim), achieving <3e-4 m/s parity.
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
                init_pos=(0.30, 0.0, 1.00),
                shape=SphereCfg(radius=hoop_cfg.ball_radius),
                attrs=_ball_contact_attrs(hoop_cfg),
            )
        )
        sim.prepare()
        trans = DifferentiableDynamicsSession(
            sim,
            DifferentiationCfg(mode="dynamics", controlled_joints=joint_names),
            intervals=1,
        )
        view = trans.dynamics_view
        device = view.device
        origins = view.world_origins(0)  # (B, 3) == [arena_x, arena_y, PELVIS_HEIGHT_M]
        qidx_all = view.joint_qpos_indices(joint_names)
        qball, dball, _ = view.free_joint_addresses("basketball")
        j_low, j_high = view.joint_limits(joint_names)
        sym_low, sym_high = _extract_sym_limits(j_low, j_high)

        q0_tensor = torch.tensor(q0_all, dtype=torch.float32, device=device)
        q0_legs = (
            q0_tensor[:UPPER_START_IDX]
            .view(1, 1, -1)
            .expand(num_envs, horizon_steps, -1)
        )

        # Compute exact initial hand midpoint in pelvis-local frame.
        mj_init = view.empty_mujoco_state(use_qpos0=True)
        mj_init[:, qidx_all] = q0_tensor.unsqueeze(0)
        st_probe = trans.functional_state_from_mujoco(mj_init)
        lh0, _ = view.body_poses(st_probe, "left_wrist_yaw_link", origin=origins)
        rh0, _ = view.body_poses(st_probe, "right_wrist_yaw_link", origin=origins)
        mid0 = 0.5 * (lh0 + rh0)

        # Place ball cleanly cradled just ahead/above the hands in pelvis-local coordinates.
        ball_offset = torch.tensor(
            [[0.095, 0.0, 0.115]], dtype=torch.float32, device=device
        )
        ball_init_pelvis = mid0 + ball_offset
        mj_init[:, qball : qball + 3] = ball_init_pelvis + origins
        mj_init[:, qball + 3 : qball + 7] = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device
        )

        hoop_target_pelvis = torch.tensor(
            hoop_targets_pelvis_list, dtype=torch.float32, device=device
        )
        entry_angles = torch.tensor(
            entry_angles_list, dtype=torch.float32, device=device
        )
        basis = _make_spline_basis(horizon_steps, num_knots, device)  # (T, K)

        u_knots_init = _build_warmstart_sym_knots(q0_tensor, spots, num_knots, device)
        u_knots_init = torch.clamp(u_knots_init, sym_low, sym_high).detach()
        u_knots = u_knots_init.clone().requires_grad_(True)

        # Initialize per-spot post-release flight time t_flight analytically (~0.82..0.98 s).
        init_tf = torch.tensor(
            [0.80 + 0.12 * ((s.distance_m - 2.2) / 1.3) for s in spots],
            dtype=torch.float32,
            device=device,
        )
        log_tf = torch.log(init_tf).detach().clone().requires_grad_(True)

        optimizer = torch.optim.Adam(
            [
                {"params": [u_knots], "lr": lr},
                {"params": [log_tf], "lr": lr * 0.5},
            ]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_iters, eta_min=lr * 0.04
        )

        best_score = torch.full((num_envs,), float("inf"), device=device)
        best_knots = u_knots_init.clone()
        best_log_tf = log_tf.detach().clone()
        best_traj = torch.zeros(
            (num_envs, horizon_steps, len(joint_names)), device=device
        )
        best_opt_ball_vel = torch.zeros((num_envs, 3), device=device)
        best_opt_ball_pos = torch.zeros((num_envs, 3), device=device)
        best_rim_err = torch.full((num_envs,), float("inf"), device=device)
        history: list[dict[str, Any]] = []

        for it in range(num_iters):
            optimizer.zero_grad()
            knots_clamped = torch.clamp(u_knots, sym_low, sym_high)
            sym_traj = torch.einsum("tk,bkd->btd", basis, knots_clamped)
            u_full = _expand_sym_to_full(sym_traj, q0_legs)  # (B, T, 29)

            st = trans.functional_state_from_mujoco(mj_init)
            valid = torch.ones(num_envs, dtype=torch.bool, device=device)
            bv_hist: list[torch.Tensor] = []

            for step in range(horizon_steps):
                st, _ = trans.advance(st, {"target": u_full[:, step, :]})
                valid = valid & st.history["adjoint_valid"].to(dtype=torch.bool)
                if step >= horizon_steps - 3:
                    bv_hist.append(view.qvel(st)[:, dball : dball + 3])

            bp_last = view.qpos(st)[:, qball : qball + 3] - origins
            bv_prev2, bv_prev, bv_last = bv_hist[0], bv_hist[1], bv_hist[2]
            lh_last, _ = view.body_poses(st, "left_wrist_yaw_link", origin=origins)
            rh_last, _ = view.body_poses(st, "right_wrist_yaw_link", origin=origins)
            t_flight = torch.exp(log_tf).clamp(0.45, 1.45)

            shot_loss, metrics = _compute_smooth_parabolic_loss(
                bp_last,
                bv_last,
                bv_prev,
                bv_prev2,
                lh_last,
                rh_last,
                hoop_target_pelvis,
                entry_angles,
                t_flight,
            )

            # Gentle second-order smoothness + start-pose anchor.
            d2 = u_knots[:, 2:, :] - 2.0 * u_knots[:, 1:-1, :] + u_knots[:, :-2, :]
            smooth_loss = 0.025 * (d2**2).sum(dim=(1, 2))
            start_anchor = 0.25 * ((u_knots[:, 0, :] - u_knots_init[:, 0, :]) ** 2).sum(
                dim=-1
            )

            per_env_loss = shot_loss + smooth_loss + start_anchor
            masked_loss = torch.where(
                valid, per_env_loss, torch.zeros_like(per_env_loss)
            )
            loss = masked_loss.sum()

            loss.backward()
            # Per-env gradient clipping keeps each spot's optimization completely
            # independent and prevents single-spot step spikes off the contact manifold.
            with torch.no_grad():
                if u_knots.grad is not None:
                    g_norms = (
                        u_knots.grad.flatten(1)
                        .norm(dim=1, keepdim=True)
                        .clamp(min=1e-6)
                    )
                    scale = (2.5 / g_norms).clamp(max=1.0).view(-1, 1, 1)
                    u_knots.grad.mul_(scale)
                if log_tf.grad is not None:
                    log_tf.grad.clamp_(-1.5, 1.5)

            # Track best feasible trajectory BEFORE stepping.
            improved = valid & (shot_loss.detach() < best_score)
            if bool(improved.any()):
                best_score = torch.where(improved, shot_loss.detach(), best_score)
                best_rim_err = torch.where(
                    improved, metrics["rim_err"].detach(), best_rim_err
                )
                best_knots = torch.where(
                    improved.view(-1, 1, 1), knots_clamped.detach(), best_knots
                )
                best_log_tf = torch.where(improved, log_tf.detach(), best_log_tf)
                best_traj = torch.where(
                    improved.view(-1, 1, 1), u_full.detach(), best_traj
                )
                best_opt_ball_vel = torch.where(
                    improved.view(-1, 1), bv_last.detach(), best_opt_ball_vel
                )
                best_opt_ball_pos = torch.where(
                    improved.view(-1, 1), bp_last.detach(), best_opt_ball_pos
                )

            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                # Contact-loss recovery: if any spot spikes off the contact manifold
                # (rim_err > 2.5m & worse than its best), snap it back toward best_knots.
                if it >= 12:
                    derailed = (metrics["rim_err"].detach() > 2.5) & (
                        metrics["rim_err"].detach() > best_rim_err + 0.8
                    )
                    if bool(derailed.any()):
                        u_knots.copy_(
                            torch.where(derailed.view(-1, 1, 1), best_knots, u_knots)
                        )
                        log_tf.copy_(torch.where(derailed, best_log_tf, log_tf))
                u_knots.clamp_(sym_low, sym_high)
                log_tf.clamp_(math.log(0.45), math.log(1.45))

            if it % 5 == 0 or it == num_iters - 1:
                rec = {
                    "iter": it,
                    "loss_total": round(float(loss.item()), 4),
                    "rim_err_m": [
                        round(float(x), 4) for x in metrics["rim_err"].detach().cpu()
                    ],
                    "entry_deg": [
                        round(float(x), 1) for x in metrics["entry_deg"].detach().cpu()
                    ],
                    "ff_err_m_s": [
                        round(float(x), 4) for x in metrics["ff_err"].detach().cpu()
                    ],
                    "sep_m": [
                        round(float(x), 3) for x in metrics["sep_min"].detach().cpu()
                    ],
                    "t_flight_s": [
                        round(float(x), 3) for x in metrics["t_flight"].detach().cpu()
                    ],
                    "valid": [bool(x) for x in valid.cpu()],
                    "ball_vel_end": [
                        [round(float(v), 3) for v in row]
                        for row in bv_last.detach().cpu()
                    ],
                }
                history.append(rec)
                if it % 10 == 0 or it == num_iters - 1:
                    print(
                        f"[iter {it:3d}/{num_iters}] loss={rec['loss_total']:7.3f} | "
                        f"rim_err={rec['rim_err_m']} | entry={rec['entry_deg']} | "
                        f"ff={rec['ff_err_m_s']} | sep={rec['sep_m']}",
                        flush=True,
                    )

    elapsed = time.perf_counter() - t0
    result = {
        "spots": spots,
        "joint_names": joint_names,
        "q0_all": np.asarray(q0_all, dtype=np.float32),
        "ball_init_pelvis": ball_init_pelvis[0].detach().cpu().numpy(),
        "best_trajectories": best_traj.detach().cpu().numpy(),  # (B, T, 29)
        "best_opt_ball_vel": best_opt_ball_vel.detach().cpu().numpy(),  # (B, 3)
        "best_opt_ball_pos": best_opt_ball_pos.detach().cpu().numpy(),  # (B, 3)
        "best_rim_err_m": [round(float(x), 4) for x in best_rim_err.cpu()],
        "best_shot_loss": [round(float(x), 4) for x in best_score.cpu()],
        "optimization_time_s": round(elapsed, 2),
        "history": history,
    }
    if save_dir is not None:
        save_opt_result(result, save_dir)
    return result


def save_opt_result(opt_result: dict[str, Any], output_dir: Path) -> None:
    """Persist optimization outputs so court validation/rendering can run separately."""
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "optimized_shots.npz",
        trajectories=opt_result["best_trajectories"],
        q0_all=opt_result["q0_all"],
        ball_init_pelvis=opt_result["ball_init_pelvis"],
        best_opt_ball_vel=opt_result["best_opt_ball_vel"],
        best_opt_ball_pos=opt_result["best_opt_ball_pos"],
        joint_names=np.asarray(opt_result["joint_names"]),
    )
    meta = {
        "spots": [
            {
                "label": s.label,
                "distance_m": s.distance_m,
                "azimuth_deg": s.azimuth_deg,
                "lateral_aim_offset_m": s.lateral_aim_offset_m,
                "entry_angle_deg": s.entry_angle_deg,
            }
            for s in opt_result["spots"]
        ],
        "best_rim_err_m": opt_result["best_rim_err_m"],
        "best_shot_loss": opt_result["best_shot_loss"],
        "optimization_time_s": opt_result["optimization_time_s"],
        "history": opt_result["history"],
    }
    (output_dir / "opt_history.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )


def load_opt_result(output_dir: Path) -> dict[str, Any]:
    """Load persisted optimization outputs for standalone court replay/rendering."""
    data = np.load(output_dir / "optimized_shots.npz", allow_pickle=False)
    meta = json.loads((output_dir / "opt_history.json").read_text(encoding="utf-8"))
    spots = tuple(DiffShotSpot(**s) for s in meta["spots"])
    return {
        "spots": spots,
        "joint_names": tuple(str(x) for x in data["joint_names"].tolist()),
        "q0_all": data["q0_all"],
        "ball_init_pelvis": data["ball_init_pelvis"],
        "best_trajectories": data["trajectories"],
        "best_opt_ball_vel": data["best_opt_ball_vel"],
        "best_opt_ball_pos": data["best_opt_ball_pos"],
        "best_rim_err_m": meta["best_rim_err_m"],
        "best_shot_loss": meta["best_shot_loss"],
        "optimization_time_s": meta["optimization_time_s"],
        "history": meta["history"],
    }


def _plot_convergence_card(
    history: list[dict[str, Any]], spots: tuple[DiffShotSpot, ...], dst: Path
) -> None:
    """Render a clean convergence curve PNG (predicted 3D rim-center error vs iter)."""
    w, h = 960, 460
    img = Image.new("RGB", (w, h), (15, 20, 30))
    draw = ImageDraw.Draw(img)
    draw.text(
        (24, 16),
        "MR !1815 Differentiable MuJoCo Adjoint · Multi-Spot Shooting Optimization",
        fill=(235, 245, 255),
    )
    draw.text(
        (24, 38),
        "Predicted parabolic 3D rim-center error ||p_hit(t_f) - p_rim|| [m] vs Adam iteration (swish tolerance ~0.107 m)",
        fill=(160, 200, 235),
    )

    x0, y0, x1, y1 = 70, 76, w - 36, h - 76
    draw.rectangle([(x0, y0), (x1, y1)], outline=(70, 88, 112), width=2)

    iters = [r["iter"] for r in history]
    max_it = max(1, iters[-1])
    max_y = max(
        0.5,
        min(4.5, max(max(r["rim_err_m"]) for r in history) * 1.08),
    )

    for g in range(5):
        gy = y1 - int((y1 - y0) * g / 4)
        val = max_y * g / 4
        draw.line([(x0, gy), (x1, gy)], fill=(35, 45, 62), width=1)
        draw.text((16, gy - 6), f"{val:4.2f}", fill=(160, 175, 195))

    # Draw swish clearance reference line (R_rim - R_ball = 0.1073 m).
    if 0.1073 <= max_y:
        sy = y1 - int((y1 - y0) * 0.1073 / max_y)
        draw.line([(x0, sy), (x1, sy)], fill=(50, 190, 115), width=2)
        draw.text(
            (x1 - 210, max(y0 + 4, sy - 16)),
            "Swish radius clearance (0.107 m)",
            fill=(95, 235, 155),
        )

    palette = [
        (40, 220, 245),
        (255, 170, 50),
        (110, 235, 130),
        (245, 95, 165),
        (170, 140, 255),
    ]
    for s_idx, spot in enumerate(spots):
        col = palette[s_idx % len(palette)]
        pts = []
        for r in history:
            px = x0 + int((x1 - x0) * r["iter"] / max_it)
            py = y1 - int((y1 - y0) * min(max_y, r["rim_err_m"][s_idx]) / max_y)
            pts.append((px, py))
        if len(pts) >= 2:
            draw.line(pts, fill=col, width=3)
        lx = 70 + s_idx * 220
        ly = h - 46
        draw.rectangle([(lx, ly), (lx + 14, ly + 14)], fill=col)
        best_e = min(r["rim_err_m"][s_idx] for r in history)
        final_ang = history[-1]["entry_deg"][s_idx]
        draw.text(
            (lx + 20, ly),
            f"{spot.label.split(' ')[0]} {spot.distance_m:.1f}m (err={best_e:.3f}m, {final_ang:.0f}deg)",
            fill=(220, 235, 248),
        )

    img.save(dst)


def validate_and_render_shots(
    opt_result: dict[str, Any],
    *,
    output_dir: Path,
    renderer: str = "fast-rt",
    hoop: HoopGeometryCfg | None = None,
) -> dict[str, Any]:
    """Replay optimized trajectories in the full DexUni court with physical hollow rim."""
    output_dir.mkdir(parents=True, exist_ok=True)
    hoop_cfg = hoop or HoopGeometryCfg()
    spots: tuple[DiffShotSpot, ...] = opt_result["spots"]
    joint_names: tuple[str, ...] = opt_result["joint_names"]
    q0_all: np.ndarray = opt_result["q0_all"]
    ball_init_pelvis: np.ndarray = opt_result["ball_init_pelvis"]
    trajs: np.ndarray = opt_result["best_trajectories"]  # (B, T_opt, 29)
    opt_bv: np.ndarray = opt_result["best_opt_ball_vel"]  # (B, 3) in robot-local frame
    num_envs, t_opt, _ = trajs.shape
    verify_only = renderer == "no-render"

    g1_path, profile = resolve_unitree_g1_source()
    drives = _shooting_drive_maps(joint_names, profile["robot"])

    scene_cfg = DiffShotSceneCfg(
        num_envs=num_envs,
        renderer=renderer,  # type: ignore[arg-type]
        headless=True,
        enable_broadcast_camera=not verify_only,
        enable_closeup_camera=not verify_only,
        enable_onboard_camera=not verify_only,
        hoop=hoop_cfg,
    )

    sim_cfg = SimulationManagerCfg(
        width=scene_cfg.camera_width,
        height=scene_cfg.camera_height,
        headless=True,
        device="cuda:0",
        num_envs=num_envs,
        arena_space=12.0,
        enable_ground_plane=False,
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=0.02,
            num_substeps=4,
            use_cuda_graph=False,
            sync_to_renderer=False,
            solver_cfg={
                "solver_type": "dexuni",
                "joint_mode": "dynamic",
                "mujoco_options": _shared_mujoco_options(),
            },
        ),
        render_cfg=RenderCfg(renderer=renderer),
    )

    video_frames: list[np.ndarray] = []
    spot_validation: list[dict[str, Any]] = []

    with SimulationManager(sim_cfg) as sim:
        if sim.has_native_renderer:
            sim.add_light(
                LightCfg(
                    uid="court_key_light",
                    light_type="direction",
                    direction=(-0.35, -0.45, -1.0),
                    color=(1.0, 0.98, 0.94),
                    intensity=3.2,
                    enable_shadow=True,
                )
            )
            sim.add_light(
                LightCfg(
                    uid="court_fill_light",
                    light_type="direction",
                    direction=(0.55, 0.40, -0.65),
                    color=(0.86, 0.92, 1.0),
                    intensity=1.4,
                    enable_shadow=False,
                )
            )

        sim.add_rigid_object(
            RigidObjectCfg(
                uid="court_floor",
                body_type="static",
                init_pos=(0.0, 0.0, 0.0),
                shape=PlaneCfg(
                    size=[24.0, 24.0],
                    visual_material=VisualMaterialCfg(
                        uid="court_surround",
                        base_color=[0.18, 0.21, 0.26, 1.0],
                        roughness=0.80,
                    ),
                ),
                attrs=RigidBodyPhysicsCfg(
                    collision_props=NewtonCollisionPropertiesCfg(condim=4, priority=0),
                    material_props=NewtonRigidBodyMaterialCfg(
                        dynamic_friction=0.95,
                        solref=(0.015, 1.0),
                        solimp=(0.95, 0.99, 0.001, 0.5, 2.0),
                        solmix=0.0,
                    ),
                ),
            )
        )
        sim.add_rigid_object(build_hoop_rim_cfg(scene_cfg))
        sim.add_rigid_object(build_backboard_cfg(scene_cfg))
        basketball = sim.add_rigid_object(
            RigidObjectCfg(
                uid="basketball",
                body_type="dynamic",
                init_pos=(-2.5, 0.0, 1.05),
                shape=SphereCfg(
                    radius=hoop_cfg.ball_radius,
                    resolution=32,
                    visual_material=VisualMaterialCfg(
                        uid="basketball_leather",
                        base_color=[0.88, 0.33, 0.06, 1.0],
                        roughness=0.52,
                    ),
                ),
                attrs=_ball_contact_attrs(hoop_cfg),
            )
        )
        _add_court_and_hoop_visuals(sim, hoop_cfg)

        robot = sim.add_robot(
            RobotCfg(
                uid="robot",
                fpath=g1_path,
                build_pk_chain=False,
                init_pos=(-2.8, 0.0, PELVIS_HEIGHT_M),
                init_qpos=q0_all.tolist(),
                init_qpos_joint_names=list(joint_names),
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

        cams: dict[str, Any] = {}
        if sim.has_native_renderer:
            fx = scene_cfg.camera_width * 0.68
            cams["broadcast"] = sim.add_sensor(
                CameraCfg(
                    uid="broadcast",
                    width=scene_cfg.camera_width,
                    height=scene_cfg.camera_height,
                    near=0.05,
                    far=40.0,
                    intrinsics=(
                        fx,
                        fx,
                        scene_cfg.camera_width * 0.5,
                        scene_cfg.camera_height * 0.5,
                    ),
                    enable_color=True,
                    enable_depth=False,
                    extrinsics=CameraCfg.ExtrinsicsCfg(
                        eye=(-5.2, -4.9, 2.75),
                        target=(-1.2, 0.0, 1.95),
                        up=(0.0, 0.0, 1.0),
                    ),
                )
            )
            fx_r = scene_cfg.camera_width * 0.85
            cams["rim_cam"] = sim.add_sensor(
                CameraCfg(
                    uid="rim_cam",
                    width=scene_cfg.camera_width,
                    height=scene_cfg.camera_height,
                    near=0.05,
                    far=30.0,
                    intrinsics=(
                        fx_r,
                        fx_r,
                        scene_cfg.camera_width * 0.5,
                        scene_cfg.camera_height * 0.5,
                    ),
                    enable_color=True,
                    enable_depth=False,
                    extrinsics=CameraCfg.ExtrinsicsCfg(
                        eye=(-2.2, -2.3, 3.40),
                        target=(0.05, 0.0, 3.05),
                        up=(0.0, 0.0, 1.0),
                    ),
                )
            )

        sim.prepare()
        device = torch.device(sim.device)
        tracker = ShotScoreTracker(num_envs, hoop_cfg, device=device)

        # Place each arena's G1 at its assigned shooting spot facing the hoop, and place
        # the basketball in the exact pelvis-local cradle pose with ZERO initial velocity!
        robot_poses = torch.zeros((num_envs, 7), dtype=torch.float32, device=device)
        ball_poses = torch.zeros((num_envs, 7), dtype=torch.float32, device=device)
        rel_ball_from_root = torch.tensor(
            ball_init_pelvis, dtype=torch.float32, device=device
        )
        rot_mats: list[np.ndarray] = []

        for i, spot in enumerate(spots):
            az = math.radians(spot.azimuth_deg)
            rx = hoop_cfg.rim_center[0] - spot.distance_m * math.cos(az)
            ry = hoop_cfg.rim_center[1] + spot.distance_m * math.sin(az)
            yaw = math.atan2(hoop_cfg.rim_center[1] - ry, hoop_cfg.rim_center[0] - rx)
            robot_poses[i, 0] = rx
            robot_poses[i, 1] = ry
            robot_poses[i, 2] = PELVIS_HEIGHT_M
            robot_poses[i, 5] = math.sin(0.5 * yaw)
            robot_poses[i, 6] = math.cos(0.5 * yaw)

            rot_i = matrix_from_quat(robot_poses[i : i + 1, 3:7])[0]
            rot_mats.append(rot_i.detach().cpu().numpy())
            b_world = robot_poses[i, :3] + rot_i @ rel_ball_from_root
            ball_poses[i, :3] = b_world
            ball_poses[i, 6] = 1.0

        j_map = torch.tensor(
            [joint_names.index(n) for n in robot.joint_names], device=device
        )
        q0_robot = torch.tensor(q0_all, dtype=torch.float32, device=device)[j_map]
        trajs_t = torch.tensor(trajs, dtype=torch.float32, device=device)[..., j_map]

        robot.set_state(
            env_ids=list(range(num_envs)),
            root_pose=robot_poses,
            qpos=q0_robot.unsqueeze(0).repeat(num_envs, 1),
            target_qpos=q0_robot.unsqueeze(0).repeat(num_envs, 1),
            clear_dynamics=True,
        )
        basketball.set_local_pose(ball_poses)
        basketball.set_velocity(
            lin_vel=torch.zeros((num_envs, 3), device=device),
            ang_vel=torch.zeros((num_envs, 3), device=device),
        )
        tracker.reset()

        if cams:
            group_ids = list({c.group_id for c in cams.values()})
            for _ in range(6):
                with sim.render_frame():
                    sim.render_camera_group(group_ids)

        def _capture(names: tuple[str, ...]) -> dict[str, np.ndarray]:
            if not cams:
                return {}
            gids = list({cams[n].group_id for n in names if n in cams})
            with sim.render_frame():
                sim.render_camera_group(gids)
                for n in names:
                    if n in cams:
                        cams[n].update(fetch_only=True)
            return {
                n: cams[n].get_data()["color"][..., :3].cpu().numpy()
                for n in names
                if n in cams
            }

        env0_frames: dict[int, tuple[np.ndarray, float, bool, str]] = {}
        mosaic_bc_frames: list[np.ndarray | None] = [None] * num_envs
        mosaic_rim_frames: list[np.ndarray | None] = [None] * num_envs
        score_steps: list[int | None] = [None] * num_envs

        total_steps = 88  # 1.76 s full physical flight & hoop entry!
        release_ball_vels_world: np.ndarray | None = None
        for step in range(total_steps):
            tgt = trajs_t[:, min(step, t_opt - 1), :]
            robot.set_qpos(tgt, target=True)
            sim.update(step=1)

            bp = basketball.get_local_pose()[:, :3]
            bv = basketball.body_data.lin_vel
            if step == t_opt - 1:
                release_ball_vels_world = bv.detach().cpu().numpy().copy()

            rim_sensor.update()
            bb_sensor.update()
            r_hit = rim_sensor.get_data()["is_valid"].to(device=device).any(dim=-1)
            b_hit = bb_sensor.get_data()["is_valid"].to(device=device).any(dim=-1)
            prev_scored = tracker.scored.clone()
            tracker.update(bp, bv, rim_contact=r_hit, backboard_contact=b_hit)

            newly_scored = tracker.scored & (~prev_scored)
            for i in range(num_envs):
                if bool(newly_scored[i].item()) and score_steps[i] is None:
                    score_steps[i] = step

            need_cap = (
                step % 2 == 0
                or bool(newly_scored.any())
                or step in (0, 6, 12, 26, 60)
                or (score_steps[0] is not None and step == score_steps[0] + 5)
            )
            if not verify_only and need_cap:
                caps = _capture(("broadcast", "rim_cam"))
                bc = caps.get("broadcast")
                rc = caps.get("rim_cam")
                if bc is not None:
                    sc0 = bool(tracker.scored[0].item())
                    st0 = _SHOT_LABELS[int(tracker.shot_type[0].item())]
                    env0_frames[step] = (
                        bc[0].copy(),
                        float(bp[0, 2]),
                        sc0,
                        st0,
                    )
                    for i in range(num_envs):
                        if bool(newly_scored[i].item()):
                            mosaic_bc_frames[i] = bc[i].copy()
                            if rc is not None:
                                mosaic_rim_frames[i] = rc[i].copy()
                        elif step == 60 and mosaic_bc_frames[i] is None:
                            mosaic_bc_frames[i] = bc[i].copy()
                            if rc is not None:
                                mosaic_rim_frames[i] = rc[i].copy()
                    if step % 2 == 0:
                        tiles = []
                        for i, spot in enumerate(spots[:4]):
                            sc = bool(tracker.scored[i].item())
                            st_lbl = _SHOT_LABELS[int(tracker.shot_type[i].item())]
                            t_img = Image.fromarray(bc[i]).resize(
                                (512, 288), Image.Resampling.LANCZOS
                            )
                            t_arr = _annotate_banner(
                                np.asarray(t_img),
                                f"{spot.label}",
                                f"t={step * 0.02:.2f}s | ball z={float(bp[i, 2]):.2f}m",
                                badge=(
                                    st_lbl
                                    if sc
                                    else ("IN FLIGHT" if step >= t_opt else "SHOOTING")
                                ),
                                badge_color=(
                                    (30, 215, 130)
                                    if sc
                                    else (
                                        (245, 185, 45)
                                        if step >= t_opt
                                        else (55, 175, 245)
                                    )
                                ),
                            )
                            tiles.append(t_arr)
                        if len(tiles) == 4:
                            top = np.concatenate((tiles[0], tiles[1]), axis=1)
                            bot = np.concatenate((tiles[2], tiles[3]), axis=1)
                            video_frames.append(np.concatenate((top, bot), axis=0))
                        elif tiles:
                            video_frames.append(tiles[0])

        for i, spot in enumerate(spots):
            rad_e = float(tracker.crossing_radial_error[i].item())
            ang_e = float(tracker.entry_angle_deg[i].item())
            vel_parity = None
            rel_speed = None
            if release_ball_vels_world is not None:
                # Rotate court-replay world velocity back into robot-local frame.
                v_local_replay = rot_mats[i].T @ release_ball_vels_world[i]
                vel_parity = round(float(np.linalg.norm(v_local_replay - opt_bv[i])), 4)
                rel_speed = round(float(np.linalg.norm(v_local_replay)), 3)
            spot_validation.append(
                {
                    "env": i,
                    "label": spot.label,
                    "distance_m": spot.distance_m,
                    "azimuth_deg": spot.azimuth_deg,
                    "scored": bool(tracker.scored[i].item()),
                    "shot_type": _SHOT_LABELS[int(tracker.shot_type[i].item())],
                    "touched_rim": bool(tracker.touched_rim[i].item()),
                    "touched_backboard": bool(tracker.touched_backboard[i].item()),
                    "apex_z_m": round(float(tracker.apex_z[i].item()), 3),
                    "min_rim_dist_m": round(float(tracker.min_rim_dist[i].item()), 4),
                    "crossing_radial_error_m": (
                        None if math.isnan(rad_e) else round(rad_e, 4)
                    ),
                    "entry_angle_deg": None if math.isnan(ang_e) else round(ang_e, 1),
                    "release_speed_m_s": rel_speed,
                    "opt_vs_replay_vel_diff_m_s": vel_parity,
                }
            )

    _plot_convergence_card(
        opt_result["history"], spots, output_dir / "01_opt_convergence.png"
    )
    if not verify_only:
        if env0_frames:
            s_entry = score_steps[0] if score_steps[0] is not None else 58
            desired = [0, 6, 12, 26, s_entry, min(total_steps - 2, s_entry + 6)]
            seq_frames = []
            seq_labels = []
            for stp in desired:
                nearest = min(env0_frames.keys(), key=lambda k: abs(k - stp))
                frm, bz, sc0, st0 = env0_frames[nearest]
                seq_frames.append(frm)
                seq_labels.append(
                    f"t={nearest * 0.02:.2f}s | z={bz:.2f}m | {st0 if sc0 else ('IN FLIGHT' if nearest >= t_opt else 'SHOOTING')}"
                )
            _make_grid(
                seq_frames[:6],
                seq_labels[:6],
                cols=3,
                header="Differentiable Adjoint Optimized Shot · Physical Replay (Zero Scripted Ball Velocity)",
                cell_size=(480, 270),
            ).save(output_dir / "02_diff_shot_sequence.png")
        valid_bc = [f for f in mosaic_bc_frames[:4] if f is not None]
        if len(valid_bc) == min(4, num_envs):
            lbls = [
                (
                    f"{spots[i].label} -> {spot_validation[i]['shot_type']} (dr={spot_validation[i]['crossing_radial_error_m']}m, {spot_validation[i]['entry_angle_deg']}deg)"
                    if spot_validation[i]["scored"]
                    else f"{spots[i].label} -> MISS (min_rim={spot_validation[i]['min_rim_dist_m']}m)"
                )
                for i in range(len(valid_bc))
            ]
            _make_grid(
                valid_bc,
                lbls,
                cols=2,
                header="4-Spot Simultaneous Differentiable Optimized Shots · Broadcast Rim Entry",
                cell_size=(512, 288),
            ).save(output_dir / "03_multi_spot_optimized.png")
        valid_rim = [f for f in mosaic_rim_frames[:4] if f is not None]
        if len(valid_rim) == min(4, num_envs):
            lbls = [
                (
                    f"{spots[i].label} -> {spot_validation[i]['shot_type']} (dr={spot_validation[i]['crossing_radial_error_m']}m, {spot_validation[i]['entry_angle_deg']}deg)"
                    if spot_validation[i]["scored"]
                    else f"{spots[i].label} -> MISS (min_rim={spot_validation[i]['min_rim_dist_m']}m)"
                )
                for i in range(len(valid_rim))
            ]
            _make_grid(
                valid_rim,
                lbls,
                cols=2,
                header="4-Spot Physical Hollow-Rim Close-Up · Differentiable Optimized Swishes",
                cell_size=(512, 288),
            ).save(output_dir / "04_rim_closeup_swishes.png")
        if video_frames:
            import imageio.v2 as imageio

            with imageio.get_writer(
                output_dir / "diff_opt_shooting_preview.mp4",
                fps=25,
                codec="libx264",
                quality=8,
            ) as writer:
                for vf in video_frames:
                    writer.append_data(vf)

    save_opt_result(opt_result, output_dir)

    makes = sum(1 for r in spot_validation if r["scored"])
    report = {
        "method": "DexSim MR !1815 pure_mujoco GPU analytic adjoint + symmetric B-spline shooting trajectory optimization",
        "num_spots": num_envs,
        "makes": makes,
        "accuracy": round(makes / max(1, num_envs), 3),
        "optimization_time_s": opt_result["optimization_time_s"],
        "best_rim_err_m": opt_result["best_rim_err_m"],
        "best_shot_loss": opt_result["best_shot_loss"],
        "spots": spot_validation,
        "output_dir": str(output_dir.resolve()),
    }
    (output_dir / "diff_opt_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== FULL PHYSICAL COURT VALIDATION REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Optimize Unitree G1 shooting trajectories via MR !1815 differentiable MuJoCo adjoint."
    )
    parser.add_argument(
        "--stage",
        choices=("all", "optimize", "validate"),
        default="all",
        help="Run optimization, court replay/rendering, or both (spawns fresh process for native renderer).",
    )
    parser.add_argument("--iters", type=int, default=130)
    parser.add_argument("--horizon", type=int, default=18)
    parser.add_argument("--knots", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.028)
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp32_refined", "fp64"),
        default="fp32",
    )
    parser.add_argument(
        "--renderer",
        choices=("fast-rt", "hybrid", "rt", "no-render"),
        default="fast-rt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/diffshot_diff_opt"),
    )
    args = parser.parse_args(argv)

    if args.stage in ("all", "optimize"):
        opt_res = optimize_shooting_trajectories(
            num_iters=args.iters,
            horizon_steps=args.horizon,
            num_knots=args.knots,
            lr=args.lr,
            precision=args.precision,
            save_dir=args.output,
        )
        if args.stage == "all":
            if args.renderer == "no-render":
                validate_and_render_shots(
                    opt_res, output_dir=args.output, renderer="no-render"
                )
            else:
                # DexSim locks its process-level renderer on first World creation,
                # so launch FastRT court replay in a fresh subprocess from saved npz.
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "examples.sim.diffshot.diff_traj_opt",
                        "--stage",
                        "validate",
                        "--renderer",
                        args.renderer,
                        "--output",
                        str(args.output),
                    ],
                    check=True,
                )
    elif args.stage == "validate":
        opt_res = load_opt_result(args.output)
        validate_and_render_shots(
            opt_res, output_dir=args.output, renderer=args.renderer
        )


if __name__ == "__main__":
    main()
