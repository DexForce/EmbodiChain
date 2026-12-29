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
"""Declarative Isaac Lab v3.0.0-aligned locomotion task and robot registry.

Each entry specifies:
- Asset source (EmbodiChain bundled USD/URDF or cached Isaac Lab v3.0 USD)
- Standing pose, PD drive gains, armature, effort limits, action scale
- Exact Isaac Lab v3.0.0 command ranges, reward weights, termination bodies,
  and official velocity-tracking success thresholds
- Domain randomization (mass, friction, reset state, velocity pushes, obs noise)
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def resolve_asset_path(rel_or_abs: str) -> str:
    """Resolve a robot or actuator file using the benchmark search order.

    Args:
        rel_or_abs: File name relative to the asset root or an absolute path.

    Returns:
        Existing cache path or the original path for a local file.
    """
    p = Path(rel_or_abs)
    if p.is_absolute() and p.exists():
        return str(p)
    roots = [
        os.environ.get("DIFF_LOCO_ASSET_DIR", ""),
        os.environ.get("EMBODICHAIN_DATA_DIR", ""),
        os.environ.get("EMBODICHAIN_DATA_ROOT", ""),
        str(Path.home() / ".cache" / "embodichain_data"),
    ]
    for root in roots:
        if not root:
            continue
        for cand in (Path(root) / "extract" / rel_or_abs, Path(root) / rel_or_abs):
            if cand.is_file() and cand.stat().st_size > 0:
                return str(cand)
    return rel_or_abs


def match_regex_map(
    names: Sequence[str], pattern_map: Mapping[str, float], default: float = 0.0
) -> list[float]:
    """Use the first pattern that matches the raw or arena-stripped name."""
    out: list[float] = []
    for raw_name in names:
        # Strip DexSim arena prefix (e.g. "arena_0_FL_hip_joint" -> "FL_hip_joint")
        clean = re.sub(r"^arena_\d+_", "", raw_name)
        val = default
        for pat, v in pattern_map.items():
            if re.fullmatch(pat, clean) or re.fullmatch(pat, raw_name):
                val = float(v)
                break
        out.append(val)
    return out


def find_matching_indices(names: Sequence[str], patterns: Sequence[str]) -> list[int]:
    """Return indices whose stripped or raw name full-matches any pattern."""
    if not patterns:
        return []
    out: list[int] = []
    for idx, raw_name in enumerate(names):
        clean = re.sub(r"^arena_\d+_", "", raw_name)
        if any(re.fullmatch(p, clean) or re.fullmatch(p, raw_name) for p in patterns):
            out.append(idx)
    return out


# Exact step-aligned Spec v1.0 budget at B=4,096:
# lcm(16, 24, 32) = 96 -> 4,096 * 96 = 393,216 steps/block
# T_max = 105 * 393,216 = 41,287,680 (H=16: 630 upds, H=24: 420 upds, H=32: 315 upds)
# eval_interval = 5 * 393,216 = 1,966,080 (22 strictly aligned eval points incl. step 0)
DEFAULT_TOTAL_STEPS: int = 41_287_680
DEFAULT_EVAL_INTERVAL_STEPS: int = 1_966_080


@dataclass(frozen=True)
class CommandSpec:
    lin_vel_x: tuple[float, float] = (-1.0, 1.0)
    lin_vel_y: tuple[float, float] = (-1.0, 1.0)
    ang_vel_z: tuple[float, float] = (-1.0, 1.0)
    heading: tuple[float, float] = (-3.14159265, 3.14159265)
    resampling_time_s: float = 10.0
    rel_standing_envs: float = 0.02
    rel_heading_envs: float = 1.0
    heading_command: bool = True
    heading_stiffness: float = 0.5


@dataclass(frozen=True)
class RewardSpec:
    # Tracking rewards (Isaac Lab v3.0.0)
    track_lin_vel_xy_weight: float = 1.5
    track_lin_vel_xy_std: float = 0.5  # sqrt(0.25)
    track_lin_vel_yaw_frame: bool = False  # True for G1/H1 bipeds
    track_ang_vel_z_weight: float = 0.75
    track_ang_vel_z_std: float = 0.5
    track_ang_vel_world_frame: bool = False  # True for G1/H1 bipeds
    # Regularization penalties
    lin_vel_z_l2: float = -2.0
    ang_vel_xy_l2: float = -0.05
    flat_orientation_l2: float = -2.5
    base_height_l2: float = 0.0
    base_height_target: float = 0.0
    dof_torques_l2: float = -0.0002
    dof_torques_joints: tuple[str, ...] = (".*",)
    dof_acc_l2: float = -2.5e-7
    dof_acc_joints: tuple[str, ...] = (".*",)
    action_rate_l2: float = -0.01
    dof_pos_limits: float = 0.0
    dof_pos_limits_joints: tuple[str, ...] = (".*",)
    soft_joint_pos_limit_factor: float = 0.9
    # Gait / contact rewards
    feet_air_time_weight: float = 0.25
    feet_air_time_threshold: float = 0.5
    feet_air_time_mode: str = "quadruped"  # "quadruped" | "biped"
    air_time_variance_weight: float = 0.0
    feet_slide_weight: float = 0.0
    undesired_contacts_weight: float = 0.0
    undesired_contacts_bodies: tuple[str, ...] = ()
    termination_penalty: float = 0.0
    # Joint deviation L1 groups: tuple of (weight, (regex_patterns...))
    joint_deviation_groups: tuple[tuple[float, tuple[str, ...]], ...] = ()


@dataclass(frozen=True)
class DRSpec:
    # Isaac Lab v3.0.0 startup & runtime DR
    base_mass_scale_range: tuple[float, float] = (1.0 / 1.25, 1.25)  # log-uniform
    friction_range: tuple[float, float] = (0.6, 1.0)
    reset_pos_xy: tuple[float, float] = (-0.5, 0.5)
    reset_yaw: tuple[float, float] = (-3.14159265, 3.14159265)
    reset_vel_range: tuple[float, float] = (-0.5, 0.5)
    reset_joint_pos_scale: tuple[float, float] = (0.5, 1.5)
    push_interval_s: tuple[float, float] = (10.0, 15.0)
    push_vel_xy: tuple[float, float] = (-0.5, 0.5)
    # Uniform observation noise half-ranges (disabled during clean eval)
    noise_lin_vel: float = 0.1
    noise_ang_vel: float = 0.2
    noise_gravity: float = 0.05
    noise_joint_pos: float = 0.01
    noise_joint_vel: float = 1.5


@dataclass(frozen=True)
class LocoTaskSpec:
    task_id: str
    isaac_env_id: str
    asset_relpath: str
    embodichain_robot_id: str | None = None
    # Simulation timing (Isaac Lab v3.0.0 standard: 200 Hz sim, 50 Hz ctrl, 20s ep)
    physics_dt: float = 0.005
    decimation: int = 4
    max_episode_steps: int = 1000
    nconmax: int = 48
    njmax: int = 192
    solver_iterations: int = 40
    solver_cone: str = "pyramidal"
    solver_impratio: float = 1.0
    # Robot kinematics & drives
    init_root_pos: tuple[float, float, float] = (0.0, 0.0, 0.35)
    default_joint_pos: dict[str, float] = field(default_factory=dict)
    stiffness: dict[str, float] = field(default_factory=dict)
    damping: dict[str, float] = field(default_factory=dict)
    armature: dict[str, float] = field(default_factory=dict)
    effort_limit: dict[str, float] = field(default_factory=dict)
    action_scale: float = 0.25
    action_clip: float = 10.0
    # Body semantics
    root_body_pattern: str = "base_link|base|pelvis"
    termination_body_patterns: tuple[str, ...] = ("base_link", "base")
    termination_min_z: float = 0.15
    termination_max_tilt_cos: float = 0.25  # terminate if -g_local_z < this (~75 deg)
    foot_body_patterns: tuple[str, ...] = (".*_calf", ".*_foot")
    foot_local_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Optional multi-point sole contacts in foot body frame (e.g. toe + heel for flat-sole bipeds)
    foot_sole_points_local: tuple[tuple[float, float, float], ...] = ()
    foot_radius_approx: float = 0.025
    mass_dr_body_pattern: str = "base_link|base|torso_link"
    # MDP & evaluation
    commands: CommandSpec = field(default_factory=CommandSpec)
    rewards: RewardSpec = field(default_factory=RewardSpec)
    dr: DRSpec = field(default_factory=DRSpec)
    # Official Isaac Lab v3.0.0 velocity success thresholds
    vel_xy_success_th: float = 0.5
    vel_yaw_success_th: float = 0.4
    strict_xy_success_th: float = 0.25
    strict_yaw_success_th: float = 0.25
    # Default actor/critic network architecture (matched across all 4 methods)
    policy_hidden: tuple[int, ...] = (128, 128, 128)
    # Default training step budget for full benchmark runs (B=4096 unified, exact LCM step grid)
    default_total_steps: int = DEFAULT_TOTAL_STEPS
    default_eval_interval_steps: int = DEFAULT_EVAL_INTERVAL_STEPS
    # Terrain configuration ("flat" | "rough_hfield") — aligned with Isaac Lab v3.0.0 17x11=187 rays
    terrain_mode: str = "flat"
    height_scan_grid: tuple[int, int] = (17, 11)
    height_scan_extent: tuple[float, float] = (1.6, 1.0)
    noise_height_scan: float = 0.1
    # Optional explicit differentiable actuator config (None => native MuJoCo implicit PD)
    actuator_cfg: dict[str, Any] | None = None
    # Reward preset ("standard" | "spot")
    reward_preset: str = "standard"
    # Unified smooth differentiable reward parameters (Spec v1.0 §4.1, used when reward_mode="diff_smooth")
    smooth_lin_vel_pot_weight: float = 2.5
    smooth_ang_vel_pot_weight: float = 0.75
    smooth_foot_clearance_weight: float = 0.5
    smooth_foot_clearance_target: float = 0.09
    smooth_foot_slide_weight: float = -0.15
    smooth_foot_slide_gate_h: float = 0.04
    smooth_safe_barrier_weight: float = 15.0
    smooth_safe_root_z: float = 0.0  # 0.0 => auto 0.72 * init_root_pos[2]
    smooth_safe_tilt_cos: float = 0.65
    smooth_undesired_clearance_h: float = 0.12
    # Minimal diff_smooth_v2 parameters (only active when reward_mode="diff_smooth_v2"; v1 unchanged)
    smooth_v2_alive_bonus: float = 2.5
    smooth_v2_lin_vel_weight: float = 1.5
    smooth_v2_ang_vel_weight: float = 1.0
    smooth_v2_charb_delta: float = 0.25

    def resolved_asset_path(self) -> str:
        return resolve_asset_path(self.asset_relpath)


# ---------------------------------------------------------------------------
# Task Definitions (P0 Cohort + P1 Ready)
# ---------------------------------------------------------------------------

GO2_FLAT_SPEC = LocoTaskSpec(
    task_id="go2_flat",
    isaac_env_id="Isaac-Velocity-Flat-UnitreeGo2",
    asset_relpath="UnitreeGo2Locomotion/go2.usda",
    embodichain_robot_id="UnitreeGo2",
    nconmax=48,
    njmax=160,
    init_root_pos=(0.0, 0.0, 0.36),
    default_joint_pos={
        "FL_hip_joint": 0.1,
        "RL_hip_joint": 0.1,
        "FR_hip_joint": -0.1,
        "RR_hip_joint": -0.1,
        "F[LR]_thigh_joint": 0.8,
        "R[LR]_thigh_joint": 1.0,
        ".*_calf_joint": -1.5,
    },
    # Isaac Lab v3.0 UNITREE_GO2_CFG (kp=25, kd=0.5, arm=0.02)
    stiffness={".*_hip_joint": 25.0, ".*_thigh_joint": 25.0, ".*_calf_joint": 25.0},
    damping={".*_hip_joint": 0.5, ".*_thigh_joint": 0.5, ".*_calf_joint": 0.5},
    armature={".*": 0.02},
    effort_limit={".*_hip_joint": 23.7, ".*_thigh_joint": 23.7, ".*_calf_joint": 45.43},
    action_scale=0.25,
    root_body_pattern="base_link|base",
    termination_body_patterns=("base_link", "base"),
    termination_min_z=0.14,
    foot_body_patterns=(".*_calf",),
    foot_local_offset=(0.0, 0.0, -0.213),
    foot_radius_approx=0.022,
    mass_dr_body_pattern="base_link|base",
    commands=CommandSpec(
        lin_vel_x=(-1.0, 1.0),
        lin_vel_y=(-1.0, 1.0),
        ang_vel_z=(-1.0, 1.0),
    ),
    rewards=RewardSpec(
        track_lin_vel_xy_weight=1.5,
        track_lin_vel_xy_std=0.5,
        track_lin_vel_yaw_frame=False,
        track_ang_vel_z_weight=0.75,
        track_ang_vel_z_std=0.5,
        track_ang_vel_world_frame=False,
        lin_vel_z_l2=-2.0,
        ang_vel_xy_l2=-0.05,
        flat_orientation_l2=-2.5,
        base_height_l2=-30.0,
        base_height_target=0.34,
        dof_torques_l2=-0.0002,
        dof_acc_l2=-2.5e-7,
        action_rate_l2=-0.005,
        feet_air_time_weight=0.25,
        feet_air_time_threshold=0.5,
        feet_air_time_mode="quadruped",
        feet_slide_weight=0.0,
        termination_penalty=0.0,
    ),
    dr=DRSpec(
        base_mass_scale_range=(1.0 / 1.25, 1.25),
        friction_range=(0.6, 1.0),
        reset_joint_pos_scale=(0.5, 1.5),
    ),
    vel_xy_success_th=0.5,
    vel_yaw_success_th=0.4,
    policy_hidden=(128, 128, 128),
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
    smooth_foot_clearance_target=0.08,
    smooth_foot_slide_gate_h=0.038,
)


G1_29DOF_FLAT_SPEC = LocoTaskSpec(
    task_id="g1_29dof_flat",
    isaac_env_id="Isaac-Velocity-Flat-G1",
    asset_relpath="UnitreeG1Locomotion/g1.usda",
    embodichain_robot_id="UnitreeG1",
    nconmax=48,
    njmax=224,
    init_root_pos=(0.0, 0.0, 0.80),
    default_joint_pos={
        ".*_hip_pitch_joint": -0.1,
        ".*_knee_joint": 0.3,
        ".*_ankle_pitch_joint": -0.2,
        ".*_shoulder_pitch_joint": 0.35,
        "left_shoulder_roll_joint": 0.18,
        "right_shoulder_roll_joint": -0.18,
        ".*_elbow_joint": 0.87,
        ".*": 0.0,
    },
    # EmbodiChain UnitreeG1Locomotion verified physical PD gains
    stiffness={
        ".*_hip_pitch_joint": 40.18,
        ".*_hip_roll_joint": 99.10,
        ".*_hip_yaw_joint": 40.18,
        ".*_knee_joint": 99.10,
        ".*_ankle_.*": 28.50,
        "waist_yaw_joint": 40.18,
        "waist_roll_joint": 28.50,
        "waist_pitch_joint": 28.50,
        ".*_shoulder_.*": 14.25,
        ".*_elbow_joint": 14.25,
        ".*_wrist_roll_joint": 14.25,
        ".*_wrist_pitch_joint": 16.78,
        ".*_wrist_yaw_joint": 16.78,
    },
    damping={
        ".*_hip_pitch_joint": 2.56,
        ".*_hip_roll_joint": 6.31,
        ".*_hip_yaw_joint": 2.56,
        ".*_knee_joint": 6.31,
        ".*_ankle_.*": 1.81,
        "waist_yaw_joint": 2.56,
        "waist_roll_joint": 1.81,
        "waist_pitch_joint": 1.81,
        ".*_shoulder_.*": 0.91,
        ".*_elbow_joint": 0.91,
        ".*_wrist_roll_joint": 0.91,
        ".*_wrist_pitch_joint": 1.07,
        ".*_wrist_yaw_joint": 1.07,
    },
    armature={
        ".*_hip_pitch_joint": 0.010,
        ".*_hip_roll_joint": 0.025,
        ".*_hip_yaw_joint": 0.010,
        ".*_knee_joint": 0.025,
        ".*_ankle_.*": 0.007,
        "waist_.*": 0.010,
        ".*_shoulder_.*": 0.004,
        ".*_elbow_.*": 0.004,
        ".*_wrist_.*": 0.004,
    },
    effort_limit={
        ".*_hip_pitch_joint": 88.0,
        ".*_hip_roll_joint": 139.0,
        ".*_hip_yaw_joint": 88.0,
        ".*_knee_joint": 139.0,
        ".*_ankle_.*": 50.0,
        "waist_yaw_joint": 88.0,
        "waist_roll_joint": 50.0,
        "waist_pitch_joint": 50.0,
        ".*_shoulder_.*": 25.0,
        ".*_elbow_.*": 25.0,
        ".*_wrist_.*": 25.0,
    },
    action_scale=0.5,
    root_body_pattern="pelvis",
    termination_body_patterns=("torso_link", "pelvis"),
    termination_min_z=0.40,
    foot_body_patterns=(".*_ankle_roll_link",),
    foot_local_offset=(0.0, 0.0, -0.03),
    foot_sole_points_local=((0.12, 0.0, -0.035), (-0.05, 0.0, -0.035)),
    foot_radius_approx=0.035,
    mass_dr_body_pattern="torso_link",
    commands=CommandSpec(
        lin_vel_x=(0.0, 1.0),
        lin_vel_y=(-0.5, 0.5),
        ang_vel_z=(-1.0, 1.0),
    ),
    rewards=RewardSpec(
        track_lin_vel_xy_weight=1.0,
        track_lin_vel_xy_std=0.5,
        track_lin_vel_yaw_frame=True,
        track_ang_vel_z_weight=1.0,
        track_ang_vel_z_std=0.5,
        track_ang_vel_world_frame=True,
        lin_vel_z_l2=-0.2,
        ang_vel_xy_l2=-0.05,
        flat_orientation_l2=-1.0,
        dof_torques_l2=-2.0e-6,
        dof_torques_joints=(".*_hip_.*", ".*_knee_joint"),
        dof_acc_l2=-1.0e-7,
        dof_acc_joints=(".*_hip_.*", ".*_knee_joint"),
        action_rate_l2=-0.005,
        dof_pos_limits=-1.0,
        dof_pos_limits_joints=(".*_ankle_pitch_joint", ".*_ankle_roll_joint"),
        feet_air_time_weight=0.75,
        feet_air_time_threshold=0.4,
        feet_air_time_mode="biped",
        feet_slide_weight=-0.1,
        termination_penalty=-200.0,
        joint_deviation_groups=(
            (-0.1, (".*_hip_yaw_joint", ".*_hip_roll_joint")),
            (-0.1, (".*_shoulder_.*", ".*_elbow_.*", ".*_wrist_.*")),
            (-0.1, ("waist_.*",)),
        ),
    ),
    dr=DRSpec(
        base_mass_scale_range=(1.0 / 1.25, 1.25),
        friction_range=(0.6, 1.0),
        reset_joint_pos_scale=(1.0, 1.0),
    ),
    vel_xy_success_th=0.5,
    vel_yaw_success_th=0.8,
    policy_hidden=(256, 128, 128),
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
    smooth_foot_clearance_weight=0.6,
    smooth_foot_clearance_target=0.08,
    smooth_foot_slide_weight=-0.20,
    smooth_foot_slide_gate_h=0.030,
    smooth_safe_barrier_weight=20.0,
)


G1_37DOF_FLAT_SPEC = LocoTaskSpec(
    task_id="g1_37dof_flat",
    isaac_env_id="Isaac-Velocity-Flat-G1",
    asset_relpath="UnitreeG1Rough/g1.usda",
    embodichain_robot_id=None,
    nconmax=24,
    njmax=192,
    init_root_pos=(0.0, 0.0, 0.74),
    # Exact Isaac Lab v3.0 G1_MINIMAL_CFG
    default_joint_pos={
        ".*_hip_pitch_joint": -0.20,
        ".*_knee_joint": 0.42,
        ".*_ankle_pitch_joint": -0.23,
        ".*_elbow_pitch_joint": 0.87,
        "left_shoulder_roll_joint": 0.16,
        "left_shoulder_pitch_joint": 0.35,
        "right_shoulder_roll_joint": -0.16,
        "right_shoulder_pitch_joint": 0.35,
        "left_one_joint": 1.0,
        "right_one_joint": -1.0,
        "left_two_joint": 0.52,
        "right_two_joint": -0.52,
        ".*": 0.0,
    },
    stiffness={
        ".*_hip_yaw_joint": 150.0,
        ".*_hip_roll_joint": 150.0,
        ".*_hip_pitch_joint": 200.0,
        ".*_knee_joint": 200.0,
        "torso_joint": 200.0,
        ".*_ankle_pitch_joint": 20.0,
        ".*_ankle_roll_joint": 20.0,
        ".*_shoulder_.*": 40.0,
        ".*_elbow_.*": 40.0,
        ".*_(zero|one|two|three|four|five|six)_joint": 40.0,
    },
    damping={
        ".*_hip_.*": 5.0,
        ".*_knee_joint": 5.0,
        "torso_joint": 5.0,
        ".*_ankle_.*": 2.0,
        ".*_shoulder_.*": 10.0,
        ".*_elbow_.*": 10.0,
        ".*_(zero|one|two|three|four|five|six)_joint": 10.0,
    },
    armature={
        ".*_hip_.*": 0.01,
        ".*_knee_joint": 0.01,
        "torso_joint": 0.01,
        ".*_ankle_.*": 0.01,
        ".*_shoulder_.*": 0.01,
        ".*_elbow_.*": 0.01,
        ".*_(zero|one|two|three|four|five|six)_joint": 0.001,
    },
    effort_limit={
        ".*_ankle_.*": 20.0,
        ".*_hip_.*": 300.0,
        ".*_knee_joint": 300.0,
        "torso_joint": 300.0,
        ".*_shoulder_.*": 300.0,
        ".*_elbow_.*": 300.0,
        ".*_(zero|one|two|three|four|five|six)_joint": 300.0,
    },
    action_scale=0.5,
    root_body_pattern="pelvis",
    termination_body_patterns=("torso_link",),
    termination_min_z=0.38,
    foot_body_patterns=(".*_ankle_roll_link",),
    foot_local_offset=(0.0, 0.0, -0.03),
    foot_sole_points_local=((0.12, 0.0, -0.035), (-0.05, 0.0, -0.035)),
    foot_radius_approx=0.04,
    mass_dr_body_pattern="torso_link",
    commands=CommandSpec(
        lin_vel_x=(0.0, 1.0),
        lin_vel_y=(-0.5, 0.5),
        ang_vel_z=(-1.0, 1.0),
    ),
    rewards=RewardSpec(
        track_lin_vel_xy_weight=1.0,
        track_lin_vel_xy_std=0.5,
        track_lin_vel_yaw_frame=True,
        track_ang_vel_z_weight=1.0,
        track_ang_vel_z_std=0.5,
        track_ang_vel_world_frame=True,
        lin_vel_z_l2=-0.2,
        ang_vel_xy_l2=-0.05,
        flat_orientation_l2=-1.0,
        dof_torques_l2=-2.0e-6,
        dof_torques_joints=(".*_hip_.*", ".*_knee_joint"),
        dof_acc_l2=-1.0e-7,
        dof_acc_joints=(".*_hip_.*", ".*_knee_joint"),
        action_rate_l2=-0.005,
        dof_pos_limits=-1.0,
        dof_pos_limits_joints=(".*_ankle_pitch_joint", ".*_ankle_roll_joint"),
        feet_air_time_weight=0.75,
        feet_air_time_threshold=0.4,
        feet_air_time_mode="biped",
        feet_slide_weight=-0.1,
        termination_penalty=-200.0,
        joint_deviation_groups=(
            (-0.1, (".*_hip_yaw_joint", ".*_hip_roll_joint")),
            (
                -0.1,
                (
                    ".*_shoulder_pitch_joint",
                    ".*_shoulder_roll_joint",
                    ".*_shoulder_yaw_joint",
                    ".*_elbow_pitch_joint",
                    ".*_elbow_roll_joint",
                ),
            ),
            (
                -0.05,
                (
                    ".*_five_joint",
                    ".*_three_joint",
                    ".*_six_joint",
                    ".*_four_joint",
                    ".*_zero_joint",
                    ".*_one_joint",
                    ".*_two_joint",
                ),
            ),
            (-0.1, ("torso_joint",)),
        ),
    ),
    dr=DRSpec(
        base_mass_scale_range=(1.0 / 1.25, 1.25),
        friction_range=(0.6, 1.0),
        reset_joint_pos_scale=(1.0, 1.0),
    ),
    vel_xy_success_th=0.5,
    vel_yaw_success_th=0.8,
    policy_hidden=(256, 128, 128),
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
    smooth_foot_clearance_weight=0.6,
    smooth_foot_clearance_target=0.08,
    smooth_foot_slide_weight=-0.20,
    smooth_foot_slide_gate_h=0.030,
    smooth_safe_barrier_weight=20.0,
)


H1_FLAT_SPEC = LocoTaskSpec(
    task_id="h1_flat",
    isaac_env_id="Isaac-Velocity-Flat-H1",
    asset_relpath="UnitreeH1Usd/H1_usd/h1.usda",
    embodichain_robot_id=None,
    nconmax=48,
    njmax=192,
    init_root_pos=(0.0, 0.0, 1.05),
    # Exact Isaac Lab v3.0 H1_MINIMAL_CFG
    default_joint_pos={
        ".*_hip_yaw_joint": 0.0,
        ".*_hip_roll_joint": 0.0,
        ".*_hip_pitch_joint": -0.28,
        ".*_knee_joint": 0.79,
        ".*_ankle_joint": -0.52,
        "torso_joint": 0.0,
        ".*_shoulder_pitch_joint": 0.28,
        ".*_shoulder_roll_joint": 0.0,
        ".*_shoulder_yaw_joint": 0.0,
        ".*_elbow_joint": 0.52,
        ".*": 0.0,
    },
    stiffness={
        ".*_hip_yaw.*": 150.0,
        ".*_hip_roll.*": 150.0,
        ".*_hip_pitch.*": 200.0,
        ".*_knee.*": 200.0,
        "torso.*": 200.0,
        ".*_ankle.*": 20.0,
        ".*_shoulder_.*": 40.0,
        ".*_elbow.*": 40.0,
    },
    damping={
        ".*_hip_.*": 5.0,
        ".*_knee.*": 5.0,
        "torso.*": 5.0,
        ".*_ankle.*": 4.0,
        ".*_shoulder_.*": 10.0,
        ".*_elbow.*": 10.0,
    },
    armature={".*": 0.01},
    effort_limit={
        ".*_ankle.*": 100.0,
        ".*_hip_.*": 300.0,
        ".*_knee.*": 300.0,
        "torso.*": 300.0,
        ".*_shoulder_.*": 300.0,
        ".*_elbow.*": 300.0,
    },
    action_scale=0.5,
    root_body_pattern="pelvis",
    termination_body_patterns=(".*torso_link", "pelvis"),
    termination_min_z=0.50,
    foot_body_patterns=(".*ankle_link",),
    foot_local_offset=(0.0, 0.0, -0.04),
    # Exact mj_model H1 box sole corners: pos=(0.05,0,-0.05), half_size=(0.14,0.015,0.012)
    foot_sole_points_local=((0.19, 0.0, -0.062), (-0.09, 0.0, -0.062)),
    foot_radius_approx=0.05,
    mass_dr_body_pattern="torso_link",
    commands=CommandSpec(
        lin_vel_x=(0.0, 1.0),
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(-1.0, 1.0),
    ),
    rewards=RewardSpec(
        track_lin_vel_xy_weight=1.0,
        track_lin_vel_xy_std=0.5,
        track_lin_vel_yaw_frame=True,
        track_ang_vel_z_weight=1.0,
        track_ang_vel_z_std=0.5,
        track_ang_vel_world_frame=True,
        lin_vel_z_l2=0.0,
        ang_vel_xy_l2=-0.05,
        flat_orientation_l2=-1.0,
        dof_torques_l2=0.0,
        dof_acc_l2=-1.25e-7,
        action_rate_l2=-0.005,
        dof_pos_limits=-1.0,
        dof_pos_limits_joints=(".*_ankle.*",),
        feet_air_time_weight=1.0,
        feet_air_time_threshold=0.6,
        feet_air_time_mode="biped",
        air_time_variance_weight=-2.0,
        feet_slide_weight=-0.25,
        termination_penalty=-200.0,
        joint_deviation_groups=(
            (-0.2, (".*_hip_yaw.*", ".*_hip_roll.*")),
            (-0.2, (".*_shoulder_.*", ".*_elbow.*")),
            (-0.1, ("torso.*",)),
        ),
    ),
    dr=DRSpec(
        base_mass_scale_range=(1.0 / 1.25, 1.25),
        friction_range=(0.6, 1.0),
        reset_joint_pos_scale=(1.0, 1.0),
    ),
    vel_xy_success_th=0.5,
    vel_yaw_success_th=0.8,
    policy_hidden=(128, 128, 128),
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
    smooth_foot_clearance_weight=0.75,
    smooth_foot_clearance_target=0.08,
    smooth_foot_slide_weight=-0.25,
    smooth_foot_slide_gate_h=0.030,
    smooth_safe_barrier_weight=20.0,
)


ANYMAL_C_FLAT_SPEC = LocoTaskSpec(
    task_id="anymal_c_flat",
    isaac_env_id="IsaacContrib-Velocity-Flat-AnymalC",
    asset_relpath="ANYmalCLocomotion/usd/anymal_c.usda",
    embodichain_robot_id="ANYmalC",
    nconmax=48,
    njmax=160,
    init_root_pos=(0.0, 0.0, 0.60),
    default_joint_pos={
        ".*HAA": 0.0,
        ".*F_HFE": 0.4,
        ".*H_HFE": -0.4,
        ".*F_KFE": -0.8,
        ".*H_KFE": 0.8,
    },
    stiffness={".*": 40.0},
    damping={".*": 5.0},
    armature={".*": 0.01},
    effort_limit={".*": 80.0},
    action_scale=0.5,
    root_body_pattern="base",
    termination_body_patterns=("base",),
    termination_min_z=0.25,
    foot_body_patterns=(".*_FOOT",),
    foot_local_offset=(0.0, 0.0, 0.0),
    foot_radius_approx=0.032,
    mass_dr_body_pattern="base",
    commands=CommandSpec(
        lin_vel_x=(-1.0, 1.0),
        lin_vel_y=(-1.0, 1.0),
        ang_vel_z=(-1.0, 1.0),
    ),
    rewards=RewardSpec(
        track_lin_vel_xy_weight=1.0,
        track_lin_vel_xy_std=0.5,
        track_ang_vel_z_weight=0.5,
        track_ang_vel_z_std=0.5,
        lin_vel_z_l2=-2.0,
        ang_vel_xy_l2=-0.05,
        flat_orientation_l2=-5.0,
        dof_torques_l2=-2.5e-5,
        dof_acc_l2=-2.5e-7,
        action_rate_l2=-0.01,
        feet_air_time_weight=0.5,
        feet_air_time_threshold=0.5,
        feet_air_time_mode="quadruped",
    ),
    dr=DRSpec(
        base_mass_scale_range=(1.0 / 1.25, 1.25),
        friction_range=(0.6, 1.0),
        reset_joint_pos_scale=(0.5, 1.5),
    ),
    vel_xy_success_th=0.5,
    vel_yaw_success_th=0.4,
    policy_hidden=(128, 128, 128),
    default_total_steps=12_000_000,
    default_eval_interval_steps=400_000,
)


GO1_FLAT_SPEC = LocoTaskSpec(
    task_id="go1_flat",
    isaac_env_id="IsaacContrib-Velocity-Flat-UnitreeGo1",
    asset_relpath="UnitreeGo1Locomotion/go1.usda",
    embodichain_robot_id="UnitreeGo1",
    nconmax=48,
    njmax=160,
    init_root_pos=(0.0, 0.0, 0.34),
    default_joint_pos={
        "FL_hip_joint": 0.1,
        "RL_hip_joint": 0.1,
        "FR_hip_joint": -0.1,
        "RR_hip_joint": -0.1,
        "F[LR]_thigh_joint": 0.8,
        "R[LR]_thigh_joint": 1.0,
        ".*_calf_joint": -1.5,
    },
    stiffness={".*_hip_joint": 20.0, ".*_thigh_joint": 20.0, ".*_calf_joint": 25.0},
    damping={".*_hip_joint": 0.8, ".*_thigh_joint": 0.8, ".*_calf_joint": 1.0},
    armature={".*": 0.01},
    effort_limit={".*_hip_joint": 23.7, ".*_thigh_joint": 23.7, ".*_calf_joint": 35.55},
    action_scale=0.25,
    root_body_pattern="trunk|base_link|base",
    termination_body_patterns=("trunk", "base_link", "base"),
    termination_min_z=0.14,
    foot_body_patterns=(".*_foot", ".*_calf"),
    foot_local_offset=(0.0, 0.0, 0.0),
    foot_radius_approx=0.022,
    mass_dr_body_pattern="trunk|base_link|base",
    commands=CommandSpec(
        lin_vel_x=(-1.0, 1.0),
        lin_vel_y=(-1.0, 1.0),
        ang_vel_z=(-1.0, 1.0),
    ),
    rewards=RewardSpec(
        track_lin_vel_xy_weight=1.5,
        track_lin_vel_xy_std=0.5,
        track_ang_vel_z_weight=0.75,
        track_ang_vel_z_std=0.5,
        lin_vel_z_l2=-2.0,
        ang_vel_xy_l2=-0.05,
        flat_orientation_l2=-2.5,
        dof_torques_l2=-0.0002,
        dof_acc_l2=-2.5e-7,
        action_rate_l2=-0.01,
        feet_air_time_weight=0.25,
        feet_air_time_threshold=0.5,
        feet_air_time_mode="quadruped",
    ),
    dr=DRSpec(
        base_mass_scale_range=(1.0 / 1.25, 1.25),
        friction_range=(0.6, 1.0),
        reset_joint_pos_scale=(0.5, 1.5),
    ),
    vel_xy_success_th=0.5,
    vel_yaw_success_th=0.4,
    policy_hidden=(128, 128, 128),
    default_total_steps=12_000_000,
    default_eval_interval_steps=400_000,
)


# ---------------------------------------------------------------------------
# P2 Rough Terrain Tasks (Heightfield + DexSim differentiable hfield_contact_mode='manifold')
# ---------------------------------------------------------------------------


def _make_rough_spec(
    flat: LocoTaskSpec,
    *,
    task_id: str,
    isaac_env_id: str,
    flat_orientation_l2: float,
    undesired_contacts_weight: float = -1.0,
    undesired_contacts_bodies: tuple[str, ...] = (),
    nconmax: int = 64,
    njmax: int = 256,
    default_total_steps: int | None = None,
    default_eval_interval_steps: int | None = None,
    policy_hidden: tuple[int, ...] = (256, 128, 128),
) -> LocoTaskSpec:
    from dataclasses import replace

    rough_rew = replace(
        flat.rewards,
        flat_orientation_l2=flat_orientation_l2,
        undesired_contacts_weight=undesired_contacts_weight,
        undesired_contacts_bodies=undesired_contacts_bodies,
    )
    return replace(
        flat,
        task_id=task_id,
        isaac_env_id=isaac_env_id,
        terrain_mode="rough_hfield",
        nconmax=nconmax,
        njmax=njmax,
        rewards=rough_rew,
        policy_hidden=policy_hidden,
        default_total_steps=(
            flat.default_total_steps
            if default_total_steps is None
            else default_total_steps
        ),
        default_eval_interval_steps=(
            flat.default_eval_interval_steps
            if default_eval_interval_steps is None
            else default_eval_interval_steps
        ),
    )


GO2_ROUGH_SPEC = _make_rough_spec(
    GO2_FLAT_SPEC,
    task_id="go2_rough",
    isaac_env_id="Isaac-Velocity-Rough-UnitreeGo2",
    flat_orientation_l2=0.0,  # Exact Isaac Lab UnitreeGo2RoughEnvCfg
    undesired_contacts_weight=-1.0,
    undesired_contacts_bodies=(".*_thigh",),
    nconmax=64,
    njmax=224,
    default_total_steps=12_000_000,
    default_eval_interval_steps=500_000,
    policy_hidden=(256, 128, 128),
)

H1_ROUGH_SPEC = _make_rough_spec(
    H1_FLAT_SPEC,
    task_id="h1_rough",
    isaac_env_id="Isaac-Velocity-Rough-H1",
    flat_orientation_l2=-0.5,
    undesired_contacts_weight=0.0,
    nconmax=64,
    njmax=256,
    default_total_steps=16_000_000,
    default_eval_interval_steps=800_000,
    policy_hidden=(256, 128, 128),
)

G1_29DOF_ROUGH_SPEC = _make_rough_spec(
    G1_29DOF_FLAT_SPEC,
    task_id="g1_29dof_rough",
    isaac_env_id="Isaac-Velocity-Rough-G1",
    flat_orientation_l2=-0.5,
    undesired_contacts_weight=0.0,
    nconmax=64,
    njmax=256,
    default_total_steps=16_000_000,
    default_eval_interval_steps=800_000,
    policy_hidden=(256, 128, 128),
)

G1_37DOF_ROUGH_SPEC = _make_rough_spec(
    G1_37DOF_FLAT_SPEC,
    task_id="g1_37dof_rough",
    isaac_env_id="Isaac-Velocity-Rough-G1",
    flat_orientation_l2=-0.5,
    undesired_contacts_weight=0.0,
    nconmax=48,
    njmax=224,
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
    policy_hidden=(256, 128, 128),
)

ANYMAL_C_ROUGH_SPEC = _make_rough_spec(
    ANYMAL_C_FLAT_SPEC,
    task_id="anymal_c_rough",
    isaac_env_id="IsaacContrib-Velocity-Rough-AnymalC",
    flat_orientation_l2=0.0,  # Exact Isaac Lab AnymalCRoughEnvCfg
    undesired_contacts_weight=-1.0,
    undesired_contacts_bodies=(".*THIGH", ".*thigh"),
    nconmax=64,
    njmax=224,
    default_total_steps=12_000_000,
    default_eval_interval_steps=500_000,
    policy_hidden=(256, 128, 128),
)

GO1_ROUGH_SPEC = _make_rough_spec(
    GO1_FLAT_SPEC,
    task_id="go1_rough",
    isaac_env_id="IsaacContrib-Velocity-Rough-UnitreeGo1",
    flat_orientation_l2=0.0,  # Exact Isaac Lab UnitreeGo1RoughEnvCfg
    undesired_contacts_weight=-1.0,
    undesired_contacts_bodies=(".*_thigh",),
    nconmax=64,
    njmax=224,
    default_total_steps=12_000_000,
    default_eval_interval_steps=500_000,
    policy_hidden=(256, 128, 128),
)
from dataclasses import replace as _dc_replace

GO1_ROUGH_SPEC = _dc_replace(GO1_ROUGH_SPEC, foot_body_patterns=(".*_foot",))


# ---------------------------------------------------------------------------
# Expanded Isaac Lab v3.0.0 Cohort (Cassie, Unitree A1, ANYmal-B, ANYmal-D, Spot)
# + Strict-Actuator Variants for Go2, Go1, ANYmal-C
# ---------------------------------------------------------------------------

# Official Boston Dynamics AI Institute knee lookup table (from IsaacLab spot.py)
_SPOT_KNEE_LOOKUP: tuple[tuple[float, float, float], ...] = (
    (-2.792900, -24.776718, 37.165077),
    (-2.767442, -26.290108, 39.435162),
    (-2.741984, -27.793369, 41.690054),
    (-2.716526, -29.285997, 43.928996),
    (-2.691068, -30.767536, 46.151304),
    (-2.665610, -32.237423, 48.356134),
    (-2.640152, -33.695168, 50.542751),
    (-2.614694, -35.140221, 52.710331),
    (-2.589236, -36.572052, 54.858078),
    (-2.563778, -37.990086, 56.985128),
    (-2.538320, -39.393730, 59.090595),
    (-2.512862, -40.782406, 61.173609),
    (-2.487404, -42.155487, 63.233231),
    (-2.461946, -43.512371, 65.268557),
    (-2.436488, -44.852371, 67.278557),
    (-2.411030, -46.174873, 69.262310),
    (-2.385572, -47.479156, 71.218735),
    (-2.360114, -48.764549, 73.146824),
    (-2.334656, -50.030334, 75.045502),
    (-2.309198, -51.275761, 76.913641),
    (-2.283740, -52.500103, 78.750154),
    (-2.258282, -53.702587, 80.553881),
    (-2.232824, -54.882442, 82.323664),
    (-2.207366, -56.038860, 84.058290),
    (-2.181908, -57.171028, 85.756542),
    (-2.156450, -58.278133, 87.417200),
    (-2.130992, -59.359314, 89.038971),
    (-2.105534, -60.413738, 90.620607),
    (-2.080076, -61.440529, 92.160793),
    (-2.054618, -62.438812, 93.658218),
    (-2.029160, -63.407692, 95.111538),
    (-2.003702, -64.346268, 96.519402),
    (-1.978244, -65.253670, 97.880505),
    (-1.952786, -66.128944, 99.193417),
    (-1.927328, -66.971176, 100.456764),
    (-1.901870, -67.779457, 101.669186),
    (-1.876412, -68.552864, 102.829296),
    (-1.850954, -69.290451, 103.935677),
    (-1.825496, -69.991325, 104.986988),
    (-1.800038, -70.654541, 105.981812),
    (-1.774580, -71.279190, 106.918785),
    (-1.749122, -71.864319, 107.796478),
    (-1.723664, -72.409088, 108.613632),
    (-1.698206, -72.912567, 109.368851),
    (-1.672748, -73.373871, 110.060806),
    (-1.647290, -73.792130, 110.688194),
    (-1.621832, -74.166512, 111.249767),
    (-1.596374, -74.496147, 111.744221),
    (-1.570916, -74.780251, 112.170376),
    (-1.545458, -75.017998, 112.526997),
    (-1.520000, -75.208656, 112.812984),
    (-1.494542, -75.351448, 113.027172),
    (-1.469084, -75.445686, 113.168530),
    (-1.443626, -75.490677, 113.236015),
    (-1.418168, -75.485771, 113.228657),
    (-1.392710, -75.430344, 113.145515),
    (-1.367252, -75.323830, 112.985744),
    (-1.341794, -75.165688, 112.748531),
    (-1.316336, -74.955406, 112.433109),
    (-1.290878, -74.692551, 112.038826),
    (-1.265420, -74.376694, 111.565041),
    (-1.239962, -74.007477, 111.011215),
    (-1.214504, -73.584579, 110.376869),
    (-1.189046, -73.107742, 109.661613),
    (-1.163588, -72.576752, 108.865128),
    (-1.138130, -71.991455, 107.987183),
    (-1.112672, -71.351707, 107.027561),
    (-1.087214, -70.657486, 105.986229),
    (-1.061756, -69.908813, 104.863220),
    (-1.036298, -69.105721, 103.658581),
    (-1.010840, -68.248337, 102.372505),
    (-0.985382, -67.336861, 101.005291),
    (-0.959924, -66.371513, 99.557270),
    (-0.934466, -65.352615, 98.028923),
    (-0.909008, -64.280533, 96.420799),
    (-0.883550, -63.155693, 94.733540),
    (-0.858092, -61.978588, 92.967882),
    (-0.832634, -60.749775, 91.124662),
    (-0.807176, -59.469845, 89.204767),
    (-0.781718, -58.139503, 87.209255),
    (-0.756260, -56.759487, 85.139231),
    (-0.730802, -55.330616, 82.995924),
    (-0.705344, -53.853729, 80.780594),
    (-0.679886, -52.329796, 78.494694),
    (-0.654428, -50.759762, 76.139643),
    (-0.628970, -49.144699, 73.717049),
    (-0.603512, -47.485737, 71.228605),
    (-0.578054, -45.784004, 68.676006),
    (-0.552596, -44.040764, 66.061146),
    (-0.527138, -42.257267, 63.385900),
    (-0.501680, -40.434883, 60.652325),
    (-0.476222, -38.574947, 57.862421),
    (-0.450764, -36.678982, 55.018473),
    (-0.425306, -34.748432, 52.122648),
    (-0.399848, -32.784836, 49.177254),
    (-0.374390, -30.789810, 46.184715),
    (-0.348932, -28.764952, 43.147428),
    (-0.323474, -26.711969, 40.067954),
    (-0.298016, -24.632576, 36.948864),
    (-0.272558, -22.528547, 33.792821),
    (-0.247100, -20.401667, 30.602500),
)

_ANYDRIVE_3_LSTM_CFG: dict[str, Any] = {
    "type": "actuator_net_lstm",
    "network_file": "IsaacLab/ActuatorNets/ANYbotics/anydrive_3_lstm_jit.pt",
    "effort_limit": 80.0,
    "saturation_effort": 120.0,
    "velocity_limit": 7.5,
}

_GO1_MLP_CFG: dict[str, Any] = {
    "type": "actuator_net_mlp",
    "network_file": "IsaacLab/ActuatorNets/Unitree/unitree_go1.pt",
    "effort_limit": {
        ".*_hip_joint": 23.7,
        ".*_thigh_joint": 23.7,
        ".*_calf_joint": 35.55,
    },
    "saturation_effort": {
        ".*_hip_joint": 23.7,
        ".*_thigh_joint": 23.7,
        ".*_calf_joint": 35.55,
    },
    "velocity_limit": {
        ".*_hip_joint": 30.1,
        ".*_thigh_joint": 30.1,
        ".*_calf_joint": 20.06,
    },
    "pos_scale": -1.0,
    "vel_scale": 1.0,
    "torque_scale": 1.0,
    "input_order": "pos_vel",
    "input_idx": (0, 1, 2),
}

_GO2_DCMOTOR_CFG: dict[str, Any] = {
    "type": "dc_motor",
    "stiffness": 25.0,
    "damping": 0.5,
    "effort_limit": {
        ".*_hip_joint": 23.7,
        ".*_thigh_joint": 23.7,
        ".*_calf_joint": 45.43,
    },
    "saturation_effort": {
        ".*_hip_joint": 23.7,
        ".*_thigh_joint": 23.7,
        ".*_calf_joint": 45.43,
    },
    "velocity_limit": {
        ".*_hip_joint": 30.1,
        ".*_thigh_joint": 30.1,
        ".*_calf_joint": 15.70,
    },
}

_A1_DCMOTOR_CFG: dict[str, Any] = {
    "type": "dc_motor",
    "stiffness": 25.0,
    "damping": 0.5,
    "effort_limit": 33.5,
    "saturation_effort": 33.5,
    "velocity_limit": 21.0,
}

_SPOT_COMPOSITE_CFG: dict[str, Any] = {
    "type": "composite",
    "groups": [
        {
            "type": "delayed_pd",
            "joint_patterns": (".*_h[xy]",),
            "stiffness": 60.0,
            "damping": 1.5,
            "effort_limit": 45.0,
            "min_delay": 0,
            "max_delay": 4,
        },
        {
            "type": "remotized_pd",
            "joint_patterns": (".*_kn",),
            "stiffness": 60.0,
            "damping": 1.5,
            "joint_parameter_lookup": _SPOT_KNEE_LOOKUP,
            "min_delay": 0,
            "max_delay": 4,
        },
    ],
}

CASSIE_FLAT_SPEC = LocoTaskSpec(
    task_id="cassie_flat",
    isaac_env_id="Isaac-Velocity-Flat-Cassie",
    asset_relpath="IsaacLab/Robots/Agility/Cassie/cassie.usd",
    nconmax=48,
    njmax=160,
    init_root_pos=(0.0, 0.0, 0.90),
    default_joint_pos={
        "hip_abduction_left": 0.1,
        "hip_rotation_left": 0.0,
        "hip_flexion_left": 1.0,
        "thigh_joint_left": -1.8,
        "ankle_joint_left": 1.57,
        "toe_joint_left": -1.57,
        "hip_abduction_right": -0.1,
        "hip_rotation_right": 0.0,
        "hip_flexion_right": 1.0,
        "thigh_joint_right": -1.8,
        "ankle_joint_right": 1.57,
        "toe_joint_right": -1.57,
    },
    stiffness={
        "hip_abduction.*": 100.0,
        "hip_rotation.*": 100.0,
        "hip_flexion.*": 200.0,
        "thigh_joint.*": 200.0,
        "ankle_joint.*": 200.0,
        "toe_joint.*": 20.0,
    },
    damping={
        "hip_abduction.*": 3.0,
        "hip_rotation.*": 3.0,
        "hip_flexion.*": 6.0,
        "thigh_joint.*": 6.0,
        "ankle_joint.*": 6.0,
        "toe_joint.*": 1.0,
    },
    armature={
        "hip_.*": 0.02,
        "thigh_joint.*": 0.02,
        "ankle_joint.*": 0.02,
        "toe_joint.*": 0.01,
    },
    effort_limit={
        "hip_.*": 200.0,
        "thigh_joint.*": 200.0,
        "ankle_joint.*": 200.0,
        "toe_joint.*": 20.0,
    },
    action_scale=0.5,
    root_body_pattern="pelvis",
    termination_body_patterns=(".*pelvis",),
    termination_min_z=0.45,
    foot_body_patterns=(".*toe",),
    foot_local_offset=(0.0, 0.0, 0.0),
    foot_radius_approx=0.04,
    mass_dr_body_pattern="pelvis",
    commands=CommandSpec(
        lin_vel_x=(-1.0, 1.0),
        lin_vel_y=(-1.0, 1.0),
        ang_vel_z=(-1.0, 1.0),
    ),
    rewards=RewardSpec(
        track_lin_vel_xy_weight=2.0,
        track_lin_vel_xy_std=0.5,
        track_ang_vel_z_weight=1.0,
        track_ang_vel_z_std=0.5,
        lin_vel_z_l2=-2.0,
        ang_vel_xy_l2=-0.05,
        flat_orientation_l2=-2.5,
        dof_torques_l2=-5.0e-6,
        dof_acc_l2=-3.75e-7,
        action_rate_l2=-0.015,
        dof_pos_limits=-1.0,
        dof_pos_limits_joints=("toe_joint_.*",),
        feet_air_time_weight=5.0,
        feet_air_time_threshold=0.3,
        feet_air_time_mode="biped",
        air_time_variance_weight=-10.0,
        termination_penalty=-200.0,
        joint_deviation_groups=(
            (-0.2, ("hip_rotation_.*",)),
            (-0.2, ("toe_joint_.*",)),
        ),
    ),
    dr=DRSpec(
        base_mass_scale_range=(1.0, 1.25),  # Exact Isaac Lab Cassie asymmetric mass DR
        friction_range=(0.6, 1.0),
        reset_joint_pos_scale=(1.0, 1.0),
    ),
    vel_xy_success_th=0.5,
    vel_yaw_success_th=0.8,
    policy_hidden=(128, 128, 128),
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
    smooth_foot_clearance_weight=0.75,
    smooth_foot_clearance_target=0.14,
    smooth_foot_slide_weight=-0.25,
    smooth_foot_slide_gate_h=0.085,
    smooth_safe_barrier_weight=20.0,
)

CASSIE_ROUGH_SPEC = _make_rough_spec(
    _dc_replace(
        CASSIE_FLAT_SPEC,
        rewards=_dc_replace(
            CASSIE_FLAT_SPEC.rewards,
            feet_air_time_weight=2.5,
            joint_deviation_groups=(
                (-0.2, ("hip_abduction_.*", "hip_rotation_.*")),
                (-0.2, ("toe_joint_.*",)),
            ),
        ),
    ),
    task_id="cassie_rough",
    isaac_env_id="Isaac-Velocity-Rough-Cassie",
    flat_orientation_l2=0.0,
    undesired_contacts_weight=0.0,
    nconmax=64,
    njmax=224,
    default_total_steps=16_000_000,
    default_eval_interval_steps=800_000,
    policy_hidden=(256, 128, 128),
)

A1_FLAT_SPEC = LocoTaskSpec(
    task_id="a1_flat",
    isaac_env_id="IsaacContrib-Velocity-Flat-UnitreeA1",
    asset_relpath="IsaacLab/Robots/Unitree/A1/a1.usd",
    nconmax=48,
    njmax=160,
    init_root_pos=(0.0, 0.0, 0.42),
    default_joint_pos={
        ".*L_hip_joint": 0.1,
        ".*R_hip_joint": -0.1,
        "F[LR]_thigh_joint": 0.8,
        "R[LR]_thigh_joint": 1.0,
        ".*_calf_joint": -1.5,
    },
    stiffness={".*": 25.0},
    damping={".*": 0.5},
    armature={".*": 0.02},
    effort_limit={".*": 33.5},
    action_scale=0.25,
    root_body_pattern="trunk",
    termination_body_patterns=("trunk",),
    termination_min_z=0.14,
    foot_body_patterns=(".*_foot",),
    foot_local_offset=(0.0, 0.0, 0.0),
    foot_radius_approx=0.022,
    mass_dr_body_pattern="trunk",
    commands=CommandSpec(
        lin_vel_x=(-1.0, 1.0),
        lin_vel_y=(-1.0, 1.0),
        ang_vel_z=(-1.0, 1.0),
    ),
    rewards=RewardSpec(
        track_lin_vel_xy_weight=1.5,
        track_lin_vel_xy_std=0.5,
        track_ang_vel_z_weight=0.75,
        track_ang_vel_z_std=0.5,
        lin_vel_z_l2=-2.0,
        ang_vel_xy_l2=-0.05,
        flat_orientation_l2=-2.5,
        dof_torques_l2=-0.0002,
        dof_acc_l2=-2.5e-7,
        action_rate_l2=-0.01,
        feet_air_time_weight=0.25,
        feet_air_time_threshold=0.5,
        feet_air_time_mode="quadruped",
    ),
    dr=DRSpec(
        base_mass_scale_range=(1.0 / 1.25, 1.25),
        friction_range=(0.6, 1.0),
        reset_joint_pos_scale=(0.5, 1.5),
    ),
    vel_xy_success_th=0.5,
    vel_yaw_success_th=0.4,
    policy_hidden=(128, 128, 128),
    default_total_steps=12_000_000,
    default_eval_interval_steps=500_000,
    actuator_cfg=_A1_DCMOTOR_CFG,
)

A1_ROUGH_SPEC = _make_rough_spec(
    _dc_replace(
        A1_FLAT_SPEC,
        rewards=_dc_replace(A1_FLAT_SPEC.rewards, feet_air_time_weight=0.01),
    ),
    task_id="a1_rough",
    isaac_env_id="IsaacContrib-Velocity-Rough-UnitreeA1",
    flat_orientation_l2=0.0,
    undesired_contacts_weight=0.0,
    nconmax=64,
    njmax=224,
    default_total_steps=12_000_000,
    default_eval_interval_steps=500_000,
    policy_hidden=(256, 128, 128),
)

ANYMAL_B_FLAT_SPEC = _dc_replace(
    ANYMAL_C_FLAT_SPEC,
    task_id="anymal_b_flat",
    isaac_env_id="IsaacContrib-Velocity-Flat-AnymalB",
    asset_relpath="IsaacLab/Robots/ANYbotics/ANYmal-B/anymal_b.usd",
    embodichain_robot_id=None,
    solver_cone="elliptic",
    solver_impratio=100.0,
    rewards=_dc_replace(
        ANYMAL_C_FLAT_SPEC.rewards,
        undesired_contacts_weight=-1.0,
        undesired_contacts_bodies=(".*THIGH",),
    ),
    actuator_cfg=_ANYDRIVE_3_LSTM_CFG,
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
)

ANYMAL_B_ROUGH_SPEC = _make_rough_spec(
    _dc_replace(
        ANYMAL_B_FLAT_SPEC,
        solver_cone="pyramidal",
        solver_impratio=1.0,
        rewards=_dc_replace(
            ANYMAL_B_FLAT_SPEC.rewards,
            dof_torques_l2=-1.0e-5,
            feet_air_time_weight=0.125,
        ),
    ),
    task_id="anymal_b_rough",
    isaac_env_id="IsaacContrib-Velocity-Rough-AnymalB",
    flat_orientation_l2=0.0,
    undesired_contacts_weight=-1.0,
    undesired_contacts_bodies=(".*THIGH",),
    nconmax=64,
    njmax=224,
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
    policy_hidden=(256, 128, 128),
)

ANYMAL_D_FLAT_SPEC = _dc_replace(
    ANYMAL_C_FLAT_SPEC,
    task_id="anymal_d_flat",
    isaac_env_id="Isaac-Velocity-Flat-AnymalD",
    asset_relpath="IsaacLab/Robots/ANYbotics/ANYmal-D/anymal_d.usd",
    embodichain_robot_id=None,
    init_root_pos=(0.0, 0.0, 0.65),
    solver_cone="elliptic",
    solver_impratio=100.0,
    rewards=_dc_replace(
        ANYMAL_C_FLAT_SPEC.rewards,
        undesired_contacts_weight=-1.0,
        undesired_contacts_bodies=(".*THIGH",),
    ),
    actuator_cfg=_ANYDRIVE_3_LSTM_CFG,
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
)

ANYMAL_D_ROUGH_SPEC = _make_rough_spec(
    _dc_replace(
        ANYMAL_D_FLAT_SPEC,
        solver_cone="pyramidal",
        solver_impratio=1.0,
        rewards=_dc_replace(
            ANYMAL_D_FLAT_SPEC.rewards,
            dof_torques_l2=-1.0e-5,
            feet_air_time_weight=0.125,
        ),
    ),
    task_id="anymal_d_rough",
    isaac_env_id="Isaac-Velocity-Rough-AnymalD",
    flat_orientation_l2=0.0,
    undesired_contacts_weight=-1.0,
    undesired_contacts_bodies=(".*THIGH",),
    nconmax=64,
    njmax=224,
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
    policy_hidden=(256, 128, 128),
)

SPOT_FLAT_SPEC = LocoTaskSpec(
    task_id="spot_flat",
    isaac_env_id="IsaacContrib-Velocity-Flat-Spot",
    asset_relpath="Robots/BostonDynamics/spot/spot.usd",
    physics_dt=0.002,
    decimation=10,  # Exact Isaac Lab Spot: 500 Hz physics, 50 Hz control, delay 0..4 physics steps
    max_episode_steps=1000,
    nconmax=48,
    njmax=160,
    init_root_pos=(0.0, 0.0, 0.50),
    default_joint_pos={
        "[fh]l_hx": 0.1,
        "[fh]r_hx": -0.1,
        "f[rl]_hy": 0.9,
        "h[rl]_hy": 1.1,
        ".*_kn": -1.5,
    },
    stiffness={".*": 60.0},
    damping={".*": 1.5},
    armature={".*": 0.01},
    effort_limit={".*_h[xy]": 45.0, ".*_kn": 115.0},
    action_scale=0.2,
    root_body_pattern="body",
    termination_body_patterns=("body", ".*leg"),
    termination_min_z=0.22,
    foot_body_patterns=(".*_foot",),
    foot_local_offset=(0.0, 0.0, 0.0),
    foot_radius_approx=0.035,
    mass_dr_body_pattern="body",
    commands=CommandSpec(
        lin_vel_x=(-2.0, 3.0),
        lin_vel_y=(-1.5, 1.5),
        ang_vel_z=(-2.0, 2.0),
        resampling_time_s=10.0,
        rel_standing_envs=0.1,
        rel_heading_envs=0.0,
        heading_command=False,
    ),
    rewards=RewardSpec(
        track_lin_vel_xy_weight=5.0,
        track_lin_vel_xy_std=1.0,
        track_ang_vel_z_weight=5.0,
        track_ang_vel_z_std=2.0,
    ),
    dr=DRSpec(
        base_mass_scale_range=(0.85, 1.15),
        friction_range=(0.3, 1.0),
        reset_pos_xy=(-0.5, 0.5),
        reset_vel_range=(-0.5, 0.5),
        reset_joint_pos_scale=(0.85, 1.15),
        noise_lin_vel=0.1,
        noise_ang_vel=0.1,
        noise_gravity=0.05,
        noise_joint_pos=0.05,
        noise_joint_vel=0.5,
    ),
    vel_xy_success_th=0.5,
    vel_yaw_success_th=0.4,
    policy_hidden=(512, 256, 128),
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
    actuator_cfg=_SPOT_COMPOSITE_CFG,
    reward_preset="spot",
    smooth_lin_vel_pot_weight=3.0,
    smooth_ang_vel_pot_weight=1.0,
    smooth_foot_clearance_weight=0.5,
    smooth_foot_clearance_target=0.10,
    smooth_foot_slide_weight=-0.5,
    smooth_foot_slide_gate_h=0.045,
    smooth_safe_barrier_weight=20.0,
    smooth_v2_alive_bonus=3.0,
    smooth_v2_lin_vel_weight=1.5,
    smooth_v2_ang_vel_weight=1.0,
)

# Isaac Lab v3.0.0 parity: Go2 Flat/Rough default to DCMotorCfg; keep ImplicitPD & Explicit IdealPD
# as same-robot actuator ablation controls (Spec v1.0 §6 Ablation B).
_GO2_EXPLICIT_PD_CFG: dict[str, Any] = {
    "type": "ideal_pd",
    "stiffness": 25.0,
    "damping": 0.5,
    "effort_limit": {
        ".*_hip_joint": 23.7,
        ".*_thigh_joint": 23.7,
        ".*_calf_joint": 45.43,
    },
}
GO2_FLAT_IMPLICIT_SPEC = _dc_replace(
    GO2_FLAT_SPEC, task_id="go2_flat_implicit", actuator_cfg=None
)
GO2_ROUGH_IMPLICIT_SPEC = _dc_replace(
    GO2_ROUGH_SPEC,
    task_id="go2_rough_implicit",
    actuator_cfg=None,
    rewards=_dc_replace(
        GO2_ROUGH_SPEC.rewards,
        feet_air_time_weight=0.01,
        base_height_l2=-30.0,
        base_height_target=0.34,
        action_rate_l2=-0.005,
    ),
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
)
GO2_FLAT_EXPLICIT_PD_SPEC = _dc_replace(
    GO2_FLAT_SPEC, task_id="go2_flat_explicit_pd", actuator_cfg=_GO2_EXPLICIT_PD_CFG
)
GO2_FLAT_SPEC = _dc_replace(GO2_FLAT_SPEC, actuator_cfg=_GO2_DCMOTOR_CFG)
GO2_ROUGH_SPEC = _dc_replace(
    GO2_ROUGH_SPEC,
    actuator_cfg=_GO2_DCMOTOR_CFG,
    rewards=_dc_replace(
        GO2_ROUGH_SPEC.rewards,
        feet_air_time_weight=0.01,
        base_height_l2=-30.0,
        base_height_target=0.34,
        action_rate_l2=-0.005,
    ),
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
)
H1_ROUGH_SPEC = _dc_replace(
    H1_ROUGH_SPEC,
    rewards=_dc_replace(
        H1_ROUGH_SPEC.rewards, feet_air_time_weight=0.25, air_time_variance_weight=0.0
    ),
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
)
G1_29DOF_ROUGH_SPEC = _dc_replace(
    G1_29DOF_ROUGH_SPEC,
    rewards=_dc_replace(
        G1_29DOF_ROUGH_SPEC.rewards,
        feet_air_time_weight=0.25,
        track_ang_vel_z_weight=2.0,
    ),
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
)
G1_37DOF_ROUGH_SPEC = _dc_replace(
    G1_37DOF_ROUGH_SPEC,
    rewards=_dc_replace(
        G1_37DOF_ROUGH_SPEC.rewards,
        feet_air_time_weight=0.25,
        track_ang_vel_z_weight=2.0,
    ),
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
)
ANYMAL_D_FLAT_FULL_BPTT_SPEC = _dc_replace(
    ANYMAL_D_FLAT_SPEC,
    task_id="anymal_d_flat_full_bptt",
    actuator_cfg={**_ANYDRIVE_3_LSTM_CFG, "detach_hidden_grad": False},
)

# Strict Isaac Lab actuator variants (backward-compatible aliases + Tier-2 coverage)
GO2_FLAT_DCMOTOR_SPEC = _dc_replace(
    GO2_FLAT_SPEC, task_id="go2_flat_dcmotor", actuator_cfg=_GO2_DCMOTOR_CFG
)
GO2_ROUGH_DCMOTOR_SPEC = _dc_replace(
    GO2_ROUGH_SPEC, task_id="go2_rough_dcmotor", actuator_cfg=_GO2_DCMOTOR_CFG
)
GO1_FLAT_ACTNET_SPEC = _dc_replace(
    GO1_FLAT_SPEC,
    task_id="go1_flat_actnet",
    foot_body_patterns=(".*_foot",),
    actuator_cfg=_GO1_MLP_CFG,
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
)
GO1_ROUGH_ACTNET_SPEC = _dc_replace(
    GO1_ROUGH_SPEC,
    task_id="go1_rough_actnet",
    actuator_cfg=_GO1_MLP_CFG,
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
)
A1_FLAT_SPEC = _dc_replace(
    A1_FLAT_SPEC,
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
)
ANYMAL_C_FLAT_ACTNET_SPEC = _dc_replace(
    ANYMAL_C_FLAT_SPEC,
    task_id="anymal_c_flat_actnet",
    actuator_cfg=_ANYDRIVE_3_LSTM_CFG,
)
ANYMAL_C_ROUGH_ACTNET_SPEC = _dc_replace(
    ANYMAL_C_ROUGH_SPEC,
    task_id="anymal_c_rough_actnet",
    actuator_cfg=_ANYDRIVE_3_LSTM_CFG,
)


TASK_REGISTRY: dict[str, LocoTaskSpec] = {
    s.task_id: s
    for s in (
        GO2_FLAT_SPEC,
        GO2_FLAT_IMPLICIT_SPEC,
        GO2_ROUGH_IMPLICIT_SPEC,
        GO2_FLAT_EXPLICIT_PD_SPEC,
        G1_29DOF_FLAT_SPEC,
        G1_37DOF_FLAT_SPEC,
        H1_FLAT_SPEC,
        ANYMAL_C_FLAT_SPEC,
        GO1_FLAT_SPEC,
        GO2_ROUGH_SPEC,
        H1_ROUGH_SPEC,
        G1_29DOF_ROUGH_SPEC,
        G1_37DOF_ROUGH_SPEC,
        ANYMAL_C_ROUGH_SPEC,
        GO1_ROUGH_SPEC,
        CASSIE_FLAT_SPEC,
        CASSIE_ROUGH_SPEC,
        A1_FLAT_SPEC,
        A1_ROUGH_SPEC,
        ANYMAL_B_FLAT_SPEC,
        ANYMAL_B_ROUGH_SPEC,
        ANYMAL_D_FLAT_SPEC,
        ANYMAL_D_FLAT_FULL_BPTT_SPEC,
        ANYMAL_D_ROUGH_SPEC,
        SPOT_FLAT_SPEC,
        GO2_FLAT_DCMOTOR_SPEC,
        GO2_ROUGH_DCMOTOR_SPEC,
        GO1_FLAT_ACTNET_SPEC,
        GO1_ROUGH_ACTNET_SPEC,
        ANYMAL_C_FLAT_ACTNET_SPEC,
        ANYMAL_C_ROUGH_ACTNET_SPEC,
    )
}


def get_task_spec(task_id: str) -> LocoTaskSpec:
    if task_id not in TASK_REGISTRY:
        raise KeyError(f"Unknown task {task_id!r}. Available: {sorted(TASK_REGISTRY)}")
    return TASK_REGISTRY[task_id]


def list_tasks() -> list[str]:
    return sorted(TASK_REGISTRY)
