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
"""Benchmark task parameters and asset lookup, independent of the simulator."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "CommandSpec",
    "RewardSpec",
    "DRSpec",
    "LocoTaskSpec",
    "DEFAULT_TOTAL_STEPS",
    "DEFAULT_EVAL_INTERVAL_STEPS",
    "find_matching_indices",
    "match_regex_map",
    "resolve_asset_path",
]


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
    # Differentiable bipedal alternation / anti-hopping shaping (0.0 => disabled)
    smooth_biped_duty_sym_weight: float = 0.0
    smooth_biped_min_duty_weight: float = 0.0
    smooth_biped_contact_ema_beta: float = 0.04

    def resolved_asset_path(self) -> str:
        return resolve_asset_path(self.asset_relpath)
