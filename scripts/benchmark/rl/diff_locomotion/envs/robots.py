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
"""Velocity tasks for the benchmark. Each rough task inherits one flat task."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import drives
from .spec import (
    DEFAULT_EVAL_INTERVAL_STEPS,
    DEFAULT_TOTAL_STEPS,
    CommandSpec,
    DRSpec,
    LocoTaskSpec,
    RewardSpec,
    find_matching_indices,
    match_regex_map,
    resolve_asset_path,
)

__all__ = [
    "CommandSpec",
    "RewardSpec",
    "DRSpec",
    "LocoTaskSpec",
    "DEFAULT_TOTAL_STEPS",
    "DEFAULT_EVAL_INTERVAL_STEPS",
    "TASK_REGISTRY",
    "find_matching_indices",
    "match_regex_map",
    "resolve_asset_path",
    "get_task_spec",
    "list_tasks",
]


# Task records exported by earlier runs reference this qualified name.
_SPOT_KNEE_LOOKUP = drives._SPOT_KNEE_LOOKUP


def _g1_drives() -> dict[str, Any]:
    """Read the checkout's 37-joint profile without importing Gym in Isaac Lab."""
    configs = (
        Path(__file__).resolve().parents[5]
        / "extensions/src/embodichain/extensions/tasks/configs"
    )
    task = configs / "tasks/locomotion/velocity/g1_rough/task.json"
    robot = json.loads(task.read_text(encoding="utf-8"))["robot"]
    names = robot["joint_names"]
    scales = robot["action_scale"]
    if (
        len(names) != 37
        or len(set(names)) != 37
        or len(scales) != 37
        or len(set(scales)) != 1
    ):
        raise ValueError("G1 requires 37 distinct joints and a uniform action scale.")
    return {
        "action_scale": scales[0],
        "default_joint_pos": dict(
            zip(names, robot["default_joint_position"], strict=True)
        ),
        **{
            field: dict(zip(names, robot[field], strict=True))
            for field in ("stiffness", "damping", "armature", "effort_limit")
        },
    }


def _rough(
    flat: LocoTaskSpec,
    rewards: RewardSpec,
    *,
    nconmax: int = 64,
    njmax: int = 224,
    **overrides: Any,
) -> LocoTaskSpec:
    return replace(
        flat,
        task_id=flat.task_id.removesuffix("_flat") + "_rough",
        isaac_env_id=flat.isaac_env_id.replace("-Flat-", "-Rough-"),
        terrain_mode="rough_hfield",
        policy_hidden=(256, 128, 128),
        nconmax=nconmax,
        njmax=njmax,
        rewards=rewards,
        **overrides,
    )


def _g1_rough(flat: LocoTaskSpec, *, nconmax: int, njmax: int) -> LocoTaskSpec:
    reward = replace(
        flat.rewards,
        flat_orientation_l2=-1.0,
        feet_air_time_weight=0.25,
        track_ang_vel_z_weight=2.0,
    )
    return _rough(flat, reward, nconmax=nconmax, njmax=njmax)


def _anymal_rough(flat: LocoTaskSpec) -> LocoTaskSpec:
    reward = replace(
        flat.rewards,
        flat_orientation_l2=0.0,
        dof_torques_l2=-1e-5,
        feet_air_time_weight=0.125,
    )
    return _rough(flat, reward, solver_cone="pyramidal", solver_impratio=1.0)


GO2_FLAT_SPEC = LocoTaskSpec(
    task_id="go2_flat",
    isaac_env_id="Isaac-Velocity-Flat-UnitreeGo2",
    asset_relpath="UnitreeGo2Locomotion/go2.usda",
    embodichain_robot_id="UnitreeGo2",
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
    stiffness={".*_hip_joint": 25.0, ".*_thigh_joint": 25.0, ".*_calf_joint": 25.0},
    damping={".*_hip_joint": 0.5, ".*_thigh_joint": 0.5, ".*_calf_joint": 0.5},
    armature={".*": 0.02},
    effort_limit=dict(drives.GO2_PD["effort_limit"]),
    actuator_cfg=drives.GO2_MOTOR,
    root_body_pattern="base_link|base",
    termination_min_z=0.14,
    foot_body_patterns=(".*_calf",),
    foot_local_offset=(0.0, 0.0, -0.213),
    foot_radius_approx=0.022,
    mass_dr_body_pattern="base_link|base",
    rewards=RewardSpec(
        base_height_l2=-30.0,
        base_height_target=0.34,
        action_rate_l2=-0.005,
    ),
    smooth_foot_clearance_target=0.08,
    smooth_foot_slide_gate_h=0.038,
)


GO2_ROUGH_SPEC = _rough(
    GO2_FLAT_SPEC,
    replace(
        GO2_FLAT_SPEC.rewards,
        flat_orientation_l2=0.0,
        feet_air_time_weight=0.01,
        undesired_contacts_weight=-1.0,
        undesired_contacts_bodies=(".*_thigh",),
    ),
)
GO2_FLAT_IMPLICIT_SPEC = replace(
    GO2_FLAT_SPEC, task_id="go2_flat_implicit", actuator_cfg=None
)
GO2_ROUGH_IMPLICIT_SPEC = replace(
    GO2_ROUGH_SPEC, task_id="go2_rough_implicit", actuator_cfg=None
)
GO2_FLAT_EXPLICIT_PD_SPEC = replace(
    GO2_FLAT_SPEC, task_id="go2_flat_explicit_pd", actuator_cfg=drives.GO2_PD
)
GO2_FLAT_DCMOTOR_SPEC = replace(GO2_FLAT_SPEC, task_id="go2_flat_dcmotor")
GO2_ROUGH_DCMOTOR_SPEC = replace(GO2_ROUGH_SPEC, task_id="go2_rough_dcmotor")

G1_29DOF_FLAT_SPEC = LocoTaskSpec(
    task_id="g1_29dof_flat",
    isaac_env_id="Isaac-Velocity-Flat-G1",
    asset_relpath="UnitreeG1Locomotion/g1.usda",
    embodichain_robot_id="UnitreeG1",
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
    ),
    rewards=RewardSpec(
        track_lin_vel_xy_weight=1.0,
        track_lin_vel_yaw_frame=True,
        track_ang_vel_z_weight=1.0,
        track_ang_vel_world_frame=True,
        lin_vel_z_l2=-0.2,
        flat_orientation_l2=-1.0,
        dof_torques_l2=-2.0e-6,
        dof_torques_joints=(".*_hip_.*", ".*_knee_joint"),
        dof_acc_l2=-1.0e-7,
        dof_acc_joints=(".*_hip_.*", ".*_knee_joint"),
        action_rate_l2=-0.005,
        base_height_l2=-5.0,
        base_height_target=0.74,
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
            (-0.15, (".*_ankle_.*",)),
            (-0.08, (".*_knee_joint",)),
        ),
    ),
    dr=DRSpec(
        reset_joint_pos_scale=(1.0, 1.0),
        reset_vel_range=(0.0, 0.0),
    ),
    vel_yaw_success_th=0.8,
    policy_hidden=(256, 128, 128),
    smooth_foot_clearance_weight=0.6,
    smooth_foot_clearance_target=0.08,
    smooth_foot_slide_weight=-0.20,
    smooth_foot_slide_gate_h=0.030,
    smooth_safe_barrier_weight=20.0,
    smooth_safe_root_z=0.67,
    smooth_safe_tilt_cos=0.94,
    smooth_v2_alive_bonus=2.2,
    smooth_biped_duty_sym_weight=-1.5,
    smooth_biped_min_duty_weight=-1.5,
)

G1_29DOF_ROUGH_SPEC = _g1_rough(G1_29DOF_FLAT_SPEC, nconmax=64, njmax=256)

G1_37DOF_FLAT_SPEC = LocoTaskSpec(
    task_id="g1_37dof_flat",
    isaac_env_id="Isaac-Velocity-Flat-G1",
    asset_relpath="UnitreeG1Rough/g1.usda",
    nconmax=24,
    init_root_pos=(0.0, 0.0, 0.74),
    **_g1_drives(),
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
    ),
    rewards=RewardSpec(
        track_lin_vel_xy_weight=1.0,
        track_lin_vel_yaw_frame=True,
        track_ang_vel_z_weight=1.0,
        track_ang_vel_world_frame=True,
        lin_vel_z_l2=-0.2,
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
        reset_joint_pos_scale=(1.0, 1.0),
    ),
    vel_yaw_success_th=0.8,
    policy_hidden=(256, 128, 128),
    smooth_foot_clearance_weight=0.6,
    smooth_foot_clearance_target=0.08,
    smooth_foot_slide_weight=-0.20,
    smooth_foot_slide_gate_h=0.030,
    smooth_safe_barrier_weight=20.0,
)

G1_37DOF_ROUGH_SPEC = _g1_rough(G1_37DOF_FLAT_SPEC, nconmax=48, njmax=224)

H1_FLAT_SPEC = LocoTaskSpec(
    task_id="h1_flat",
    isaac_env_id="Isaac-Velocity-Flat-H1",
    asset_relpath="UnitreeH1Usd/H1_usd/h1.usda",
    init_root_pos=(0.0, 0.0, 1.05),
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
    foot_sole_points_local=((0.19, 0.0, -0.062), (-0.09, 0.0, -0.062)),
    foot_radius_approx=0.05,
    mass_dr_body_pattern="torso_link",
    commands=CommandSpec(
        lin_vel_x=(0.0, 1.0),
        lin_vel_y=(0.0, 0.0),
    ),
    rewards=RewardSpec(
        track_lin_vel_xy_weight=1.0,
        track_lin_vel_yaw_frame=True,
        track_ang_vel_z_weight=1.0,
        track_ang_vel_world_frame=True,
        lin_vel_z_l2=0.0,
        flat_orientation_l2=-1.0,
        dof_torques_l2=0.0,
        dof_acc_l2=-1.25e-7,
        action_rate_l2=-0.005,
        base_height_l2=-5.0,
        base_height_target=0.98,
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
            (-0.15, (".*_ankle.*",)),
            (-0.08, (".*_knee.*",)),
        ),
    ),
    dr=DRSpec(
        reset_joint_pos_scale=(1.0, 1.0),
        reset_vel_range=(0.0, 0.0),
    ),
    vel_yaw_success_th=0.8,
    smooth_foot_clearance_weight=0.75,
    smooth_foot_clearance_target=0.08,
    smooth_foot_slide_weight=-0.25,
    smooth_foot_slide_gate_h=0.030,
    smooth_safe_barrier_weight=20.0,
    smooth_safe_root_z=0.88,
    smooth_safe_tilt_cos=0.94,
    smooth_v2_alive_bonus=2.2,
    smooth_biped_duty_sym_weight=-1.5,
    smooth_biped_min_duty_weight=-1.5,
)

H1_ROUGH_SPEC = _rough(
    H1_FLAT_SPEC,
    replace(
        H1_FLAT_SPEC.rewards,
        flat_orientation_l2=-1.0,
        feet_air_time_weight=0.25,
        air_time_variance_weight=0.0,
    ),
    njmax=256,
)

CASSIE_FLAT_SPEC = LocoTaskSpec(
    task_id="cassie_flat",
    isaac_env_id="Isaac-Velocity-Flat-Cassie",
    asset_relpath="IsaacLab/Robots/Agility/Cassie/cassie.usd",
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
    foot_radius_approx=0.04,
    mass_dr_body_pattern="pelvis",
    rewards=RewardSpec(
        track_lin_vel_xy_weight=2.0,
        track_ang_vel_z_weight=1.0,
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
        base_mass_scale_range=(1.0, 1.25),
        reset_joint_pos_scale=(1.0, 1.0),
    ),
    vel_yaw_success_th=0.8,
    smooth_foot_clearance_weight=0.75,
    smooth_foot_clearance_target=0.14,
    smooth_foot_slide_weight=-0.25,
    smooth_foot_slide_gate_h=0.085,
    smooth_safe_barrier_weight=20.0,
)

CASSIE_ROUGH_SPEC = _rough(
    CASSIE_FLAT_SPEC,
    replace(
        CASSIE_FLAT_SPEC.rewards,
        flat_orientation_l2=0.0,
        feet_air_time_weight=2.5,
        joint_deviation_groups=(
            (-0.2, ("hip_abduction_.*", "hip_rotation_.*")),
            (-0.2, ("toe_joint_.*",)),
        ),
    ),
    default_total_steps=16_000_000,
    default_eval_interval_steps=800_000,
)

GO1_FLAT_SPEC = LocoTaskSpec(
    task_id="go1_flat",
    isaac_env_id="IsaacContrib-Velocity-Flat-UnitreeGo1",
    asset_relpath="UnitreeGo1Locomotion/go1.usda",
    embodichain_robot_id="UnitreeGo1",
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
    root_body_pattern="trunk|base_link|base",
    termination_body_patterns=("trunk", "base_link", "base"),
    termination_min_z=0.14,
    foot_body_patterns=(".*_foot", ".*_calf"),
    foot_radius_approx=0.022,
    mass_dr_body_pattern="trunk|base_link|base",
    default_total_steps=12_000_000,
    default_eval_interval_steps=400_000,
)

GO1_ROUGH_SPEC = _rough(
    GO1_FLAT_SPEC,
    replace(
        GO1_FLAT_SPEC.rewards,
        flat_orientation_l2=0.0,
        undesired_contacts_weight=-1.0,
        undesired_contacts_bodies=(".*_thigh",),
    ),
    foot_body_patterns=(".*_foot",),
    default_eval_interval_steps=500_000,
)


def _go1_with_network(task: LocoTaskSpec) -> LocoTaskSpec:
    return replace(
        task,
        task_id=task.task_id + "_actnet",
        foot_body_patterns=(".*_foot",),
        actuator_cfg=drives.GO1_NETWORK,
        default_total_steps=DEFAULT_TOTAL_STEPS,
        default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
    )


GO1_FLAT_ACTNET_SPEC = _go1_with_network(GO1_FLAT_SPEC)
GO1_ROUGH_ACTNET_SPEC = _go1_with_network(GO1_ROUGH_SPEC)

A1_FLAT_SPEC = LocoTaskSpec(
    task_id="a1_flat",
    isaac_env_id="IsaacContrib-Velocity-Flat-UnitreeA1",
    asset_relpath="IsaacLab/Robots/Unitree/A1/a1.usd",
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
    root_body_pattern="trunk",
    termination_body_patterns=("trunk",),
    termination_min_z=0.14,
    foot_body_patterns=(".*_foot",),
    foot_radius_approx=0.022,
    mass_dr_body_pattern="trunk",
    actuator_cfg=drives.A1_MOTOR,
)

A1_ROUGH_SPEC = _rough(
    A1_FLAT_SPEC,
    replace(A1_FLAT_SPEC.rewards, flat_orientation_l2=0.0, feet_air_time_weight=0.01),
    default_total_steps=12_000_000,
    default_eval_interval_steps=500_000,
)

ANYMAL_C_FLAT_SPEC = LocoTaskSpec(
    task_id="anymal_c_flat",
    isaac_env_id="IsaacContrib-Velocity-Flat-AnymalC",
    asset_relpath="ANYmalCLocomotion/usd/anymal_c.usda",
    embodichain_robot_id="ANYmalC",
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
    foot_radius_approx=0.032,
    mass_dr_body_pattern="base",
    rewards=RewardSpec(
        track_lin_vel_xy_weight=1.0,
        track_ang_vel_z_weight=0.5,
        flat_orientation_l2=-5.0,
        dof_torques_l2=-2.5e-5,
        feet_air_time_weight=0.5,
    ),
    default_total_steps=12_000_000,
    default_eval_interval_steps=400_000,
)

ANYMAL_C_ROUGH_SPEC = _rough(
    ANYMAL_C_FLAT_SPEC,
    replace(
        ANYMAL_C_FLAT_SPEC.rewards,
        flat_orientation_l2=0.0,
        undesired_contacts_weight=-1.0,
        undesired_contacts_bodies=(".*THIGH", ".*thigh"),
    ),
    default_eval_interval_steps=500_000,
)
ANYMAL_C_FLAT_ACTNET_SPEC = replace(
    ANYMAL_C_FLAT_SPEC, task_id="anymal_c_flat_actnet", actuator_cfg=drives.ANYDRIVE
)
ANYMAL_C_ROUGH_ACTNET_SPEC = replace(
    ANYMAL_C_ROUGH_SPEC, task_id="anymal_c_rough_actnet", actuator_cfg=drives.ANYDRIVE
)

ANYMAL_B_FLAT_SPEC = replace(
    ANYMAL_C_FLAT_SPEC,
    task_id="anymal_b_flat",
    isaac_env_id="IsaacContrib-Velocity-Flat-AnymalB",
    asset_relpath="IsaacLab/Robots/ANYbotics/ANYmal-B/anymal_b.usd",
    embodichain_robot_id=None,
    solver_cone="elliptic",
    solver_impratio=100.0,
    rewards=replace(
        ANYMAL_C_FLAT_SPEC.rewards,
        undesired_contacts_weight=-1.0,
        undesired_contacts_bodies=(".*THIGH",),
    ),
    actuator_cfg=drives.ANYDRIVE,
    default_total_steps=DEFAULT_TOTAL_STEPS,
    default_eval_interval_steps=DEFAULT_EVAL_INTERVAL_STEPS,
)
ANYMAL_B_ROUGH_SPEC = _anymal_rough(ANYMAL_B_FLAT_SPEC)
ANYMAL_D_FLAT_SPEC = replace(
    ANYMAL_B_FLAT_SPEC,
    task_id="anymal_d_flat",
    isaac_env_id="Isaac-Velocity-Flat-AnymalD",
    asset_relpath="IsaacLab/Robots/ANYbotics/ANYmal-D/anymal_d.usd",
    init_root_pos=(0.0, 0.0, 0.65),
)
ANYMAL_D_ROUGH_SPEC = _anymal_rough(ANYMAL_D_FLAT_SPEC)
ANYMAL_D_FLAT_FULL_BPTT_SPEC = replace(
    ANYMAL_D_FLAT_SPEC,
    task_id="anymal_d_flat_full_bptt",
    actuator_cfg={**drives.ANYDRIVE, "detach_hidden_grad": False},
)

SPOT_FLAT_SPEC = LocoTaskSpec(
    task_id="spot_flat",
    isaac_env_id="IsaacContrib-Velocity-Flat-Spot",
    asset_relpath="Robots/BostonDynamics/spot/spot.usd",
    physics_dt=0.002,
    decimation=10,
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
    foot_radius_approx=0.035,
    mass_dr_body_pattern="body",
    commands=CommandSpec(
        lin_vel_x=(-2.0, 3.0),
        lin_vel_y=(-1.5, 1.5),
        ang_vel_z=(-2.0, 2.0),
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
        reset_joint_pos_scale=(0.85, 1.15),
        noise_ang_vel=0.1,
        noise_joint_pos=0.05,
        noise_joint_vel=0.5,
    ),
    policy_hidden=(512, 256, 128),
    actuator_cfg=drives.SPOT,
    reward_preset="spot",
    smooth_lin_vel_pot_weight=3.0,
    smooth_ang_vel_pot_weight=1.0,
    smooth_foot_clearance_target=0.10,
    smooth_foot_slide_weight=-0.5,
    smooth_foot_slide_gate_h=0.045,
    smooth_safe_barrier_weight=20.0,
    smooth_v2_alive_bonus=3.0,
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
