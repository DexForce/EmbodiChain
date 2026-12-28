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
"""Joint, foot-contact and Spot rewards shared by real and imagined rollouts."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .robots import RewardSpec

__all__ = ["Joints", "Gait", "joint_regularization", "contact_terms", "spot_terms"]


class Joints(NamedTuple):
    """Actuated joint state and policy commands at one control step."""

    position: Tensor
    reference: Tensor
    velocity: Tensor
    acceleration: Tensor
    torque: Tensor
    action: Tensor
    previous_action: Tensor


class Gait(NamedTuple):
    """Foot contacts and their durations before and after a transition."""

    contact: Tensor
    first_contact: Tensor
    last_air: Tensor
    last_contact: Tensor
    stance_time: Tensor
    air_time: Tensor
    updated: bool


def joint_regularization(
    r_shared_cont: Tensor,
    rew_cfg: RewardSpec,
    joints: Joints,
    *,
    torque_ids: Tensor,
    acceleration_ids: Tensor,
    limit_ids: Tensor,
    lower: Tensor,
    upper: Tensor,
    deviations: list[tuple[float, Tensor]],
) -> Tensor:
    """Apply the task's joint penalties to the continuous tracking terms.

    Args:
        r_shared_cont: Per-scene tracking and posture terms.
        rew_cfg: Task reward weights.
        joints: Current joint state and policy commands.
        torque_ids: Joints used by the torque penalty.
        acceleration_ids: Joints used by the acceleration penalty.
        limit_ids: Joints with soft limit penalties.
        lower: Lower soft bounds for all joints.
        upper: Upper soft bounds for all joints.
        deviations: Deviation weights and joint indices.

    Returns:
        Continuous reward per second, before additional motion shaping.
    """
    r_cont_base = r_shared_cont
    if rew_cfg.dof_torques_l2 != 0.0:
        r_cont_base = r_cont_base + rew_cfg.dof_torques_l2 * torch.sum(
            torch.square(joints.torque[:, torque_ids]), dim=-1
        )
    if rew_cfg.dof_acc_l2 != 0.0:
        r_cont_base = r_cont_base + rew_cfg.dof_acc_l2 * torch.sum(
            torch.square(joints.acceleration[:, acceleration_ids]), dim=-1
        )
    if rew_cfg.action_rate_l2 != 0.0:
        r_cont_base = r_cont_base + rew_cfg.action_rate_l2 * torch.sum(
            torch.square(joints.action - joints.previous_action), dim=-1
        )
    if rew_cfg.dof_pos_limits != 0.0 and limit_ids.numel() > 0:
        qj_sub = joints.position[:, limit_ids]
        lo_sub = lower[limit_ids].unsqueeze(0)
        hi_sub = upper[limit_ids].unsqueeze(0)
        out_lim = -(qj_sub - lo_sub).clamp(max=0.0) + (qj_sub - hi_sub).clamp(min=0.0)
        r_cont_base = r_cont_base + rew_cfg.dof_pos_limits * torch.sum(out_lim, dim=-1)

    for w_dev, idx_dev in deviations:
        dev = torch.abs(
            joints.position[:, idx_dev] - joints.reference[idx_dev].unsqueeze(0)
        )
        r_cont_base = r_cont_base + w_dev * torch.sum(dev, dim=-1)
    return r_cont_base


def contact_terms(
    rew_cfg: RewardSpec,
    gait: Gait,
    cmd: Tensor,
    foot_speed_xy: Tensor,
    undesired_cnt: Tensor,
    terminated: Tensor,
) -> Tensor:
    """Compute the discrete terms used by the raw reward.

    Args:
        rew_cfg: Task weights and gait mode.
        gait: Contact phases and their durations.
        cmd: Velocity commands.
        foot_speed_xy: Planar speed of each foot.
        undesired_cnt: Count of contacts on penalized bodies.
        terminated: Per-scene termination flags.

    Returns:
        Raw contact, gait and termination terms per second.
    """
    r_raw_discrete = torch.zeros_like(cmd[:, 0])
    if gait.updated:
        moving_mask = (torch.linalg.norm(cmd[:, :2], dim=-1) > 0.1).float()
        if rew_cfg.feet_air_time_weight != 0.0:
            if rew_cfg.feet_air_time_mode == "biped":
                in_mode = torch.where(gait.contact, gait.stance_time, gait.air_time)
                single_stance = (gait.contact.sum(dim=-1) == 1).unsqueeze(-1)
                air_rew = (
                    torch.where(single_stance, in_mode, torch.zeros_like(in_mode))
                    .min(dim=-1)
                    .values
                )
                air_rew = (
                    air_rew.clamp(max=rew_cfg.feet_air_time_threshold) * moving_mask
                )
            else:
                air_rew = (
                    torch.sum(
                        (gait.last_air - rew_cfg.feet_air_time_threshold)
                        * gait.first_contact.float(),
                        dim=-1,
                    )
                    * moving_mask
                )
            r_raw_discrete = r_raw_discrete + rew_cfg.feet_air_time_weight * air_rew
        if rew_cfg.air_time_variance_weight != 0.0:
            air_var = (
                torch.var(torch.clamp(gait.last_air, max=0.5), dim=-1)
                + torch.var(torch.clamp(gait.last_contact, max=0.5), dim=-1)
            ) * moving_mask
            r_raw_discrete = r_raw_discrete + rew_cfg.air_time_variance_weight * air_var

    if rew_cfg.feet_slide_weight != 0.0:
        slide = torch.sum(foot_speed_xy * gait.contact.float(), dim=-1)
        r_raw_discrete = r_raw_discrete + rew_cfg.feet_slide_weight * slide

    if rew_cfg.undesired_contacts_weight != 0.0:
        r_raw_discrete = (
            r_raw_discrete + rew_cfg.undesired_contacts_weight * undesired_cnt
        )

    if rew_cfg.termination_penalty != 0.0:
        r_raw_discrete = (
            r_raw_discrete + rew_cfg.termination_penalty * terminated.float()
        )
    return r_raw_discrete


def _spot_gait(
    gait: Gait,
    spot_moving: Tensor,
    foot_speed_xy: Tensor,
    pairs: tuple[tuple[int, int], tuple[int, int]],
) -> Tensor:
    new_air_t, new_contact_t = gait.air_time, gait.stance_time
    t_max = torch.maximum(new_air_t, new_contact_t)
    t_min = torch.clamp(t_max, max=0.3)
    stance_cmd = torch.clamp(new_contact_t - new_air_t, min=-0.3, max=0.3)
    r_air_term = torch.where(
        spot_moving.unsqueeze(-1),
        torch.where(t_max < 0.3, t_min, torch.zeros_like(t_min)),
        stance_cmd,
    )
    r_spot_air = 5.0 * torch.sum(r_air_term, dim=-1)
    p0, p1 = pairs

    def _sync(f0: int, f1: int) -> torch.Tensor:
        se_a = torch.clamp(torch.square(new_air_t[:, f0] - new_air_t[:, f1]), max=0.04)
        se_c = torch.clamp(
            torch.square(new_contact_t[:, f0] - new_contact_t[:, f1]),
            max=0.04,
        )
        return torch.exp(-(se_a + se_c) / 0.1)

    def _async(f0: int, f1: int) -> torch.Tensor:
        se_0 = torch.clamp(
            torch.square(new_air_t[:, f0] - new_contact_t[:, f1]), max=0.04
        )
        se_1 = torch.clamp(
            torch.square(new_contact_t[:, f0] - new_air_t[:, f1]), max=0.04
        )
        return torch.exp(-(se_0 + se_1) / 0.1)

    gait_val = (
        _sync(p0[0], p0[1])
        * _sync(p1[0], p1[1])
        * _async(p0[0], p1[0])
        * _async(p0[1], p1[1])
        * _async(p0[0], p1[1])
        * _async(p1[0], p0[1])
    )
    r_spot_gait = 10.0 * torch.where(spot_moving, gait_val, torch.zeros_like(gait_val))
    p_air_var = -1.0 * (
        torch.var(torch.clamp(gait.last_air, max=0.5), dim=-1)
        + torch.var(torch.clamp(gait.last_contact, max=0.5), dim=-1)
    )
    p_foot_slip_raw = -0.5 * torch.sum(foot_speed_xy * gait.contact.float(), dim=-1)
    r_raw_discrete = r_spot_air + r_spot_gait + p_air_var + p_foot_slip_raw
    return r_raw_discrete


def spot_terms(
    joints: Joints,
    gait: Gait | None,
    *,
    cmd: Tensor,
    lin_err_sq: Tensor,
    ang_err_sq: Tensor,
    v_lin_b: Tensor,
    omega_b: Tensor,
    proj_grav: Tensor,
    foot_z_rel: Tensor,
    foot_speed_xy: Tensor,
    hip_ids: Tensor,
    pairs: tuple[tuple[int, int], tuple[int, int]],
) -> tuple[Tensor, Tensor]:
    """Compute Spot's task-specific continuous reward and discrete gait terms.

    Args:
        joints: Current state and action history.
        gait: Contact state if raw rewards are needed.
        cmd: Velocity commands.
        lin_err_sq: Squared planar speed error.
        ang_err_sq: Squared yaw-rate error.
        v_lin_b: Body-frame linear velocity.
        omega_b: Body-frame angular velocity.
        proj_grav: Projected gravity.
        foot_z_rel: Height of each foot above the ground.
        foot_speed_xy: Planar foot speeds.
        hip_ids: Hip indices for the velocity and acceleration costs.
        pairs: Foot pairs used for diagonal gait timing.

    Returns:
        Continuous terms and the discrete increment for raw scoring.
    """
    lin_err = torch.sqrt(lin_err_sq + 1e-8)
    cmd_xy_mag = torch.sqrt(torch.sum(torch.square(cmd[:, :2]), dim=-1) + 1e-8)
    vel_scale = torch.clamp(1.0 + 0.5 * (cmd_xy_mag - 1.0), min=1.0)
    r_spot_lin = 5.0 * torch.exp(-lin_err / 1.0) * vel_scale
    ang_err = torch.sqrt(ang_err_sq + 1e-8)
    r_spot_ang = 5.0 * torch.exp(-ang_err / 2.0)

    # Exact Spot standing check: avoid +1e-8 inside sqrt making (cmd_mag > 0.0) always True
    cmd_all_sq = torch.sum(torch.square(cmd), dim=-1)
    body_xy_mag = torch.sqrt(torch.sum(torch.square(v_lin_b[:, :2]), dim=-1) + 1e-8)
    spot_moving = (cmd_all_sq > 1e-8) | (body_xy_mag > 0.5)

    foot_z_err = torch.square(foot_z_rel - 0.1)
    r_spot_clear = 0.5 * torch.exp(
        -torch.sum(foot_z_err * torch.tanh(2.0 * foot_speed_xy), dim=-1) / 0.05
    )
    p_act_smooth = -1.0 * torch.sqrt(
        torch.sum(torch.square(joints.action - joints.previous_action), dim=-1) + 1e-8
    )
    p_base_mot = -2.0 * (
        0.8 * torch.square(v_lin_b[:, 2])
        + 0.2 * torch.sum(torch.sqrt(torch.square(omega_b[:, :2]) + 1e-8), dim=-1)
    )
    p_base_ori = -3.0 * torch.sqrt(
        torch.sum(torch.square(proj_grav[:, :2]), dim=-1) + 1e-8
    )
    p_jacc = -1.0e-4 * torch.sqrt(
        torch.sum(torch.square(joints.acceleration[:, hip_ids]), dim=-1) + 1e-8
    )
    jpos_norm = torch.sqrt(
        torch.sum(torch.square(joints.position - joints.reference.unsqueeze(0)), dim=-1)
        + 1e-8
    )
    p_jpos = -0.7 * torch.where(spot_moving, jpos_norm, 5.0 * jpos_norm)
    p_jtau = -5.0e-4 * torch.sqrt(torch.sum(torch.square(joints.torque), dim=-1) + 1e-8)
    p_jvel = -1.0e-2 * torch.sqrt(
        torch.sum(torch.square(joints.velocity[:, hip_ids]), dim=-1) + 1e-8
    )
    r_cont_base = (
        r_spot_lin
        + r_spot_ang
        + r_spot_clear
        + p_act_smooth
        + p_base_mot
        + p_base_ori
        + p_jacc
        + p_jpos
        + p_jtau
        + p_jvel
    )
    raw = (
        _spot_gait(gait, spot_moving, foot_speed_xy, pairs)
        if gait is not None
        else torch.zeros_like(r_cont_base)
    )
    return r_cont_base, raw
