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
"""Torch rewards for velocity tracking, gait and smooth contact penalties."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

# Re-export the original schedule for users of the benchmark module.
from ..algorithms.targets import annealed_target_step_rms as annealed_target_step_rms

__all__ = [
    "annealed_target_step_rms",
    "compute_diff_smooth_v2_terms",
    "compute_smooth_reward",
    "resolve_quad_diagonal_pairs",
]


def resolve_quad_diagonal_pairs(
    foot_names: Sequence[str],
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Match diagonal foot pairs by body name.

    Args:
        foot_names: Contact bodies in the order used by the reward.

    Returns:
        Front-left with rear-right and front-right with rear-left indices.
    """
    if len(foot_names) != 4:
        return ((0, 3), (1, 2))
    slots: dict[str, int] = {}
    for idx, raw in enumerate(foot_names):
        name = raw.lower()
        if any(tok in name for tok in ("fl_", "lf_", "front_left")) or name.startswith(
            ("fl", "lf")
        ):
            slots.setdefault("fl", idx)
        elif any(
            tok in name for tok in ("fr_", "rf_", "front_right")
        ) or name.startswith(("fr", "rf")):
            slots.setdefault("fr", idx)
        elif any(
            tok in name for tok in ("rl_", "lh_", "hl_", "rear_left", "hind_left")
        ) or name.startswith(("rl", "lh", "hl")):
            slots.setdefault("rl", idx)
        elif any(
            tok in name for tok in ("rr_", "rh_", "hr_", "rear_right", "hind_right")
        ) or name.startswith(("rr", "rh", "hr")):
            slots.setdefault("rr", idx)
    if len(slots) == 4 and len(set(slots.values())) == 4:
        return ((slots["fl"], slots["rr"]), (slots["fr"], slots["rl"]))
    return ((0, 3), (1, 2))


def compute_smooth_reward(
    *,
    r_cont_base: torch.Tensor,
    lin_err_sq: torch.Tensor,
    ang_err_sq: torch.Tensor,
    cmd_xy: torch.Tensor,
    foot_z_rel: torch.Tensor,
    foot_swing_speed_xy: torch.Tensor,
    foot_contact_speed_xy: torch.Tensor,
    root_clearance: torch.Tensor,
    proj_grav_z: torch.Tensor,
    alive_bonus: float,
    w_lin_pot: float,
    w_ang_pot: float,
    charb_delta: float,
    w_clearance: float,
    z_tgt: float,
    h_gate: float,
    w_slide: float,
    w_safe_barrier: float,
    z_safe: float,
    tilt_safe_cos: float,
    is_biped: bool,
    undesired_z_rel: torch.Tensor | None = None,
    w_undesired_raw: float = 0.0,
    h_undesired: float = 0.12,
    softplus_potential: bool = False,
    soft_contact_ema: torch.Tensor | None = None,
    w_biped_duty_sym: float = 0.0,
    w_biped_min_duty: float = 0.0,
) -> torch.Tensor:
    """Add motion shaping to the task's continuous reward per second.

    Args:
        r_cont_base: Continuous tracking and joint terms.
        lin_err_sq: Squared planar velocity error per scene.
        ang_err_sq: Squared yaw-rate error per scene.
        cmd_xy: Commanded planar velocity.
        foot_z_rel: Foot heights relative to the terrain.
        foot_swing_speed_xy: Mean speed of sole points per foot.
        foot_contact_speed_xy: Foot speed weighted toward the lowest points.
        root_clearance: Base height above terrain.
        proj_grav_z: Vertical component of gravity in the body frame.
        alive_bonus: Constant reward for the current step before time scaling.
        w_lin_pot: Planar potential weight.
        w_ang_pot: Yaw potential weight.
        charb_delta: Smoothing radius of the Charbonnier error.
        w_clearance: Swing reward weight. Zero disables the term.
        z_tgt: Swing height target.
        h_gate: Contact height for soft gating.
        w_slide: Sliding penalty weight.
        w_safe_barrier: Weight on root height and tilt penalties.
        z_safe: Minimum target root height.
        tilt_safe_cos: Minimum target upright cosine.
        is_biped: Couple each foot's clearance to stance on the other foot.
        undesired_z_rel: Heights of bodies subject to a contact penalty.
        w_undesired_raw: Original contact weight.
        h_undesired: Smooth clearance target for penalized bodies.
        softplus_potential: Use the shifted Spec v1.0 potential.

    Returns:
        Per-scene rewards before multiplication by the control interval.
    """
    delta = float(charb_delta)
    delta_sq = delta * delta
    total = r_cont_base + float(alive_bonus)
    for err_sq, weight in ((lin_err_sq, w_lin_pot), (ang_err_sq, w_ang_pot)):
        if weight <= 0.0:
            continue
        error = torch.sqrt(err_sq + delta_sq) - delta
        if softplus_potential:
            total = total + float(weight) * (0.2 * F.softplus((1.0 - error) / 0.2))
        else:
            total = total - float(weight) * error

    soft_con = torch.sigmoid((float(h_gate) - foot_z_rel) / 0.015)

    # Swing clearance uses the stance probability of the other foot on bipeds.
    num_feet = int(foot_z_rel.shape[-1])
    moving_f = torch.sigmoid(
        (torch.sqrt(torch.sum(torch.square(cmd_xy), dim=-1) + 1e-8) - 0.1) / 0.05
    )
    if w_clearance > 0.0:
        fz_err = torch.square(foot_z_rel - float(z_tgt))
        swing_clr = torch.tanh(2.0 * foot_swing_speed_xy) * torch.exp(-fz_err / 0.0025)
        if is_biped and num_feet == 2:
            other_stance = torch.stack((soft_con[:, 1], soft_con[:, 0]), dim=-1)
            swing_clr = swing_clr * other_stance
        total = total + float(w_clearance) * torch.mean(swing_clr, dim=-1) * moving_f

    # Differentiable bipedal alternation & anti-one-leg-hopping regularization.
    if (
        is_biped
        and num_feet == 2
        and soft_contact_ema is not None
        and (w_biped_duty_sym != 0.0 or w_biped_min_duty != 0.0)
    ):
        if w_biped_duty_sym != 0.0:
            sym_sq = torch.square(soft_contact_ema[:, 0] - soft_contact_ema[:, 1])
            total = total + float(w_biped_duty_sym) * sym_sq * moving_f
        if w_biped_min_duty != 0.0:
            # Normalized deficit below 0.25 EMA duty; ~0 for healthy ~0.45-0.55 gait, ~0.92 for suspended leg.
            duty_def = (F.softplus((0.25 - soft_contact_ema) / 0.04) * 0.04) / 0.25
            total = (
                total
                + float(w_biped_min_duty)
                * torch.sum(torch.square(duty_def), dim=-1)
                * moving_f
            )

    # Foot slip is weighted by the estimated contact probability.
    if w_slide != 0.0:
        total = total + float(w_slide) * torch.sum(
            foot_contact_speed_xy * soft_con, dim=-1
        )

    # Smooth root clearance and tilt barriers.
    if w_safe_barrier > 0.0:
        h_pen = F.softplus((float(z_safe) - root_clearance) / 0.04) * 0.04
        t_pen = F.softplus((float(tilt_safe_cos) - (-proj_grav_z)) / 0.05) * 0.05
        total = total - float(w_safe_barrier) * (
            torch.square(h_pen) + torch.square(t_pen)
        )

    # Penalize insufficient clearance on selected bodies.
    if undesired_z_rel is not None and w_undesired_raw != 0.0:
        u_pen = F.softplus((float(h_undesired) - undesired_z_rel) / 0.03) * 0.03
        total = total - abs(float(w_undesired_raw)) * 10.0 * torch.sum(u_pen, dim=-1)

    return total


# Preserve the original callable for Spec v1.1 users.
compute_diff_smooth_v2_terms = compute_smooth_reward
