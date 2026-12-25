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
"""Pure-PyTorch, CUDA-Graph-safe minimal ``diff_smooth_v2`` velocity potential & annealing.

Minimal principled revision over v1 ``diff_smooth``:
  - Keeps 100% of Isaac Lab continuous tracking + regularization unchanged.
  - Keeps Terms 2-5 of v1 ``diff_smooth`` (Gaussian multi-point sole clearance,
    soft-height slide, smooth safety barrier, smooth undesired-contact clearance)
    unchanged (with Spot clearance enabled too).
  - Simplifies ONLY Term 1 from nested ``softplus((c0 - charb)/tau) + 0.25`` to an
    unbounded, near-zero-undistorted Charbonnier potential + positive alive bonus:
        r_pot = alive_bonus
                - w_lin_pot * (sqrt(lin_err_sq + delta^2) - delta)
                - w_ang_pot * (sqrt(ang_err_sq + delta^2) - delta)
    Zero extra state buffers, zero per-terrain exceptions, zero extra heuristics.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F


def resolve_quad_diagonal_pairs(
    foot_names: Sequence[str],
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Resolve diagonal quadruped foot index pairs ``((FL, RR), (FR, RL))`` by body name."""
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


def annealed_target_step_rms(
    update_idx: int,
    *,
    initial_rms: float,
    final_rms: float | None,
    total_updates: int,
    anneal_start_frac: float = 0.30,
) -> float:
    """Cosine-anneal CG-NablaPO action target RMS step radius after warmup plateau."""
    r0 = float(initial_rms)
    if final_rms is None or total_updates <= 1:
        return r0
    r_min = float(final_rms)
    if r_min >= r0:
        return r0
    p = min(max(float(update_idx) / float(total_updates - 1), 0.0), 1.0)
    p0 = min(max(float(anneal_start_frac), 0.0), 0.999)
    if p <= p0:
        return r0
    s = (p - p0) / max(1.0 - p0, 1e-8)
    return r_min + 0.5 * (r0 - r_min) * (1.0 + math.cos(math.pi * s))


def compute_diff_smooth_v2_terms(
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
) -> torch.Tensor:
    """Minimal stateless ``diff_smooth_v2`` reward (returns ``r_total_per_sec``)."""
    delta = float(charb_delta)
    delta_sq = delta * delta
    r_v2 = r_cont_base + float(alive_bonus)
    if w_lin_pot > 0.0:
        r_v2 = r_v2 - float(w_lin_pot) * (torch.sqrt(lin_err_sq + delta_sq) - delta)
    if w_ang_pot > 0.0:
        r_v2 = r_v2 - float(w_ang_pot) * (torch.sqrt(ang_err_sq + delta_sq) - delta)

    soft_con = torch.sigmoid((float(h_gate) - foot_z_rel) / 0.015)

    # Term 2: identical Gaussian multi-point sole clearance as v1 (enabled for Spot too)
    num_feet = int(foot_z_rel.shape[-1])
    if w_clearance > 0.0:
        moving_f = torch.sigmoid(
            (torch.sqrt(torch.sum(torch.square(cmd_xy), dim=-1) + 1e-8) - 0.1) / 0.05
        )
        fz_err = torch.square(foot_z_rel - float(z_tgt))
        swing_clr = torch.tanh(2.0 * foot_swing_speed_xy) * torch.exp(-fz_err / 0.0025)
        if is_biped and num_feet == 2:
            other_stance = torch.stack((soft_con[:, 1], soft_con[:, 0]), dim=-1)
            swing_clr = swing_clr * other_stance
        r_v2 = r_v2 + float(w_clearance) * torch.mean(swing_clr, dim=-1) * moving_f

    # Term 3: identical soft-height gated foot slide penalty as v1
    if w_slide != 0.0:
        r_v2 = r_v2 + float(w_slide) * torch.sum(
            foot_contact_speed_xy * soft_con, dim=-1
        )

    # Term 4: identical smooth root-clearance & tilt safety barrier as v1
    if w_safe_barrier > 0.0:
        h_pen = F.softplus((float(z_safe) - root_clearance) / 0.04) * 0.04
        t_pen = F.softplus((float(tilt_safe_cos) - (-proj_grav_z)) / 0.05) * 0.05
        r_v2 = r_v2 - float(w_safe_barrier) * (
            torch.square(h_pen) + torch.square(t_pen)
        )

    # Term 5: identical smooth undesired-body clearance barrier as v1
    if undesired_z_rel is not None and w_undesired_raw != 0.0:
        u_pen = F.softplus((float(h_undesired) - undesired_z_rel) / 0.03) * 0.03
        r_v2 = r_v2 - abs(float(w_undesired_raw)) * 10.0 * torch.sum(u_pen, dim=-1)

    return r_v2
