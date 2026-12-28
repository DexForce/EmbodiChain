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
"""Create one fixed batch of bounded action targets per rollout."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from embodichain.learning.rl.gradients import BatchedGradientNormStats

__all__ = [
    "ActionTargets",
    "annealed_target_step_rms",
    "clip_batched_gradient_norm_median_graphsafe",
    "make_targets",
]


def annealed_target_step_rms(
    update_idx: int,
    *,
    initial_rms: float,
    final_rms: float | None,
    total_updates: int,
    anneal_start_frac: float = 0.30,
) -> float:
    """Reduce the action target radius after a constant plateau.

    Args:
        update_idx: Zero-based update index.
        initial_rms: Target root mean square at the start.
        final_rms: Requested lower radius, or None for a constant schedule.
        total_updates: Number of updates in the full run, including any prefix.
        anneal_start_frac: Fraction of the schedule at the initial radius.

    Returns:
        Radius at this update, in unscaled action units.
    """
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


def clip_batched_gradient_norm_median_graphsafe(
    gradient: torch.Tensor,
    kappa: float,
    stats: BatchedGradientNormStats | None = None,
) -> torch.Tensor:
    """Exact live per-sample median-relative clipping without dynamic boolean indexing.

    Computes ``g_tilde_i = g_i * min(1, kappa * median_live(||g||_2) / ||g_i||_2)``
    where ``live`` includes finite rows with strictly positive L2 norm.

    Args:
        gradient: Per-row action derivatives in ascent units.
        kappa: Multiple of the lower median over live rows.
        stats: Optional accumulator on the same device.

    Returns:
        Clipped derivatives with the same shape as the input.
    """
    if kappa <= 0.0:
        return gradient
    if gradient.ndim < 2:
        raise ValueError("gradient must have a leading batch dimension.")

    flat = gradient.flatten(start_dim=1)
    finite_rows = torch.isfinite(flat).all(dim=1, keepdim=True)
    finite_values = torch.where(finite_rows, flat, torch.zeros_like(flat))
    max_abs = finite_values.abs().amax(dim=1, keepdim=True)
    safe_max_abs = max_abs.clamp_min(1.0e-12)
    scaled_norm = (finite_values / safe_max_abs).norm(dim=1, keepdim=True)
    raw_norm = max_abs * scaled_norm

    norm_1d = raw_norm.squeeze(1)
    finite_1d = finite_rows.squeeze(1) & torch.isfinite(norm_1d)
    live_1d = finite_1d & (norm_1d > 0.0)

    inf_fill = torch.full_like(norm_1d, float("inf"))
    sorted_vals, _ = torch.sort(torch.where(live_1d, norm_1d, inf_fill))
    n_live = live_1d.to(torch.int64).sum()
    mid_idx = ((n_live.clamp_min(1) - 1) // 2).unsqueeze(0)
    med_raw = sorted_vals.index_select(0, mid_idx).squeeze(0)
    has_live = n_live > 0
    safe_med = torch.where(
        has_live & torch.isfinite(med_raw), med_raw, torch.zeros_like(med_raw)
    )
    threshold = (float(kappa) * safe_med).clamp_min(1.0e-12)

    if stats is not None:
        with torch.no_grad():
            detached_norm = norm_1d.detach()
            finite_norm = torch.where(
                finite_1d.detach(), detached_norm, torch.zeros_like(detached_norm)
            )
            stats.norm_sum.add_(finite_norm.sum())
            stats.finite_rows.add_(finite_1d.detach().sum())
            stats.rows.add_(detached_norm.numel())
            stats.clipped_rows.add_(
                (live_1d.detach() & (detached_norm > threshold.detach())).sum()
            )
            stats.nonfinite_rows.add_((~finite_1d.detach()).sum())
            if finite_norm.numel():
                stats.norm_max.copy_(torch.maximum(stats.norm_max, finite_norm.max()))

    scale = (threshold / raw_norm.clamp_min(1.0e-12)).clamp(max=1.0)
    scale = torch.where(finite_rows & has_live, scale, torch.zeros_like(scale))
    broadcast_shape = (-1,) + (1,) * (gradient.ndim - 1)
    safe_gradient = torch.where(
        finite_rows.view(broadcast_shape), gradient, torch.zeros_like(gradient)
    )
    return safe_gradient * scale.view(broadcast_shape)


class ActionTargets(NamedTuple):
    """Policy outputs and weights held constant for all regression steps."""

    base: torch.Tensor
    actions: torch.Tensor
    weights: torch.Tensor
    gradient_rms: torch.Tensor
    live_count: torch.Tensor


@torch.no_grad()
def make_targets(
    base: torch.Tensor,
    gradients: torch.Tensor,
    weights: torch.Tensor,
    *,
    step_rms: float,
    bound: float,
) -> ActionTargets:
    """Convert clipped ascent derivatives to targets in policy output units.

    Args:
        base: Means evaluated on the normalized rollout observations.
        gradients: Clipped action derivatives with one row per sample.
        weights: Validity weights from the critic rollout.
        step_rms: RMS displacement before action bounds are applied.
        bound: Symmetric component limit, disabled if nonpositive.

    Returns:
        Fixed actions, regression mask and diagnostics for this window.
    """
    if base.ndim != 2 or base.shape != gradients.shape or weights.shape != (len(base),):
        raise ValueError(
            "Expected matching [rows, actions] means and gradients, and [rows] weights."
        )
    live = (weights > 0.0) & (gradients.norm(dim=-1) > 0.0)
    mask = live.to(torch.float32)
    count = mask.sum()
    mean_sq = (gradients.square().sum(dim=-1) * mask).sum() / (
        count.clamp_min(1.0) * float(gradients.shape[-1])
    )
    rms = torch.sqrt(mean_sq + 1.0e-30)
    scale = torch.where(count > 0.0, float(step_rms) / rms, torch.zeros_like(rms))
    if bound > 0.0:
        actions = torch.clamp(
            base.clamp(-bound, bound) + scale * gradients, -bound, bound
        )
        # An out-of-range mean is trained back inside even if its adjoint is zero.
        live = live | (base.abs().amax(dim=-1) > bound)
    else:
        actions = base + scale * gradients
    return ActionTargets(base.detach(), actions, live.to(torch.float32), rms, count)
