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

"""Gradient stabilization primitives for differentiable rollouts."""

from __future__ import annotations

import math

import torch

__all__ = ["BatchedGradientNormStats", "clip_batched_gradient_norm"]


class BatchedGradientNormStats:
    """Accumulate row-wise adjoint norm and clipping statistics on-device.

    Args:
        device: Device on which hook-side counters are accumulated.
        row_loss_scale: Scalar reduction factor applied to each row in the
            loss (for example ``1 / (num_envs * horizon)`` for horizon-averaged
            mean returns). Hooks divide measured norms by this factor and
            scale ``max_norm`` by it so clipping thresholds and reported norms
            remain in per-environment unscaled units.
    """

    def __init__(
        self,
        device: torch.device | str,
        *,
        row_loss_scale: float = 1.0,
    ) -> None:
        if not math.isfinite(row_loss_scale) or row_loss_scale <= 0.0:
            raise ValueError("row_loss_scale must be finite and positive.")
        self.device = torch.device(device)
        self.row_loss_scale = float(row_loss_scale)
        self.norm_sum = torch.zeros((), device=self.device)
        self.norm_max = torch.zeros((), device=self.device)
        self.finite_rows = torch.zeros((), device=self.device)
        self.rows = torch.zeros((), device=self.device)
        self.clipped_rows = torch.zeros((), device=self.device)
        self.nonfinite_rows = torch.zeros((), device=self.device)
        # A finite vector can have an overflowing norm and still clip correctly.
        self.dropped_rows = torch.zeros((), device=self.device)

    def metrics(self) -> dict[str, float]:
        """Return statistics after backward has invoked registered hooks.

        Returns:
            Mean and maximum pre-clip norm plus clipped/non-finite fractions.
        """
        rows = float(self.rows)
        finite_rows = float(self.finite_rows)
        return {
            "action_adjoint_preclip_mean_norm": (
                float(self.norm_sum) / finite_rows if finite_rows > 0.0 else 0.0
            ),
            "action_adjoint_preclip_max_norm": float(self.norm_max),
            "action_adjoint_clipped_fraction": (
                float(self.clipped_rows) / rows if rows > 0.0 else 0.0
            ),
            "action_adjoint_dropped_rows": float(self.dropped_rows),
            "action_adjoint_nonfinite_fraction": (
                float(self.nonfinite_rows) / rows if rows > 0.0 else 0.0
            ),
        }


def clip_batched_gradient_norm(
    gradient: torch.Tensor,
    max_norm: float,
    stats: BatchedGradientNormStats | None = None,
    *,
    row_loss_scale: float | None = None,
    quantile: float = 0.0,
) -> torch.Tensor:
    """Clip each batch row without shortening the differentiable time horizon.

    Norms are computed with max-absolute-value scaling to avoid overflow in
    float32. A non-finite row is replaced with zeros while finite rows remain
    independent from one another. When ``row_loss_scale`` (or
    ``stats.row_loss_scale``) is provided, ``max_norm`` is interpreted in
    unscaled per-row objective units—independent of ``num_envs``,
    ``segment_length`` return normalization, and gradient accumulation—while
    incoming gradients are clipped at ``max_norm * row_loss_scale`` and
    recorded in ``stats`` in unscaled units.

    Args:
        gradient: Tensor whose first dimension identifies independent rows.
        max_norm: Maximum unscaled L2 norm per row. Zero disables the fixed
            limit.
        stats: Optional on-device accumulator populated before clipping.
        row_loss_scale: Optional positive loss-reduction scale per row. When
            omitted, reads ``stats.row_loss_scale`` if ``stats`` is given, or
            defaults to ``1.0``.
        quantile: Batch-relative limit in ``[0, 1)``. Rows are clipped to this
            quantile of the nonzero finite row norms of the same batch, so the
            limit follows the gradient scale of the task. Zero disables it.
            When both limits are active the smaller one applies.

    Returns:
        A finite tensor with the same shape, dtype, and device as ``gradient``.

    Raises:
        ValueError: If ``max_norm`` is negative, ``row_loss_scale`` is not
            finite and positive, ``quantile`` is outside ``[0, 1)``, or
            ``gradient`` is not batched.
    """
    if max_norm < 0.0:
        raise ValueError("max_norm cannot be negative.")
    if not 0.0 <= quantile < 1.0:
        raise ValueError("quantile must be in [0, 1).")
    if max_norm == 0.0 and quantile == 0.0:
        return gradient
    if gradient.ndim < 2:
        raise ValueError("gradient must have a leading batch dimension.")

    scale = (
        float(row_loss_scale)
        if row_loss_scale is not None
        else (float(stats.row_loss_scale) if stats is not None else 1.0)
    )
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("row_loss_scale must be finite and positive.")
    effective_limit = float(max_norm) * scale if max_norm > 0.0 else float("inf")

    flat = gradient.flatten(start_dim=1)
    finite_rows = torch.isfinite(flat).all(dim=1, keepdim=True)
    finite_values = torch.where(finite_rows, flat, torch.zeros_like(flat))
    max_abs = finite_values.abs().amax(dim=1, keepdim=True)
    min_scale = max(1.0e-30, float(torch.finfo(flat.dtype).tiny))
    safe_max_abs = max_abs.clamp_min(min_scale)
    unit_values = finite_values / safe_max_abs
    scaled_norm = unit_values.norm(dim=1, keepdim=True)
    raw_norm = max_abs * scaled_norm

    limit = torch.full_like(raw_norm[0, 0], effective_limit)
    if quantile > 0.0:
        with torch.no_grad():
            norms = raw_norm.detach().flatten()
            usable = finite_rows.flatten() & torch.isfinite(norms) & (norms > 0.0)
            # Static-shape lower quantile over the usable rows; unusable rows
            # sort last.
            ordered = (
                torch.where(usable, norms, torch.full_like(norms, float("inf")))
                .sort()
                .values
            )
            rank = ((usable.sum() - 1).clamp_min(0) * float(quantile)).long()
            limit = torch.minimum(limit, ordered.gather(0, rank.reshape(1))[0])
    bounded = torch.isfinite(limit)

    if stats is not None:
        with torch.no_grad():
            detached_norm = raw_norm.detach().flatten()
            unscaled_norm = (
                detached_norm if scale == 1.0 else detached_norm * (1.0 / scale)
            )
            finite = finite_rows.detach().flatten() & torch.isfinite(unscaled_norm)
            finite_norm = torch.where(
                finite,
                unscaled_norm,
                torch.zeros_like(unscaled_norm),
            )
            stats.norm_sum.add_(finite_norm.sum())
            stats.finite_rows.add_(finite.sum())
            stats.rows.add_(detached_norm.numel())
            stats.clipped_rows.add_((finite & (detached_norm > limit)).sum())
            stats.nonfinite_rows.add_((~finite).sum())
            stats.dropped_rows.add_((~finite_rows).sum())
            stats.norm_max.copy_(torch.maximum(stats.norm_max, finite_norm.max()))

    needs_clip = finite_rows & (
        (raw_norm > limit) | (~torch.isfinite(raw_norm) & bounded)
    )
    clipped_flat = torch.where(
        needs_clip,
        (unit_values / scaled_norm.clamp_min(1.0)) * limit,
        finite_values,
    )
    return clipped_flat.view_as(gradient)
