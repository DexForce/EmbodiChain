# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""One bounded SHAC update on an already differentiated physics window."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import Tensor, nn

from .action_metric import ActionMetric, _unpack, conjugate_gradient

__all__ = ["action_limit", "natural_step"]


def _flat(values: Iterable[Tensor]) -> Tensor:
    return torch.cat([v.detach().reshape(-1) for v in values])


def _rms(x: Tensor) -> Tensor:
    return x.square().mean().sqrt()


def action_limit(update: int, total: int, peak: float, warmup: int) -> float:
    """Ramp the RMS bound, then decay it to 15% after 30% of the budget.

    Args:
        update: One-based window number.
        total: Full schedule length, including when inspecting a short prefix.
        peak: Peak in policy output units.
        warmup: Number of ramp updates, or zero.

    Returns:
        Maximum RMS change over all rows and action coordinates.
    """
    if not 1 <= update <= total or not 0 < peak <= 0.1 or warmup < 0:
        raise ValueError("Invalid SHAC action schedule.")
    ramp = min(update / warmup, 1.0) if warmup else 1.0
    phase = max(0.0, (update - 1) / max(1, total - 1) - 0.30) / 0.70
    return peak * ramp * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * phase)))


def _clip_derivative(raw: Tensor, low: Tensor, high: Tensor) -> Tensor:
    # minimum followed by maximum splits the gradient equally at a tie.
    return ((raw > low) & (raw < high)).to(raw) + 0.5 * (
        (raw == low) | (raw == high)
    ).to(raw)


def _relative_clip(g: Tensor, multiple: float) -> Tensor:
    # Use all time steps, including rows with zero gradient.
    lengths = g.norm(dim=1, keepdim=True)
    threshold = multiple * lengths.median()
    clipped = g * (threshold / lengths.clamp_min(1.0e-30)).clamp(max=1.0)
    return clipped


@torch.no_grad()
def _commit(
    actor: nn.Sequential,
    reference: nn.Sequential,
    inputs: Tensor,
    before: Tensor,
    direction: Tensor,
    factor: float,
    bound: float,
) -> tuple[Tensor, float, int]:
    parameters = tuple(actor.parameters())
    saved = tuple(reference.parameters())
    parts = _unpack(direction, parameters)
    for attempt in range(13):
        for p, old, change in zip(parameters, saved, parts, strict=True):
            p.copy_(old).add_(change, alpha=factor)
        change = actor(inputs) - before
        delta = float(_rms(change))
        if math.isfinite(delta) and delta <= bound + 1.0e-7:
            return change, factor, attempt
        factor *= 0.995 * min(0.90, bound / delta) if math.isfinite(delta) else 0.25
    for p, old in zip(parameters, saved, strict=True):
        p.copy_(old)
    raise FloatingPointError("SHAC could not satisfy the measured action bound.")


@torch.no_grad()
def natural_step(
    actor: nn.Sequential,
    reference: nn.Sequential,
    inputs: Tensor,
    gradient: Tensor,
    adjoints: Tensor,
    raw_actions: Tensor,
    bounds: tuple[Tensor, Tensor],
    *,
    update: int,
    limit: float,
    relative_clip: float = 3.0,
    damping: float = 0.02,
    iterations: int = 16,
) -> dict[str, float]:
    """Apply one constrained ascent step from a frozen actor.

    Args:
        actor: Destination for the new mean parameters.
        reference: Independent actor from the start of the rollout.
        inputs: Normalized actor inputs in time-major order.
        gradient: Full, flat actor ascent gradient before global norm clipping.
        adjoints: Ascending action gradients after per-step clipping.
        raw_actions: Gaussian samples before the action-space clamp.
        bounds: Lower and upper limits in policy coordinates.
        update: One-based update index.
        limit: Maximum measured RMS change of the network output.
        relative_clip: Cap row norms at this multiple of their median. Zero disables it.
        damping: Positive diagonal regularization of the action metric.
        iterations: Conjugate-gradient solve length.

    Returns:
        Measured action change, relative solver residual and backtracking count.
    """
    if not (1 <= update and 0 < limit <= 0.1 and 0 <= relative_clip < math.inf):
        raise ValueError("Invalid SHAC step settings.")
    if inputs.ndim != 2 or not len(inputs) or adjoints.shape != raw_actions.shape:
        raise ValueError("Expected a nonempty rollout with aligned rows.")
    for dst, src in zip(actor.parameters(), reference.parameters(), strict=True):
        if dst.data_ptr() == src.data_ptr() or dst.shape != src.shape:
            raise ValueError("Provide a matching, independent frozen actor.")
    full = ActionMetric(reference, inputs)
    if adjoints.shape != full.output.shape or gradient.shape != (
        sum(p.numel() for p in reference.parameters()),
    ):
        raise ValueError("Actor and rollout shapes disagree.")
    mask = _clip_derivative(raw_actions, *bounds)
    reconstructed = full.vjp(adjoints * mask)
    error = (gradient - reconstructed).norm() / gradient.norm().clamp_min(1.0e-25)
    used = (
        full.vjp(_relative_clip(adjoints, relative_clip) * mask)
        if relative_clip
        else gradient
    )
    # Subsample the curvature only. The ascent gradient uses the full batch.
    stride = min(4, len(inputs))
    sample = inputs[(update - 1) % stride :: stride].contiguous()
    step, residual = conjugate_gradient(
        ActionMetric(reference, sample), used, damping, iterations
    )
    prediction = _rms(full.jvp(step))
    check, param_scale, action_scale = torch.stack(
        [error, 1.0 / step.norm().clamp_min(1e-20), limit / prediction.clamp_min(1e-20)]
    ).tolist()
    if not math.isfinite(check) or check > 5e-4:
        raise FloatingPointError(f"Inconsistent SHAC rollout gradients ({check:g}).")
    change, _, retries = _commit(
        actor,
        reference,
        inputs,
        full.output,
        step,
        min(param_scale, action_scale),
        limit,
    )
    return {
        "shac_actual_rms": float(_rms(change)),
        "shac_residual": float(residual),
        "shac_backtracks": float(retries),
    }
