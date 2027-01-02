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

__all__ = ["action_limit", "apply_shac_step"]


def _flat(values: Iterable[Tensor]) -> Tensor:
    return torch.cat([v.detach().reshape(-1) for v in values])


def _rms(x: Tensor) -> Tensor:
    return x.square().mean().sqrt()


def _cosine(x: Tensor, y: Tensor) -> Tensor:
    return (x * y).sum() / (x.norm() * y.norm()).clamp_min(1.0e-30)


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


def _relative_clip(g: Tensor, multiple: float) -> tuple[Tensor, Tensor, Tensor]:
    # SHAC clips again after per-step backward clipping. Its median includes
    # zeros, unlike the live-row median used to create NablaPO targets.
    lengths = g.norm(dim=1, keepdim=True)
    threshold = multiple * lengths.median()
    clipped = g * (threshold / lengths.clamp_min(1.0e-30)).clamp(max=1.0)
    return clipped, threshold, (lengths > threshold).float().mean()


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
def apply_shac_step(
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
    direction: str,
    relative_clip: float = 0.0,
    damping: float = 0.02,
    iterations: int = 16,
) -> dict[str, float]:
    """Replace one Adam proposal with a checked mean-network update.

    Args:
        actor: Network after the native Adam proposal, updated in place.
        reference: Independent frozen copy from the start of the window.
        inputs: Fixed pre-update normalized inputs in time-major order.
        gradient: Flat ascent gradient saved before global parameter clipping.
        adjoints: Per-step clipped ascent adjoints at the bounded actions, including loss reduction.
        raw_actions: Samples before applying the action-space bounds.
        bounds: Lower and upper bounds of the action space.
        update: One-based window number.
        limit: Bound on the actual change in policy means.
        direction: "adam" for shrink-only control or "natural" for the solve.
        relative_clip: Additional median multiplier. Zero disables this weighting.
        damping: Diagonal damping of the sampled action metric.
        iterations: Conjugate-gradient iterations per policy update.

    Returns:
        Measured action changes and diagnostics for the matched comparisons.
    """
    if direction not in ("adam", "natural") or not 0 < limit <= 0.1 or update < 1:
        raise ValueError("Invalid policy direction, action limit or update.")
    if relative_clip < 0 or (direction == "adam" and relative_clip != 0):
        raise ValueError("Relative clipping applies only to the natural direction.")
    if actor is reference or any(
        a is b for a, b in zip(actor.parameters(), reference.parameters(), strict=True)
    ):
        raise ValueError(
            "The reference actor must be a separate copy from before the proposal."
        )
    if gradient.ndim != 1 or gradient.numel() != sum(
        p.numel() for p in reference.parameters()
    ):
        raise ValueError(
            "Expected one flat gradient in reference actor parameter order."
        )
    if adjoints.shape != raw_actions.shape or len(inputs) != len(adjoints):
        raise ValueError("The three rollout buffers must have the same row order.")
    full = ActionMetric(reference, inputs)
    if full.output.shape != adjoints.shape:
        raise ValueError("Actor output and action adjoints disagree.")
    before = full.output
    proposal = actor(inputs) - before
    mask = _clip_derivative(raw_actions, *bounds)
    slope = adjoints * mask
    reconstructed = full.vjp(slope)
    error = (gradient - reconstructed).norm() / gradient.norm().clamp_min(1.0e-25)
    # Also measure the clipped comparison on arms which do not apply it.
    weighted, threshold, fraction = _relative_clip(adjoints, relative_clip or 3.0)
    weighted_slope = weighted * mask
    filtered = full.vjp(weighted_slope)
    used = filtered if relative_clip else gradient
    if direction == "adam":
        step = _flat(actor.parameters()) - _flat(reference.parameters())
        residual = step.new_zeros(())
    else:
        # Rotate the sample used to estimate J^T J. The RHS always uses all rows.
        stride = min(4, len(inputs))
        sample = inputs[(update - 1) % stride :: stride].contiguous()
        step, residual = conjugate_gradient(
            ActionMetric(reference, sample), used, damping, iterations
        )
    predicted = full.jvp(step)
    norm = _rms(predicted)
    check, theta_limit, action_scale = torch.stack(
        [error, 1.0 / step.norm().clamp_min(1.0e-20), limit / norm.clamp_min(1.0e-20)]
    ).tolist()
    if not math.isfinite(check) or check > 5.0e-4:
        raise FloatingPointError(f"Inconsistent SHAC rollout gradients ({check:g}).")
    factor = min(theta_limit, action_scale, 1.0 if direction == "adam" else math.inf)
    change, factor, attempts = _commit(
        actor, reference, inputs, before, step, factor, limit
    )
    measures = {
        "actual_rms": _rms(change),
        "adam_rms": _rms(proposal),
        "approx_rms": norm * factor,
        "linear_error": _rms(change - predicted * factor),
        "step_norm": step.norm() * factor,
        "residual": residual,
        "raw_cos": _cosine(change, slope),
        "filtered_cos": _cosine(change, weighted_slope),
        "adam_cos": _cosine(proposal, slope),
        "adam_filtered_cos": _cosine(proposal, weighted_slope),
        "gradient_angle": _cosine(filtered, gradient),
        "filtered_fraction": fraction,
        "clip_at": threshold / (1.0 / len(inputs)),
    }
    values = dict(
        zip(measures, torch.stack(list(measures.values())).tolist(), strict=True)
    )
    values.update(
        limit=limit, scaled=factor, backtrack=float(attempts), ref_error=check
    )
    if not all(math.isfinite(x) for x in values.values()):
        raise FloatingPointError("Non-finite SHAC action diagnostics.")
    return values
