# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Repeated, weighted policy regression on a single set of action targets."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .targets import ActionTargets

__all__ = ["FitResult", "fit_actions"]


class FitResult(NamedTuple):
    """Totals over finite optimizer steps in one window."""

    completed: int
    loss_sum: Tensor
    norm_sum: Tensor


def fit_actions(
    predict: Callable[[Tensor], Tensor],
    parameters: Iterable[nn.Parameter],
    optimizer: torch.optim.Optimizer,
    inputs: Tensor,
    targets: ActionTargets,
    *,
    steps: int,
    batch_size: int,
    max_grad_norm: float,
    after_clip: Callable[[], None] | None = None,
    generator: torch.Generator | None = None,
    observe: Callable[[int, int, Tensor | None], None] | None = None,
) -> FitResult:
    """Fit the same targets repeatedly, drawing fresh rows for each minibatch.

    Args:
        predict: Actor mean as a function of normalized observations.
        parameters: Parameters covered by global gradient clipping.
        optimizer: Stateful optimizer shared across windows.
        inputs: Frozen rollout inputs, one row per environment and control step.
        targets: Fixed actions and validity weights.
        steps: Number of optimizer attempts.
        batch_size: Draws with replacement per attempt. Zero or at least the
            row count uses every row exactly once.
        max_grad_norm: Bound on the parameter gradient.
        after_clip: Optional algorithm hook before a finite optimizer step.
        generator: Optional device generator reserved for row selection.
        observe: Optional measurement hook receiving attempt, boundary and indices.

    Returns:
        Number of completed steps, loss sum and pre-clip norm sum. The caller
        advances any learning-rate scheduler once per completed window.
    """
    n = len(inputs)
    if steps < 1 or batch_size < 0 or n == 0:
        raise ValueError(
            "Expected positive fit steps, nonempty inputs and nonnegative batch size."
        )
    if targets.weights.shape != (n,) or targets.actions.shape[0] != n:
        raise ValueError("Each input row needs an action target and one scalar weight.")
    params = tuple(parameters)
    loss_sum = torch.zeros((), dtype=torch.float32, device=inputs.device)
    norm_sum = torch.zeros_like(loss_sum)
    completed = 0
    mass = targets.weights.sum()
    if not bool(mass > 0):
        return FitResult(0, loss_sum, norm_sum)
    denominator = mass.clamp_min(1.0)
    for k in range(steps):
        if observe is not None:
            observe(k, 0, None)
        idx = None
        if 0 < batch_size < n:
            idx = torch.randint(
                0, n, (batch_size,), device=inputs.device, generator=generator
            )
        if observe is not None:
            observe(k, 1, idx)
        if idx is None:
            x, y, w, denom = inputs, targets.actions, targets.weights, denominator
        else:
            x, y, w = inputs[idx], targets.actions[idx], targets.weights[idx]
            denom = w.sum().clamp_min(1.0)
        if observe is not None:
            observe(k, 2, None)
        prediction = predict(x)
        if prediction.shape != y.shape or prediction.ndim != 2:
            raise ValueError(
                "Policy means and targets must be matching [rows, actions] matrices."
            )
        loss = ((prediction - y).square().mean(dim=-1) * w).sum() / denom
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if observe is not None:
            observe(k, 3, None)
        norm = nn.utils.clip_grad_norm_(params, max_grad_norm)
        finite = bool(torch.isfinite(loss) & torch.isfinite(norm))
        if observe is not None:
            observe(k, 4, None)
        if finite:
            if after_clip is not None:
                after_clip()
            optimizer.step()
            loss_sum = loss_sum + loss.detach()
            norm_sum = norm_sum + norm.detach()
            completed += 1
        else:
            optimizer.zero_grad(set_to_none=True)
        if observe is not None:
            observe(k, 5, None)
    return FitResult(completed, loss_sum, norm_sum)
