# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Learning-rate warmup, startup controls and observation diagnostics."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from embodichain.learning.rl.normalization import RunningObservationNormalizer

__all__ = ["GradualNormalizer", "align_critic", "make_schedule"]


def make_schedule(
    optimizer: torch.optim.Optimizer, total: int, end_ratio: float, warmup: int = 0
) -> torch.optim.lr_scheduler.LRScheduler:
    """Set the rate for the first window before any optimizer update.

    Args:
        optimizer: Actor or critic optimizer.
        total: Planned windows, including any unexecuted tail of a short trial.
        end_ratio: Final learning rate divided by the peak rate.
        warmup: Linear warmup in windows.

    Returns:
        Scheduler to advance once per physics window.
    """
    if not 0 <= warmup < total:
        raise ValueError("Warmup must finish before the full training budget.")
    if warmup == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total, eta_min=optimizer.param_groups[0]["lr"] * end_ratio
        )

    def rate(i: int) -> float:
        if i < warmup:
            return (i + 1) / warmup
        angle = math.pi * (i - warmup) / (total - warmup)
        return end_ratio + (1.0 - end_ratio) * 0.5 * (1.0 + math.cos(angle))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=rate)


class GradualNormalizer(RunningObservationNormalizer):
    """Startup control that moves the initial statistics 1% per window."""

    @torch.no_grad()
    def update(self, observations: Tensor) -> None:
        """Blend empirical moments without changing normalization at inference.

        Args:
            observations: Complete raw rollout matrix.
        """
        if observations.ndim != 2 or observations.shape[1] != self.observation_dim:
            raise ValueError("Incompatible observation shape.")
        if not len(observations):
            return
        if not bool(torch.isfinite(observations).all()):
            raise ValueError("Cannot update with non-finite observations.")
        self.mean.lerp_(observations.mean(0), 0.01)
        self.var.lerp_(observations.var(dim=0, unbiased=False).clamp_min(1e-6), 0.01)
        self.count += len(observations)


@torch.no_grad()
def align_critic(
    layer: nn.Linear,
    old_mean: Tensor,
    old_denom: Tensor,
    new_mean: Tensor,
    new_denom: Tensor,
    mask: Tensor,
) -> None:
    """Preserve the critic's first affine map across a normalization change.

    Args:
        layer: First biased critic layer, modified once after window one.
        old_mean: Previous input shift.
        old_denom: Previous input denominator, including epsilon.
        new_mean: Updated input shift.
        new_denom: Updated input denominator.
        mask: True only for fields that are normalized.
    """
    if not isinstance(layer, nn.Linear) or layer.bias is None:
        raise TypeError("The critic must begin with a biased linear layer.")
    scale = torch.where(mask, new_denom / old_denom, 1.0)
    shift = torch.where(mask, (new_mean - old_mean) / old_denom, 0.0)
    layer.bias.add_(layer.weight @ shift)
    layer.weight.mul_(scale.unsqueeze(0))
