# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Reconstruct mean-network gradients on disjoint groups of rollout environments."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..algorithms.action_metric import ActionMetric
from ..algorithms.shac import _clip_derivative, _flat
from ..algorithms.targets import ActionTargets


class GradientAgreement:
    """Capture one pre-clipping actor gradient and check its two partial sums.

    Args:
        actor: Live mean network, used only for reading its parameter gradients.
    """

    def __init__(self, actor: nn.Module):
        self.parameters = tuple(actor.parameters())
        self.reference: Tensor | None = None

    def capture(self) -> None:
        """Read the full gradient before global clipping or an optimizer step."""
        self.reference = _flat(p.grad for p in self.parameters)

    @torch.no_grad()
    def measure(
        self,
        actor: nn.Sequential,
        inputs: Tensor,
        update: int,
        raw: Tensor,
        adjoints: Tensor,
        bounds: tuple[Tensor, Tensor],
        batch: ActionTargets | None,
    ) -> dict[str, Tensor]:
        """Split by environment, keeping all time steps from one scene together.

        Args:
            actor: Actor snapshot from the start of this update.
            inputs: Time-major normalized observations on the original rollout.
            update: One-based window number.
            raw: Actions before clipping, with axes time, environment and action.
            adjoints: SHAC action loss derivatives after the backward hooks.
            bounds: Action limits used by the rollout.
            batch: Fixed targets for the first NablaPO fit, or None for SHAC.

        Returns:
            Cosine between the two actor gradients and relative reconstruction error.
        """
        if self.reference is None:
            raise RuntimeError("Capture the pre-clipping gradient before measuring.")
        steps, count, dim = raw.shape
        if count < 2 or len(inputs) != steps * count:
            raise ValueError("Expected one actor input per step and environment.")
        rng = torch.Generator(device="cpu").manual_seed(20261225 + update)
        first = torch.randperm(count, device="cpu", generator=rng) < count // 2
        mask = first.to(inputs.device).repeat(steps).unsqueeze(1)
        if batch is None:
            slope = adjoints * _clip_derivative(raw.flatten(0, 1), *bounds)
        else:
            delta = batch.base - batch.actions
            slope = (
                2
                * delta
                * batch.weights[:, None]
                / (dim * batch.weights.sum().clamp_min(1.0))
            )
        metric = ActionMetric(actor, inputs)
        a = metric.vjp(torch.where(mask, slope, 0.0)).double()
        b = metric.vjp(torch.where(mask, 0.0, slope)).double()
        reference = self.reference.double()
        self.reference = None
        scale = a.norm() * b.norm()
        cosine = torch.dot(a, b) / scale
        return {
            "split_gradient_cosine": cosine,
            "split_reference_norm": reference.norm(),
            "split_gradient_error": (a + b - reference).norm()
            / reference.norm().clamp_min(1e-30),
        }
