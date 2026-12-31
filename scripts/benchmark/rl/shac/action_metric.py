# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Matrix-free action metric for a Gaussian policy with fixed exploration scale."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

__all__ = ["ActionMetric", "conjugate_gradient"]


def _unpack(flat: Tensor, parameters: Sequence[Tensor]) -> tuple[Tensor, ...]:
    pieces = flat.split([p.numel() for p in parameters])
    return tuple(x.view_as(p) for x, p in zip(pieces, parameters, strict=True))


class ActionMetric:
    """Hold normalized inputs fixed and apply the Jacobian of the action mean.

    The local model caches the layer inputs and ELU derivatives. Its parameter
    order is the order of the actor's linear layers, weight then bias. The
    caller must keep the reference parameters unchanged while using the map.

    Args:
        actor: Biased linear layers with unit-alpha ELU and optional final tanh.
        inputs: Nonempty, two-dimensional batch of normalized observations.
    """

    @torch.no_grad()
    def __init__(self, actor: nn.Sequential, inputs: Tensor) -> None:
        if inputs.ndim != 2 or inputs.shape[0] == 0:
            raise ValueError("Expected a nonempty matrix of actor observations.")
        if not isinstance(actor, nn.Sequential) or not len(actor):
            raise TypeError("The action metric requires a Linear/ELU sequential actor.")
        tanh = isinstance(actor[-1], nn.Tanh)
        end = len(actor) - int(tanh)
        if end % 2 != 1:
            raise TypeError("Expected a linear or tanh output on a Linear/ELU actor.")
        self._params = tuple(actor.parameters())
        self._rows = inputs.shape[0]
        self._layers: list[tuple[Tensor, Tensor, Tensor | None]] = []
        x = inputs
        for i in range(0, end, 2):
            layer = actor[i]
            if not isinstance(layer, nn.Linear) or layer.bias is None:
                raise TypeError("Expected a biased linear layer.")
            z = layer(x)
            slope = None
            if i + 1 < end:
                act = actor[i + 1]
                if not isinstance(act, nn.ELU) or act.alpha != 1.0:
                    raise TypeError("Only ELU with alpha=1 is supported.")
                z = act(z)
                slope = z.clamp_max(0.0) + 1.0
            elif tanh:
                z = actor[-1](z)
                slope = 1.0 - z.square()
            self._layers.append((x, layer.weight, slope))
            x = z
        if len(self._params) != 2 * len(self._layers):
            raise ValueError("Linear layers must have independent parameters.")
        self.output = x

    @torch.no_grad()
    def jvp(self, direction: Tensor) -> Tensor:
        """Apply the actor Jacobian.

        Args:
            direction: Flattened parameter perturbation.

        Returns:
            Linearized change of the action means, one row per observation.
        """
        blocks = _unpack(direction, self._params)
        tangent = None
        for i, (x, weight, slope) in enumerate(self._layers):
            y = torch.addmm(blocks[2 * i + 1], x, blocks[2 * i].T)
            if tangent is not None:
                y.addmm_(tangent, weight.T)
            tangent = y if slope is None else y * slope
        assert tangent is not None
        return tangent

    @torch.no_grad()
    def vjp(self, adjoint: Tensor) -> Tensor:
        """Accumulate action adjoints into the parameter space.

        Args:
            adjoint: One row per action mean. The loss reduction is already included.

        Returns:
            Flattened parameter gradient.
        """
        blocks: list[Tensor] = []
        for i in reversed(range(len(self._layers))):
            x, weight, slope = self._layers[i]
            delta = adjoint if slope is None else adjoint * slope
            blocks.extend((delta.sum(0), delta.T @ x))
            if i:
                adjoint = delta @ weight
        return torch.cat([v.reshape(-1) for v in reversed(blocks)])

    def normal(self, direction: Tensor, damping: float) -> Tensor:
        """Apply the mean action metric with diagonal damping.

        Args:
            direction: Flat parameter vector.
            damping: Positive diagonal shift.

        Returns:
            The product of (J transpose J / rows + damping I) and the vector.
        """
        return self.vjp(self.jvp(direction)) / self._rows + damping * direction


@torch.no_grad()
def conjugate_gradient(
    metric: ActionMetric, gradient: Tensor, damping: float, iterations: int
) -> tuple[Tensor, Tensor]:
    """Solve for one policy direction without building a dense Jacobian.

    Args:
        metric: Local actor map, typically on one quarter of the batch.
        gradient: Full-batch ascent gradient.
        damping: Positive diagonal shift.
        iterations: Fixed iteration count. No device-to-host test inside the loop.

    Returns:
        Parameter direction and relative residual norm.
    """
    if damping <= 0.0 or iterations < 1:
        raise ValueError("Damping and the iteration count must be positive.")
    scale = gradient.norm().clamp_min(1.0e-20)
    residual = gradient / scale
    search = residual
    solution = torch.zeros_like(residual)
    square = torch.dot(residual, residual)
    for _ in range(iterations):
        product = metric.normal(search, damping)
        step = square / torch.dot(search, product).clamp_min(1.0e-30)
        solution = solution + step * search
        residual = residual - step * product
        updated = torch.dot(residual, residual)
        search = residual + (updated / square.clamp_min(1.0e-30)) * search
        square = updated
    return solution * scale, square.sqrt()
