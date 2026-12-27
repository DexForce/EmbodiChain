# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SOAP for the motion actor using native Torch linear algebra."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import torch
from torch import nn

__all__: list[str] = []


def _project(
    value: torch.Tensor, bases: dict[int, torch.Tensor], *, inverse: bool = False
) -> torch.Tensor:
    if 0 in bases:
        value = (bases[0] if inverse else bases[0].T) @ value
    if 1 in bases:
        value = value @ (bases[1].T if inverse else bases[1])
    return value


class ActorSOAP(torch.optim.Optimizer):
    """Apply Adam in the evolving eigenbasis of the actor's gradient Gram matrices.

    APG owns clipping and rejection of nonfinite updates. Vectors and axes wider
    than 4096 keep their original coordinates. The first moment stays in model
    coordinates. Refreshes propagate the diagonal second moment into the new basis.
    All statistics and refresh counters belong to the optimizer checkpoint.
    """

    graph_status = "eager (SOAP)"

    def __init__(
        self,
        actor: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        precondition_every: int = 50,
        encoder_lr_multiplier: float = 0.1,
    ) -> None:
        if (
            not isinstance(optimizer, torch.optim.Adam)
            or len(optimizer.param_groups) != 1
            or optimizer.state
        ):
            raise ValueError("SOAP requires a fresh actor Adam optimizer")
        group = optimizer.param_groups[0]
        if any(
            group.get(key)
            for key in ("weight_decay", "amsgrad", "maximize", "differentiable")
        ):
            raise ValueError("SOAP requires ordinary Adam without weight decay")
        if (
            type(precondition_every) is not int
            or precondition_every < 1
            or not 0 < encoder_lr_multiplier < math.inf
            or group["eps"] <= 0
        ):
            raise ValueError(
                "SOAP requires positive refresh interval, encoder rate and epsilon"
            )
        encoder = set(actor.encoder.parameters())
        params = group["params"]
        if not encoder or set(params) != set(actor.parameters()):
            raise ValueError("SOAP requires the complete actor parameter group")
        lr = float(group["lr"])
        super().__init__(
            [
                dict(
                    params=[p for p in params if p in encoder],
                    lr=lr * encoder_lr_multiplier,
                ),
                dict(params=[p for p in params if p not in encoder], lr=lr),
            ],
            dict(
                betas=group["betas"],
                eps=group["eps"],
                precondition_every=precondition_every,
            ),
        )

    @staticmethod
    def _update_factors(
        state: dict[str, Any], g: torch.Tensor, rate: float, refresh: bool
    ) -> None:
        for axis, gram in state["grams"].items():
            flat = g if axis == 0 else g.T
            gram.lerp_(flat @ flat.T, rate)
            if not refresh:
                continue
            basis = state["bases"].get(axis)
            if basis is None:
                # Initialize after the first ordinary Adam step. A rank-deficient
                # gradient is common on the first minibatch.
                try:
                    _, vectors = torch.linalg.eigh(gram)
                    basis = vectors.flip(-1)
                except torch.linalg.LinAlgError:
                    # A very wide layer can have hundreds of repeated zero
                    # eigenvalues. The left singular vectors of a positive
                    # semidefinite Gram matrix give the same eigenspaces.
                    basis = torch.linalg.svd(gram, full_matrices=False).U
            else:
                # One subspace iteration, ordered by estimated eigenvalue.
                product = gram @ basis
                order = (basis * product).sum(0).argsort(descending=True)
                next_basis = torch.linalg.qr(product.index_select(1, order)).Q
                # QR rotates the axes as well as permuting them. Propagate the
                # diagonal covariance without constructing its full Kronecker
                # product. A permutation alone can leave a zero denominator
                # under a nonzero projected first moment.
                overlap = (next_basis.T @ basis).square_()
                variance = state["variance"]
                state["variance"] = (
                    overlap @ variance if axis == 0 else variance @ overlap.T
                )
                basis = next_basis
            state["bases"][axis] = basis

    @torch.no_grad()
    def step(
        self, closure: Callable[[], torch.Tensor] | None = None
    ) -> torch.Tensor | None:
        """Take one eager step, retaining preconditioners for subsequent updates."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                state = self.state[parameter]
                if not state:
                    state.update(
                        step=0,
                        mean=torch.zeros_like(gradient),
                        variance=torch.zeros_like(gradient),
                        bases={},
                        grams={
                            axis: gradient.new_zeros(size, size)
                            for axis, size in enumerate(gradient.shape)
                            if gradient.ndim == 2 and size <= 4096
                        },
                    )
                state["step"] += 1
                step = state["step"]
                bases = state["bases"]
                mean = state["mean"].lerp_(gradient, 1 - beta1)
                variance = state["variance"].lerp_(
                    _project(gradient, bases).square(), 1 - beta2
                )
                numerator = _project(mean, bases) / (1 - beta1**step)
                denominator = (variance / (1 - beta2**step)).sqrt().add_(group["eps"])
                direction = _project(numerator / denominator, bases, inverse=True)
                parameter.add_(direction, alpha=-group["lr"])
                refresh = step == 1 or step % group["precondition_every"] == 0
                self._update_factors(state, gradient, 1 - beta2, refresh)
                if step == 1 and bases:
                    # The first update is plain Adam. Its diagonal second moment
                    # cannot be reused after the initial rotation. At this point
                    # the complete gradient history consists of this one sample.
                    variance.copy_(_project(gradient, bases).square().mul_(1 - beta2))
        return loss
