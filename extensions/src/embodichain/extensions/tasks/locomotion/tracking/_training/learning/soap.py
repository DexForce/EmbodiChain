# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SOAP for the motion actor using native Torch linear algebra."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from typing import Any

import torch
from torch import nn

from embodichain.utils.cuda_graph import CUDAGraphCallable

__all__: list[str] = []


def _axes(value: torch.Tensor) -> dict[int, int]:
    return {
        axis: size
        for axis, size in enumerate(value.shape)
        if value.ndim == 2 and size <= 4096
    }


def _project(
    value: torch.Tensor, bases: dict[int, torch.Tensor], *, inverse: bool = False
) -> torch.Tensor:
    if 0 in bases:
        value = (bases[0] if inverse else bases[0].T) @ value
    if 1 in bases:
        value = value @ (bases[1].T if inverse else bases[1])
    return value


def _direction(
    state: dict[str, Any],
    gradient: torch.Tensor,
    group: dict[str, Any],
    inverse_bias: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    beta1, beta2 = group["betas"]
    bases = state["bases"]
    mean = state["mean"].lerp_(gradient, 1 - beta1)
    variance = state["variance"].lerp_(_project(gradient, bases).square(), 1 - beta2)
    numerator = _project(mean, bases)
    if inverse_bias is None:
        numerator = numerator / (1 - beta1 ** state["step"])
        corrected = variance / (1 - beta2 ** state["step"])
    else:
        numerator = numerator * inverse_bias[0]
        corrected = variance * inverse_bias[1]
    denominator = corrected.sqrt().add_(group["eps"])
    return _project(numerator / denominator, bases, inverse=True)


def _state_storage(state: dict[str, Any]) -> tuple:
    """Identify the buffers read and mutated directly by a captured update."""
    tensors = (
        state["mean"],
        state["variance"],
        *state["bases"].values(),
        *state["grams"].values(),
    )
    return tuple((t.data_ptr(), t.stride()) for t in tensors)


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
        use_cuda_graph: bool = False,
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
        self._use_cuda_graph = use_cuda_graph
        self._graph: CUDAGraphCallable | None = None
        if use_cuda_graph:
            self.register_load_state_dict_post_hook(ActorSOAP._reset_graph)

    @staticmethod
    def validate_parameter_state(
        parameter: nn.Parameter, slots: Mapping[str, Any]
    ) -> None:
        """Check moment and per-axis factor layouts before restoring any weights."""

        def matches(value: Any, shape: tuple[int, ...]) -> bool:
            return (
                isinstance(value, torch.Tensor)
                and value.shape == shape
                and value.dtype == parameter.dtype
            )

        if type(slots.get("step")) is not int or slots["step"] < 1:
            raise ValueError("Invalid SOAP step")
        for name in ("mean", "variance"):
            if not matches(slots.get(name), parameter.shape):
                raise ValueError(f"Incompatible SOAP {name}")
        axes = _axes(parameter)
        for name in ("bases", "grams"):
            factors = slots.get(name)
            if (
                not isinstance(factors, Mapping)
                or factors.keys() != axes.keys()
                or any(not matches(factors[i], (n, n)) for i, n in axes.items())
            ):
                raise ValueError(f"Incompatible SOAP {name}")

    def _reset_graph(self) -> None:
        self._graph = None
        self.graph_status = "eager (restored)"

    @staticmethod
    def _update_factors(
        state: dict[str, Any],
        g: torch.Tensor,
        rate: float,
        refresh: bool,
        *,
        reuse_storage: bool = False,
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
                rotated = overlap @ variance if axis == 0 else variance @ overlap.T
                if reuse_storage:
                    # Keep the storage read by the next non-refresh replay.
                    variance.copy_(rotated)
                    basis.copy_(next_basis)
                else:
                    state["variance"] = rotated
                    basis = next_basis
            state["bases"][axis] = basis

    def _try_graph_step(self) -> bool:
        rows = [
            (group, p, self.state.get(p))
            for group in self.param_groups
            for p in group["params"]
        ]
        first = rows[0][1]
        if (
            not first.is_cuda
            or first.dtype not in (torch.float32, torch.float64)
            or any(
                not state
                or p.grad is None
                or p.device != first.device
                or p.dtype != first.dtype
                for _, p, state in rows
            )
        ):
            self.graph_status = "eager (initialization or incompatible gradients)"
            return False
        step = rows[0][2]["step"] + 1
        betas = tuple(rows[0][0]["betas"])
        if any(
            state["step"] + 1 != step or tuple(group["betas"]) != betas
            for group, _, state in rows
        ):
            self.graph_status = "eager (different SOAP steps or betas)"
            return False
        if any(step % group["precondition_every"] == 0 for group in self.param_groups):
            self.graph_status = "eager (SOAP refresh)"
            return False

        # Gradients are fresh APG outputs passed through static graph inputs.
        # Moments, Gram matrices and bases are captured directly by address.
        signature = (
            betas,
            first.device,
            first.dtype,
            tuple(
                (group["eps"], p.shape, _state_storage(state))
                for group, p, state in rows
            ),
        )
        if self._graph is None or signature != self._signature:
            self._one = first.new_ones(())
            inverse = self._inverse_bias = (first.new_empty(()), first.new_empty(()))

            def compute(gradients: tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
                directions = []
                for (group, _, state), grad in zip(rows, gradients, strict=True):
                    directions.append(_direction(state, grad, group, inverse))
                    ActorSOAP._update_factors(state, grad, 1 - betas[1], False)
                return directions

            self._graph = CUDAGraphCallable(
                compute,
                device=first.device,
                isolated_workspace=True,
                use_capture_guards=False,
            )
            self._signature = signature

        # CUDA scalar division multiplies by the rounded reciprocal. Divide a
        # unit value through the same kernel to preserve its rounding each step.
        for beta, dest in zip(betas, self._inverse_bias, strict=True):
            torch.div(self._one, 1 - beta**step, out=dest)
        directions = self._graph(tuple(p.grad for _, p, _ in rows))
        for (group, p, state), direction in zip(rows, directions, strict=True):
            p.add_(direction, alpha=-group["lr"])
            state["step"] = step
        self.graph_status = (
            "cuda_graph" if self._graph.is_captured else "eager (warming up)"
        )
        return True

    @torch.no_grad()
    def step(
        self, closure: Callable[[], torch.Tensor] | None = None
    ) -> torch.Tensor | None:
        """Apply one update, keeping initialization and basis refreshes eager."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
            self.graph_status = "eager (closure)"
        elif self._use_cuda_graph and self._try_graph_step():
            return None
        for group in self.param_groups:
            beta2 = group["betas"][1]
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
                            for axis, size in _axes(gradient).items()
                        },
                    )
                state["step"] += 1
                step = state["step"]
                bases = state["bases"]
                direction = _direction(state, gradient, group)
                parameter.add_(direction, alpha=-group["lr"])
                refresh = step == 1 or step % group["precondition_every"] == 0
                self._update_factors(
                    state,
                    gradient,
                    1 - beta2,
                    refresh,
                    reuse_storage=self._graph is not None,
                )
                if step == 1 and bases:
                    # The first update is plain Adam. Its diagonal second moment
                    # cannot be reused after the initial rotation. At this point
                    # the complete gradient history consists of this one sample.
                    state["variance"].copy_(
                        _project(gradient, bases).square().mul_(1 - beta2)
                    )
        return loss
