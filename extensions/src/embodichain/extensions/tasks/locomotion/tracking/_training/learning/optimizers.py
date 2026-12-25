# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Hidden-layer Muon, Adam and their optional captured updates."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any
import torch
from torch import nn

from embodichain.utils.cuda_graph import CUDAGraphCallable
from .online import _run_graph

__all__: list[str] = []


def bind_parameters(module: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    """Require exact ownership and persist names in update order for safe resume."""
    names = {
        param: name for name, param in module.named_parameters() if param.requires_grad
    }
    params = [p for group in optimizer.param_groups for p in group["params"]]
    if len(params) != len(names) or set(params) != names.keys():
        raise ValueError("Optimizer must own each trainable parameter exactly once")
    for group in optimizer.param_groups:
        group["param_names"] = [names[p] for p in group["params"]]


class HiddenMuon(torch.optim.Optimizer):
    """Muon on interior linear matrices, Adam elsewhere, one checkpoint schema.

    Both optimizers share the outer parameter groups and state. The standard
    learner owns clipping, nonfinite checks, counters and serialization.
    """

    def __init__(self, networks: Sequence[nn.Module], adam: torch.optim.Adam) -> None:
        if (
            not isinstance(adam, torch.optim.Adam)
            or len(adam.param_groups) != 1
            or adam.state
        ):
            raise ValueError("Hidden Muon requires one fresh Adam parameter group")
        group = adam.param_groups[0]
        hidden = []
        for net in networks:
            hidden.extend(
                [m.weight for m in net.modules() if isinstance(m, nn.Linear)][1:-1]
            )
        matrices = set(hidden)
        if (
            not matrices
            or len(matrices) != len(hidden)
            or not matrices.issubset(group["params"])
        ):
            raise ValueError(
                "Muon requires interior matrices in the Adam parameter group"
            )
        group["params"] = [p for p in group["params"] if p not in matrices]
        muon = torch.optim.Muon(
            hidden, lr=group["lr"], weight_decay=0.0, adjust_lr_fn="match_rms_adamw"
        )
        super().__init__(muon.param_groups + adam.param_groups, {})
        self._try_graph_step: Callable[[], bool] | None = None
        self._bind(muon, adam)

    def _bind(self, muon: torch.optim.Muon, adam: torch.optim.Adam) -> None:
        self._muon = muon
        self._adam = adam
        self._muon.state = self._adam.state = self.state

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        muon, adam = self.param_groups
        self._bind(torch.optim.Muon([muon]), torch.optim.Adam([adam]))

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Apply the two disjoint native updates exactly once."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        # Keep the public step wrapper so PyTorch runs TiedActor's gradient
        # and weight projections on eager, warmup, capture and replay steps.
        if (
            closure is None
            and self._try_graph_step is not None
            and self._try_graph_step()
        ):
            return None
        self._muon.step()
        self._adam.step()
        return loss


class _Update:
    """Replay the expensive Muon direction and fused Adam with current gradients and rates."""

    def __init__(self, owner: Any) -> None:
        self.owner = owner
        group, adam = owner.param_groups
        self.params = [*group["params"], *adam["params"]]
        self.device = self.params[0].device
        self.lr = torch.empty((), device=self.device)
        self.graph = CUDAGraphCallable(
            self._compute,
            device=self.device,
            use_capture_guards=False,
            clone_outputs=False,
        )

    def _compute(self, grads: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        from torch.optim._muon import _zeropower_via_newtonschulz

        opt = self.owner
        group, adam = opt.param_groups
        dirs = []
        m = group["momentum"]
        for p, g in zip(group["params"], grads):
            buf = opt.state[p]["momentum_buffer"]
            buf.lerp_(g, 1 - m)
            update = g.lerp(buf, m) if group["nesterov"] else buf
            dirs.append(
                _zeropower_via_newtonschulz(
                    update, group["ns_coefficients"], group["ns_steps"], group["eps"]
                )
            )
        orig, capture = adam["lr"], adam["capturable"]
        old = [p.grad for p in adam["params"]]
        adam["lr"], adam["capturable"] = self.lr, True
        try:
            for p, g in zip(adam["params"], grads[len(dirs) :], strict=True):
                p.grad = g
            opt._adam.step()
        finally:
            for p, g in zip(adam["params"], old, strict=True):
                p.grad = g
            adam["lr"], adam["capturable"] = orig, capture
        return tuple(dirs)

    @torch.no_grad()
    def __call__(self) -> None:
        from torch.optim._muon import _adjust_lr

        group, adam = self.owner.param_groups
        self.lr.fill_(adam["lr"])
        updates = _run_graph(
            self.graph, self.device, tuple(p.grad for p in self.params)
        )
        for p, u in zip(group["params"], updates, strict=True):
            p.add_(u, alpha=-_adjust_lr(group["lr"], group["adjust_lr_fn"], p.shape))


def install(opt: Any) -> None:
    """Keep the eager fallback for restore, incomplete gradients or unsupported Muon."""

    if not isinstance(opt, HiddenMuon):
        return
    try:
        from torch.optim._muon import _zeropower_via_newtonschulz, _adjust_lr
    except ImportError:
        opt.graph_status = "eager (Muon capture kernels unavailable)"
        return
    if not opt.param_groups[1]["fused"]:
        opt.graph_status = "eager (requires fused Adam)"
        return
    graph = None
    opt.graph_status = "eager (no optimizer step yet)"

    def clear(optimizer: Any) -> None:
        nonlocal graph
        graph = None
        opt.graph_status = "eager (restored)"

    opt.register_load_state_dict_post_hook(clear)

    def try_graph_step() -> bool:
        nonlocal graph
        mu, adam = opt.param_groups
        if (
            mu["weight_decay"]
            or not adam["fused"]
            or any(
                p.grad is None or not opt.state.get(p)
                for g in opt.param_groups
                for p in g["params"]
            )
        ):
            opt.graph_status = (
                "eager (missing gradient, uninitialized state or incompatible group)"
            )
            return False
        if graph is None:
            graph = _Update(opt)
        graph()
        opt.graph_status = (
            "cuda_graph" if graph.graph.is_captured else "eager (warming up)"
        )
        return True

    opt._try_graph_step = try_graph_step
