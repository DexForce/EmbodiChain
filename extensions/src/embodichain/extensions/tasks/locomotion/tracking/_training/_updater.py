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

from __future__ import annotations

from typing import Any

import torch

from embodichain.utils.cuda_graph import CUDAGraphCallable
from .world import _run_graph

__all__: list[str] = []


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
    from ._mimic import HiddenMuon

    if not isinstance(opt, HiddenMuon):
        return
    try:
        from torch.optim._muon import _zeropower_via_newtonschulz, _adjust_lr
    except ImportError:
        return
    graph = None

    def clear(optimizer: Any) -> None:
        nonlocal graph
        graph = None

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
            return False
        if graph is None:
            graph = _Update(opt)
        graph()
        return True

    opt._try_graph_step = try_graph_step
