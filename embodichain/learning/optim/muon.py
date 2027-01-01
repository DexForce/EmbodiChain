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

"""Hidden-layer Muon, Adam and their optional captured updates."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any
import torch
from torch import nn

from embodichain.utils.cuda_graph import CUDAGraphCallable

__all__ = ["HiddenMuon", "enable_muon_graph"]


def _require_torch_muon() -> type[torch.optim.Optimizer]:
    muon_cls = getattr(torch.optim, "Muon", None)
    if muon_cls is None:
        raise RuntimeError("HiddenMuon requires torch.optim.Muon (PyTorch >= 2.10).")
    return muon_cls


class HiddenMuon(torch.optim.Optimizer):
    """Muon on interior linear matrices, Adam/AdamW elsewhere, one checkpoint schema.

    Both optimizers share the outer parameter groups and state. The standard
    learner owns clipping, nonfinite checks, counters and serialization.

    Args:
        networks: Networks whose interior linear layers use Muon.
        adam: Fresh single-group Adam or AdamW optimizer owning the full
            parameter set.
        muon_lr: Optional learning rate for the Muon parameter group. Defaults
            to ``adam``'s learning rate.
        weight_decay: Weight decay applied to the Muon parameter group.
        momentum: Momentum coefficient for Muon.
        nesterov: Whether Muon uses Nesterov momentum.
        ns_coefficients: Newton-Schulz polynomial coefficients for Muon.
        eps: Numerical epsilon for Newton-Schulz orthogonalization.
        ns_steps: Number of Newton-Schulz iterations.
        adjust_lr_fn: PyTorch Muon learning-rate scaling mode
            (``"match_rms_adamw"``, ``"original"``, or ``None``).
        include_input_layer: When ``True``, apply Muon to input and hidden
            linear matrices (``[:-1]``) rather than interior layers only
            (``[1:-1]``), keeping only the final output linear head on Adam/AdamW.
    """

    # Preserve the fully qualified wire identity used in schema 8 learner state.
    checkpoint_type = "embodichain.extensions.tasks.locomotion.tracking._training.learning.optimizers.HiddenMuon"

    def __init__(
        self,
        networks: Sequence[nn.Module],
        adam: torch.optim.Adam | torch.optim.AdamW,
        *,
        muon_lr: float | None = None,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = (3.4445, -4.775, 2.0315),
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: str | None = "match_rms_adamw",
        include_input_layer: bool = False,
    ) -> None:
        muon_cls = _require_torch_muon()
        if (
            not isinstance(adam, (torch.optim.Adam, torch.optim.AdamW))
            or len(adam.param_groups) != 1
            or adam.state
        ):
            raise ValueError(
                "Hidden Muon requires one fresh Adam/AdamW parameter group"
            )
        group = dict(adam.param_groups[0])
        if not isinstance(include_input_layer, bool):
            raise TypeError("include_input_layer must be a boolean.")
        hidden = []
        for net in networks:
            linear_weights = [
                m.weight for m in net.modules() if isinstance(m, nn.Linear)
            ]
            selected = (
                linear_weights[:-1] if include_input_layer else linear_weights[1:-1]
            )
            hidden.extend(weight for weight in selected if weight.requires_grad)
        matrices = set(hidden)
        if (
            not matrices
            or len(matrices) != len(hidden)
            or not matrices.issubset(group["params"])
        ):
            layer_scope = "input/hidden" if include_input_layer else "interior"
            raise ValueError(
                f"Muon requires {layer_scope} matrices in the Adam parameter group"
            )
        muon = muon_cls(
            hidden,
            lr=group["lr"] if muon_lr is None else muon_lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_coefficients=ns_coefficients,
            eps=eps,
            ns_steps=ns_steps,
            adjust_lr_fn=adjust_lr_fn,
        )
        # Muon follows network order, which can differ from Adam's input order.
        params = group["params"]
        group["params"] = [p for p in params if p not in matrices]
        if not group["params"]:
            raise ValueError(
                "Hidden Muon requires at least one non-Muon parameter for the base optimizer"
            )
        if "param_names" in group:
            names = dict(zip(params, group["param_names"], strict=True))
            muon.param_groups[0]["param_names"] = [names[p] for p in hidden]
            group["param_names"] = [names[p] for p in group["params"]]
        adam_cls = (
            torch.optim.AdamW
            if group.get("decoupled_weight_decay", False)
            else torch.optim.Adam
        )
        adam = adam_cls([group])
        super().__init__(muon.param_groups + adam.param_groups, {})
        self._try_graph_step: Callable[[], bool] | None = None
        self._bind(muon, adam)

    def _bind(
        self,
        muon: torch.optim.Optimizer,
        adam: torch.optim.Adam | torch.optim.AdamW,
    ) -> None:
        self._muon = muon
        self._adam = adam
        self._muon.state = self.state
        # Native Adam migrates legacy numeric step counters to scalar tensors.
        self._adam.__setstate__({"state": self.state})

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        muon_cls = _require_torch_muon()
        muon, adam = self.param_groups
        adam_cls = (
            torch.optim.AdamW
            if adam.get("decoupled_weight_decay", False)
            else torch.optim.Adam
        )
        self._bind(muon_cls([muon]), adam_cls([adam]))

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
    """Replay the expensive Muon direction and fused Adam/AdamW with current gradients and rates."""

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
            isolated_workspace=True,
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
        updates = self.graph(tuple(p.grad for p in self.params))
        for p, u in zip(group["params"], updates, strict=True):
            p.add_(u, alpha=-_adjust_lr(group["lr"], group["adjust_lr_fn"], p.shape))


def enable_muon_graph(opt: torch.optim.Optimizer) -> None:
    """Enable replay after warmup when the optimizer supports captured Muon.

    Args:
        opt: Fresh optimizer. Non-Muon optimizers keep their existing step.
    """

    if not isinstance(opt, HiddenMuon):
        return
    device = opt.param_groups[0]["params"][0].device
    if device.type != "cuda" or any(
        p.device != device for group in opt.param_groups for p in group["params"]
    ):
        opt.graph_status = "eager (requires one CUDA device)"
        return
    try:
        from torch.optim._muon import _zeropower_via_newtonschulz, _adjust_lr
    except ImportError:
        opt.graph_status = "eager (Muon capture kernels unavailable)"
        return
    if not opt.param_groups[1]["fused"]:
        opt.graph_status = "eager (requires fused Adam/AdamW)"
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
