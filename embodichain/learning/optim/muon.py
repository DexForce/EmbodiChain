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

from collections.abc import Callable, Mapping, Sequence
from typing import Any
from weakref import ref
import torch
from torch import nn

from embodichain.utils.cuda_graph import CUDAGraphCallable

__all__ = ["HiddenMuon", "enable_muon_graph"]


# Three quintics from Polar Express (Amsel et al., 2025). A small safety
# margin on the first two maps keeps roundoff inside the convergence interval.
_POLAR = (
    (
        8.28721201814563 / 1.01,
        -23.595886519098837 / 1.01**3,
        17.300387312530933 / 1.01**5,
    ),
    (
        4.107059111542203 / 1.01,
        -2.9478499167379106 / 1.01**3,
        0.5448431082926601 / 1.01**5,
    ),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
)
_Map = tuple[torch.Tensor, torch.Tensor]


def _normuon(update: torch.Tensor, factor: torch.Tensor | None) -> torch.Tensor:
    """Whiten the columns, orthogonalize, then equalize output-neuron RMS."""
    if factor is not None:
        update = update.float() @ factor.T
    tall = update.shape[0] > update.shape[1]
    x = (update.T if tall else update).bfloat16()
    x = x / (x.float().norm().clamp_min(1e-7) * 1.02).bfloat16()
    for a, b, c in _POLAR:
        gram = x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, poly, x, beta=a)
    direction = (x.T if tall else x).float()
    if factor is not None:
        back = direction @ factor
        direction = back * (direction.norm() / back.norm().clamp_min(1e-15))
    rms2 = direction.square().mean(1, keepdim=True).add_(1e-12)
    return direction * (rms2.mean() / rms2).sqrt()


class _InputMoments:
    """Sample every fourth row from differentiable passes of the live network."""

    def __init__(self, layer: nn.Linear) -> None:
        self.reflection: _Map | None = None
        self.rows: list[torch.Tensor] = []
        self.captured = False
        self.new_window = True
        target, weight = ref(self), ref(layer.weight)

        def sample(module: nn.Linear, args: tuple[torch.Tensor, ...]) -> None:
            # Copies of the actor, including its EMA, must not populate this batch.
            owner = target()
            if (
                owner is None
                or not torch.is_grad_enabled()
                or module.weight is not weight()
            ):
                return
            if owner.new_window:
                owner.rows.clear()
                owner.captured = (
                    args[0].is_cuda and torch.cuda.is_current_stream_capturing()
                )
                owner.new_window = False
            x = args[0].detach().reshape(-1, module.in_features)[::4]
            # Replay writes the same owned slices without calling Python again.
            owner.rows.append(x.clone() if owner.captured else x)

        layer.register_forward_pre_hook(sample)

    def reset(self) -> None:
        self.new_window = True
        if not self.captured:
            self.rows.clear()

    def refresh(self, state: dict[str, Any], damping: float) -> None:
        if not self.rows:
            raise RuntimeError("Input preconditioning requires differentiable forwards")
        step = state.get("input_steps", 0)
        state["input_steps"] = step + 1
        if step >= 20 and step % 10:
            return
        x = torch.cat(self.rows).float()
        moment = (x.T @ x) / len(x)
        if self.reflection is not None:
            index, sign = self.reflection
            twin = moment.index_select(0, index).index_select(1, index)
            moment.lerp_(twin * sign * sign[:, None], 0.5)
        eye = torch.eye(moment.shape[0], device=x.device, dtype=moment.dtype)
        if step == 0:
            state["input_moment"] = eye.clone()
            state["input_factor"] = eye.clone()
        old, factor = state["input_moment"], state["input_factor"]
        keep = step / (step + 1) if step < 20 else 0.98**10
        moment = old.lerp(moment, 1 - keep)
        ridge = moment.diagonal().mean() * damping + 1e-8
        regularized = moment + ridge * eye
        valid = torch.isfinite(regularized).all()
        lower, info = torch.linalg.cholesky_ex(torch.where(valid, regularized, eye))
        valid = valid & (info == 0)
        inverse = torch.linalg.solve_triangular(
            torch.where(valid, lower, eye), eye, upper=False
        )
        valid = valid & torch.isfinite(inverse).all()
        # Keep the previous valid estimate and stable addresses for graph replay.
        old.copy_(torch.where(valid, moment, old))
        factor.copy_(torch.where(valid, inverse, factor))


class HiddenMuon(torch.optim.Optimizer):
    """Muon on interior linear matrices, Adam elsewhere, one checkpoint schema.

    Both optimizers share the outer parameter groups and state. The standard
    learner owns clipping, nonfinite checks, counters and serialization.

    Args:
        networks: Networks whose interior linear layers use Muon.
        adam: Fresh single-group optimizer owning the full parameter set.
        normuon: Include input matrices and use three Polar Express steps with
            output-neuron RMS equalization. Output layers still use Adam.
        precondition: Relative damping of the running input second moment.
            Positive values whiten NorMuon updates of each first layer in
            FP32, independent of the momentum and parameter precision.
        momentum: Momentum for the orthogonalized gradients.
        matrix_weight_decay: Decoupled decay of two-dimensional parameters in
            both groups, using each group's unadjusted learning rate.
        include_input: Set to False to keep the first layer on Adam even
            when using NorMuon.
    """

    # Preserve the fully qualified wire identity used in schema 8 learner state.
    checkpoint_type = "embodichain.extensions.tasks.locomotion.tracking._training.learning.optimizers.HiddenMuon"

    def __init__(
        self,
        networks: Sequence[nn.Module],
        adam: torch.optim.Adam,
        *,
        normuon: bool = False,
        precondition: float = 0.0,
        momentum: float = 0.95,
        matrix_weight_decay: float = 0.0,
        include_input: bool = True,
    ) -> None:
        if not 0 <= momentum < 1 or not 0 <= matrix_weight_decay < float("inf"):
            raise ValueError("Expected momentum in [0, 1) and finite nonnegative decay")
        if not 0 <= precondition < float("inf") or (
            precondition and not (normuon and include_input)
        ):
            raise ValueError(
                "Input preconditioning requires NorMuon and finite nonnegative damping"
            )
        if (
            not isinstance(adam, torch.optim.Adam)
            or len(adam.param_groups) != 1
            or adam.state
        ):
            raise ValueError("Hidden Muon requires one fresh Adam parameter group")
        group = dict(adam.param_groups[0])
        if matrix_weight_decay and group["weight_decay"]:
            raise ValueError("Matrix decay cannot be combined with Adam weight_decay")
        hidden, inputs = [], []
        first = 0 if normuon and include_input else 1
        for net in networks:
            layers = [m for m in net.modules() if isinstance(m, nn.Linear)]
            if precondition and len(layers) >= 2:
                inputs.append(layers[0])
            hidden.extend(m.weight for m in layers[first:-1])
        matrices = set(hidden)
        if (
            not matrices
            or len(matrices) != len(hidden)
            or not matrices.issubset(group["params"])
        ):
            raise ValueError(
                "Muon requires interior matrices in the Adam parameter group"
            )
        muon = torch.optim.Muon(
            hidden,
            lr=group["lr"],
            momentum=momentum,
            weight_decay=0.0,
            adjust_lr_fn="match_rms_adamw",
        )
        if matrix_weight_decay:
            muon.param_groups[0]["matrix_weight_decay"] = matrix_weight_decay
        if normuon:
            muon.param_groups[0].update(
                normuon=True, ns_steps=3, precondition=precondition
            )
        self._inputs = {layer.weight: _InputMoments(layer) for layer in inputs}
        # Muon follows network order, which can differ from Adam's input order.
        params = group["params"]
        group["params"] = [p for p in params if p not in matrices]
        if "param_names" in group:
            names = dict(zip(params, group["param_names"], strict=True))
            muon.param_groups[0]["param_names"] = [names[p] for p in hidden]
            group["param_names"] = [names[p] for p in group["params"]]
        adam = torch.optim.Adam([group])
        super().__init__(muon.param_groups + adam.param_groups, {})
        self._try_graph_step: Callable[[], bool] | None = None
        self._bind(muon, adam)

    def _bind(self, muon: torch.optim.Muon, adam: torch.optim.Adam) -> None:
        self._muon = muon
        self._adam = adam
        self._muon.state = self.state
        # Native Adam migrates legacy numeric step counters to scalar tensors.
        self._adam.__setstate__({"state": self.state})

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        muon, adam = self.param_groups
        self._bind(torch.optim.Muon([muon]), torch.optim.Adam([adam]))

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore FP32 preconditioners without rounding them through model precision."""
        super().load_state_dict(state_dict)
        if not self._inputs:
            return
        # Optimizer.load_state_dict casts floating slots to the parameter dtype.
        # Read the original matrices so even BF16 parameters resume exactly.
        saved = state_dict["param_groups"][0]["params"]
        for parameter, index in zip(self.param_groups[0]["params"], saved, strict=True):
            if parameter not in self._inputs or parameter.dtype == torch.float32:
                continue
            slots = state_dict["state"].get(index, {})
            for key in ("input_moment", "input_factor"):
                if key in slots:
                    self.state[parameter][key] = slots[key].to(
                        device=parameter.device, dtype=torch.float32
                    )

    def tie_inputs(self, layers: Sequence[tuple[nn.Linear, _Map, _Map]]) -> None:
        """Pool second moments over the same signed permutations as the weights."""
        for layer, inputs, _ in layers:
            if layer.weight in self._inputs:
                self._inputs[layer.weight].reflection = inputs

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Discard pending observations, including those from a skipped step."""
        super().zero_grad(set_to_none=set_to_none)
        for moments in self._inputs.values():
            moments.reset()

    def validate_parameter_state(
        self, parameter: nn.Parameter, slots: Mapping[str, Any]
    ) -> None:
        """Verify preconditioning state before loading an optimizer checkpoint."""
        if parameter not in self._inputs:
            return
        n = parameter.shape[1]
        for key in ("input_moment", "input_factor"):
            tensor = slots.get(key)
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != (n, n)
                or not torch.isfinite(tensor).all()
            ):
                raise ValueError(f"Invalid {key} for preconditioned input")
        count = slots.get("input_steps")
        if type(count) is not int or count < 1 or "momentum_buffer" not in slots:
            raise ValueError("Invalid preconditioned Muon step or momentum")

    def _direction(self, p: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
        group = self.param_groups[0]
        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(p)
        buf = state["momentum_buffer"]
        m = group["momentum"]
        buf.lerp_(gradient, 1 - m)
        update = gradient.lerp(buf, m) if group["nesterov"] else buf
        if group.get("normuon"):
            return _normuon(update, state.get("input_factor"))
        from torch.optim._muon import _zeropower_via_newtonschulz

        return _zeropower_via_newtonschulz(
            update, group["ns_coefficients"], group["ns_steps"], group["eps"]
        )

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Apply the two disjoint updates exactly once."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        group = self.param_groups[0]
        for p, moments in self._inputs.items():
            if p.grad is not None:
                moments.refresh(self.state[p], group["precondition"])
            moments.reset()
        if decay := group.get("matrix_weight_decay"):
            for block in self.param_groups:
                matrices = [
                    p for p in block["params"] if p.ndim == 2 and p.grad is not None
                ]
                if matrices:
                    torch._foreach_mul_(matrices, 1 - block["lr"] * decay)
        # Keep the public step wrapper so PyTorch runs TiedActor's gradient
        # and weight projections on eager, warmup, capture and replay steps.
        if (
            closure is None
            and self._try_graph_step is not None
            and self._try_graph_step()
        ):
            return None
        if group.get("normuon"):
            for p in group["params"]:
                if p.grad is not None:
                    lr = group["lr"] * (0.2 * max(p.shape) ** 0.5)
                    p.add_(self._direction(p, p.grad), alpha=-lr)
        else:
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
            isolated_workspace=True,
            clone_outputs=False,
        )

    def _compute(self, grads: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        opt = self.owner
        group, adam = opt.param_groups
        dirs = [opt._direction(p, g) for p, g in zip(group["params"], grads)]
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
