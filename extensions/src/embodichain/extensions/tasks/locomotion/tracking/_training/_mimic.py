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

"""G1 and H1 sagittal augmentation and native Torch optimization for tracking."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any
import torch
from torch import nn

__all__: list[str] = []


class Mirror:
    """Signed permutation for canonical states, setpoints and physical context."""

    def __init__(self, names: Sequence[str], device: torch.device) -> None:
        # G1 uses long side names and roll/yaw, H1 uses l/r and axis suffixes.
        sides = {"left": "right", "right": "left", "l": "r", "r": "l"}
        partners = []
        for name in names:
            side, sep, rest = name.partition("_")
            partners.append(sides.get(side, side) + sep + rest)
        self.index = torch.tensor([names.index(n) for n in partners], device=device)
        self.sign = torch.tensor(
            [
                (
                    -1.0
                    if n.endswith(("_roll_joint", "_yaw_joint", "_x_joint", "_z_joint"))
                    else 1.0
                )
                for n in names
            ],
            device=device,
        )
        self.vector = self.sign.new_tensor([1, -1, 1])
        rotation = (self.vector[:, None] * self.vector[None, :]).flatten()
        self.root = torch.cat((self.vector, rotation, self.vector, -self.vector))

    def joints(self, values: torch.Tensor) -> torch.Tensor:
        return values.index_select(-1, self.index) * self.sign

    def augment(self, windows: dict[str, torch.Tensor], count: int) -> None:
        """Reflect the same owned rows for every time step and target."""
        if not count:
            return
        for key in ("state", "next_state"):
            s = windows[key][:count]
            s[..., :18].mul_(self.root)
            joints = s[..., 18:].unflatten(-1, (2, self.index.numel()))
            joints.copy_(self.joints(joints))
        actions = windows["action"][:count]
        actions.copy_(self.joints(actions))
        context = windows["context"][:count]
        if context.shape[-1] == 0:
            return
        context[..., 1:-3].copy_(self.joints(context[..., 1:-3]))
        context[..., -3:].mul_(self.vector)


class HiddenMuon(torch.optim.Optimizer):
    """Muon on interior linear matrices, Adam elsewhere, one checkpoint schema.

    Both optimizers share the outer parameter groups and state. The standard
    learner owns clipping, nonfinite checks, counters and serialization.
    """

    def __init__(
        self, networks: Sequence[nn.Module], lr: float, betas: tuple[float, float]
    ) -> None:
        hidden = []
        for net in networks:
            hidden.extend(
                [m.weight for m in net.modules() if isinstance(m, nn.Linear)][1:-1]
            )
        matrices = set(hidden)
        other = [p for net in networks for p in net.parameters() if p not in matrices]
        if not matrices:
            raise ValueError("Muon requires at least one interior matrix")
        muon = torch.optim.Muon(
            hidden, lr=lr, weight_decay=0.0, adjust_lr_fn="match_rms_adamw"
        )
        adam = torch.optim.Adam(other, lr=lr, betas=betas, fused=other[0].is_cuda)
        super().__init__(muon.param_groups + adam.param_groups, {})
        self._try_graph_step: Callable[[], bool] | None = None
        self._bind()

    def _bind(self) -> None:
        muon, adam = self.param_groups
        self._muon = torch.optim.Muon([muon])
        self._adam = torch.optim.Adam([adam])
        self._muon.state = self._adam.state = self.state

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self._bind()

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
