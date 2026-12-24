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

"""Sagittal data augmentation and optional actor equivariance."""

from __future__ import annotations
from typing import Any
import torch
from torch import nn

from ..._task import history_fields, preview_fields

__all__: list[str] = []


class Mirror:
    """Signed permutation for canonical states, setpoints and physical context."""

    def __init__(
        self, mapping: tuple[list[int], list[float]], device: torch.device
    ) -> None:
        self.index = torch.tensor(mapping[0], device=device)
        self.sign = torch.tensor(mapping[1], device=device)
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


Map = tuple[torch.Tensor, torch.Tensor]


def _join(*maps: Map) -> Map:
    indices, signs = [], []
    offset = 0
    for index, sign in maps:
        indices.append(index + offset)
        signs.append(sign)
        offset += sign.numel()
    return torch.cat(indices), torch.cat(signs)


class TiedActor:
    """Project gradients onto W = P_out W P_in and keep the moments symmetric."""

    def __init__(self, actor: nn.Module, mirror: Mirror, task: Any) -> None:
        weight = task.reference_weight
        if not torch.equal(weight, weight.index_select(-1, mirror.index)):
            raise ValueError(
                "Tied actor requires matching control modes for mirrored joints"
            )

        def diagonal(sign: torch.Tensor) -> Map:
            return torch.arange(sign.numel(), device=sign.device), sign

        def halves(n: int) -> Map:
            if n % 2:
                raise ValueError("Tied policy widths must be even")
            ix, sign = diagonal(mirror.sign.new_ones(n))
            return ix.roll(n // 2), sign

        v = mirror.vector
        vector, angular = diagonal(v), diagonal(-v)
        rotation = diagonal(torch.cat((v, -v)))
        joint = mirror.index, mirror.sign
        obs = _join(
            *history_fields(
                position=joint,
                velocity=joint,
                gyro=angular,
                gravity=vector,
                action=joint,
                orientation=rotation if task.reference_orientation_history else None,
                xy=diagonal(v[:2]) if task.xy_feedback else None,
            )
        )
        preview = _join(
            *preview_fields(
                vector,
                orientation=rotation,
                position=joint,
                velocity=joint,
                linear=vector,
                angular=angular,
            )
        )
        self.history = _join(*([obs] * task.cfg.history_steps))
        self.goal = _join(*([preview] * len(task.cfg.future_offsets)))
        latent = halves(actor.cfg.latent_dim)
        self.layers = []
        for model, first, last in (
            (actor.encoder, self.goal, latent),
            (actor.decoder, _join(latent, self.history), joint),
        ):
            linear = [m for m in model.modules() if isinstance(m, nn.Linear)]
            for i, layer in enumerate(linear):
                out = last if i == len(linear) - 1 else halves(layer.out_features)
                self.layers.append((layer, first, out))
                first = out
        self.project()

    @torch.no_grad()
    def project(self, *, gradients: bool = False) -> None:
        """Tie the two hidden halves without a second actor forward pass."""
        for layer, (i, s), (j, t) in self.layers:
            weight = layer.weight.grad if gradients else layer.weight
            bias = layer.bias.grad if gradients else layer.bias
            if weight is not None:
                twin = weight.index_select(0, j).index_select(1, i)
                weight.lerp_(twin.mul_(s).mul_(t[:, None]), 0.5)
            if bias is not None:
                bias.lerp_(bias.index_select(0, j) * t, 0.5)

    @torch.no_grad()
    def normalize(self, actor: nn.Module) -> None:
        """Pool reflected observations using the parallel variance formula."""
        for stats, (idx, sign) in (
            (actor.obs_norm, self.history),
            (actor.goal_norm, self.goal),
        ):
            twin = stats.mean.index_select(1, idx) * sign
            delta = (stats.mean - twin) * 0.5
            stats.mean.lerp_(twin, 0.5)
            stats.variance.lerp_(stats.variance.index_select(1, idx), 0.5).addcmul_(
                delta, delta
            )
            stats.standard_deviation.copy_(stats.variance.sqrt())
