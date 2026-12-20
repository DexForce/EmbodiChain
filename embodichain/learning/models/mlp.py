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

"""Trainable MLP shared by supervised learning and RL policy builders."""

from __future__ import annotations

from functools import reduce
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

__all__ = ["MLP", "ImageMLP", "build_mlp_from_cfg"]

ActivationName = str | None


def _resolve_activation(name: ActivationName) -> nn.Module:
    if name is None:
        return nn.Identity()
    name_l = str(name).lower()
    if name_l in ("relu",):
        return nn.ReLU()
    if name_l in ("elu",):
        return nn.ELU()
    if name_l in ("tanh",):
        return nn.Tanh()
    if name_l in ("gelu",):
        return nn.GELU()
    if name_l in ("silu", "swish"):
        return nn.SiLU()
    # fallback
    return nn.ReLU()


class MLP(nn.Sequential):
    """General MLP supporting custom last activation, orthogonal init, and output reshape.

    Args:
        input_dim: input dimension
        output_dim: output dimension (int or shape tuple/list)
        hidden_dims: hidden layer sizes, e.g. [256, 256]
        activation: hidden layer activation name (relu/elu/tanh/gelu/silu)
        last_activation: last-layer activation name or None for linear
        use_layernorm: whether to add LayerNorm after each hidden linear layer
        dropout_p: dropout probability for hidden layers (0 disables)
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int | Sequence[int],
        hidden_dims: Sequence[int],
        activation: ActivationName = "elu",
        last_activation: ActivationName = None,
        use_layernorm: bool = False,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()

        act = lambda: _resolve_activation(activation)
        last_act = (
            _resolve_activation(last_activation)
            if last_activation is not None
            else None
        )

        layers: list[nn.Module] = []
        dims = [input_dim] + list(hidden_dims)

        for in_d, out_d in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_d, out_d))
            if use_layernorm:
                layers.append(nn.LayerNorm(out_d))
            layers.append(act())
            if dropout_p and dropout_p > 0.0:
                layers.append(nn.Dropout(p=dropout_p))

        # Output layer
        if isinstance(output_dim, int):
            layers.append(nn.Linear(dims[-1], output_dim))
        else:
            total_out = int(reduce(lambda a, b: a * b, output_dim))
            layers.append(nn.Linear(dims[-1], total_out))
            layers.append(nn.Unflatten(dim=-1, unflattened_size=tuple(output_dim)))

        if last_act is not None:
            layers.append(last_act)

        for idx, layer in enumerate(layers):
            self.add_module(str(idx), layer)

    def init_orthogonal(self, scales: float | Sequence[float] = 1.0) -> None:
        """Orthogonal-initialize linear layers and zero the bias.

        scales: single gain value or a sequence with length equal to the
        number of linear layers.
        """

        def get_scale(i: int) -> float:
            if isinstance(scales, (list, tuple)):
                return float(scales[i])
            return float(scales)

        lin_idx = 0
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=get_scale(lin_idx))
                nn.init.zeros_(m.bias)
                lin_idx += 1


class _InputSlice(nn.Module):
    """Feed a contiguous slice of a flat input to a module."""

    def __init__(self, start: int, stop: int, module: nn.Module) -> None:
        super().__init__()
        self.start, self.stop, self.module = start, stop, module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x[..., self.start : self.stop])


class ImageMLP(nn.Module):
    """Encode an image stored inside a flat input with convolutions and an MLP head.

    Args:
        image_shape: Channel-first image shape.
        image_offset: Index of the first image element in the flat input.
        output_dim: Output dimension.
        hidden_dims: Hidden layer sizes of the head.
        activation: Hidden activation of the head.
        last_activation: Output activation name or None for linear.
    """

    def __init__(
        self,
        image_shape: Sequence[int],
        image_offset: int,
        output_dim: int,
        hidden_dims: Sequence[int],
        activation: ActivationName = "elu",
        last_activation: ActivationName = None,
    ) -> None:
        super().__init__()
        self.image_shape = tuple(int(v) for v in image_shape)
        self.image_offset = int(image_offset)
        self.image_size = int(reduce(lambda a, b: a * b, self.image_shape))
        self.encoder = nn.Sequential(
            nn.Conv2d(self.image_shape[0], 32, 8, 4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            features = self.encoder(torch.zeros(1, *self.image_shape)).shape[1]
        self.head = MLP(features, output_dim, hidden_dims, activation, last_activation)
        # Orthogonal weights keep pixel differences visible through the stack, and
        # a small output layer starts the head near zero.
        layers = [m for m in self.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
        for layer in layers:
            nn.init.orthogonal_(layer.weight, gain=2**0.5)
            nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(layers[-1].weight, gain=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        image = x[..., self.image_offset : self.image_offset + self.image_size]
        out = self.head(self.encoder(image.reshape(-1, *self.image_shape)))
        return out.reshape(*x.shape[:-1], -1)


def build_mlp_from_cfg(
    module_cfg: Mapping[str, Any], in_dim: int, out_dim: int
) -> nn.Module:
    """Construct an MLP from a model configuration.

    Args:
        module_cfg: Mapping with ``type="mlp"`` or ``type="image_mlp"`` and
            ``network_cfg`` containing ``hidden_sizes`` plus optional activation,
            normalization, dropout and orthogonal-initialization settings. An
            ``mlp`` may set ``input_slice``; an ``image_mlp`` needs ``image_shape``
            and may set ``image_offset``.
        in_dim: Number of input features.
        out_dim: Number of output features.

    Returns:
        Configured network module.
    """
    kind = module_cfg.get("type", "").lower()
    if kind not in ("mlp", "image_mlp"):
        raise ValueError("Only 'mlp' and 'image_mlp' types are supported.")
    network_cfg = module_cfg["network_cfg"]
    if kind == "image_mlp":
        return ImageMLP(
            network_cfg["image_shape"],
            network_cfg.get("image_offset", 0),
            out_dim,
            network_cfg["hidden_sizes"],
            network_cfg.get("activation", "elu"),
            last_activation=network_cfg.get("last_activation"),
        )

    # An optional ``input_slice`` selects the features this network reads.
    start, stop = network_cfg.get("input_slice", (0, in_dim))
    model = MLP(
        stop - start,
        out_dim,
        network_cfg["hidden_sizes"],
        network_cfg.get("activation", "elu"),
        last_activation=network_cfg.get("last_activation"),
        use_layernorm=bool(network_cfg.get("use_layernorm", False)),
        dropout_p=float(network_cfg.get("dropout_p", 0.0)),
    )
    if "orthogonal_init" in network_cfg:
        model.init_orthogonal(network_cfg["orthogonal_init"])
    if "input_slice" in network_cfg:
        return _InputSlice(int(start), int(stop), model)
    return model
