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

"""General learning components shared by supervised models and RL."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from torch import nn

from embodichain.learning.models import EmpiricalNormalizer, MLP, build_mlp_from_cfg


def test_configured_network_supports_supervised_gradients_and_initialization():
    model = build_mlp_from_cfg(
        {
            "type": "mlp",
            "network_cfg": {
                "hidden_sizes": [6],
                "activation": "silu",
                "last_activation": "tanh",
                "use_layernorm": True,
                "orthogonal_init": [1.0, 0.5],
            },
        },
        3,
        2,
    ).double()
    assert isinstance(model, MLP)
    assert any(isinstance(module, nn.LayerNorm) for module in model)
    inputs = torch.tensor(
        [[0.1, -0.2, 0.3], [-0.4, 0.5, 0.6]], dtype=torch.float64, requires_grad=True
    )
    prediction = model(inputs)
    assert prediction.shape == (2, 2)
    assert prediction.abs().max() <= 1
    prediction.square().sum().backward()
    assert torch.isfinite(inputs.grad).all() and inputs.grad.norm() > 0
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    linear = next(module for module in model if isinstance(module, nn.Linear))
    torch.testing.assert_close(
        linear.weight.T @ linear.weight,
        torch.eye(3, dtype=torch.float64),
        atol=1e-6,
        rtol=1e-6,
    )
    with pytest.raises(ValueError, match="Only 'mlp'"):
        build_mlp_from_cfg({"type": "unknown"}, 3, 2)


def test_feature_statistics_roundtrip_and_preserve_input_gradients():
    features = torch.tensor(
        [[1.0, 2.0], [3.0, 6.0], [5.0, 4.0], [7.0, 8.0]], dtype=torch.float64
    )
    normalizer = EmpiricalNormalizer(2).double()
    normalizer.update(features[:2])
    assert int(normalizer.count) == 2
    normalizer.update(features[2:])
    assert int(normalizer.count) == len(features)
    torch.testing.assert_close(normalizer.mean, features.mean(0, keepdim=True))
    torch.testing.assert_close(
        normalizer.variance, features.var(0, unbiased=False, keepdim=True)
    )
    restored = EmpiricalNormalizer(2).double().eval()
    restored.load_state_dict(deepcopy(normalizer.state_dict()))
    assert int(restored.count) == len(features)
    before = deepcopy(restored.state_dict())
    restored.update(features * 10)
    for name, value in before.items():
        torch.testing.assert_close(restored.state_dict()[name], value)
    inputs = features.clone().requires_grad_()
    result = restored(inputs)
    torch.testing.assert_close(result, normalizer(features))
    gradient = torch.autograd.grad(result.sum(), inputs)[0]
    torch.testing.assert_close(
        gradient,
        (1 / (restored.standard_deviation + restored.epsilon)).expand_as(features),
    )


def test_mlp_depth_agnostic_orthogonal_init_and_opt_out():
    # orthogonal_init: true works across arbitrary hidden depths (sqrt(2) hidden, 0.01 output, 0 bias).
    for hidden_sizes in ([16], [16, 8], [32, 16, 8]):
        model = build_mlp_from_cfg(
            {
                "type": "mlp",
                "network_cfg": {
                    "hidden_sizes": hidden_sizes,
                    "activation": "elu",
                    "orthogonal_init": True,
                },
            },
            4,
            3,
        ).double()
        linears = [m for m in model if isinstance(m, nn.Linear)]
        assert len(linears) == len(hidden_sizes) + 1
        for layer in linears:
            torch.testing.assert_close(layer.bias, torch.zeros_like(layer.bias))
        # Output layer rows have norm ~ 0.01 (for out_dim <= in_dim).
        out_w = linears[-1].weight
        torch.testing.assert_close(
            out_w @ out_w.T,
            (0.01**2) * torch.eye(3, dtype=torch.float64),
            atol=1e-6,
            rtol=1e-6,
        )
        # Hidden layers have gain sqrt(2) -> W^T W = 2 I when out >= in.
        first_w = linears[0].weight
        torch.testing.assert_close(
            first_w.T @ first_w,
            2.0 * torch.eye(4, dtype=torch.float64),
            atol=1e-6,
            rtol=1e-6,
        )

    # Mapping spec supports custom hidden_gain / output_gain.
    custom = build_mlp_from_cfg(
        {
            "type": "mlp",
            "network_cfg": {
                "hidden_sizes": [8, 8],
                "orthogonal_init": {"hidden_gain": 1.0, "output_gain": 0.05},
            },
        },
        4,
        2,
    ).double()
    custom_linears = [m for m in custom if isinstance(m, nn.Linear)]
    torch.testing.assert_close(
        custom_linears[0].weight.T @ custom_linears[0].weight,
        torch.eye(4, dtype=torch.float64),
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        custom_linears[-1].weight @ custom_linears[-1].weight.T,
        (0.05**2) * torch.eye(2, dtype=torch.float64),
        atol=1e-6,
        rtol=1e-6,
    )

    # Explicit False keeps default PyTorch init (non-zero biases).
    torch.manual_seed(0)
    opt_out = build_mlp_from_cfg(
        {
            "type": "mlp",
            "network_cfg": {"hidden_sizes": [16], "orthogonal_init": False},
        },
        4,
        3,
    )
    opt_linears = [m for m in opt_out if isinstance(m, nn.Linear)]
    assert float(opt_linears[-1].bias.detach().abs().max()) > 0.0

    # Invalid length or unknown keys raise clear ValueError.
    with pytest.raises(ValueError, match="expects 3 gains"):
        build_mlp_from_cfg(
            {
                "type": "mlp",
                "network_cfg": {
                    "hidden_sizes": [8, 8],
                    "orthogonal_init": [1.0, 0.01],
                },
            },
            4,
            2,
        )
    with pytest.raises(ValueError, match="Unknown orthogonal_init keys"):
        build_mlp_from_cfg(
            {
                "type": "mlp",
                "network_cfg": {
                    "hidden_sizes": [8],
                    "orthogonal_init": {"bad_key": 1.0},
                },
            },
            4,
            2,
        )
