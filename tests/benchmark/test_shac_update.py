# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Verify the local action model, bound and capture order on CPU."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from embodichain.learning.models.mlp import MLP
from scripts.benchmark.rl.shac.action_metric import ActionMetric, conjugate_gradient
from scripts.benchmark.rl.shac.step import action_limit, natural_step
from scripts.benchmark.rl.shac.strategy import NaturalSHACStrategy


@pytest.mark.parametrize("output", [None, "tanh"])
def test_action_metric_matches_explicit_jacobian(output: str | None) -> None:
    """Check both matrix products and the solve against a small dense system."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        net = MLP(3, 2, [4], activation="elu", last_activation=output).double()
        x = torch.randn(13, 3, dtype=torch.float64)
        params = dict(net.named_parameters())
        jac = torch.func.jacrev(lambda p: torch.func.functional_call(net, p, x))(params)
        matrix = torch.cat([entry.reshape(26, -1) for entry in jac.values()], dim=1)
        v = torch.randn(matrix.shape[1], dtype=x.dtype)
        g = torch.randn(13, 2, dtype=x.dtype)
    metric = ActionMetric(net, x)
    torch.testing.assert_close(metric.jvp(v).flatten(), matrix @ v)
    torch.testing.assert_close(metric.vjp(g), matrix.T @ g.flatten())
    system = matrix.T @ matrix / len(x) + 0.2 * torch.eye(len(v), dtype=x.dtype)
    direction, residual = conjugate_gradient(metric, v, 0.2, 40)
    torch.testing.assert_close(direction, torch.linalg.solve(system, v))
    assert residual < 1e-7
    zero, _ = conjugate_gradient(metric, v * 0, 0.02, 16)
    assert torch.count_nonzero(zero) == 0
    with pytest.raises(TypeError):
        ActionMetric(nn.Sequential(net[0], nn.ReLU(), net[2]), x)


@pytest.mark.parametrize("multiple", [0.0, 3.0])
def test_measured_action_bound_and_clip_ties(multiple: float) -> None:
    """The measured displacement must obey the bound after nonlinearity."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        actor = nn.Sequential(nn.Linear(4, 8), nn.ELU(), nn.Linear(8, 2))
        x = torch.randn(57, 4)
        adjoints = torch.randn(57, 2) / len(x)
    reference = copy.deepcopy(actor)
    bounds = (torch.tensor(-1.0), torch.tensor(1.0))
    raw = actor(x)
    raw = raw + (torch.linspace(-1.2, 1.2, len(x)).unsqueeze(1) - raw.detach())
    # Include exact ties at both bounds in addition to saturated samples.
    with torch.no_grad():
        raw[:2] = torch.tensor([[-1.0, 1.0], [1.0, -1.0]])
    bounded = torch.maximum(torch.minimum(raw, bounds[1]), bounds[0])
    grads = torch.autograd.grad((bounded * adjoints).sum(), actor.parameters())
    gradient = torch.cat([g.flatten() for g in grads])
    with torch.no_grad():
        actor[-1].bias.add_(0.5)
    measures = natural_step(
        actor,
        reference,
        x,
        gradient,
        adjoints,
        raw.detach(),
        bounds,
        update=7,
        limit=0.02,
        relative_clip=multiple,
    )
    actual = (actor(x) - reference(x)).detach().square().mean().sqrt().item()
    assert measures["shac_actual_rms"] == pytest.approx(actual)
    assert 0 < actual <= 0.0200001
    with pytest.raises(FloatingPointError):
        natural_step(
            actor,
            reference,
            x,
            -gradient,
            adjoints,
            raw.detach(),
            bounds,
            update=7,
            limit=0.02,
        )


def test_action_schedule_uses_full_budget() -> None:
    """The fixed-length prefix must use the original rollout schedule."""
    assert action_limit(1, 630, 0.02, 20) == pytest.approx(0.001)
    assert action_limit(20, 630, 0.02, 20) == pytest.approx(0.02)
    assert action_limit(630, 630, 0.04, 20) == pytest.approx(0.006)
    assert action_limit(300, 630, 0.04, 20) > action_limit(300, 300, 0.04, 20)


def test_captured_action_gradients_include_the_native_clip() -> None:
    """Preserve the existing backward hook and replace stale capture buffers."""
    graph = NaturalSHACStrategy(total_updates=630)._cuda_graph_runner
    graph.inputs = torch.empty(1, 2, 3)
    graph.samples = torch.empty(1, 2, 2)
    graph.adjoints = torch.ones_like(graph.samples)
    x = torch.arange(6).reshape(2, 3).float()
    raw = torch.tensor([[-2.0, 0.1], [0.25, 3.0]], requires_grad=True)
    bounded = raw.clamp(-1, 1)
    bounded.register_hook(lambda g: g.clamp(-0.2, 0.2))
    graph._observe_action(0, x, raw, bounded)
    (bounded * 2.0).sum().backward()
    torch.testing.assert_close(graph.adjoints[0], torch.full_like(raw, 0.2))
    torch.testing.assert_close(raw.grad, torch.tensor([[0.0, 0.2], [0.2, 0.0]]))
    torch.testing.assert_close(graph.samples[0], raw)
    torch.testing.assert_close(graph.inputs[0], x)
    graph._observe_action(0, x, raw.detach(), bounded.detach())
    assert graph.adjoints.count_nonzero().item() == 0
