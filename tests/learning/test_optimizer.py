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

"""Tests for shared optimizer and LR-scheduler builders."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from embodichain.learning.rl.utils import (
    LRSchedulerCfg,
    OptimizerCfg,
    build_lr_scheduler,
    build_optimizer,
    scheduler_needs_horizon,
)


def test_build_optimizer_adamw_kwargs() -> None:
    model = nn.Linear(2, 1)
    optimizer = build_optimizer(
        model.parameters(),
        OptimizerCfg(
            name="adamw",
            learning_rate=1e-3,
            kwargs={"weight_decay": 0.01},
        ),
    )

    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.defaults["lr"] == pytest.approx(1e-3)
    assert optimizer.defaults["weight_decay"] == pytest.approx(0.01)


def test_build_optimizer_rejects_lr_in_kwargs() -> None:
    model = nn.Linear(2, 1)
    with pytest.raises(ValueError, match="OptimizerCfg.learning_rate"):
        build_optimizer(
            model.parameters(),
            OptimizerCfg(kwargs={"lr": 1e-2}),
        )


def test_build_optimizer_accepts_mapping_cfg() -> None:
    model = nn.Linear(2, 1)
    optimizer = build_optimizer(
        model.parameters(),
        {"name": "sgd", "learning_rate": 0.05, "kwargs": {"momentum": 0.9}},
    )
    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.defaults["momentum"] == pytest.approx(0.9)


def test_linear_and_cosine_need_horizon_until_bound() -> None:
    assert scheduler_needs_horizon(LRSchedulerCfg(name="linear"))
    assert scheduler_needs_horizon(LRSchedulerCfg(name="cosine"))
    assert not scheduler_needs_horizon(
        LRSchedulerCfg(name="linear", kwargs={"total_iters": 10})
    )
    assert not scheduler_needs_horizon(LRSchedulerCfg(name=None))


def test_build_lr_scheduler_linear_decays() -> None:
    model = nn.Linear(2, 1)
    optimizer = build_optimizer(
        model.parameters(),
        OptimizerCfg(learning_rate=1.0),
    )
    scheduler = build_lr_scheduler(
        optimizer,
        LRSchedulerCfg(
            name="linear",
            kwargs={"total_iters": 4, "start_factor": 1.0, "end_factor": 0.0},
        ),
    )
    assert scheduler is not None
    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        loss = model(torch.ones(1, 2)).sum()
        loss.backward()
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    assert rates[0] == pytest.approx(1.0)
    assert rates[-1] == pytest.approx(0.0)
    assert rates[1] < rates[0]


def test_build_lr_scheduler_cosine_requires_t_max() -> None:
    model = nn.Linear(2, 1)
    optimizer = build_optimizer(model.parameters(), OptimizerCfg())
    with pytest.raises(ValueError, match="T_max"):
        build_lr_scheduler(optimizer, LRSchedulerCfg(name="cosine"))


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="Requires Muon")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_normuon_whitens_only_live_inputs_and_restores_the_refresh_schedule(
    dtype: torch.dtype,
) -> None:
    from copy import deepcopy
    from embodichain.learning.optim import (
        HiddenMuon,
        bind_parameters,
        build_ema,
        validate_parameter_groups,
    )

    def setup():
        model = nn.Sequential(
            nn.Linear(3, 6), nn.SiLU(), nn.Linear(6, 4), nn.Linear(4, 2)
        ).to(dtype)
        optimizer = HiddenMuon(
            [model],
            torch.optim.Adam(model.parameters(), lr=0.02),
            normuon=True,
            precondition=0.2,
        )
        bind_parameters(model, optimizer)
        return model, optimizer

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(24)
        model, optimizer = setup()
    ema = build_ema(model, decay=0.8, use_buffers=True)
    inputs = torch.randn(8, 3, generator=torch.Generator().manual_seed(32)).to(dtype)
    weight = model[0].weight
    before = weight.detach().clone()
    optimizer.zero_grad()
    ema(10 * inputs)
    with torch.no_grad():
        model(-100 * inputs)
    model(inputs).square().mean().backward()
    optimizer.step()

    state = optimizer.state[weight]
    sample = inputs[::4].float()
    gram = sample.T @ sample / 2
    torch.testing.assert_close(state["input_moment"], gram)
    inverse = state["input_factor"]
    expected = gram + (0.2 * gram.diagonal().mean() + 1e-8) * torch.eye(3)
    torch.testing.assert_close(inverse.T @ inverse, torch.linalg.inv(expected))
    lengths = (weight.detach() - before).norm(dim=1)
    assert lengths.min() > 0
    if dtype == torch.float32:
        torch.testing.assert_close(lengths, lengths.mean().expand_as(lengths))
    assert "momentum_buffer" in optimizer.state[model[2].weight]
    assert "exp_avg" in optimizer.state[model[-1].weight]
    assert "exp_avg" in optimizer.state[model[0].bias]

    def advance(net, opt):
        opt.zero_grad()
        net(2 * inputs).sum().backward()
        opt.step()

    for _ in range(20):
        advance(model, optimizer)
    expected = state["input_moment"].clone()
    other, resumed = setup()
    other.load_state_dict(model.state_dict())
    saved = deepcopy(optimizer.state_dict())
    bad = deepcopy(saved)
    first = bad["param_groups"][0]["params"][0]
    bad["state"][first]["input_factor"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="input_factor"):
        validate_parameter_groups(resumed, bad)
    validate_parameter_groups(resumed, saved)
    resumed.load_state_dict(saved)
    for key in ("input_moment", "input_factor"):
        torch.testing.assert_close(
            resumed.state[other[0].weight][key], state[key], atol=0, rtol=0
        )
    for _ in range(9):
        advance(model, optimizer)
        advance(other, resumed)
    torch.testing.assert_close(state["input_moment"], expected)
    advance(model, optimizer)
    advance(other, resumed)
    assert not torch.equal(state["input_moment"], expected)
    torch.testing.assert_close(model.state_dict(), other.state_dict())
    torch.testing.assert_close(
        optimizer.state_dict()["state"], resumed.state_dict()["state"]
    )
    assert (
        optimizer.state_dict()["param_groups"] == resumed.state_dict()["param_groups"]
    )


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="Requires Muon")
def test_normuon_mirrors_second_moments_and_discards_failed_samples() -> None:
    from embodichain.learning.optim import HiddenMuon

    net = nn.Sequential(nn.Linear(2, 4), nn.Linear(4, 1))
    opt = HiddenMuon(
        [net], torch.optim.Adam(net.parameters()), normuon=True, precondition=0.2
    )
    pair = torch.tensor([1, 0]), torch.tensor([-1.0, -1.0])
    opt.tie_inputs([(net[0], pair, (torch.arange(4), torch.ones(4)))])
    net(torch.tensor([[2.0, 3.0]])).sum().backward()
    opt.step()
    state = opt.state[net[0].weight]
    torch.testing.assert_close(
        state["input_moment"], torch.tensor([[6.5, 6.0], [6.0, 6.5]])
    )
    old = state["input_factor"].clone()
    opt.zero_grad()
    net(torch.full((1, 2), float("nan")))
    # Simulate finite post-filter gradients with a rejected covariance sample.
    for p in net.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    torch.testing.assert_close(state["input_factor"], old)
    assert all(torch.isfinite(p).all() for p in net.parameters())


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="Requires Muon")
def test_normuon_matrix_decay_and_momentum_use_distinct_group_rates() -> None:
    from embodichain.learning.optim import HiddenMuon

    net = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 4), nn.Linear(4, 1))
    opt = HiddenMuon(
        [net],
        torch.optim.Adam(net.parameters(), lr=0.02),
        normuon=True,
        include_input=False,
        momentum=0.88,
        matrix_weight_decay=0.1,
    )
    opt.param_groups[0]["lr"] = 0.05
    original = {p: p.detach().clone() for p in net.parameters()}
    for p in net.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    for p, old in original.items():
        rate = 0.05 if p is net[1].weight else 0.02
        torch.testing.assert_close(p, old * (1 - 0.1 * rate) if p.ndim == 2 else old)
    assert "exp_avg" in opt.state[net[0].weight]
    net[1].weight.grad.fill_(2.0)
    opt.step()
    torch.testing.assert_close(
        opt.state[net[1].weight]["momentum_buffer"], torch.full((4, 4), 0.24)
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(torch.optim, "Muon"),
    reason="Requires CUDA and Muon",
)
def test_normuon_replays_new_policy_inputs_and_factor_after_restore() -> None:
    """Both forward sampling and the optimizer use graphs with separate lifetimes."""
    from copy import deepcopy
    from embodichain.learning.optim import HiddenMuon, enable_muon_graph
    from embodichain.utils.cuda_graph import CUDAGraphCallable

    net = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 4)).cuda()
    reference = deepcopy(net)

    def make(model):
        return HiddenMuon(
            [model],
            torch.optim.Adam(model.parameters(), fused=True),
            normuon=True,
            precondition=0.2,
            momentum=0.88,
            matrix_weight_decay=0.01,
        )

    opt, eager = make(net), make(reference)
    enable_muon_graph(opt)
    graph = CUDAGraphCallable(
        lambda x: torch.autograd.grad(net(x).square().mean(), tuple(net.parameters())),
        use_capture_guards=False,
        isolated_workspace=True,
    )
    for i in range(10):
        if i == 5:
            opt.load_state_dict(deepcopy(opt.state_dict()))
        opt.zero_grad()
        eager.zero_grad()
        x = torch.randn(24, 8, device="cuda")
        for parameter, grad in zip(net.parameters(), graph(x), strict=True):
            parameter.grad = grad
        reference(x).square().mean().backward()
        opt.step()
        eager.step()
        torch.testing.assert_close(
            opt.state[net[0].weight]["input_moment"],
            eager.state[reference[0].weight]["input_moment"],
        )
        torch.testing.assert_close(net.state_dict(), reference.state_dict())
    assert graph.is_captured and opt.graph_status == "cuda_graph"
