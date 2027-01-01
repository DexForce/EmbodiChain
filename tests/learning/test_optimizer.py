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

from copy import deepcopy

import pytest
import torch
import torch.nn as nn
from tensordict import TensorDict

from embodichain.learning.models import MLP
from embodichain.learning.optim import (
    HiddenMuon,
    LRSchedulerCfg as OptimLRSchedulerCfg,
    OptimizerCfg as OptimOptimizerCfg,
    build_lr_scheduler as optim_build_lr_scheduler,
    build_optimizer as optim_build_optimizer,
    get_registered_optimizer_names,
    validate_parameter_groups,
)
from embodichain.learning.rl.algo import (
    APG,
    APGActorCritic,
    APGActorCriticCfg,
    APGCfg,
    GRPO,
    GRPOCfg,
    PPO,
    PPOCfg,
)
from embodichain.learning.rl.policies import (
    ActorCritic,
    ActorOnly,
    TemporalActor,
    TemporalActorCfg,
)
from embodichain.learning.rl.utils import (
    LRSchedulerCfg,
    OptimizerCfg,
    build_lr_scheduler,
    build_optimizer,
    scheduler_needs_horizon,
)
from embodichain.learning.sl import LossResult, SupervisedLearner


def _has_torch_muon() -> bool:
    return hasattr(torch.optim, "Muon")


def test_optim_and_rl_utils_reexports_match() -> None:
    from embodichain.learning.rl.utils import optimizer as rl_utils_optimizer

    assert OptimizerCfg is OptimOptimizerCfg
    assert LRSchedulerCfg is OptimLRSchedulerCfg
    assert rl_utils_optimizer.OptimizerCfg is OptimOptimizerCfg
    assert rl_utils_optimizer.LRSchedulerCfg is OptimLRSchedulerCfg
    assert build_optimizer is optim_build_optimizer
    assert build_lr_scheduler is optim_build_lr_scheduler
    assert "muon" in get_registered_optimizer_names()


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


@pytest.mark.skipif(not _has_torch_muon(), reason="Requires PyTorch >= 2.10 Muon")
@pytest.mark.parametrize("base_optimizer", ["adam", "adamw"])
def test_build_optimizer_muon_matches_native_reference(
    base_optimizer: str,
) -> None:
    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2)
    )
    reference = deepcopy(net)
    muon_lr = 2e-3
    adam_lr = 5e-4
    base_cls = torch.optim.AdamW if base_optimizer == "adamw" else torch.optim.Adam
    ref_muon = torch.optim.Muon(
        [reference[2].weight],
        lr=muon_lr,
        weight_decay=0.01,
        momentum=0.9,
        nesterov=False,
        ns_coefficients=(3.4445, -4.775, 2.0315),
        eps=1e-6,
        ns_steps=3,
        adjust_lr_fn="original",
    )
    ref_base = base_cls(
        [p for p in reference.parameters() if p is not reference[2].weight],
        lr=adam_lr,
        betas=(0.9, 0.95),
        weight_decay=0.02,
    )
    cfg = OptimizerCfg(
        name="muon",
        learning_rate=muon_lr,
        kwargs={
            "base_optimizer": base_optimizer,
            "adam_lr": adam_lr,
            "betas": (0.9, 0.95),
            "weight_decay": 0.02,
            "muon_weight_decay": 0.01,
            "momentum": 0.9,
            "nesterov": False,
            "ns_coefficients": [3.4445, -4.775, 2.0315],
            "muon_eps": 1e-6,
            "ns_steps": 3,
            "adjust_lr_fn": "original",
        },
    )
    opt = build_optimizer(net.parameters(), cfg, modules=net)
    assert isinstance(opt, HiddenMuon)
    assert type(opt._adam) is base_cls
    assert [id(p) for p in opt.param_groups[0]["params"]] == [id(net[2].weight)]
    assert opt.param_groups[0]["lr"] == pytest.approx(muon_lr)
    assert opt.param_groups[1]["lr"] == pytest.approx(adam_lr)

    for _ in range(2):
        x = torch.randn(3, 4)
        for model in (net, reference):
            model.zero_grad()
            model(x).square().sum().backward()
        ref_muon.step()
        ref_base.step()
        opt.step()
        for p, q in zip(net.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p, q)
        saved = deepcopy(opt.state_dict())
        opt = build_optimizer(net.parameters(), cfg, modules=net)
        validate_parameter_groups(opt, saved)
        opt.load_state_dict(saved)
        assert type(opt._adam) is base_cls


@pytest.mark.skipif(not _has_torch_muon(), reason="Requires PyTorch >= 2.10 Muon")
def test_muon_scheduler_scales_both_groups_and_rejects_base_mismatch() -> None:
    net = nn.Sequential(nn.Linear(4, 6), nn.Linear(6, 6), nn.Linear(6, 2))
    muon_lr = 1e-3
    adam_lr = 2.5e-4
    opt = build_optimizer(
        net.parameters(),
        OptimizerCfg(
            name="muon",
            learning_rate=muon_lr,
            kwargs={"base_optimizer": "adam", "adam_lr": adam_lr},
        ),
        modules=net,
    )
    scheduler = build_lr_scheduler(
        opt,
        LRSchedulerCfg(
            name="linear",
            kwargs={"total_iters": 4, "start_factor": 1.0, "end_factor": 0.2},
        ),
    )
    assert scheduler is not None
    net(torch.ones(2, 4)).sum().backward()
    opt.step()
    scheduler.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(muon_lr * 0.8)
    assert opt.param_groups[1]["lr"] == pytest.approx(adam_lr * 0.8)

    adamw_opt = build_optimizer(
        net.parameters(),
        OptimizerCfg(
            name="muon",
            learning_rate=muon_lr,
            kwargs={"base_optimizer": "adamw", "adam_lr": adam_lr},
        ),
        modules=net,
    )
    with pytest.raises(ValueError, match="Adam vs AdamW"):
        validate_parameter_groups(adamw_opt, opt.state_dict())


@pytest.mark.skipif(not _has_torch_muon(), reason="Requires PyTorch >= 2.10 Muon")
def test_build_optimizer_muon_targets_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class PairNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = MLP(4, 4, (8, 8))
            self.decoder = MLP(4, 2, (8, 8))
            self.shallow = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))

    model = PairNet()
    opt = build_optimizer(
        model.parameters(),
        OptimizerCfg(
            name="muon",
            learning_rate=1e-3,
            kwargs={"targets": ["encoder"]},
        ),
        modules=model,
    )
    assert [id(p) for p in opt.param_groups[0]["params"]] == [
        id(model.encoder[2].weight)
    ]
    assert id(model.decoder[2].weight) in {id(p) for p in opt.param_groups[1]["params"]}

    with pytest.raises(ValueError, match="requires 'modules'"):
        build_optimizer(model.parameters(), OptimizerCfg(name="muon"))
    with pytest.raises(ValueError, match="Unknown muon target"):
        build_optimizer(
            model.parameters(),
            OptimizerCfg(name="muon", kwargs={"targets": ["missing"]}),
            modules=model,
        )
    with pytest.raises(ValueError, match="no interior nn.Linear"):
        build_optimizer(
            model.parameters(),
            OptimizerCfg(name="muon", kwargs={"targets": ["shallow"]}),
            modules=model,
        )
    with pytest.raises(ValueError, match="base_optimizer"):
        build_optimizer(
            model.parameters(),
            OptimizerCfg(name="muon", kwargs={"base_optimizer": "sgd"}),
            modules=model,
        )
    with pytest.raises(ValueError, match="adam_lr"):
        build_optimizer(
            model.parameters(),
            OptimizerCfg(name="muon", kwargs={"adam_lr": -1e-4}),
            modules=model,
        )

    monkeypatch.delattr(torch.optim, "Muon")
    with pytest.raises(RuntimeError, match="PyTorch >= 2.10"):
        build_optimizer(
            model.parameters(),
            OptimizerCfg(name="muon", kwargs={"targets": ["encoder"]}),
            modules=model,
        )


@pytest.mark.skipif(not _has_torch_muon(), reason="Requires PyTorch >= 2.10 Muon")
def test_ppo_muon_splits_actor_critic_adaptive_kl_and_restart() -> None:
    torch.manual_seed(0)
    actor = MLP(4, 2, (8, 8))
    critic = MLP(4, 1, (8, 8))
    policy = ActorCritic(4, 2, torch.device("cpu"), actor, critic)
    muon_lr = 1e-3
    adam_lr = 3e-4
    cfg = PPOCfg(
        device="cpu",
        n_epochs=1,
        batch_size=4,
        schedule="adaptive",
        desired_kl=0.01,
        optimizer=OptimizerCfg(
            name="muon",
            learning_rate=muon_lr,
            kwargs={"base_optimizer": "adamw", "adam_lr": adam_lr},
        ),
    )
    ppo = PPO(cfg, policy)
    assert isinstance(ppo.optimizer, HiddenMuon)
    # Actor and critic trees are split independently: only interior layers use Muon;
    # actor output head and critic input layer stay on AdamW.
    muon_param_ids = [id(p) for p in ppo.optimizer.param_groups[0]["params"]]
    adam_param_ids = {id(p) for p in ppo.optimizer.param_groups[1]["params"]}
    assert muon_param_ids == [id(actor[2].weight), id(critic[2].weight)]
    assert id(actor[4].weight) in adam_param_ids
    assert id(critic[0].weight) in adam_param_ids
    assert id(policy.log_std) in adam_param_ids

    # Adaptive KL scales both groups while preserving the adam_lr / muon_lr ratio.
    ppo._set_learning_rate(5e-4)
    assert ppo.optimizer.param_groups[0]["lr"] == pytest.approx(5e-4)
    assert ppo.optimizer.param_groups[1]["lr"] == pytest.approx(
        5e-4 * (adam_lr / muon_lr)
    )

    # Checkpoint restart restores each group's configured LR instead of overwriting adam_lr.
    sched_policy = ActorCritic(
        4, 2, torch.device("cpu"), MLP(4, 2, (8, 8)), MLP(4, 1, (8, 8))
    )
    sched_ppo = PPO(
        PPOCfg(
            device="cpu",
            optimizer=OptimizerCfg(
                name="muon",
                learning_rate=muon_lr,
                kwargs={"adam_lr": adam_lr},
            ),
            lr_scheduler=LRSchedulerCfg(name="linear", kwargs={"total_iters": 4}),
        ),
        sched_policy,
    )
    assert sched_ppo.lr_scheduler is not None
    sample = TensorDict({"obs": torch.randn(4, 4)}, batch_size=[4])
    out = sched_policy.get_differentiable_action(sample)
    (
        out["action"].square().mean()
        + sched_policy.get_value(sample)["value"].square().mean()
    ).backward()
    sched_ppo.optimizer.step()
    sched_ppo.lr_scheduler.step()
    assert sched_ppo.optimizer.param_groups[0]["lr"] < muon_lr
    saved = deepcopy(sched_ppo.state_dict())
    sched_ppo.load_state_dict(saved, resume_scheduler="restart")
    assert sched_ppo.optimizer.param_groups[0]["lr"] == pytest.approx(muon_lr)
    assert sched_ppo.optimizer.param_groups[1]["lr"] == pytest.approx(adam_lr)


@pytest.mark.skipif(not _has_torch_muon(), reason="Requires PyTorch >= 2.10 Muon")
def test_temporal_actor_grpo_apg_and_apg_actor_critic_muon() -> None:
    # TemporalActor keeps its convolutional encoder on Adam and applies Muon only to head.
    temporal_actor = TemporalActor(
        TemporalActorCfg(
            frame_dim=4, history_length=30, latent_dim=8, hidden_sizes=(16, 16)
        ),
        action_dim=2,
    )
    temporal_policy = ActorCritic(
        temporal_actor.input_dim,
        2,
        torch.device("cpu"),
        temporal_actor,
        MLP(temporal_actor.input_dim, 1, (16, 16)),
    )
    temporal_ppo = PPO(
        PPOCfg(device="cpu", optimizer=OptimizerCfg(name="muon", learning_rate=1e-3)),
        temporal_policy,
    )
    muon_param_ids = {id(p) for p in temporal_ppo.optimizer.param_groups[0]["params"]}
    assert id(temporal_actor.head[2].weight) in muon_param_ids
    assert temporal_actor.encoder is not None
    assert all(id(p) not in muon_param_ids for p in temporal_actor.encoder.parameters())

    # ActorOnly works with GRPO and APG.
    actor_only = ActorOnly(4, 2, torch.device("cpu"), MLP(4, 2, (8, 8)))
    grpo = GRPO(
        GRPOCfg(device="cpu", optimizer=OptimizerCfg(name="muon", learning_rate=1e-3)),
        actor_only,
    )
    apg = APG(
        APGCfg(device="cpu", optimizer=OptimizerCfg(name="muon", learning_rate=1e-3)),
        actor_only,
    )
    assert [id(p) for p in grpo.optimizer.param_groups[0]["params"]] == [
        id(actor_only.actor[2].weight)
    ]
    assert [id(p) for p in apg.optimizer.param_groups[0]["params"]] == [
        id(actor_only.actor[2].weight)
    ]

    # MotionTrackingPolicy splits actor.encoder, actor.decoder, and critic cleanly in APGActorCritic.
    from embodichain.extensions.models.policy.motion_tracking import (
        MotionTrackingPolicy,
        MotionTrackingPolicyCfg,
    )

    tracking_policy = MotionTrackingPolicy(
        MotionTrackingPolicyCfg(
            history_dim=6,
            goal_dim=6,
            critic_dim=8,
            action_dim=2,
            latent_dim=4,
            encoder_hidden=(8, 8),
            decoder_hidden=(8, 8),
            critic_hidden=(8, 8),
        )
    )
    ac_algo = APGActorCritic(
        APGActorCriticCfg(
            device="cpu",
            optimizer=OptimizerCfg(name="muon", learning_rate=1e-3),
            critic_optimizer=OptimizerCfg(
                name="muon",
                learning_rate=5e-4,
                kwargs={"base_optimizer": "adamw"},
            ),
        ),
        tracking_policy,
    )
    assert [id(p) for p in ac_algo.optimizer.param_groups[0]["params"]] == [
        id(tracking_policy.actor.encoder[2].weight),
        id(tracking_policy.actor.decoder[2].weight),
    ]
    assert [id(p) for p in ac_algo.critic_optimizer.param_groups[0]["params"]] == [
        id(tracking_policy.critic[2].weight)
    ]
    saved_ac = deepcopy(ac_algo.state_dict())
    ac_algo.load_state_dict(saved_ac)

    # Targeting an actor submodule from critic_optimizer fails ownership validation.
    with pytest.raises(ValueError, match="Adam parameter group"):
        APGActorCritic(
            APGActorCriticCfg(
                device="cpu",
                critic_optimizer=OptimizerCfg(
                    name="muon",
                    learning_rate=5e-4,
                    kwargs={"targets": ["actor.encoder"]},
                ),
            ),
            tracking_policy,
        )


@pytest.mark.skipif(not _has_torch_muon(), reason="Requires PyTorch >= 2.10 Muon")
def test_resume_restart_after_post_init_hidden_muon_replacement() -> None:
    # Replacing a 1-group optimizer with 2-group HiddenMuon after _setup_optimization
    # must not break resume_scheduler="restart" even when _configured_group_lrs is stale.
    configured_lr = 1e-3
    actor_only = ActorOnly(4, 2, torch.device("cpu"), MLP(4, 2, (8, 8)))
    apg = APG(
        APGCfg(
            device="cpu",
            optimizer=OptimizerCfg(name="adamw", learning_rate=configured_lr),
            lr_scheduler=LRSchedulerCfg(name="linear", kwargs={"total_iters": 4}),
        ),
        actor_only,
    )
    assert len(apg._configured_group_lrs) == 1
    apg.optimizer = HiddenMuon([actor_only.actor], apg.optimizer)
    apg.lr_scheduler = build_lr_scheduler(
        apg.optimizer, LRSchedulerCfg(name="linear", kwargs={"total_iters": 4})
    )
    assert apg.lr_scheduler is not None
    sample = TensorDict({"obs": torch.randn(4, 4)}, batch_size=[4])
    actor_only.get_differentiable_action(sample)["action"].square().mean().backward()
    apg.optimizer.step()
    apg.lr_scheduler.step()
    assert apg.optimizer.param_groups[0]["lr"] < configured_lr
    saved = deepcopy(apg.state_dict())
    apg.load_state_dict(saved, resume_scheduler="restart")
    assert [group["lr"] for group in apg.optimizer.param_groups] == pytest.approx(
        [configured_lr, configured_lr]
    )

    # TrackingMethod._bind_optimizers wraps AdamW in HiddenMuon and keeps
    # _configured_group_lrs aligned with the live parameter groups.
    from types import SimpleNamespace

    from embodichain.extensions.models.policy.motion_tracking import (
        MotionTrackingPolicy,
        MotionTrackingPolicyCfg,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.method import (
        TrackingMethod,
    )

    tracking_policy = MotionTrackingPolicy(
        MotionTrackingPolicyCfg(
            history_dim=6,
            goal_dim=6,
            critic_dim=8,
            action_dim=2,
            latent_dim=4,
            encoder_hidden=(8, 8),
            decoder_hidden=(8, 8),
            critic_hidden=(8, 8),
        )
    )
    ac_algo = APGActorCritic(
        APGActorCriticCfg(
            device="cpu",
            optimizer=OptimizerCfg(name="adamw", learning_rate=configured_lr),
            critic_optimizer=OptimizerCfg(name="adamw", learning_rate=5e-4),
            lr_scheduler=LRSchedulerCfg(name="linear", kwargs={"total_iters": 4}),
        ),
        tracking_policy,
    )
    wm = SimpleNamespace(net=MLP(4, 2, (8, 8)))
    learner = SimpleNamespace(
        model=wm.net,
        optimizer=torch.optim.AdamW(wm.net.parameters(), lr=configured_lr),
    )
    method = TrackingMethod(
        {
            "method": {
                "muon": {
                    "world_model": False,
                    "actor_encoder": True,
                    "actor_decoder": False,
                },
                "sampling": {"kind": "uniform"},
                "augmentation": {"mirror_fraction": 0.0},
            },
            "execution": {},
            "wm_batch": 4,
            "wm_horizon": 2,
        }
    )
    method._bind_optimizers(tracking_policy.actor, ac_algo, learner)
    assert isinstance(ac_algo.optimizer, HiddenMuon)
    assert type(ac_algo.optimizer._adam) is torch.optim.AdamW
    assert ac_algo._configured_group_lrs == pytest.approx(
        (configured_lr, configured_lr)
    )
    ac_algo.lr_scheduler = build_lr_scheduler(
        ac_algo.optimizer, LRSchedulerCfg(name="linear", kwargs={"total_iters": 4})
    )
    ac_algo.load_state_dict(deepcopy(ac_algo.state_dict()), resume_scheduler="restart")
    assert [group["lr"] for group in ac_algo.optimizer.param_groups] == pytest.approx(
        [configured_lr, configured_lr]
    )


@pytest.mark.skipif(not _has_torch_muon(), reason="Requires PyTorch >= 2.10 Muon")
def test_supervised_learner_works_with_built_muon() -> None:
    class _MSEObjective:
        def compute_loss(self, model: nn.Module, batch: TensorDict) -> LossResult:
            loss = (model(batch["x"]) - batch["y"]).square().mean()
            return LossResult(loss=loss, metrics={}, weight=float(batch["x"].shape[0]))

    model = MLP(4, 2, (8, 8))
    opt = build_optimizer(
        model.parameters(),
        OptimizerCfg(name="muon", learning_rate=1e-3),
        modules=model,
    )
    learner = SupervisedLearner(model, _MSEObjective(), opt)
    batch = TensorDict({"x": torch.randn(4, 4), "y": torch.randn(4, 2)}, batch_size=[4])
    metrics = learner.update(batch)
    assert metrics["num_updates"] == 1
    state = deepcopy(learner.state_dict())
    assert state["optimizer_type"] == HiddenMuon.checkpoint_type
    learner.load_state_dict(state)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not _has_torch_muon(),
    reason="Requires CUDA and PyTorch >= 2.10 Muon",
)
def test_build_optimizer_muon_cuda_graph_adamw_matches_eager() -> None:
    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 4)
    ).cuda()
    ref = deepcopy(net)
    common_kwargs = {
        "base_optimizer": "adamw",
        "adam_lr": 3e-4,
        "weight_decay": 0.01,
    }
    opt = build_optimizer(
        net.parameters(),
        OptimizerCfg(
            name="muon",
            learning_rate=1e-3,
            kwargs={**common_kwargs, "cuda_graph": True},
        ),
        modules=net,
    )
    eager = build_optimizer(
        ref.parameters(),
        OptimizerCfg(
            name="muon",
            learning_rate=1e-3,
            kwargs={**common_kwargs, "cuda_graph": False},
        ),
        modules=ref,
    )
    assert opt.param_groups[1]["fused"] is True
    for step in range(8):
        if step == 5:
            opt.load_state_dict(deepcopy(opt.state_dict()))
        for p, q in zip(net.parameters(), ref.parameters(), strict=True):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        opt.step()
        eager.step()
        for p, q in zip(net.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
    assert opt.graph_status == "cuda_graph"


@pytest.mark.skipif(not _has_torch_muon(), reason="Requires PyTorch >= 2.10 Muon")
def test_build_optimizer_muon_include_input_layer_matches_native_and_supports_two_layer_mlp() -> (
    None
):
    torch.manual_seed(0)
    # 2-layer MLP (2 nn.Linear layers) fails with default [1:-1] but works with include_input_layer=True.
    shallow = nn.Sequential(nn.Linear(6, 12), nn.ReLU(), nn.Linear(12, 3))
    with pytest.raises(ValueError, match="requires at least 3 nn.Linear layers"):
        build_optimizer(
            shallow.parameters(),
            OptimizerCfg(name="muon", learning_rate=1e-2),
            modules=shallow,
        )
    opt_shallow = build_optimizer(
        shallow.parameters(),
        OptimizerCfg(
            name="muon",
            learning_rate=1e-2,
            kwargs={"adam_lr": 2e-3, "include_input_layer": True},
        ),
        modules=shallow,
    )
    assert isinstance(opt_shallow, HiddenMuon)
    assert [id(p) for p in opt_shallow.param_groups[0]["params"]] == [
        id(shallow[0].weight)
    ]

    # Single linear layer still fails even with include_input_layer=True, and non-bool is rejected.
    one_layer = nn.Sequential(nn.Linear(6, 3))
    with pytest.raises(ValueError, match="requires at least 2 nn.Linear layers"):
        build_optimizer(
            one_layer.parameters(),
            OptimizerCfg(
                name="muon",
                learning_rate=1e-2,
                kwargs={"include_input_layer": True},
            ),
            modules=one_layer,
        )
    with pytest.raises(TypeError, match="include_input_layer"):
        build_optimizer(
            shallow.parameters(),
            OptimizerCfg(
                name="muon",
                learning_rate=1e-2,
                kwargs={"include_input_layer": "yes"},
            ),
            modules=shallow,
        )

    # Exact parity on a 3-layer MLP against native torch.optim.Muon([L0, L1]) + AdamW(rest).
    model = nn.Sequential(
        nn.Linear(6, 12), nn.ELU(), nn.Linear(12, 8), nn.ELU(), nn.Linear(8, 3)
    )
    ref = deepcopy(model)
    opt = build_optimizer(
        model.parameters(),
        OptimizerCfg(
            name="muon",
            learning_rate=1e-2,
            kwargs={
                "base_optimizer": "adamw",
                "adam_lr": 2e-3,
                "weight_decay": 0.01,
                "include_input_layer": True,
            },
        ),
        modules=model,
    )
    assert [id(p) for p in opt.param_groups[0]["params"]] == [
        id(model[0].weight),
        id(model[2].weight),
    ]
    ref_muon_params = [ref[0].weight, ref[2].weight]
    ref_muon_ids = {id(p) for p in ref_muon_params}
    ref_adam_params = [p for p in ref.parameters() if id(p) not in ref_muon_ids]
    ref_muon = torch.optim.Muon(
        ref_muon_params, lr=1e-2, weight_decay=0.0, adjust_lr_fn="match_rms_adamw"
    )
    ref_adam = torch.optim.AdamW(ref_adam_params, lr=2e-3, weight_decay=0.01)

    for _ in range(4):
        for p, q in zip(model.parameters(), ref.parameters(), strict=True):
            g = torch.randn_like(p)
            p.grad = g
            q.grad = g.clone()
        opt.step()
        ref_muon.step()
        ref_adam.step()
        for p, q in zip(model.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(p, q, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not _has_torch_muon(),
    reason="Requires CUDA and PyTorch >= 2.10 Muon",
)
def test_build_optimizer_muon_include_input_layer_cuda_graph_matches_eager() -> None:
    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Linear(8, 16), nn.ELU(), nn.Linear(16, 16), nn.ELU(), nn.Linear(16, 4)
    ).cuda()
    ref = deepcopy(net)
    common_kwargs = {
        "base_optimizer": "adam",
        "adam_lr": 2e-3,
        "include_input_layer": True,
    }
    opt = build_optimizer(
        net.parameters(),
        OptimizerCfg(
            name="muon",
            learning_rate=1e-2,
            kwargs={**common_kwargs, "cuda_graph": True},
        ),
        modules=net,
    )
    eager = build_optimizer(
        ref.parameters(),
        OptimizerCfg(
            name="muon",
            learning_rate=1e-2,
            kwargs={**common_kwargs, "cuda_graph": False},
        ),
        modules=ref,
    )
    assert [id(p) for p in opt.param_groups[0]["params"]] == [
        id(net[0].weight),
        id(net[2].weight),
    ]
    for _ in range(6):
        for p, q in zip(net.parameters(), ref.parameters(), strict=True):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        opt.step()
        eager.step()
        for p, q in zip(net.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
    assert opt.graph_status == "cuda_graph"
