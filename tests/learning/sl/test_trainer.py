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

"""Offline sampling ownership, semantic identity, and exact run recovery."""

from __future__ import annotations

import copy
import random
import numpy as np
import json
import sys
import subprocess
import torch
import pytest
from embodichain.learning.sl import (
    LossResult,
    SupervisedBatch,
    SupervisedLearner,
    SupervisedTrainer,
    SupervisedTrainerCfg,
    TensorBatchSource,
)


class Regression:
    def compute_loss(self, model, batch):
        return LossResult((model(batch.inputs) - batch.targets).square().mean())


def build(path, *, sequence=False):
    torch.manual_seed(42)
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 8), torch.nn.Dropout(0.2), torch.nn.Linear(8, 1)
    )
    x = torch.arange(40, dtype=torch.float32).view(20, 2) / 40
    data = TensorBatchSource(SupervisedBatch(x, x.sum(-1, keepdim=True)))
    if sequence:
        from tensordict import TensorDict
        from embodichain.data_pipeline.datasets import TensorDataSource, SequenceSpecCfg
        from embodichain.learning.sl import SequenceBatchSource

        data = SequenceBatchSource(
            TensorDataSource(
                TensorDict(
                    {
                        "obs": x.reshape(4, 5, 2),
                        "actions": x.sum(-1, keepdim=True).reshape(4, 5, 1),
                        "valid": torch.ones(4, 5, dtype=torch.bool),
                    },
                    [4, 5],
                ),
                schema={"action": {"semantics": "toy-sum-target", "step_dt": 0.1}},
                source_id="toy-resident",
            ),
            SequenceSpecCfg(2, 2),
            encoder=lambda context: SupervisedBatch(
                context["obs"][:, 1], context["actions"][:, 1]
            ),
            encoder_version="current-to-sum-v1",
            immutable=True,
        )
    learner = SupervisedLearner(
        model, Regression(), torch.optim.Adam(model.parameters(), lr=0.01)
    )
    cfg = SupervisedTrainerCfg(
        total_updates=20, batch_size=4, output_dir=str(path), checkpoint_interval=0
    )
    return SupervisedTrainer(
        learner, data, cfg, signature={"target": "sum", "units": "dimensionless"}
    )


@pytest.mark.parametrize("sequence", [False, True])
def test_resume_reproduces_dropout_optimizer_and_sampling(tmp_path, sequence):
    full = build(tmp_path / "full", sequence=sequence)
    full.fit()
    expected = copy.deepcopy(full.learner.state_dict())
    split = build(tmp_path / "split", sequence=sequence)
    split.fit(stop_after=7)
    resumed = build(tmp_path / "resumed", sequence=sequence)
    resumed.resume(tmp_path / "split/last.pt")
    resumed.fit()
    for key, value in expected["model"].items():
        torch.testing.assert_close(
            value, resumed.learner.model.state_dict()[key], rtol=0, atol=0
        )
    torch.testing.assert_close(
        resumed.learner.state_dict()["optimizer"], expected["optimizer"], rtol=0, atol=0
    )
    combined = (tmp_path / "split/metrics.jsonl").read_text() + (
        tmp_path / "resumed/metrics.jsonl"
    ).read_text()
    assert combined == (tmp_path / "full/metrics.jsonl").read_text()
    assert resumed.learner.num_updates == 20


def test_dataset_change_rejected_before_state_mutation(tmp_path):
    original = build(tmp_path / "first")
    original.fit(stop_after=2)
    candidate = build(tmp_path / "second")
    candidate.signature["units"] = "metres"
    before = copy.deepcopy(candidate.learner.model.state_dict())
    with pytest.raises(ValueError, match="identity"):
        candidate.resume(tmp_path / "first/last.pt")
    for key, value in before.items():
        torch.testing.assert_close(
            value, candidate.learner.model.state_dict()[key], rtol=0, atol=0
        )


def test_source_snapshots_and_sampled_batches_own_storage():
    x = torch.arange(12, dtype=torch.float32).view(4, 3)
    source = TensorBatchSource(SupervisedBatch({"measured": x}, x + 1))
    same = TensorBatchSource(SupervisedBatch({"other_semantics": x}, x + 1))
    assert source.source_id != same.source_id
    x.fill_(100)
    first = source.sample(3, generator=torch.Generator().manual_seed(2))
    expected = first.inputs["measured"].clone()
    source.sample(3, generator=torch.Generator().manual_seed(7)).inputs[
        "measured"
    ].fill_(200)
    torch.testing.assert_close(first.inputs["measured"], expected)
    assert expected.max() < 100
    assert [batch.inputs["measured"].shape[0] for batch in source.iter_batches(3)] == [
        3,
        1,
    ]


def test_sl_import_does_not_load_simulation():
    code = "import sys; import embodichain.learning.sl; assert not any(k.startswith(('dexsim', 'embodichain.lab', 'embodichain.learning.rl', 'embodichain.data_pipeline', 'lerobot')) for k in sys.modules); from embodichain.learning.sl import SequenceBatchSource; assert not any(k.startswith(('dexsim', 'embodichain.lab', 'embodichain.data_pipeline.engine', 'lerobot')) for k in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_unified_cli_routes_sl_help():
    result = subprocess.run(
        [sys.executable, "-m", "embodichain", "train-sl", "--help"],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "--config" in result.stdout
    assert "--resume" in result.stdout


def test_sample_metadata_is_owned():
    source = TensorBatchSource(
        SupervisedBatch(
            torch.ones(2, 1), torch.zeros(2, 1), metadata={"units": {"position": "m"}}
        )
    )
    first = source.sample(1, generator=torch.Generator())
    first.metadata["units"]["position"] = "cm"
    second = source.sample(1, generator=torch.Generator())
    assert second.metadata["units"]["position"] == "m"


def test_optimizer_incompatibility_rejected_before_model_mutation():
    first = torch.nn.Linear(2, 1)
    saved = SupervisedLearner(
        first, Regression(), torch.optim.Adam(first.parameters())
    ).state_dict()
    for optimizer in (torch.optim.SGD, torch.optim.Adam):
        candidate = torch.nn.Linear(2, 1)
        parameters = (
            [{"params": [candidate.weight]}, {"params": [candidate.bias]}]
            if optimizer is torch.optim.Adam
            else candidate.parameters()
        )
        learner = SupervisedLearner(
            candidate, Regression(), optimizer(parameters, lr=0.01)
        )
        before = copy.deepcopy(candidate.state_dict())
        with pytest.raises(ValueError, match="optimizer"):
            learner.load_state_dict(saved)
        for key, value in before.items():
            torch.testing.assert_close(
                candidate.state_dict()[key], value, rtol=0, atol=0
            )


@pytest.mark.parametrize(
    "optimizer_type,kwargs",
    [
        (torch.optim.AdamW, {"amsgrad": True}),
        (torch.optim.RMSprop, {"momentum": 0.5, "centered": True}),
    ],
)
def test_checkpoint_allows_lazy_parameters_but_checks_initialized_slots(
    optimizer_type, kwargs
):
    model = torch.nn.Linear(2, 1)
    optimizer = optimizer_type(model.parameters(), **kwargs)
    learner = SupervisedLearner(model, Regression(), optimizer)
    model.weight.grad = torch.ones_like(model.weight)
    optimizer.step()
    saved = copy.deepcopy(learner.state_dict())
    # The bias has no gradients yet. Older Adam checkpoints store a numeric step.
    weight, bias = saved["optimizer"]["param_groups"][0]["params"]
    slots = saved["optimizer"]["state"][weight]
    assert bias not in saved["optimizer"]["state"]
    slots["step"] = 1
    learner.validate_state_dict(saved)
    for key in tuple(slots):
        item = slots.pop(key)
        with pytest.raises(ValueError, match=key):
            learner.validate_state_dict(saved)
        slots[key] = item
    saved["model"]["weight"].add_(1)
    before = copy.deepcopy(learner.state_dict())
    for bad in (
        None,
        torch.tensor([1.0]),
        torch.tensor(float("nan")),
        float("inf"),
        -1,
        0.5,
    ):
        slots["step"] = bad
        with pytest.raises(ValueError, match="step"):
            learner.load_state_dict(saved)
        torch.testing.assert_close(model.state_dict(), before["model"])
        torch.testing.assert_close(optimizer.state_dict(), before["optimizer"])


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="Requires Muon")
def test_named_optimizer_migration_preserves_legacy_layout_and_rejects_drift():
    from embodichain.learning.optim import HiddenMuon, bind_parameters

    def learner(*, bind_first=False):
        model = torch.nn.Sequential(*(torch.nn.Linear(2, 2) for _ in range(3)))
        adam = torch.optim.Adam(model.parameters())
        if bind_first:
            bind_parameters(model, adam)
        optimizer = HiddenMuon([model], adam)
        if not bind_first:
            bind_parameters(model, optimizer)
        return SupervisedLearner(model, Regression(), optimizer)

    source = learner(bind_first=True)
    source.update(SupervisedBatch(torch.ones(2, 2), torch.zeros(2, 2)))
    state = source.state_dict()
    assert state["optimizer_type"] == (
        "embodichain.extensions.tasks.locomotion.tracking._training.learning.optimizers.HiddenMuon"
    )
    target = learner()
    before = copy.deepcopy(target.state_dict())
    target.validate_state_dict(state)
    for field in ("params", "param_names", "betas"):
        bad = copy.deepcopy(state)
        group = bad["optimizer"]["param_groups"][1]
        group[field] = group[field][::-1]
        with pytest.raises(ValueError, match="optimizer"):
            target.load_state_dict(bad)
    bad = copy.deepcopy(state)
    index = bad["optimizer"]["param_groups"][1]["params"][0]
    del bad["optimizer"]["state"][index]["exp_avg_sq"]
    with pytest.raises(ValueError, match="exp_avg_sq"):
        target.load_state_dict(bad)
    legacy = copy.deepcopy(state)
    slots = legacy["optimizer"]["state"][index]
    slots["step"] = -1
    with pytest.raises(ValueError, match="step"):
        target.load_state_dict(legacy)
    torch.testing.assert_close(target.model.state_dict(), before["model"])
    assert target.num_updates == 0 and not target.optimizer.state
    slots["step"] = 1
    target.load_state_dict(legacy)
    torch.testing.assert_close(target.model.state_dict(), state["model"])
    torch.testing.assert_close(
        target.optimizer.state_dict()["state"], state["optimizer"]["state"]
    )
    assert target.num_updates == 1
    target.validate_state_dict(
        dict(state, optimizer_type="embodichain.learning.optim.muon.HiddenMuon")
    )
    with pytest.raises(ValueError, match="optimizer type"):
        target.validate_state_dict(dict(state, optimizer_type="other.HiddenMuon"))


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="Requires Muon")
def test_named_fused_adam_preserves_order_and_stays_eager_on_cpu():
    from embodichain.learning.optim import HiddenMuon, enable_muon_graph

    model = torch.nn.Sequential(*(torch.nn.Linear(2, 2) for _ in range(4)))
    adam = torch.optim.Adam(reversed(list(model.named_parameters())), fused=True)
    original = copy.deepcopy(adam.state_dict())
    optimizer = HiddenMuon([model], adam)
    muon, other = optimizer.param_groups
    assert muon["param_names"] == ["1.weight", "2.weight"]
    names = dict(model.named_parameters())
    assert other["param_names"] == [
        n for n in reversed(names) if n not in muon["param_names"]
    ]
    for group in optimizer.param_groups:
        assert all(
            names[n] is p
            for n, p in zip(group["param_names"], group["params"], strict=True)
        )
    enable_muon_graph(optimizer)
    for _ in range(2):
        for param in model.parameters():
            param.grad = torch.ones_like(param)
        optimizer.step()
    assert optimizer.graph_status.startswith("eager")
    assert optimizer.state[model[0].bias]["step"] == 2
    assert adam.state_dict() == original


def test_named_adam_one_cycle_resumes_scheduled_beta_and_checks_static_beta(tmp_path):
    from embodichain.learning.optim import bind_parameters

    def cycling(path):
        trainer = build(path)
        learner = trainer.learner
        bind_parameters(learner.model, learner.optimizer)
        trainer.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            learner.optimizer, max_lr=0.01, total_steps=trainer.cfg.total_updates
        )
        return trainer

    first = cycling(tmp_path / "first")
    first.fit(stop_after=1)
    first.save(tmp_path / "step1.pt")
    first.fit(stop_after=2)
    resumed = cycling(tmp_path / "resumed")
    bad = torch.load(tmp_path / "step1.pt", weights_only=False)["learner"]
    group = bad["optimizer"]["param_groups"][0]
    group["betas"] = (group["betas"][0], 0.8)
    with pytest.raises(ValueError, match="betas"):
        resumed.learner.load_state_dict(bad)
    resumed.resume(tmp_path / "step1.pt")
    resumed.fit(stop_after=2)
    torch.testing.assert_close(
        resumed.learner.model.state_dict(),
        first.learner.model.state_dict(),
        rtol=0,
        atol=0,
    )
    actual = resumed.learner.optimizer.state_dict()
    expected = first.learner.optimizer.state_dict()
    assert actual["param_groups"] == expected["param_groups"]
    torch.testing.assert_close(actual["state"], expected["state"], rtol=0, atol=0)


def test_source_identity_retains_key_and_container_types():
    value = torch.ones(2, 1)
    trees = [{1: value}, {"1": value}, (value,), [value]]
    identifiers = [
        TensorBatchSource(SupervisedBatch(tree, value)).source_id for tree in trees
    ]
    assert len(set(identifiers)) == len(trees)


def test_scheduler_type_rejected_before_learner_mutation(tmp_path):
    first = build(tmp_path / "first")
    first.scheduler = torch.optim.lr_scheduler.StepLR(
        first.learner.optimizer, step_size=2, gamma=0.5
    )
    first.fit(stop_after=2)
    second = build(tmp_path / "second")
    second.scheduler = torch.optim.lr_scheduler.ExponentialLR(
        second.learner.optimizer, gamma=0.5
    )
    before = copy.deepcopy(second.learner.model.state_dict())
    with pytest.raises(ValueError, match="scheduler type"):
        second.resume(tmp_path / "first/last.pt")
    for key, value in before.items():
        torch.testing.assert_close(
            second.learner.model.state_dict()[key], value, rtol=0, atol=0
        )


@pytest.mark.parametrize("callback_fails", [False, True])
def test_validation_restores_rng_and_mode_even_on_failure(tmp_path, callback_fails):
    def reset_rng():
        random.seed(17)
        np.random.seed(17)

    def count_forwards(trainer):
        trainer.learner.model.register_buffer(
            "seen", torch.zeros((), dtype=torch.int64)
        )

        def record_forward(model, inputs):
            model.seen.add_(1)

        trainer.learner.model.register_forward_pre_hook(record_forward)

    reset_rng()
    baseline = build(tmp_path / "baseline")
    count_forwards(baseline)
    count = 1 if callback_fails else 3
    baseline.fit(stop_after=count)
    expected = copy.deepcopy(baseline.learner.model.state_dict())
    expected_sampler = baseline.sampler.get_state().clone()
    expected_random = (random.random(), np.random.rand(), torch.rand(4))
    reset_rng()
    candidate = build(tmp_path / "candidate")
    count_forwards(candidate)
    candidate.cfg.validation_interval = 1

    def evaluate(learner):
        learner.model(torch.ones(1, 2))
        random.random()
        np.random.rand(5)
        torch.rand(9)
        torch.randint(10, (3,), generator=candidate.sampler)
        candidate.save(candidate.output / "selected.pt")
        if callback_fails:
            raise RuntimeError("validation failed")
        return {"probe": 0.0}

    candidate.evaluate = evaluate
    if callback_fails:
        with pytest.raises(RuntimeError, match="validation failed"):
            candidate.fit(stop_after=count)
    else:
        candidate.fit(stop_after=count)
    assert candidate.learner.model.training
    torch.testing.assert_close(candidate.sampler.get_state(), expected_sampler)
    for key, value in expected.items():
        torch.testing.assert_close(
            candidate.learner.model.state_dict()[key], value, rtol=0, atol=0
        )
    assert random.random() == expected_random[0]
    assert np.random.rand() == expected_random[1]
    torch.testing.assert_close(torch.rand(4), expected_random[2], rtol=0, atol=0)
    resumed = build(tmp_path / "resumed")
    count_forwards(resumed)
    resumed.cfg.validation_interval = 1
    resumed.resume(candidate.output / "selected.pt")
    torch.testing.assert_close(resumed.sampler.get_state(), expected_sampler)
    for key, value in expected.items():
        torch.testing.assert_close(
            resumed.learner.model.state_dict()[key], value, rtol=0, atol=0
        )
    assert random.random() == expected_random[0]
    assert np.random.rand() == expected_random[1]
    torch.testing.assert_close(torch.rand(4), expected_random[2], rtol=0, atol=0)


def test_fresh_run_cannot_overwrite_existing_artifacts(tmp_path):
    first = build(tmp_path / "run")
    first.fit(stop_after=2)
    log = (tmp_path / "run/metrics.jsonl").read_bytes()
    checkpoint = (tmp_path / "run/last.pt").read_bytes()
    with pytest.raises(FileExistsError, match="fresh output"):
        build(tmp_path / "run").fit()
    assert (tmp_path / "run/metrics.jsonl").read_bytes() == log
    assert (tmp_path / "run/last.pt").read_bytes() == checkpoint
    resumed = build(tmp_path / "run")
    resumed.resume(tmp_path / "run/last.pt")
    resumed.fit(stop_after=3)
    assert resumed.learner.num_updates == 3


@pytest.mark.parametrize("history", ["newer", "incomplete"])
def test_checkpoint_recovery_preserves_incompatible_output_history(tmp_path, history):
    first = build(tmp_path / "run")
    first.fit(stop_after=2)
    first.save(tmp_path / "step2.pt")
    if history == "newer":
        first.fit(stop_after=3)
    else:
        with (first.output / "metrics.jsonl").open("a") as stream:
            stream.write('{"num_updates":')
    original_log = (first.output / "metrics.jsonl").read_bytes()
    candidate = build(tmp_path / "run")
    before = copy.deepcopy(candidate.learner.model.state_dict())
    with pytest.raises(ValueError, match="history"):
        candidate.resume(tmp_path / "step2.pt")
    assert (first.output / "metrics.jsonl").read_bytes() == original_log
    for key, value in before.items():
        torch.testing.assert_close(
            candidate.learner.model.state_dict()[key], value, rtol=0, atol=0
        )
    branch = build(tmp_path / "branch")
    branch.resume(tmp_path / "step2.pt")
    assert branch.fit(stop_after=3)["num_updates"] == 3


def test_same_trainer_may_save_an_initial_policy_before_fitting(tmp_path):
    trainer = build(tmp_path / "run")
    trainer.save(trainer.output / "step_000000.pt")
    assert trainer.fit(stop_after=1)["num_updates"] == 1


def test_preconstructed_trainer_rechecks_output_ownership_at_fit(tmp_path):
    first = build(tmp_path / "shared")
    second = build(tmp_path / "shared")
    first.fit(stop_after=2)
    before = (tmp_path / "shared/last.pt").read_bytes()
    with pytest.raises(FileExistsError, match="another run"):
        second.fit(stop_after=1)
    assert (tmp_path / "shared/last.pt").read_bytes() == before
    assert second.learner.num_updates == 0


def test_foreign_writer_cannot_replace_an_owned_initial_snapshot(tmp_path):
    first = build(tmp_path / "shared")
    second = build(tmp_path / "shared")
    path = first.output / "step_000000.pt"
    first.save(path)
    original = path.read_bytes()
    with pytest.raises(FileExistsError, match="another run"):
        second.save(path)
    assert path.read_bytes() == original
    assert first.fit(stop_after=1)["num_updates"] == 1


@pytest.mark.parametrize("destination_step", [1, 3])
def test_resume_rejects_another_run_even_with_older_or_equal_history(
    tmp_path, destination_step
):
    source = build(tmp_path / "source")
    source.fit(stop_after=3)
    destination = build(tmp_path / "destination")
    destination.fit(stop_after=destination_step)
    original = {
        name: (destination.output / name).read_bytes()
        for name in ("metrics.jsonl", "last.pt", "run.json")
    }
    candidate = build(destination.output)
    before = copy.deepcopy(candidate.learner.state_dict())
    sampler = candidate.sampler.get_state().clone()
    rng = torch.get_rng_state().clone()
    with pytest.raises(FileExistsError, match="another run"):
        candidate.resume(source.output / "last.pt")
    for key, value in before["model"].items():
        torch.testing.assert_close(
            candidate.learner.model.state_dict()[key], value, rtol=0, atol=0
        )
    assert candidate.learner.optimizer.state_dict() == before["optimizer"]
    assert candidate.learner.num_updates == before["num_updates"]
    torch.testing.assert_close(candidate.sampler.get_state(), sampler, rtol=0, atol=0)
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    for name, content in original.items():
        assert (destination.output / name).read_bytes() == content


def test_checkpoint_without_run_identity_requires_a_fresh_destination(tmp_path):
    source = build(tmp_path / "source")
    source.fit(stop_after=2)
    state = torch.load(source.output / "last.pt", weights_only=False)
    state.pop("run_id")
    legacy_path = tmp_path / "legacy.pt"
    torch.save(state, legacy_path)
    occupied = build(source.output)
    with pytest.raises(FileExistsError, match="fresh output"):
        occupied.resume(legacy_path)
    fresh = build(tmp_path / "fresh")
    fresh.resume(legacy_path)
    assert fresh.fit(stop_after=3)["num_updates"] == 3
    saved = torch.load(fresh.output / "last.pt", weights_only=False)
    assert saved["run_id"]
