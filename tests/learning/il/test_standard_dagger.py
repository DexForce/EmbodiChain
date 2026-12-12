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

"""Observable collection, aggregation, recovery and failure contracts."""

from __future__ import annotations

import copy
import torch
import pytest

from embodichain.learning.il import (
    BetaScheduleCfg,
    CollectionRequest,
    DaggerCfg,
    DaggerCollector,
    DaggerDataset,
    DaggerTrainer,
    ExpertLabels,
    TorchPolicyAdapter,
)
from embodichain.learning.sl import SupervisedLearner, LossResult
from embodichain.learning.il.phases import DaggerPhaseCfg, DaggerPhaseController


class VectorEnv:
    num_envs = 2

    def reset(self, seed=None, options=None):
        if options is None:
            self.state = torch.tensor([[1.0], [2.0]])
            self.ticks = torch.zeros(2, dtype=torch.long)
        else:
            ids = options["reset_ids"]
            self.state[ids] = ids.float()[:, None] + 1
            self.ticks[ids] = 0
        return self.state, {}

    def step(self, actions):
        self.state.add_(actions)
        self.ticks += 1
        done = self.ticks >= torch.tensor([2, 3])
        # Reset observations deliberately alias mutable environment storage.
        self.state[done] = torch.arange(2)[done].float()[:, None] + 1
        self.ticks[done] = 0
        return self.state, torch.zeros(2), done, torch.zeros(2, dtype=torch.bool), {}


class Expert:
    expert_id = "negative-state-v1"

    def begin_collection(self, request):
        pass

    def reset(self, ids):
        pass

    def label(self, obs, ids):
        return ExpertLabels(-obs, torch.ones(len(ids), dtype=torch.bool))


class Constant:
    def __init__(self):
        self.resets = []

    def begin_collection(self, request):
        pass

    def reset(self, ids):
        self.resets.append(ids.clone())

    def act(self, obs, ids):
        return torch.ones_like(obs)


class Regression:
    def compute_loss(self, model, batch):
        loss = (model(batch.inputs) - batch.targets).square().mean()
        return LossResult(loss, weight=len(batch.targets))


def make_trainer(root, *, failure=False, phased=False, collection_round_offset=0):
    torch.manual_seed(81)
    model = torch.nn.Sequential(
        torch.nn.Linear(1, 8),
        torch.nn.Tanh(),
        torch.nn.Dropout(0.1),
        torch.nn.Linear(8, 1),
    )
    learner = SupervisedLearner(
        model, Regression(), torch.optim.Adam(model.parameters(), lr=0.01)
    )
    cfg = DaggerCfg(
        rounds=3,
        episodes_per_round=3,
        updates_per_round=4,
        batch_size=8,
        seed=19,
        beta=BetaScheduleCfg(rampdown_rounds=2),
        collection_round_offset=collection_round_offset,
    )
    data = DaggerDataset(
        root / "data",
        schema={"action": "delta", "step_dt": 0.1},
        shard_bytes=2048,
        cache_bytes=1024,
    )
    phase = None
    if phased:
        phase = DaggerPhaseController(
            DaggerPhaseCfg(total_updates=12, warmup_updates=4, beta_rampdown_updates=4)
        )
        phase.finish_bootstrap()
    return DaggerTrainer(
        cfg,
        DaggerCollector(VectorEnv(), max_episode_steps=4),
        Expert(),
        learner,
        data,
        root / "run",
        phase_controller=phase,
    )


def test_collection_labels_the_pre_step_student_state_and_keeps_failed_episodes():
    policy = Constant()
    records = list(
        DaggerCollector(VectorEnv(), max_episode_steps=4).collect(
            policy, Expert(), CollectionRequest(0, 0, 2, 0.0, 13)
        )
    )
    first = records[0]
    assert first["obs"].flatten().tolist() == [1, 2]
    assert first["executed"].flatten().tolist() == [1, 1]
    assert first["targets"].flatten().tolist() == [-1, -2]
    assert records[1]["targets"].flatten().tolist() == [-2, -3]
    assert first["source_kind"].tolist() == [0, 0]
    assert records[1]["source_kind"].tolist() == [1, 1]
    assert sum(len(r["obs"]) for r in records) == 5
    assert sum(int(r["terminated"].sum()) for r in records) == 2
    assert all(not r["control_source"].any() for r in records)


def test_per_lane_mixture_matches_an_independent_rng():
    req = CollectionRequest(0, 0, 2, 0.5, 4)
    rows = list(
        DaggerCollector(VectorEnv(), max_episode_steps=4).collect(
            Constant(), Expert(), req
        )
    )
    rng = torch.Generator().manual_seed(5)
    expected = torch.rand(2, generator=rng) < 0.5
    assert rows[0]["control_source"].tolist() == expected.tolist()
    assert expected.tolist() == [False, True]


def test_missing_expert_stops_before_physical_step():
    class Missing(Expert):
        def label(self, obs, ids):
            return ExpertLabels(-obs, torch.tensor([True, False]))

    env = VectorEnv()
    with pytest.raises(ValueError, match="every visited"):
        list(
            DaggerCollector(env, max_episode_steps=4).collect(
                Constant(), Missing(), CollectionRequest(0, 0, 2, 0, 0)
            )
        )
    assert env.ticks.tolist() == [0, 0]


@pytest.mark.parametrize(
    "cache_bytes,codec", [(0, "plain"), (256, "plain"), (256, "gzip")]
)
def test_complete_history_survives_cache_eviction_and_view_freezing(
    tmp_path, cache_bytes, codec
):
    data = DaggerDataset(
        tmp_path,
        schema={"actions": "delta"},
        shard_bytes=256,
        cache_bytes=cache_bytes,
        codec=codec,
    )
    for r in DaggerCollector(VectorEnv(), max_episode_steps=4).collect(
        Constant(), Expert(), CollectionRequest(0, 0, 2, 0, 0)
    ):
        data.append(r)
    old = data.view()
    identity = data.commit()
    for r in DaggerCollector(VectorEnv(), max_episode_steps=4).collect(
        Constant(), Expert(), CollectionRequest(1, 1, 2, 0, 1)
    ):
        data.append(r)
    assert old.size == 5 and data.view().size == 10
    read = old.read(torch.tensor([4, 0, 4]))
    assert read["frame_index"].tolist() == [2, 0, 2]
    read["obs"].zero_()
    assert old.read(torch.tensor([0]))["obs"].item() == 1
    data.restore(identity)
    assert data.view().size == 5 and data.store.resident_bytes == 0


@pytest.mark.parametrize("phased", [False, True])
def test_resume_matches_uninterrupted_dropout_optimizer_and_dataset(tmp_path, phased):
    full = make_trainer(tmp_path / "full", phased=phased)
    full.run()
    split = make_trainer(tmp_path / "split", phased=phased)
    split.run(stop_after=1)
    resumed = make_trainer(tmp_path / "split", phased=phased)
    resumed.resume(tmp_path / "split/run/last.pt")
    resumed.run()
    assert resumed.history == full.history
    if phased:
        assert [row["beta"] for row in full.history] == [1.0, 0.5, 0.0]
        assert (
            resumed.phase_controller.state_dict() == full.phase_controller.state_dict()
        )
    assert resumed.dataset.view().size == full.dataset.view().size
    for k, v in full.learner.model.state_dict().items():
        torch.testing.assert_close(
            v, resumed.learner.model.state_dict()[k], rtol=0, atol=0
        )
    assert len(resumed.learner.optimizer.state) == len(full.learner.optimizer.state)


def test_failed_update_does_not_publish_a_round(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.run(stop_after=1)
    committed = (tmp_path / "run/last.pt").read_bytes()

    def fail(batch):
        raise ArithmeticError("optimizer failed")

    trainer.learner.update = fail
    with pytest.raises(ArithmeticError):
        trainer.run()
    assert (tmp_path / "run/last.pt").read_bytes() == committed
    with pytest.raises(RuntimeError, match="Restore"):
        trainer.run()
    with pytest.raises(RuntimeError, match="successful"):
        trainer.save(tmp_path / "bad.pt")


def test_checkpoint_rejects_changed_shard_before_model_mutation(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.run(stop_after=1)
    restored = make_trainer(tmp_path)
    before = copy.deepcopy(restored.learner.model.state_dict())
    next((tmp_path / "data/shards").glob("*.pt")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        restored.resume(tmp_path / "run/last.pt")
    for k, v in before.items():
        torch.testing.assert_close(restored.learner.model.state_dict()[k], v)


@pytest.mark.parametrize(
    "schedule", [BetaScheduleCfg(), BetaScheduleCfg(kind="exponential")]
)
def test_beta_depends_only_on_committed_round(schedule):
    assert schedule.value(0) == 1
    assert schedule.value(2) < schedule.value(1)
    assert schedule.value(2) == schedule.value(2)


def test_old_checkpoint_requires_a_new_output_directory(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.run(stop_after=1)
    trainer.save(tmp_path / "round1.pt")
    trainer.run()
    current = (tmp_path / "run/last.pt").read_bytes()
    restored = make_trainer(tmp_path)
    with pytest.raises(ValueError, match="newer checkpoint"):
        restored.resume(tmp_path / "round1.pt")
    assert (tmp_path / "run/last.pt").read_bytes() == current


def test_request_seed_restarts_private_expert_randomness_on_resume(tmp_path):
    class StochasticExpert(Expert):
        expert_id = "stochastic-expert-v1"

        def begin_collection(self, request):
            self.rng = torch.Generator().manual_seed(request.seed + 53)

        def label(self, obs, ids):
            labels = super().label(obs, ids)
            return ExpertLabels(
                labels.actions + 0.1 * torch.rand(obs.shape, generator=self.rng),
                labels.valid,
            )

    full = make_trainer(tmp_path / "full")
    full.expert = StochasticExpert()
    full.run()
    first = make_trainer(tmp_path / "split")
    first.expert = StochasticExpert()
    first.run(stop_after=1)
    restored = make_trainer(tmp_path / "split")
    restored.expert = StochasticExpert()
    restored.resume(tmp_path / "split/run/last.pt")
    restored.run()
    assert restored.history == full.history
    for key, value in full.learner.model.state_dict().items():
        torch.testing.assert_close(
            value, restored.learner.model.state_dict()[key], rtol=0, atol=0
        )


def test_episode_identity_survives_collection_quota_changes():
    collector = DaggerCollector(VectorEnv(), max_episode_steps=4)
    old = list(
        collector.collect(Constant(), Expert(), CollectionRequest(0, 0, 12, 0, 0))
    )
    new = list(
        collector.collect(Constant(), Expert(), CollectionRequest(1, 1, 2, 0, 1))
    )
    old_ids = set(torch.cat([r["episode_id"] for r in old]).tolist())
    new_ids = set(torch.cat([r["episode_id"] for r in new]).tolist())
    assert old_ids.isdisjoint(new_ids)


def test_task_outcome_is_separate_from_label_admission():
    class Outcomes(VectorEnv):
        def step(self, action):
            obs, reward, terminated, truncated, _ = super().step(action)
            return (
                obs,
                reward,
                terminated,
                truncated,
                {"success": torch.tensor([True, False])},
            )

    records = list(
        DaggerCollector(Outcomes(), max_episode_steps=4).collect(
            Constant(), Expert(), CollectionRequest(0, 0, 2, 0, 1)
        )
    )
    assert sum(int(r["outcome_known"].sum()) for r in records) == 2
    assert sum(int(r["task_success"].sum()) for r in records) == 1
    assert sum(int(r["label_valid"].sum()) for r in records) == 5


def test_cpu_dataset_ignores_the_process_default_device(tmp_path):
    data = DaggerDataset(tmp_path, schema={"action": "delta"})
    for record in DaggerCollector(VectorEnv(), max_episode_steps=4).collect(
        Constant(), Expert(), CollectionRequest(0, 0, 2, 0, 0)
    ):
        data.append(record)
    with torch.device("meta"):
        view = data.view()
        sample = view.sample(3, generator=torch.Generator(device="cpu").manual_seed(0))
    assert sample.targets.device.type == "cpu"
    assert sample.inputs.device.type == "cpu"


def test_schema_tuples_round_trip_through_durable_json_manifests(tmp_path):
    data = DaggerDataset(tmp_path, schema={"action_contracts": ("arm@1", "eef@1")})
    DaggerCollector(VectorEnv(), max_episode_steps=4).collect_into(
        Constant(), Expert(), CollectionRequest(0, 0, 2, 0, 0), data
    )
    identity = data.commit()
    restored = DaggerDataset(tmp_path, schema={"action_contracts": ("arm@1", "eef@1")})
    restored.restore(identity)
    assert restored.view().size == 5
    assert restored.schema["action_contracts"] == ["arm@1", "eef@1"]


def test_expert_reset_observes_the_new_physical_state():
    class ManualEnv(VectorEnv):
        def step(self, actions):
            self.state.add_(actions)
            self.ticks += 1
            done = self.ticks >= torch.tensor([2, 3])
            return self.state, torch.zeros(2), done, torch.zeros_like(done), {}

    env = ManualEnv()

    class AnchoredExpert(Expert):
        def reset(self, ids):
            torch.testing.assert_close(env.state[ids], ids.float()[:, None] + 1)

    records = list(
        DaggerCollector(env, max_episode_steps=4, auto_reset=False).collect(
            Constant(), AnchoredExpert(), CollectionRequest(0, 0, 4, 0, 0)
        )
    )
    assert sum(int(r["terminated"].sum()) for r in records) == 4


def test_bootstrap_round_offset_preserves_identity_and_round_recovery(tmp_path):
    trainer = make_trainer(tmp_path / "offset", collection_round_offset=1)
    DaggerCollector(VectorEnv(), max_episode_steps=4).collect_into(
        Constant(), Expert(), CollectionRequest(0, 0, 2, 1.0, 71), trainer.dataset
    )
    assert trainer.dataset.view().index["round_index"].unique().tolist() == [0]
    trainer.run(stop_after=1)
    checkpoint = tmp_path / "offset/run/last.pt"
    stored = torch.load(checkpoint, weights_only=True)
    assert stored["contract"]["cfg"]["collection_round_offset"] == 1
    restored = make_trainer(tmp_path / "offset", collection_round_offset=1)
    restored.resume(checkpoint)
    restored.run()
    view = restored.dataset.view()
    assert view.index["round_index"].unique().tolist() == [0, 1, 2, 3]
    for collection_round, policy_version in ((1, 0), (2, 1), (3, 2)):
        mask = view.index["round_index"] == collection_round
        assert view.index["policy_version"][mask].unique().tolist() == [policy_version]
    changed = make_trainer(tmp_path / "offset", collection_round_offset=2)
    with pytest.raises(ValueError, match="recipe"):
        changed.resume(checkpoint)
    assert changed.learner.num_updates == 0


def test_recent_history_sampler_mixes_latest_episodes():
    from embodichain.learning.il.trainer import _RecentHistorySampler

    class _FakeView:
        def __init__(self):
            # 12 episodes, 10 rows each: rounds 0..11, episode_id 0..11
            r = torch.repeat_interleave(torch.arange(12, dtype=torch.long), 10)
            self.index = {"round_index": r, "episode_id": r.clone()}
            self.size = len(r)

    view = _FakeView()
    sampler = _RecentHistorySampler(recent_fraction=0.5, recent_episodes=2)
    gen = torch.Generator(device="cpu").manual_seed(7)
    idx = sampler.sample(view, 32, gen)
    assert idx.shape == (32,)
    # First 16 indices must come exclusively from the newest 2 episodes (rows 100..119)
    assert bool((idx[:16] >= 100).all())
    # Default fraction=0 preserves full range sampling
    zero = _RecentHistorySampler(recent_fraction=0.0, recent_episodes=2)
    idx_all = zero.sample(view, 64, gen)
    assert bool((idx_all < 100).any())
