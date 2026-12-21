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

"""Backend equivalence through real ODS publication and acknowledgement methods."""

from __future__ import annotations

import copy
import json
import torch
import pytest
from tensordict import TensorDict

from embodichain.data_pipeline.engine import (
    OnlineDataEngine,
    OnlineDataEngineCfg,
    OnlineDataEngineState,
)
from embodichain.data_pipeline.datasets.sequence import DataUnavailableError
from embodichain.learning.il import (
    CollectionRequest,
    DaggerCollector,
    DaggerDataset,
    TorchPolicyAdapter,
    StreamingDaggerCfg,
    StreamingDaggerTrainer,
)
from embodichain.learning.il.ods import (
    ODSDaggerCollector,
    dagger_record_spec,
    fill_dagger_group,
)
from test_standard_dagger import VectorEnv, Expert, make_trainer
from embodichain.learning.il.phases import DaggerPhaseCfg, DaggerPhaseController


class WorkerEnv(VectorEnv):
    rollout_buffer = None

    @property
    def unwrapped(self):
        return self


def worker_factory(env, state, options):
    if options.get("nonlinear"):
        model = torch.nn.Sequential(
            torch.nn.Linear(1, 8),
            torch.nn.Tanh(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(8, 1),
        )
    else:
        model = torch.nn.Linear(1, 1)
    model.load_state_dict(state)
    if not hasattr(env, "_test_collector"):
        env._test_collector = DaggerCollector(env, max_episode_steps=4)
    return (
        env._test_collector,
        TorchPolicyAdapter(model),
        Expert(),
    )


class MemoryEngine(OnlineDataEngine):
    """Only physical creation/process dispatch are replaced; publication logic is real."""

    def _create_buffer(self):
        shape = (self.cfg.buffer_size, self.cfg.max_episode_steps)
        data = dict(
            valid=torch.zeros(shape, dtype=torch.bool),
            continuity_id=torch.full(shape, -1, dtype=torch.long),
            actions=torch.zeros((*shape, 1)),
            obs=torch.zeros((*shape, 1)),
        )
        for key, spec in (self.cfg.payload_fields or {}).items():
            data[key] = torch.zeros(
                (*shape, *spec["shape"]), dtype=getattr(torch, spec["dtype"])
            )
        return TensorDict(data, batch_size=shape, device="cpu")

    def start(self):
        self.env = WorkerEnv()
        self._progress.values[0] = 1
        self._fill(1)
        self._set_state(OnlineDataEngineState.READY)

    def check_health(self):
        self._require_state(OnlineDataEngineState.READY, "test health")

    def _fill(self, generation):
        width = self._gym_num_envs
        start = ((generation - 1) * width) % self.buffer_size
        self._lock_index[:] = [start, start + width]
        block = self.shared_buffer[start : start + width]
        result = fill_dagger_group(
            self.env,
            buffer=block,
            generation=generation,
            should_stop=lambda: False,
            context=self.cfg.producer_context,
        )
        result.validate(block)
        self._progress.values[1] = generation
        self._progress.values[2] += width
        self._lock_index[:] = [-1, -1]

    def try_refill_group(self):
        generation = super().try_refill_group()
        if generation is not None and generation > self._progress.values[1]:
            self._fill(generation)
        return generation

    def stop(self):
        self._set_state(OnlineDataEngineState.STOPPED)


@pytest.fixture
def backend_factory(tmp_path, monkeypatch):
    import embodichain.data_pipeline.engine as engine_package

    monkeypatch.setattr(engine_package, "OnlineDataEngine", MemoryEngine)

    def build(dataset, *, nonlinear=False):
        cfg = OnlineDataEngineCfg(
            gym_config={"num_envs": 2, "max_episode_steps": 4},
            buffer_size=4,
            max_episode_steps=4,
            state_dim=1,
            action_dim=1,
        )
        return ODSDaggerCollector(
            cfg,
            dataset,
            tmp_path / "snapshots",
            worker_factory=f"{__name__}:worker_factory",
            record_spec=dagger_record_spec({"shape": [1], "dtype": "float32"}, (1,)),
            factory_options={"nonlinear": nonlinear},
            copy_frames=1,
        )

    return build


def test_standard_collection_larger_than_ring_matches_local_records(
    tmp_path, backend_factory
):
    torch.manual_seed(11)
    model = torch.nn.Linear(1, 1)
    policy = TorchPolicyAdapter(model)
    local = DaggerDataset(
        tmp_path / "local", schema={"action": "delta"}, shard_bytes=1024
    )
    remote = DaggerDataset(
        tmp_path / "remote", schema={"action": "delta"}, shard_bytes=1024
    )
    request = CollectionRequest(0, 0, 12, 0.5, 17)
    DaggerCollector(VectorEnv(), max_episode_steps=4).collect_into(
        policy, Expert(), request, local
    )
    backend = backend_factory(remote)
    try:
        backend.collect_into(
            TorchPolicyAdapter(copy.deepcopy(model)), Expert(), request, remote
        )
        assert backend.engine.get_flow_status()["completed_generation"] == 6
        left, right = local.view(), remote.view()
        assert left.size == right.size
        indices = torch.arange(left.size)
        for key, value in left.read(indices).items():
            torch.testing.assert_close(value, right.read(indices)[key], rtol=0, atol=0)
        assert not any(backend.engine._group_counts)
    finally:
        backend.close()


def test_consumer_ack_is_idempotent_while_resident_and_rejects_stale_generation(
    tmp_path, backend_factory
):
    data = DaggerDataset(tmp_path / "data", schema={"action": "delta"})
    backend = backend_factory(data)
    model = TorchPolicyAdapter(torch.nn.Linear(1, 1))
    try:
        backend.begin(model, Expert(), CollectionRequest(0, 0, 6, 0, 8))
        first = backend.poll(wait=True)
        second = backend.poll(wait=True)
        assert backend.poll(wait=True) is None  # both groups still consumer-owned
        backend.engine.acknowledge_group(first["generation"])
        backend.engine.acknowledge_group(first["generation"])
        third = backend.poll(wait=True)
        assert third["generation"] == 3
        with pytest.raises(DataUnavailableError, match="released"):
            backend.engine.acknowledge_group(1)
        snapshot = backend.engine.snapshot_group(
            2, ["valid"], rows=slice(0, 1), frames=slice(1, 2)
        )
        assert snapshot.batch_size == torch.Size([1, 1])
    finally:
        backend.close()


def test_archive_failure_never_authorizes_slot_replacement(
    tmp_path, backend_factory, monkeypatch
):
    data = DaggerDataset(tmp_path / "data", schema={"action": "delta"})
    backend = backend_factory(data)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(data, "commit", fail)
    try:
        with pytest.raises(OSError, match="disk full"):
            backend.collect_into(
                TorchPolicyAdapter(torch.nn.Linear(1, 1)),
                Expert(),
                CollectionRequest(0, 0, 2, 1, 1),
                data,
            )
        assert not backend.engine._group_acknowledged
    finally:
        backend.close()


def test_local_and_ods_training_updates_match(tmp_path, backend_factory):
    local = make_trainer(tmp_path / "local")
    local.cfg.episodes_per_round = 4
    local.run()
    remote = make_trainer(tmp_path / "remote")
    remote.cfg.episodes_per_round = 4
    remote.collector = backend_factory(remote.dataset, nonlinear=True)
    remote.run()
    assert local.history == remote.history
    for key, value in local.learner.model.state_dict().items():
        torch.testing.assert_close(
            value, remote.learner.model.state_dict()[key], rtol=0, atol=0
        )
    events = [
        json.loads(line)
        for line in (tmp_path / "snapshots/events.jsonl").read_text().splitlines()
    ]
    labels = [
        json.loads(line)
        for line in (tmp_path / "snapshots/label_events.jsonl").read_text().splitlines()
    ]
    assert {e["event"] for e in events} == {"snapshot", "archived", "first_update"}
    ready = {
        (episode, frame): e["monotonic_ns"]
        for e in labels
        for episode, frame in zip(e["episode_ids"], e["frame_indices"])
    }
    assert len(ready) == sum(len(event["episode_ids"]) for event in labels)
    first_updates = [e for e in events if e["event"] == "first_update"]
    seen = set()
    for e in first_updates:
        for sample_id in e["sample_ids"]:
            key = tuple(sample_id)
            assert key not in seen
            assert e["monotonic_ns"] >= ready[key]
            seen.add(key)


def test_streaming_variant_archives_and_closes_its_worker(tmp_path, backend_factory):
    trainer = make_trainer(tmp_path / "learner")
    backend = backend_factory(trainer.dataset, nonlinear=True)
    stream = StreamingDaggerTrainer(
        StreamingDaggerCfg(total_updates=9, max_updates_per_snapshot=3, batch_size=4),
        backend,
        Expert(),
        trainer.learner,
        tmp_path / "stream",
    )
    result = stream.run()
    assert result["updates"] == 9 and result["snapshots"] == 3
    assert result["samples"] == 15
    assert backend.engine is None
    state = torch.load(result["checkpoint"], weights_only=True)
    assert state["kind"] == "streaming-dagger-warm-start-v1"
    assert state["expert_id"] == Expert.expert_id


def test_streaming_setup_failure_closes_producer_and_preserves_error(tmp_path):
    from unittest.mock import Mock

    trainer = make_trainer(tmp_path / "learner")
    backend = Mock()
    backend.close.side_effect = RuntimeError("worker close failed")
    stream = StreamingDaggerTrainer(
        StreamingDaggerCfg(total_updates=2, max_updates_per_snapshot=1, batch_size=2),
        backend,
        Expert(),
        trainer.learner,
        tmp_path,
    )
    with pytest.raises(FileExistsError) as caught:
        stream.run()
    backend.close.assert_called_once_with()
    assert "worker close failed" in caught.value.__notes__[0]


def test_streaming_refreshes_at_update_activation_before_snapshot_age_bound(
    tmp_path, backend_factory
):
    trainer = make_trainer(tmp_path / "learner")
    backend = backend_factory(trainer.dataset, nonlinear=True)
    phase = DaggerPhaseController(
        DaggerPhaseCfg(
            total_updates=5, warmup_updates=2, beta_kind="constant", beta_start=0.0
        )
    )
    phase.finish_bootstrap()
    stream = StreamingDaggerTrainer(
        StreamingDaggerCfg(total_updates=5, max_updates_per_snapshot=10, batch_size=4),
        backend,
        Expert(),
        trainer.learner,
        tmp_path / "stream-phase",
        phase_controller=phase,
    )
    result = stream.run()
    snapshots = [
        json.loads(line)
        for line in (tmp_path / "snapshots/events.jsonl").read_text().splitlines()
        if json.loads(line)["event"] == "snapshot"
    ]
    assert [event["policy_version"] for event in snapshots] == [0, 1]
    view = trainer.dataset.view()
    records = view.read(torch.arange(view.size))
    assert records["control_source"][records["policy_version"] == 0].all()
    assert not records["control_source"][records["policy_version"] == 1].any()
    assert result["snapshots"] == 2
    state = torch.load(result["checkpoint"], weights_only=True)
    assert state["training_states"]["dagger_phase"]["successful_updates"] == 5
    assert phase.state_dict()["policy_version"] == 1
    assert backend.engine is None


@pytest.mark.parametrize("drain", [False, True])
def test_completion_drain_archives_last_requested_group_without_extra_updates(
    tmp_path, backend_factory, monkeypatch, drain
):
    trainer = make_trainer(tmp_path / "learner")
    DaggerCollector(VectorEnv(), max_episode_steps=4).collect_into(
        TorchPolicyAdapter(copy.deepcopy(trainer.learner.model)),
        Expert(),
        CollectionRequest(0, 0, 2, 1.0, 71),
        trainer.dataset,
    )
    bootstrap_size = trainer.dataset.view().size
    backend = backend_factory(trainer.dataset, nonlinear=True)
    original_poll, original_ack = backend.poll, backend.acknowledge
    acknowledgements = []

    def delayed_poll(*, wait=False):
        return original_poll(wait=True) if wait else None

    def acknowledge(generation):
        original_ack(generation)
        acknowledgements.append(generation)

    monkeypatch.setattr(backend, "poll", delayed_poll)
    monkeypatch.setattr(backend, "acknowledge", acknowledge)
    stream = StreamingDaggerTrainer(
        StreamingDaggerCfg(
            total_updates=3,
            max_updates_per_snapshot=10,
            batch_size=4,
            drain_pending_on_completion=drain,
        ),
        backend,
        Expert(),
        trainer.learner,
        tmp_path / "stream-drain",
    )
    result = stream.run()
    assert result["updates"] == trainer.learner.num_updates == 3
    assert result["snapshots"] == 1
    assert result["samples"] == bootstrap_size + (5 if drain else 0)
    assert acknowledgements == ([1] if drain else [])
    state = torch.load(result["checkpoint"], weights_only=True)
    if drain:
        assert state["completion_drain"] == {"generations": [1], "samples_added": 5}
    assert backend.engine is None


def test_ods_dagger_collector_prunes_superseded_snapshots(tmp_path: Path) -> None:
    from types import SimpleNamespace

    class _DummyEngine:
        resolved_gym_config = {"num_envs": 1}

        def start(self) -> None:
            pass

    ds = DaggerDataset(tmp_path / "ds", schema={"task": "unit"}, encoder_id="enc-1")
    cfg = OnlineDataEngineCfg(
        buffer_size=2, max_episode_steps=4, state_dim=2, action_dim=1
    )
    adapter = ODSDaggerCollector(
        cfg,
        ds,
        tmp_path / "transport",
        worker_factory="unused:factory",
        record_spec=dagger_record_spec(
            {"state": {"shape": (2,), "dtype": "float32"}}, (1,)
        ),
        retain_snapshots=2,
    )
    adapter.engine = _DummyEngine()
    policy = SimpleNamespace(model=torch.nn.Linear(2, 1))
    expert = SimpleNamespace(expert_id="exp-1")
    for r in range(4):
        adapter._remaining = 0
        adapter.begin(policy, expert, CollectionRequest(r, r, 1, 1.0, r))
    remaining = sorted(p.name for p in (tmp_path / "transport").glob("policy_*.pt"))
    assert remaining == ["policy_2.pt", "policy_3.pt"]
