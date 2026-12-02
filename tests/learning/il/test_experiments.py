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

"""Experimental distributions and successful-label coverage have independent oracles."""

from __future__ import annotations
import torch
import pytest

from embodichain.learning.il import (
    DaggerCollector,
    CollectionRequest,
    DaggerDataset,
    StageReplayCfg,
    StageReplayPolicy,
    CoverageReleaseCfg,
    CoverageReleaseLedger,
)
from test_standard_dagger import VectorEnv, Constant, Expert


def source(tmp_path):
    data = DaggerDataset(tmp_path, schema={"action": "delta"})
    for index in range(2):
        for record in DaggerCollector(VectorEnv(), max_episode_steps=4).collect(
            Constant(), Expert(), CollectionRequest(index, index, 2, 0, index)
        ):
            record["stage_id"] = record["episode_id"] % 2
            data.append(record)
    return data.view()


def test_disabled_replay_is_identical_to_uniform_and_calibrated_gap_has_floor(tmp_path):
    view = source(tmp_path)
    policy = StageReplayPolicy()
    expected = torch.randint(
        view.size, (32,), generator=torch.Generator().manual_seed(81)
    )
    actual = policy.sample_indices(view, 32, torch.Generator().manual_seed(81))
    assert torch.equal(expected, actual)
    policy = StageReplayPolicy(StageReplayCfg(enabled=True))
    policy.calibrate({0: (10, 10), 1: (0, 10)})
    assert dict(policy.collection_probabilities(view)) == pytest.approx(
        {0: 0.1, 1: 0.9}
    )
    indices = policy.sample_indices(view, 4000, torch.Generator().manual_seed(12))
    stages = view.index["stage_id"][indices]
    # The declared 50% gap mixture must shift mass toward stage 1.
    assert float((stages == 1).float().mean()) > 0.68
    checkpoint = policy.state_dict()
    restored = StageReplayPolicy(StageReplayCfg(enabled=True))
    restored.load_state_dict(checkpoint)
    assert restored.collection_probabilities(view) == policy.collection_probabilities(
        view
    )


def test_repeated_draws_do_not_satisfy_unique_coverage_and_abort_is_not_committed():
    ledger = CoverageReleaseLedger(
        CoverageReleaseCfg(enabled=True, target_anchors=2, max_resident_updates=4)
    )
    ledger.register(1, {7: [4, 5], 8: [0]}, archived_manifest="durable", update=0)
    repeated = dict(
        episode_id=torch.tensor([7, 7, 8]),
        frame_index=torch.tensor([4, 4, 0]),
        label_valid=torch.tensor([[True, False], [True, True], [True, False]]),
    )
    ledger.commit(repeated, update=1)
    assert not ledger.ready(1, update=1)
    with pytest.raises(ValueError, match="only once"):
        ledger.commit(repeated, update=1)
    ledger.commit(
        dict(
            episode_id=torch.tensor([7]),
            frame_index=torch.tensor([5]),
            label_valid=torch.tensor([[True, True]]),
        ),
        update=2,
    )
    assert ledger.ready(1, update=2)
    receipt = ledger.release(1, update=2)
    assert receipt["unique_anchors"] == {7: 2, 8: 1}
    assert receipt["committed_draws"] == 4
    assert receipt["action_targets"] == 6
    assert receipt["unmet_coverage"] == {7: 0, 8: 0}


def test_residency_bound_records_unmet_coverage_without_dropping_archive():
    ledger = CoverageReleaseLedger(
        CoverageReleaseCfg(enabled=True, target_anchors=32, max_resident_updates=3)
    )
    ledger.register(2, {9: [1, 2]}, archived_manifest="manifest", update=7)
    assert not ledger.ready(2, update=9)
    assert ledger.ready(2, update=10)
    receipt = ledger.release(2, update=10)
    assert receipt["manifest"] == "manifest"
    assert receipt["unmet_coverage"] == {9: 2}


def test_absent_positive_demand_stage_falls_back_to_history(tmp_path):
    view = source(tmp_path)
    view.index["stage_id"].zero_()
    policy = StageReplayPolicy(StageReplayCfg(enabled=True, exploration=0))
    policy.calibrate({0: (1, 1), 1: (0, 1)})
    assert dict(policy.collection_probabilities(view)) == {0: 0, 1: 1}
    samples = policy.sample_indices(view, 32, torch.Generator().manual_seed(1))
    assert samples.shape == (32,)
    assert 0 <= int(samples.min()) <= int(samples.max()) < view.size
