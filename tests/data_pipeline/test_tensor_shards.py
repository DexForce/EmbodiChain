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

"""Owned reads, bounded cache storage and immutable recovery manifests."""

from __future__ import annotations
import torch
import pytest
from embodichain.data_pipeline.datasets.tensor_shards import TensorShardStore


def test_cache_budget_and_manifest_survive_repeated_owned_reads(tmp_path):
    store = TensorShardStore(tmp_path, shard_bytes=24, cache_bytes=24)
    data = {"x": torch.arange(12, dtype=torch.float32).reshape(4, 3)}
    refs = store.write(data, metadata={"units": "m"}, index_fields=())
    assert [r["rows"] for r in refs] == [2, 2]
    identity = store.commit(refs)
    for i in (0, 1, 0):
        row = store.read(refs[i], torch.tensor([1, 0]))
        torch.testing.assert_close(row["x"], data["x"][2 * i : 2 * i + 2].flip(0))
        row["x"].zero_()
        assert store.resident_bytes == 24
    restored = TensorShardStore(tmp_path, shard_bytes=24, cache_bytes=0)
    assert restored.manifest(identity) == refs
    torch.testing.assert_close(
        restored.read(refs[0], torch.tensor([0]))["x"], data["x"][:1]
    )


def test_single_row_limit_prevents_oversized_shards(tmp_path):
    store = TensorShardStore(tmp_path, shard_bytes=8)
    with pytest.raises(ValueError, match="row exceeds"):
        store.write({"x": torch.ones(1, 3)}, metadata={})
    assert not list(tmp_path.rglob("*.pt"))
