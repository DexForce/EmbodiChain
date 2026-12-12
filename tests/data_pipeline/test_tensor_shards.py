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
import copy
import torch
import pytest
from embodichain.data_pipeline.datasets.tensor_shards import TensorShardStore


@pytest.mark.parametrize("codec", ["plain", "gzip"])
def test_cache_budget_and_manifest_survive_repeated_owned_reads(tmp_path, codec):
    store = TensorShardStore(tmp_path, shard_bytes=24, cache_bytes=24, codec=codec)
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


@pytest.mark.parametrize("codec", ["plain", "gzip"])
def test_single_row_limit_prevents_oversized_shards(tmp_path, codec):
    store = TensorShardStore(tmp_path, shard_bytes=8, codec=codec)
    with pytest.raises(ValueError, match="row exceeds"):
        store.write({"x": torch.ones(1, 3)}, metadata={})
    assert not list(tmp_path.rglob("*.pt"))


def test_manifest_can_mix_legacy_plain_and_lossless_compressed_shards(tmp_path):
    plain = TensorShardStore(tmp_path, shard_bytes=32)
    original = plain.write({"x": torch.arange(4)}, metadata={})
    assert "codec" not in original[0]
    compressed = TensorShardStore(tmp_path, shard_bytes=32, codec="gzip")
    added = compressed.write({"x": torch.arange(4, 8)}, metadata={})
    identity = compressed.commit((*original, *added))
    reader = TensorShardStore(tmp_path, shard_bytes=32)
    references = reader.manifest(identity)
    actual = torch.cat([reader.read(ref, torch.arange(4))["x"] for ref in references])
    torch.testing.assert_close(actual, torch.arange(8), rtol=0, atol=0)


def test_compressed_digest_and_decoding_bounds_are_checked_before_loading(tmp_path):
    store = TensorShardStore(tmp_path, shard_bytes=64, cache_bytes=0, codec="gzip")
    ref = store.write({"x": torch.zeros(16)}, metadata={})[0]
    too_small = copy.deepcopy(ref)
    too_small["archive_bytes"] = 1
    with pytest.raises(ValueError, match="byte bound"):
        store.read(too_small, torch.tensor([0]))
    too_large = copy.deepcopy(ref)
    too_large["archive_bytes"] = 64 + (1 << 20) + 1
    with pytest.raises(ValueError, match="byte bounds"):
        store.read(too_large, torch.tensor([0]))
    path = tmp_path / "shards" / f"{ref['sha256']}.pt"
    corrupt = bytearray(path.read_bytes())
    corrupt[-1] ^= 1
    path.write_bytes(corrupt)
    with pytest.raises(ValueError, match="content changed"):
        store.read(ref, torch.tensor([0]))
    assert store.resident_bytes == 0
