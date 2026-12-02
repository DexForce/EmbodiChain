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

"""Ownership, capacity and explicit indexed reads of the common tensor cache."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import pytest
import torch

from embodichain.data_pipeline.datasets import TensorCache, TensorCacheCfg


@pytest.mark.parametrize(
    "eviction,remaining", [("fifo", ("b", "c")), ("lru", ("a", "c"))]
)
def test_byte_eviction_and_indexed_reads_preserve_owned_snapshots(eviction, remaining):
    # Each two-row float32 entry costs 8 bytes; exactly two can remain resident.
    cfg = TensorCacheCfg(max_bytes=16, eviction=eviction)
    cache = TensorCache(cfg)
    cfg.max_bytes = 0  # the cache keeps an independent configuration
    source = torch.arange(4.0)[::2]  # a view must not retain the backing storage
    assert cache.put("a", {"obs": {"x": source}})
    source.zero_()
    assert cache.put("b", {"x": torch.ones(2)})
    indices = torch.tensor([1, 0, 1])
    copied = cache.read("a", indices)
    assert copied["obs"]["x"].tolist() == [2, 0, 2]
    copied["obs"]["x"].zero_()
    assert cache.put("c", torch.ones(2))
    assert tuple(e.key for e in cache.entries()) == remaining
    assert cache.resident_bytes == 16
    assert cache.stats()["evictions"] == 1
    with pytest.raises(KeyError):
        cache.read("a" if eviction == "fifo" else "b")
    if eviction == "lru":
        assert cache.read("a")["obs"]["x"].tolist() == [0, 2]
    cache.clear()
    assert cache.entries() == () and cache.resident_bytes == 0


def test_atomic_admission_and_entry_count_limit():
    cache = TensorCache(TensorCacheCfg(max_bytes=16, max_entries=2))
    cache.put("old", torch.tensor([7.0]))
    assert not cache.put_many({"a": torch.ones(3), "b": torch.ones(3)})
    assert not cache.put_many({str(i): torch.ones(1) for i in range(3)})
    with pytest.raises(ValueError, match="common"):
        cache.put_many(
            {"a": torch.ones(1), "b": {"x": torch.ones(2), "y": torch.ones(3)}}
        )
    with pytest.raises(ValueError, match="already resident"):
        cache.put("old", torch.tensor([99.0]))
    assert cache.read("old").tolist() == [7]
    assert cache.put_many({"a": torch.ones(1), "b": torch.ones(1)})
    assert [e.key for e in cache.entries()] == ["a", "b"]
    assert cache.resident_bytes == 8


def test_disabled_cache_and_row_bounds():
    disabled = TensorCache(TensorCacheCfg(max_bytes=0))
    assert not disabled.put("x", torch.ones(1))
    assert disabled.resident_bytes == 0
    cache = TensorCache()
    cache.put("x", torch.tensor([[2.0], [3.0]]))
    assert cache.read("x", torch.empty(0, dtype=torch.long)).shape == (0, 1)
    with pytest.raises(IndexError):
        cache.read("x", torch.tensor([-1]))
    with pytest.raises(ValueError, match="int64"):
        cache.read("x", torch.tensor([0.0]))
    with ThreadPoolExecutor(max_workers=1) as worker:
        with pytest.raises(RuntimeError, match="creating process/thread"):
            worker.submit(cache.read, "x").result()
