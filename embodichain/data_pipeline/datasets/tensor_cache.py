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

"""Bounded CPU tensor retention without learning or sampling policy."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
import os
import threading
from typing import Any, Literal

import torch

from embodichain.utils import configclass
from ._tensor_tree import _bytes, _leaves, _map

__all__ = ["TensorCacheCfg", "TensorCacheEntry", "TensorCache"]


@configclass
class TensorCacheCfg:
    """Bound resident tensor payload independently of consumer sampling.

    Args:
        max_bytes: Resident tensor-byte limit; zero disables retention.
        max_entries: Optional entry-count limit, in addition to the byte limit.
        eviction: FIFO retains the newest entries; LRU retains recently read entries.
    """

    max_bytes: int = 256 << 20
    max_entries: int | None = None
    eviction: Literal["fifo", "lru"] = "fifo"


@dataclass(frozen=True)
class TensorCacheEntry:
    """Payload-free identity and dimensions for consumer-selected reads.

    Args:
        key: Immutable caller-scoped identity, including schema/source if needed.
        rows: Number of addressable rows.
        tensor_bytes: Resident tensor payload size, excluding Python metadata.
    """

    key: str
    rows: int
    tensor_bytes: int


class TensorCache:
    """Own a bounded set of immutable CPU tensor trees in one process/thread.

    Args:
        cfg: Capacity and eviction settings, copied at construction.

    Keys must include the consumer's source/schema namespace when sharing a
    cache across sources. No sampling, normalization, schema conversion or
    persistence is implicit. Public writes and reads never alias stored tensors.
    A staging group and returned batches are additional to the resident limit.
    """

    def __init__(self, cfg: TensorCacheCfg | None = None) -> None:
        cfg = (cfg or TensorCacheCfg()).copy()
        cfg.validate()
        if (
            type(cfg.max_bytes) is not int
            or cfg.max_bytes < 0
            or (
                cfg.max_entries is not None
                and (type(cfg.max_entries) is not int or cfg.max_entries < 1)
            )
            or cfg.eviction not in ("fifo", "lru")
        ):
            raise ValueError("Invalid tensor cache capacity or eviction policy")
        self._cfg = cfg
        self._owner = (os.getpid(), threading.get_ident())
        self._entries: OrderedDict[str, tuple[TensorCacheEntry, Any]] = OrderedDict()
        self._resident_bytes = 0
        self._hits = self._misses = self._evictions = self._rejections = 0

    def _require_owner(self) -> None:
        if self._owner != (os.getpid(), threading.get_ident()):
            raise RuntimeError(
                "Tensor cache operations require the creating process/thread"
            )

    @property
    def resident_bytes(self) -> int:
        """Return current tensor payload bytes, excluding metadata and returned copies."""
        self._require_owner()
        return self._resident_bytes

    def entries(self) -> tuple[TensorCacheEntry, ...]:
        """Return immutable entry descriptions in eviction order without copying payloads."""
        self._require_owner()
        return tuple(entry for entry, _ in self._entries.values())

    def stats(self) -> dict[str, int]:
        """Return resident counts and lifetime read/admission counters."""
        self._require_owner()
        return dict(
            entries=len(self._entries),
            resident_bytes=self._resident_bytes,
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            rejected_groups=self._rejections,
        )

    def _describe(self, items: Mapping[str, Any]) -> list[TensorCacheEntry]:
        result = []
        for key, data in items.items():
            if not isinstance(key, str) or not key:
                raise ValueError("Cache keys must be nonempty strings")
            if key in self._entries:
                raise ValueError("An immutable cache key is already resident")
            leaves = _leaves(data)
            if any(
                t.device.type != "cpu" or t.layout != torch.strided or t.ndim == 0
                for t in leaves
            ):
                raise ValueError("Cache entries require batched dense CPU tensors")
            rows = len(leaves[0])
            size = _bytes(data)
            if rows < 1 or size < 1 or any(len(t) != rows for t in leaves):
                raise ValueError("Cache leaves need one common nonempty row axis")
            result.append(TensorCacheEntry(key, rows, size))
        return result

    def _fits(self, entries: list[TensorCacheEntry]) -> bool:
        return sum(e.tensor_bytes for e in entries) <= self._cfg.max_bytes and (
            self._cfg.max_entries is None or len(entries) <= self._cfg.max_entries
        )

    def put(self, key: str, data: Any) -> bool:
        """Snapshot one tensor tree if it fits, evicting older entries as needed.

        Args:
            key: New caller-scoped immutable identity.
            data: Tensor or nested nonempty string-key mapping of CPU tensors.

        Returns:
            False when capacity cannot retain this entry, without changing residents.
        """
        return self.put_many({key: data})

    def put_many(self, items: Mapping[str, Any]) -> bool:
        """Atomically snapshot a group, or leave the resident contents unchanged.

        Args:
            items: New identities and tensor trees. Input tensors remain caller-owned.

        Returns:
            False if the complete group exceeds either capacity limit. Invalid
            trees or duplicate resident keys raise before eviction. Empty groups
            are no-ops. The operation contains no random selection.
        """
        self._require_owner()
        entries = self._describe(items)
        if not self._fits(entries):
            self._rejections += 1
            return False
        owned = {
            key: _map(
                data, lambda t: t.detach().clone(memory_format=torch.contiguous_format)
            )
            for key, data in items.items()
        }
        return self._admit_owned(owned)

    def _admit_owned(self, items: Mapping[str, Any]) -> bool:
        # Only data-layer callers may transfer unaliased tensors here. Keeping
        # this private avoids a second image/shard copy during ODS/disk handoff.
        self._require_owner()
        entries = self._describe(items)
        if not self._fits(entries):
            self._rejections += 1
            return False
        size = sum(e.tensor_bytes for e in entries)
        while self._entries and (
            self._resident_bytes + size > self._cfg.max_bytes
            or (
                self._cfg.max_entries is not None
                and len(self._entries) + len(entries) > self._cfg.max_entries
            )
        ):
            old, _ = self._entries.popitem(last=False)[1]
            self._resident_bytes -= old.tensor_bytes
            self._evictions += 1
        for entry in entries:
            self._entries[entry.key] = (entry, items[entry.key])
        self._resident_bytes += size
        return True

    def _lookup(self, key: str) -> Any | None:
        # Borrowing is confined to trusted data-layer adapters. Public readers
        # below always copy, including slices (which otherwise alias storage).
        self._require_owner()
        item = self._entries.get(key)
        if item is None:
            self._misses += 1
            return None
        self._hits += 1
        if self._cfg.eviction == "lru":
            self._entries.move_to_end(key)
        return item[1]

    def read(self, key: str, indices: torch.Tensor | None = None) -> Any:
        """Copy explicitly selected rows; never choose keys or offsets for the caller.

        Args:
            key: Resident entry identity.
            indices: One-dimensional CPU int64 offsets, preserving order and
                duplicates. None copies the complete entry.

        Returns:
            Owned tensor tree with the selected leading row dimension.

        Raises:
            KeyError: The entry is absent or evicted.
            IndexError: An offset is outside the entry.
        """
        self._require_owner()
        if indices is not None and (
            not isinstance(indices, torch.Tensor)
            or indices.device.type != "cpu"
            or indices.dtype != torch.long
            or indices.ndim != 1
        ):
            raise ValueError("Expected one-dimensional CPU int64 indices")
        data = self._lookup(key)
        if data is None:
            raise KeyError(key)
        if indices is None:
            return _map(data, lambda t: t.clone())
        rows = self._entries[key][0].rows
        if len(indices) and (int(indices.min()) < 0 or int(indices.max()) >= rows):
            raise IndexError("Cache row outside its declared range")
        return _map(data, lambda t: t[indices])

    def clear(self) -> None:
        """Drop resident payloads; retain lifetime counters and external archives."""
        self._require_owner()
        self._entries.clear()
        self._resident_bytes = 0
