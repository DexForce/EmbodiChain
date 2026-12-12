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

"""Cumulative frame-uniform DAgger data over immutable tensor shards."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
import json
from pathlib import Path
from typing import Any, Literal
import torch

from embodichain.data_pipeline.datasets.tensor_shards import (
    TensorShardStore,
    _bytes,
    _map,
    _leaves,
)
from embodichain.learning.sl import SupervisedBatch

__all__ = ["DaggerDataset", "DaggerDataView", "single_step_batch"]

_INDEX_FIELDS = (
    "round_index",
    "collection_index",
    "episode_id",
    "frame_index",
    "stage_id",
    "source_kind",
    "policy_version",
)


def _cat(trees: Sequence[Any]) -> Any:
    if isinstance(trees[0], torch.Tensor):
        return torch.cat(list(trees), dim=0)
    return {k: _cat([tree[k] for tree in trees]) for k in trees[0]}


def single_step_batch(record: Mapping[str, Any]) -> SupervisedBatch:
    """Encode current expert labels without using future student-state labels.

    Args:
        record: Stored pre-action observations and explicit expert targets.

    Returns:
        Supervised batch retaining sample and collection metadata.
    """
    return SupervisedBatch(
        record["obs"],
        record["targets"][:, 0],
        {"valid": record["label_valid"][:, 0]},
        {k: v for k, v in record.items() if k not in ("obs", "targets")},
    )


class DaggerDataView:
    """A frozen cumulative dataset independent of cache residency.

    Args:
        store: Bounded tensor shard reader.
        references: Immutable ordered shard references.
        encoder: Explicit model-specific supervision transform.
        encoder_id: Versioned transform identity.
    """

    def __init__(
        self,
        store: TensorShardStore,
        references: Sequence[Mapping[str, Any]],
        encoder: Callable[[Mapping[str, Any]], SupervisedBatch] = single_step_batch,
        encoder_id: str = "dagger-step-v1",
    ) -> None:
        self.store, self.encoder, self.encoder_id = store, encoder, encoder_id
        self._refs = copy.deepcopy(tuple(references))
        self._ends = torch.tensor(
            [r["rows"] for r in self._refs], dtype=torch.long, device="cpu"
        ).cumsum(0)
        self.size = int(self._ends[-1]) if len(self._ends) else 0
        self.index = {
            key: torch.tensor(
                [v for r in self._refs for v in r["index"][key]],
                dtype=torch.long,
                device="cpu",
            )
            for key in _INDEX_FIELDS
        }
        # Transport may publish completed episodes in a different order.
        # Preserve the collector's canonical order independently of shard layout.
        order = torch.argsort(self.index["collection_index"], stable=True)
        self._order = order[
            torch.argsort(self.index["round_index"][order], stable=True)
        ]
        keys = torch.stack(
            (self.index["round_index"], self.index["collection_index"]), 1
        )[self._order]
        if len(keys) > 1 and (keys[1:] == keys[:-1]).all(1).any():
            raise ValueError("Duplicate DAgger collection identity")
        self.index = {k: v[self._order] for k, v in self.index.items()}

    def read(self, indices: torch.Tensor) -> dict[str, Any]:
        """Read owned records by stable global frame index.

        Args:
            indices: Nonempty one-dimensional CPU int64 sample indices.

        Returns:
            Records in exactly the requested order.
        """
        if (
            indices.dtype != torch.long
            or indices.device.type != "cpu"
            or indices.ndim != 1
            or not len(indices)
            or int(indices.min()) < 0
            or int(indices.max()) >= self.size
        ):
            raise ValueError("Sample indices outside the frozen dataset")
        physical = self._order[indices]
        groups = torch.searchsorted(self._ends, physical, right=True)
        parts, positions = [], []
        for group in groups.unique(sorted=True).tolist():
            pos = (groups == group).nonzero().flatten()
            start = int(self._ends[group - 1]) if group else 0
            parts.append(self.store.read(self._refs[group], physical[pos] - start))
            positions.append(pos)
        order = torch.cat(positions).argsort()
        result = _map(_cat(parts), lambda t: t[order])
        result["sample_index"] = indices.clone()
        return result

    def sample(self, batch_size: int, *, generator: torch.Generator) -> SupervisedBatch:
        """Sample uniformly over all accumulated labels, with replacement.

        Args:
            batch_size: Positive number of anchors.
            generator: Caller-owned CPU generator.

        Returns:
            Owned model-specific supervised batch.
        """
        if type(batch_size) is not int or batch_size < 1 or not self.size:
            raise ValueError("A positive batch and a nonempty dataset are required")
        return self.encoder(
            self.read(
                torch.randint(
                    self.size, (batch_size,), generator=generator, device="cpu"
                )
            )
        )


class DaggerDataset:
    """Append full history with bounded staging and independent frozen views.

    Args:
        root: Persistent dataset directory.
        schema: JSON action, observation, timing, normalization and expert contract.
        cache_bytes: Maximum resident read cache.
        shard_bytes: Maximum tensor shard and staging payload.
        encoder: Explicit conversion to a supervised batch.
        encoder_id: Versioned encoding contract, saved in every shard manifest.
        codec: Plain or opt-in lossless gzip shard storage. Compression changes
            storage only; it never changes historical sample eligibility.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        schema: Mapping[str, Any],
        cache_bytes: int = 256 << 20,
        shard_bytes: int = 64 << 20,
        encoder: Callable[[Mapping[str, Any]], SupervisedBatch] = single_step_batch,
        encoder_id: str = "dagger-step-v1",
        codec: Literal["plain", "gzip"] = "plain",
    ) -> None:
        if not encoder_id or not schema:
            raise ValueError("Dataset requires an explicit schema and encoder identity")
        self.store = TensorShardStore(
            root, cache_bytes=cache_bytes, shard_bytes=shard_bytes, codec=codec
        )
        self.schema, self.encoder, self.encoder_id = (
            json.loads(json.dumps(dict(schema), sort_keys=True, allow_nan=False)),
            encoder,
            encoder_id,
        )
        self._refs: list[dict[str, Any]] = []
        self._pending: list[Mapping[str, Any]] = []
        self._pending_bytes = 0
        self._layout: Any = None

    def append(self, record: Mapping[str, Any]) -> None:
        """Stage owned labelled records, flushing before the byte limit.

        Args:
            record: CPU tensor tree with explicit targets and label_valid.
        """
        if (
            record["label_valid"].dtype != torch.bool
            or record["label_valid"].ndim != 2
            or not record["label_valid"].numel()
            or not record["label_valid"][:, 0].all()
        ):
            raise ValueError("Only labelled anchors may enter the DAgger dataset")
        if (
            record["targets"].shape[:2] != record["label_valid"].shape
            or not torch.isfinite(record["targets"][record["label_valid"]]).all()
        ):
            raise ValueError("Targets and supervision masks disagree")
        layout = self.store._layout(record)
        if self._layout is not None and layout != self._layout:
            raise ValueError("Dagger record layout changed within one dataset")
        count = len(record["label_valid"])
        if any(t.ndim == 0 or len(t) != count for t in _leaves(record)):
            raise ValueError("Record tensors must share a sample axis")
        size = _bytes(record)
        if size // count > self.store.shard_bytes:
            raise ValueError("One tensor row exceeds the shard byte budget")
        if self._pending_bytes + size > self.store.shard_bytes:
            self._flush()
        self._layout = layout
        if size >= self.store.shard_bytes:
            width = max(1, self.store.shard_bytes // (size // count))
            for start in range(0, count, width):
                piece = _map(record, lambda t: t[start : start + width].detach().cpu())
                self._refs.extend(
                    self.store.write(
                        piece, metadata=self._metadata(), index_fields=_INDEX_FIELDS
                    )
                )
        else:
            owned = _map(record, lambda t: t.detach().cpu().clone())
            self._pending.append(owned)
            self._pending_bytes += size

    def _metadata(self) -> dict[str, Any]:
        return {"schema": self.schema, "encoder_id": self.encoder_id}

    def _flush(self) -> None:
        if self._pending:
            refs = self.store.write(
                _cat(self._pending),
                metadata=self._metadata(),
                index_fields=_INDEX_FIELDS,
            )
            self._refs.extend(refs)
            self._pending.clear()
            self._pending_bytes = 0

    def view(self) -> DaggerDataView:
        """Return a frozen view including all successfully appended records.

        Returns:
            An independently indexed cumulative training source.
        """
        self._flush()
        return DaggerDataView(self.store, self._refs, self.encoder, self.encoder_id)

    def commit(self) -> str:
        """Persist the full data manifest before a trainer checkpoint or ODS acknowledgement.

        Returns:
            Content identity of the cumulative manifest.
        """
        self._flush()
        return self.store.commit(self._refs)

    def validate_manifest(self, identity: str) -> tuple[dict[str, Any], ...]:
        """Check a recovery candidate without changing the current dataset.

        Args:
            identity: Manifest digest from a committed trainer boundary.

        Returns:
            Validated ordered references.
        """
        refs = self.store.manifest(identity)
        if any(r["metadata"] != self._metadata() for r in refs):
            raise ValueError("Dataset schema or encoder differs from the checkpoint")
        if refs and any(r["layout"] != refs[0]["layout"] for r in refs):
            raise ValueError("Manifest contains incompatible record layouts")
        return refs

    def restore(self, identity: str) -> None:
        """Restore a committed view; unreferenced shards remain recoverable on disk.

        Args:
            identity: Previously committed data manifest.
        """
        refs = self.validate_manifest(identity)
        self._refs = list(refs)
        self._pending.clear()
        self._pending_bytes = 0
        self._layout = refs[0]["layout"] if refs else None
        self.store.clear_cache()
