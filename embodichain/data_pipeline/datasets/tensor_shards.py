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

"""Immutable CPU tensor shards with explicit manifests and a byte-bounded cache."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Literal
import torch

from ._tensor_tree import _map, _leaves, _bytes
from .tensor_cache import TensorCache, TensorCacheCfg

__all__ = ["TensorShardStore"]

_ARCHIVE_OVERHEAD_BYTES = 1 << 20


def _json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write(path: Path, writer: Callable[[Any], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        Path(name).unlink(missing_ok=True)


class TensorShardStore:
    """Persist immutable tensor trees without learning or simulation dependencies.

    Args:
        root: Directory for shards and content-addressed manifests.
        cache_bytes: Maximum cached tensor bytes; zero disables caching.
        shard_bytes: Maximum tensor payload per shard, including a single row.
        codec: Plain Torch archives or opt-in lossless gzip level one. Codec
            identity is recorded per shard; readers accept both and legacy refs.

    Reads return owned tensors. Working memory includes the bounded cache, one
    loaded shard and the requested batch. Compressed cache misses additionally
    decode one archive bounded by shard_bytes plus 1 MiB of serialization metadata.
    Caller-owned staging is additional.
    Trusted local Torch archives are loaded with weights_only=True.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        cache_bytes: int = 256 << 20,
        shard_bytes: int = 64 << 20,
        codec: Literal["plain", "gzip"] = "plain",
    ) -> None:
        if (
            type(cache_bytes) is not int
            or cache_bytes < 0
            or type(shard_bytes) is not int
            or shard_bytes < 1
            or codec not in ("plain", "gzip")
        ):
            raise ValueError(
                "Specify a nonnegative cache and positive shard byte budget"
            )
        self.root = Path(root).resolve()
        self.cache_bytes, self.shard_bytes = cache_bytes, shard_bytes
        self.codec = codec
        self._cache = TensorCache(TensorCacheCfg(max_bytes=cache_bytes, eviction="lru"))

    def write(
        self,
        data: Mapping[str, Any],
        *,
        metadata: Mapping[str, Any],
        index_fields: Sequence[str] = (),
    ) -> tuple[dict[str, Any], ...]:
        """Write immutable shards without publishing a dataset manifest.

        Args:
            data: CPU tensor tree with a common nonempty leading sample axis.
            metadata: JSON metadata associated with every resulting shard.
            index_fields: Scalar integer columns retained in the manifest for indexing.

        Returns:
            Owned shard references suitable for commit.
        """
        leaves = _leaves(data)
        if any(t.device.type != "cpu" or t.ndim == 0 for t in leaves):
            raise ValueError("Shards require batched CPU tensors")
        count = len(leaves[0])
        if count < 1 or any(len(t) != count for t in leaves):
            raise ValueError("Tensor leaves require a common nonempty sample axis")
        meta = json.loads(_json(dict(metadata)))
        for key in index_fields:
            if (
                key not in data
                or not isinstance(data[key], torch.Tensor)
                or data[key].shape != (count,)
                or data[key].dtype != torch.long
            ):
                raise ValueError("Index columns must be scalar int64 tensors")
        row_bytes = _bytes(data) // count
        if row_bytes < 1 or row_bytes > self.shard_bytes:
            raise ValueError("One tensor row exceeds the shard byte budget")
        layout, refs = self._layout(data), []
        width = max(1, self.shard_bytes // row_bytes)
        for start in range(0, count, width):
            owned = _map(
                data, lambda t: t[start : start + width].detach().clone().contiguous()
            )
            directory = self.root / "shards"
            directory.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix=".pending-", dir=directory)
            archive_bytes: int | None = None
            try:
                with os.fdopen(fd, "wb") as stream:
                    if self.codec == "gzip":
                        with gzip.GzipFile(
                            filename="",
                            fileobj=stream,
                            mode="wb",
                            compresslevel=1,
                            mtime=0,
                        ) as encoded:
                            torch.save(owned, encoded)
                            archive_bytes = encoded.tell()
                        if archive_bytes > self.shard_bytes + _ARCHIVE_OVERHEAD_BYTES:
                            raise ValueError(
                                "Tensor archive serialization overhead exceeds the decoding limit"
                            )
                    else:
                        torch.save(owned, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                digest = _hash(Path(name))
                os.replace(name, directory / f"{digest}.pt")
                fd = os.open(directory, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            finally:
                Path(name).unlink(missing_ok=True)
            reference = dict(
                sha256=digest,
                rows=len(_leaves(owned)[0]),
                tensor_bytes=_bytes(owned),
                layout=layout,
                metadata=meta,
                index={key: owned[key].tolist() for key in index_fields},
            )
            if self.codec == "gzip":
                reference.update(
                    codec="gzip",
                    archive_bytes=archive_bytes,
                    stored_bytes=(directory / f"{digest}.pt").stat().st_size,
                )
            refs.append(reference)
        return tuple(copy.deepcopy(refs))

    @staticmethod
    def _layout(data: Any) -> Any:
        if isinstance(data, torch.Tensor):
            return {"shape": list(data.shape[1:]), "dtype": str(data.dtype)}
        return {k: TensorShardStore._layout(v) for k, v in sorted(data.items())}

    @staticmethod
    def _check_digest(digest: str) -> None:
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("Expected a SHA-256 identity")

    def _validate_ref(self, ref: Mapping[str, Any], *, verify: bool = False) -> Path:
        self._check_digest(ref["sha256"])
        if (
            type(ref.get("rows")) is not int
            or ref["rows"] < 1
            or type(ref.get("tensor_bytes")) is not int
            or ref["tensor_bytes"] < 1
        ):
            raise ValueError("Invalid tensor shard dimensions")
        if ref["tensor_bytes"] > self.shard_bytes:
            raise ValueError("Shard exceeds the working-set limit")
        codec = ref.get("codec", "plain")
        if codec not in ("plain", "gzip"):
            raise ValueError("Unsupported tensor shard codec")
        if codec == "gzip" and (
            type(ref.get("archive_bytes")) is not int
            or not 0
            < ref["archive_bytes"]
            <= self.shard_bytes + _ARCHIVE_OVERHEAD_BYTES
            or type(ref.get("stored_bytes")) is not int
            or ref["stored_bytes"] < 1
        ):
            raise ValueError("Invalid compressed tensor archive byte bounds")
        path = self.root / "shards" / f"{ref['sha256']}.pt"
        if not path.is_file() or (verify and _hash(path) != ref["sha256"]):
            raise ValueError("Missing or changed tensor shard")
        if codec == "gzip" and path.stat().st_size != ref["stored_bytes"]:
            raise ValueError("Missing or changed compressed tensor shard")
        return path

    def commit(self, references: Sequence[Mapping[str, Any]]) -> str:
        """Durably publish an immutable manifest for already written shards.

        Args:
            references: Ordered references defining stable global sample indices.

        Returns:
            SHA-256 identity of the committed manifest.
        """
        refs = [dict(ref) for ref in references]
        for ref in refs:
            self._validate_ref(ref)
        payload = _json({"version": 1, "shards": refs})
        digest = hashlib.sha256(payload).hexdigest()
        _atomic_write(
            self.root / "manifests" / f"{digest}.json", lambda f: f.write(payload)
        )
        return digest

    def manifest(self, identity: str) -> tuple[dict[str, Any], ...]:
        """Validate a manifest and its shards without changing live state.

        Args:
            identity: Digest returned by commit.

        Returns:
            Owned ordered shard references.
        """
        self._check_digest(identity)
        raw = (self.root / "manifests" / f"{identity}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != identity:
            raise ValueError("Tensor manifest content changed")
        obj = json.loads(raw)
        if obj.get("version") != 1 or not isinstance(obj.get("shards"), list):
            raise ValueError("Unsupported tensor manifest")
        for ref in obj["shards"]:
            self._validate_ref(ref, verify=True)
        return tuple(obj["shards"])

    def read(
        self, reference: Mapping[str, Any], indices: torch.Tensor
    ) -> dict[str, Any]:
        """Gather independently owned rows from one bounded shard.

        Args:
            reference: A shard reference from write or manifest.
            indices: One-dimensional CPU int64 row offsets.

        Returns:
            Tensor tree in the requested order.
        """
        if (
            indices.device.type != "cpu"
            or indices.dtype != torch.long
            or indices.ndim != 1
        ):
            raise ValueError("Expected one-dimensional CPU int64 indices")
        if len(indices) and (
            int(indices.min()) < 0 or int(indices.max()) >= reference["rows"]
        ):
            raise IndexError("Shard row outside its declared range")
        key = reference["sha256"]
        path = self._validate_ref(reference)
        data = self._cache._lookup(key)
        cached = data is not None
        if not cached:
            if _hash(path) != key:
                raise ValueError("Tensor shard content changed")
            if reference.get("codec", "plain") == "gzip":
                with gzip.open(path, "rb") as stream:
                    raw = stream.read(reference["archive_bytes"] + 1)
                if len(raw) != reference["archive_bytes"]:
                    raise ValueError(
                        "Decoded tensor archive exceeds or differs from its byte bound"
                    )
                data = torch.load(
                    io.BytesIO(raw), map_location="cpu", weights_only=True
                )
            else:
                data = torch.load(path, map_location="cpu", weights_only=True)
        if (
            self._layout(data) != reference["layout"]
            or any(len(t) != reference["rows"] for t in _leaves(data))
            or _bytes(data) != reference["tensor_bytes"]
        ):
            raise ValueError("Shard layout differs from its manifest")
        if any(
            data[key].tolist() != values
            for key, values in reference.get("index", {}).items()
        ):
            raise ValueError("Shard index differs from its manifest")
        if not cached:
            self._cache._admit_owned({key: data})
        return _map(data, lambda t: t[indices])

    def clear_cache(self) -> None:
        """Drop resident copies without changing training eligibility."""
        self._cache.clear()

    @property
    def resident_bytes(self) -> int:
        """Return resident tensor bytes in the common LRU cache."""
        return self._cache.resident_bytes
