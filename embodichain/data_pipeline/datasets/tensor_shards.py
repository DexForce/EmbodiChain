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

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import torch

__all__ = ["TensorShardStore"]


def _map(tree: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if isinstance(tree, torch.Tensor):
        return fn(tree)
    if isinstance(tree, Mapping) and tree and all(isinstance(k, str) for k in tree):
        return {k: _map(v, fn) for k, v in sorted(tree.items())}
    raise TypeError("Expected tensors and nonempty string-key mappings")


def _leaves(tree: Any) -> list[torch.Tensor]:
    result = []
    _map(tree, lambda t: result.append(t) or t)
    return result


def _bytes(tree: Any) -> int:
    return sum(t.numel() * t.element_size() for t in _leaves(tree))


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

    Reads return owned tensors. Working memory includes the bounded cache, one
    loaded shard and the requested batch. Caller-owned staging is additional.
    Trusted local Torch archives are loaded with weights_only=True.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        cache_bytes: int = 256 << 20,
        shard_bytes: int = 64 << 20,
    ) -> None:
        if (
            type(cache_bytes) is not int
            or cache_bytes < 0
            or type(shard_bytes) is not int
            or shard_bytes < 1
        ):
            raise ValueError(
                "Specify a nonnegative cache and positive shard byte budget"
            )
        self.root = Path(root).resolve()
        self.cache_bytes, self.shard_bytes = cache_bytes, shard_bytes
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self.resident_bytes = 0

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
            try:
                with os.fdopen(fd, "wb") as stream:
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
            refs.append(
                dict(
                    sha256=digest,
                    rows=len(_leaves(owned)[0]),
                    tensor_bytes=_bytes(owned),
                    layout=layout,
                    metadata=meta,
                    index={key: owned[key].tolist() for key in index_fields},
                )
            )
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
        path = self.root / "shards" / f"{ref['sha256']}.pt"
        if not path.is_file() or (verify and _hash(path) != ref["sha256"]):
            raise ValueError("Missing or changed tensor shard")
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
        data = self._cache.pop(key, None)
        if data is not None:
            self.resident_bytes -= _bytes(data)
        else:
            if _hash(path) != key:
                raise ValueError("Tensor shard content changed")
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
        if reference["tensor_bytes"] <= self.cache_bytes:
            while (
                self._cache
                and self.resident_bytes + reference["tensor_bytes"] > self.cache_bytes
            ):
                _, old = self._cache.popitem(last=False)
                self.resident_bytes -= _bytes(old)
            self._cache[key] = data
            self.resident_bytes += reference["tensor_bytes"]
        return _map(data, lambda t: t[indices])

    def clear_cache(self) -> None:
        """Drop resident copies without changing training eligibility."""
        self._cache.clear()
        self.resident_bytes = 0
