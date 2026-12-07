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

"""Regression coverage for immutable MicroDuck replay inputs."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pytest

from examples.learning.microduck_policies import _catalog
from examples.learning.microduck_policies._catalog import download, require_download


def test_verified_asset_replaces_corrupt_local_cache(tmp_path: Path) -> None:
    contents = b"versioned actor bytes"
    source = tmp_path / "upstream.onnx"
    source.write_bytes(contents)
    local = tmp_path / "cache" / "actor.onnx"
    local.parent.mkdir()
    local.write_bytes(b"partial local download")

    digest = sha256(contents).hexdigest()
    with pytest.raises(ValueError, match="Checksum mismatch"):
        require_download(local, digest)

    assert download(source.as_uri(), local, digest).read_bytes() == contents
    assert require_download(local, digest) == local


def test_incorrect_download_keeps_cached_file(tmp_path: Path) -> None:
    source = tmp_path / "upstream.onnx"
    source.write_bytes(b"incorrect response")
    local = tmp_path / "actor.onnx"
    local.write_bytes(b"previous bytes")

    with pytest.raises(ValueError, match="Checksum mismatch"):
        download(source.as_uri(), local, sha256(b"expected response").hexdigest())

    assert local.read_bytes() == b"previous bytes"


def test_community_actors_with_shared_filenames_cache_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def record_digest(url: str, path: Path, digest: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(digest)
        return path

    monkeypatch.setattr(_catalog, "download", record_digest)
    actors = [
        _catalog.REPLAYS[name] for name in ("long-jump", "backflip", "basketball")
    ]
    paths = [_catalog.actor_path(tmp_path, actor, prepare=True) for actor in actors]

    assert [path.read_text() for path in paths] == [actor.sha256 for actor in actors]
