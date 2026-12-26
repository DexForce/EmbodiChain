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

"""Offline checks for Task20 asset preparation."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest

from examples.gensim.task20 import prepare_stock_cli as prepare

pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize("mirror", ["https://mirror.example/dataset/", None])
def test_pinned_component_download_uses_selected_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mirror: str | None
) -> None:
    args = argparse.Namespace(
        dataset_root=tmp_path, offline=False, source_url=mirror, revision=None
    )
    store = prepare._Store(args, {"repository": "test/data", "revision": "a" * 40})
    payload = b"robot"
    spec = {
        "path": "robot_assets/arm.zip",
        "revision": "b" * 40,
        "size": len(payload),
        "sha256": sha256(payload).hexdigest(),
    }
    requests = []

    def download(url: str, *, timeout: int) -> BytesIO:
        requests.append(url)
        return BytesIO(payload)

    monkeypatch.setattr(prepare, "urlopen", download)
    assert store.get(spec).read_bytes() == payload
    base = (
        "https://mirror.example/dataset"
        if mirror
        else ("https://huggingface.co/datasets/test/data/resolve/" + spec["revision"])
    )
    assert requests == [base + "/robot_assets/arm.zip"]


def test_interrupted_shared_asset_write_can_be_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "assets/mesh.glb"
    payload = b"complete mesh"
    digest = sha256(payload).hexdigest()
    original = Path.open

    def interrupt(path: Path, mode: str = "r", *args, **kwargs):
        stream = original(path, mode, *args, **kwargs)
        if mode in ("xb", "wb"):
            with stream:
                stream.write(payload[:2])
            raise OSError("disk full")
        return stream

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", interrupt)
        with pytest.raises(OSError, match="disk full"):
            prepare._write(target, payload, digest)
    assert not target.exists()
    prepare._write(target, payload, digest)
    assert target.read_bytes() == payload
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare._write(target, b"other", sha256(b"other").hexdigest())
    assert target.read_bytes() == payload
