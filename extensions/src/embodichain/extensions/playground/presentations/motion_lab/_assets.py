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

"""Pinned presentation inputs published in the EmbodiChain demo dataset."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from embodichain.extensions.playground.scenarios.microduck._catalog import (
    download,
    require_download,
)

REVISION = "109d642993888b1f749e18af1e2e01484842d5e3"
ARCHIVE = "microduck_motion_lab.zip"
ARCHIVE_SHA256 = "075f77ac529461d5ad504a67be974fa36ccd1aaa9e2eb33618b8de9e641cd224"
URL = (
    "https://huggingface.co/datasets/DexForceAI/embodichain_data/resolve/"
    f"{REVISION}/demo/microduck_motion_lab/v1/{ARCHIVE}"
)
DEFAULT_CACHE = (
    Path.home() / ".cache/embodichain/examples/microduck_policies/motion-lab-v1"
)


def _relative(path: str) -> Path:
    name = Path(path)
    if name.is_absolute() or ".." in name.parts or not name.parts:
        raise ValueError(f"Unsafe demo asset name {path!r}")
    return name


def resources(cache: Path, *, prepare: bool = False) -> Path:
    """Return a checked presentation asset tree from the versioned archive."""
    target = cache / "assets"
    if not target.is_dir():
        if not prepare:
            raise FileNotFoundError(
                f"Missing {target}. Start the viewer once with automatic downloads "
                "or run 'embodichain run-example learning/microduck_policies/motion_lab "
                f"--prepare-assets --assets-cache {cache}'."
            )
        archive = download(URL, cache / ARCHIVE, ARCHIVE_SHA256)
        with TemporaryDirectory(dir=cache) as temporary:
            candidate = Path(temporary) / "assets"
            with ZipFile(archive) as bundle:
                names = bundle.namelist()
                for name in names:
                    _relative(name)
                bundle.extractall(candidate)
            _verify(candidate)
            try:
                candidate.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    _verify(target)
    return target


def _verify(target: Path) -> None:
    manifest = json.loads((target / "ASSETS.json").read_text())
    if manifest["schema_version"] != 1:
        raise ValueError("Unknown Motion Lab demo asset schema")
    for name, digest in manifest["files"].items():
        require_download(target / _relative(name), digest)
