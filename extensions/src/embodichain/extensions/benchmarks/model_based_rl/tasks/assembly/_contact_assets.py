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

"""Versioned, user-installed CAD field packs for the assembly benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

__all__ = ["contact_root", "main"]

_MANIFEST = Path(__file__).with_name("contact_manifest.json")
_CACHE = Path.home() / ".cache" / "embodichain" / "model_based_rl" / "assembly" / "v1"


def _verify(path: Path, family: str) -> None:
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    for name, digest in manifest[family].items():
        source = path / name
        if not source.is_file():
            raise FileNotFoundError(
                f"Missing {source}. Install the {family} contact pack with "
                f"python -m {__name__} --family {family} --source CONTACT_DIRECTORY"
            )
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Wrong assembly contact pack revision for {source}")


def contact_root(family: str) -> Path:
    """Resolve and check the task-specific CAD pack before launching physics."""
    _verify(_CACHE, family)
    return _CACHE


def main() -> None:
    """Install one verified pack from locally licensed, prepared CAD assets."""
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--family", choices=sorted(manifest), required=True)
    args = parser.parse_args()
    _CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=_CACHE) as scratch:
        staging = Path(scratch)
        for name in manifest[args.family]:
            shutil.copyfile(args.source / name, staging / name)
        _verify(staging, args.family)
        for item in staging.iterdir():
            item.replace(_CACHE / item.name)
    print(contact_root(args.family))


if __name__ == "__main__":
    main()
