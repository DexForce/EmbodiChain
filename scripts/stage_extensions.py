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

"""Stage an independent source tree for the official extensions distribution."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

__all__ = ["stage_extensions"]

_ROOT = Path(__file__).resolve().parents[1]


def stage_extensions(destination: Path, *, editable: bool = False) -> None:
    """Stage the extension distribution with metadata from this checkout.

    Args:
        destination: New directory in which to stage the setuptools project.
        editable: Link to the checkout sources for an editable installation.
    """
    package = Path("src/embodichain/extensions")
    source = _ROOT / "extensions" / package
    packaging = _ROOT / "packaging/extensions"
    if destination.resolve().is_relative_to(source):
        raise ValueError("Stage the extension project outside its source directory.")
    version = (_ROOT / "VERSION").read_text(encoding="utf-8").strip()
    destination.mkdir(parents=True)
    staged_source = destination / package
    if editable:
        staged_source.parent.mkdir(parents=True)
        staged_source.symlink_to(source, target_is_directory=True)
    else:
        shutil.copytree(
            source,
            staged_source,
            ignore=shutil.ignore_patterns(".*", "__pycache__", "*.py[cod]"),
        )
    shutil.copy2(packaging / "pyproject.toml", destination)
    shutil.copy2(source / "README.md", destination)
    for name in ("LICENSE", "NOTICE"):
        shutil.copy2(_ROOT / name, destination)
    shutil.copytree(_ROOT / "licenses", destination / "licenses")
    (destination / "VERSION").write_text(f"{version}\n", encoding="utf-8")
    requirements = (packaging / "requirements.txt").read_text(encoding="utf-8")
    (destination / "requirements.txt").write_text(
        f"embodichain=={version}\n{requirements}", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--editable", action="store_true", help="Link to the checkout sources."
    )
    args = parser.parse_args()
    stage_extensions(args.destination, editable=args.editable)
