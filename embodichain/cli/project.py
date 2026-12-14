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

"""Create independent projects and diagnose installation boundaries."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from importlib import metadata
from importlib.util import find_spec
import keyword
from pathlib import Path
import re

import embodichain

__all__: list[str] = []


def _template() -> Path:
    root = Path(embodichain.__file__).resolve().parents[1]
    relative = Path("templates/external_task")
    for base in (root, root / "share/embodichain"):
        if (base / relative / "pyproject.toml").is_file():
            return base / relative
    distribution = metadata.distribution("embodichain")
    for entry in distribution.files or ():
        if entry.parts[-5:] == (
            "share",
            "embodichain",
            "templates",
            "external_task",
            "pyproject.toml",
        ):
            return Path(distribution.locate_file(entry)).resolve().parent
    raise FileNotFoundError("The external task template is missing. Reinstall the SDK.")


def main(argv: Sequence[str] | None = None) -> None:
    """Create an installable project with a unique task ID and entry point."""
    parser = argparse.ArgumentParser(prog="embodichain new")
    parser.add_argument("kind", choices=["project"])
    parser.add_argument(
        "destination", type=Path, help="New directory named after the Python package."
    )
    destination = parser.parse_args(argv).destination.expanduser()
    name = destination.name
    if (
        not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", name)
        or keyword.iskeyword(name)
        or name == "embodichain"
    ):
        parser.error("Use a lowercase Python package name such as my_robot.")
    template = _template()
    if destination.exists():
        parser.error(f"Destination already exists: {destination}")
    # Read the small text template before creating anything at the destination.
    replacements = {
        "embodichain_external_task_example": name,
        "embodichain-external-task-example": name.replace("_", "-"),
        "external_slider": f"{name}_slider",
        "ExternalSlider": "".join(part.capitalize() for part in name.split("_"))
        + "Slider",
    }
    files = {}
    for source in template.rglob("*"):
        relative = source.relative_to(template)
        if any(
            part.startswith(".")
            or part.endswith(".egg-info")
            or part in {"build", "dist", "__pycache__"}
            for part in relative.parts
        ):
            continue
        if not source.is_file() or source.suffix not in {
            ".py",
            ".yaml",
            ".urdf",
            ".md",
            ".toml",
        }:
            continue
        text = source.read_text(encoding="utf-8")
        for original, replacement in replacements.items():
            text = text.replace(original, replacement)
        files[str(relative).replace("embodichain_external_task_example", name)] = text
    destination.mkdir(parents=True)
    for relative, text in files.items():
        output = destination / relative
        output.parent.mkdir(exist_ok=True, parents=True)
        output.write_text(text, encoding="utf-8")
    print(
        f"Created {destination}. See {destination / 'README.md'} for installation and tests."
    )


def doctor(argv: Sequence[str] | None = None) -> None:
    """Report active import origins without importing plugins or starting simulation."""
    argparse.ArgumentParser(prog="embodichain doctor").parse_args(argv)
    print(f"embodichain {embodichain.__version__} ({embodichain.__file__})")
    spec = find_spec("embodichain.extensions")
    try:
        version = metadata.version("embodichain-extensions")
    except metadata.PackageNotFoundError:
        if spec is None or spec.origin is None:
            print("Official extensions absent (core only).")
            return
        raise SystemExit(
            f"Unregistered extensions at {spec.origin}. Install the extension project."
        )
    if spec is None or spec.origin is None:
        raise SystemExit(
            f"Cannot locate registered extensions {version} for this SDK. Reinstall the pair from one checkout."
        )
    print(f"embodichain-extensions {version} ({spec.origin})")
    if version != embodichain.__version__:
        raise SystemExit(
            "Version mismatch. Run pip install -U 'embodichain[extensions]'."
        )
