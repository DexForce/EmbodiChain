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

"""Run Python scripts directly from the ordinary examples directory."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from importlib import metadata
import os
from pathlib import Path
import sys

__all__: list[str] = []


def _examples_root() -> Path:
    repository = Path(__file__).resolve().parents[2]
    source = repository / "examples"
    if (repository / "pyproject.toml").is_file() and source.is_dir():
        return source
    # pip --target relocates data beside site-packages without rewriting its
    # RECORD's prefix-relative paths. Prefer that co-located tree when present.
    relocated = repository / "share/embodichain/examples"
    if (relocated / "__init__.py").is_file():
        return relocated
    try:
        distribution = metadata.distribution("embodichain")
    except metadata.PackageNotFoundError:
        distribution = None
    if distribution is not None:
        marker = ("share", "embodichain", "examples", "__init__.py")
        for entry in distribution.files or ():
            if entry.parts[-4:] == marker:
                root = Path(distribution.locate_file(entry)).resolve().parent
                if root.is_dir():
                    return root
    raise FileNotFoundError(
        "The examples directory is missing. Reinstall EmbodiChain with its example data."
    )


def _example_path(root: Path, name: str) -> Path:
    relative = Path(name)
    if relative.parts[:1] == ("examples",):
        relative = Path(*relative.parts[1:])
    candidate = root / relative
    if candidate.is_dir():
        candidate /= "__main__.py"
    elif candidate.suffix != ".py":
        candidate = Path(f"{candidate}.py")
    candidate = candidate.resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise ValueError("Example paths must stay inside the examples directory.")
    if not candidate.is_file() or candidate.suffix != ".py":
        raise ValueError(
            f"No Python example at {name!r}. Use --list to see script paths."
        )
    return candidate


def _example_names(root: Path) -> list[str]:
    names = []
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        if any(
            part.startswith(".") or part == "__pycache__" for part in relative.parts
        ):
            continue
        if not path.resolve().is_relative_to(root.resolve()):
            continue
        if path.name == "__main__.py":
            names.append(relative.parent.as_posix())
        elif not path.name.startswith("_"):
            names.append(relative.with_suffix("").as_posix())
    return sorted(names)


def _featured_examples(root: Path) -> list[dict]:
    """Read the ordered gallery without executing any example."""
    import yaml

    path = root / "featured.yaml"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f"Cannot read {path}: {error}") from error
    records = data.get("examples") if isinstance(data, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError(f"Expected a nonempty examples list in {path}")
    # Use the same selectors as --list, including the directory form of
    # __main__.py. A gallery can only narrow discovery, never extend it.
    available = set(_example_names(root))
    for record in records:
        name = record.get("entry") if isinstance(record, dict) else None
        if not isinstance(name, str) or name not in available:
            raise ValueError(f"Unknown or repeated entry {name!r} in {path}")
        available.remove(name)
    return records


def main(argv: Sequence[str] | None = None) -> None:
    """List example paths or replace this process with the selected script.

    Args:
        argv: Arguments following the command name, or process arguments.
    """
    parser = argparse.ArgumentParser(
        prog="embodichain run-example", description=__doc__
    )
    parser.add_argument(
        "--list", action="store_true", help="List example script paths."
    )
    parser.add_argument(
        "--featured",
        action="store_true",
        help="With --list, show gallery entries in presentation order.",
    )
    parser.add_argument(
        "example", nargs="?", help="Path below examples/; .py may be omitted."
    )
    parser.add_argument(
        "arguments", nargs=argparse.REMAINDER, help="Example arguments."
    )
    args = parser.parse_args(argv)
    if args.featured and not args.list:
        parser.error("--featured requires --list")
    if args.example is None and not args.list:
        parser.print_help()
        return
    try:
        root = _examples_root()
    except FileNotFoundError as exc:
        parser.error(str(exc))
    if args.list:
        from importlib.util import find_spec

        if find_spec("embodichain.extensions") is None:
            print(
                "Some examples need official extensions. From the repository root, run "
                "'python -m pip install -e . -e ./extensions'.",
                file=sys.stderr,
            )
        try:
            names = (
                [item["entry"] for item in _featured_examples(root)]
                if args.featured
                else _example_names(root)
            )
        except ValueError as error:
            parser.error(str(error))
        for name in names:
            print(name)
        return
    try:
        script = _example_path(root, args.example)
    except ValueError as exc:
        parser.error(str(exc))
    arguments = args.arguments
    if arguments[:1] == ["--"]:
        arguments = arguments[1:]
    runner = Path(__file__).with_name("_example_runner.py").resolve()
    os.execv(
        sys.executable,
        [sys.executable, str(runner), str(root), str(script), *arguments],
    )


def atomic_skill_cli(argv: Sequence[str] | None = None) -> None:
    """Forward the existing Atomic Skill command to its ordinary example path.

    Args:
        argv: Arguments following the Atomic Skill command name.
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    main(["sim/atomic_skill", *arguments])
