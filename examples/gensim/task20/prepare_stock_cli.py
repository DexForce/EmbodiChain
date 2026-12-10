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

"""Prepare stock-CLI input YAML from verified, already extracted Task20 archives."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import cache
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
from xml.etree import ElementTree

import yaml

SUITE = Path(__file__).resolve().parent
ROBOTS = ("franka", "ur10", "tianji")
RESOURCE_FIELDS = frozenset(
    {"fpath", "file_path", "urdf_path", "xml_path", "trajectory", "assembly_manifest"}
)
ASSET = "asset:"


def load_yaml(path: Path) -> dict:
    value = yaml.safe_load(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


@cache
def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fingerprint(value: dict) -> str:
    # Output owner paths are deliberately absent from this content identity.
    return sha256(
        json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def asset_paths(value: object, relocate: Callable[[str], str]) -> object:
    if isinstance(value, list):
        return [asset_paths(item, relocate) for item in value]
    if isinstance(value, dict):
        return {
            key: (
                relocate(item)
                if key in RESOURCE_FIELDS and isinstance(item, str)
                else asset_paths(item, relocate)
            )
            for key, item in value.items()
        }
    return value


def canonical_input(
    value: dict, owner: Path, assets: Path, aliases: dict[Path, Path]
) -> dict:
    def relocate(path: str) -> str:
        if not path.startswith(("./", "../")):
            return path
        logical = Path(os.path.abspath(owner.parent / path)).relative_to(assets)
        return ASSET + aliases.get(logical, logical).as_posix()

    return asset_paths(value, relocate)


def apply_changes(value: dict, changes: list[dict]) -> None:
    for change in changes:
        path = change["at"]
        if not isinstance(path, list):
            raise ValueError("Each change must address a YAML path.")
        parts = set(change)
        if parts == {"at", "order"}:
            mapping = value
            for key in path:
                mapping = mapping[key]
            order = change["order"]
            if (
                not isinstance(mapping, dict)
                or set(mapping) != set(order)
                or len(mapping) != len(order)
            ):
                raise ValueError(f"Invalid key order at {path!r}")
            entries = {key: mapping[key] for key in order}
            mapping.clear()
            mapping.update(entries)
            continue
        if not path:
            raise ValueError("Each change must address a non-empty YAML path.")
        parent = value
        for key in path[:-1]:
            parent = parent[key]
        key = path[-1]
        if parts == {"at", "value"}:
            parent[key] = change["value"]
        elif parts == {"at", "append"} and isinstance(parent[key], list):
            parent[key].extend(change["append"])
        elif parts == {"at", "remove"} and change["remove"] is True:
            del parent[key]
        else:
            raise ValueError(f"Invalid change at {path!r}")


def inside(root: Path, path: Path) -> Path:
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid bundle member: {path}")
    full = root / path
    if not full.resolve(strict=True).is_relative_to(root.resolve()):
        raise ValueError(f"Bundle member escapes its root: {path}")
    return full


def verify_member(root: Path, member: Path, integrity: dict) -> Path:
    path = inside(root, member)
    if digest(path.resolve()) != integrity[member.as_posix()]:
        raise ValueError(f"Bundle member SHA-256 mismatch: {member}")
    return path


def archive_integrity(archive: Path, manifest_name: str = "integrity.json") -> dict:
    """Read the member hashes from a pinned standard or tabletop archive."""
    if manifest_name not in ("integrity.json", "manifest.json"):
        raise ValueError(f"Unsupported archive manifest: {manifest_name}")
    document = json.loads(
        subprocess.check_output(
            [
                "tar",
                "--zstd",
                "--occurrence=1",
                "-xOf",
                str(archive),
                "./" + manifest_name,
            ]
        )
    )
    if manifest_name == "manifest.json":
        return {
            f"payload/{name}": entry["sha256"]
            for name, entry in document["files"].items()
        }
    return document


def short_members(task: str, spec: dict, integrity: dict) -> dict[Path, Path]:
    short_root = Path("stock_cli_inputs") / f"{task}-tianji"
    result = {
        short_root / alias: Path(source)
        for alias, source in spec["scene_files"].items()
    }
    robot_root = Path(spec["robot_directory"])
    for member in map(Path, integrity):
        if member.is_relative_to(robot_root):
            result[short_root / "r" / member.relative_to(robot_root)] = member
    return result


def relocated_members(task: str, spec: dict, integrity: dict) -> dict[Path, Path]:
    """Map the byte-preserving short-path layout used by later Tianji demos."""
    if spec["archive"] != task:
        raise ValueError("The relocation manifest names a different task archive.")
    result = {}
    for item in spec["assets"]:
        source, destination = Path(item["archive_source"]), Path(item["copy"])
        if any(
            path.is_absolute() or ".." in path.parts for path in (source, destination)
        ):
            raise ValueError("Relocation paths must stay inside the task archive.")
        if item["sha256"] != integrity[source.as_posix()]:
            raise ValueError(f"Unexpected relocation source SHA-256: {source}")
        key = Path(task) / destination
        if key in result:
            raise ValueError(f"Duplicate relocation target: {destination}")
        result[key] = source
    return result


def write_once(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
    except FileExistsError:
        if path.is_symlink() or path.read_text(encoding="utf-8") != content:
            raise ValueError(
                f"Stale prepared input; use a fresh asset staging root: {path}"
            )


def derive_robot_urdf(root: Path, recipe: dict, integrity: dict) -> tuple[Path, str]:
    """Materialize a pinned joint-frame correction without changing mesh bytes."""
    base = Path(recipe["base"])
    source = verify_member(root, base, integrity)
    name = recipe["output"]
    if (
        Path(name).name != name
        or name == base.name
        or Path(name).suffix != ".urdf"
        or base.suffix != ".urdf"
    ):
        raise ValueError("Derived URDF must be a new sibling of its source.")
    target = source.with_name(name)
    text = source.read_bytes().decode("utf-8")
    serialization = recipe.get("serialization", "text")
    if serialization == "elementtree":
        parser = ElementTree.XMLParser(
            target=ElementTree.TreeBuilder(insert_comments=True)
        )
        model = ElementTree.fromstring(text, parser=parser)
    elif serialization == "text":
        model = ElementTree.fromstring(text)
    else:
        raise ValueError(f"Unknown URDF serialization: {serialization}")
    for change in recipe["joint_origins"]:
        name, before, after = change["joint"], change["before"], change["after"]
        joint = next(
            (item for item in model.findall("joint") if item.get("name") == name),
            None,
        )
        origin = None if joint is None else joint.find("origin")
        if origin is None or origin.get("xyz") != before:
            raise ValueError(f"Unexpected source origin: {name}")
        if serialization == "elementtree":
            origin.set("xyz", after)
        else:
            # Preserve the proven URDF bytes apart from the exact origin edits.
            start = text.index(f'<joint name="{name}" ')
            end = text.index("</joint>", start)
            block = text[start:end]
            old, new = f'xyz="{before}"', f'xyz="{after}"'
            if block.count(old) != 1:
                raise ValueError(f"Expected one source origin for joint {name}")
            text = text[:start] + block.replace(old, new) + text[end:]
    if serialization == "elementtree":
        text = ElementTree.tostring(
            model, encoding="utf-8", xml_declaration=True
        ).decode("utf-8")
    elif not text.endswith("\n"):
        text += "\n"
    actual = sha256(text.encode()).hexdigest()
    if actual != recipe["sha256"]:
        raise ValueError(f"Derived URDF SHA-256 mismatch: {target}")
    ElementTree.fromstring(text)
    write_once(target, text)
    return target.relative_to(root), actual


def prepare(
    suite: Path, task: str, archive: Path | None = None, robot: str | None = None
) -> None:
    assets = suite / "assets"
    manifest = load_yaml(suite / "sources.yaml")["archives"]
    task_dir = suite / "tasks" / task
    if task in manifest:
        available = tuple(manifest[task].get("robots", ROBOTS))
        archive_keys = {item: task for item in available}
    else:
        archive_keys = {
            item: f"{task}-{item}" for item in ROBOTS if f"{task}-{item}" in manifest
        }
        available = tuple(archive_keys)
    prepared = assets / "stock_cli_prepared"
    if not prepared.resolve().is_relative_to(assets.resolve()):
        raise ValueError(
            f"Prepared components must stay under the asset root: {prepared}"
        )
    if (
        not available
        or len(set(available)) != len(available)
        or set(available) - set(ROBOTS)
    ):
        raise ValueError(f"Invalid embodiment list for {task}.")
    if robot is not None and robot not in available:
        raise ValueError(f"No stock-CLI selector for {task}/{robot}.")
    selected = available if robot is None else (robot,)
    if archive is not None and len({archive_keys[item] for item in selected}) != 1:
        raise ValueError(
            "Use --robot when passing --archive for separate robot bundles."
        )
    for item in selected:
        if not (task_dir / f"task.{item}.stock-cli.yaml").is_file():
            raise FileNotFoundError(f"Missing stock-CLI selector for {task}/{item}.")
    archives = {}
    for robot in selected:
        key = archive_keys[robot]
        if key not in archives:
            bundle = manifest[key]
            root = assets / key
            path = archive or root / "input.tar.zst"
            if digest(path.resolve()) != bundle["sha256"]:
                raise ValueError(
                    f"Expected the pinned {bundle['path']} archive: {path}"
                )
            integrity = archive_integrity(
                path, bundle.get("integrity_manifest", "integrity.json")
            )
            archives[key] = (root, integrity)
        archive_root, integrity = archives[key]
        case = task_dir / "stock_cli" / robot
        recipe_path = case / "inputs.yaml"
        recipes = load_yaml(recipe_path) if recipe_path.is_file() else {}
        selector = load_yaml(task_dir / f"task.{robot}.stock-cli.yaml")
        short = (
            short_members(task, load_yaml(case / "short-assets.yaml"), integrity)
            if (case / "short-assets.yaml").is_file()
            else {}
        )
        relocated = task_dir / "stock_cli/tianji-asset-relocation.yaml"
        if robot == "tianji" and relocated.is_file():
            extra = relocated_members(key, load_yaml(relocated), integrity)
            if short.keys() & extra.keys():
                raise ValueError("Two relocation declarations share a target.")
            short.update(extra)
            for member, source in extra.items():
                target = inside(archive_root, member.relative_to(key))
                if digest(target.resolve()) != integrity[source.as_posix()]:
                    raise ValueError(f"Relocated asset SHA-256 mismatch: {member}")
        aliases = {Path(key) / src: dst for dst, src in short.items()}
        derived = {}
        urdf_recipe = case / "urdf-origins.yaml"
        if urdf_recipe.is_file():
            member, checksum = derive_robot_urdf(
                archive_root, load_yaml(urdf_recipe), integrity
            )
            derived[Path(key) / member] = checksum
        links = prepared / task / robot
        if not links.resolve().is_relative_to(prepared.resolve()):
            raise ValueError(f"Prepared case escapes its root: {links}")
        for kind in ("environment", "embodiment"):
            if kind not in recipes:
                # Unchanged components keep their direct archive selection.
                owner = Path(os.path.abspath(task_dir / selector[kind]["component"]))
                verify_member(archive_root, owner.relative_to(archive_root), integrity)
                continue
            recipe = recipes[kind]
            base = verify_member(archive_root, Path(recipe["base"]), integrity)
            values = canonical_input(load_yaml(base), base, assets, aliases)
            apply_changes(values, recipe["changes"])
            identity = fingerprint(values)
            if identity != recipe["resolved_sha256"]:
                raise ValueError(f"Unexpected resolved {kind} for {task}/{robot}")
            output = links / f"{kind}.yaml"
            if kind == "embodiment":
                # Exact robot declarations share a materialized component.
                output = prepared / "embodiments" / f"{identity}.yaml"
                if not output.parent.resolve().is_relative_to(prepared.resolve()):
                    raise ValueError("Shared robot components escape the staging root.")

            def relocate(path: str) -> str:
                if not path.startswith(ASSET):
                    if Path(path).is_absolute():
                        raise ValueError(f"Unpinned resource path: {path}")
                    return path
                logical = Path(path.removeprefix(ASSET))
                if logical in derived:
                    resource = inside(assets, logical)
                    if digest(resource.resolve()) != derived[logical]:
                        raise ValueError(f"Derived asset SHA-256 mismatch: {resource}")
                elif logical in short:
                    resource = assets / logical
                    if (
                        digest(resource.resolve(strict=True))
                        != integrity[short[logical].as_posix()]
                    ):
                        raise ValueError(f"Short asset SHA-256 mismatch: {resource}")
                else:
                    member = logical.relative_to(key)
                    resource = verify_member(archive_root, member, integrity)
                relative = os.path.relpath(resource, output.parent)
                return (
                    relative if relative.startswith(("./", "../")) else "./" + relative
                )

            resolved = asset_paths(values, relocate)
            write_once(output, yaml.safe_dump(resolved, sort_keys=False))
            if kind == "embodiment":
                links.mkdir(parents=True, exist_ok=True)
                link = links / "embodiment.yaml"
                try:
                    link.symlink_to(os.path.relpath(output, link.parent))
                except FileExistsError:
                    if not link.is_symlink() or link.resolve(strict=True) != output:
                        raise ValueError(f"Stale prepared robot link: {link}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=int, choices=range(1171, 1191))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--robot", choices=ROBOTS)
    args = parser.parse_args()
    prepare(SUITE, f"task{args.task}", args.archive, args.robot)


if __name__ == "__main__":
    main()
