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

"""Stage pinned RoboSyn assets only; never execute an archived runner."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import yaml

__all__ = ["main"]

SOURCES = Path("embodichain/extensions/tasks/configs/tasks/gensim/robosyn/sources.yaml")
ASSET_SUFFIXES = {
    ".dae",
    ".glb",
    ".gltf",
    ".hdr",
    ".jpeg",
    ".jpg",
    ".mtl",
    ".obj",
    ".ply",
    ".png",
    ".stl",
    ".urdf",
    ".usd",
    ".usda",
    ".usdc",
    ".webp",
    ".xml",
}


def _sources_path() -> Path:
    """Prefer the checkout's manifest; wheel examples live outside site-packages."""
    root = Path(__file__).resolve().parents[3]
    if (root / SOURCES).is_file():
        return root / SOURCES

    from embodichain.utils import resolve_config_path

    return resolve_config_path(SOURCES, base_dir=root)


def _sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _stage(path: Path, data: bytes, expected: str) -> None:
    """Write a checked member once, or verify its existing bytes."""
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Archive member digest differs: {path}")
    if path.exists():
        if _sha256(path) != expected:
            raise ValueError(f"Existing staged file differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def main(default_task: int | None = None) -> None:
    """Prepare this example's pinned physical inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--state-root", required=True, type=Path)
    parser.add_argument(
        "--task",
        type=int,
        choices=range(1, 11),
        default=default_task,
        required=default_task is None,
    )
    parser.add_argument("--robot", choices=("franka", "tianji"), default="franka")
    args = parser.parse_args()
    sources = yaml.safe_load(_sources_path().read_text())
    task = f"task{args.task:02d}"
    source = sources["archives"][f"{task}_{args.robot}_generated"]
    if _sha256(args.archive) != source["sha256"]:
        raise ValueError("Archive SHA-256 differs from sources.yaml")

    state = args.state_root.resolve()
    data_root = state / "data"
    asset_root = data_root / "RoboSynAssets" / task
    if not asset_root.resolve().is_relative_to(state):
        raise ValueError("Scene asset root escapes the staging directory")
    prefix = source["source_root"] + "/"
    with ZipFile(args.archive) as archive:
        manifest = json.loads(archive.read(prefix + "manifest.json"))
        staged = {}
        for name, expected in manifest["files"].items():
            member = Path(name)
            if (
                not name.startswith(("inputs/assets/", "variants/"))
                or member.suffix.lower() not in ASSET_SUFFIXES
            ):
                continue
            destination = asset_root / member
            if ".." in member.parts or not destination.resolve().is_relative_to(
                asset_root.resolve()
            ):
                raise ValueError(f"Member escapes its staging root: {name}")
            _stage(destination, archive.read(prefix + name), expected)
            staged[name] = expected
        if not staged:
            raise ValueError("The archive has no scene or robot source assets")

        robot_roots = manifest["robot_asset_roots"]
        for uid, relative in robot_roots.items():
            target = (asset_root / relative).resolve(strict=True)
            link = data_root / uid
            if (
                not target.is_relative_to(asset_root.resolve())
                or not target.is_dir()
                or Path(uid).name != uid
            ):
                raise ValueError(f"Invalid robot asset root: {uid}")
            if link.exists() or link.is_symlink():
                if link.resolve(strict=True) != target:
                    raise ValueError(f"Existing robot asset differs: {link}")
            else:
                link.symlink_to(
                    target.relative_to(data_root.resolve()), target_is_directory=True
                )

    receipt = {
        "task": task,
        "robot": args.robot,
        "archive": {
            key: source[key] for key in ("repository", "revision", "path", "sha256")
        },
        "root": f"data/RoboSynAssets/{task}",
        "files": staged,
        "robot_asset_roots": robot_roots,
    }
    payload = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
    _stage(state / "asset-inputs.json", payload, hashlib.sha256(payload).hexdigest())
    print(f"Verified {len(staged)} source assets under {asset_root}")


if __name__ == "__main__":
    main()
