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

"""Stage content-pinned Task20 models and optionally restore one cold run."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from urllib.parse import quote, urlsplit
from urllib.request import urlopen
from zipfile import ZipFile

import yaml

if TYPE_CHECKING:
    from embodichain.lab.sim.affordance.interactions import AntipodalAffordance


__all__ = ["main"]

SUITE = Path(__file__).resolve().parent
ROBOTS = ("franka", "ur10", "tianji")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _path(root: Path, relative: str) -> Path:
    """Reject absolute paths, traversal and symlink parents, including dangling links."""
    rel = Path(relative)
    if not rel.parts or rel.is_absolute() or ".." in rel.parts or "\\" in relative:
        raise ValueError(f"Unsafe asset path: {relative}")
    target = root / rel
    if root.is_symlink() or target.parent.resolve() != target.parent:
        raise ValueError(f"Unexpected asset directory: {target.parent}")
    return target


def _check(path: Path, expected: str) -> None:
    if path.is_symlink() or not path.is_file() or _digest(path) != expected:
        raise ValueError(f"Asset SHA-256 mismatch or unsafe file: {path}")


def _publish(part: Path, target: Path, expected: str) -> None:
    """Publish verified bytes atomically, preserving any concurrent writer's file."""
    _check(part, expected)
    try:
        os.link(part, target)
    except FileExistsError:
        _check(target, expected)


def _write(path: Path, data: bytes, expected: str) -> None:
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Member SHA-256 mismatch: {path}")
    if os.path.lexists(path):
        _check(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        part = Path(staging) / path.name
        part.write_bytes(data)
        _publish(part, path, expected)


def _alias(path: Path, target: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    relative = os.path.relpath(target, path.parent)
    if not os.path.lexists(path):
        path.symlink_to(relative, target_is_directory=target.is_dir())
    if not path.is_symlink() or os.readlink(path) != relative or not target.exists():
        raise ValueError(f"Conflicting asset link: {path}")


class _Store:
    """Resolve a local dataset mirror, or fetch pinned bytes into that mirror."""

    def __init__(self, args: argparse.Namespace, lock: dict):
        self.root = args.dataset_root.expanduser().resolve()
        self.offline = args.offline
        self.repo = lock["repository"]
        self.mirror = args.source_url
        self.revision = args.revision or lock.get("revision")

    def get(self, spec: dict) -> Path:
        name = spec["path"]
        target = _path(self.root, name)
        if not os.path.lexists(target):
            if self.offline:
                raise FileNotFoundError(f"Not in the offline mirror: {target}")
            revision = spec.get("revision", self.revision)
            if self.mirror:
                base = self.mirror.rstrip("/")
                parsed = urlsplit(base)
                if parsed.scheme != "https" and not (
                    parsed.scheme == "http"
                    and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
                ):
                    raise ValueError("Use HTTPS or a loopback HTTP mirror.")
            elif revision and re.fullmatch("[0-9a-f]{40}", revision):
                base = f"https://huggingface.co/datasets/{self.repo}/resolve/{revision}"
            else:
                raise ValueError(
                    "Supply --dataset-root, --source-url or a pinned --revision."
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            # Publish only a verified file; a concurrent download must match it.
            with TemporaryDirectory(dir=target.parent) as staging:
                part = Path(staging) / "download"
                with (
                    urlopen(f"{base}/{quote(name)}", timeout=120) as src,
                    part.open("xb") as dst,
                ):
                    remaining = spec["size"]
                    while block := src.read(1024 * 1024):
                        remaining -= len(block)
                        if remaining < 0:
                            raise ValueError(f"Oversized download: {name}")
                        dst.write(block)
                if remaining:
                    raise ValueError(f"Truncated download: {name}")
                _publish(part, target, spec["sha256"])
        else:
            _check(target, spec["sha256"])
        return target


def _component_ref(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("component"), str):
        return value["component"]
    raise ValueError(f"Unsupported Task20 component reference: {value!r}")


def _check_config(
    task: str,
    robot: str,
    expected: dict,
    migrated: dict[str, dict[str, str]] | None = None,
) -> None:
    folder = SUITE / "tasks" / task
    selector = folder / f"task.{robot}.yaml"

    def _expected_digest(key: str) -> str:
        base_digest = expected[key]
        if migrated and key in migrated:
            entry = migrated[key]
            if entry["base_sha256"] != base_digest:
                raise ValueError(
                    f"Stale migrated control digest for {task}/{robot} {key}: "
                    f"manifest expects {base_digest}, lock has {entry['base_sha256']}"
                )
            return entry["sha256"]
        return base_digest

    _check(selector, _expected_digest("selector"))
    cfg = yaml.safe_load(selector.read_bytes())
    paths = {k: _component_ref(cfg[k]) for k in ("environment", "embodiment")}
    paths.update({k: _component_ref(v) for k, v in cfg["task_program"].items()})
    for key, name in paths.items():
        _check(_path(folder, name), _expected_digest(key))


def _models(manifest: dict, row: dict, scene: dict, paths: dict) -> None:
    assets = SUITE / "assets"
    members = {digest: name for name, digest in scene["files"].items()}
    with ExitStack() as stack:
        zips = {key: stack.enter_context(ZipFile(p)) for key, p in paths.items()}
        for name, digest in row["scene"].items():
            _write(_path(assets, name), zips["scene"].read(members[digest]), digest)
        # A short model root preserves the URDF's relative mesh and material paths.
        for alias, identity in row["robots"].items():
            model = manifest["models"][identity]
            root = _path(assets, "r/" + identity)
            for name, digest in model["files"].items():
                package, entry = manifest["robot_files"][digest]
                _write(_path(root, name), zips[package].read(entry), digest)
            _alias(_path(assets, alias), _path(root, model["entry"]))


def _restore(state: Path, row: dict, paths: dict) -> None:
    """Restore pinned collision and label bytes, never import or unpickle archive data."""
    if state.is_symlink() or (state.exists() and any(state.iterdir())):
        raise ValueError("Use a new empty --state-root for each deployment.")
    state = state.resolve()
    data = state / "d"
    for key in row["registry"]:
        src = paths[key]
        # Registry archives are already pinned in full. Do not follow ZIP links.
        dest = _path(data, f"download/{key}/{src.name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as stream, dest.open("xb") as target:
            shutil.copyfileobj(stream, target)
        _check(dest, _digest(src))
        folder = _path(data, "extract/" + key)
        with ZipFile(dest) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                target = _path(folder, member.filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as stream, target.open("xb") as dest_stream:
                    shutil.copyfileobj(stream, dest_stream)
        if key == "Robotiq":
            # The pinned V2 package and V3 share the 140, but not the 85.
            hand = "robotiq_arg2f_140"
            _alias(_path(data, f"{key}/{hand}"), folder / hand)
        elif key in row["aliases"]:
            _alias(_path(data, key), folder)

    with ZipFile(paths["frozen"]) as archive:
        for group, folder, suffix in (
            ("collision", "h/.cache/dexsim/convex_decomposition", ".obj"),
            ("labels", "labels/frozen", ".pt"),
        ):
            root = _path(state, folder)
            root.mkdir(parents=True, exist_ok=True)
            for name, digest in row[group].items():
                if Path(name).name != name or not name.endswith(suffix):
                    raise ValueError(f"Unexpected frozen input: {name}")
                _write(_path(root, name), archive.read(f"blobs/{digest}"), digest)


def _replay_label(
    directory: Path,
    pinned: dict[str, str],
    job: tuple[str, Path, dict, object],
    target: AntipodalAffordance,
    subtree_root: str | None,
) -> str:
    """Bind a verified Task20 selection to this deployment without resampling it."""
    import torch
    from embodichain.lab.sim.affordance.grasp.cache import (
        _cache_key,
        _read_external_labels,
        _target_digest,
        _validate_targets,
    )

    key, urdf, signature, _ = job
    config = signature["config"]
    if (
        signature["schema"] != 13
        or signature["engine"].partition("+")[0] not in {"0.7.0", "0.7.1rc1"}
        or config["physics"] != "default"
    ):
        raise ValueError("Unsupported Task20 replay engine or validator revision")
    # Keep the mounted hand, mesh, collision, TCP and command policy in the key.
    original = _cache_key(
        urdf,
        target.mesh_vertices,
        target.mesh_triangles,
        signature | {"schema": 12, "engine": "0.7.0"},
    )
    path = directory / "frozen" / f"{original}.pt"
    if path.name not in pinned:
        raise ValueError(f"No pinned Task20 grasp selection matches {path.name}")
    labels = _read_external_labels(path, pinned[path.name])
    _validate_targets(labels, path, config, urdf, subtree_root=subtree_root)
    if "target_digest" in labels:
        labels["target_digest"] = _target_digest(key, labels)
    with (directory / f"{key}.pt").open("xb") as output:
        torch.save(labels, output)
    return path.name


def _prepare_replay(state: Path, config: Path, pinned: dict[str, str]) -> None:
    """Resolve grasp jobs in the staged Default environment before run-task."""
    # --state-root selects exactly one deployment. Set its private roots before
    # importing the simulator and the asset registry in this CLI process.
    os.environ.update(
        HOME=str(state / "h"),
        XDG_CACHE_HOME=str(state / "h/.cache"),
        EMBODICHAIN_DATA_ROOT=str(state / "d"),
    )
    from embodichain.lab.gym.envs.task_program._grasp_preparation import (
        _deployment_program,
        _program_grasp_inputs,
    )

    with _deployment_program(str(config), "default") as (assembly, program, recorded):
        prepared = {}
        for source in _program_grasp_inputs(
            assembly, program, recorded_refinements=recorded
        ):
            target = source.affordance
            for commands in source.commands:
                cache = source.cache.with_commands(commands)
                job = cache._label_job(
                    target.mesh_vertices,
                    target.mesh_triangles,
                    target.validation_attrs,
                    source.pose_adjustment,
                )
                if job[0] not in prepared:
                    prepared[job[0]] = _replay_label(
                        state / "labels", pinned, job, target, cache._subtree_root
                    )
    if unused := pinned.keys() - set(prepared.values()):
        raise ValueError(f"Unused Task20 label files: {sorted(unused)}")


def main() -> None:
    """Fetch, verify and stage the selected Task20 deployment inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", type=int, choices=range(1171, 1191))
    parser.add_argument("--robot", choices=ROBOTS)
    parser.add_argument(
        "--dataset-root", type=Path, default=Path.home() / ".cache" / "task20"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true")
    mode.add_argument(
        "--source-url",
        help="Mirror root for all dataset files, including pinned dependencies (HTTPS or loopback HTTP)",
    )
    mode.add_argument("--revision", help="Full Hugging Face dataset commit")
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--download-only",
        action="store_true",
        help="Cache all selected inputs without staging",
    )
    action.add_argument(
        "--state-root",
        type=Path,
        help="Restore one fresh run and load the headless Default scene for pinned grasps",
    )
    args = parser.parse_args()
    if not args.task and not args.download_only:
        parser.error("specify a task or use --download-only")
    if args.state_root and not args.robot:
        parser.error("--state-root requires --robot")

    lock = yaml.safe_load((SUITE / "sources.yaml").read_bytes())
    store = _Store(args, lock)
    index = store.get(
        dict(path=lock["manifest"], size=lock["size"], sha256=lock["sha256"])
    )
    manifest = json.loads(index.read_bytes())
    if (
        manifest["schema"] != "task20-scene-assets-1"
        or manifest["repository"] != lock["repository"]
    ):
        raise ValueError("Unexpected Task20 asset manifest")
    migrated_path = SUITE / "migrated_controls.json"
    migrated_controls = (
        json.loads(migrated_path.read_bytes()) if migrated_path.is_file() else {}
    )
    cached = {}
    for number in ([args.task] if args.task else range(1171, 1191)):
        task = f"task{number}"
        scene = manifest["scenes"][task]
        for robot in ([args.robot] if args.robot else ROBOTS):
            key = f"{number}-{robot}"
            row = manifest["deployments"][key]
            _check_config(task, robot, row["controls"], migrated_controls.get(key))
            needed = {
                manifest["robot_files"][digest][0]
                for uid in row["robots"].values()
                for digest in manifest["models"][uid]["files"].values()
            }
            specs = {"scene": scene}
            if args.state_root or args.download_only:
                needed.update(row["registry"])
                specs["frozen"] = manifest["frozen_inputs"]
            specs.update({k: manifest["components"][k] for k in sorted(needed)})
            for spec in specs.values():
                if spec["sha256"] not in cached:
                    cached[spec["sha256"]] = store.get(spec)
            if not args.download_only:
                paths = {k: cached[v["sha256"]] for k, v in specs.items()}
                _models(manifest, row, scene, paths)
                if args.state_root:
                    _restore(args.state_root, row, paths)
                    if row["labels"]:
                        config = SUITE / "tasks" / task / f"task.{robot}.yaml"
                        _prepare_replay(
                            args.state_root.resolve(), config, row["labels"]
                        )
                print(
                    f"{key}: verified {len(row['scene'])} scene assets and {len(row['robots'])} robot roots"
                )
    print(f"Verified manifest {lock['sha256']} and {len(cached)} packages")


if __name__ == "__main__":
    main()
