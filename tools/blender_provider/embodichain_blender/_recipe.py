# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Resolve trusted scene recipes and content-bound local sources."""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator
import fcntl
import hashlib
import json
import math
import os
import sys
from importlib.metadata import version
from pathlib import Path
import re
import tempfile
from typing import Any

import yaml

__all__: list[str] = []


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(data: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, data: Any) -> None:
    payload = json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as f:
        f.write(payload + "\n")
    os.replace(f.name, path)


@contextmanager
def lock(path: Path) -> Iterator[None]:
    with path.open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        yield


def _checked_file(root: Path, relative: str) -> Path:
    if (
        not isinstance(relative, str)
        or Path(relative).is_absolute()
        or ".." in Path(relative).parts
    ):
        raise ValueError("Expected a relative local source path")
    path = root / relative
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Source must be a regular file without symlinks: {relative}")
    return path


def _finite(x: Any) -> bool:
    return type(x) in (int, float) and math.isfinite(x)


def _check_objects(recipe: dict) -> None:
    sources = recipe["sources"]
    objects = recipe["objects"]
    if (
        not isinstance(sources, dict)
        or not sources
        or not isinstance(objects, list)
        or not objects
    ):
        raise ValueError("Expected named sources and a nonempty list of objects")
    if any(
        not isinstance(k, str)
        or not k.isidentifier()
        or not isinstance(v, str)
        or Path(v).suffix.lower() not in {".blend", ".glb"}
        for k, v in sources.items()
    ):
        raise ValueError("Sources must map identifiers to .blend or .glb files")
    if len({str(Path(source)) for source in sources.values()}) != len(sources):
        raise ValueError("Use one source identifier per file")
    ids = set()
    used = set()
    for obj in objects:
        if (
            not isinstance(obj, dict)
            or not {"uid", "source", "members", "body"} <= obj.keys()
            or obj.keys()
            - {
                "uid",
                "source",
                "members",
                "body",
                "collision",
                "position_m",
                "rotation_euler_xyz_degrees",
                "category",
                "description",
                "mass_kg",
                "friction",
                "restitution",
                "affordances",
            }
        ):
            raise ValueError("Invalid Blender object declaration")
        uid = obj["uid"]
        if (
            not isinstance(uid, str)
            or not re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", uid)
            or uid in ids
        ):
            raise ValueError("Expected unique USD-safe object UIDs")
        ids.add(uid)
        names = obj["members"]
        if obj["source"] not in sources or not isinstance(names, list) or not names:
            raise ValueError(f"{uid}: missing source or members")
        for name in names:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"{uid}: expected exact part names")
            key = (sources[obj["source"]], name)
            if key in used:
                raise ValueError(f"Duplicate part ownership: {name}")
            used.add(key)
        for field in ("position_m", "rotation_euler_xyz_degrees"):
            if field in obj:
                v = obj[field]
                if not isinstance(v, list) or len(v) != 3 or not all(map(_finite, v)):
                    raise ValueError(f"{uid}: expected three finite values for {field}")
        for field in ("category", "description"):
            if field in obj and (
                not isinstance(obj[field], str) or not obj[field].strip()
            ):
                raise ValueError(f"Invalid {field}")
        caps = obj.get("affordances", [])
        if not isinstance(caps, list) or any(
            not isinstance(x, str) or not x for x in caps
        ):
            raise ValueError("Invalid affordances")
        if obj["body"] not in ("static", "dynamic") or obj.get("collision") not in (
            None,
            "triangle_mesh",
            "convex_hull",
        ):
            raise ValueError(f"{uid}: unsupported body or collision")
        if any(
            not _finite(obj[k])
            for k in ("mass_kg", "friction", "restitution")
            if k in obj
        ):
            raise ValueError(f"{uid}: expected finite physical settings")
        if obj["body"] == "dynamic":
            if obj.get("mass_kg", 0) <= 0 or obj.get("collision") == "triangle_mesh":
                raise ValueError(f"{uid}: dynamic assets require mass and hulls")
        elif "mass_kg" in obj:
            raise ValueError("Static bodies cannot declare mass")


def configuration(profile: dict) -> dict:
    base = Path.cwd()
    if "worker_config" in profile:
        if set(profile) != {"worker_config"}:
            raise ValueError("worker_config must be the only profile field")
        path = Path(profile["worker_config"]).resolve(strict=True)
        base = path.parent
        profile = yaml.safe_load(path.read_text())
    if (
        not isinstance(profile, dict)
        or not {"jobs_root", "recipe"} <= profile.keys()
        or profile.keys()
        - {
            "jobs_root",
            "recipe",
            "command",
            "timeout_s",
            "max_bytes",
            "generator_revision",
        }
    ):
        raise ValueError("Invalid Blender worker configuration")
    cfg = dict(profile)
    for k in ("recipe", "jobs_root"):
        cfg[k] = str((base / cfg[k]).resolve())
    if "command" in cfg:
        cmd = cfg["command"]
        if (
            not isinstance(cmd, list)
            or not cmd
            or not all(isinstance(a, str) and a for a in cmd)
            or not Path(cmd[0]).is_absolute()
            or not cfg.get("generator_revision")
        ):
            raise ValueError(
                "Expected an absolute adapter command and generator_revision"
            )
    for k in ("timeout_s", "max_bytes"):
        if k in cfg and (type(cfg[k]) is not int or cfg[k] <= 0):
            raise ValueError(f"Expected positive integer {k}")
    return cfg


def inputs(cfg: dict) -> tuple[dict, dict[str, str], dict[str, Path]]:
    from embodichain.gen_sim.asset_engine.pipeline import _blender

    path = Path(cfg["recipe"])
    content = path.read_bytes()
    recipe = yaml.safe_load(content)
    if not isinstance(recipe, dict) or set(recipe) != {"sources", "objects"}:
        raise ValueError("A recipe must declare sources and objects")
    _check_objects(recipe)
    local = "command" not in cfg
    files = {}
    if local:
        files = {k: _checked_file(path.parent, v) for k, v in recipe["sources"].items()}
    elif set(recipe["sources"].values()) != {"scene.glb"}:
        raise ValueError("Generator mode requires a self-contained scene.glb")
    from embodichain.gen_sim.env import load_gen_sim_env

    env = dict(os.environ)
    load_gen_sim_env(env)
    executable = (
        Path(
            env.get("EMBODICHAIN_BLENDER_EXECUTABLE", "").strip()
            or env.get("EMBODICHAIN_BLENDER_PYTHON", "").strip()
            or sys.executable
        )
        .expanduser()
        .resolve(strict=True)
    )
    module = Path(_blender.__file__)
    converter = [
        digest(module),
        digest(module.with_name("_blender_export.py")),
        digest(Path(__file__).with_name("_build.py")),
        version("dexsim-engine"),
        str(executable),
        digest(executable),
    ]
    settings = {
        k: cfg[k]
        for k in ("command", "generator_revision", "timeout_s", "max_bytes")
        if k in cfg
    }
    pins = {
        "mode": "local" if local else "generator",
        "recipe_sha256": hashlib.sha256(content).hexdigest(),
        "source_bundle_sha256": fingerprint({k: digest(p) for k, p in files.items()}),
        "converter_profile_sha256": fingerprint([converter, settings]),
    }
    return recipe, pins, files
