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

"""Versioned public resources for native MicroDuck policy replay."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import file_digest
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import ModuleType
from urllib.request import Request, urlopen

JOINTS = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)

POLLEN = "pollen-robotics/microduck_rl"
POLLEN_REV = "29fe1f1a50ba2f05f196c3979da8b42622413d21"
BAM_REV = "7aa9bb8c2d6d926fb60972e3de121893a3d7d6ec"
SOURCE_BRANCHES = {
    "pollen": (POLLEN, POLLEN_REV, ("scripts", "src/mjlab_microduck")),
    "bam": ("Rhoban/bam", BAM_REV, ("bam",)),
}
HD_REV = "4a4a34a5ab0bbef5b9229e7759abdac8030a149d"
PLAYGROUND = "Vottivott/microduck-playground"
PLAYGROUND_REV = "c1ba96f596df5e99829cbb6590971eca97d96e2d"
SOURCE_BRANCHES.update(
    {
        "hd": (
            "Ley-WL/microduck-rl",
            HD_REV,
            ("scripts", "src/mjlab_microduck", "models"),
        ),
        "playground": (
            PLAYGROUND,
            PLAYGROUND_REV,
            ("scripts", "src/mjlab_microduck", "experiments/desk-climb/source"),
        ),
    }
)


@dataclass(frozen=True)
class Replay:
    """Versioned inputs and release timing for a single MicroDuck actor."""

    file: str
    motion: str
    seconds: float
    sha256: str
    group: str
    url: str
    substeps: int
    seed: int
    model: str | None = None
    mass: float | None = None


REPLAYS = {
    name: Replay(**record)
    for name, record in json.loads(
        Path(__file__).with_name("replays.json").read_text(encoding="utf-8")
    ).items()
}


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a resource."""
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def require_download(path: Path, digest: str) -> Path:
    """Load a prepared asset with its recorded content identity."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run the matching policy with --prepare."
        )
    if sha256_file(path) != digest:
        raise ValueError(
            f"Checksum mismatch for {path}. Run the matching policy with --prepare."
        )
    return path


def download(url: str, path: Path, digest: str) -> Path:
    """Publish a complete hash-verified download to the local cache."""
    if path.is_file() and sha256_file(path) == digest:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        request = Request(url, headers={"User-Agent": "EmbodiChain MicroDuck replay"})
        with (
            urlopen(request, timeout=60) as response,
            NamedTemporaryFile(dir=path.parent, delete=False) as handle,
        ):
            temporary = Path(handle.name)
            shutil.copyfileobj(response, handle)
        if sha256_file(temporary) != digest:
            raise ValueError(f"Checksum mismatch for {url}")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def source_path(cache: Path, name: str, *, prepare: bool = False) -> Path:
    """Resolve or prepare a source checkout at the exact recorded commit."""
    repo, revision, paths = SOURCE_BRANCHES[name]
    path = cache / f"{name}-repo"
    url = f"https://github.com/{repo}.git"
    if not path.is_dir():
        if not prepare:
            raise FileNotFoundError(
                f"Missing {path}. Run the matching policy with --prepare."
            )
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as temporary:
            checkout = Path(temporary)
            subprocess.run(["git", "init", "--quiet"], cwd=checkout, check=True)
            subprocess.run(
                ["git", "remote", "add", "origin", url], cwd=checkout, check=True
            )
            subprocess.run(
                [
                    "git",
                    "fetch",
                    "--quiet",
                    "--depth",
                    "1",
                    "--filter=blob:none",
                    "origin",
                    revision,
                ],
                cwd=checkout,
                check=True,
            )
            subprocess.run(
                ["git", "sparse-checkout", "set", *paths], cwd=checkout, check=True
            )
            subprocess.run(
                ["git", "checkout", "--quiet", "--detach", revision],
                cwd=checkout,
                check=True,
            )
            try:
                checkout.rename(path)
            except OSError:
                if not path.is_dir():
                    raise
    current = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=path, text=True
    ).strip()
    remote = subprocess.check_output(
        ["git", "remote", "get-url", "origin"], cwd=path, text=True
    ).strip()
    edited = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", *paths], cwd=path
    ).returncode
    if (
        current != revision
        or remote != url
        or edited
        or not all((path / p).exists() for p in paths)
    ):
        raise ValueError(
            f"{path} does not contain the clean, pinned source {repo}@{revision}. Use a fresh --cache."
        )
    return path


def fixture_path(
    task: str,
    source: Path,
    cache: Path,
    duration: float,
    seed: int,
    *,
    prepare: bool = False,
) -> Path:
    """Resolve or export the community release reset for one task and seed."""
    target = cache / "fixtures-v1" / f"{task}-{seed}"
    if (target / "profile.json").is_file():
        return target
    if not prepare:
        raise FileNotFoundError(f"Missing {target}. Run --prepare for {task}.")
    target.parent.mkdir(parents=True, exist_ok=True)
    # The release scene builder has an older Warp/MuJoCo stack than the
    # EmbodiChain World. Only assets and numeric state cross this boundary.
    env = os.environ.copy()
    executable = env.get("MICRODUCK_SCENE_PREPARATION_PYTHON", sys.executable)
    prep_path = env.get("MICRODUCK_SCENE_PREPARATION_PYTHONPATH")
    if prep_path is not None:
        env["PYTHONPATH"] = prep_path
    elif executable != sys.executable:
        env.pop("PYTHONPATH", None)
    with TemporaryDirectory(dir=target.parent) as folder:
        build = Path(folder) / "fixture"
        subprocess.run(
            [
                executable,
                "-m",
                "_microduck._fixture_export",
                task,
                str(source),
                str(build),
                str(duration),
                str(seed),
            ],
            env=env,
            cwd=Path(__file__).resolve().parent.parent,
            check=True,
        )
        try:
            build.rename(target)
        except OSError:
            if not (target / "profile.json").is_file():
                raise
    return target


def actor_path(cache: Path, replay: Replay, *, prepare: bool = False) -> Path:
    """Resolve an ONNX actor by its source and content digest."""
    group = replay.model or replay.group
    if replay.group == "hd":
        tracked = cache / "hd-repo" / "models" / replay.file
        if tracked.is_file():
            return require_download(tracked, replay.sha256)
    path = cache / "models" / group / replay.file
    if prepare:
        return download(replay.url, path, replay.sha256)
    return require_download(path, replay.sha256)


def fallback_for(replay: Replay) -> Replay | None:
    """Select the matching gait for the lead-in and recovery of a one-shot."""
    if replay.group == "hd" and replay.motion in {"roll", "pick"}:
        name = (
            "hd-walk_observer_hd1910_823g_ft11000"
            if replay.mass
            else "hd-walk_observer_hd1910_5000"
        )
        return REPLAYS[name]
    if replay.motion == "roller-crouch":
        return REPLAYS["roller"]
    if replay.motion in {"pick", "roll", "kick-left", "kick-right", "jump"}:
        return REPLAYS["velstand"]
    return None


def load_script(path: Path) -> ModuleType:
    """Load a reset or actuator helper from a verified source checkout."""
    spec = importlib.util.spec_from_file_location("_microduck_release_helper", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
