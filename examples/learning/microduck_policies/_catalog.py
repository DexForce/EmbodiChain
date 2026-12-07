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
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import Request, urlopen

POLLEN = "pollen-robotics/microduck_rl"
POLLEN_REV = "29fe1f1a50ba2f05f196c3979da8b42622413d21"
POLLEN_MODELS_REV = "236d1835b03ac7b45d962efbf2fe3a6940206112"
BAM_REV = "7aa9bb8c2d6d926fb60972e3de121893a3d7d6ec"
SOURCE_BRANCHES = {
    "pollen": (POLLEN, POLLEN_REV, ("scripts", "src/mjlab_microduck")),
    "bam": ("Rhoban/bam", BAM_REV, ("bam",)),
}
POLICY_URL = f"https://huggingface.co/pollen-robotics/microduck-policies/resolve/{POLLEN_MODELS_REV}"


@dataclass(frozen=True)
class Replay:
    """Asset identity and presentation timing for a public policy."""

    file: str
    motion: str
    seconds: float
    sha256: str
    group: str = "official"
    model: str | None = None
    mass: float | None = None
    source_url: str | None = None

    @property
    def url(self) -> str:
        return self.source_url or f"{POLICY_URL}/{self.file}"


REPLAYS = {
    "standup": Replay(
        "alpha_stand.onnx",
        "getup",
        4,
        "1569268713e40deea795dd2922dba50d3621e15a872855408b6b1b125b1c094b",
    ),
    "sitstand": Replay(
        "alpha_sitstand.onnx",
        "sit",
        7,
        "a6f102d9fd655782ba85bfffe18175c34621da719cffcdd673be7982a06fc254",
    ),
    "roulade": Replay(
        "roulade.onnx",
        "roll",
        4.5,
        "3d60da08fc13f29c1b57f41977aa898132c0d60042100149d8e775affcbca32b",
    ),
    "kick-left": Replay(
        "ball_kick_left.onnx",
        "kick-left",
        2.5,
        "d6928284dccd3dd61e08bf2f760effa74309fbefd97b2b31afb2a60f526d196a",
    ),
    "kick-right": Replay(
        "ball_kick_right.onnx",
        "kick-right",
        2.5,
        "147a32c388c6b19111b3ac3b550a9a6dc8b8bf267118af4d8c3712522eedb5af",
    ),
}
WALK_HANDOFF = Replay(
    "velstand.onnx",
    "velstand",
    7,
    "ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a",
)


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


def actor_path(cache: Path, replay: Replay, *, prepare: bool = False) -> Path:
    """Resolve an ONNX actor by its source and content digest."""
    group = replay.model or replay.group
    path = cache / "models" / group / replay.file
    if prepare:
        return download(replay.url, path, replay.sha256)
    return require_download(path, replay.sha256)


def fallback_for(replay: Replay) -> Replay | None:
    """Use the official gait for the lead-in and recovery of one-shot moves."""
    if replay.motion in {"roll", "kick-left", "kick-right"}:
        return WALK_HANDOFF
    return None
