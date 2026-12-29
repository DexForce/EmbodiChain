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

"""Prepare the pinned RP1 assets, USD converter and PartyMimic ONNX."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import urlopen

__all__: list[str] = []

_CACHE = Path.home() / ".cache/embodichain/partymimic"
_PARTYMIMIC = "c3da040573cb9ce06dfa6a2ee007873dcec0c076"
_RP1 = "19081d6f9fd5b613a304a7749f5886b30eb7a022"
_ROBOT_DIR = Path("data/rp1_28dof_mjlab")
_XML = "rp1_28dof.xml"
_MODEL = "rp1_sparse5"
_MODEL_FILES = (f"{_MODEL}.onnx", f"{_MODEL}.yaml")
_RECEIPT = f"{_MODEL}.provenance.json"
_HUB_REPO = "DexForceAI/embodichain_model"
_HUB_DIRECTORY = "policies/rp1-partymimic-sparse5"
_HUB_REVISION = "0a5bf9a5ad1e89061bf68d25d769407f79ca5492"
_TORSO_MANIFEST = "robot_assets/RP1PartyMimicTorsoV1/waist_yaw_link.json"
_TORSO_REVISION = "1dc67f7017587ac2a97dd7330ca1068d7fc4f966"
_TORSO_MESH = Path("meshes/waist_yaw_link.STL")
_TORSO_SHA256 = "49884688768d95db6031cb81c0b8f29a8c834a36d87266b9c7cd8a116ffdd351"
_DEMO_SHA256 = {
    f"{_MODEL}.onnx": "aa30fd54a1a2601aa9e4c9b6e81fb4700cac2810a00f5e133c1710c8f2213688",
    f"{_MODEL}.yaml": "5ac442ce2ec67ad323d91afbdc4f0fc2b684c432b962669ed31173a1da21cc26",
}
_CONVERTER_REQUIREMENTS = (
    "mujoco-usd-converter==0.10.0",
    "mujoco-core==4.0.1",
    "newton-usd-schemas==0.7.0",
    "usd-exchange==3.0.1",
)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _upstream(path: Path) -> None:
    path.mkdir(exist_ok=True)
    git = ["git", "-C", str(path)]
    if not (path / ".git").is_dir():
        subprocess.run([*git, "init", "--quiet"], check=True)
    current = subprocess.run(
        [*git, "rev-parse", "--verify", "HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ).stdout.strip()
    if current != _PARTYMIMIC:
        url = "https://github.com/Roboparty/PartyMimic.git"
        subprocess.run([*git, "config", "remote.origin.url", url], check=True)
        subprocess.run(
            [
                *git,
                "sparse-checkout",
                "set",
                "src",
                "tools",
                "assets/rp1_28dof_mjlab",
                "assets/motions/kneel_crawl/rp1",
            ],
            check=True,
        )
        subprocess.run(
            [
                *git,
                "-c",
                "http.version=HTTP/1.1",
                "fetch",
                "--depth=1",
                "--filter=blob:none",
                "origin",
                _PARTYMIMIC,
            ],
            check=True,
        )
        subprocess.run(
            [*git, "checkout", "--detach", "--quiet", _PARTYMIMIC], check=True
        )
    for name in (
        "pyproject.toml",
        "uv.lock",
        "README.md",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
    ):
        if not (path / name).is_file():
            data = subprocess.check_output([*git, "show", f"{_PARTYMIMIC}:{name}"])
            (path / name).write_bytes(data)


def _robot(upstream: Path) -> None:
    path = upstream / _ROBOT_DIR
    if (path / _XML).is_file():
        return
    path.parent.mkdir(exist_ok=True)
    url = f"https://codeload.github.com/Roboparty/rp1_description/tar.gz/{_RP1}"
    with TemporaryDirectory(dir=path.parent) as directory:
        prepared = Path(directory) / path.name
        mesh_dir = prepared / "meshes"
        mesh_dir.mkdir(parents=True)
        with (
            urlopen(url, timeout=60) as response,
            tarfile.open(fileobj=response, mode="r|gz") as archive,
        ):
            for member in archive:
                parts = PurePosixPath(member.name).parts
                if (
                    member.isfile()
                    and len(parts) >= 3
                    and parts[:2] == (f"rp1_description-{_RP1}", "meshes")
                    and ".." not in parts
                ):
                    target = mesh_dir.joinpath(*parts[2:])
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with (
                        archive.extractfile(member) as data,
                        target.open("wb") as stream,
                    ):
                        shutil.copyfileobj(data, stream)
        if not list(mesh_dir.glob("*.STL")):
            raise RuntimeError("The pinned RP1 archive contained no expected meshes.")
        shutil.copyfile(upstream / "assets/rp1_28dof_mjlab" / _XML, prepared / _XML)
        prepared.replace(path)


def _repair_torso(robot: Path) -> None:
    """Refresh the prepared RP1 torso visual at its authored mesh path."""
    target = robot / _TORSO_MESH
    if target.is_file() and _sha256(target) == _TORSO_SHA256:
        return

    from huggingface_hub import hf_hub_download

    manifest = Path(
        hf_hub_download(
            repo_id="DexForceAI/embodichain_data",
            repo_type="dataset",
            filename=_TORSO_MANIFEST,
            revision=_TORSO_REVISION,
            endpoint="https://huggingface.co",
            token=False,
        )
    )
    source = json.loads(manifest.read_text(encoding="utf-8"))
    if (
        source["cache_path"] != _TORSO_MESH.as_posix()
        or source["sha256"] != _TORSO_SHA256
    ):
        raise RuntimeError("Unexpected RP1 torso asset manifest.")

    with TemporaryDirectory(dir=target.parent) as directory:
        staging = Path(directory) / target.name
        with (
            urlopen(source["source_url"], timeout=60) as response,
            staging.open("wb") as stream,
        ):
            shutil.copyfileobj(response, stream)
        if _sha256(staging) != _TORSO_SHA256:
            raise RuntimeError(
                "The downloaded RP1 torso visual has an unexpected hash."
            )
        staging.replace(target)


def _converter(cache: Path) -> None:
    path = cache / "converter"
    python = path / "bin/python"
    if not python.is_file():
        subprocess.run(
            ["uv", "venv", "--python", sys.executable, str(path)], check=True
        )
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python), *_CONVERTER_REQUIREMENTS],
        check=True,
    )


def scene_paths(root: Path) -> dict[str, Path]:
    """Locate the inputs used to build a standalone RP1 carrying scene."""
    robot = root / "upstream" / _ROBOT_DIR
    return {
        "robot_xml": robot / _XML,
        "torso": robot / _TORSO_MESH,
        "converter": root / "converter/bin/python",
    }


def prepare_scene(root: Path, *, offline: bool) -> dict[str, Path]:
    """Verify the scene resources and prepare missing files when allowed."""
    from embodichain.data.dataset import _dataset_download_lock

    paths = scene_paths(root)
    if not offline:
        with _dataset_download_lock(str(root), "partymimic"):
            if not paths["robot_xml"].is_file():
                upstream = root / "upstream"
                _upstream(upstream)
                _robot(upstream)
            _repair_torso(paths["robot_xml"].parent)
            if not paths["converter"].is_file():
                _converter(root)
    for key, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing RP1 scene resource {key}: {path}")
    if _sha256(paths["torso"]) != _TORSO_SHA256:
        raise ValueError("The cached RP1 torso does not match the pinned mesh.")
    return paths
