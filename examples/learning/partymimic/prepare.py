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

import argparse
from collections.abc import Mapping
from hashlib import file_digest
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

__all__ = ["main"]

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


def _publish_policy(
    temporary: Path, output: Path, provenance: Mapping[str, str | float]
) -> None:
    receipt = {
        **provenance,
        "artifacts": {name: _sha256(temporary / name) for name in _MODEL_FILES},
    }
    (temporary / _RECEIPT).write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    for name in (*_MODEL_FILES, _RECEIPT):
        (temporary / name).replace(output / name)


def _download_policy(output: Path, upstream: Path) -> None:
    from huggingface_hub import hf_hub_download

    provenance = {
        "hub_repo_id": _HUB_REPO,
        "hub_filename": f"{_HUB_DIRECTORY}/{_MODEL_FILES[0]}",
        "hub_revision": _HUB_REVISION,
        "partymimic_revision": _PARTYMIMIC,
        "rp1_description_revision": _RP1,
        "export_check_clips": "assets/motions/kneel_crawl/rp1",
        "robot_xml_sha256": _sha256(upstream / _ROBOT_DIR / _XML),
    }
    with TemporaryDirectory(dir=output) as directory:
        temporary = Path(directory)
        for name in _MODEL_FILES:
            source = Path(
                hf_hub_download(
                    repo_id=_HUB_REPO,
                    filename=f"{_HUB_DIRECTORY}/{name}",
                    revision=_HUB_REVISION,
                    endpoint="https://huggingface.co",
                    token=False,
                )
            )
            if _sha256(source) != _DEMO_SHA256[name]:
                raise RuntimeError(
                    f"The downloaded PartyMimic demo file {name} has an unexpected hash."
                )
            shutil.copyfile(source, temporary / name)
        _publish_policy(temporary, output, provenance)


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


def _check_export(path: Path) -> float | None:
    try:
        import onnxruntime as ort
    except ImportError:
        return None

    import numpy as np

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    with np.load(path.with_suffix(".check.npz"), allow_pickle=False) as vector:
        (actual,) = session.run(
            ["action"], {item.name: vector[item.name] for item in session.get_inputs()}
        )
        error = float(np.max(np.abs(actual - vector["action"])))
    if not np.isfinite(error) or error > 1e-4:
        raise RuntimeError(f"Official ONNX fixture error {error} exceeds 1e-4.")
    return error


def _export(checkpoint: Path, upstream: Path, output: Path) -> None:
    receipt = output / _RECEIPT
    provenance: dict[str, str | float] = {
        "checkpoint_sha256": _sha256(checkpoint),
        "partymimic_revision": _PARTYMIMIC,
        "rp1_description_revision": _RP1,
        "export_check_clips": "assets/motions/kneel_crawl/rp1",
        "robot_xml_sha256": _sha256(upstream / _ROBOT_DIR / _XML),
    }
    if receipt.is_file() and all((output / name).is_file() for name in _MODEL_FILES):
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        if all(previous.get(key) == value for key, value in provenance.items()) and all(
            previous.get("artifacts", {}).get(name) == _sha256(output / name)
            for name in _MODEL_FILES
        ):
            return
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "TORCH_FORCE_WEIGHTS_ONLY_LOAD": "1",
        "PYTHONPATH": str(upstream / "src"),
        "MOTION_DIR": str(upstream / "assets/motions/kneel_crawl/rp1"),
    }
    with TemporaryDirectory(dir=output) as directory:
        temporary = Path(directory)
        subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "--with",
                "onnx",
                "--python",
                sys.executable,
                "python",
                "tools/export_deploy_onnx.py",
                str(checkpoint),
                str(temporary / _MODEL_FILES[0]),
            ],
            cwd=upstream,
            env=env,
            check=True,
        )
        if (error := _check_export(temporary / _MODEL_FILES[0])) is not None:
            provenance["onnx_max_abs_error"] = error
        _publish_policy(temporary, output, provenance)


def main() -> None:
    """Prepare the assets and a runnable RP1 sparse5 deployment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Export a local sparse5 checkpoint. Omit to download the demo ONNX.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True) if args.checkpoint else None
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    from embodichain.data.dataset import _dataset_download_lock

    _CACHE.mkdir(parents=True, exist_ok=True)
    upstream = _CACHE / "upstream"
    with _dataset_download_lock(str(_CACHE), "partymimic"):
        _upstream(upstream)
        _robot(upstream)
        _repair_torso(upstream / _ROBOT_DIR)
        _converter(_CACHE)
        if checkpoint is None:
            _download_policy(output, upstream)
        else:
            _export(checkpoint, upstream, output)
    print(output / f"{_MODEL}.onnx")


if __name__ == "__main__":
    main()
