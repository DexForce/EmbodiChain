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

"""Asset preparation must also work from the installed examples tree."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import runpy
import shutil
import sys
from zipfile import ZipFile

import pytest
import yaml

pytestmark = pytest.mark.no_sim

_EXAMPLE = Path("examples/gensim/robosyn/prepare_assets.py")
_SOURCES = Path(
    "extensions/src/embodichain/extensions/tasks/configs/tasks/gensim/robosyn/sources.yaml"
)
_ASSETS = {
    "inputs/assets/Franka/robot.urdf": b'<robot name="arm"/>',
    "variants/scene.obj": b"v 0 0 0\n",
}


def test_wheel_example_finds_pinned_manifest_outside_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed = tmp_path / "prefix/share/embodichain" / _EXAMPLE
    installed.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[2] / _EXAMPLE, installed)
    monkeypatch.chdir(tmp_path)
    archive = tmp_path / "wrong.zip"
    archive.write_bytes(b"not a pinned archive")
    monkeypatch.setattr(
        sys,
        "argv",
        [str(installed), str(archive), "--task", "10", "--state-root", "state"],
    )
    # The digest check must run against the packaged manifest before extraction.
    with pytest.raises(ValueError, match="Archive SHA-256 differs"):
        runpy.run_path(str(installed), run_name="__main__")
    assert not (tmp_path / "state").exists()


def _pinned_example(
    root: Path, monkeypatch: pytest.MonkeyPatch, *, corrupt_scene: bool = False
) -> Path:
    script = root / _EXAMPLE
    script.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[2] / _EXAMPLE, script)
    members = {
        **_ASSETS,
        "inputs/assets/helper.py": b"raise AssertionError",
        "variants/old_labels.pt": b"stale",
        "home/.cache/collision.obj": b"old mesh",
    }
    manifest = {
        "files": {name: sha256(data).hexdigest() for name, data in members.items()},
        "robot_asset_roots": {"Franka": "inputs/assets/Franka"},
    }
    # Pin the entire ZIP even in the negative case, so only member validation can fail.
    if corrupt_scene:
        members["variants/scene.obj"] = b"changed"
    archive = root / "scene.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("scene/manifest.json", json.dumps(manifest))
        for name, data in members.items():
            bundle.writestr("scene/" + name, data)
        bundle.writestr("scene/variants/unlisted.obj", b"not in the manifest")
    source = {
        "repository": "test/assets",
        "revision": "test",
        "path": archive.name,
        "sha256": sha256(archive.read_bytes()).hexdigest(),
        "source_root": "scene",
    }
    sources = root / _SOURCES
    sources.parent.mkdir(parents=True)
    sources.write_text(
        yaml.safe_dump({"archives": {"task10_franka_generated": source}})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            str(archive),
            "--task",
            "10",
            "--state-root",
            str(root / "state"),
        ],
    )
    return script


def test_stages_only_manifest_assets_and_reuses_robot_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _pinned_example(tmp_path, monkeypatch)
    state = tmp_path / "state"
    scene = state / "data/RoboSynAssets/task10"
    link = state / "data/Franka"
    for _ in range(2):
        runpy.run_path(str(script), run_name="__main__")
        assert link.is_symlink() and not link.readlink().is_absolute()
        assert link.resolve(strict=True) == scene / "inputs/assets/Franka"
        receipt = state / "asset-inputs.json"
        assert json.loads(receipt.read_bytes())["files"] == {
            name: sha256(data).hexdigest() for name, data in _ASSETS.items()
        }
        assert {
            p: p.read_bytes() for p in state.rglob("*") if p.is_file() and p != receipt
        } == {scene / name: data for name, data in _ASSETS.items()}


def test_interrupted_receipt_can_be_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _pinned_example(tmp_path, monkeypatch)
    receipt = tmp_path / "state/asset-inputs.json"
    original = Path.open

    def interrupt(path: Path, mode: str = "r", *args, **kwargs):
        stream = original(path, mode, *args, **kwargs)
        if mode in ("xb", "wb") and path.name == receipt.name:
            with stream:
                stream.write(b"{")
            raise OSError("disk full")
        return stream

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", interrupt)
        with pytest.raises(OSError, match="disk full"):
            runpy.run_path(str(script), run_name="__main__")
    assert not receipt.exists()
    runpy.run_path(str(script), run_name="__main__")
    assert json.loads(receipt.read_bytes())["task"] == "task10"


def test_rejects_corrupt_member_in_pinned_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _pinned_example(tmp_path, monkeypatch, corrupt_scene=True)
    with pytest.raises(ValueError, match="Archive member digest differs"):
        runpy.run_path(str(script), run_name="__main__")
    assert not (tmp_path / "state/asset-inputs.json").exists()


def test_split_scene_reuses_only_the_selected_robot_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / _EXAMPLE
    script.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[2] / _EXAMPLE, script)
    dataset = tmp_path / "dataset"
    dataset.mkdir()

    def pack(name: str, member: str, payload: bytes) -> dict:
        path = dataset / name
        with ZipFile(path, "w") as bundle:
            bundle.writestr(member, payload)
            bundle.writestr("unlisted.obj", b"not selected")
        return {
            "path": name,
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "files": {member: sha256(payload).hexdigest()},
        }

    manifest = {
        "scenes": {
            "task10": pack(
                "scene.zip", "variants/scene.obj", _ASSETS["variants/scene.obj"]
            )
        },
        "robots": {"franka": ["Franka", "Robotiq"], "tianji": ["TianjiMarvin"]},
        "components": {
            "Franka": pack("franka.zip", "robot.urdf", b"arm"),
            "Robotiq": pack("hand.zip", "pad.stl", b"pad"),
            "TianjiMarvin": pack("tianji.zip", "robot.urdf", b"dual"),
        },
    }
    index = dataset / "manifest.json"
    index.write_text(json.dumps(manifest))
    source = {
        "repository": "test/assets",
        "revision": "test",
        "path": index.name,
        "sha256": sha256(index.read_bytes()).hexdigest(),
    }
    sources = tmp_path / _SOURCES
    sources.parent.mkdir(parents=True)
    sources.write_text(yaml.safe_dump({"scene_assets": source}))
    requested = set()

    def download(*, repo_id: str, repo_type: str, revision: str, filename: str) -> str:
        assert (repo_id, repo_type, revision) == ("test/assets", "dataset", "test")
        requested.add(filename)
        return str(dataset / filename)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    for robot, model, payload in (
        ("franka", "Franka", b"arm"),
        ("tianji", "TianjiMarvin", b"dual"),
    ):
        state = tmp_path / robot
        requested.clear()
        offline = ["--dataset-root", str(dataset)] if robot == "tianji" else []
        monkeypatch.setattr(
            sys,
            "argv",
            [
                str(script),
                "--task",
                "10",
                "--robot",
                robot,
                *offline,
                "--state-root",
                str(state),
            ],
        )
        runpy.run_path(str(script), run_name="__main__")
        data = state / "data"
        assert (
            data / "RoboSynAssets/task10/variants/scene.obj"
        ).read_bytes() == _ASSETS["variants/scene.obj"]
        assert (data / model).is_symlink()
        assert (data / model / "robot.urdf").read_bytes() == payload
        if robot == "franka":
            assert requested == {"manifest.json", "scene.zip", "franka.zip", "hand.zip"}
            assert (data / "Robotiq/pad.stl").read_bytes() == b"pad"
            assert not (data / "TianjiMarvin").exists()
        else:
            assert not requested
            assert not (data / "Robotiq").exists()
            assert not (data / "Franka").exists()
        assert not list(data.rglob("unlisted.obj"))

    (dataset / "tianji.zip").write_bytes(b"wrong robot")
    with pytest.raises(ValueError, match="SHA-256"):
        runpy.run_path(str(script), run_name="__main__")
    index.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        runpy.run_path(str(script), run_name="__main__")
