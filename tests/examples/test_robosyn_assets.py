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
    sources = (
        root / "embodichain/extensions/tasks/configs/tasks/gensim/robosyn/sources.yaml"
    )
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


def test_rejects_corrupt_member_in_pinned_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _pinned_example(tmp_path, monkeypatch, corrupt_scene=True)
    with pytest.raises(ValueError, match="Archive member digest differs"):
        runpy.run_path(str(script), run_name="__main__")
    assert not (tmp_path / "state/asset-inputs.json").exists()
