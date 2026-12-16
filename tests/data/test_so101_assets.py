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

"""Validate the separate SO101 upstream and VisACD asset caches."""

from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZipFile

import pytest

from embodichain.data import constants, get_data_class, get_data_path
from embodichain.extensions.robots.the_robot_studio.so101 import assets as so101_assets

pytestmark = pytest.mark.no_sim


@pytest.fixture
def upstream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "upstream"
    files = {
        "so101_new_calib.urdf": b'<robot name="so101"/>',
        "assets/body.stl": b"verified mesh data",
        "LICENSE": b"Apache-2.0 fixture license",
    }
    for relative, content in files.items():
        path = root / (
            relative if relative == "LICENSE" else f"Simulation/SO101/{relative}"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    monkeypatch.setattr(so101_assets, "_SOURCE_ROOT", root.as_uri())
    monkeypatch.setattr(
        so101_assets,
        "_URDF_MD5",
        hashlib.md5(files["so101_new_calib.urdf"]).hexdigest(),
    )
    monkeypatch.setattr(
        so101_assets,
        "_FILES",
        {name: hashlib.sha256(content).hexdigest() for name, content in files.items()},
    )
    return root


def test_so101_cache_reuses_verified_files_and_repairs_mesh(
    upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = str(tmp_path / "embodichain_data")
    asset = so101_assets.SO101FollowerAssets(root)
    extracted = Path(asset.extract_dir)
    assert (extracted / "LICENSE").read_bytes() == (upstream / "LICENSE").read_bytes()
    assert (extracted / "so101_new_calib.urdf").read_bytes() == (
        upstream / "Simulation/SO101/so101_new_calib.urdf"
    ).read_bytes()
    with monkeypatch.context() as context:
        context.setattr(
            so101_assets,
            "urlopen",
            lambda *args, **kwargs: pytest.fail(
                "Verified cache must not be downloaded again"
            ),
        )
        context.setattr(constants, "EMBODICHAIN_DEFAULT_DATA_ROOT", root)
        context.setattr(so101_assets, "EMBODICHAIN_DEFAULT_DATA_ROOT", root)
        assert Path(get_data_path("SO101FollowerAssets/so101_new_calib.urdf")) == (
            extracted / "so101_new_calib.urdf"
        )
    mesh = extracted / "assets/body.stl"
    mesh.write_bytes(b"truncated download")
    so101_assets.SO101FollowerAssets(root)
    assert mesh.read_bytes() == b"verified mesh data"


def test_so101_rejects_changed_source_without_publishing_unverified_mesh(
    upstream: Path, tmp_path: Path
) -> None:
    (upstream / "Simulation/SO101/assets/body.stl").write_bytes(b"changed source")
    root = tmp_path / "embodichain_data"
    with pytest.raises(ValueError, match="checksum mismatch for body.stl"):
        so101_assets.SO101FollowerAssets(str(root))
    asset_dir = root / "extract" / so101_assets.SO101FollowerAssets.cache_prefix
    assert not (asset_dir / "assets/body.stl").exists()
    assert list((asset_dir / "assets").iterdir()) == []


def test_so101_downloads_the_versioned_archive_under_the_stable_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "robot_assets/SO101FollowerVisACD8.zip"
    archive.parent.mkdir()
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("so101_new_calib.urdf", b'<robot name="so101"/>')
        bundle.writestr("assets/", b"")
        bundle.writestr("assets/jaw.stl", b"mesh")
    cache = tmp_path / "cache"
    monkeypatch.setattr(
        so101_assets, "EMBODICHAIN_DOWNLOAD_PREFIX", tmp_path.as_uri() + "/"
    )
    monkeypatch.setattr(
        so101_assets.SO101FollowerVis,
        "archive_md5",
        hashlib.md5(archive.read_bytes()).hexdigest(),
    )
    dataset = get_data_class("SO101FollowerVis")(data_root=str(cache))
    urdf = Path(dataset.extract_dir) / "so101_new_calib.urdf"
    assert urdf.parent == cache / "extract/SO101FollowerVis"
    assert urdf.read_bytes() == b'<robot name="so101"/>'
    assert (urdf.parent / "assets/jaw.stl").read_bytes() == b"mesh"
