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

"""The SO101 resource ID resolves the versioned eight-hull archive."""

from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZipFile

import pytest

from embodichain.data import get_data_class
from embodichain.extensions.robots.the_robot_studio.so101 import assets

pytestmark = pytest.mark.no_sim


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
    monkeypatch.setattr(assets, "EMBODICHAIN_DOWNLOAD_PREFIX", tmp_path.as_uri() + "/")
    monkeypatch.setattr(
        assets.SO101FollowerVis,
        "archive_md5",
        hashlib.md5(archive.read_bytes()).hexdigest(),
    )
    dataset = get_data_class("SO101FollowerVis")(data_root=str(cache))
    urdf = Path(dataset.extract_dir) / "so101_new_calib.urdf"
    assert urdf.parent == cache / "extract/SO101FollowerVis"
    assert urdf.read_bytes() == b'<robot name="so101"/>'
    assert (urdf.parent / "assets/jaw.stl").read_bytes() == b"mesh"
