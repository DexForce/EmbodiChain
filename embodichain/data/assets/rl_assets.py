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


"""Model and terrain archives for dexterous manipulation and rough locomotion."""

from __future__ import annotations

import open3d as o3d

from embodichain.data.constants import (
    EMBODICHAIN_DEFAULT_DATA_ROOT,
    EMBODICHAIN_DOWNLOAD_PREFIX,
)
from embodichain.data.dataset import EmbodiChainDataset

__all__ = [
    "UnitreeG1Rough",
    "G1RoughTerrains",
    "ShadowHandPen",
    "LeapHandCubeFaceTurn",
    "LeapHandCube",
]


class _RLAsset(EmbodiChainDataset):
    """Download an archive through the standard asset cache."""

    category: str = "robot_assets"
    archive_md5: str

    def __init__(self, data_root: str | None = None) -> None:
        name = type(self).__name__
        urls = [f"{EMBODICHAIN_DOWNLOAD_PREFIX}{self.category}/{name}.zip"]
        # Older dataset revisions stored the two hand tasks under robot_assets.
        if self.category == "task_assets":
            urls.append(f"{EMBODICHAIN_DOWNLOAD_PREFIX}robot_assets/{name}.zip")
        descriptor = o3d.data.DataDescriptor(urls, self.archive_md5)
        super().__init__(
            name,
            descriptor,
            EMBODICHAIN_DEFAULT_DATA_ROOT if data_root is None else data_root,
        )


class UnitreeG1Rough(_RLAsset):
    """Bundled model inputs for UnitreeG1Rough."""

    archive_md5 = "b2ff7af5456458a38f96c03dc4ae39db"


class G1RoughTerrains(_RLAsset):
    """Bundled model inputs for G1RoughTerrains."""

    category = "scene_assets"
    archive_md5 = "3799830bd532aa7047708f749fe462c3"


class ShadowHandPen(_RLAsset):
    """Bundled model inputs for ShadowHandPen."""

    category = "task_assets"
    archive_md5 = "5dc61ae6cfe2f993c2f27eba8103cb89"


class LeapHandCubeFaceTurn(_RLAsset):
    """Bundled model inputs for LeapHandCubeFaceTurn."""

    category = "task_assets"
    archive_md5 = "0dcc05a60e258a305af4e5bb49fc3e2c"


class LeapHandCube(_RLAsset):
    """Bundled model inputs for LeapHandCube."""

    archive_md5 = "96ecb448c72a8b21f8daba32fa3e4a41"


_ASSET_CATALOG: dict[str, dict[str, str]] = {
    name: {
        "class_path": f"{__name__}:{name}",
        "category": globals()[name].category.removesuffix("_assets"),
    }
    for name in __all__
}
