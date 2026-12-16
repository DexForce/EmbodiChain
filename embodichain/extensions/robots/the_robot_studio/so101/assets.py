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

"""SO101 follower with eight VisACD hulls for the fixed jaw and housing."""

from __future__ import annotations

import open3d as o3d

from embodichain.data.constants import (
    EMBODICHAIN_DEFAULT_DATA_ROOT,
    EMBODICHAIN_DOWNLOAD_PREFIX,
)
from embodichain.data.dataset import EmbodiChainDataset

__all__ = ["SO101FollowerVis"]


class SO101FollowerVis(EmbodiChainDataset):
    """Download the SO101 follower URDF, meshes and motor references.

    The fixed jaw and housing use eight VisACD hulls. The servo retains its
    own collider. Load the robot with
    ``get_data_path("SO101FollowerVis/so101_new_calib.urdf")``.

    Args:
        data_root: Optional asset cache root.
    """

    archive_md5: str = "62a7fb8d809e67b8858018870722d51c"

    def __init__(self, data_root: str | None = None) -> None:
        descriptor = o3d.data.DataDescriptor(
            f"{EMBODICHAIN_DOWNLOAD_PREFIX}robot_assets/SO101FollowerVisACD8.zip",
            self.archive_md5,
        )
        root = EMBODICHAIN_DEFAULT_DATA_ROOT if data_root is None else data_root
        super().__init__(type(self).__name__, descriptor, root)
