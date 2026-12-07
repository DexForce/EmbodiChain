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

"""Published PBR asset archive for the Tianyi 2.0 Pro."""

from __future__ import annotations

import open3d as o3d

from embodichain.data.constants import (
    EMBODICHAIN_DEFAULT_DATA_ROOT,
    EMBODICHAIN_DOWNLOAD_PREFIX,
)
from embodichain.data.dataset import EmbodiChainDataset

__all__ = ["XHumanoidTianyi2Pro"]


class XHumanoidTianyi2Pro(EmbodiChainDataset):
    """Cache the Tianyi 2.0 Pro URDF and its material-bearing GLB meshes.

    Args:
        data_root: Optional override for the EmbodiChain asset cache root.
    """

    cache_prefix = "XHumanoidTianyi2ProPBRV1"

    def __init__(self, data_root: str | None = None) -> None:
        descriptor = o3d.data.DataDescriptor(
            f"{EMBODICHAIN_DOWNLOAD_PREFIX}robot_assets/XHumanoidTianyi2Pro-PBR-v1.zip",
            "80ed3fd9365536f5b0695cab29d2fc9d",
        )
        root = EMBODICHAIN_DEFAULT_DATA_ROOT if data_root is None else data_root
        super().__init__(self.cache_prefix, descriptor, root)
