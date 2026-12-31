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

"""Download the existing Robotiq asset archives."""

from __future__ import annotations

import os

import open3d as o3d

from embodichain.data.dataset import EmbodiChainDataset
from embodichain.data.constants import (
    EMBODICHAIN_DOWNLOAD_PREFIX,
    EMBODICHAIN_DEFAULT_DATA_ROOT,
)

__all__ = ["Robotiq"]

_EEF_ASSET_DIRECTORY = "eef_assets"


class Robotiq(EmbodiChainDataset):
    """Dataset class for the Robotiq robotic gripper.

    Reference:
        https://robotiq.com/products/adaptive-grippers#Two-Finger-Gripper

    Directory structure:
        Robotiq/
            robotiq_arg2f_85/
                robotiq_arg2f_85.urdf
            robotiq_arg2f_140/
                robotiq_arg2f_140.urdf

    Example usage:
        >>> from embodichain.extensions.robots.robotiq.assets import Robotiq
        >>> dataset = Robotiq()
        or
        >>> from embodichain.data import get_data_path
        >>> print(get_data_path("Robotiq/robotiq_arg2f_85/robotiq_arg2f_85.urdf"))
        >>> print(get_data_path("Robotiq/robotiq_arg2f_140/robotiq_arg2f_140.urdf"))

    Args:
        data_root: Optional cache root; defaults to ``EMBODICHAIN_DATA_ROOT``.
    """

    cache_prefix = "Robotiq_V3"

    def __init__(self, data_root: str | None = None) -> None:
        data_descriptor = o3d.data.DataDescriptor(
            os.path.join(
                EMBODICHAIN_DOWNLOAD_PREFIX, _EEF_ASSET_DIRECTORY, "Robotiq_V3.zip"
            ),
            "d1255635da8021c16bd66c7d4c22d380",
        )
        path = EMBODICHAIN_DEFAULT_DATA_ROOT if data_root is None else data_root

        super().__init__(self.cache_prefix, data_descriptor, path)
