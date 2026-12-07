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

"""Local V3 source archive for the Tiangong 3.0."""

from __future__ import annotations

from .._assets import _XHumanoidSourceAsset

__all__ = ["XHumanoidTiangong3"]


class XHumanoidTiangong3(_XHumanoidSourceAsset):
    """Prepare the Tiangong 3.0 URDF in the standard asset cache.

    Args:
        data_root: Asset root containing ``source/tiangong3_urdf-V3.zip``.
    """

    cache_prefix = "XHumanoidTiangong3"
    archive_name = "tiangong3_urdf-V3.zip"
    archive_md5 = "a1bc2299c3af5d5d608199418435ecc1"
    source_directory = "tiangong3_urdf-V3"
    ros_package = "tiangong3_0_V2_urdf"
    urdf_name = "tiangong3.urdf"
