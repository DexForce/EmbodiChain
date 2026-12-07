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

"""Prepared PBR asset archive for the Tianyi 2.0 Pro."""

from __future__ import annotations

from .._assets import _XHumanoidAsset

__all__ = ["XHumanoidTianyi2Pro"]


class XHumanoidTianyi2Pro(_XHumanoidAsset):
    """Load the Tianyi 2.0 Pro URDF with embedded PBR visuals.

    Args:
        data_root: Asset root containing ``source/XHumanoidTianyi2Pro-PBR-v1.zip``.
    """

    cache_prefix = "XHumanoidTianyi2ProPBRV1"
    archive_name = "XHumanoidTianyi2Pro-PBR-v1.zip"
    archive_md5 = "80ed3fd9365536f5b0695cab29d2fc9d"
