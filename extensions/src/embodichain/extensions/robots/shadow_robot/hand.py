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

"""Standalone Shadow Hand from the official pen task USD."""

from __future__ import annotations

from typing import ClassVar
from embodichain.utils import configclass

from .._native_usd import _NativeUsdCfg

__all__ = ["ShadowHandCfg"]


@configclass
class ShadowHandCfg(_NativeUsdCfg):
    """Configure the hand, wrist and forearm without the pen or scene props."""

    _catalog_id = "ShadowHand"
    _asset_path = "ShadowHandPen/usd/shadow_pen.usdc"
    _prim_path = "/tn__MuJoCoModel_nB/Geometry/tn__robot0handmount_vFjD"
    _groups = {
        "eef": tuple(
            f"robot0:{finger}J{index}"
            for finger, count in (
                ("FF", 4),
                ("MF", 4),
                ("RF", 4),
                ("LF", 5),
                ("TH", 5),
                ("WR", 2),
            )
            for index in range(count)
        ),
    }
