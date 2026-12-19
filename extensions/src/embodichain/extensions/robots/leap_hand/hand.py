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

"""Standalone LEAP Hand from the official cube task USD."""

from __future__ import annotations

from typing import ClassVar
from embodichain.utils import configclass

from .._native_usd import _NativeUsdCfg

__all__ = ["LeapHandCfg"]


@configclass
class LeapHandCfg(_NativeUsdCfg):
    """Configure the right LEAP hand without the cube or scene props."""

    _catalog_id = "LeapHand"
    _asset_path = "LeapHandCubeFaceTurn/usd/leap_cube_top_layer.usdc"
    _prim_path = "/leap_rh/Geometry/leap_mount"
    _groups = {
        "eef": (
            *(
                f"{finger}_{joint}"
                for finger in ("if", "mf", "rf")
                for joint in ("mcp", "rot", "pip", "dip")
            ),
            "th_cmc",
            "th_axl",
            "th_mcp",
            "th_ipl",
        ),
    }
