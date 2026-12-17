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

"""Standalone left and right Inspire Hand URDF presets."""

from __future__ import annotations

from typing import Any, ClassVar
from xml.etree import ElementTree

from embodichain.data import get_data_path
from embodichain.utils import configclass

from ..._native_urdf import _NativeUrdfCfg

__all__ = ["InspireHandCfg"]


@configclass
class InspireHandCfg(_NativeUrdfCfg):
    """Configure the independent native joints of either Inspire Hand."""

    side: str = "right"
    """Native hand side, either left or right."""

    _catalog_id = "InspireHand"
    _asset_path = "InspireHand/InspireRightHand/InspireRightHand.urdf"
    _spawn_height = 0.3
    _drive = (100.0, 10.0, 10.0)

    def _resolve_asset(self, options: dict[str, Any]) -> str:
        self.side = options.get("side", self.side)
        if self.side not in ("left", "right"):
            raise ValueError(f"Invalid Inspire Hand side: {self.side!r}.")
        folder = f"Inspire{self.side.title()}Hand"
        return get_data_path(
            options.get("fpath") or f"InspireHand/{folder}/{folder}.urdf"
        )

    def _get_groups(
        self, joints: dict[str, ElementTree.Element]
    ) -> dict[str, list[str]]:
        return {"eef": list(joints)}
