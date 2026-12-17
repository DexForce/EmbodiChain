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

"""Native ROKAE arm presets."""

from __future__ import annotations

from typing import ClassVar
from embodichain.utils import configclass

from .._native_urdf import _NativeSingleArmCfg

__all__ = ["RokaeSR3Cfg", "RokaeSR5Cfg"]


@configclass
class RokaeSR3Cfg(_NativeSingleArmCfg):
    """Configure the ROKAE SR3 native arm and its end-link kinematics."""

    _catalog_id = "RokaeSR3"
    _asset_path = "Rokae/SR3/SR3.urdf"
    _chains = {"arm": ("base_link", "ee_link")}


@configclass
class RokaeSR5Cfg(_NativeSingleArmCfg):
    """Configure the ROKAE SR5 native arm and its end-link kinematics."""

    _catalog_id = "RokaeSR5"
    _asset_path = "Rokae/SR5/SR5.urdf"
    _chains = {"arm": ("base_link", "ee_link")}
