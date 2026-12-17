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

"""Native ABB arm presets."""

from __future__ import annotations

from typing import ClassVar
from embodichain.utils import configclass

from .._native_urdf import _NativeSingleArmCfg

__all__ = ["ABBIRB1200Cfg", "ABBIRB2600Cfg"]


@configclass
class ABBIRB1200Cfg(_NativeSingleArmCfg):
    """Configure the ABB IRB 1200-5/0.9 native arm and its end-link kinematics."""

    _catalog_id = "ABBIRB1200"
    _asset_path = "ABB/IRB1200_5_90/IRB1200_5_90.urdf"
    _chains = {"arm": ("base_link", "ee_link")}


@configclass
class ABBIRB2600Cfg(_NativeSingleArmCfg):
    """Configure the ABB IRB 2600-12/1.65 native arm and its end-link kinematics."""

    _catalog_id = "ABBIRB2600"
    _asset_path = "ABB/IRB2600_12_165/IRB2600_12_165.urdf"
    _chains = {"arm": ("base_link", "ee_link")}
