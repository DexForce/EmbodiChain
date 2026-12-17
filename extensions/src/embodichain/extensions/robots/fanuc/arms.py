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

"""Native FANUC arm presets."""

from __future__ import annotations

from typing import ClassVar
from embodichain.utils import configclass

from .._native_urdf import _NativeSingleArmCfg

__all__ = ["FanucM20iACfg", "FanucR2000iCCfg"]


@configclass
class FanucM20iACfg(_NativeSingleArmCfg):
    """Configure the FANUC M-20iA native arm and its end-link kinematics."""

    _catalog_id = "FanucM20iA"
    _asset_path = "Fanuc/M_20iA/M_20iA.urdf"
    _chains = {"arm": ("base", "ee_link")}


@configclass
class FanucR2000iCCfg(_NativeSingleArmCfg):
    """Configure the FANUC R-2000iC/165F native arm and its end-link kinematics."""

    _catalog_id = "FanucR2000iC"
    _asset_path = "Fanuc/R_2000iC_165F/R_2000iC_165F.urdf"
    _chains = {"arm": ("base", "ee_link")}
