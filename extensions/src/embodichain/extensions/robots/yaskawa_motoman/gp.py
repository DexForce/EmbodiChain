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

"""Native Yaskawa arm presets."""

from __future__ import annotations

from typing import ClassVar
from embodichain.utils import configclass

from .._native_urdf import _NativeSingleArmCfg

__all__ = ["MotomanGP7Cfg", "MotomanGP12Cfg"]


@configclass
class MotomanGP7Cfg(_NativeSingleArmCfg):
    """Configure the Yaskawa Motoman GP7 native arm and its end-link kinematics."""

    _catalog_id = "MotomanGP7"
    _asset_path = "Motoman/GP7/GP7.urdf"
    _chains = {"arm": ("base_link", "ee_link")}


@configclass
class MotomanGP12Cfg(_NativeSingleArmCfg):
    """Configure the Yaskawa Motoman GP12 native arm and its end-link kinematics."""

    _catalog_id = "MotomanGP12"
    _asset_path = "Motoman/GP12/GP12.urdf"
    _chains = {"arm": ("base_link", "ee_link")}
