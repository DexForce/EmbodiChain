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

"""Native KUKA arm presets."""

from __future__ import annotations

from typing import ClassVar

from embodichain.utils import configclass

from .._native_urdf import _NativeSingleArmCfg

__all__ = ["KukaKR6R700Cfg", "KukaKR6R900Cfg"]


@configclass
class KukaKR6R700Cfg(_NativeSingleArmCfg):
    """Configure the KUKA KR 6 R700 sixx native arm and its end-link kinematics."""

    _catalog_id: ClassVar[str] = "KukaKR6R700"
    _asset_path = "KUKA/KR6_R700_sixx/KR6_R700_sixx.urdf"
    _chains = {"arm": ("base_link", "ee_link")}


@configclass
class KukaKR6R900Cfg(_NativeSingleArmCfg):
    """Configure the KUKA KR 6 R900 sixx native arm and its end-link kinematics."""

    _catalog_id: ClassVar[str] = "KukaKR6R900"
    _asset_path = "KUKA/KR6_R900_sixx/KR6_R900_sixx.urdf"
    _chains = {"arm": ("base_link", "ee_link")}
