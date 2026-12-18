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

"""The original Unitree H1 USD humanoid."""

from __future__ import annotations

from typing import ClassVar
from embodichain.utils import configclass

from .._native_usd import _NativeUsdCfg

__all__ = ["UnitreeH1Cfg"]


@configclass
class UnitreeH1Cfg(_NativeUsdCfg):
    """Configure the 19-axis H1 USD in a fixed-base standing preview."""

    _catalog_id = "UnitreeH1"
    _asset_path = "UnitreeH1Usd/H1_usd/h1.usda"
    _prim_path = "/h1"
    _spawn_height = 0.98
    _groups = {
        "waist": ("torso_joint",),
        **{
            f"{side}_leg": tuple(
                f"{side}_{joint}_joint"
                for joint in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
            )
            for side in ("left", "right")
        },
        **{
            f"{side}_arm": tuple(
                f"{side}_{joint}_joint"
                for joint in (
                    "shoulder_pitch",
                    "shoulder_roll",
                    "shoulder_yaw",
                    "elbow",
                )
            )
            for side in ("left", "right")
        },
    }
