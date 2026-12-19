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

"""Rainbow Robotics RB-Y1 preset."""

from __future__ import annotations

from typing import ClassVar
from embodichain.utils import configclass

from .._native_urdf import _NativeUrdfCfg

__all__ = ["RainbowY1Cfg"]


@configclass
class RainbowY1Cfg(_NativeUrdfCfg):
    """Configure both arms, both grippers, torso and head of the fixed-base RB-Y1."""

    _catalog_id = "RainbowY1"
    _asset_path = "RainbowY1/RainbowY1.urdf"
    _groups = {
        "torso": tuple(f"torso_{index}" for index in range(6)),
        "head": ("head_0", "head_1"),
        "left_arm": tuple(f"left_arm_{index}" for index in range(7)),
        "right_arm": tuple(f"right_arm_{index}" for index in range(7)),
        "left_eef": ("gripper_finger_l1", "gripper_finger_l2"),
        "right_eef": ("gripper_finger_r1", "gripper_finger_r2"),
    }
    _chains = {
        "left_arm": ("left_arm_base", "ee_left"),
        "right_arm": ("right_arm_base", "ee_right"),
    }
