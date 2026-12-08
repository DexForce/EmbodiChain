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

"""Tianyi 2.0 Pro simulation preset."""

from __future__ import annotations

from typing import ClassVar

from embodichain.utils import configclass

from .._cfg import _XHumanoidCfg

__all__ = ["XHumanoidTianyi2ProCfg"]


@configclass
class XHumanoidTianyi2ProCfg(_XHumanoidCfg):
    """Configure the 21-joint Tianyi with arm IK at its native wrist links."""

    _model_uid = "XHumanoidTianyi2Pro"
    _asset_urdf = "XHumanoidTianyi2Pro/tianyi_urdf.urdf"
    _body_parts: ClassVar[dict[str, tuple[str, ...]]] = {
        "torso": (
            "first_leg_pitch_joint",
            "second_leg_pitch_joint",
            "waist_pitch_joint",
            "body_yaw_joint",
        ),
        "head": ("head_yaw_joint", "head_pitch_joint", "head_roll_joint"),
    }
    _arm_root = "body_yaw_link"
    _arm_tips = ("wrist_roll_l_link", "wrist_roll_r_link")
    _initial_height = 0.001  # Clearance above the neutral base collider.
    _right_wrist_roll_joint = "wrist_roll_r_joinst"  # Authored URDF spelling.
