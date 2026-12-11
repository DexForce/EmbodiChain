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

"""Tiangong 3.0 V3 simulation preset."""

from __future__ import annotations

from typing import ClassVar

from embodichain.utils import configclass

from .._cfg import _XHumanoidCfg

__all__ = ["XHumanoidTiangong3Cfg"]

_LEG_JOINTS = (
    "hip_pitch",
    "hip_roll",
    "hip_yaw",
    "knee_pitch",
    "ankle_pitch",
    "ankle_roll",
)


@configclass
class XHumanoidTiangong3Cfg(_XHumanoidCfg):
    """Configure the 31-joint Tiangong with arm IK at its native TCP links."""

    _model_uid = "XHumanoidTiangong3"
    _asset_urdf = "XHumanoidTiangong3/tiangong3.urdf"
    _body_parts: ClassVar[dict[str, tuple[str, ...]]] = {
        "left_leg": tuple(f"{joint}_l_joint" for joint in _LEG_JOINTS),
        "right_leg": tuple(f"{joint}_r_joint" for joint in _LEG_JOINTS),
        "waist": ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"),
        "head": ("head_yaw_joint", "head_pitch_joint"),
    }
    _arm_root = "waist_pitch_link"
    _arm_tips = ("left_tcp_link", "right_tcp_link")
    _initial_height = 1.0  # Neutral foot colliders lie 0.99914 m below pelvis.
