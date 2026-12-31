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

"""Model-owned asset paths and native joint-space commands."""

from __future__ import annotations

from ..._native_gripper_defaults import _native_gripper_defaults


def get_gripper_defaults(variant: str | None = None) -> dict[str, object]:
    """Return the authored joint-space defaults without asset access."""
    return _native_gripper_defaults(
        variant,
        catalog_id="ZH_CTM2F110",
        model_id="zh_ctm2f110",
        asset_path="ZH_CTM2F110/ZH_CTM2F110.urdf",
        root_link="base_link",
        joint_limits={
            "leftinn_joint": [-1.0, 0.0],
            "left_kckle_joint": [-1.0, 1.0],
            "rightinn_joint": [-1.0, 0.0],
            "right_kckle_joint": [-1.0, 1.0],
            "leftfinger_joint": [0.0, 1.0],
            "rightfinger_joint": [0.0, 1.0],
        },
        open_positions={
            "leftinn_joint": -1.0,
            "left_kckle_joint": 1.0,
            "rightinn_joint": -1.0,
            "right_kckle_joint": 1.0,
            "leftfinger_joint": 1.0,
            "rightfinger_joint": 1.0,
        },
        # At 0.036 rad the pads clear each other by about 0.045 mm.
        close_positions={
            "leftinn_joint": -0.036,
            "left_kckle_joint": 0.036,
            "rightinn_joint": -0.036,
            "right_kckle_joint": 0.036,
            "leftfinger_joint": 0.036,
            "rightfinger_joint": 0.036,
        },
        # Tune the full-close drive for compliant contact on both backends.
        stiffness=0.75,
        damping=0.075,
        effort=1.0,
        velocity=2.0,
        armature=0.001,
    )
