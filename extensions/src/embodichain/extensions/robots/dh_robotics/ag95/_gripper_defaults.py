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
        catalog_id="DH_AG95",
        model_id="dh_ag95",
        asset_path="DH_AG95/dh_ag95.urdf",
        root_link="ag95_body",
        joint_limits={
            "left_finger_joint": [-0.01, 0.94],
            "left_inner_knuckle_joint": [-0.01, 0.94],
            "left_outer_knuckle_joint": [0.0, 0.93],
            "right_finger_joint": [-0.01, 0.94],
            "right_inner_knuckle_joint": [-0.01, 0.94],
            "right_outer_knuckle_joint": [-0.01, 0.94],
        },
        open_positions={
            "left_finger_joint": 0.0,
            "left_inner_knuckle_joint": 0.0,
            "left_outer_knuckle_joint": 0.0,
            "right_finger_joint": 0.0,
            "right_inner_knuckle_joint": 0.0,
            "right_outer_knuckle_joint": 0.0,
        },
        close_positions={
            "left_finger_joint": 0.93,
            "left_inner_knuckle_joint": 0.93,
            "left_outer_knuckle_joint": 0.93,
            "right_finger_joint": 0.93,
            "right_inner_knuckle_joint": 0.93,
            "right_outer_knuckle_joint": 0.93,
        },
        effort=50.0,
        velocity=2.1,
        extract_subtree=True,
        reference_link="world",
    )
