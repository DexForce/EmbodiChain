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
        catalog_id="WheelTecFA2F",
        model_id="wheeltecfa2f",
        asset_path="WheelTecFA2F/WheelTecFA2F.urdf",
        root_link="gripper_root_1",
        joint_limits={"left_joint": [0.0, 0.67], "right_joint": [0.0, 0.67]},
        open_positions={"left_joint": 0.0, "right_joint": 0.0},
        close_positions={"left_joint": 0.67, "right_joint": 0.67},
        effort=1000.0,
        velocity=1.0,
    )
