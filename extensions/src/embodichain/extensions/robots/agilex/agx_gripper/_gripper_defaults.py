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
        catalog_id="AgxGripper",
        model_id="agxgripper",
        asset_path="AgxGripper/agx_gripper.urdf",
        root_link="gripper_base",
        joint_limits={
            "gripper": [0.0, 0.1],
            "gripper_joint1": [0.0, 0.05],
            "gripper_joint2": [-0.05, 0.0],
        },
        open_positions={
            "gripper": 0.1,
            "gripper_joint1": 0.05,
            "gripper_joint2": -0.05,
        },
        close_positions={"gripper": 0.0, "gripper_joint1": 0.0, "gripper_joint2": 0.0},
        effort=10.0,
        velocity=3.0,
    )
