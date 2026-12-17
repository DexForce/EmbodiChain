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

from ...._native_gripper_defaults import _native_gripper_defaults


def get_gripper_defaults(variant: str | None = None) -> dict[str, object]:
    """Return the authored joint-space defaults without asset access."""
    return _native_gripper_defaults(
        variant,
        catalog_id="CobotMagicV70",
        model_id="cobotmagicv70",
        asset_path="CobotMagicArm/CobotMagicWithGripperV70.urdf",
        root_link="gripper_base",
        joint_limits={"joint7": [0.0, 0.035], "joint8": [0.0, 0.035]},
        open_positions={"joint7": 0.035, "joint8": 0.035},
        close_positions={"joint7": 0.0, "joint8": 0.0},
        effort=10.0,
        velocity=1.0,
        extract_subtree=True,
        mesh_paths={
            "../Visual/gripper_base_v70.dae": "CobotMagicArm/Visual/gripper_base_v70.dae",
            "../Collision/gripper_base_v70_acd.obj": "CobotMagicArm/Collision/gripper_base_v70_acd.obj",
            "../Visual/link7.dae": "CobotMagicArm/Visual/link7.dae",
            "../Collision/link7_acd.obj": "CobotMagicArm/Collision/link7_acd.obj",
            "../Visual/link8.dae": "CobotMagicArm/Visual/link8.dae",
            "../Collision/link8_acd.obj": "CobotMagicArm/Collision/link8_acd.obj",
        },
        reference_link="link6",
    )
