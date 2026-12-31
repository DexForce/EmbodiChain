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
        catalog_id="DH_PGC_140_50",
        model_id="dh_pgc_140_50",
        asset_path="DH_PGC_140_50/DH_PGC_140_50.urdf",
        root_link="base_link",
        joint_limits={"finger1_joint": [0.0, 0.025], "finger2_joint": [0.0, 0.025]},
        # Both prismatic axes point inward. Each finger travels 25 mm to close.
        open_positions={"finger1_joint": 0.0, "finger2_joint": 0.0},
        close_positions={"finger1_joint": 0.025, "finger2_joint": 0.025},
        effort=140.0,
        velocity=1.0,
    )


def get_pgc_140_50_m_defaults(variant: str | None = None) -> dict[str, object]:
    """Return joint commands and optional antipodal contact geometry."""
    defaults = _native_gripper_defaults(
        None if variant == "antipodal" else variant,
        catalog_id="DH_PGC_140_50_M",
        model_id="dh_pgc_140_50_m",
        asset_path="DH_PGC_140_50_M/DH_PGC_140_50_M.urdf",
        root_link="base_link",
        joint_limits={"FINGER1": [0.0, 0.025], "FINGER2": [0.0, 0.025]},
        open_positions={"FINGER1": 0.0, "FINGER2": 0.0},
        close_positions={"FINGER1": 0.025, "FINGER2": 0.025},
        effort=140.0,
        velocity=1.0,
    )
    if variant == "antipodal":
        # Both jaws move along the hand's Y axis. Keep the contact frame
        # between the long pads, 22 mm behind the tips.
        contact = [
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.170],
            [0.0, 0.0, 0.0, 1.0],
        ]
        defaults.update(
            default_root_from_tcp=[row.copy() for row in contact],
            root_from_contact_frame=contact,
            min_opening_width=0.005,
            max_opening_width=0.053,
            collision_links=["base_link", "finger1", "finger2"],
            pad_links=["finger1", "finger2"],
            grasp_generators=["antipodal_parallel_jaw"],
        )
    return defaults
