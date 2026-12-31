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

"""Standalone joint-space gripper presets."""

from __future__ import annotations

from embodichain.utils import configclass

from ..._gripper_pads import _ValidationJawCfg
from ._gripper_defaults import get_gripper_defaults

__all__ = ["AgxGripperCfg"]


@configclass
class AgxGripperCfg(_ValidationJawCfg):
    """Configure the AgileX AGX Gripper using native joint-space commands."""

    @classmethod
    def get_gripper_defaults(cls, variant: str | None = None) -> dict[str, object]:
        """Return the authored joint-space defaults without asset access."""
        return get_gripper_defaults(variant)

    @classmethod
    def standalone_gripper(cls) -> AgxGripperCfg:
        """Build a validation hand with its TCP between the opposing pads."""
        hand = cls._validation_hand(
            ("gripper_link1", "gripper_link2"),
            (0.0, 0.0, 0.132),
            opening_range=(0.001, 0.100),
            close_along_y=True,
            # The gap actuator is a geometryless slider in this URDF.
            drive={"armature": 0.02},
        )
        hand.root_props.newton_mimic_solref = (0.005, 1.0)
        hand.root_props.newton_mimic_solimp = (0.999, 0.9999, 0.001, 0.5, 2.0)
        return hand
