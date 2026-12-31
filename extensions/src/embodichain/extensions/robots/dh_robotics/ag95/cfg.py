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

__all__ = ["DHAG95Cfg"]


@configclass
class DHAG95Cfg(_ValidationJawCfg):
    """Configure the DH-Robotics AG-95 using native joint-space commands."""

    @classmethod
    def get_gripper_defaults(cls, variant: str | None = None) -> dict[str, object]:
        """Return the authored joint-space defaults without asset access."""
        return get_gripper_defaults(variant)

    @classmethod
    def standalone_gripper(cls) -> DHAG95Cfg:
        """Build a validation hand with its TCP between the opposing pads."""
        # A full-stroke position command can otherwise force the four-bar
        # linkage through the contact and pull followers away from the leader.
        hand = cls._validation_hand(
            ("left_finger_pad", "right_finger_pad"),
            # Place the contact frame on the flat pad, beyond the inner
            # knuckle that can otherwise hold a block ahead of both pads.
            (0.0405, 0.0143, 0.173),
            opening_range=(0.002, 0.095),
            drive={
                "stiffness": 6.0,
                "damping": 0.2,
                "max_effort": 0.65,
                "armature": 0.0002,
            },
        )
        hand.root_props.newton_mimic_solref = (0.005, 1.0)
        hand.root_props.newton_mimic_solimp = (0.999, 0.9999, 0.001, 0.5, 2.0)
        return hand
