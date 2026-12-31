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

__all__ = ["WheelTecFA2FCfg"]


@configclass
class WheelTecFA2FCfg(_ValidationJawCfg):
    """Configure the WHEELTEC FA2F using native joint-space commands."""

    @classmethod
    def get_gripper_defaults(cls, variant: str | None = None) -> dict[str, object]:
        """Return the authored joint-space defaults without asset access."""
        return get_gripper_defaults(variant)

    @classmethod
    def standalone_gripper(cls) -> WheelTecFA2FCfg:
        """Build a validation hand with its TCP between the rotating fingers."""
        # The long rotating fingers need limited closing torque once their
        # planar faces contact the target, even with a full-stroke command.
        return cls._validation_hand(
            ("gripper_left_finger_1", "gripper_right_finger_1"),
            (0.0, 0.0, 0.110),
            opening_range=(0.023, 0.048),
            drive={
                "stiffness": 1.5,
                "damping": 0.07,
                "max_effort": 0.5,
                "armature": 0.0003,
            },
        )
