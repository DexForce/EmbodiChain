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

from ...._gripper_pads import _ValidationJawCfg
from ._v70_defaults import get_gripper_defaults

__all__ = ["CobotMagicV70Cfg"]


@configclass
class CobotMagicV70Cfg(_ValidationJawCfg):
    """Configure the CobotMagic V70 gripper using native joint-space commands."""

    @classmethod
    def get_gripper_defaults(cls, variant: str | None = None) -> dict[str, object]:
        """Return the authored joint-space defaults without asset access."""
        return get_gripper_defaults(variant)

    @classmethod
    def standalone_gripper(cls) -> CobotMagicV70Cfg:
        """Build a validation hand with its TCP between the opposing pads."""
        return cls._validation_hand(
            ("link7", "link8"),
            (0.0, 0.0, 0.135),
            opening_range=(0.001, 0.070),
            close_along_y=True,
            # Build 6 N at a 40 mm opening, below the native 10 N cap.
            drive={"stiffness": 300.0, "damping": 20.0},
        )
