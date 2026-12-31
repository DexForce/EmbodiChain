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

from typing import Any, Literal

from embodichain.utils import configclass

from ..._gripper_pads import _ValidationJawCfg
from ._gripper_defaults import get_gripper_defaults, get_pgc_140_50_m_defaults

__all__ = ["DHPGC14050Cfg", "DHPGC14050MCfg"]


@configclass
class DHPGC14050Cfg(_ValidationJawCfg):
    """Configure the DH-Robotics PGC-140-50 using native joint-space commands."""

    @classmethod
    def get_gripper_defaults(cls, variant: str | None = None) -> dict[str, object]:
        """Return the authored joint-space defaults without asset access."""
        return get_gripper_defaults(variant)

    @classmethod
    def standalone_gripper(cls) -> DHPGC14050Cfg:
        """Build a validation hand with its TCP between the opposing pads."""
        return cls._validation_hand(
            ("finger1_link", "finger2_link"),
            (0.0, 0.0, 0.123),
            opening_range=(0.001, 0.050),
            close_along_y=True,
            drive={"stiffness": 350.0, "damping": 20.0},
        )


@configclass
class DHPGC14050MCfg(_ValidationJawCfg):
    """Configure the DH-Robotics PGC-140-50-M using native joint-space commands."""

    @classmethod
    def get_gripper_defaults(cls, variant: str | None = None) -> dict[str, object]:
        """Return joint commands and optional antipodal contact geometry."""
        return get_pgc_140_50_m_defaults(variant)

    def _build_defaults(self, init_dict: dict[str, Any] | None = None) -> None:
        super()._build_defaults(init_dict)
        if self.variant == "antipodal":
            # Both fingers open at zero. The validation stage adds three axes
            # and initializes the complete joint order itself.
            self.init_qpos_joint_names = None

    @classmethod
    def standalone_gripper(
        cls, *, physics: Literal["default", "newton"] = "default"
    ) -> DHPGC14050MCfg:
        """Build a long-finger hand for the validator's physics backend.

        Args:
            physics: Pass the same backend as to GraspValidator. The Default
                stage needs more preload to prevent slip. On Newton that
                preload causes the object to rotate between the slender pads.
        """
        if physics not in ("default", "newton"):
            raise ValueError("physics must be default or newton")
        stiffness, damping = (350.0, 20.0) if physics == "default" else (100.0, 12.0)
        hand = cls._validation_hand(
            ("finger1", "finger2"),
            (0.0, 0.0, 0.17),
            opening_range=(0.005, 0.053),
            close_along_y=True,
            drive={"stiffness": stiffness, "damping": damping, "armature": 0.04},
        )
        if physics == "newton":
            material = hand.link_attrs["jaw_contacts"].attrs.material_props
            material.static_friction = material.dynamic_friction = 1.25
        return hand
