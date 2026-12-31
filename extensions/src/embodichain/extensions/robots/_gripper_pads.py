# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Pad contact settings shared by selected standalone parallel jaws."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Self
import xml.etree.ElementTree as ET

from embodichain.lab.sim.cfg import (
    LinkPhysicsOverrideCfg,
    NewtonCollisionPropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
)

from ._native_urdf import _NativeJointSpaceGripperCfg

__all__: list[str] = []


def _parallel_pad_contacts(pads: Sequence[str]) -> dict[str, LinkPhysicsOverrideCfg]:
    """Resist spin and reduce compression at the two opposing Newton contacts."""
    return {
        "jaw_contacts": LinkPhysicsOverrideCfg(
            link_names_expr=list(pads),
            attrs=RigidBodyPhysicsCfg(
                collision_props=NewtonCollisionPropertiesCfg(priority=1, condim=4),
                material_props=NewtonRigidBodyMaterialCfg(
                    solref=(0.005, 1.0),
                    solimp=(0.995, 0.9999, 0.001, 0.5, 2.0),
                    torsional_friction=0.01,
                ),
            ),
        )
    }


class _ValidationJawCfg(_NativeJointSpaceGripperCfg):
    """Joint-space presets that also supply an independent validation hand."""

    @classmethod
    def _validation_hand(
        cls,
        pads: tuple[str, str],
        center: tuple[float, float, float],
        *,
        opening_range: tuple[float, float],
        close_along_y: bool = False,
        drive: dict[str, float] | None = None,
    ) -> Self:
        """Place the TCP on the measured pad surfaces for this hand only."""
        hand = cls.from_dict({"joint_drive_props": drive} if drive else {})
        hand.pad_links = pads
        hand.min_opening_width, hand.max_opening_width = opening_range
        component = hand.urdf_cfg.components["hand"]
        tree = ET.parse(component["urdf_path"])
        hand.collision_links = tuple(
            link.attrib["name"] for link in tree.findall("link[collision]")
        )
        x, y, z = center
        hand.default_root_from_tcp = [
            [0.0, -1.0, 0.0, x] if close_along_y else [1.0, 0.0, 0.0, x],
            [1.0, 0.0, 0.0, y] if close_along_y else [0.0, 1.0, 0.0, y],
            [0.0, 0.0, 1.0, z],
            [0.0, 0.0, 0.0, 1.0],
        ]
        hand.root_from_contact_frame = [
            row.copy() for row in hand.default_root_from_tcp
        ]
        if not hand.link_attrs:
            hand.link_attrs = _parallel_pad_contacts(pads)
        # The stage initializes its own hand and translation joints.
        hand.init_qpos = None
        hand.init_qpos_joint_names = None
        return hand

    def to_dict(self) -> dict[str, object]:
        """Preserve the stage's explicit removal of the hand-only reset order."""
        data = super().to_dict()
        if (
            self.pad_links
            and self.init_qpos is None
            and self.init_qpos_joint_names is None
        ):
            data.update(init_qpos=None, init_qpos_joint_names=None)
        return data
