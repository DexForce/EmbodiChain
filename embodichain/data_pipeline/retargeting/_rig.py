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

"""Robot-owned calibration resolved once for motion import or export."""

from __future__ import annotations

from dataclasses import MISSING
import math
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation
from pathlib import Path

import torch
from embodichain.compute.kinematics.tree import TreeKinematics
from embodichain.utils import configclass
from embodichain.utils.math import matrix_from_quat

__all__ = ["RetargetRig"]

SIDES = ("left", "right")
FRAMES = (
    "pelvis",
    "chest",
    *(
        f"{side}_{part}"
        for side in SIDES
        for part in ("hip", "knee", "ankle", "shoulder", "elbow", "wrist")
    ),
)


@configclass
class RetargetRig:
    """Named calibration for one floating-base robot. All angles are in radians.

    The reference is the URDF zero pose. Each optional seed maps a common axis
    label to a signed joint name. Missing coordinates start at the rest posture.
    The semantically identified pelvis need not be the floating link.
    """

    asset: Path = MISSING
    joints: tuple[str, ...] = MISSING
    rest: tuple[float, ...] = MISSING
    root: str = MISSING
    frames: dict[str, str] = MISSING
    seeds: dict[str, str] = {}
    rates: tuple[float, ...] = ()
    speed_limit: float | None = None
    capsule_length: str = "segment"

    def check(self) -> None:
        """Reject ambiguous or incomplete mappings before reading a dataset."""
        self.validate()
        if set(self.frames) != set(FRAMES) or len(set(self.frames.values())) != len(
            FRAMES
        ):
            raise ValueError(
                "Expected distinct links for all bilateral semantic frames"
            )
        if self.root not in (self.frames["pelvis"], self.frames["chest"]):
            raise ValueError("Floating link must represent pelvis or chest")
        names = [v.removeprefix("-") for v in self.seeds.values()]
        if len(set(names)) != len(names) or not set(names) <= set(self.joints):
            raise ValueError("Joint seeds must name distinct robot joints")
        if self.capsule_length not in ("total", "segment"):
            raise ValueError("Invalid capsule length convention")
        if (
            not self.joints
            or len(set(self.joints)) != len(self.joints)
            or len(self.rest) != len(self.joints)
            or not all(map(math.isfinite, self.rest))
            or len(self.limits) != len(self.joints)
            or not all(math.isfinite(x) and x > 0 for x in self.limits)
        ):
            raise ValueError("Expected a rest pose and positive speed limit per joint")

    @property
    def limits(self) -> tuple[float, ...]:
        """Maximum joint rates in the declared tracking order."""
        if self.speed_limit is None:
            return self.rates
        return (
            tuple(min(x, self.speed_limit) for x in self.rates)
            if self.rates
            else (self.speed_limit,) * len(self.joints)
        )


class Skeleton:
    """Static geometry and calibrated frame indices for a batch of clips."""

    def __init__(self, rig: RetargetRig, device: torch.device) -> None:
        rig.check()
        self.rig = rig
        self.xml = rig.asset.read_text()
        self.tree = TreeKinematics(self.xml, rig.joints, device=device)
        if self.tree.link_names[0] != rig.root:
            raise ValueError("Profile root differs from the URDF")
        self.links = tuple(rig.frames[name] for name in FRAMES)
        self.indices = self.tree.link_indices(self.links)
        self.root = self.links.index(rig.root)
        zero = torch.zeros((1, 7 + len(rig.joints)), device=device)
        zero[:, 6] = 1
        p, r = self.forward(zero)
        self.p, self.r = p[0], r[0]
        self.soles = []
        doc = ET.fromstring(self.xml)
        for side in SIDES:
            index = FRAMES.index(side + "_ankle")
            foot = doc.find(f"link[@name='{self.links[index]}']")
            pads = []
            for shape in foot.findall("collision"):
                origin = shape.find("origin")
                attrs = origin.attrib if origin is not None else {}
                pos = list(map(float, attrs.get("xyz", "0 0 0").split()))
                axis = Rotation.from_euler(
                    "xyz", list(map(float, attrs.get("rpy", "0 0 0").split()))
                ).as_matrix()[:, 2]
                primitive = shape.find("geometry")[0]
                if primitive.tag not in ("sphere", "cylinder"):
                    raise ValueError(
                        "Ankle collision must use sphere or cylinder sole pads"
                    )
                pads.append(
                    [
                        *pos,
                        *axis,
                        float(primitive.get("radius")),
                        float(primitive.get("length", "0")) * 0.5,
                    ]
                )
            if not pads:
                raise ValueError("Missing sole collision geometry")
            self.soles.append((index, zero.new_tensor(pads)))
        self.rest = zero.new_tensor(rig.rest)
        self.seeds = {
            key: (
                rig.joints.index(name.removeprefix("-")),
                -1 if name.startswith("-") else 1,
            )
            for key, name in rig.seeds.items()
        }

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """World poses in semantic frame order."""
        v = torch.zeros_like(x[:, :3])
        fk = self.tree.evaluate(
            x[:, :3],
            matrix_from_quat(x[:, 3:7]),
            x[:, 7:],
            v,
            v,
            torch.zeros_like(x[:, 7:]),
        )
        return fk.position.index_select(1, self.indices), fk.rotation.index_select(
            1, self.indices
        )

    def clearance(self, p: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """Lowest point of either foot, including cylinder tilt."""
        lows = []
        for index, pads in self.soles:
            up = r[:, index, 2]
            tilt = (up @ pads[:, 3:6].T).abs()
            radius, half = pads[:, 6], pads[:, 7]
            extent = half * tilt + radius * torch.where(
                half > 0, (1 - tilt.square()).clamp_min(0).sqrt(), 1.0
            )
            lows.append(p[:, index, 2] + (up @ pads[:, :3].T - extent).amin(1))
        return torch.stack(lows).amin(0)
