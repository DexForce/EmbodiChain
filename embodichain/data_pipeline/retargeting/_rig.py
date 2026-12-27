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
from embodichain.compute.kinematics.tree import LinkKinematics, TreeKinematics
from embodichain.utils import configclass
from embodichain.utils.math import matrix_from_quat

from ._support import Feet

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
HIPS = [FRAMES.index(side + "_hip") for side in SIDES]
ANKLES = [FRAMES.index(side + "_ankle") for side in SIDES]


@configclass
class RetargetRig:
    """Named calibration for one floating-base robot. All angles are in radians.

    The reference is the URDF zero pose. Each optional seed maps a common axis
    label to a signed joint name. Missing coordinates start at the rest posture.
    The semantically identified pelvis need not be the floating link.

    Each ``ik_weights`` entry overrides the position and rotation weights of
    one body part on both sides. ``support_radius`` bounds the horizontal
    stance correction in meters relative to the hip midpoint.
    ``leg_adjustment`` bounds the vertical stance-leg shortening in meters.
    Set both ``foot_gap`` (meters) and ``max_abduction``
    (radians) to enable lateral clearance proposals with signed hip rolls.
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
    ik_weights: dict[str, tuple[float, float]] = {}
    support_radius: float = 0.008
    leg_adjustment: float = 0.012
    foot_gap: float = 0.0
    max_abduction: float = 0.0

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
        if not math.isfinite(self.support_radius) or self.support_radius <= 0:
            raise ValueError(
                "The support correction radius must be positive and finite"
            )
        parts = {name.split("_")[-1] for name in FRAMES}
        for part, pair in self.ik_weights.items():
            if (
                part not in parts
                or not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or not all(
                    isinstance(w, (int, float)) and math.isfinite(w) and w >= 0
                    for w in pair
                )
            ):
                raise ValueError(
                    "Expected position and rotation weights per semantic body part"
                )
        for value in (self.foot_gap, self.max_abduction, self.leg_adjustment):
            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    "Expected finite nonnegative weights and foot constraints"
                )
        if self.foot_gap or self.max_abduction:
            if not (self.foot_gap and self.max_abduction) or not all(
                side + "_hip_roll" in self.seeds for side in SIDES
            ):
                raise ValueError(
                    "Foot separation needs a gap, an angle cap and both hip roll axes"
                )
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
        for index in ANKLES:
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

        self.legs = self._leg_chains(doc, device)

    def _leg_chains(
        self, doc: ET.Element, device: torch.device
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        # Only coordinates below the ankles' common ancestor may change.
        # In particular, a chest-rooted model must not move the waist.
        joints = {j.find("child").attrib["link"]: j for j in doc.findall("joint")}
        chains = []
        for ankle, _ in self.soles:
            link = self.links[ankle]
            chain = []
            while link in joints:
                chain.append(link)
                link = joints[link].find("parent").attrib["link"]
            chains.append(chain)
        shared = set.intersection(*map(set, chains))
        legs = []
        for chain in chains:
            links = [
                n for n in chain if n not in shared and joints[n].get("type") != "fixed"
            ]
            columns, axes, slides = [], [], []
            for name in links:
                joint = joints[name]
                columns.append(self.rig.joints.index(joint.attrib["name"]))
                axis = joint.find("axis")
                xyz = "1 0 0" if axis is None else axis.attrib["xyz"]
                axes.append([float(v) for v in xyz.split()])
                slides.append(joint.get("type") == "prismatic")
            legs.append(
                (
                    self.tree.link_indices(links),
                    torch.tensor(columns, device=device, dtype=torch.long),
                    torch.nn.functional.normalize(
                        self.rest.new_tensor(axes).reshape(-1, 3), dim=1
                    ),
                    torch.tensor(slides, device=device, dtype=torch.bool)[:, None],
                )
            )

        return legs

    def _evaluate(self, x: torch.Tensor) -> LinkKinematics:
        v = torch.zeros_like(x[:, :3])
        return self.tree.evaluate(
            x[:, :3],
            matrix_from_quat(x[:, 3:7]),
            x[:, 7:],
            v,
            v,
            torch.zeros_like(x[:, 7:]),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """World poses in semantic frame order."""
        fk = self._evaluate(x)
        return fk.position.index_select(1, self.indices), fk.rotation.index_select(
            1, self.indices
        )

    def forward_batches(
        self, poses: torch.Tensor, batch: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bound the FK workspace while retaining clip order for temporal filters."""
        positions, rotations = zip(*(self.forward(x) for x in poses.split(batch)))
        return torch.cat(positions), torch.cat(rotations)

    def correct_feet(
        self, poses: torch.Tensor, point: torch.Tensor, offset: torch.Tensor
    ) -> torch.Tensor:
        """Damped differential IK at the moving contact patches, with fixed root."""
        fk = self._evaluate(poses)
        q = poses[:, 7:].clone()
        for i, (links, columns, axes, slide) in enumerate(self.legs):
            if not columns.numel():
                continue
            axis = (fk.rotation.index_select(1, links) @ axes[..., None]).squeeze(-1)
            lever = point[:, i, None] - fk.position.index_select(1, links)
            linear = torch.where(slide, axis, torch.linalg.cross(axis, lever))
            angular = torch.where(slide, 0.0, axis)
            # Resist foot rotation and ill-conditioned extension at a straight knee.
            system = linear @ linear.mT + 0.14**2 * (angular @ angular.mT)
            system.diagonal(dim1=-2, dim2=-1).add_(0.045**2)
            rhs = linear @ offset[:, i, :, None]
            step = torch.linalg.solve_ex(system, rhs).result.squeeze(-1)
            q[:, columns] += step.clamp(-0.08, 0.08)
        return q

    @staticmethod
    def _pad_minimum(pads: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
        """Minimum projection of local sphere and cylinder pads onto a unit axis."""
        tilt = (axis @ pads[:, 3:6].T).abs()
        radius, half = pads[:, 6], pads[:, 7]
        extent = half * tilt + radius * torch.where(
            half > 0, (1 - tilt.square()).clamp_min(0).sqrt(), 1.0
        )
        return (axis @ pads[:, :3].T - extent).amin(1)

    def feet(self, p: torch.Tensor, r: torch.Tensor) -> Feet:
        """Resolve toe and heel support from the calibrated sphere/cylinder pads."""
        local, heights = [], []
        for i, pads in self.soles:
            down = -r[:, i, None, 2, :]
            axis = pads[:, 3:6]
            half = pads[:, 7:8]
            axial = (down * axis).sum(-1, keepdim=True)
            radial = torch.where(half > 0, down - axial * axis, down)
            points = (
                pads[:, :3]
                + half * axial.sign() * axis
                + pads[:, 6:7] * torch.nn.functional.normalize(radial, dim=-1, eps=1e-6)
            )
            z = p[:, i, 2:3] - (down * points).sum(-1)
            low = z.amin(1)
            # Share nearly coplanar heel and forefoot pads in a flat stance.
            mask = (z < low[:, None] + 0.001).unsqueeze(-1)
            local.append((points * mask).sum(1) / mask.sum(1))
            heights.append(low)
        return Feet(
            p[:, ANKLES], r[:, ANKLES], torch.stack(local, 1), torch.stack(heights, 1)
        )

    def clearance(self, p: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """Lowest point of either foot, including cylinder tilt."""
        return torch.stack(
            [p[:, i, 2] + self._pad_minimum(pads, r[:, i, 2]) for i, pads in self.soles]
        ).amin(0)

    def abduction(self, p: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """Estimate a bounded hip opening from signed ankle and inner pad gaps."""
        # Follow the pelvis, even on its side. The neutral hips define left.
        left = self.p[HIPS[0]] - self.p[HIPS[1]]
        lateral = r[:, 0] @ (self.r[0].mT @ torch.nn.functional.normalize(left, dim=0))
        ankle = (p[:, ANKLES[0]] - p[:, ANKLES[1]]) * lateral
        gap = ankle.sum(-1)
        inner = gap
        reach = 0
        for sign, hip, (i, pads) in zip((1, -1), HIPS, self.soles):
            axis = (r[:, i].mT @ (sign * lateral).unsqueeze(-1)).squeeze(-1)
            inner = inner + self._pad_minimum(pads, axis)
            reach = reach + (p[:, hip] - p[:, i]).norm(dim=1)
        deficit = self.rig.foot_gap - torch.minimum(inner, gap)
        return (deficit / reach.clamp_min(1e-6)).clamp(0, self.rig.max_abduction)
