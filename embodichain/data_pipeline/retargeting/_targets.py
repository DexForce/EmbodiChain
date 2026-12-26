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

"""Map source landmarks into a target robot's reference frame and proportions."""

from __future__ import annotations

from typing import NamedTuple
import torch
from embodichain.utils.math import quat_from_matrix
from ._support import Feet
from ._rig import FRAMES, SIDES, Skeleton

__all__: list[str] = []


class Motion(NamedTuple):
    """World-space landmarks with orientations relative to the reference pose."""

    positions: torch.Tensor
    rotations: torch.Tensor
    reference: torch.Tensor
    coordinates: dict[str, torch.Tensor]
    feet: Feet


def weights(
    human: bool, overrides: dict[str, tuple[float, float]]
) -> list[tuple[float, float]]:
    """Use end-point orientation for robots, bone direction for human limbs."""
    values = {
        "pelvis": (3.0, 0.7),
        "chest": (1.2, 0.55),
        "hip": (0.45, 0.13),
        "knee": (1.0, 0.16),
        "ankle": (3.0, 0.45),
        "shoulder": (0.45, 0.11),
        "elbow": (1.0, 0.11),
        "wrist": (1.25, 0.18),
    }
    values.update(overrides)
    result = []
    for name in FRAMES:
        part = name.split("_")[-1]
        p, r = values[part]
        if human and part not in ("pelvis", "chest", "ankle"):
            r = 0.0
        result.append((p, r))
    return result


def robot_motion(rig: Skeleton, x: torch.Tensor) -> Motion:
    """Recover calibrated world frames independent of root and joint ordering."""
    p, r = rig.forward(x)
    angles = {key: x[:, 7 + i] * sign for key, (i, sign) in rig.seeds.items()}
    return Motion(p, r @ rig.r.mT, rig.p, angles, rig.feet(p, r))


def targets(
    motion: Motion, target: Skeleton, human: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Preserve heading and travel while fitting limb proportions in local frames."""
    p, r, ref, coordinates, feet = motion
    dst = target.p

    def leg(points: torch.Tensor) -> torch.Tensor:
        return (
            sum(
                (
                    points[FRAMES.index(s + "_hip")]
                    - points[FRAMES.index(s + "_ankle")]
                ).norm()
                for s in SIDES
            )
            * 0.5
        )

    scale = leg(dst) / leg(ref).clamp_min(1e-6)

    def rotate(rot: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        return (rot @ vec.unsqueeze(-1)).squeeze(-1)

    hips = [FRAMES.index(s + "_hip") for s in SIDES]
    center = p[:, hips].mean(1)
    goals = torch.empty_like(p)
    goals[:, 0] = center * scale + rotate(r[:, 0], dst[0] - dst[hips].mean(0))
    goals[:, 1] = goals[:, 0] + rotate(r[:, target.root], dst[1] - dst[0])

    def index(side: str, part: str) -> int:
        return FRAMES.index(part if part in ("pelvis", "chest") else side + "_" + part)

    for side in SIDES:
        for part, parent in (
            ("hip", "pelvis"),
            ("knee", "hip"),
            ("ankle", "knee"),
            ("shoulder", "chest"),
            ("elbow", "shoulder"),
            ("wrist", "elbow"),
        ):
            i, j = index(side, part), index(side, parent)
            bone = dst[i] - dst[j]
            delta = p[:, i] - p[:, j]
            if part in ("hip", "shoulder"):
                mapped = rotate(r[:, j], bone)
            elif human:
                mapped = torch.nn.functional.normalize(delta, dim=-1) * bone.norm()
            else:
                ratio = bone.norm() / (ref[i] - ref[j]).norm().clamp_min(1e-6)
                mapped = delta * ratio + rotate(
                    r[:, j], bone - ratio * (ref[i] - ref[j])
                )
            goals[:, i] = goals[:, j] + mapped
    world = r @ target.r
    height = feet.height.amin(1).clamp_min(0.0) * scale
    # A common vertical translation preserves swing and relative foot separation.
    goals[:, :, 2] += (height - target.clearance(goals, world))[:, None]
    if not human:
        # Favor the scaled hip-relative path. A small contribution from
        # segment geometry retains target proportions without accumulating
        # the full shoulder and hip offsets down the chain.
        relative = (p - center[:, None]) * scale
        aligned = relative + goals[:, hips].mean(1, keepdim=True)
        goals[:, 2:] = torch.lerp(goals[:, 2:], aligned[:, 2:], 0.9)
    goal = torch.cat([goals, quat_from_matrix(world)], dim=-1)
    q = target.rest.expand(len(p), -1).clone()
    for name, (i, sign) in target.seeds.items():
        if name in coordinates:
            q[:, i] = sign * coordinates[name]
    seed = torch.cat([goal[:, target.root], q], dim=1)
    return seed, goal, height, scale
