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

"""Kinematics shared by the differentiable fixed-base hand tasks.

Quaternions are ``(x, y, z, w)`` as in :mod:`embodichain.utils.math`.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F

from embodichain.utils.math import quat_apply, quat_conjugate, quat_mul

__all__ = ["HandChain", "quat_angle", "random_quat"]


def quat_angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Rotation angle between two orientations.

    Args:
        a: Quaternions shaped ``(..., 4)``.
        b: Quaternions shaped ``(..., 4)``.

    Returns:
        Angles in ``[0, pi]`` shaped ``(...)``.
    """
    q = quat_mul(a, quat_conjugate(b))
    return 2.0 * torch.atan2(q[..., :3].norm(dim=-1), q[..., 3].abs())


def random_quat(
    shape: Sequence[int], device: torch.device, rng: torch.Generator | None
) -> torch.Tensor:
    """Sample uniformly distributed unit quaternions shaped ``(*shape, 4)``."""
    return F.normalize(
        torch.randn((*shape, 4), dtype=torch.float32, device=device, generator=rng),
        dim=-1,
    )


def _floats(text: str | None) -> list[float]:
    return [float(x) for x in (text or "0 0 0").split()]


def _rpy_quat(rpy: Sequence[float]) -> list[float]:
    """URDF fixed-axis roll, pitch, yaw as an ``(x, y, z, w)`` quaternion."""
    (sr, cr), (sp, cp), (sy, cy) = (
        (math.sin(0.5 * angle), math.cos(0.5 * angle)) for angle in rpy
    )
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


class HandChain:
    """Torch forward kinematics of the hinge chains of a fixed-base URDF hand.

    The chains run from the URDF root link to the named tip links, so poses are
    expressed in the root-link frame. Every moving joint on a chain must be a
    revolute joint listed in ``joint_names``; the columns of the joint tensors
    passed to :meth:`tips` follow that list.

    Args:
        urdf: URDF file of the hand.
        tip_links: Links whose pose and velocity are returned.
        joint_names: Joint order of the position and velocity tensors.
        device: Device of the kinematic constants.
    """

    def __init__(
        self,
        urdf: Path,
        tip_links: Sequence[str],
        joint_names: Sequence[str],
        device: torch.device,
    ) -> None:
        root = ET.parse(urdf).getroot()
        joints = {j.find("child").get("link"): j for j in root.iter("joint")}
        links = {link.get("name"): link for link in root.iter("link")}
        columns = {name: i for i, name in enumerate(joint_names)}

        depth: dict[str, int] = {}
        for tip in tip_links:
            chain = [tip]
            while chain[-1] in joints:
                chain.append(joints[chain[-1]].find("parent").get("link"))
            for level, link in enumerate(reversed(chain)):
                depth[link] = level
        self._root = min(depth, key=depth.get)
        self._tips = tuple(tip_links)

        def new(values: Sequence[float]) -> torch.Tensor:
            return torch.tensor([values], dtype=torch.float32, device=device)

        self._steps: list[
            tuple[str, str, torch.Tensor, torch.Tensor, int | None, torch.Tensor]
        ] = []
        for link in sorted((k for k in depth if k != self._root), key=depth.get):
            joint = joints[link]
            origin = joint.find("origin")
            kind = joint.get("type")
            if kind not in ("fixed", "revolute"):
                raise ValueError(f"Unsupported joint type {kind!r} on a hand chain.")
            column = columns[joint.get("name")] if kind == "revolute" else None
            axis = joint.find("axis")
            self._steps.append(
                (
                    link,
                    joint.find("parent").get("link"),
                    new(_floats(origin.get("xyz"))),
                    new(_rpy_quat(_floats(origin.get("rpy")))),
                    column,
                    new(_floats(None if axis is None else axis.get("xyz"))),
                )
            )
        self._com = torch.tensor(
            [
                _floats(links[tip].find("inertial").find("origin").get("xyz"))
                for tip in tip_links
            ],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)

    def tips(
        self, q: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pose of the tip links and velocity of their centers of mass.

        Args:
            q: Joint positions shaped ``(B, J)``.
            v: Joint velocities shaped ``(B, J)``.

        Returns:
            Link positions ``(B, T, 3)``, link orientations ``(B, T, 4)``,
            linear velocities of the link centers of mass ``(B, T, 3)`` and
            angular velocities ``(B, T, 3)``, all in the root-link frame.
        """
        cross = torch.linalg.cross
        zero = q.new_zeros(q.shape[0], 3)
        identity = q.new_zeros(q.shape[0], 4)
        identity[:, 3] = 1.0
        frames = {self._root: (zero, identity, zero, zero)}
        for link, parent, offset, turn, column, axis in self._steps:
            p0, r0, w, u0 = frames[parent]
            p = p0 + quat_apply(r0, offset.expand_as(p0))
            r = quat_mul(r0, turn.expand_as(r0))
            u = u0 + cross(w, p - p0)
            if column is not None:
                w = w + quat_apply(r, axis.expand_as(p)) * v[:, column, None]
                half = 0.5 * q[:, column, None]
                r = quat_mul(r, torch.cat((half.sin() * axis, half.cos()), dim=1))
            frames[link] = (p, r, w, u)
        p, r, w, u = (
            torch.stack(a, dim=1) for a in zip(*(frames[t] for t in self._tips))
        )
        return p, r, u + cross(w, quat_apply(r, self._com.expand_as(p))), w
