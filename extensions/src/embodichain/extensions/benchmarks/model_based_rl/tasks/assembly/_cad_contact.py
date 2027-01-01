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

"""Surface contact forces at the six-DOF carrier center of mass."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import torch

__all__ = ["GearContact", "carrier_rotation", "contact_wrench"]


def carrier_rotation(pose: torch.Tensor) -> torch.Tensor:
    """Convert a MuJoCo free joint's WXYZ orientation to a world rotation."""
    # Use the benchmark's normalize-then-multiply order. Moving the inverse
    # squared norm into each term changes the closest feature on mesh seams.
    q = torch.nn.functional.normalize(pose[:, 3:7], dim=1, eps=1e-12)
    w, x, y, z = q.unbind(1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        (
            1 - 2 * (yy + zz),
            2 * (xy - wz),
            2 * (xz + wy),
            2 * (xy + wz),
            1 - 2 * (xx + zz),
            2 * (yz - wx),
            2 * (xz - wy),
            2 * (yz + wx),
            1 - 2 * (xx + yy),
        ),
        1,
    ).view(-1, 3, 3)


def contact_wrench(
    rotation: torch.Tensor,
    velocity: torch.Tensor,
    arm: torch.Tensor,
    distance: torch.Tensor,
    normal: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return world force/torque and greatest penetration, for each arena."""
    wrench, _, depth = _contact_response(rotation, velocity, arm, distance, normal)
    return wrench, depth


def _contact_response(
    rotation: torch.Tensor,
    velocity: torch.Tensor,
    arm: torch.Tensor,
    distance: torch.Tensor,
    normal: torch.Tensor,
    scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Free-joint linear velocity is world-aligned, angular velocity is body-local.
    omega = (rotation @ velocity[:, 3:, None]).transpose(1, 2)
    speed = velocity[:, None, :3] + torch.linalg.cross(omega, arm)
    vn = (speed * normal).sum(-1)
    tangent = speed - vn[..., None] * normal
    depth = (-distance).relu()
    active = (depth > 0).sum(1, keepdim=True).clamp_min(1)
    if scales is None:
        stiffness, damping, friction_scale = 9500.0, 9.0, 0.24
    else:
        stiffness, damping, friction_scale = scales.split(1, 1)
        stiffness = 9500 * stiffness
        damping = 9 * damping
        friction_scale = 0.24 * friction_scale[:, :, None]
    load = (
        torch.where(depth > 0, (stiffness * depth - damping * vn).clamp(0, 24), 0.0)
        / active.sqrt()
    )
    friction = (
        friction_scale
        * tangent
        / (tangent.square().sum(-1, keepdim=True) + 0.005**2).sqrt()
    )
    force = load[..., None] * (normal - friction)
    torque = torch.linalg.cross(arm, force)
    return torch.cat((force.sum(1), torque.sum(1)), 1), load, depth.amax(1)


class GearContact:
    """A fixed signed-distance grid sampled at 80 points of the movable gear."""

    def __init__(self, root: Path, count: int, device: torch.device) -> None:
        with np.load(root / "gear.npz", allow_pickle=False) as pack:
            field, low, spacing, points, travel = (
                torch.as_tensor(pack[key], dtype=torch.float32, device=device)
                for key in ("sdf", "lo", "spacing", "points", "travel")
            )
        n = field.shape[0]
        if field.shape != (n, n, n) or points.shape != (80, 3):
            raise ValueError("Expected a cubic gear field and 80 surface points.")
        self.field = field.flatten()
        self.last = n - 1
        self.low, self.spacing = low, spacing
        self.corners = torch.tensor(
            [(x * n + y) * n + z for x, y, z in product(range(2), repeat=3)],
            device=device,
        )
        c, s = np.cos(0.085), np.sin(0.085)
        # At zero yaw the teeth bisect the two fixed neighbors.
        self.points = (
            points @ points.new_tensor([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        ).expand(count, -1, -1)
        self.travel = travel.expand(count)
        self.offset = points.new_tensor([0.0, 0.0, 0.068])
        self.local = self.points - self.offset

    def _sample(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Trilinear distance and analytic normal from the same eight samples."""
        u = (points - self.low) / self.spacing
        with torch.no_grad():
            cell = u.floor().long().clamp(0, self.last - 1)
            valid = ((u >= 0) & (u <= self.last)).all(-1)
            n = self.last + 1
            base = (cell[..., 0] * n + cell[..., 1]) * n + cell[..., 2]
        values = self.field[base[..., None] + self.corners]
        x, y, z = (u - cell).unbind(-1)
        col = torch.lerp(values[..., ::2], values[..., 1::2], z[..., None])
        row = torch.lerp(col[..., ::2], col[..., 1::2], y[..., None])
        d = torch.lerp(row[..., 0], row[..., 1], x)
        gx = row[..., 1] - row[..., 0]
        gy = torch.lerp(col[..., 1] - col[..., 0], col[..., 3] - col[..., 2], x)
        dz = values[..., 1::2] - values[..., ::2]
        gz = torch.lerp(
            torch.lerp(dz[..., 0], dz[..., 1], y),
            torch.lerp(dz[..., 2], dz[..., 3], y),
            x,
        )
        g = torch.stack((gx, gy, gz), -1) / self.spacing
        normal = torch.nn.functional.normalize(
            torch.where(valid[..., None], g, 0.0), dim=-1, eps=1e-6
        )
        return torch.where(valid, d, 0.01), normal

    def contact(
        self, pose: torch.Tensor, velocity: torch.Tensor, goal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Measure the CAD reaction for this physics interval."""
        wrench, _, depth = self.response(pose, velocity, goal)
        return wrench, depth

    def response(
        self,
        pose: torch.Tensor,
        velocity: torch.Tensor,
        goal: torch.Tensor,
        scales: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return wrench, normal loads per point and maximum penetration.

        The optional (N, 3) multipliers affect stiffness, damping and friction.
        The sum of normal loads can differ from the resultant force magnitude.
        """
        rotation = carrier_rotation(pose)
        arm = self.local @ rotation.transpose(1, 2)
        point = (pose[:, :3] - goal)[:, None, :] + self.offset + arm
        distance, normal = self._sample(point)
        return _contact_response(rotation, velocity, arm, distance, normal, scales)
