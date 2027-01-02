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

"""Quadratic signed-distance contacts for threaded and straight insertions."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import torch

from ._cad_contact import carrier_rotation

__all__ = ["InsertionContact"]


def _spline_coefficients(field: torch.Tensor) -> torch.Tensor:
    """Fit a centered quadratic B-spline interpolating the measured grid.

    At integer knots the three weights are (1, 6, 1) / 8. Solve each axis
    once with duplicated edge coefficients. No per-step linear solve.
    """
    n = field.shape[-1]
    system = torch.eye(n, dtype=torch.float64) * 0.75
    system.diagonal(1).fill_(0.125)
    system.diagonal(-1).fill_(0.125)
    system[0, 0] = system[-1, -1] = 0.875
    coeff = field.to(device="cpu", dtype=torch.float64)
    for dim in (1, 2, 3):
        rhs = coeff.movedim(dim, 0)
        coeff = (
            torch.linalg.solve(system, rhs.reshape(n, -1))
            .reshape(rhs.shape)
            .movedim(0, dim)
        )
    return (
        torch.nn.functional.pad(coeff.unsqueeze(1), (1,) * 6, mode="replicate")
        .squeeze(1)
        .to(field)
        .contiguous()
    )


def _spline_distance_normal(
    coeff: torch.Tensor,
    index: torch.Tensor,
    p: torch.Tensor,
    low: torch.Tensor,
    spacing: torch.Tensor,
    corners: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample distance and its continuous physical gradient from the same field."""
    n = coeff.shape[-1]
    u = (p - low[:, None, :]) / spacing[:, None, :]
    with torch.no_grad():
        valid = ((u >= 0) & (u <= n - 3)).all(-1)
        center = (u + 0.5).floor().long().clamp(0, n - 3)
        base = (
            (index[:, None] * n + center[..., 0]) * n + center[..., 1]
        ) * n + center[..., 2]
    # The halo offsets the lowest index of the 3 x 3 x 3 support by one.
    samples = coeff.flatten()[base[..., None] + corners].unflatten(-1, (3, 3, 3))
    t = u - center
    weights = torch.stack(
        (0.5 * (0.5 - t).square(), 0.75 - t.square(), 0.5 * (t + 0.5).square()), -1
    )
    slopes = torch.stack((t - 0.5, -2 * t, t + 0.5), -1)
    wx, wy, wz = weights.unbind(-2)
    dx, dy, dz = slopes.unbind(-2)
    xy = (samples * wz[..., None, None, :]).sum(-1)
    x = (xy * wy[..., None, :]).sum(-1)
    d = (x * wx).sum(-1)
    gx = (x * dx).sum(-1)
    gy = ((xy * dy[..., None, :]).sum(-1) * wx).sum(-1)
    gz = (
        ((samples * dz[..., None, None, :]).sum(-1) * wy[..., None, :]).sum(-1) * wx
    ).sum(-1)
    g = torch.stack((gx, gy, gz), -1) / spacing[:, None, :]
    return torch.where(valid, d, 0.01), torch.where(valid[..., None], g, 0.0)


def _smooth_load(depth: torch.Tensor, vn: torch.Tensor) -> torch.Tensor:
    """Ramp damping and contact count together over the first 15 micrometers."""
    fraction = (depth / 0.000015).clamp(0, 1)
    weight = fraction.square() * (3 - 2 * fraction)
    count = weight.sum(1, keepdim=True).clamp_min(1)
    return weight * (9500 * depth - 9 * vn).clamp(0, 24) / count.sqrt()


class InsertionContact:
    """Bind each arena to one part and fit its grid once, before graph capture."""

    def __init__(
        self, root: Path, nist: bool, count: int, device: torch.device
    ) -> None:
        self.names = (
            tuple(
                f"{kind}{size}"
                for kind in ("round", "rectangular", "nut")
                for size in (4, 8, 12, 16)
            )
            if nist
            else ("nut16",)
        )
        self.index = torch.arange(count, device=device) % len(self.names)
        packs = []
        for name in self.names:
            with np.load(root / f"{name}.npz", allow_pickle=False) as pack:
                packs.append(
                    {
                        k: pack[k]
                        for k in ("sdf", "lo", "spacing", "points", "travel", "pitch")
                    }
                )

        def array(key: str) -> torch.Tensor:
            return torch.as_tensor(
                np.stack([p[key] for p in packs]), dtype=torch.float32
            )

        self.field = _spline_coefficients(array("sdf")).to(device)
        n = self.field.shape[1]
        self.corners = torch.tensor(
            [(x * n + y) * n + z for x, y, z in product(range(3), repeat=3)],
            device=device,
        )
        self.low, self.spacing, self.points, self.travel, self.pitch = (
            array(k).to(device)[self.index]
            for k in ("lo", "spacing", "points", "travel", "pitch")
        )
        self.thread = self.pitch > 0
        self.offset = self.points.new_tensor([0.0, 0.0, 0.068])
        self.local = self.points - self.offset

    def contact(
        self, pose: torch.Tensor, velocity: torch.Tensor, goal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return world wrench, summed normal load and peak depth per carrier."""
        rot = carrier_rotation(pose)
        arm = self.local @ rot.transpose(1, 2)
        point = (pose[:, :3] - goal)[:, None, :] + self.offset + arm
        d, g = _spline_distance_normal(
            self.field, self.index, point, self.low, self.spacing, self.corners
        )
        normal = torch.nn.functional.normalize(g, dim=-1, eps=1e-6)
        omega = (rot @ velocity[:, 3:, None]).transpose(1, 2)
        speed = velocity[:, None, :3] + torch.linalg.cross(omega, arm)
        vn = (speed * normal).sum(-1)
        tangent = speed - vn[..., None] * normal
        # Normalize active samples so stiffness does not scale with mesh tessellation.
        depth = (-d).relu()
        load = _smooth_load(depth, vn)
        friction = (
            0.24 * tangent / (tangent.square().sum(-1, keepdim=True) + 0.005**2).sqrt()
        )
        force = load[..., None] * (normal - friction)
        moment = torch.linalg.cross(arm, force)
        wrench = torch.cat((force.sum(1), moment.sum(1)), 1)
        return wrench, load.sum(1), depth.amax(1)
