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

"""Sparse surface contact on per-part CAD distance fields, in SI units."""

from __future__ import annotations

from itertools import product
from pathlib import Path
import numpy as np
import torch
from ..core.fk import quat_wxyz_to_mat

__all__ = ["PartBatch", "distance_normal"]


def distance_normal(
    field: torch.Tensor,
    index: torch.Tensor,
    p: torch.Tensor,
    low: torch.Tensor,
    spacing: torch.Tensor,
    corners: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Trilinear distance and its analytic world gradient at (world, point, xyz)."""
    n = field.shape[-1]
    u = (p - low[:, None, :]) / spacing[:, None, :]
    with torch.no_grad():
        cell = u.floor().long().clamp(0, n - 2)
        valid = ((u >= 0) & (u <= n - 1)).all(-1)
        base = ((index[:, None] * n + cell[..., 0]) * n + cell[..., 1]) * n + cell[
            ..., 2
        ]
    values = field.flatten()[base[..., None] + corners]
    x, y, z = (u - cell).unbind(-1)
    # The low bit is z and the high bit is x.
    col = torch.lerp(values[..., ::2], values[..., 1::2], z[..., None])
    row = torch.lerp(col[..., ::2], col[..., 1::2], y[..., None])
    d = torch.lerp(row[..., 0], row[..., 1], x)
    gx = row[..., 1] - row[..., 0]
    gy = torch.lerp(col[..., 1] - col[..., 0], col[..., 3] - col[..., 2], x)
    dz = values[..., 1::2] - values[..., ::2]
    gz = torch.lerp(
        torch.lerp(dz[..., 0], dz[..., 1], y), torch.lerp(dz[..., 2], dz[..., 3], y), x
    )
    grad = torch.stack((gx, gy, gz), -1) / spacing[:, None, :]
    return torch.where(valid, d, 0.01), torch.where(valid[..., None], grad, 0.0)


class PartBatch:
    """Bind each world to one numbered part so resets and algorithms stay paired."""

    def __init__(self, root: Path, task: str, count: int, device: torch.device) -> None:
        if task in ("automate", "disassemble"):
            names = sorted(p.stem for p in root.glob("*.npz") if p.stem.isdigit())
            if len(names) != 100:
                raise ValueError("Expected 100 AutoMate parts")
        elif task == "nist":
            names = [
                f"{k}{d}"
                for k in ("round", "rectangular", "nut")
                for d in (4, 8, 12, 16)
            ]
        else:
            names = ["nut16" if task.endswith("nut") else "gear"]
        self.names = names
        self.index = torch.arange(count, device=device) % len(names)
        packs = []
        for name in names:
            with np.load(root / f"{name}.npz") as pack:
                packs.append(dict(pack))

        def array(key):
            return torch.as_tensor(
                np.stack([p[key] for p in packs]), device=device, dtype=torch.float32
            )

        self.field = array("sdf")
        n = self.field.shape[1]
        self.corners = torch.tensor(
            [(x * n + y) * n + z for x, y, z in product((0, 1), repeat=3)],
            device=device,
        )
        self.low, self.spacing, self.points, self.travel, self.pitch, self.path = [
            array(k)[self.index]
            for k in ("lo", "spacing", "points", "travel", "pitch", "path")
        ]
        if names == ["gear"]:
            # Phase at the center of the gap between the two fixed neighbors.
            c, s = np.cos(0.085), np.sin(0.085)
            self.points = self.points @ self.points.new_tensor(
                [[c, s, 0], [-s, c, 0], [0, 0, 1]]
            )
        self.thread = self.pitch > 0
        self.offset = self.points.new_tensor([0.0, 0.0, 0.068])
        self.local = self.points - self.offset

    def contact(
        self, pose: torch.Tensor, velocity: torch.Tensor, goal: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Compute contact wrench at the carrier COM, without a pose servo or target force."""
        rot = quat_wxyz_to_mat(pose[:, 3:7])
        arm = self.local @ rot.transpose(1, 2)
        p = pose[:, None, :3] - goal + self.offset + arm
        d, g = distance_normal(
            self.field, self.index, p, self.low, self.spacing, self.corners
        )
        normal = torch.nn.functional.normalize(g, dim=-1, eps=1e-6)
        omega = (rot @ velocity[:, 3:, None]).transpose(1, 2)
        speed = velocity[:, None, :3] + torch.linalg.cross(omega, arm)
        vn = (speed * normal).sum(-1)
        tangent = speed - vn[..., None] * normal
        # Normalize active samples so stiffness does not scale with mesh tessellation.
        depth = (-d).relu()
        active = (depth > 0).sum(1, keepdim=True).clamp_min(1)
        load = (
            torch.where(depth > 0, (9500 * depth - 9 * vn).clamp(0, 24), 0.0)
            / active.sqrt()
        )
        friction = (
            0.24 * tangent / (tangent.square().sum(-1, keepdim=True) + 0.005**2).sqrt()
        )
        force = load[..., None] * (normal - friction)
        moment = torch.linalg.cross(arm, force)
        wrench = torch.cat((force.sum(1), moment.sum(1)), 1)
        return wrench, load.sum(1), depth.amax(1), d
