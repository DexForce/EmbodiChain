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

"""Refit only lost support windows, keeping the original swept solution available."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation
import torch

from ._rig import FRAMES, SIDES, Skeleton
from ._support import Feet, _foot_shifts, support_weights

if TYPE_CHECKING:
    from embodichain.lab.sim.motion.solvers.retargeting._projection import Projector

__all__: list[str] = []


def _stance_step(
    target: Skeleton,
    poses: torch.Tensor,
    feet: Feet,
    center: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    """Share normal correction between hip-centered tilt and the two legs."""
    points = feet.position + (feet.rotation @ feet.local[..., None]).squeeze(-1)
    lever = points - center[:, None]
    # First two components of lever x up are the two tilt derivatives.
    normal = torch.stack((lever[..., 1], -lever[..., 0]), dim=-1)
    tilt = (normal * offset[..., 2:]).sum(1)
    tilt *= 0.11 / (normal.square().sum((1, 2))[:, None] + 0.12**2)
    tilt = tilt.clamp(-0.012, 0.012)
    omega = torch.cat((tilt, torch.zeros_like(tilt[:, :1])), dim=1)
    residual = offset - torch.linalg.cross(omega[:, None], lever)
    joints = target.correct_feet(poses, points, residual)
    return torch.cat((omega, joints - poses[:, 7:]), dim=1)


def refine_support(
    target: Skeleton,
    projector: Projector,
    fixed: np.ndarray,
    depths: np.ndarray,
    lift: np.ndarray,
    source: Feet,
    travel: torch.Tensor,
    goals: torch.Tensor,
    batch: int,
    quality: dict[str, float],
) -> None:
    """Alternate local support IK and joint floor/self projection, in place."""
    from embodichain.lab.sim.motion.solvers.retargeting._recovery import (
        _windows,
        project_support,
    )

    quality.update(support_windows=0, support_accepted=0, support_frames=0)
    # Run the extra solve only for lifts beyond one floor-projection step.
    if lift.max() <= 0.02:
        return
    planted, sticking = support_weights(source)
    lost = (lift > 0.02) & (planted.amax(1).cpu().numpy() > 0.15)
    windows = _windows(lost)
    if not len(windows):
        return

    # Gather only padded windows. Taper the update well inside the 40-frame
    # padding, leaving clean seams on both sides even after smoothing.
    index = np.concatenate([np.arange(a, b) for a, b in windows])
    boundaries = np.r_[0, np.cumsum(windows[:, 1] - windows[:, 0])]
    quality.update(support_windows=len(windows), support_frames=len(index))
    ids = torch.as_tensor(index, device=travel.device)
    hips = [FRAMES.index(side + "_hip") for side in SIDES]
    path = fixed[index].astype(np.float64)
    active = gaussian_filter1d(maximum_filter1d(lost, 31).astype(float), 2)[index]
    weight = 150 * sticking[ids[:-1]]
    goal = goals[:, hips, :2].mean(1)[ids]
    confidence = planted[ids]
    motion = travel[ids]

    # Re-evaluate the predicted lift and self-contact normals every other
    # iteration. Limit the anticipated floor correction to one linear step.
    floor = travel.new_zeros((len(path), 1))
    for iteration in range(8):
        x = travel.new_tensor(path)
        chunks = [target.forward(z) for z in x.split(batch)]
        p, r = (torch.cat(parts) for parts in zip(*chunks))
        feet = target.feet(p, r)
        center = p[:, hips].mean(1)
        xy = _foot_shifts(
            feet, motion, goal - center[:, :2], weight, 0.045, boundaries=boundaries
        )
        correction = None
        if iteration % 2:
            depth, _, correction = projector.inspect(
                path, repair=True, preserve_support=True
            )
            floor = x.new_tensor(depth[:, None]).clamp(max=0.020)
        # One-sided upper bound on the predicted gap after projection.
        dz = -(feet.height + floor - 0.002).clamp(0, 0.06) * confidence
        offsets = torch.cat((x.new_tensor(xy), dz[..., None]), dim=2)
        updates = []
        for start in range(0, len(path), batch):
            sl = slice(start, start + batch)
            local = Feet(*(v[sl] for v in feet))
            updates.append(_stance_step(target, x[sl], local, center[sl], offsets[sl]))
        step = torch.cat(updates).cpu().numpy()
        if correction is not None:
            step[:, 3:] += correction.clip(-0.08, 0.08)
        step = gaussian_filter1d(step * active[:, None], 1, axis=0, mode="nearest")
        rot = Rotation.from_rotvec(step[:, :3])
        pivot = center.cpu().numpy()
        path[:, :3] = pivot + rot.apply(path[:, :3] - pivot)
        path[:, 3:7] = (rot * Rotation.from_quat(path[:, 3:7])).as_quat()
        path[:, 7:] = (path[:, 7:] + step[:, 3:]).clip(*projector.bounds)

    # Rotation about the hip midpoint can lower a chest-mounted root.
    # Enforce the original clearance reference before the final sweep.
    path[:, 2] = np.maximum(path[:, 2], fixed[index, 2] - lift[index])
    for (a, b), start in zip(windows, boundaries[:-1], strict=True):
        section = path[start : start + b - a]
        result = project_support(projector, section, fixed, a, b)
        if result is None:
            continue
        proposed, depth = result
        fixed[a:b] = proposed
        quality["support_accepted"] += 1
        depths[4 * a : 4 * b - 3] = depth
