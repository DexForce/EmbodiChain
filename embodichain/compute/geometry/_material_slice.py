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

"""Build blade routes from material bounds in a support-local frame."""

from __future__ import annotations

from math import ceil

import numpy as np
from scipy.spatial.transform import Rotation

from embodichain.compute.trajectory._cartesian_path import (
    _interpolate_pose_path,
    _quintic_progress,
)

__all__: list[str] = []


def _slice_transit(
    start: np.ndarray, goal: np.ndarray, speed: float, dt: float
) -> np.ndarray:
    """Approach a stroke from the observed TCP with a smooth pose transition."""
    distance = np.linalg.norm(goal[:3, 3] - start[:3, 3])
    angle = Rotation.from_matrix(start[:3, :3].T @ goal[:3, :3]).magnitude()
    # Quintic progress peaks at 1.875 times its mean speed.
    seconds = 1.875 * max(distance / speed, angle / 0.6)
    intervals = max(1, ceil(seconds / dt))
    progress = _quintic_progress(np.linspace(0.0, 1.0, intervals + 1)[1:])
    return _interpolate_pose_path(start, goal, progress)


def _slice_frames(
    points: np.ndarray,
    edge: np.ndarray,
    top_z: float,
    fraction: float,
    *,
    approach_clearance: float,
    retract_clearance: float,
    support_clearance: float,
    draw_distance: float,
    separation_distance: float,
    contact_speed: float,
    transit_speed: float,
    control_dt: float,
    phase: str,
    reference: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Return blade-frame poses from a particle cloud and authored edge."""
    if len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Material slicing requires at least three finite particles.")

    horizontal = points[:, :2]
    _, axes = np.linalg.eigh(np.cov(horizontal, rowvar=False))
    longitudinal = axes[:, -1]
    if longitudinal[1] < 0:
        longitudinal = -longitudinal
    transverse = longitudinal[::-1] * np.array([1.0, -1.0])
    along = horizontal @ longitudinal
    if reference is not None:
        rest, labels = reference
        _, groups = np.unique(labels, return_inverse=True)
        counts = np.bincount(groups)
        centers = np.bincount(groups, weights=along) / counts
        remaining = groups == centers.argmax()
        if np.count_nonzero(remaining) < 3:
            raise ValueError("The remaining material must contain a cuttable volume.")

        # Fit the original loaf coordinates using the part ahead of the
        # previous cut. An already separated slice can move independently.
        rest_xy = rest[:, :2] - rest[remaining, :2].mean(axis=0)
        center = along[remaining].mean()
        fit, _, rank, _ = np.linalg.lstsq(
            rest_xy[remaining], along[remaining] - center, rcond=None
        )
        if rank != 2:
            raise ValueError("The remaining material footprint is degenerate.")
        along = rest_xy @ fit + center
        horizontal = horizontal[remaining]
        points = points[remaining]

    x_low, x_high = np.quantile(horizontal @ transverse, (0.005, 0.995))
    y_low, y_high = np.quantile(along, (0.005, 0.995))
    material_top = float(np.quantile(points[:, 2], 0.995))
    cut_floor = top_z + support_clearance
    if material_top <= cut_floor or y_high <= y_low or x_high <= x_low:
        raise ValueError(
            "Material slicing requires a nonempty volume above the support."
        )

    edge_z = float(edge[:, 1].min())
    flat_edge = edge[np.isclose(edge[:, 1], edge_z, rtol=0.0, atol=1e-6)]
    edge_length = float(np.ptp(flat_edge[:, 0]))
    if edge_length < (x_high - x_low) + 2.0 * draw_distance:
        raise ValueError("The knife's straight cutting edge cannot span the material.")

    center_x = float((x_low + x_high) * 0.5)
    cut_y = float(y_low + fraction * (y_high - y_low))
    outward = -1.0 if fraction < 0.5 else 1.0
    depart_y = cut_y + 0.6 * outward * separation_distance
    hover = material_top + approach_clearance
    raised = material_top + retract_clearance
    stroke_height = hover - cut_floor
    hover_point = (0.0, cut_y, hover)

    if phase == "approach":
        samples = [hover_point]
    elif phase == "settle":
        samples = [(0.0, depart_y, raised)]
    else:
        samples = [hover_point]

        # Alternate the draw direction during descent. Raise the edge slightly
        # as the slice separates, then return to the overhead clearance.
        targets = (
            ((draw_distance, cut_y, cut_floor + 0.5 * stroke_height), contact_speed),
            (
                (-0.65 * draw_distance, cut_y, cut_floor + 0.2 * stroke_height),
                contact_speed,
            ),
            ((0.0, cut_y, cut_floor), contact_speed),
            (
                (0.0, cut_y + outward * separation_distance, cut_floor + 0.001),
                contact_speed,
            ),
            ((0.0, depart_y, cut_floor + 0.4 * stroke_height), contact_speed),
            ((0.0, depart_y, raised), transit_speed),
        )

        if phase != "first_slice":
            targets = ((hover_point, transit_speed), *targets)
            samples = [(0.0, cut_y, raised)]
        for target, speed in targets:
            start = np.asarray(samples[-1])
            delta = np.asarray(target) - start
            intervals = max(1, ceil(np.linalg.norm(delta) / (speed * control_dt)))
            samples.extend(
                start + np.arange(1, intervals + 1)[:, None] * (delta / intervals)
            )

    orientation = np.eye(3)
    orientation[:2, 0] = transverse
    orientation[:2, 1] = longitudinal
    edge_x = 0.5 * (flat_edge[:, 0].min() + flat_edge[:, 0].max())
    edge_center = np.array([edge_x, 0.0, edge_z])
    result = np.repeat(np.eye(4)[None], len(samples), axis=0)
    result[:, :3, :3] = orientation
    for frame, (dx, y, z) in zip(result, samples, strict=True):
        xy = (center_x + dx) * transverse + y * longitudinal
        frame[:3, 3] = np.array([*xy, z]) - orientation @ edge_center
    return result
