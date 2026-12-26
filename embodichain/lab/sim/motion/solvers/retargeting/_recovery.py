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

"""Bounded alternatives for contact windows with excessive vertical correction."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import mujoco as mj
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
from scipy.spatial.transform import Rotation

from embodichain.compute.trajectory._constraints import limit_rate
from ._projection import Projector, _Infeasible, _SELF_TOLERANCE, lift_endpoints, swept

__all__: list[str] = []


def _cost(projector: Projector, x: np.ndarray, reference: np.ndarray) -> float:
    """Compare feasible paths in meters, charging for spikes and joint distortion."""
    lift = x[:, 2] - reference[:, 2]
    deviation = np.linalg.norm(x[:, 7:] - reference[:, 7:], axis=1)
    acceleration = np.diff(x[:, 7:], n=2, axis=0)
    # Charge for moving wrists and feet away from the filtered IK solution,
    # independently of the common vertical translation.
    distortion = 0.0
    if projector.frames:
        links = list(projector.frames.values())
        positions = []
        for path in (x, reference):
            points = np.empty((len(path), len(links), 3))
            for i, row in enumerate(path):
                projector.data.qpos[projector.columns] = row
                mj.mj_kinematics(projector.model, projector.data)
                points[i] = projector.data.xpos[links] - row[:3]
            positions.append(points)
        error = np.linalg.norm(positions[0] - positions[1], axis=-1)
        distortion = error.mean() + 0.05 * error.max()
    return float(
        distortion
        + lift.max()
        + lift.mean()
        + 0.04 * deviation.mean()
        + 0.02 * np.linalg.norm(acceleration, axis=1).max(initial=0)
    )


def _balance(
    projector: Projector, poses: np.ndarray, ref: np.ndarray
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Trade bounded tilt and articulation against lift at non-foot contacts.

    At each deep contact linearize its height about the hip midpoint. The
    weighted minimum-norm step shares the residual between horizontal tilt,
    joint rotation and vertical slack. Smooth the proposal in time and solve
    for the exact required height over the interpolated trajectory.
    """
    m, d = projector.model, projector.data
    hips = [projector.frames[s + "_hip"] for s in ("left", "right")]
    feet = {projector.frames[s + "_ankle"] for s in ("left", "right")}
    centers = np.empty((len(poses), 3))
    step = np.zeros((len(poses), 2 + len(projector.order)))
    for i, pose in enumerate(poses):
        d.qpos[projector.columns] = pose
        d.qpos[2] = ref[i, 2]
        mj.mj_fwdPosition(m, d)
        centers[i] = d.xpos[hips].mean(0)
        if pose[2] - ref[i, 2] < 0.06:
            continue
        contacts = []
        for c in d.contact:
            a, b = m.geom_bodyid[c.geom]
            if (not a or not b) and c.dist < -0.06:
                contacts.append((c.dist, int(a or b), c.pos.copy()))
        if not contacts:
            continue
        gap, body, point = min(contacts, key=lambda v: v[0])
        if body in feet:
            continue
        # Horizontal derivatives of (rotation vector x lever arm). Give
        # articulation less compliance to protect limb orientation.
        lever = point - centers[i]
        mj.mj_jac(m, d, projector.jac[0], None, point, body)
        row = np.r_[
            lever[1], -lever[0], 0.3 * projector.jac[0, 2, projector.velocity_indices]
        ]
        step[i] = row * ((-gap - 0.06) / (row @ row + 0.35**2))
    if not step.any():
        return
    step = gaussian_filter1d(step, 3, axis=0, mode="nearest")
    step *= np.clip((poses[:, 2] - ref[:, 2]) / 0.06, 0, 1)[:, None]
    tilt = step[:, :2]
    tilt *= np.minimum(
        1, np.deg2rad(5) / np.maximum(np.linalg.norm(tilt, axis=1, keepdims=True), 1e-8)
    )
    rotation = Rotation.from_rotvec(np.column_stack((tilt, np.zeros(len(tilt)))))
    for articulate in (True, False):
        proposal = poses.copy()
        if articulate:
            joints = poses[:, 7:] + np.clip(0.3 * step[:, 2:], -0.035, 0.035)
            proposal[:, 7:] = limit_rate(
                joints.clip(*projector.bounds), projector.rates
            )
        proposal[:, :3] = rotation.apply(poses[:, :3] - centers) + centers
        proposal[:, 3:7] = (rotation * Rotation.from_quat(poses[:, 3:7])).as_quat()
        active = step.any(1)
        proposal[active, 2] = ref[active, 2]
        floor, depth, _ = projector.inspect(swept(proposal))
        if depth.max() > _SELF_TOLERANCE:
            continue
        lift_endpoints(proposal, floor)
        yield proposal, tilt


def refine_windows(
    projector: Projector,
    source: np.ndarray,
    spread: np.ndarray | None,
    stored: np.ndarray,
    depths: np.ndarray,
    opening: np.ndarray,
    retry: np.ndarray,
    nominal: np.ndarray | None,
) -> dict[str, float]:
    """Keep the feasible input unless a complete lower-cost sweep passes checks."""
    lift = stored[:, 2] - source[:, 2]
    deep = (lift > 0.06) if projector.frames else np.zeros(len(lift), bool)
    mask = maximum_filter1d(retry | deep, 81)
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    retries = accepted = 0
    angle = 0.0
    for start, end in edges.reshape(-1, 2):
        region = slice(start, end)
        ref = source[region]
        current = stored[region]

        # Two unchanged boundary frames isolate the exact swept intervals
        # at both seams from all other edits in this clip.
        def accept(candidate: np.ndarray) -> bool:
            if start:
                candidate[:2] = current[:2]
            if end < len(stored):
                candidate[-2:] = current[-2:]
            # The source outside this window remains untouched. Reject
            # attempts that introduce a discontinuity at the inner seams.
            if (
                np.max(abs(np.diff(candidate[:, 2])), initial=0)
                > np.max(abs(np.diff(current[:, 2])), initial=0) + 0.01
            ):
                return False
            if np.any(abs(np.diff(candidate[:, 7:], axis=0)) > projector.rates + 1e-6):
                return False
            if (candidate[:, 2] - ref[:, 2]).max() > (
                current[:, 2] - ref[:, 2]
            ).max() + 1e-6:
                return False
            # Do not exchange a local height improvement for an outlier
            # in one joint. The unmodified, feasible window is still available.
            if abs(candidate[:, 7:] - ref[:, 7:]).max() > (
                max(0.6, abs(current[:, 7:] - ref[:, 7:]).max() + 0.1)
            ):
                return False
            if _cost(projector, candidate, ref) >= _cost(projector, current, ref):
                return False
            floor, depth, _ = projector.inspect(swept(candidate))
            if depth.max() > _SELF_TOLERANCE or floor.max() > 1e-6:
                return False
            depths[4 * start : 4 * end - 3] = depth
            current[:] = candidate
            return True

        if retry[region].any():
            # Retry two shoulder angles and at most one nominal fit. If a
            # stance correction trapped the arm, try the nominal leg pose
            # locally. Fade into the current path before checking the seams.
            improved = False
            attempts = [(ref, 0.0), (ref, 0.16)]
            if nominal is not None:
                other = nominal[region].copy()
                quat = other[:, 3:7]
                quat[(quat * ref[:, 3:7]).sum(1) < 0] *= -1
                distance = np.arange(len(ref))
                fade = np.minimum(distance, distance[::-1])[:, None] / 10
                other = ref + fade.clip(0, 1) * (other - ref)
                other[:, 3:7] /= np.linalg.norm(other[:, 3:7], axis=1, keepdims=True)
                other[:, 2] = np.maximum(other[:, 2], ref[:, 2])
                other[:, 7:] = limit_rate(other[:, 7:], projector.rates)
                attempts.append((other, 0.0))
            for seed, roll in attempts:
                if seed is not ref and improved:
                    break
                retries += 1
                try:
                    option, _, opened, _, _ = projector._solve(
                        seed.copy(),
                        None if spread is None else spread[region],
                        roll,
                        max_passes=32,
                    )
                except _Infeasible:
                    continue
                if accept(option):
                    # Keep the diagnostics of the unchanged seam frames.
                    inner = slice(2 if start else 0, -2 if end < len(stored) else None)
                    opening[region][inner] = opened[inner]
                    accepted += 1
                    improved = True
        if deep[region].any():
            for proposal, tilt in _balance(projector, current, ref):
                if accept(proposal):
                    angle = max(angle, float(np.linalg.norm(tilt, axis=1).max()))
                    break
    return dict(
        escape_trials=retries, escape_improvements=accepted, peak_tilt_rad=angle
    )
