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

"""Bounded local repair of residual contacts and excessive vertical correction."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import mujoco as mj
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
from scipy.spatial.transform import Rotation

from embodichain.compute.trajectory import limit_joint_increments
from ._projection import (
    sweep_span,
    _SUBSTEPS,
    Projector,
    _Infeasible,
    _SELF_TOLERANCE,
    lift_endpoints,
    swept,
)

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
        records = d.contact
        for j in range(d.ncon):
            c = records[j]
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
            proposal[:, 7:] = limit_joint_increments(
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


def _windows(active: np.ndarray) -> np.ndarray:
    """Merge nearby conflicts and pad by 40 frames on each side."""
    mask = maximum_filter1d(active, 81)
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _interior(start: int, end: int, total: int) -> slice:
    """Exclude the two poses that lock each interior seam."""
    return slice(2 if start else 0, -2 if end < total else None)


def _pin(candidate: np.ndarray, current: np.ndarray, inner: slice) -> None:
    """Preserve two frames at each interior seam and thus its swept samples."""
    if inner.start:
        candidate[: inner.start] = current[: inner.start]
    if inner.stop:
        candidate[inner.stop :] = current[inner.stop :]


def _validated_depth(projector: Projector, candidate: np.ndarray) -> np.ndarray | None:
    if np.any(abs(np.diff(candidate[:, 7:], axis=0)) > projector.rates + 1e-6):
        return None
    floor, depth, _ = projector.inspect(swept(candidate))
    if depth.max() > _SELF_TOLERANCE or floor.max() > 1e-6:
        return None
    return depth


def _blend(
    projector: Projector, nominal: np.ndarray, ref: np.ndarray, inner: slice
) -> np.ndarray:
    """Fade the nominal pose at interior seams without a quaternion flip."""
    other = nominal.copy()
    quat = other[:, 3:7]
    quat[(quat * ref[:, 3:7]).sum(1) < 0] *= -1
    fade = np.ones((len(ref), 1))
    ramp = np.arange(len(ref))[:, None] / 10
    if inner.start:
        fade = np.minimum(fade, ramp)
    if inner.stop:
        fade = np.minimum(fade, ramp[::-1])
    other = ref + fade * (other - ref)
    other[:, 3:7] /= np.linalg.norm(other[:, 3:7], axis=1, keepdims=True)
    other[:, 2] = np.maximum(other[:, 2], ref[:, 2])
    other[:, 7:] = limit_joint_increments(other[:, 7:], projector.rates)
    return other


def repair_residuals(
    projector: Projector,
    source: np.ndarray,
    nominal: np.ndarray,
    spread: np.ndarray | None,
    stored: np.ndarray,
    depths: np.ndarray,
    opening: np.ndarray,
    retry: np.ndarray,
) -> tuple[int, int]:
    """Replace only unresolved swept contacts, retaining both validated seams."""
    # Include both endpoints of every failed subframe and pad by 40 frames.
    failed = np.flatnonzero(depths > _SELF_TOLERANCE)
    active = np.zeros(len(source), bool)
    active[failed // _SUBSTEPS] = True
    active[(failed + _SUBSTEPS - 1) // _SUBSTEPS] = True
    windows = _windows(active)
    repaired = 0
    for start, end in windows:
        region = slice(start, end)
        fixed = stored[region]
        ref = source[region]
        inner = _interior(start, end, len(stored))
        for seed in (_blend(projector, nominal[region], fixed, inner), ref):
            repaired += end - start
            try:
                option, _, opened, retried, _ = projector.solve(
                    seed.copy(), None if spread is None else spread[region], 0.42, 130
                )
            except _Infeasible:
                continue
            _pin(option, fixed, inner)
            depth = _validated_depth(projector, option)
            if depth is None:
                continue
            fixed[:] = option
            depths[sweep_span(start, end)] = depth
            opening[region][inner] = opened[inner]
            retry[region][inner] = retried[inner]
            break
        else:
            raise _Infeasible(f"Unresolved swept contact in frames [{start}, {end})")
    return len(windows), int(repaired)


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
    retries = accepted = 0
    angle = 0.0
    for start, end in _windows(retry | deep):
        region = slice(start, end)
        ref = source[region]
        current = stored[region]

        inner = _interior(start, end, len(stored))

        def accept(candidate: np.ndarray) -> bool:
            _pin(candidate, current, inner)
            # The source outside this window remains untouched. Reject
            # attempts that introduce a discontinuity at the inner seams.
            if (
                np.max(abs(np.diff(candidate[:, 2])), initial=0)
                > np.max(abs(np.diff(current[:, 2])), initial=0) + 0.01
            ):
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
            depth = _validated_depth(projector, candidate)
            if depth is None:
                return False
            depths[sweep_span(start, end)] = depth
            current[:] = candidate
            return True

        if retry[region].any():
            # Retry two shoulder angles before the nominal and half steps. If a
            # stance correction trapped the arm, try the nominal leg pose
            # locally. Fade into the current path before checking the seams.
            improved = False
            attempts = [(ref, 0.0), (ref, 0.16)]
            if nominal is not None:
                other = _blend(projector, nominal[region], ref, inner)
                attempts.append((other, 0.0))
                # A nominal restart can move an arm to the opposite side
                # of a contact. Backtrack halfway from the feasible joints
                # before giving up, keeping the original root height goal.
                middle = ref.copy()
                middle[:, 7:] = 0.5 * (other[:, 7:] + current[:, 7:])
                attempts.append((middle, 0.0))
            for seed, roll in attempts:
                if seed is not ref and improved:
                    break
                retries += 1
                try:
                    option, _, opened, _, _ = projector.solve(
                        seed.copy(),
                        None if spread is None else spread[region],
                        roll,
                        max_passes=32,
                    )
                except _Infeasible:
                    continue
                if accept(option):
                    # Keep the diagnostics of the unchanged seam frames.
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


def project_support(
    projector: Projector,
    candidate: np.ndarray,
    original: np.ndarray,
    start: int,
    end: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Apply the hard constraints to one optional support proposal with fixed seams."""
    current = original[start:end]
    inner = _interior(start, end, len(original))
    _pin(candidate, current, inner)
    candidate[:, 7:] = limit_joint_increments(
        candidate[:, 7:].clip(*projector.bounds), projector.rates
    )
    try:
        fixed, depth, *_ = projector.solve(candidate, None, 0.0, 32)
    except _Infeasible:
        return None
    # A rate or height repair can propagate into an otherwise clean boundary.
    if (inner.start and not np.array_equal(fixed[:2], current[:2])) or (
        inner.stop and not np.array_equal(fixed[-2:], current[-2:])
    ):
        _pin(fixed, current, inner)
        depth = _validated_depth(projector, fixed)
        if depth is None:
            return None
    # A closer foot must not be bought with a new large trunk displacement.
    if (fixed[:, 2] - current[:, 2]).max() > 0.035:
        return None
    return fixed, depth


def refine(
    projector: Projector,
    poses: np.ndarray,
    spread: np.ndarray | None = None,
    *,
    nominal: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Return feasible poses, swept self depths and repair statistics."""
    x = np.asarray(poses, dtype=np.float64).copy()
    if not np.isfinite(x).all() or (np.linalg.norm(x[:, 3:7], axis=1) < 1e-6).any():
        raise ValueError("Non-finite or degenerate IK solution")
    q = x[:, 3:7]
    q[1:] *= np.cumprod(np.where((q[:-1] * q[1:]).sum(1) < 0, -1, 1))[:, None]
    q[:] /= np.linalg.norm(q, axis=1, keepdims=True)
    joints = x[:, 7:]
    joints[:] = limit_joint_increments(joints.clip(*projector.bounds), projector.rates)

    stored, depths, opening, retry, passes = projector.solve(
        x.copy(),
        spread,
        0.42,
        16 if nominal is not None else 130,
        local_retry=nominal is not None,
    )
    windows = frames = 0
    if nominal is not None and depths.max() > _SELF_TOLERANCE:
        windows, frames = repair_residuals(
            projector, x, nominal, spread, stored, depths, opening, retry
        )
    diagnostics = refine_windows(
        projector, x, spread, stored, depths, opening, retry, nominal
    )
    return (
        stored,
        depths,
        dict(
            projection_passes=passes,
            residual_windows=windows,
            residual_frames=frames,
            abduction_frames=int(opening.sum()),
            **diagnostics,
        ),
    )
