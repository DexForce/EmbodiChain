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

"""Smooth and correct entire clips, then rank feasible trajectories."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

from ...._motion import limit_rate
from ._kinematics import ARM, Targets
from ._layout import DT, ROOT_Q
from ._model import (
    MAX_JOINT_SPEED,
    MAX_PENETRATION,
    SCALE,
    SIDES,
    SUBSTEPS,
    WAIST,
    unit,
)
from ._projection import Projector

__all__: list[str] = []


class _Profile(NamedTuple):
    """Alternative warm starts for limbs that cross another collider."""

    passes: int
    shoulder: float
    max_shoulder: float
    hip: float
    escape: float
    growth: float


_PROFILES = (
    _Profile(0, 0, 0, 0, 0.16, 0.004),
    _Profile(2, 3.5, 0.305, 4.8, 0.06, 0.002),
    _Profile(2, 1.55, 0.165, 2.25, 0.025, 0.0009),
    _Profile(1, 2.65, 0.215, 5.6, 0.025, 0.0005),
)


def _smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def _between(x: np.ndarray, idx: np.ndarray, fraction: float) -> np.ndarray:
    y = (1 - fraction) * x[idx] + fraction * x[idx + 1]
    y[:, 3:7] = unit(y[:, 3:7])
    return y


def _bias(
    x: np.ndarray, gaps: np.ndarray, profile: _Profile, solver: Projector
) -> None:
    """Bias a whole crossing towards the same side before normal projection."""
    joints = x[:, ROOT_Q:]
    left, right = SIDES
    for _ in range(profile.passes):
        depth, pair, _, _ = solver.evaluate(x)
        a, b = pair.T
        crossing = (
            (a >= left.leg.start)
            & (b >= left.leg.start)
            & ((a >= right.leg.start) != (b >= right.leg.start))
        )
        spread = _smooth(
            maximum_filter1d(np.where(crossing, (depth - 0.008).clip(0), 0.0), 11), 3.8
        )
        for i, side in enumerate(SIDES):
            arm = (a >= side.arm.start) & (a < side.arm.stop) & (b >= WAIST.stop - 1)
            bias = _smooth(
                maximum_filter1d(np.where(arm, (depth - 0.017).clip(0), 0.0), 11), 3.8
            )
            joints[:, side.shoulder_roll] += side.sign * np.minimum(
                bias * profile.shoulder, profile.max_shoulder
            )
            swing = np.clip(0.5 + (gaps[:, i] - gaps[:, 1 - i]) * 4, 0.03, 0.97)
            joints[:, side.hip_roll] += side.sign * spread * swing * 1.35
            joints[:, side.hip_yaw] -= side.sign * spread * swing * profile.hip
        x[:, ROOT_Q:] = x[:, ROOT_Q:].clip(*solver.bounds.T)


def _escape(
    delta: np.ndarray,
    count: np.ndarray,
    index: int,
    joint: int,
    step: int,
    profile: _Profile,
) -> None:
    """Move a trapped elbow, wrist, knee or foot using its proximal roll joint."""
    for side in SIDES:
        if joint in (side.arm.start + 3, side.arm.stop - 1):  # elbow, wrist
            axis = side.shoulder_roll
            break
        if joint in (side.leg.start + 3, side.leg.stop - 1):  # knee, ankle
            axis = side.hip_roll
            break
        # The original crossing profiles also move the right thigh out of the way.
        if side.name == "right" and joint == side.hip_yaw:
            axis = side.hip_roll
            break
    else:
        return
    radius = 5 + step // 2
    ids = np.arange(max(index - radius, 0), min(index + radius + 2, len(delta)))
    weights = np.exp(-0.5 * ((ids - index - 0.5) / (0.45 * radius)) ** 2)
    shift = side.sign * (profile.escape + profile.growth * step) * weights
    mask = abs(delta[ids, axis]) < abs(shift)
    delta[ids[mask], axis] = shift[mask]
    count[ids[mask]] = 1


def _swept(x: np.ndarray, solver: Projector, profile: _Profile) -> None:
    """Project penetrations between control frames onto both adjacent poses."""
    neighbours = np.arange(len(x) - 1)
    biased = profile.passes > 0
    retries = (0, 6, 13, 24, 40, 50) if biased else (0, 3, 7, 12, 20, 27)
    for k in range(60 if biased else 33):
        delta = np.zeros_like(x[:, ROOT_Q:])
        count = np.zeros(len(x))
        worst = 0.0
        for fraction in SUBSTEPS:
            mid = _between(x, neighbours, fraction)
            g = solver.evaluate(mid)
            bad = np.flatnonzero(g.depth > 3e-5)
            if not len(bad):
                continue
            worst = max(worst, g.depth[bad].max())
            ids = neighbours[bad]
            fixed = mid[bad]
            solver.project(fixed, 12)
            if k in retries:
                threshold = 0.018 if k < 3 else (0.001 if biased else 0.005)
                for j in bad[g.depth[bad] > threshold]:
                    _escape(delta, count, neighbours[j], g.pair[j, 0], k, profile)
            for ix in (ids, ids + 1):
                np.add.at(delta, ix, fixed[:, ROOT_Q:] - mid[bad, ROOT_Q:])
                np.add.at(count, ix, 1.0)
        if worst < 3.5e-5:
            break
        delta /= count[:, None].clip(1)
        before = x[:, ROOT_Q:].copy()
        x[:, ROOT_Q:] = limit_rate(
            before + delta + 0.37 * _smooth(delta, 0.93), 0.382
        ).clip(*solver.bounds.T)
        for _ in range(3):
            use = np.flatnonzero((abs(x[:, ROOT_Q:] - before) > 1e-10).any(1))
            local = x[use]
            solver.project(local, 24)
            x[use] = local
            x[:, ROOT_Q:] = limit_rate(x[:, ROOT_Q:], 0.386).clip(*solver.bounds.T)
        changed = np.flatnonzero((abs(x[:, ROOT_Q:] - before) > 1e-10).any(1))
        neighbours = np.unique(
            np.clip(
                np.r_[changed, changed - 1, neighbours if k else np.flatnonzero(count)],
                0,
                len(x) - 2,
            )
        )


def _correct(
    x: np.ndarray, gaps: np.ndarray, solver: Projector, profile: _Profile
) -> None:
    _bias(x, gaps, profile, solver)
    # Alternate separation and smoothing, then spread persistent corrections.
    for sigma in (1.2, 0.86, 0.6):
        solver.project(x, 7)
        x[:, ROOT_Q:] = limit_rate(_smooth(x[:, ROOT_Q:], sigma), 0.375).clip(
            *solver.bounds.T
        )
    for k in range(10):
        old = x[:, ROOT_Q:].copy()
        solver.project(x, 16)
        correction = x[:, ROOT_Q:] - old
        if k > 1 and abs(correction).max() < 0.0001:
            break
        x[:, ROOT_Q:] = limit_rate(
            x[:, ROOT_Q:] + 0.48 * _smooth(correction, 1.15), 0.376
        ).clip(*solver.bounds.T)
    # Pull trapped poses toward nearby feasible neighbours before the substep pass.
    for radius in (2, 4, 6, 9, 12, 16):
        bad = np.flatnonzero(solver.evaluate(x).depth > 5.0e-5)
        if not len(bad):
            break
        ids = np.unique(
            (bad[:, None] + np.arange(-radius, radius + 1)).clip(0, len(x) - 1)
        )
        left = x[(ids - radius).clip(0), ROOT_Q:]
        right = x[(ids + radius).clip(max=len(x) - 1), ROOT_Q:]
        x[ids, ROOT_Q:] = 0.35 * x[ids, ROOT_Q:] + 0.65 * (left + right) * 0.5
        for _ in range(5):
            solver.project(x, 16)
            x[:, ROOT_Q:] = limit_rate(x[:, ROOT_Q:], 0.386).clip(*solver.bounds.T)
    _swept(x, solver, profile)


def _ground(x: np.ndarray, gaps: np.ndarray, solver: Projector) -> None:
    """Preserve the source flight arc and lift only enough to clear the plane."""
    gap = solver.evaluate(x).floor
    desired = np.minimum((gaps.min(1) - 0.008).clip(0) * SCALE, gap.clip(0))
    desired *= np.clip((x[:, 2] - 0.3) / 0.45, 0.0, 1.0)
    x[:, 2] = (
        np.maximum(_smooth(x[:, 2] + (desired - gap), 1.15), x[:, 2] - gap) + 0.0001
    )
    lift = np.zeros(len(x))
    for fraction in SUBSTEPS:
        mid = _between(x, np.arange(len(x) - 1), fraction)
        d = (0.0001 - solver.evaluate(mid).floor).clip(0)
        lift[:-1] = np.maximum(lift[:-1], d)
        lift[1:] = np.maximum(lift[1:], d)
    x[:, 2] += np.maximum(lift, _smooth(lift, 0.8))


def _score(x: np.ndarray, goals: Targets, solver: Projector) -> dict[str, float]:
    """Rank the stored float32 poses, including the intervening 200 Hz samples."""
    poses = x.astype(np.float32).astype(float)
    poses[:, 3:7] = unit(poses[:, 3:7])
    g = solver.evaluate(poses)
    depth = float(g.depth.max())
    floor = float(g.floor.min())
    for frac in SUBSTEPS:
        mid = solver.evaluate(_between(poses, np.arange(len(x) - 1), frac))
        depth = max(depth, float(mid.depth.max()))
        floor = min(floor, float(mid.floor.min()))
    ankle = np.linalg.norm(g.ankles - goals.ankles, axis=-1)
    root = Rotation.from_quat(poses[:, [4, 5, 6, 3]])
    wrists = []
    for i, side in enumerate(SIDES):
        angles = poses[:, ROOT_Q:][:, side.arm]
        shoulder = Rotation.from_euler("YXZ", angles[:, :3])
        elbow = Rotation.from_euler("y", angles[:, 3, None])
        arm = shoulder.apply(ARM.upper) + (shoulder * elbow).apply(ARM.lower)
        wrists.append(
            np.linalg.norm(root.apply(arm) - goals.wrists_from_shoulders[:, i], axis=1)
        )
    wrist = np.stack(wrists, axis=1)

    def speed(points: np.ndarray) -> np.ndarray:
        return np.linalg.norm(np.gradient(points[:, :, :2], DT, axis=0), axis=2)

    stance = (
        (speed(goals.ankles) <= 0.1)
        & (goals.clearance <= 0.012)
        & (poses[:, 2, None] > 0.65)
    )
    slip = np.where(stance, speed(g.ankles), 0.0).max()
    # Prefer accurate whole-clip limb targets and penalize short-lived outliers.
    score = (
        5 * wrist.mean()
        + 4 * ankle.mean()
        + 0.30 * wrist.max()
        + 0.4 * ankle.max()
        + 0.04 * min(5, slip)
        + 0.55 * np.quantile(wrist, 0.995)
        + 0.3 * np.quantile(ankle, 0.995)
    )
    return dict(
        cost=float(score),
        penetration_m=depth,
        clearance_m=floor,
        peak_speed_rad_s=float(abs(np.diff(poses[:, ROOT_Q:], axis=0)).max() / DT),
        peak_stance_speed_m_s=float(slip),
        ankle_p95_m=float(np.quantile(ankle, 0.95)),
        wrist_p95_m=float(np.quantile(wrist, 0.95)),
    )


def refine(goals: Targets, solver: Projector) -> tuple[np.ndarray, dict[str, float]]:
    """Select a single feasible trajectory per clip without splicing IK branches."""
    seed = goals.poses.copy()
    seed[:, ROOT_Q:] = _smooth(seed[:, ROOT_Q:], 1.12)
    seed[:, :3] = _smooth(seed[:, :3], 0.8)
    quat = seed[:, 3:7]
    flips = (quat[1:] * quat[:-1]).sum(axis=1) < 0
    quat[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]
    quat[:] = unit(_smooth(quat, 0.82))
    best = None
    best_cost = np.inf
    expand = False
    attempts = []
    retry = None
    for i in range(len(_PROFILES) + 1):
        if i >= 2 and not expand:
            break
        if i < len(_PROFILES):
            x = seed.copy()
            _correct(x, goals.clearance, solver, _PROFILES[i])
        elif best is None and retry is not None:
            # Valid control poses can still cross between samples. Restart the
            # swept projection with rate slack on the least penetrating path.
            _, x, profile = retry
            x[:, ROOT_Q:] = limit_rate(x[:, ROOT_Q:], 0.38)
            solver.project(x, 20)
            _swept(x, solver, profile)
        else:
            break
        _ground(x, goals.clearance, solver)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite H1 pose after contact projection")
        stats = _score(x, goals, solver)
        attempts.append(stats)
        if i < len(_PROFILES) and (retry is None or stats["penetration_m"] < retry[0]):
            retry = (stats["penetration_m"], x, _PROFILES[i])
        # Try gentler escape directions for unresolved contacts or simultaneous
        # near-limit joint rates and sliding during nominal stance.
        feasible = (
            stats["penetration_m"] <= MAX_PENETRATION
            and stats["clearance_m"] >= 0
            and stats["peak_speed_rad_s"] <= MAX_JOINT_SPEED
        )
        expand |= not feasible or (
            stats["peak_speed_rad_s"] >= 19 and stats["peak_stance_speed_m_s"] > 0.5
        )
        if feasible and stats["cost"] < best_cost:
            best_cost = stats["cost"]
            best = (x, dict(profile=i, **stats))
    if best is None:
        raise ValueError(f"No feasible H1 trajectory. Candidate metrics: {attempts}")
    return best
