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

"""Enforce geometric constraints on whole DexForce H1 reference clips."""

from __future__ import annotations

from typing import NamedTuple

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

if __package__:
    from ._h1_kinematics import Targets, _SCALE, _unit
else:
    from _h1_kinematics import Targets, _SCALE, _unit

__all__: list[str] = []

_SUBSTEPS = (0.25, 0.5, 0.75)
_DT = 0.02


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


class _Geometry(NamedTuple):
    depth: np.ndarray
    pair: np.ndarray
    floor: np.ndarray
    ankles: np.ndarray


class Projector:
    """Reuse MuJoCo scratch data for one clip, without advancing simulation time."""

    def __init__(self, model: mj.MjModel) -> None:
        self.model = model
        self.data = mj.MjData(model)
        self.bounds = model.jnt_range[1:] + [0.003, -0.003]
        self.projection_bounds = model.jnt_range[1:] + [0.001, -0.001]
        self.feet = [model.body(f"arena_0_{s}_ankle_x_link").id for s in "lr"]
        self.pads = model.geom_pos[model.geom_bodyid == self.feet[0]]
        if (model.nq, model.nv, len(self.pads)) != (38, 37, 10):
            raise ValueError("Expected a floating DexForce H1 with spherical foot pads")
        # Joint indices in the verified H1 layout. The torso has no scalar joint.
        self.joint = model.body_jntadr - 1
        self.inverse_weights = np.r_[
            np.full(2, 0.12), np.ones(14), np.full(3, 0.03), np.full(12, 0.075)
        ]
        self.delta = np.empty(31)
        self.j0 = np.empty((3, model.nv))
        self.j1 = np.empty_like(self.j0)
        self.robot = np.flatnonzero(model.geom_bodyid)
        self.radius = model.geom_size[self.robot, 0]
        self.half_length = np.where(
            model.geom_type[self.robot] == mj.mjtGeom.mjGEOM_CAPSULE,
            model.geom_size[self.robot, 1],
            0.0,
        )

    def _separate(self, pose: np.ndarray, iterations: int) -> tuple[float, int, int]:
        """Project contacts along relative point Jacobians, keeping the root fixed."""
        model, data = self.model, self.data
        delta = self.delta
        for step in range(iterations + 1):
            data.qpos[:] = pose
            mj.mj_fwdPosition(model, data)
            delta.fill(0)
            worst = (0.0, -1, -1)
            for c in data.contact:
                b0, b1 = model.geom_bodyid[c.geom]
                if b0 == 0 or b1 == 0:
                    continue
                if -c.dist > worst[0]:
                    worst = (-c.dist, self.joint[b0], self.joint[b1])
                if step == iterations or c.dist >= 0.0006:
                    continue
                mj.mj_jac(model, data, self.j0, None, c.pos, b0)
                mj.mj_jac(model, data, self.j1, None, c.pos, b1)
                row = (self.j1[:, 6:] - self.j0[:, 6:]).T @ c.frame[:3]
                direction = self.inverse_weights * row
                residual = 0.0006 - c.dist - row @ delta
                if residual > 0:
                    delta += direction * (residual / (row @ direction + 1e-5))
            if step == iterations or worst[0] < 1.0e-5 or delta @ delta < 1.0e-13:
                return worst
            scale = 0.92 * min(1.0, 0.13 / abs(delta).max())
            pose[7:] = np.clip(
                pose[7:] + scale * delta,
                *self.projection_bounds.T,
            )
        raise RuntimeError("Invalid projection count")

    def project(self, x: np.ndarray, iterations: int) -> None:
        """Correct only the joints. Skip the floor and ankle buffers in these passes."""
        for pose in x:
            self._separate(pose, iterations)

    def evaluate(self, x: np.ndarray) -> _Geometry:
        """Measure self-contact, lowest collider height and ankle positions."""
        depth = np.empty(len(x))
        pair = np.empty((len(x), 2), dtype=int)
        height = np.empty((len(x), len(self.robot)))
        tilt = np.empty_like(height)
        ankles = np.empty((len(x), 2, 3))
        for i, pose in enumerate(x):
            depth[i], pair[i, 0], pair[i, 1] = self._separate(pose, 0)
            height[i] = self.data.geom_xpos[self.robot, 2]
            tilt[i] = self.data.geom_xmat[self.robot, 8]
            ankles[i] = self.data.xpos[self.feet]
        floor = (height - self.radius - self.half_length * abs(tilt)).min(axis=1)
        return _Geometry(depth, pair, floor, ankles)


def _smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def _limit_rate(x: np.ndarray, limit: float) -> np.ndarray:
    """Bound adjacent joint increments by averaging both Lipschitz envelopes."""
    if abs(np.diff(x, axis=0)).max() <= limit:
        return x
    t = np.arange(len(x))[:, None] * limit
    high = np.maximum(
        np.maximum.accumulate(x + t, axis=0) - t,
        np.maximum.accumulate((x - t)[::-1], axis=0)[::-1] + t,
    )
    low = np.minimum(
        np.minimum.accumulate(x - t, axis=0) + t,
        np.minimum.accumulate((x + t)[::-1], axis=0)[::-1] - t,
    )
    return (low + high) * 0.5


def _between(x: np.ndarray, idx: np.ndarray, fraction: float) -> np.ndarray:
    y = (1 - fraction) * x[idx] + fraction * x[idx + 1]
    y[:, 3:7] = _unit(y[:, 3:7])
    return y


def _bias(
    x: np.ndarray, gaps: np.ndarray, profile: _Profile, solver: Projector
) -> None:
    """Bias a whole crossing towards the same side before normal projection."""
    for _ in range(profile.passes):
        depth, pair, _, _ = solver.evaluate(x)
        a, b = pair.T
        crossing = (a >= 19) & (b >= 19) & ((a >= 25) != (b >= 25))
        spread = _smooth(
            maximum_filter1d(np.where(crossing, (depth - 0.008).clip(0), 0.0), 11), 3.8
        )
        for i, sign in enumerate((1, -1)):
            arm = (a >= 2 + 7 * i) & (a <= 8 + 7 * i) & (b >= 18)
            bias = _smooth(
                maximum_filter1d(np.where(arm, (depth - 0.017).clip(0), 0.0), 11), 3.8
            )
            x[:, 10 + 7 * i] += sign * np.minimum(
                bias * profile.shoulder, profile.max_shoulder
            )
            swing = np.clip(0.5 + (gaps[:, i] - gaps[:, 1 - i]) * 4, 0.03, 0.97)
            x[:, 27 + 6 * i] += sign * spread * swing * 1.35
            x[:, 28 + 6 * i] -= sign * spread * swing * profile.hip
        x[:, 7:] = x[:, 7:].clip(*solver.bounds.T)


def _escape(
    delta: np.ndarray,
    count: np.ndarray,
    index: int,
    joint: int,
    step: int,
    profile: _Profile,
) -> None:
    """Move a trapped elbow, wrist, knee or foot using its proximal roll joint."""
    if joint in (5, 8, 12, 15):
        side = int(joint >= 9)
        axis = 3 + 7 * side
    elif joint in (22, 24, 27, 28, 30):
        side = int(joint >= 25)
        axis = 20 + 6 * side
    else:
        return
    radius = 5 + step // 2
    ids = np.arange(max(index - radius, 0), min(index + radius + 2, len(delta)))
    weights = np.exp(-0.5 * ((ids - index - 0.5) / (0.45 * radius)) ** 2)
    shift = (1 - 2 * side) * (profile.escape + profile.growth * step) * weights
    mask = abs(delta[ids, axis]) < abs(shift)
    delta[ids[mask], axis] = shift[mask]
    count[ids[mask]] = 1


def _swept(x: np.ndarray, solver: Projector, profile: _Profile) -> None:
    """Project penetrations between control frames onto both adjacent poses."""
    neighbours = np.arange(len(x) - 1)
    biased = profile.passes > 0
    retries = (0, 6, 13, 24, 40, 50) if biased else (0, 3, 7, 12, 20, 27)
    for k in range(60 if biased else 33):
        delta = np.zeros_like(x[:, 7:])
        count = np.zeros(len(x))
        worst = 0.0
        for fraction in _SUBSTEPS:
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
                np.add.at(delta, ix, fixed[:, 7:] - mid[bad, 7:])
                np.add.at(count, ix, 1.0)
        if worst < 3.5e-5:
            break
        delta /= count[:, None].clip(1)
        before = x[:, 7:].copy()
        x[:, 7:] = _limit_rate(
            before + delta + 0.37 * _smooth(delta, 0.93), 0.382
        ).clip(*solver.bounds.T)
        for _ in range(3):
            use = np.flatnonzero((abs(x[:, 7:] - before) > 1e-10).any(1))
            local = x[use]
            solver.project(local, 24)
            x[use] = local
            x[:, 7:] = _limit_rate(x[:, 7:], 0.386).clip(*solver.bounds.T)
        changed = np.flatnonzero((abs(x[:, 7:] - before) > 1e-10).any(1))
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
        x[:, 7:] = _limit_rate(_smooth(x[:, 7:], sigma), 0.375).clip(*solver.bounds.T)
    for k in range(10):
        old = x[:, 7:].copy()
        solver.project(x, 16)
        correction = x[:, 7:] - old
        if k > 1 and abs(correction).max() < 0.0001:
            break
        x[:, 7:] = _limit_rate(x[:, 7:] + 0.48 * _smooth(correction, 1.15), 0.376).clip(
            *solver.bounds.T
        )
    # Pull trapped poses toward nearby feasible neighbours before the substep pass.
    for radius in (2, 4, 6, 9, 12, 16):
        bad = np.flatnonzero(solver.evaluate(x).depth > 5.0e-5)
        if not len(bad):
            break
        ids = np.unique(
            (bad[:, None] + np.arange(-radius, radius + 1)).clip(0, len(x) - 1)
        )
        left = x[(ids - radius).clip(0), 7:]
        right = x[(ids + radius).clip(max=len(x) - 1), 7:]
        x[ids, 7:] = 0.35 * x[ids, 7:] + 0.65 * (left + right) * 0.5
        for _ in range(5):
            solver.project(x, 16)
            x[:, 7:] = _limit_rate(x[:, 7:], 0.386).clip(*solver.bounds.T)
    _swept(x, solver, profile)


def _ground(x: np.ndarray, gaps: np.ndarray, solver: Projector) -> None:
    """Preserve the source flight arc and lift only enough to clear the plane."""
    gap = solver.evaluate(x).floor
    desired = np.minimum((gaps.min(1) - 0.008).clip(0) * _SCALE, gap.clip(0))
    desired *= np.clip((x[:, 2] - 0.3) / 0.45, 0.0, 1.0)
    x[:, 2] = (
        np.maximum(_smooth(x[:, 2] + (desired - gap), 1.15), x[:, 2] - gap) + 0.0001
    )
    lift = np.zeros(len(x))
    for fraction in _SUBSTEPS:
        mid = _between(x, np.arange(len(x) - 1), fraction)
        d = (0.0001 - solver.evaluate(mid).floor).clip(0)
        lift[:-1] = np.maximum(lift[:-1], d)
        lift[1:] = np.maximum(lift[1:], d)
    x[:, 2] += np.maximum(lift, _smooth(lift, 0.8))


def _score(x: np.ndarray, goals: Targets, solver: Projector) -> dict[str, float]:
    """Rank the stored float32 poses, including the intervening 200 Hz samples."""
    poses = x.astype(np.float32).astype(float)
    poses[:, 3:7] = _unit(poses[:, 3:7])
    g = solver.evaluate(poses)
    depth = float(g.depth.max())
    floor = float(g.floor.min())
    for frac in _SUBSTEPS:
        mid = solver.evaluate(_between(poses, np.arange(len(x) - 1), frac))
        depth = max(depth, float(mid.depth.max()))
        floor = min(floor, float(mid.floor.min()))
    ankle = np.linalg.norm(g.ankles - goals.ankles, axis=-1)
    root = Rotation.from_quat(poses[:, [4, 5, 6, 3]])
    wrists = []
    for i, start in enumerate((9, 16)):
        shoulder = Rotation.from_euler("YXZ", poses[:, start : start + 3])
        elbow = Rotation.from_euler("y", poses[:, start + 3, None])
        arm = shoulder.apply([0, 0, -0.256]) + (shoulder * elbow).apply([0.256, 0, 0])
        wrists.append(
            np.linalg.norm(root.apply(arm) - goals.wrists_from_shoulders[:, i], axis=1)
        )
    wrist = np.stack(wrists, axis=1)

    def speed(points: np.ndarray) -> np.ndarray:
        return np.linalg.norm(np.gradient(points[:, :, :2], _DT, axis=0), axis=2)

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
        peak_speed_rad_s=float(abs(np.diff(poses[:, 7:], axis=0)).max() / _DT),
        peak_stance_speed_m_s=float(slip),
        ankle_p95_m=float(np.quantile(ankle, 0.95)),
        wrist_p95_m=float(np.quantile(wrist, 0.95)),
    )


def refine(goals: Targets, solver: Projector) -> tuple[np.ndarray, dict]:
    """Select a single feasible trajectory per clip without splicing IK branches."""
    seed = goals.poses.copy()
    seed[:, 7:] = _smooth(seed[:, 7:], 1.12)
    seed[:, :3] = _smooth(seed[:, :3], 0.8)
    quat = seed[:, 3:7]
    flips = (quat[1:] * quat[:-1]).sum(axis=1) < 0
    quat[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]
    quat[:] = _unit(_smooth(quat, 0.82))
    best = None
    best_cost = np.inf
    expand = False
    attempts = []
    for i, profile in enumerate(_PROFILES):
        if i >= 2 and not expand:
            break
        x = seed.copy()
        _correct(x, goals.clearance, solver, profile)
        _ground(x, goals.clearance, solver)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite H1 pose after contact projection")
        stats = _score(x, goals, solver)
        attempts.append(stats)
        # Try gentler escape directions for unresolved contacts or simultaneous
        # near-limit joint rates and sliding during nominal stance.
        feasible = (
            stats["penetration_m"] <= 0.0001
            and stats["clearance_m"] >= 0
            and stats["peak_speed_rad_s"] <= 20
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
