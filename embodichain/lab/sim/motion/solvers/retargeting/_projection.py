# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Swept collision checks on the stored float32 trajectory, independent of training."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from embodichain.compute.trajectory import limit_joint_increments

__all__: list[str] = []

_SELF_TOLERANCE = 1e-4  # meters
_FLOOR_STEP = 0.02  # Maximum linearized ground correction in one pass.


def collision_model(path: Path, root: str, capsule_length: str) -> mj.MjModel:
    """Compile the collision-only URDF with a free joint, preserving link names."""
    doc = ET.parse(path).getroot()
    for tag in doc.findall("mujoco"):
        doc.remove(tag)
    for link in doc.findall("link"):
        for v in link.findall("visual"):
            link.remove(v)
    for mesh in doc.iter("mesh"):
        mesh.set("filename", str((path.parent / mesh.attrib["filename"]).resolve()))
    if capsule_length == "total":
        # Newton uses tip-to-tip capsule lengths in this convention.
        for c in doc.iter("capsule"):
            length = float(c.attrib["length"]) - 2 * float(c.attrib["radius"])
            if length <= 0:
                raise ValueError("Invalid total capsule length")
            c.set("length", str(length))
    ET.SubElement(
        ET.SubElement(doc, "mujoco"),
        "compiler",
        strippath="false",
        fusestatic="false",
        discardvisual="true",
    )
    ET.SubElement(doc, "link", name="world")
    free = ET.SubElement(doc, "joint", name="floating_root", type="floating")
    ET.SubElement(free, "parent", link="world")
    ET.SubElement(free, "child", link=root)
    spec = mj.MjSpec.from_string(ET.tostring(doc, encoding="unicode"))
    spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.01])
    return spec.compile()


_SUBSTEPS = 4


def sweep_span(start: int, stop: int) -> slice:
    """Map a half-open pose interval to its inclusive endpoint sweep."""
    return slice(_SUBSTEPS * start, _SUBSTEPS * (stop - 1) + 1)


def swept(x: np.ndarray, index: np.ndarray | None = None) -> np.ndarray:
    """Insert the three 200 Hz subframes between consecutive 50 Hz poses."""
    if index is None:
        block = np.empty((sweep_span(0, len(x)).stop, x.shape[1]), np.float64)
        block[::_SUBSTEPS] = x
        for j in range(1, _SUBSTEPS):
            block[j::_SUBSTEPS] = x[:-1] + (j / _SUBSTEPS) * (x[1:] - x[:-1])
    else:
        # After the initial scan only the intervals touched by an edit are dirty.
        left, sub = np.divmod(index, _SUBSTEPS)
        a = x[left]
        b = x[np.minimum(left + 1, len(x) - 1)]
        block = (a + (sub.astype(x.dtype)[:, None] / _SUBSTEPS) * (b - a)).astype(
            np.float64
        )
    block[:, 3:7] /= np.linalg.norm(block[:, 3:7], axis=1, keepdims=True)
    return block


def lift_endpoints(poses: np.ndarray, floors: np.ndarray) -> None:
    """Clear every sampled floor conflict without pulling down aerial frames."""
    lift = maximum_filter1d(floors, 7, mode="nearest")[::_SUBSTEPS]
    if lift.max() > 0:
        lift = np.maximum(lift, gaussian_filter1d(lift, 1.2))
        poses[:, 2] += np.where(lift > 0, lift + 0.00001, 0.0)


class _Infeasible(ValueError):
    """The stored trajectory violates a contact or joint speed constraint."""


class Projector:
    """Resolve contacts in the stored motion with joint and vertical root slack."""

    def __init__(
        self,
        model: mj.MjModel,
        joints: tuple[str, ...],
        limits: tuple[float, ...],
        escape: dict[int, tuple[int, int]],
        hips: tuple[int, ...] = (),
        frames: dict[str, str] | None = None,
    ) -> None:
        self.model = model
        self.escape = escape
        self.frames = {k: model.body(v).id for k, v in (frames or {}).items()}
        self.data = mj.MjData(model)
        self.order = np.array([int(model.joint(n).qposadr[0]) for n in joints])
        if sorted(self.order) != list(range(7, model.nq)):
            raise ValueError("Unexpected floating joint order")
        joint_ids = self.order - 6
        lower, upper = model.jnt_range[joint_ids].T
        midpoint = (lower + upper) * 0.5
        self.bounds = np.stack(
            (np.minimum(lower + 1e-4, midpoint), np.maximum(upper - 1e-4, midpoint))
        )
        self.bounds[:, ~model.jnt_limited[joint_ids].astype(bool)] = np.array(
            [[-np.inf], [np.inf]]
        )
        self.joints = joints
        self.limits = np.asarray(limits, dtype=np.float64)
        self.rates = self.limits * 0.999 / 50
        self.jac = np.empty((2, 3, model.nv))
        self.columns = np.r_[0, 1, 2, 4, 5, 6, 3, self.order]
        self.velocity_indices = self.order - 1
        # Label the subtrees of the configured hip roll joints. A wrist
        # touching a thigh or a hip touching the waist is not a leg crossing.
        self.leg = np.zeros(model.nbody, dtype=np.int8)
        if hips:
            self.leg[model.jnt_bodyid[self.order[list(hips)] - 6]] = (1, -1)
            for body, parent in enumerate(model.body_parentid):
                if not self.leg[body]:
                    self.leg[body] = self.leg[parent]

    def checked_peak_speed(self, stored: np.ndarray) -> float:
        """Check each joint after float32 storage and return the overall peak."""
        # One float32 step can exceed a slow joint's entire 20 ms allowance.
        # Subtract the stored values in float64 without copying both slices.
        delta = np.subtract(stored[1:, 7:], stored[:-1, 7:], dtype=np.float64)
        peaks = np.abs(delta, out=delta).max(axis=0, initial=0.0) * 50
        exceeded = peaks > self.limits
        if exceeded.any():
            i = exceeded.argmax()
            raise _Infeasible(
                f"Stored trajectory exceeds speed limit for joint {self.joints[i]}: "
                f"{peaks[i]:.9g} > {self.limits[i]:.9g}"
            )
        return float(peaks.max())

    def _step(
        self,
        contacts: list[tuple[mj.MjContact, int, int]],
        preserve_support: bool = False,
    ) -> np.ndarray:
        """Jointly project contact planes with a shared vertical root displacement.

        A self-contact row cancels root translation. A plane row can instead
        spend part of its correction lifting the root. Multiple pads share
        that slack so the solver need not straighten a folded leg to escape.
        """
        m, d = self.model, self.data
        rows = np.empty((len(contacts), len(self.order) + 1))
        rhs = np.empty(len(rows))
        # Prefer changing posture over spending vertical slack while a foot
        # is planted. The unconstrained sweep can lift farther to escape deep
        # contacts. Both recover the exact clearance on the stored trajectory.
        for i, (c, b0, b1) in enumerate(contacts):
            mj.mj_jac(m, d, self.jac[0], None, c.pos, b0)
            mj.mj_jac(m, d, self.jac[1], None, c.pos, b1)
            normal = c.frame[:3] @ (self.jac[1] - self.jac[0])
            rows[i, :-1] = normal[self.velocity_indices]
            rows[i, -1] = (0.075 if preserve_support else 0.5) * normal[2]
            rhs[i] = 0.0006 - c.dist if b0 and b1 else min(-c.dist, _FLOOR_STEP)
        step = np.zeros(rows.shape[1])
        norm = np.einsum("ij,ij->i", rows, rows) + 1e-6
        for _ in range(3 if len(rows) > 1 and rows[:, -1].any() else 1):
            for row, gap, scale in zip(rows, rhs, norm):
                residual = gap - row @ step
                if residual > 0:
                    step += row * (residual / scale)
        # Exact minimum root slack is recovered over both interval endpoints
        # after joint bounds, rate limits and nonlinear re-evaluation.
        return step[:-1]

    def inspect(
        self,
        x: np.ndarray,
        repair: bool = False,
        relieve_floor: bool = False,
        *,
        leg_contacts: np.ndarray | None = None,
        preserve_support: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return floor depth, self penetration and correction, optionally marking leg clashes."""
        m, d = self.model, self.data
        floor = np.zeros(len(x))
        depth = np.zeros(len(x))
        correction = np.zeros_like(x[:, 7:])
        states = np.empty_like(x, dtype=np.float64)
        states[:, self.columns] = x
        for i, pose in enumerate(states):
            d.qpos[:] = pose
            # Contact normals and point Jacobians need kinematics and
            # collision detection, but no mass or constraint factorization.
            mj.mj_fwdKinematics(m, d)
            mj.mj_collision(m, d)
            if not d.ncon:
                continue
            contacts = []
            # Bounded indexing avoids the binding's costly past-end lookup.
            records = d.contact
            for j in range(d.ncon):
                c = records[j]
                if c.dist >= 0:
                    continue
                b0, b1 = m.geom_bodyid[c.geom]
                if not b0 or not b1:
                    floor[i] = max(floor[i], -c.dist)
                else:
                    depth[i] = max(depth[i], -c.dist)
                    if (
                        leg_contacts is not None
                        and c.dist < -_SELF_TOLERANCE / 2
                        and self.leg[b0] * self.leg[b1] < 0
                    ):
                        leg_contacts[i] = True
                if repair:
                    contacts.append((c, b0, b1))
            if repair and (
                depth[i] > (_SELF_TOLERANCE / 2)
                or (preserve_support and floor[i] > 0.002)
                or (relieve_floor and floor[i] > _FLOOR_STEP)
            ):
                # Process floor normals last so the final joint update
                # accounts for support as well as separation.
                contacts.reverse()
                if floor[i] > 0:
                    contacts.sort(key=lambda entry: not (entry[1] and entry[2]))
                correction[i] = self._step(contacts, preserve_support)
        return floor, depth, correction

    @staticmethod
    def _bridge(joints: np.ndarray, active: np.ndarray, radius: int) -> np.ndarray:
        """Bridge the affected coordinates between two nearby feasible poses."""
        edit = np.zeros_like(joints)
        mask = maximum_filter1d(active.any(1), 2 * radius + 1)
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        for start, end in edges.reshape(-1, 2):
            if end - start > 3 * radius:
                continue
            axes = active[start:end].any(0)
            path = joints[start:end, axes]
            edit[start:end, axes] = np.linspace(path[0], path[-1], len(path)) - path
        return edit

    def _choose(
        self,
        x: np.ndarray,
        reference: np.ndarray,
        floors: np.ndarray,
        depths: np.ndarray,
        options: list[np.ndarray],
        *,
        limit_lift: bool = False,
    ) -> np.ndarray:
        """Select a repair per conflict window, keeping clear crossings intact."""
        joints = x[:, 7:]
        best = joints.copy()
        # Treat adjacent edits as a unit to avoid alternating between poses
        # on opposite sides of an obstacle at consecutive frames.
        edited = np.logical_or.reduce([(change != 0).any(1) for change in options])
        edges = np.flatnonzero(np.diff(np.r_[False, edited, False]))
        for start, end in edges.reshape(-1, 2):
            lo, hi = max(0, start - 1), min(len(x), end + 1)
            interval = sweep_span(lo, hi)

            def cost(
                floor: np.ndarray, depth: np.ndarray, pose: np.ndarray
            ) -> tuple[bool, float]:
                # First prefer a feasible sweep. Among alternatives, penalize
                # persistent and peak overlap, required lift and pose change.
                deviation = np.linalg.norm(pose - reference[lo:hi], axis=1)
                return (
                    bool(depth.max() > _SELF_TOLERANCE),
                    depth.mean()
                    + 0.2 * depth.max()
                    + 0.1 * floor.mean()
                    + 0.004 * deviation.mean(),
                )

            score = cost(floors[interval], depths[interval], joints[lo:hi])
            trial = x[lo:hi].copy()
            for change in options:
                if not change[lo:hi].any():
                    continue
                trial[:, 7:] = limit_joint_increments(
                    (joints[lo:hi] + change[lo:hi]).clip(*self.bounds), self.rates
                )
                f, d, _ = self.inspect(swept(trial.astype(np.float32)))
                # Prefer a local correction over a wide stance that drives a
                # foot into the ground. Keep the escape route for trapped legs.
                if limit_lift and (f - floors[interval]).max() > max(
                    _FLOOR_STEP, depths[interval].max()
                ):
                    continue
                value = cost(f, d, trial[:, 7:])
                if value < score:
                    score = value
                    best[start:end] = trial[start - lo : end - lo, 7:]
        return best - joints

    def _alternatives(
        self,
        joints: np.ndarray,
        shift: np.ndarray,
        spread: np.ndarray | None,
        attempt: int,
    ) -> list[np.ndarray]:
        """Try nearby poses when opposing normals trap a limb on the wrong side."""
        radius = min(12, 3 + attempt // 4)
        axes = abs(shift) > 1e-6
        active_joints = maximum_filter1d(axes, 2 * radius + 1, axis=0)
        taper = gaussian_filter1d(active_joints.astype(float), radius / 3, axis=0)
        ids = np.arange(len(joints))
        before = joints[np.maximum(0, ids - radius)]
        after = joints[np.minimum(len(joints) - 1, ids + radius)]
        roll = np.zeros_like(joints)
        for axis, (sign, _) in self.escape.items():
            roll[:, axis] = sign * 0.65 * taper[:, axis]
        options = [
            (0.5 * (before + after) - joints) * taper,
            roll * 0.08,
            roll * 0.28,
            roll,
        ]
        if spread is not None:
            options.append(spread * taper)
        if attempt >= 14:
            options.extend([self._bridge(joints, axes, k) for k in (3, 7)])
            options.extend([0.015 * np.sign(shift), -0.015 * np.sign(shift)])
        return options

    def solve(
        self,
        x: np.ndarray,
        spread: np.ndarray | None,
        shoulder_roll: float,
        max_passes: int,
        *,
        local_retry: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        """Project one independent trajectory or retry a padded conflict window."""
        joints = x[:, 7:]
        reference = joints.copy()
        opening = np.zeros(len(x), bool)
        retry = np.zeros(len(x), bool)
        initial = None
        # Only recheck intervals adjacent to modified joints.
        index = np.arange(sweep_span(0, len(x)).stop)
        floors = np.zeros(len(index))
        depths = np.zeros(len(index))
        weight = (index % _SUBSTEPS) / _SUBSTEPS
        for attempt in range(max_passes):
            stored = x.astype(np.float32)
            block = swept(stored, index if attempt else None)
            relieve = attempt < 2
            crossings = (
                np.zeros(len(block), bool)
                if attempt == 0 and spread is not None
                else None
            )
            floor, depth, delta = self.inspect(
                block, True, relieve, leg_contacts=crossings
            )
            floors[index], depths[index] = floor, depth
            # Give a deep plane-only violation two joint steps before using
            # exact vertical slack. Shallow stance contacts need no limb edits.
            deep = (floor > _FLOOR_STEP) & relieve
            if depths.max() <= _SELF_TOLERANCE and not deep.any():
                break
            # The final pass only validates the stored pose. Further work,
            # if needed, is restricted to the unresolved intervals below.
            if attempt + 1 == max_passes:
                break
            solve = (depth > (_SELF_TOLERANCE / 2)) | deep
            active = index[solve]
            left = active // _SUBSTEPS
            right = np.minimum(left + 1, len(x) - 1)
            w = weight[active, None]
            shift = np.zeros_like(joints)
            step = delta[solve].clip(-0.15, 0.15)
            np.add.at(shift, left, (1 - w) * step)
            np.add.at(shift, right, w * step)
            count = np.zeros(len(x))
            np.add.at(count, left, 1 - w[:, 0])
            np.add.at(count, right, w[:, 0])
            shift /= np.maximum(1.0, count[:, None])
            shift += 0.30 * gaussian_filter1d(shift, 1.0, axis=0, mode="nearest")
            shift = shift.clip(-0.16, 0.16)
            if crossings is not None and spread is not None:
                # Restrict both the initial and later proposals to a short
                # neighborhood of a measured left-right leg collision.
                window = maximum_filter1d(crossings, 37)[::_SUBSTEPS]
                spread = spread * gaussian_filter1d(window.astype(float), 1)[:, None]
                chosen = self._choose(
                    x, reference, floors, depths, [spread, -spread], limit_lift=True
                )
                take = (chosen != 0).any(1)
                opening = take
                shift[take] = chosen[take]
            if attempt == 0 and self.escape and shoulder_roll:
                # A deeply trapped forearm may need to cross the waist surface.
                # Check both axes so a shoulder-only contact stays local.
                # Leave deep ground contact to the coupled solver.
                roll = np.zeros_like(joints)
                severe = (
                    maximum_filter1d(np.where(floors <= _FLOOR_STEP, depths, 0), 7)[
                        ::_SUBSTEPS
                    ]
                    > 0.065
                )
                for axis, (sign, elbow) in self.escape.items():
                    mask = maximum_filter1d(
                        severe
                        & (abs(shift[:, elbow]) > 1e-6)
                        & (abs(shift[:, axis]) > 1e-6),
                        13,
                    )
                    roll[:, axis] = (
                        sign * shoulder_roll * gaussian_filter1d(mask.astype(float), 2)
                    )
                chosen = self._choose(x, reference, floors, depths, [roll])
                take = (chosen != 0).any(1)
                shift[take] = chosen[take]
                # Revisit only lift introduced by repair, not penetration
                # that was already present in the original source fit.
                initial = maximum_filter1d(floors, 7, mode="nearest")[::_SUBSTEPS]
                retry = maximum_filter1d(take, 41)
            if attempt % 8 == 6:
                options = self._alternatives(joints, shift, spread, attempt)
                chosen = self._choose(x, reference, floors, depths, options)
                take = (chosen != 0).any(1)
                shift[take] = chosen[take]
            update = limit_joint_increments(
                (joints + shift).clip(*self.bounds), self.rates
            )
            changed = (update.astype(np.float32) != stored[:, 7:]).any(axis=1)
            joints[:] = update
            touch = changed[:-1] | changed[1:]
            index = np.flatnonzero(
                np.r_[np.repeat(touch, _SUBSTEPS), changed[-1]]
                | (depths > _SELF_TOLERANCE)
            )
        if not local_retry and depths.max() > _SELF_TOLERANCE:
            raise _Infeasible(
                f"Residual swept self penetration {depths.max()*1000:.3f} mm"
            )
        lift_endpoints(stored, floors)
        if initial is not None and retry.any():
            retry &= stored[:, 2] - x[:, 2] - initial > 0.035
        return stored, depths, opening, retry, attempt
