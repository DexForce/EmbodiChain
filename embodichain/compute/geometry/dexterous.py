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

"""Rigid first contact along disjoint URDF finger synergies, in SI units."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from embodichain.compute.kinematics.hand import HandFK
from ._hand_collision import _bvh, _convex, _load_hand

if TYPE_CHECKING:
    import coal
    import trimesh

__all__ = ["GraspFinger", "DexterousHand", "GraspTarget", "ContactHit", "GraspRejected"]


class GraspRejected(ValueError):
    """This candidate failed a geometric qualification check."""


@dataclass(frozen=True)
class GraspFinger:
    """A set of collision links that share a single stopping time.

    Args:
        joints: Independent coordinates commanded together.
        links: Collision links swept by the group, including mimic followers.
        tip: Link allowed to make first contact with the object.
    """

    joints: tuple[str, ...]
    links: tuple[str, ...]
    tip: str


@dataclass(frozen=True)
class ContactHit:
    """Nearest surface points in the object frame.

    Args:
        link: Hand link providing the contact.
        hull: Local index of the nearest convex component.
        gap: Positive surface separation in metres.
        hand_point: Witness on the hand.
        object_point: Witness on the object.
        inward: Unit normal pointing from hand to object.
    """

    link: str
    hull: int
    gap: float
    hand_point: np.ndarray
    object_point: np.ndarray
    inward: np.ndarray


def _hit(name: str, index: int, gap: float, result: coal.DistanceResult) -> ContactHit:
    p = result.getNearestPoint1().copy()
    q = result.getNearestPoint2().copy()
    normal = (q - p) / gap
    norm = np.linalg.norm(normal)
    if not np.isclose(norm, 1.0, rtol=1e-4):
        raise GraspRejected("ambiguous_witness")
    return ContactHit(name, index, gap, p, q, normal / norm)


def _transform(T: np.ndarray) -> coal.Transform3s:
    import coal

    return coal.Transform3s(T[:3, :3], T[:3, 3])


class GraspTarget:
    """Cache a convex distance query or a triangle BVH for a target.

    Args:
        mesh: Watertight, consistently oriented object in metres. Original
            triangles remain available for verification even on convex targets.
    """

    def __init__(self, mesh: trimesh.Trimesh) -> None:
        import coal

        if (
            mesh.is_empty
            or not np.isfinite(mesh.vertices).all()
            or mesh.faces.min() < 0
            or mesh.faces.max() >= len(mesh.vertices)
            or not mesh.is_volume
        ):
            raise ValueError("Provide a closed, outward-oriented solid in metres.")
        self.mesh = mesh.copy()
        self.bounds = np.asarray(self.mesh.bounds)
        self.pose = coal.Transform3s.Identity()
        self.convex = bool(self.mesh.is_convex)
        self.surface = _bvh(self.mesh)
        self.shape = _convex(self.mesh.vertices) if self.convex else self.surface


class DexterousHand:
    """Prepare convex link components for rigid, independent finger closure.

    Args:
        urdf: Rooted hand URDF path. Collision origins and scales are applied
            to the original mesh, box, tessellated sphere or cylinder.
        fingers: Closing groups, in the required output contact order.
        max_hulls: Number of new convex pieces for the nonconvex portion of
            each mesh. Already-convex components retain their source order.
        ignored_pairs: Self-collision exclusions (link, part, link, part).
            These never affect object or support-plane queries.
        active_names: Independent joint names in command order, or None for
            URDF order.
    """

    def __init__(
        self,
        urdf: str | Path,
        fingers: tuple[GraspFinger, ...],
        max_hulls: int = 4,
        ignored_pairs: tuple[tuple[str, int, str, int], ...] = (),
        *,
        active_names: Sequence[str] | None = None,
    ) -> None:
        import coal

        self.urdf = Path(urdf).expanduser().resolve(strict=True)
        self.kin = HandFK(self.urdf, active_names=active_names)
        self.fingers = tuple(fingers)
        if not self.fingers:
            raise ValueError("At least one closing group is required")
        self.parts, self.meshes = _load_hand(self.urdf, max_hulls)
        self._surface = {n: _bvh(m) for n, m in self.meshes.items()}
        self.idx = {name: self.kin.link_names.index(name) for name in self.parts}
        self.groups = [
            np.array([self.kin.active_names.index(n) for n in f.joints], dtype=int)
            for f in self.fingers
        ]
        assigned = [n for f in self.fingers for n in f.links]
        cols = np.concatenate(self.groups)
        if (
            len(assigned) != len(set(assigned))
            or not set(assigned) <= self.parts.keys()
            or any(f.tip not in f.links or not f.joints for f in self.fingers)
            or len(set(cols)) != len(cols)
        ):
            raise ValueError(
                "Each finger needs disjoint coordinate and collision groups."
            )
        self.static = tuple(n for n in self.parts if n not in assigned)
        self._link_owner = {n: i for i, f in enumerate(self.fingers) for n in f.links}
        self._owner = np.full(len(self.kin.active_names), -1)
        for i, group in enumerate(self.groups):
            self._owner[group] = i
        self._full_owner = self._owner[self.kin.source_indices]
        self.shape = {n: [_convex(v) for v in parts] for n, parts in self.parts.items()}
        self.radius = {
            n: np.linalg.norm(np.vstack(parts), axis=1).max()
            for n, parts in self.parts.items()
        }
        self.boxes = {}
        for n, parts in self.parts.items():
            lo, hi = np.array([v.min(0) for v in parts]), np.array(
                [v.max(0) for v in parts]
            )
            self.boxes[n] = ((lo + hi) / 2, (hi - lo) / 2)
        self.req = coal.DistanceRequest()
        self.req.enable_signed_distance = True
        self.req.gjk_tolerance = 1e-10
        self.req.epa_tolerance = 1e-9
        model = self.kin.model
        self.parents = {}
        for i, name in enumerate(self.kin.link_names[1:], 1):
            j = model.joint_indices[i]
            self.parents[name] = (
                model.link_names[model.parents[i]],
                None if j == -1 else j,
                model.joint_types[i],
            )
        for a, i, b, j in ignored_pairs:
            if (
                a not in self.parts
                or b not in self.parts
                or a == b
                or not 0 <= i < len(self.parts[a])
                or not 0 <= j < len(self.parts[b])
            ):
                raise ValueError("Unknown link or part in a self-collision exclusion")
        self.omit = set(ignored_pairs) | {(b, j, a, i) for a, i, b, j in ignored_pairs}

        def fixed_root(n: str) -> str:
            while n in self.parents and self.parents[n][1] is None:
                n = self.parents[n][0]
            return n

        def adjacent(a: str, b: str) -> bool:
            return a == b or (a in self.parents and fixed_root(self.parents[a][0]) == b)

        self.self_pairs = []
        for a, b in combinations(self.parts, 2):
            x, y = fixed_root(a), fixed_root(b)
            if not (adjacent(x, y) or adjacent(y, x)):
                self.self_pairs.append((a, b))

    def _speeds(self, pre: np.ndarray, end: np.ndarray) -> np.ndarray:
        # For any material point of a hull, ||d x / d alpha|| is bounded by
        # the sum of angular travel times downstream radius, plus linear travel.
        endpoints = np.stack((pre, end))
        full = self.kin.expand(endpoints)
        pos = self.kin.fk(endpoints)[..., :3, 3]
        delta = np.abs(full[1] - full[0])
        if np.any((self._owner < 0) & (end != pre)):
            raise ValueError("All moving coordinates must belong to a finger.")
        speeds = np.zeros(len(self.groups))
        owner = self._link_owner
        ids = self.kin.link_names
        for n in self.parts:
            r = self.radius[n]
            node = n
            speed = 0.0
            while node in self.parents:
                p, k, kind = self.parents[node]
                if k is not None and delta[k] > 0:
                    if self._full_owner[k] != owner.get(n):
                        raise ValueError(
                            f"Moving link {n} has a shared or unassigned coordinate."
                        )
                    speed += delta[k] * (1 if kind == 2 else r)
                r += np.linalg.norm(
                    pos[:, ids.index(p)] - pos[:, ids.index(node)], axis=1
                ).max()
                node = p
            if n in owner:
                speeds[owner[n]] = max(speeds[owner[n]], speed)
        if np.any(speeds <= 0):
            raise ValueError("Each closing group must move.")
        return speeds

    def _bounds(self, n: str, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c, e = self.boxes[n]
        center = c @ T[..., :3, :3].swapaxes(-2, -1) + T[..., None, :3, 3]
        half = e @ abs(T[..., :3, :3]).swapaxes(-2, -1)
        return center - half, center + half

    def _nearest(
        self, target: GraspTarget, poses: np.ndarray, links: tuple[str, ...]
    ) -> ContactHit:
        """Find the nearest convex piece using object_from_link transforms."""
        import coal

        best = np.inf
        hit = None
        for n in links:
            T = poses[self.idx[n]]
            lo, hi = self._bounds(n, T)
            d = np.maximum(0, np.maximum(lo - target.bounds[1], target.bounds[0] - hi))
            lower = np.linalg.norm(d, axis=1)
            tf = _transform(T)
            for k in np.argsort(lower):
                if lower[k] > best:
                    break
                out = coal.DistanceResult()
                gap = coal.distance(
                    self.shape[n][k], tf, target.shape, target.pose, self.req, out
                )
                if not np.isfinite(gap) or gap <= 0:
                    raise GraspRejected("overlap_or_zero_gap:" + n)
                if gap < best:
                    best = gap
                    hit = _hit(n, int(k), gap, out)
        if hit is None:
            raise ValueError("Empty collision group")
        return hit

    def _self_overlap(self, path: np.ndarray) -> tuple[str, int, str, int] | None:
        """Sample nonadjacent self collisions for a batch of root_from_link poses."""
        import coal

        boxes = {n: self._bounds(n, path[:, j]) for n, j in self.idx.items()}
        bounds = {n: (lo.min(1), hi.max(1)) for n, (lo, hi) in boxes.items()}
        for a, b in self.self_pairs:
            l, h = bounds[a]
            u, v = bounds[b]
            steps = np.flatnonzero(((h >= u) & (v >= l)).all(-1))
            if not len(steps):
                continue
            la, ha = boxes[a]
            lb, hb = boxes[b]
            for s in steps:
                mask = ((ha[s, :, None] >= lb[s]) & (hb[s] >= la[s, :, None])).all(-1)
                if not mask.any():
                    continue
                Ta, Tb = [_transform(path[s, self.idx[n]]) for n in (a, b)]
                for i, j in zip(*np.nonzero(mask)):
                    key = (a, int(i), b, int(j))
                    if key in self.omit:
                        continue
                    d = coal.distance(
                        self.shape[a][i],
                        Ta,
                        self.shape[b][j],
                        Tb,
                        self.req,
                        coal.DistanceResult(),
                    )
                    if not np.isfinite(d) or d < -1e-8:
                        return key
        return None

    def self_collision_mask(self, qpos: np.ndarray) -> np.ndarray:
        """Return a self-collision flag per independent posture in a (N, D) batch."""
        if np.ndim(qpos) != 2:
            raise ValueError("Expected a batch of independent joint positions")
        poses = self.kin.fk(qpos)
        return np.array(
            [self._self_overlap(t[None]) is not None for t in poses], dtype=bool
        )

    def _check_plane(self, path: np.ndarray, plane: np.ndarray) -> None:
        # Rotate the plane into each link frame instead of broadcasting many
        # link vertices into an array of transformed 3D points.
        for name, i in self.idx.items():
            pose = path[:, i]
            normals = plane[:3] @ pose[:, :3, :3]
            offsets = pose[:, :3, 3] @ plane[:3] + plane[3]
            mesh = self.meshes[name]
            # Reject impossible AABB contacts cheaply. Keep scratch linear
            # in vertex count even when a long path hugs the support plane.
            center = mesh.bounds.mean(axis=0)
            lower = offsets + normals @ center - abs(normals) @ (mesh.extents / 2)
            for step in np.flatnonzero(lower <= 1e-12):
                if (mesh.vertices @ normals[step]).min() + offsets[step] <= 0:
                    raise GraspRejected("support:" + name)

    def _check_approach(
        self,
        target: GraspTarget,
        end: np.ndarray,
        displacement: np.ndarray,
        plane: np.ndarray | None,
        clearance: float,
    ) -> None:
        if displacement.shape != (3,) or not np.isfinite(displacement).all():
            raise ValueError("approach must be a finite translation vector")
        distance = np.linalg.norm(displacement)
        if distance == 0:
            return
        poses = end.copy()
        poses[:, :3, 3] -= displacement
        if plane is not None:
            self._check_plane(poses[None], plane)
        # Pure translation is 1-Lipschitz when parametrized by travel distance.
        remaining = distance
        direction = displacement / distance
        for _ in range(192):
            nearest = self._nearest(target, poses, tuple(self.parts))
            # Advance only by the distance outside the requested envelope.
            gap = nearest.gap - clearance
            if clearance > 0 and gap <= 1e-10:
                raise GraspRejected("approach_clearance:" + nearest.link)
            if gap >= remaining:
                return
            remaining -= 0.9 * gap
            poses[:, :3, 3] = end[:, :3, 3] - remaining * direction
        raise GraspRejected("approach_budget")

    def _recheck(
        self,
        target: GraspTarget,
        final: np.ndarray,
        tips: tuple[str, ...],
        extra: tuple[str, ...],
        tol: float,
    ) -> list[ContactHit]:
        import coal

        contacts = {}
        for name in self.parts:
            proxy = self._nearest(target, final, (name,))
            # A closed solid can lie wholly within another with strictly
            # positive triangle distance. The solid query above and initial
            # containment checks are therefore necessary even for raw meshes.
            result = coal.DistanceResult()
            gap = coal.distance(
                self._surface[name],
                _transform(final[self.idx[name]]),
                target.surface,
                target.pose,
                self.req,
                result,
            )
            if not np.isfinite(gap) or gap <= 0:
                raise GraspRejected("surface_overlap:" + name)
            if name in tips and (gap > tol or proxy.gap > tol):
                raise GraspRejected("surface_gap:" + name)
            if gap <= tol:
                if name not in tips and name not in extra:
                    raise GraspRejected("blocked:" + name)
                if abs(proxy.gap - gap) > 1e-9:
                    raise GraspRejected("surface_gap:" + name)
                contacts[name] = _hit(name, proxy.hull, gap, result)
        return [contacts[n] for n in (*tips, *extra) if n in contacts]

    def solve(
        self,
        target: GraspTarget,
        object_from_root: np.ndarray,
        q_pre: np.ndarray,
        q_close: np.ndarray,
        tol: float = 1e-6,
        self_steps: int = 33,
        *,
        support_plane: np.ndarray | None = None,
        approach: np.ndarray | None = None,
        pregrasp_clearance_m: float = 0.0,
        additional_contacts: tuple[str, ...] = (),
        required_tip_groups: tuple[tuple[str, ...], ...] = (),
    ) -> tuple[np.ndarray, list[ContactHit]]:
        """Advance each closing group to a strictly positive gap at most tol.

        Args:
            target: Prepared object geometry.
            object_from_root: Fixed 4x4 root pose in the object frame.
            q_pre: Initial independent joint coordinates, shape (D,).
            q_close: Closure endpoint in the same order. Unassigned joints
                must stay fixed. Every group must have nonzero travel.
            tol: Contact tolerance in metres, at least 1e-8.
            self_steps: Discrete self and support checks along the straight
                joint path from pregrasp to the merged contact posture.
            support_plane: Optional object-frame (nx, ny, nz, d). The hand
                must remain on the side n dot x + d > 0.
            approach: Optional translation from start to pregrasp in the
                object frame, in metres. The hand maintains q_pre throughout.
            pregrasp_clearance_m: Optional positive separation from the object
                for all open hand links at the grasp pose and along the approach.
                This margin ends when the fingers start closing.
            additional_contacts: Other links allowed within contact tolerance
                at the final posture, including a static palm. Earlier
                obstruction of a moving finger still disqualifies the grasp.
            required_tip_groups: At least one tip per group must reach the target.
                Empty requires every tip. Fingers that finish their stroke
                without touching stay at their pregrasp positions.

        Returns:
            Active positions and object-frame witnesses in finger order, then
            additional touching links in requested order.

        Raises:
            GraspRejected: Obstruction, overlap, unreachable contact or exhausted
                search budget. Sampled checks do not certify continuous safety.
            ValueError: Invalid pose, limits, group or query settings.
        """
        extra = tuple(additional_contacts)
        tips = tuple(f.tip for f in self.fingers)
        tip_names = set(tips)
        if (
            len(set(extra)) != len(extra)
            or not set(extra) <= self.parts.keys() - tip_names
        ):
            raise ValueError(
                "Additional contacts must be distinct non-tip collision links"
            )
        required = required_tip_groups or tuple((tip,) for tip in tips)
        if any(not group or not set(group) <= tip_names for group in required):
            raise ValueError("Required tip groups must contain known fingertips")
        pre, end = np.asarray(q_pre, float), np.asarray(q_close, float)
        if pre.shape != (len(self.kin.active_names),) or end.shape != pre.shape:
            raise ValueError("Expected two independent joint vectors")
        T = np.asarray(object_from_root, float)
        if (
            T.shape != (4, 4)
            or not np.isfinite(T).all()
            or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            or np.linalg.det(T[:3, :3]) < 0
        ):
            raise ValueError("Expected object_from_root in SE(3).")
        if (
            tol < 1e-8
            or not np.isfinite(tol)
            or type(self_steps) is not int
            or self_steps < 2
        ):
            raise ValueError("Use a distance tolerance >= 1e-8 and >= 2 self-checks.")
        plane = None
        if support_plane is not None:
            plane = np.asarray(support_plane, dtype=float)
            if (
                plane.shape != (4,)
                or not np.isfinite(plane).all()
                or np.linalg.norm(plane[:3]) == 0
            ):
                raise ValueError("Expected a finite support plane with nonzero normal")
        if not 0 <= pregrasp_clearance_m < np.inf:
            raise ValueError("pregrasp_clearance_m must be finite and nonnegative")
        speeds = self._speeds(pre, end)
        q = pre.copy()
        poses = T @ self.kin.fk(pre)
        if pregrasp_clearance_m:
            nearest = self._nearest(target, poses, tuple(self.parts))
            if nearest.gap <= pregrasp_clearance_m:
                raise GraspRejected("pregrasp_clearance:" + nearest.link)
        if pregrasp_clearance_m < tol:
            for link in self.static:
                if (
                    self._nearest(target, poses, (link,)).gap <= tol
                    and link not in extra
                ):
                    raise GraspRejected("palm_precontact")
        if not target.convex:
            # A pure mesh distance is unsigned for a hull entirely inside a solid.
            centers = np.vstack(
                [
                    v.mean(0) @ poses[self.idx[n], :3, :3].T + poses[self.idx[n], :3, 3]
                    for n, parts in self.parts.items()
                    for v in parts
                ]
            )
            if target.mesh.contains(centers).any():
                raise GraspRejected("contained_pregrasp")
        if approach is not None:
            self._check_approach(
                target, poses, np.asarray(approach, float), plane, pregrasp_clearance_m
            )
        alpha = np.zeros(len(self.fingers))
        missed = set()
        live = set(range(len(self.fingers)))
        for step in range(192):
            for i in sorted(live):
                finger = self.fingers[i]
                hit = self._nearest(target, poses, finger.links)
                if hit.gap <= tol:
                    if step == 0:
                        raise GraspRejected("finger_precontact:" + hit.link)
                    if hit.link != finger.tip:
                        if (
                            hit.link not in extra
                            or self._nearest(target, poses, (finger.tip,)).gap > tol
                        ):
                            raise GraspRejected("blocked:" + hit.link)
                    live.remove(i)
                elif alpha[i] >= 1:
                    missed.add(finger.tip)
                    if any(missed.issuperset(group) for group in required):
                        raise GraspRejected("unreachable:" + finger.tip)
                    g = self.groups[i]
                    q[g] = pre[g]
                    live.remove(i)
                else:
                    alpha[i] = min(1.0, alpha[i] + 0.90 * hit.gap / speeds[i])
                    g = self.groups[i]
                    q[g] = (
                        end[g]
                        if alpha[i] == 1
                        else pre[g] + alpha[i] * (end[g] - pre[g])
                    )
            if not live:
                break
            poses = T @ self.kin.fk(q)
        else:
            raise GraspRejected("search_budget")
        path = self.kin.fk(np.linspace(pre, q, self_steps))
        overlap = self._self_overlap(path)
        if overlap is not None:
            raise GraspRejected("self:" + str(overlap))
        if plane is not None:
            self._check_plane(T @ path, plane)
        reached = tuple(tip for tip in tips if tip not in missed)
        return q, self._recheck(target, T @ path[-1], reached, extra, tol)
