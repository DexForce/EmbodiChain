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

"""Target-only open-hand checks before the intentional grasp approach."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from embodichain.lab.sim.affordance.interactions import AntipodalAffordance

__all__: list[str] = []


def _skin(attrs: dict | None) -> float:
    from embodichain.lab.sim.cfg.rigid import CollisionPropertiesCfg

    props = (attrs or {}).get("collision_props") or {}
    offset = props.get("contact_offset")
    if offset is None:
        offset = CollisionPropertiesCfg().contact_offset
    if not math.isfinite(offset) or offset < 0:
        raise ValueError("An open-hand reach needs finite nonnegative contact offsets.")
    return float(offset)


class _OpenHandReach:
    """Check the actual open hand against a target mesh shared across trials."""

    def __init__(
        self,
        affordance: AntipodalAffordance,
        generator: Any,
        opened: torch.Tensor,
        closed: torch.Tensor,
    ) -> None:
        import coal
        from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache
        from embodichain.toolkits.graspkit.pg_grasp.fixed_geometry import (
            FixedGripperCollisionGeometry,
        )

        if (
            not isinstance(affordance, AntipodalAffordance)
            or affordance.mesh_vertices is None
        ):
            raise ValueError("check_open_hand_reach requires the pickup object's mesh.")
        cache = getattr(generator, "validated_labels", None)
        if isinstance(cache, ValidatedGraspCache):
            commands = torch.stack((opened, closed), dim=1)
            if not torch.equal(commands, commands[:1].expand_as(commands)):
                raise ValueError(
                    "Open-hand reach needs the same hand commands in every row."
                )
            bound = cache.with_commands(commands[0])
            geometry, hand = bound.geometry, bound.hand
        else:
            geometry, hand = getattr(generator, "collision_geometry", None), {}
        if not isinstance(geometry, FixedGripperCollisionGeometry):
            raise ValueError(
                "check_open_hand_reach requires calibrated open-hand surfaces."
            )

        def vector(points: np.ndarray) -> Any:
            result = coal.StdVec_Vec3s()
            for point in points:
                result.append(point)
            return result

        self.vertices = affordance.mesh_vertices.detach().cpu().double().numpy()
        triangles = coal.StdVec_Triangle()
        for face in affordance.mesh_triangles.detach().cpu().tolist():
            triangles.append(coal.Triangle(*face))
        self.mesh = coal.BVHModelOBBRSS()
        if (
            self.mesh.beginModel(len(triangles), len(self.vertices))
            or self.mesh.addSubModel(vector(self.vertices), triangles)
            or self.mesh.endModel()
        ):
            raise ValueError("Cannot build target mesh for open-hand reach.")
        source = geometry.provenance
        transform = np.asarray(source["grasp_from_tcp"])
        self.points = (geometry.points.numpy() - transform[:3, 3]) @ transform[:3, :3]
        self.radius = float(np.linalg.norm(self.points, axis=1).max())
        self.parts = []
        # Surface sampling includes every collision vertex. Keep each convex
        # proxy separate, so the two jaws never fill the free space between.
        start = 0
        for item in source.get("parts", ()):
            end = start + item["surface_point_count"]
            points = self.points[start:end]
            if len(points) < 4 or np.linalg.matrix_rank(points - points[0]) < 3:
                raise ValueError("Open-hand collision parts must span a volume.")
            shape = coal.Convex.convexHull(vector(points), True, "Qt")
            link = hand.get("link_attrs", {}).get(item["link"], {})
            attrs = link.get("attrs", {})
            if not attrs.get("collision_props"):
                attrs = hand.get("attrs")
            self.parts.append(
                (shape, _skin(affordance.validation_attrs) + _skin(attrs))
            )
            start = end
        if start != len(self.points):
            raise ValueError("Missing per-part geometry for open-hand reach.")

    def clear(
        self,
        path: np.ndarray,
        pose: np.ndarray,
        pre: np.ndarray,
        distance: float,
    ) -> bool:
        """Check the open hand through pre-grasp and bound its insertion.

        Contact is checked up to the last visit to pre-grasp, never during
        closure or lift. After that visit the hand may move at most one
        approach length, plus pose tolerance, away from pre-grasp.

        A point on the hand moves by at most the translation plus its arc
        length during a straight translation and shortest rotation between FK
        samples. Test a conservative swept envelope first and only subdivide
        intervals where the clearance inside that envelope is uncertain.
        """
        import coal
        from scipy.spatial.transform import Rotation

        if not np.isfinite(path).all():
            return False
        error = np.linalg.norm(path[:, :3, 3] - pre[:3, 3], axis=1)
        rotation = path[:, :3, :3] @ pre[:3, :3].T
        angle = np.arccos(
            np.clip((np.trace(rotation, axis1=1, axis2=2) - 1) / 2, -1, 1)
        )
        error += self.radius * angle
        visit = len(error) - 1 - int(error[::-1].argmin())
        tolerance = min(0.005, distance / 4)
        if error[visit] > tolerance:
            return False
        # Only the short insertion may make intentional contact. A change of
        # IK branch can take the hand back across the scene after visiting
        # pre-grasp, even with exact poses at both ends. Bound the whole open
        # hand's excursion, including rotation about a fixed TCP.
        if np.any(error[visit:] > distance + tolerance):
            return False
        path = path[: visit + 1]
        # Frobenius norm of R1-R0 is sqrt(8) sin(angle/2).
        change = np.linalg.norm(np.diff(path[:, :3, :3], axis=0), axis=(1, 2))
        travel = np.linalg.norm(np.diff(path[:, :3, 3], axis=0), axis=1)
        travel += 2 * self.radius * np.arcsin(np.minimum(1, change / math.sqrt(8)))
        target = coal.Transform3s(pose[:3, :3], pose[:3, 3])
        request = coal.CollisionRequest()
        request.enable_contact = False
        result = coal.CollisionResult()

        def free(tcp: np.ndarray, margin: float) -> bool:
            hand = coal.Transform3s(tcp[:3, :3], tcp[:3, 3])
            for shape, skin in self.parts:
                result.clear()
                request.security_margin = float(margin) + skin
                if coal.collide(self.mesh, target, shape, hand, request, result):
                    return False
            return True

        def sweep(a: np.ndarray, b: np.ndarray, bound: float, depth: int = 0) -> bool:
            if free(a, bound):
                return True
            if depth >= 6 or not free(a, 0):
                return False
            mid = (a + b) / 2
            relative = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3])
            mid[:3, :3] = (
                a[:3, :3] @ Rotation.from_rotvec(relative.as_rotvec() / 2).as_matrix()
            )
            return sweep(a, mid, bound / 2, depth + 1) and sweep(
                mid, b, bound / 2, depth + 1
            )

        return free(path[-1], 0) and all(
            sweep(a, b, bound) for a, b, bound in zip(path, path[1:], travel)
        )
