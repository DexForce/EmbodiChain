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

"""Row-local Pinocchio/Coal scenes for simulation free-space planning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from embodichain.lab.sim.cfg.source import _asset_file_path
from embodichain.lab.task_program.runtime.parallel_executor import ParallelSafetyError

if TYPE_CHECKING:
    from embodichain.lab.sim.objects import Robot
    from embodichain.lab.sim.objects.rigid_object import CollisionShapeDesc
    from embodichain.lab.sim.sim_manager import SimulationManager

__all__: list[str] = []


def _numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().double().numpy()


def _geometry(desc: CollisionShapeDesc) -> Any:
    """Mesh collision bodies use a conservative convex hull of the scaled vertices."""
    import coal

    kind = desc.shape_type.name
    if kind == "BOX" and desc.half_extents is not None:
        constructor, dimensions = coal.Box, 2 * _numpy(desc.half_extents)
    elif kind == "SPHERE" and desc.radius is not None:
        constructor, dimensions = coal.Sphere, (desc.radius,)
    elif kind == "CAPSULE" and desc.radius is not None and desc.half_height is not None:
        constructor, dimensions = coal.Capsule, (desc.radius, 2 * desc.half_height)
    elif desc.vertices is not None:
        vertices = _numpy(desc.vertices)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or not np.isfinite(vertices).all()
            or len(vertices) < 4
            or np.linalg.matrix_rank(vertices - vertices[0]) != 3
        ):
            raise ValueError(f"Invalid mesh collision vertices for {desc.name}")
        points = coal.StdVec_Vec3s()
        for v in vertices:
            points.append(v)
        return coal.Convex.convexHull(points, True, "Qt")
    else:
        raise ValueError(f"Unsupported obstacle shape {kind}")
    if not np.isfinite(dimensions).all() or min(dimensions) <= 0:
        raise ValueError("Expected positive finite obstacle dimensions")
    return constructor(*dimensions)


def _same_shape(a: CollisionShapeDesc, b: CollisionShapeDesc) -> bool:
    return (
        a.shape_type == b.shape_type
        and a.radius == b.radius
        and a.half_height == b.half_height
        and all(
            x is y or (x is not None and y is not None and torch.equal(x, y))
            for x, y in (
                (a.half_extents, b.half_extents),
                (a.local_pose, b.local_pose),
                (a.vertices, b.vertices),
            )
        )
    )


@dataclass(slots=True)
class _Chain:
    model: Any
    data: Any
    shapes: Any
    placements: Any
    columns: np.ndarray
    first: int


def _model(native: Robot, offset: int, scene: Any) -> _Chain:
    import pinocchio as pin

    path = _asset_file_path(native.cfg)
    if (
        not native.cfg.root_props.fixed_base
        or not path
        or Path(path).suffix.lower() != ".urdf"
    ):
        raise ValueError(f"{native.uid}: avoidance requires a fixed-base URDF")
    model = pin.buildModelFromUrdf(str(path))
    shapes = pin.buildGeomFromUrdf(
        model,
        str(path),
        pin.GeometryType.COLLISION,
        package_dirs=[str(Path(path).parent)],
    )
    names = list(model.names)[1:]
    covered = {s.parentJoint for s in shapes.geometryObjects}
    if (
        not names
        or set(names) != set(native.joint_names)
        or any(j.nq != 1 or j.nv != 1 for j in list(model.joints)[1:])
        or not set(range(1, model.njoints)) <= covered
    ):
        raise ValueError(
            f"{native.uid}: expected scalar URDF joints with collision geometry"
        )
    first = scene.ngeoms
    for shape in shapes.geometryObjects:
        shape.name = f"{native.uid}/{shape.name}"
        index = scene.addGeometryObject(shape)
        for other in range(index):
            if other >= first:
                a, b = (
                    shape.parentJoint,
                    shapes.geometryObjects[other - first].parentJoint,
                )
                if a == b or model.parents[a] == b or model.parents[b] == a:
                    continue
            scene.addCollisionPair(pin.CollisionPair(other, index))
    return _Chain(
        model,
        model.createData(),
        shapes,
        shapes.createData(),
        np.array([offset + native.joint_names.index(name) for name in names]),
        first,
    )


class _World:
    """One bridge owns the cached geometry and scratch placements.

    State vectors concatenate the physical robots in scene order. Control
    endpoints may address an arbitrary subset, including a combined arm
    group. Uncontrolled robots still participate in collision queries.
    """

    def __init__(
        self, sim: SimulationManager, robot: Robot, clearance_m: float
    ) -> None:
        import coal
        import pinocchio as pin

        self.sim = sim
        self.robot = robot
        self.robots = {uid: sim.get_robot(uid) for uid in sim.get_robot_uid_list()}
        self.bodies = {
            uid: sim.get_rigid_object(uid) for uid in sim.get_rigid_object_uid_list()
        }
        self.ground = "default_plane" in sim.asset_uids
        self._check_scene()
        self.model = pin.GeometryModel()
        self.chains = []
        offsets = {}
        offset = 0
        mimic = []
        for uid, native in self.robots.items():
            self.chains.append(_model(native, offset, self.model))
            offsets[uid] = offset
            for child, parent, scale, bias in zip(
                native.mimic_ids,
                native.mimic_parents,
                native.mimic_multipliers,
                native.mimic_offsets,
                strict=True,
            ):
                if parent in native.mimic_ids or not np.isfinite([scale, bias]).all():
                    raise ValueError(f"{uid}: unsupported mimic relation")
                mimic.append((offset + child, offset + parent, scale, bias))
            offset += native.dof
        self.followers = np.array([m[0] for m in mimic], dtype=int)
        self.parents = np.array([m[1] for m in mimic], dtype=int)
        self.factors = np.array([m[2] for m in mimic])
        self.biases = np.array([m[3] for m in mimic])
        self.columns = self._physical_columns(offsets)
        self.limits = _numpy(
            torch.cat([r.body_data.qpos_limits for r in self.robots.values()], dim=1)
        )
        if (
            not np.isfinite(self.limits).all()
            or (self.limits[..., 1] < self.limits[..., 0]).any()
        ):
            raise ValueError("Avoidance requires finite ordered joint bounds")

        count = self.model.ngeoms
        self.obstacles = []

        def add(name: str, shape: Any, ground: bool = False) -> int:
            idx = self.model.addGeometryObject(
                pin.GeometryObject(name, 0, 0, pin.SE3.Identity(), shape)
            )
            for i in range(count):
                if ground and self.model.geometryObjects[i].parentJoint == 0:
                    continue
                self.model.addCollisionPair(pin.CollisionPair(i, idx))
            return idx

        if self.ground:
            add("ground", coal.Halfspace(np.array([0.0, 0.0, 1.0]), 0.0), True)
        scales = []
        for k, (uid, body) in enumerate(self.bodies.items()):
            scales.append(body.get_body_scale())
            shapes = body.get_collision_shapes(env_id=0, allow_heterogeneous=True)
            if not shapes:
                raise ValueError(f"{uid}: missing physical collision shapes")
            for row in range(1, sim.num_envs):
                other = body.get_collision_shapes(env_id=row, allow_heterogeneous=True)
                if len(shapes) != len(other) or not all(
                    _same_shape(a, b) for a, b in zip(shapes, other, strict=True)
                ):
                    raise ValueError(
                        f"{uid}: different collision geometry across arenas"
                    )
            for j, shape in enumerate(shapes):
                pose = _numpy(shape.local_pose)
                if pose.shape != (4, 4) or not np.isfinite(pose).all():
                    raise ValueError(f"{uid}: invalid collision pose")
                idx = add(f"{uid}/{j}", _geometry(shape))
                self.obstacles.append(
                    (len(self.robots) + k, idx, pin.SE3(pose[:3, :3], pose[:3, 3]))
                )
        self.scales = torch.stack(scales) if scales else None
        self.data = self.model.createData()
        for request in self.data.collisionRequests:
            request.security_margin = clearance_m

    def _physical_columns(self, offsets: dict[str, int]) -> np.ndarray:
        robot = self.robot
        if self.robots.get(robot.uid) is robot:
            return offsets[robot.uid] + np.arange(robot.dof)
        # Packed planning views own explicit logical -> (robot, part) routes.
        # Never infer the owner from a joint name shared by two robots.
        session = getattr(robot, "session", None)
        if session is None or session.sim is not self.sim:
            raise ValueError("Unknown physical robot for avoidance")
        columns = np.full(robot.dof, -1, dtype=int)
        for logical, (uid, part) in session.profile.routes.items():
            native = self.robots[uid]
            if session.robots[uid] is not native:
                raise ValueError("Stale native robot binding")
            for dest, source in zip(
                robot.get_joint_ids(logical),
                native.get_joint_ids(part, remove_mimic=True),
                strict=True,
            ):
                if columns[dest] != -1:
                    raise ValueError("Overlapping logical joint routes")
                columns[dest] = offsets[uid] + source
        if (columns < 0).any() or len(set(columns)) != len(columns):
            raise ValueError("Incomplete or overlapping physical joint routes")
        return columns

    def _check_scene(self) -> None:
        sim = self.sim
        allowed = (
            set(self.robots)
            | set(self.bodies)
            | set(sim.get_light_uid_list())
            | set(sim.get_sensor_uid_list())
            | set(sim.get_visual_object_uid_list())
        )
        if self.ground:
            allowed.add("default_plane")
        if (
            set(sim.asset_uids) - allowed
            or sim.get_rigid_constraint_uid_list()
            or self.ground != ("default_plane" in sim.asset_uids)
            or any(sim.get_robot(k) is not v for k, v in self.robots.items())
            or any(sim.get_rigid_object(k) is not v for k, v in self.bodies.items())
        ):
            raise ParallelSafetyError(
                "Unsupported or changed physical scene for obstacle avoidance"
            )

    def snapshot(self, rows: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Gather selected physical poses and observations once per query."""
        self._check_scene()
        if self.scales is not None:
            ids = rows.tolist()
            if not torch.equal(
                torch.stack([b.get_body_scale(ids) for b in self.bodies.values()]),
                self.scales.index_select(1, rows),
            ):
                raise ParallelSafetyError("Obstacle scale changed during execution")
        poses = _numpy(
            torch.stack(
                [
                    obj.get_local_pose(True).index_select(0, rows)
                    for obj in (*self.robots.values(), *self.bodies.values())
                ],
                dim=1,
            )
        )
        q = _numpy(
            torch.cat(
                [r.get_qpos().index_select(0, rows) for r in self.robots.values()],
                dim=1,
            )
        )
        if not np.isfinite(poses).all() or not np.isfinite(q).all():
            raise ParallelSafetyError("Nonfinite physical scene")
        return poses, q

    def select(self, row: int, poses: np.ndarray) -> None:
        """Set the arena transforms for the next sequence of FK queries."""
        import pinocchio as pin

        self.bounds = self.limits[row]
        transforms = [pin.SE3(p[:3, :3], p[:3, 3]) for p in poses]
        self.roots = transforms[: len(self.chains)]
        for k, idx, local in self.obstacles:
            self.data.oMg[idx] = transforms[k] * local

    def expand(self, q: np.ndarray) -> None:
        """Resolve direct followers from commanded masters in place."""
        if self.followers.size:
            q[self.followers] = q[self.parents] * self.factors + self.biases

    def valid(self, q: np.ndarray) -> bool:
        """Test full physical positions, including self, other arms and obstacles."""
        import pinocchio as pin

        if not ((q >= self.bounds[:, 0]) & (q <= self.bounds[:, 1])).all():
            return False
        for base, chain in zip(self.roots, self.chains, strict=True):
            pin.updateGeometryPlacements(
                chain.model,
                chain.data,
                chain.shapes,
                chain.placements,
                q[chain.columns],
            )
            for i, pose in enumerate(chain.placements.oMg):
                self.data.oMg[chain.first + i] = base * pose
        return not pin.computeCollisions(self.model, self.data, True)
