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
from embodichain.lab.sim.motion._rrt_connect import _edge_clear
from embodichain.lab.sim.motion._budget import _planning_call
from embodichain.lab.task_program.runtime.parallel_executor import ParallelSafetyError

if TYPE_CHECKING:
    from embodichain.lab.sim.atomic_skills import TaskState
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


@dataclass(frozen=True, slots=True)
class _Payload:
    """A task-state relation and the physical frames it may join."""

    resource: str
    entity: str
    body: str
    robot: str
    link: str
    contacts: tuple[str, ...]
    supports: tuple[str, ...]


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
        self,
        sim: SimulationManager,
        robot: Robot,
        clearance_m: float,
        prediction_horizon_s: float,
        payloads: tuple[_Payload, ...],
    ) -> None:
        import coal
        import pinocchio as pin

        self.clearance = clearance_m
        self.grouped = False
        self.phases: dict[int, dict[_Payload, str]] = {}
        self.horizon = prediction_horizon_s
        self._observed: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._history: dict[int, tuple[int, np.ndarray, np.ndarray]] = {}
        self._held: dict[int, dict[str, _Payload]] = {}
        self.payloads = {(p.resource, p.entity): p for p in payloads}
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
        self._bindings = {}
        self._payload_pairs: list[tuple[int, str, str | None]] = []
        self._contacts: dict[_Payload, list[int]] = {}
        for spec in payloads:
            if spec.robot not in self.robots or spec.body not in self.bodies:
                raise ValueError(f"Unknown payload owner or body: {spec}")
            if any(
                name == spec.body
                or (
                    name not in self.bodies
                    and not (self.ground and name == "default_plane")
                )
                for name in spec.supports
            ):
                raise ValueError(f"Invalid payload support for {spec}")
            owner = list(self.robots).index(spec.robot)
            chain = self.chains[owner]
            link = chain.model.getFrameId(spec.link, pin.FrameType.BODY)
            if link >= chain.model.nframes or chain.model.frames[link].parentJoint == 0:
                raise ValueError(f"Unknown or fixed carrier link: {spec.link}")
            self._bindings[spec] = owner, link
            # An assembled robot can own several arms. A pad on a sibling
            # branch must never exempt that arm from collision checks.
            subtree = set(chain.model.subtrees[chain.model.frames[link].parentJoint])
            names = {
                chain.first + i: chain.model.frames[g.parentFrame].name
                for i, g in enumerate(chain.shapes.geometryObjects)
                if g.parentJoint in subtree
            }
            if set(spec.contacts) - set(names.values()):
                raise ValueError(f"Unknown contact geometry for {spec}")
            shapes = {
                idx
                for k, idx, _ in self.obstacles
                if list(self.bodies)[k - len(self.robots)] == spec.body
            }
            self._contacts[spec] = [
                j
                for j, pair in enumerate(self.model.collisionPairs)
                if pair.second in shapes and names.get(pair.first) in spec.contacts
            ]

        # Only a carried object needs obstacle/ground pairs. Include each
        # compound-body pair once, even when both objects are carried.
        if payloads:
            possible = {p.body for p in payloads}
            owners = {
                idx: list(self.bodies)[k - len(self.robots)]
                for k, idx, _ in self.obstacles
            }
            for a, uid in owners.items():
                for b in range(count, a):
                    other = owners.get(b)
                    if uid != other and (uid in possible or other in possible):
                        self._payload_pairs.append(
                            (len(self.model.collisionPairs), uid, other)
                        )
                        self.model.addCollisionPair(pin.CollisionPair(b, a))
        self.data = self.model.createData()
        if self.ground:
            self.data.oMg[count] = pin.SE3.Identity()
        for request in self.data.collisionRequests:
            request.security_margin = clearance_m

    def observe_holds(self, task: TaskState, rows: torch.Tensor) -> None:
        """Resolve exclusive symbolic holds by physical arena, including releases."""
        if not self.grouped:
            self.phases.clear()
        ids = rows.tolist()
        held: dict[int, dict[str, _Payload]] = {row: {} for row in ids}
        for resource, state in task.held_objects.items():
            key = (resource, state.semantics.entity_id)
            spec = self.payloads.get(key)
            for i in task.held_object_mask(resource).nonzero(as_tuple=True)[0].tolist():
                row = ids[i]
                if spec is None or spec.body in held[row]:
                    raise ParallelSafetyError(
                        f"Missing or ambiguous avoidance payload {key} in environment {row}"
                    )
                held[row][spec.body] = spec
        if any(
            bool(value.env_mask.any())
            for value in task.coordinated_held_objects.values()
        ):
            raise ParallelSafetyError("A payload requires a single rigid carrier")
        self._held.update(held)

    def grasp_phase(
        self,
        resource: str,
        entity: str | None,
        phase: str,
        rows: torch.Tensor,
        joint_ids: tuple[int, ...] | None = None,
    ) -> None:
        """Scope permitted contact and pending changes to the acting rows.

        Parallel lanes observe independent task states. Retain their phase
        overrides through the merged physical command, including lift before
        the pickup effect commits and release before placement commits.
        """
        for row in rows.tolist():
            if entity is not None:
                spec = self.payloads.get((resource, entity))
            else:
                spec = next(
                    (p for p in self._held[row].values() if p.resource == resource),
                    None,
                )
            if spec is None:
                raise ParallelSafetyError(
                    f"Unbound payload for {resource} in environment {row}"
                )
            if joint_ids is not None:
                owner, link = self._bindings[spec]
                chain = self.chains[owner]
                joint = chain.model.frames[link].parentJoint
                support = {
                    chain.columns[j - 1] for j in chain.model.supports[joint] if j
                }
                if not support.intersection(self.columns[list(joint_ids)]):
                    raise ParallelSafetyError(
                        f"Motion endpoint does not drive {spec.link}"
                    )
            phases = self.phases.setdefault(row, {})
            if any(p != spec and p.body == spec.body for p in phases):
                raise ParallelSafetyError(f"Multiple carriers for {spec.body}")
            phases[spec] = phase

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
        velocities = np.zeros((len(poses), len(self.bodies), 6))
        if self.horizon and self.bodies:
            dynamic = [
                (i, b)
                for i, b in enumerate(self.bodies.values())
                if b.body_type == "dynamic"
            ]
            if dynamic:
                velocities[:, [i for i, _ in dynamic]] = _numpy(
                    torch.stack(
                        [b.body_state.index_select(0, rows)[:, 7:] for _, b in dynamic],
                        dim=1,
                    )
                )
            for i, row in enumerate(rows.tolist()):
                self._estimate_kinematic(
                    row, poses[i, len(self.robots) :], velocities[i]
                )
        if not np.isfinite(velocities).all():
            raise ParallelSafetyError("Nonfinite obstacle velocity")
        for i, row in enumerate(rows.tolist()):
            self._observed[row] = q[i], velocities[i]
        return poses, q

    def _estimate_kinematic(
        self, row: int, poses: np.ndarray, velocity: np.ndarray
    ) -> None:
        """Infer scripted motion only after two consistent pose increments.

        Repeated planning, monitoring and encoding reads of one physics
        sample must not erase the estimate or turn a teleport into a sweep.
        """
        import pinocchio as pin

        step = self.sim.physics_step_index
        prev = self._history.get(row)
        delta = np.zeros_like(velocity)
        if prev is not None and step == prev[0] and np.array_equal(poses, prev[1]):
            for j, body in enumerate(self.bodies.values()):
                if body.body_type == "kinematic":
                    velocity[j] = self._observed[row][1][j]
            return
        if prev is not None and step > prev[0]:
            dt = (step - prev[0]) * self.sim.sim_config.physics_dt
            for j, body in enumerate(self.bodies.values()):
                if body.body_type != "kinematic":
                    continue
                p, old = poses[j], prev[1][j]
                delta[j, :3] = (p[:3, 3] - old[:3, 3]) / dt
                delta[j, 3:] = pin.log3(p[:3, :3] @ old[:3, :3].T) / dt
                if np.allclose(delta[j], prev[2][j], atol=1e-4, rtol=0.1):
                    velocity[j] = delta[j]
        self._history[row] = step, poses.copy(), delta

    def select(self, row: int, poses: np.ndarray) -> None:
        """Set the arena transforms for the next sequence of FK queries."""
        import pinocchio as pin

        self.bounds = self.limits[row]
        transforms = [pin.SE3(p[:3, :3], p[:3, 3]) for p in poses]
        self.roots = transforms[: len(self.chains)]
        q, velocities = self._observed[row]
        held = self._held.get(row, {}).copy()
        phases = self.phases.get(row, {})
        stationary = set()
        for spec, phase in phases.items():
            if phase in {"lift", "place"}:
                held[spec.body] = spec
            if phase in {"release", "retract"}:
                held.pop(spec.body, None)
            if phase in {"close", "release"}:
                stationary.add(spec.body)
        self.moving = []
        self.carried = []
        self.sweep_rate = 0.0
        offsets = {}
        if held:
            self._place_robots(q)
        for pairs in self._contacts.values():
            for pair in pairs:
                self.data.activateCollisionPair(pair)
        for spec in phases:
            for pair in self._contacts[spec]:
                self.data.deactivateCollisionPair(pair)
        for spec in held.values():
            for pair in self._contacts[spec]:
                self.data.deactivateCollisionPair(pair)
            owner, frame = self._bindings[spec]
            chain = self.chains[owner]
            pin.updateFramePlacement(chain.model, chain.data, frame)
            offsets[spec.body] = (
                owner,
                frame,
                (self.roots[owner] * chain.data.oMf[frame]).inverse(),
            )
        for pair, a, b in self._payload_pairs:
            if a in held or b in held:
                self.data.activateCollisionPair(pair)
                # Permit only shallow settling against declared supports while
                # lifting off or lowering onto them. Still reject penetration.
                contact = any(
                    spec is not None
                    and phases.get(spec) in {"lift", "place"}
                    and other in spec.supports
                    for spec, other in (
                        (held.get(a), b or "default_plane"),
                        (held.get(b), a),
                    )
                )
                self.data.collisionRequests[pair].security_margin = (
                    -0.002 if contact else self.clearance
                )
            else:
                self.data.deactivateCollisionPair(pair)
        names = list(self.bodies)
        for k, idx, local in self.obstacles:
            self.data.oMg[idx] = transforms[k] * local
            j = k - len(self.robots)
            name = names[j]
            if name in offsets:
                owner, frame, inv = offsets[name]
                self.carried.append((idx, owner, frame, inv * self.data.oMg[idx]))
            elif np.any(velocities[j]) and name not in stationary:
                v, w = velocities[j, :3], velocities[j, 3:]
                self.moving.append((idx, transforms[k], local, v, w))
                self.sweep_rate = max(
                    self.sweep_rate, np.linalg.norm(v) / 0.01, np.linalg.norm(w) / 0.025
                )

    def expand(self, q: np.ndarray) -> None:
        """Resolve direct followers from commanded masters in place."""
        if self.followers.size:
            q[self.followers] = q[self.parents] * self.factors + self.biases

    def _place_robots(self, q: np.ndarray) -> None:
        import pinocchio as pin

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

    def valid(self, q: np.ndarray, time_s: float = 0.0) -> bool:
        """Evaluate FK, measured attachments and finite-horizon constant twists."""
        import pinocchio as pin

        if not ((q >= self.bounds[:, 0]) & (q <= self.bounds[:, 1])).all():
            return False
        self._place_robots(q)
        for idx, owner, frame, relative in self.carried:
            chain = self.chains[owner]
            pin.updateFramePlacement(chain.model, chain.data, frame)
            self.data.oMg[idx] = self.roots[owner] * chain.data.oMf[frame] * relative
        t = min(time_s, self.horizon)
        for idx, pose, local, v, w in self.moving:
            predicted = pin.SE3(
                pin.exp3(t * w) @ pose.rotation, pose.translation + t * v
            )
            self.data.oMg[idx] = predicted * local
        return not pin.computeCollisions(self.model, self.data, True)

    def edge(
        self, a: np.ndarray, b: np.ndarray, resolution: float, start_s: float, dt: float
    ) -> bool:
        """Subdivide in both time and joint coordinates, even for a hold."""
        if not self.moving:
            return _edge_clear(a, b, self.valid, resolution)
        return self._timed_edge(a, b, resolution, start_s, dt)

    @_planning_call("check")
    def _timed_edge(
        self, a: np.ndarray, b: np.ndarray, resolution: float, start_s: float, dt: float
    ) -> bool:
        delta = b - a
        travel = max(
            np.abs(delta).max() / resolution,
            dt * self.sweep_rate if start_s < self.horizon else 0.0,
        )
        if not np.isfinite(travel) or travel > 4096:
            return False
        intervals = max(1, int(np.ceil(travel)))
        return all(
            self.valid(a + delta * (i / intervals), start_s + dt * (i / intervals))
            for i in range(intervals + 1)
        )
