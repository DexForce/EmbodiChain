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

"""Physical obstacle snapshots for calibrated fixed-base workcells."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from embodichain.lab.task_program.runtime.parallel_executor import ParallelSafetyError

if TYPE_CHECKING:
    from ._calibrated import _PlanningRobot

__all__: list[str] = []


def _array(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().double().numpy()


def _shape(shape: Any) -> tuple[str, tuple[float, ...], np.ndarray]:
    kind = shape.shape_type.name
    if kind == "BOX" and shape.half_extents is not None:
        args = tuple(2 * _array(shape.half_extents))
    elif kind == "SPHERE" and shape.radius is not None:
        args = (shape.radius,)
    elif (
        kind == "CAPSULE" and shape.radius is not None and shape.half_height is not None
    ):
        args = (shape.radius, 2 * shape.half_height)
    else:
        raise ParallelSafetyError(f"Unsupported workcell collision shape {kind}")
    local = _array(shape.local_pose)
    if (
        not np.isfinite(args).all()
        or min(args) <= 0
        or local.shape != (4, 4)
        or not np.isfinite(local).all()
    ):
        raise ParallelSafetyError("Invalid physical obstacle dimensions or pose")
    return kind, args, local


def _allowed_pads(
    robot: _PlanningRobot, contacts: tuple[tuple[str, str], ...]
) -> set[tuple[str, str, str]]:
    """Only a bound hand's declared pads can touch a named dynamic object."""
    result = set()
    session = robot.session
    for name, uid in contacts:
        if name not in session.binding.end_effectors:
            raise ValueError(f"Unknown calibrated end effector {name}")
        owner, part = session.binding.routes[name]
        binding = (
            getattr(session.robots[owner].cfg, "gripper_bindings", None) or {}
        ).get(name)
        if not binding or binding["declaration"]["control_part"] != part:
            raise ValueError(f"{name}: pad contact requires a matching gripper binding")
        body = session.sim.get_rigid_object(uid)
        if body is None or body.is_non_dynamic:
            raise ValueError(
                f"{uid}: only dynamic grasp objects can allow pad contacts"
            )
        pads = binding["defaults"].get("pad_links")
        if not pads:
            raise ValueError(f"{name}: gripper has no declared contact pads")
        result.update((owner, binding["link_names"][pad], uid) for pad in pads)
    return result


class _WorkcellBodies:
    """Cache homogeneous collision shapes for one bridge and refresh poses per command."""

    def __init__(
        self,
        robot: _PlanningRobot,
        geometry: Any,
        links: list[tuple[str, str, int]],
        contacts: tuple[tuple[str, str], ...],
    ) -> None:
        import coal
        import pinocchio as pin

        self.sim = robot.session.sim
        self.ground = "default_plane" in self.sim.asset_uids
        self.bodies = {
            uid: self.sim.get_rigid_object(uid)
            for uid in self.sim.get_rigid_object_uid_list()
        }
        self.names = set(self.bodies)
        if self.ground:
            self.names.add("default_plane")
        allowed = _allowed_pads(robot, contacts)
        matched = set()
        self._indices = []
        scales = []
        self._plane = None

        def add(uid: str, shape: Any, label: str) -> int:
            index = geometry.addGeometryObject(
                pin.GeometryObject(label, 0, 0, pin.SE3.Identity(), shape)
            )
            for i, (owner, link, joint) in enumerate(links):
                if uid == "default_plane" and joint == 0:
                    # The fixed mounting surface may coincide with the ground.
                    continue
                if (owner, link, uid) in allowed:
                    matched.add((owner, link, uid))
                    continue
                geometry.addCollisionPair(pin.CollisionPair(i, index))
            return index

        if self.ground:
            self._plane = add(
                "default_plane",
                coal.Halfspace(np.array([0.0, 0.0, 1.0]), 0.0),
                "ground",
            )
        types = {"BOX": coal.Box, "SPHERE": coal.Sphere, "CAPSULE": coal.Capsule}
        for row, (uid, body) in enumerate(self.bodies.items()):
            scales.append(body.get_body_scale())
            shapes = [
                _shape(s)
                for s in body.get_collision_shapes(env_id=0, allow_heterogeneous=True)
            ]
            if not shapes:
                raise ParallelSafetyError(f"{uid}: missing collision geometry")
            for env_id in range(1, self.sim.num_envs):
                other = [
                    _shape(s)
                    for s in body.get_collision_shapes(
                        env_id=env_id, allow_heterogeneous=True
                    )
                ]
                if len(other) != len(shapes) or any(
                    a[:2] != b[:2] or not np.array_equal(a[2], b[2])
                    for a, b in zip(shapes, other, strict=True)
                ):
                    raise ParallelSafetyError(
                        f"{uid}: workcell geometry must match across rows"
                    )
            for i, (kind, args, local) in enumerate(shapes):
                index = add(uid, types[kind](*args), f"{uid}/shape{i}")
                self._indices.append((row, index, pin.SE3(local[:3, :3], local[:3, 3])))
        self._scales = torch.stack(scales) if scales else None
        if allowed - matched:
            raise ParallelSafetyError("Pad contact references a missing collision link")

    def snapshot(self, rows: torch.Tensor, row_ids: list[int]) -> np.ndarray:
        """Gather only participating poses and reject changed geometry."""
        if (
            self.ground != ("default_plane" in self.sim.asset_uids)
            or set(self.sim.get_rigid_object_uid_list()) != self.bodies.keys()
        ):
            raise ParallelSafetyError("Workcell obstacles changed during execution")
        poses = []
        scales = []
        for uid, body in self.bodies.items():
            if self.sim.get_rigid_object(uid) is not body:
                raise ParallelSafetyError(f"{uid}: obstacle replaced during execution")
            scales.append(body.get_body_scale(row_ids))
            poses.append(body.get_local_pose(True).index_select(0, rows))
        if not poses:
            return np.empty((0, len(rows), 4, 4))
        if not torch.equal(torch.stack(scales), self._scales.index_select(1, rows)):
            raise ParallelSafetyError(
                "Workcell obstacle geometry changed during execution"
            )
        result = _array(torch.stack(poses))
        if not np.isfinite(result).all():
            raise ParallelSafetyError("Invalid workcell obstacle pose")
        return result

    def place(self, data: Any, poses: np.ndarray) -> None:
        """Install one row of arena-space physical shape transforms."""
        import pinocchio as pin

        if self._plane is not None:
            data.oMg[self._plane] = pin.SE3.Identity()
        for row, index, local in self._indices:
            t = poses[row]
            data.oMg[index] = pin.SE3(t[:3, :3], t[:3, 3]) * local
