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

"""Sampled physical checks for independently calibrated robot workcells."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch

from embodichain.lab.sim.atomic_skills import (
    JointPositionPayload,
    JointPositionTarget,
    RuntimeCommandFrame,
)
from embodichain.lab.sim.cfg.source import _asset_file_path
from embodichain.lab.task_program.runtime.parallel_executor import ParallelSafetyError
from ._calibrated import _PlanningRobot

__all__: list[str] = []

if TYPE_CHECKING:
    from embodichain.lab.sim.atomic_skills import AtomicSkillEngine
    from embodichain.lab.sim.objects import Robot
    from embodichain.lab.sim.sim_manager import SimulationManager
    from embodichain.lab.task_program.semantics import SceneRegistry


@dataclass(frozen=True, slots=True)
class _EmptyArenaSafetyFactory:
    """Opt-in gate for fixed, fully controlled scalar URDF chains only."""

    validator_id: ClassVar[str] = "builtin.simulation.calibrated_empty_arena"
    revision: ClassVar[str] = "1"
    supported_transport_ids: ClassVar[frozenset[str]] = frozenset(
        {JointPositionTarget.TRANSPORT_ID}
    )

    def create(
        self,
        *,
        simulation: SimulationManager,
        robot: object,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> _CalibratedSafety:
        """Build a new collision model for this bridge's native robots."""
        if not isinstance(robot, _PlanningRobot) or engine.robot is not robot:
            raise ValueError(
                "calibrated_empty_arena requires the calibrated planning robot"
            )
        robot.validate_ownership(simulation)
        return _CalibratedSafety(robot)


@dataclass(frozen=True, slots=True)
class _WorkcellSafetyFactory(_EmptyArenaSafetyFactory):
    """Opt into obstacle checks on serial and parallel commands."""

    validator_id: ClassVar[str] = "builtin.simulation.calibrated_workcell"
    pad_contacts: tuple[tuple[str, str], ...] = ()

    def create(
        self,
        *,
        simulation: SimulationManager,
        robot: object,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> _CalibratedSafety:
        if not isinstance(robot, _PlanningRobot) or engine.robot is not robot:
            raise ValueError(
                "calibrated_workcell requires the calibrated planning robot"
            )
        robot.validate_ownership(simulation)
        return _CalibratedSafety(robot, pad_contacts=self.pad_contacts)


@dataclass(frozen=True, slots=True)
class _CollisionChain:
    """Map one robot's physical observations and packed commands to URDF order."""

    native: Robot
    model: Any
    data: Any
    shapes: Any
    poses: Any
    observation_ids: np.ndarray
    command_ids: np.ndarray
    multipliers: np.ndarray
    offsets: np.ndarray
    geometry_start: int


class _CalibratedSafety:
    """Check self and cross-robot collisions along each merged physical tick.

    Build geometry and column mappings once. Pinocchio evaluates collision
    pairs in C++ using the individual native roots in each selected arena.
    This sampled check does not certify continuous motion or real hardware.
    """

    def __init__(
        self,
        robot: _PlanningRobot,
        *,
        pad_contacts: tuple[tuple[str, str], ...] | None = None,
    ) -> None:
        import pinocchio as pin

        self._robot = robot
        self._workcell = None
        links = []
        self._geometry = pin.GeometryModel()
        self._chains: list[_CollisionChain] = []
        observation_start = robot.dof
        for uid, native in robot.session.robots.items():
            if not np.allclose(native.cfg.body_scale, (1.0, 1.0, 1.0)):
                raise ValueError(f"{uid}: calibrated safety requires unit body scale")
            path = _asset_file_path(native.cfg)
            if (
                not native.cfg.root_props.fixed_base
                or not path
                or Path(path).suffix.lower() != ".urdf"
            ):
                raise ValueError(f"{uid}: parallel safety requires a fixed-base URDF")
            model = pin.buildModelFromUrdf(str(path))
            shapes = pin.buildGeomFromUrdf(
                model,
                str(path),
                pin.GeometryType.COLLISION,
                package_dirs=[str(Path(path).parent)],
            )
            columns = {
                native.joint_names[j]: col
                for name, (owner, part) in robot.session.binding.routes.items()
                if owner == uid
                for j, col in zip(
                    native.get_joint_ids(part, remove_mimic=True),
                    robot.session.parts[name],
                    strict=True,
                )
            }
            names = list(model.names)[1:]
            # Expand each native mimic target from its command parent for FK.
            mimic = {}
            for child, parent, scale, bias in zip(
                native.mimic_ids,
                native.mimic_parents,
                native.mimic_multipliers,
                native.mimic_offsets,
                strict=True,
            ):
                master = native.joint_names[parent]
                if master not in columns or not np.isfinite([scale, bias]).all():
                    raise ValueError(f"{uid}: unsupported mimic relation")
                mimic[native.joint_names[child]] = (columns[master], scale, bias)
            covered = {shape.parentJoint for shape in shapes.geometryObjects}
            if (
                not set(range(1, model.njoints)).issubset(covered)
                or not names
                or set(names) != (set(columns) | set(mimic))
                or set(names) != set(native.joint_names)
                or any(j.nq != 1 or j.nv != 1 for j in list(model.joints)[1:])
            ):
                raise ValueError(
                    f"{uid}: parallel checks require collision geometry and all scalar URDF joints"
                )
            offset = self._geometry.ngeoms
            for shape in shapes.geometryObjects:
                links.append(
                    (uid, model.frames[shape.parentFrame].name, shape.parentJoint)
                )
                shape.name = f"{uid}/{shape.name}"
                index = self._geometry.addGeometryObject(shape)
                for other in range(index):
                    if other >= offset:
                        # As in SampledRobotCollisionChecker, exclude only one
                        # rigid body and directly connected links within a robot.
                        first = shape.parentJoint
                        second = shapes.geometryObjects[other - offset].parentJoint
                        if (
                            first == second
                            or model.parents[first] == second
                            or model.parents[second] == first
                        ):
                            continue
                    self._geometry.addCollisionPair(pin.CollisionPair(other, index))
            self._chains.append(
                _CollisionChain(
                    native,
                    model,
                    model.createData(),
                    shapes,
                    shapes.createData(),
                    observation_start
                    + np.array([native.joint_names.index(n) for n in names]),
                    np.array(
                        [mimic[n][0] if n in mimic else columns[n] for n in names]
                    ),
                    np.array([mimic[n][1] if n in mimic else 1.0 for n in names]),
                    np.array([mimic[n][2] if n in mimic else 0.0 for n in names]),
                    offset,
                )
            )
            observation_start += len(native.joint_names)
        self._observed_ids = np.concatenate(
            [chain.observation_ids for chain in self._chains]
        )
        self._command_ids = np.concatenate(
            [chain.command_ids for chain in self._chains]
        )
        self._multipliers = np.concatenate(
            [chain.multipliers for chain in self._chains]
        )
        self._offsets = np.concatenate([chain.offsets for chain in self._chains])
        if pad_contacts is not None:
            from ._workcell import _WorkcellBodies

            self._workcell = _WorkcellBodies(robot, self._geometry, links, pad_contacts)
        self._require_scene()
        self._data = self._geometry.createData()

    def _require_scene(self) -> None:
        sim = self._robot.session.sim
        allowed = set(self._robot.session.robots)
        allowed.update(sim.get_light_uid_list())
        allowed.update(sim.get_sensor_uid_list())
        allowed.update(sim.get_visual_object_uid_list())
        if self._workcell is not None:
            allowed.update(self._workcell.names)
        if set(sim.asset_uids) - allowed or sim.get_rigid_constraint_uid_list():
            raise ParallelSafetyError(
                "Unsupported workcell assets or constraints"
                if self._workcell is not None
                else "calibrated_empty_arena accepts only the declared robots without a ground plane or obstacles"
            )

    def validate(
        self,
        *,
        branch_frames: Mapping[str, RuntimeCommandFrame],
        merged_frame: RuntimeCommandFrame,
    ) -> None:
        """Validate the actual joint targets, including idle drive holds."""
        rows = merged_frame.env_ids
        if not branch_frames or any(
            not torch.equal(f.env_ids, rows) for f in branch_frames.values()
        ):
            raise ParallelSafetyError(
                "Parallel arms must use the same environment rows"
            )
        # Retired rows are not dispatched by the coordinator.
        active = merged_frame.active_mask.nonzero(as_tuple=True)[0]
        if active.numel() == 0:
            return
        rows = rows.index_select(0, active)
        target = self._robot.get_qpos(target=True).index_select(0, rows)
        written = set()
        for cmd in merged_frame.commands:
            if (
                type(cmd.target) is not JointPositionTarget
                or type(cmd.payload) is not JointPositionPayload
            ):
                raise ParallelSafetyError(
                    "Parallel arms require joint position commands"
                )
            ids = cmd.target.joint_ids
            if written.intersection(ids) or min(ids) < 0 or max(ids) >= self._robot.dof:
                raise ParallelSafetyError("Overlapping or unknown parallel joints")
            target[:, ids] = cmd.payload.positions.index_select(0, active).to(target)
            written.update(ids)
        self.validate_target(rows, target)

    def validate_target(self, rows: torch.Tensor, target: torch.Tensor) -> None:
        """Check one complete physical command before encoder conversion."""
        import pinocchio as pin

        self._require_scene()
        row_ids = rows.tolist()
        if not row_ids or target.shape != (len(row_ids), self._robot.dof):
            raise ParallelSafetyError(
                "Expected one physical position per active joint and selected row"
            )
        actual = torch.cat(
            [c.native.get_qpos().index_select(0, rows) for c in self._chains], dim=1
        )
        # Fetch live bounds with the same row selection as the measured positions,
        # including passive followers. Transfer all three in one batch.
        native_limits = torch.cat(
            [
                c.native.body_data.qpos_limits.index_select(0, rows)
                for c in self._chains
            ],
            dim=1,
        )
        batch = (
            torch.cat((target, actual, native_limits.flatten(1)), dim=1)
            .detach()
            .cpu()
            .double()
            .numpy()
        )
        width = self._robot.dof + actual.shape[1]
        states = batch[:, :width]
        limits = batch[:, width:].reshape(len(row_ids), -1, 2)[
            :, self._observed_ids - self._robot.dof
        ]
        endpoints = np.stack(
            (
                states[:, self._observed_ids],
                states[:, self._command_ids] * self._multipliers + self._offsets,
            )
        )
        if not np.isfinite(endpoints).all():
            raise ParallelSafetyError("Invalid native joint state")
        if not ((endpoints >= limits[..., 0]) & (endpoints <= limits[..., 1])).all():
            raise ParallelSafetyError("Positions outside physical joint limits")
        count = max(
            2, 1 + math.ceil(float(np.abs(endpoints[1] - endpoints[0]).max()) / 0.025)
        )
        if count > 256:
            raise ParallelSafetyError(
                "Segment requires more than 256 collision samples"
            )
        world = (
            self._workcell.snapshot(rows, row_ids)
            if self._workcell is not None
            else None
        )
        roots = (
            torch.stack(
                [
                    chain.native.get_local_pose(True).index_select(0, rows)
                    for chain in self._chains
                ]
            )
            .detach()
            .cpu()
            .double()
            .numpy()
        )
        if not np.isfinite(roots).all():
            raise ParallelSafetyError("Invalid robot base transform")
        for row, env_id in enumerate(row_ids):
            if world is not None:
                self._workcell.place(self._data, world[:, row])
            bases = [pin.SE3(root[:3, :3], root[:3, 3]) for root in roots[:, row]]
            for sample, q in enumerate(np.linspace(*endpoints[:, row], num=count)):
                cursor = 0
                for base, chain in zip(bases, self._chains, strict=True):
                    pin.updateGeometryPlacements(
                        chain.model,
                        chain.data,
                        chain.shapes,
                        chain.poses,
                        q[cursor : cursor + chain.model.nq],
                    )
                    cursor += chain.model.nq
                    for i, pose in enumerate(chain.poses.oMg):
                        self._data.oMg[chain.geometry_start + i] = base * pose
                if pin.computeCollisions(self._geometry, self._data, True):
                    pair = next(
                        pair
                        for pair, result in zip(
                            self._geometry.collisionPairs,
                            self._data.collisionResults,
                            strict=True,
                        )
                        if result.isCollision()
                    )
                    a, b = (
                        self._geometry.geometryObjects[i].name
                        for i in (pair.first, pair.second)
                    )
                    raise ParallelSafetyError(
                        f"Collision in env {env_id}, sample {sample}: {a} and {b}"
                    )
