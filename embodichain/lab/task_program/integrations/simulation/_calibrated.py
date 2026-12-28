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

"""Physical joint and kinematic views for independently mounted Task Program arms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch

from embodichain.lab.gym.envs.types import ControllerAction
from embodichain.lab.sim.motion.planners._joint_limits import _joint_velocity_limits

__all__: list[str] = []

if TYPE_CHECKING:
    from embodichain.lab.calibration import CalibrationSession
    from embodichain.lab.sim.objects import Robot
    from embodichain.lab.sim.motion.solvers import BaseSolver
    from embodichain.lab.sim.types import EnvAction
    from ._calibrated_safety import _CalibratedSafety


class _PlanningRobot:
    """Read-only physical view. Planning columns match the packed Gym layout.

    Each control part is a logical arm or end-effector ID. Its native solver owns the transform
    between the arena and that arm's actual base, including selected-row FK/IK.
    No synthetic root is added to the simulator.
    """

    uid = "calibrated"

    def __init__(self, session: CalibrationSession) -> None:
        self.session = session
        self.device = session.profile.device
        self.num_instances = session.sim.num_envs
        self.joint_names = tuple(session.joint_names)
        self.dof = len(self.joint_names)
        self.active_joint_ids = list(range(self.dof))
        self.control_parts = {
            key: [self.joint_names[j] for j in ids]
            for key, ids in session.parts.items()
        }
        self._routes = {
            key: (session.robots[uid], part)
            for key, (uid, part) in session.binding.routes.items()
        }

    def validate_ownership(self, simulation: object) -> None:
        """Reject handles from another world or a replaced native instance."""
        if simulation is not self.session.sim or any(
            self.session.sim.get_robot(uid) is not robot
            for uid, robot in self.session.robots.items()
        ):
            raise ValueError(
                "Calibration must own the exact native robots in this simulation"
            )

    def _route(self, name: str | None) -> tuple[Robot, str]:
        if name not in self._routes:
            raise ValueError(
                f"Expected explicit calibrated control part in {list(self._routes)}, got {name!r}"
            )
        return self._routes[name]

    def get_joint_ids(
        self, name: str | None = None, remove_mimic: bool = False
    ) -> list[int]:
        """Packed control parts already exclude mimic followers."""
        return list(self.active_joint_ids if name is None else self.session.parts[name])

    def _read(self, method: str, name: str | None, **kwargs: Any) -> torch.Tensor:
        if name is not None:
            robot, _ = self._route(name)
            return self.session.select_part(name, getattr(robot, method)(**kwargs))
        return self.session.pack(
            {
                uid: getattr(robot, method)(**kwargs)
                for uid, robot in self.session.robots.items()
            }
        )

    def get_qpos(self, name: str | None = None, target: bool = False) -> torch.Tensor:
        """Read physical positions or drive targets in planning order."""
        return self._read("get_qpos", name, target=target)

    def get_qvel(self, name: str | None = None, target: bool = False) -> torch.Tensor:
        """Read physical velocities."""
        return self._read("get_qvel", name, target=target)

    def get_qf(self, name: str | None = None) -> torch.Tensor:
        """Read physical joint efforts."""
        return self._read("get_qf", name)

    def _limits(
        self,
        values: torch.Tensor,
        name: str | None,
        env_ids: Sequence[int] | torch.Tensor | None,
        joint_ids: Sequence[int] | torch.Tensor | None,
    ) -> torch.Tensor:
        if name is not None:
            if joint_ids is not None:
                raise ValueError("Select either a control part or joint IDs")
            joint_ids = self.get_joint_ids(name)
        if env_ids is not None:
            values = values[
                torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            ]
        if joint_ids is not None:
            return values[:, joint_ids]
        return values.clone()

    def get_qpos_limits(
        self,
        name: str | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        *,
        joint_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Select the robot's physical joint bounds."""
        return self._limits(self.session.limits, name, env_ids, joint_ids)

    def get_qvel_limits(
        self,
        name: str | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        *,
        joint_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Resolve native velocity caps before dropping passive columns."""
        limits = self.session.pack(
            {
                uid: _joint_velocity_limits(
                    robot, device=self.device, dtype=robot.body_data.qpos_limits.dtype
                )
                for uid, robot in self.session.robots.items()
            }
        )
        return self._limits(limits, name, env_ids, joint_ids)

    def get_solver(self, name: str | None = None) -> BaseSolver | None:
        """Resolve the native solver for a logical endpoint."""
        robot, part = self._route(name)
        return robot.get_solver(part)

    def compute_fk(
        self,
        qpos: torch.Tensor,
        name: str | None = None,
        *,
        env_ids: Sequence[int] | None = None,
        to_matrix: bool = False,
    ) -> torch.Tensor:
        """Resolve compact physical joint values into arena poses."""
        robot, part = self._route(name)
        return robot.compute_fk(qpos, name=part, env_ids=env_ids, to_matrix=to_matrix)

    def compute_batch_fk(
        self,
        qpos: torch.Tensor,
        name: str,
        env_ids: Sequence[int] | None = None,
        to_matrix: bool = False,
    ) -> torch.Tensor:
        """Resolve a physical path per selected arena."""
        robot, part = self._route(name)
        return robot.compute_batch_fk(
            qpos, name=part, env_ids=env_ids, to_matrix=to_matrix
        )

    def compute_ik(
        self,
        pose: torch.Tensor,
        joint_seed: torch.Tensor | None = None,
        name: str | None = None,
        env_ids: Sequence[int] | None = None,
        return_all_solutions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Solve arena targets with the selected arm's physical seed."""
        robot, part = self._route(name)
        return robot.compute_ik(
            pose,
            joint_seed,
            name=part,
            env_ids=env_ids,
            return_all_solutions=return_all_solutions,
        )

    def compute_batch_ik(
        self,
        pose: torch.Tensor,
        joint_seed: torch.Tensor | None,
        name: str,
        env_ids: Sequence[int] | None = None,
        *,
        continuous: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Solve arena paths while preserving the native IK branch policy."""
        robot, part = self._route(name)
        return robot.compute_batch_ik(
            pose, joint_seed, name=part, env_ids=env_ids, continuous=continuous
        )


class _CalibratedCommands:
    """Pin the bridge's physical rows and calibration for its entire lifetime."""

    def __init__(self, robot: _PlanningRobot, env_ids: torch.Tensor) -> None:
        self.robot = robot
        self.safety: _CalibratedSafety | None = None
        self.rows = tuple(env_ids.tolist())
        self.env_ids = env_ids.clone()
        self._all_rows = self.rows == tuple(range(robot.num_instances))
        self.ids = tuple(robot.session.sample_id(row) for row in self.rows)
        self._revisions = tuple(robot.session.revision(row) for row in self.rows)

    def check_rows(self, env_ids: torch.Tensor) -> None:
        """Do not subtract the biases of another permutation of the same batch."""
        self.check()
        if not torch.equal(self.env_ids, env_ids):
            raise ValueError(
                "Calibrated frame must preserve the selected environment row order"
            )

    def check(self) -> None:
        """Stop an old plan after a selected row is recalibrated."""
        self.robot.validate_ownership(self.robot.session.sim)
        if any(
            self.robot.session.revision(row) != revision
            for row, revision in zip(self.rows, self._revisions, strict=True)
        ):
            raise RuntimeError(
                "Stale Task Program calibration, recreate the bridge after reset"
            )

    def check_hold(self, value: EnvAction) -> None:
        """Recheck a previously encoded hold against live obstacles."""
        self.check()
        if self.safety is not None:
            if not isinstance(value, torch.Tensor):
                raise ValueError("Expected a calibrated position hold")
            physical = self.robot.session._physical_target(
                value, None if self._all_rows else self.env_ids
            )
            self.safety.validate_target(self.env_ids, physical)

    def __call__(
        self, value: EnvAction, metadata: Mapping[str, Any]
    ) -> ControllerAction:
        self.check()
        if not isinstance(value, torch.Tensor) or value.ndim != 2:
            raise ValueError(
                "Calibrated Task Programs require absolute joint positions"
            )
        if self.safety is not None:
            self.safety.validate_target(self.env_ids, value)
        encoded = self.robot.session.to_encoder(
            value, env_ids=None if self._all_rows else self.env_ids
        )
        return ControllerAction(encoded, metadata=metadata, calibration_ids=self.ids)
