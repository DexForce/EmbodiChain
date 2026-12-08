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

"""Shared arm kinematics and source-limit defaults for X-Humanoid robots."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Self, cast
from xml.etree import ElementTree as ET

import torch

from embodichain.data import get_data_path
from embodichain.lab.sim.cfg import (
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    RigidBodyPhysicsCfg,
    RobotCfg,
)
from embodichain.lab.sim.motion.solvers import PytorchSolverCfg
from embodichain.lab.sim.utility.cfg_utils import merge_robot_cfg
from embodichain.lab.sim.utility.solver_utils import create_pk_serial_chain

from .._joint_drives import _prepare_joint_drive_overrides

if TYPE_CHECKING:
    from pytorch_kinematics import SerialChain

__all__ = []

_ARM_JOINTS = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow_pitch",
    "elbow_yaw",
    "wrist_pitch",
    "wrist_roll",
)


class _XHumanoidCfg(RobotCfg):
    _model_uid: ClassVar[str]
    _asset_urdf: ClassVar[str]
    _body_parts: ClassVar[dict[str, tuple[str, ...]]]
    _arm_root: ClassVar[str]
    _arm_tips: ClassVar[tuple[str, str]]
    _initial_height: ClassVar[float]
    _right_wrist_roll_joint: ClassVar[str] = "wrist_roll_r_joint"

    @classmethod
    def from_dict(cls, init_dict: dict[str, Any]) -> Self:
        """Build the selected model and apply normal robot configuration overrides.

        Args:
            init_dict: Robot configuration fields, including an optional URDF path.

        Returns:
            The configured robot preset.
        """
        cfg = cls()
        cfg._build_defaults(init_dict)
        return cast(Self, merge_robot_cfg(cfg, init_dict))

    def _build_defaults(self, init_dict: dict[str, Any] | None = None) -> None:
        fields = init_dict or {}
        self.uid = self._model_uid
        self.fpath = get_data_path(fields.get("fpath") or self._asset_urdf)
        self.control_parts = {
            part: list(names) for part, names in self._body_parts.items()
        }
        self.control_parts["left_arm"] = [f"{joint}_l_joint" for joint in _ARM_JOINTS]
        self.control_parts["right_arm"] = [
            *(f"{joint}_r_joint" for joint in _ARM_JOINTS[:-1]),
            self._right_wrist_roll_joint,
        ]
        self.solver_cfg = {
            part: PytorchSolverCfg(root_link_name=self._arm_root, end_link_name=tip)
            for part, tip in zip(("left_arm", "right_arm"), self._arm_tips)
        }
        self.root_props = ArticulationRootPropertiesCfg(
            fixed_base=True, self_collision_enabled=False
        )
        self.attrs = RigidBodyPhysicsCfg()
        self.init_pos = [0.0, 0.0, self._initial_height]

        joint_names = [name for group in self.control_parts.values() for name in group]
        limits = {
            joint.attrib["name"]: limit.attrib
            for joint in ET.parse(self._pk_urdf_path).iterfind("joint")
            if joint.attrib["type"] != "fixed"
            and (limit := joint.find("limit")) is not None
        }
        self.joint_drive_props = JointDrivePropertiesCfg(
            drive_type="force",
            target_mode="position",
            stiffness=150.0,
            damping=8.0,
            max_effort={
                name: float(limit["effort"])
                for name, limit in limits.items()
                if "effort" in limit
            },
            max_velocity={
                name: float(limit["velocity"])
                for name, limit in limits.items()
                if "velocity" in limit
            },
        )
        _prepare_joint_drive_overrides(self, fields, joint_names)

    @property
    def _pk_urdf_path(self) -> str:
        return self.fpath or get_data_path(self._asset_urdf)

    def build_pk_serial_chain(
        self, device: torch.device = torch.device("cpu"), **kwargs: Any
    ) -> dict[str, SerialChain]:
        """Build ordered chains for the configured arm solvers.

        Args:
            device: Device for the kinematics tensors.
            **kwargs: Additional arguments reserved by the RobotCfg protocol.

        Returns:
            The URDF serial chains keyed by control part.
        """
        if not isinstance(self.solver_cfg, dict):
            return {}
        return {
            part: create_pk_serial_chain(
                urdf_path=solver.urdf_path or self._pk_urdf_path,
                root_link_name=solver.root_link_name,
                end_link_name=solver.end_link_name,
                device=device,
            )
            for part, solver in self.solver_cfg.items()
        }
