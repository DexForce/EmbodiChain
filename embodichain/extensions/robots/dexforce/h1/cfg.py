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

"""Simulation defaults for the 31-joint DexForce H1 humanoid."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self, cast
import xml.etree.ElementTree as ET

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
from embodichain.utils import configclass

from ..._joint_drives import _prepare_joint_drive_overrides

if TYPE_CHECKING:
    from pytorch_kinematics import SerialChain

__all__ = ["DexforceH1Cfg"]

_ASSET_URDF = "DexforceH1/h1.urdf"
_SIDES = (("left", "l"), ("right", "r"))
_LEG_JOINTS = ("hip_y", "hip_x", "hip_z", "knee_y", "ankle_y", "ankle_x")
_ARM_JOINTS = (
    "shoulder_y",
    "shoulder_x",
    "shoulder_z",
    "elbow_y",
    "wrist_x",
    "wrist_y",
    "wrist_z",
)


@configclass
class DexforceH1Cfg(RobotCfg):
    """Configure the full H1 body for joint control and dual-arm FK/IK.

    The preset starts at the URDF's zero pose with its torso anchored.
    Arm targets are defined at the native wrist links with identity TCPs.
    """

    @classmethod
    def from_dict(cls, init_dict: dict[str, Any]) -> Self:
        """Build the H1 defaults and merge ordinary robot overrides.

        Args:
            init_dict: RobotCfg overrides, including an optional H1 URDF path.

        Returns:
            The configured H1 preset.
        """
        cfg = cls()
        cfg._build_defaults(init_dict)
        return cast(Self, merge_robot_cfg(cfg, init_dict))

    def _build_defaults(self, init_dict: dict[str, Any] | None = None) -> None:
        fields = init_dict or {}
        self.uid = "DexforceH1"
        self.fpath = get_data_path(fields.get("fpath") or _ASSET_URDF)
        self.control_parts = {
            "waist": ["waist_y_joint", "waist_x_joint", "waist_z_joint"],
            **{
                f"{side}_leg": [f"{prefix}_{joint}_joint" for joint in _LEG_JOINTS]
                for side, prefix in _SIDES
            },
            **{
                f"{side}_arm": [f"{prefix}_{joint}_joint" for joint in _ARM_JOINTS]
                for side, prefix in _SIDES
            },
            "head": ["head_z_joint", "head_y_joint"],
        }
        self.solver_cfg = {
            f"{side}_arm": PytorchSolverCfg(
                root_link_name="torso_link",
                end_link_name=f"{prefix}_wrist_z_link",
            )
            for side, prefix in _SIDES
        }
        self.root_props = ArticulationRootPropertiesCfg(
            fixed_base=True, self_collision_enabled=False
        )
        self.attrs = RigidBodyPhysicsCfg()
        # The neutral foot collider extends 1.0625 m below the torso frame.
        self.init_pos = [0.0, 0.0, 1.065]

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
        joint_names = [name for part in self.control_parts.values() for name in part]
        _prepare_joint_drive_overrides(self, fields, joint_names)

    @property
    def _pk_urdf_path(self) -> str:
        return self.fpath or get_data_path(_ASSET_URDF)

    def build_pk_serial_chain(
        self, device: torch.device = torch.device("cpu"), **kwargs: Any
    ) -> dict[str, SerialChain]:
        """Build the seven-joint wrist chains from the selected H1 URDF.

        Args:
            device: Device for the kinematics tensors.
            **kwargs: Reserved for the RobotCfg protocol.

        Returns:
            Serial chains keyed by their arm control parts.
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
