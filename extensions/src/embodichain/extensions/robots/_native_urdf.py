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

"""Shared configuration for native URDF presets with ordinary joint control."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from xml.etree import ElementTree

import torch

from embodichain.data import get_data_path
from embodichain.lab.sim.cfg import (
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    ParallelJawGripperCfg,
    RigidBodyPhysicsCfg,
    RobotCfg,
    URDFCfg,
)
from embodichain.lab.sim.motion.solvers import PytorchSolverCfg
from embodichain.lab.sim.utility.cfg_utils import merge_robot_cfg

if TYPE_CHECKING:
    import pytorch_kinematics as pk


class _NativeUrdfCfg(RobotCfg):
    _asset_path: ClassVar[str]
    _catalog_id: ClassVar[str]
    _groups: ClassVar[dict[str, tuple[str, ...]]] = {}
    _chains: ClassVar[dict[str, tuple[str, str]]] = {}
    _fixed_base: ClassVar[bool] = True
    _spawn_height: ClassVar[float] = 0.0
    _drive: ClassVar[tuple[float, float, float]] = (1200.0, 120.0, 120.0)

    @classmethod
    def from_dict(cls, init_dict: dict[str, Any]) -> _NativeUrdfCfg:
        """Build the preset using the source limits and apply caller overrides."""
        cfg = cls()
        cfg._build_defaults(init_dict)
        return merge_robot_cfg(cfg, init_dict)

    def _resolve_asset(self, options: dict[str, Any]) -> str:
        return get_data_path(options.get("fpath") or self._asset_path)

    def _assemble_derivative(self, path: str, component_type: str = "arm") -> str:
        # The native importer expects mesh paths beside the URDF. The standard
        # assembler stages those resources for derivatives stored in the cache.
        return URDFCfg(
            components=[{"component_type": component_type, "urdf_path": path}],
            component_prefix=[(component_type, None)],
            base_link_name=f"{self._catalog_id}_root",
            fname=f"{self._catalog_id}_native",
            force_assembly=True,
        ).assemble_urdf()

    def _get_groups(
        self, joints: dict[str, ElementTree.Element]
    ) -> dict[str, list[str]]:
        return {part: list(names) for part, names in self._groups.items()}

    def _build_defaults(self, options: dict[str, Any]) -> None:
        self.uid = self._catalog_id
        self.fpath = self._resolve_asset(options)
        self.init_pos = [0.0, 0.0, self._spawn_height]
        self.root_props = ArticulationRootPropertiesCfg(
            fixed_base=self._fixed_base,
            self_collision_enabled=False,
            min_position_iters=32,
            min_velocity_iters=16,
        )
        self.attrs = RigidBodyPhysicsCfg()
        joints = {
            joint.attrib["name"]: joint
            for joint in ElementTree.parse(Path(self.fpath)).iterfind("joint")
            if joint.attrib["type"] not in ("fixed", "floating")
        }
        self.control_parts = self._get_groups(joints)
        self.solver_cfg = {
            part: PytorchSolverCfg(
                urdf_path=self.fpath, root_link_name=root, end_link_name=tip
            )
            for part, (root, tip) in self._chains.items()
        }
        names = list(
            dict.fromkeys(
                name for group in self.control_parts.values() for name in group
            )
        )
        if not names:
            return
        stiffness, damping, effort_fallback = self._drive
        limits = {name: joints[name].find("limit") for name in names}
        efforts, velocities, reset = {}, {}, []
        for name in names:
            limit = limits[name]
            data = limit.attrib if limit is not None else {}
            lower = float(data.get("lower", "-inf"))
            upper = float(data.get("upper", "inf"))
            reset.append(min(max(0.0, lower), upper))
            # Some archive URDFs use zero for unspecified effort or speed.
            # Keep positive source limits and give those joints a simulation cap.
            efforts[name] = max(0.0, float(data.get("effort", 0.0))) or effort_fallback
            velocities[name] = max(0.0, float(data.get("velocity", 0.0))) or 1.0
        self.init_qpos_joint_names = names
        self.init_qpos = reset
        self.joint_drive_props = JointDrivePropertiesCfg(
            drive_type="force",
            stiffness=stiffness,
            damping=damping,
            max_effort=efforts,
            max_velocity=velocities,
        )

    def build_pk_serial_chain(
        self, device: torch.device = torch.device("cpu"), **kwargs: Any
    ) -> dict[str, pk.SerialChain]:
        """Build differentiable chains for the preset's configured arm solvers."""
        from embodichain.lab.sim.utility.solver_utils import create_pk_serial_chain

        return {
            part: create_pk_serial_chain(
                urdf_path=solver.urdf_path or self.fpath,
                root_link_name=solver.root_link_name,
                end_link_name=solver.end_link_name,
                device=device,
            )
            for part, solver in (self.solver_cfg or {}).items()
            if hasattr(solver, "urdf_path")
        }


class _NativeSingleArmCfg(_NativeUrdfCfg):
    def _get_groups(
        self, joints: dict[str, ElementTree.Element]
    ) -> dict[str, list[str]]:
        return {
            "arm": [
                name for name, joint in joints.items() if joint.find("mimic") is None
            ]
        }


class _NativeJointSpaceGripperCfg(ParallelJawGripperCfg):
    """Bind initial values to the control group's order, including mimic joints."""

    def _build_defaults(self, init_dict: dict[str, Any] | None = None) -> None:
        super()._build_defaults(init_dict)
        self.init_qpos_joint_names = list(self.control_parts["eef"])
