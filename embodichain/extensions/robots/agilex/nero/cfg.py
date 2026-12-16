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

"""AgileX Nero seven-axis arm configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from embodichain.data import get_data_path
from embodichain.lab.sim.cfg import (
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    RigidBodyPhysicsCfg,
    RobotCfg,
    URDFCfg,
)
from embodichain.lab.sim.motion.solvers import SSIKSolverCfg
from embodichain.lab.sim.utility.cfg_utils import merge_robot_cfg
from embodichain.utils import configclass

if TYPE_CHECKING:
    from pytorch_kinematics import SerialChain

__all__ = ["AgilexNeroCfg"]

_ROOT_LINK = "base_link"
_FLANGE_LINK = "flange_link"


@configclass
class AgilexNeroCfg(RobotCfg):
    """Configure the fixed-base Nero with seven revolute joints and a flange TCP."""

    @classmethod
    def from_dict(cls, init_dict: dict[str, Any]) -> AgilexNeroCfg:
        """Build the bare-arm defaults and apply standard robot overrides.

        Args:
            init_dict: Robot configuration overrides.

        Returns:
            The configured Nero preset.
        """
        cfg = cls()
        cfg._build_defaults(init_dict)
        return merge_robot_cfg(cfg, init_dict)

    def _build_defaults(self, init_dict: dict[str, Any] | None = None) -> None:
        self.uid = "AgilexNero"
        self.urdf_cfg = URDFCfg(
            base_link_name="nero_assembly_root",
            components=[dict(component_type="arm", urdf_path=self._pk_urdf_path)],
        )
        arm_joints = [f"joint{index}" for index in range(1, 8)]
        self.control_parts = {"arm": arm_joints}
        self.init_qpos = [0.0] * len(arm_joints)
        self.root_props = ArticulationRootPropertiesCfg(fixed_base=True)
        self.attrs = RigidBodyPhysicsCfg()
        # Gains are for simulation. The drive caps match the official URDF.
        self.joint_drive_props = JointDrivePropertiesCfg(
            drive_type="force",
            stiffness={"joint[1-4]": 300.0, "joint[5-7]": 100.0},
            damping={"joint[1-4]": 30.0, "joint[5-7]": 10.0},
            max_effort={"arm": 100.0},
            max_velocity={"arm": 5.0},
        )
        self.solver_cfg = {
            "arm": SSIKSolverCfg(
                root_link_name=_ROOT_LINK,
                end_link_name=_FLANGE_LINK,
                backend="warp",
                geometry_mode="strict",
            )
        }

    @property
    def _pk_urdf_path(self) -> str:
        if self.urdf_cfg is not None:
            return self.urdf_cfg.components["arm"]["urdf_path"]
        return get_data_path("AgilexNero/nero.urdf")

    def build_pk_serial_chain(
        self, device: torch.device = torch.device("cpu"), **kwargs: Any
    ) -> dict[str, SerialChain]:
        """Build the kinematic chain from the same arm URDF used in simulation.

        Args:
            device: Torch device for the chain.
            **kwargs: Additional arguments accepted by the RobotCfg interface.

        Returns:
            The seven-joint chain from the arm base to the mounting flange.
        """
        from embodichain.lab.sim.utility.solver_utils import create_pk_serial_chain

        return {
            "arm": create_pk_serial_chain(
                urdf_path=self._pk_urdf_path,
                root_link_name=_ROOT_LINK,
                end_link_name=_FLANGE_LINK,
                device=device,
            )
        }
