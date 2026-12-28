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

"""Standalone RobotiqArg2F85 and its shared assembly/grasp defaults."""

from __future__ import annotations

# Configclass regenerates inherited constructor annotations in this module.
# These names are needed by static tooling, without runtime import cycles.
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import torch
    from typing import Dict, List, Sequence
    from embodichain.lab.sim.cfg import (
        AssetPhysicsMode,
        ArticulationRootPropertiesCfg,
        JointDrivePropertiesCfg,
        URDFCfg,
        RobotWorkspaceCfg,
        UsdSourceCfg,
    )
    from embodichain.lab.sim.motion.solvers import SolverCfg
    from embodichain.lab.sim.sensors import SensorCfg


from embodichain.lab.sim.cfg import (
    LinkPhysicsOverrideCfg,
    NewtonCollisionPropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
)
from embodichain.lab.sim.cfg.gripper import ParallelJawGripperCfg
from embodichain.utils import configclass
from ._gripper_defaults import get_gripper_defaults

__all__ = ["RobotiqArg2F85Cfg"]


@configclass
class RobotiqArg2F85Cfg(ParallelJawGripperCfg):
    """Configure the exact source hand independently of a mounting robot."""

    @classmethod
    def get_gripper_defaults(cls, variant: str | None = None) -> dict[str, object]:
        """Return model-owned data without resolving the source asset."""
        return get_gripper_defaults(variant)

    def _build_defaults(self, init_dict: dict | None = None) -> None:
        super()._build_defaults(init_dict)
        # Keep the parallelogram aligned under load and limit pad compression.
        self.root_props.newton_mimic_solref = (0.005, 1.0)
        self.root_props.newton_mimic_solimp = (0.999, 0.9999, 0.001, 0.5, 2.0)
        self.link_attrs = {
            "newton_gripper_contacts": LinkPhysicsOverrideCfg(
                link_names_expr=list(self.pad_links),
                attrs=RigidBodyPhysicsCfg(
                    collision_props=NewtonCollisionPropertiesCfg(condim=4),
                    material_props=NewtonRigidBodyMaterialCfg(
                        static_friction=1.0,
                        dynamic_friction=1.0,
                        torsional_friction=0.01,
                        solref=(0.005, 1.0),
                        solimp=(0.98, 0.99, 0.001, 0.5, 2.0),
                        solmix=10.0,
                    ),
                ),
            )
        }
