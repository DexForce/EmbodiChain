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

from __future__ import annotations

import torch
import numpy as np
import re

from typing import TYPE_CHECKING, Dict, List, Literal, Union

from embodichain.extensions.robots.agilex.cobotmagic.assets import _competition_urdf
from embodichain.lab.sim.cfg import (
    ArticulationRootPropertiesCfg,
    CollisionPropertiesCfg,
    RobotCfg,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    URDFCfg,
    JointDrivePropertiesCfg,
)
from embodichain.lab.sim.motion.solvers import SolverCfg, OPWSolverCfg
from embodichain.lab.sim.utility.cfg_utils import merge_robot_cfg
from embodichain.data import get_data_path
from embodichain.utils import configclass
from embodichain.utils import logger

if TYPE_CHECKING:
    import pytorch_kinematics as pk

__all__ = ["CobotMagicCfg"]


@configclass
class CobotMagicCfg(RobotCfg):
    """Dual-arm CobotMagic with source arm limits and calibrated gripper drives.

    Arm effort follows the asset URDF. Arm speeds use the lower of its limits
    and the standard PiPER manual's reference speeds; the V100 hardware variant
    still needs device-specific calibration. Per-axis PD gains and gripper speed
    are simulation settings. The coupled gripper uses a 40 N simulation drive
    budget, qualified at 100 Hz by
    ``scripts/benchmark/robotics/cobotmagic_drives.py``. It is not a hardware
    clamping-force rating; the authored gripper joints each declare 10 N.

    Caller drive patterns replace matching defaults, retaining defaults for
    other joints. Control-part overrides remain usable alongside direct rules.
    Set ``arm_variant="competition"`` for the RoboSynChallenge J5/J6 position
    range. The default ``"legacy"`` follows the resolved V100 asset.
    """

    urdf_cfg: URDFCfg = None
    control_parts: Dict[str, List[str]] | None = None
    solver_cfg: Dict[str, "SolverCfg"] | None = None
    arm_variant: Literal["legacy", "competition"] = "legacy"

    @classmethod
    def from_dict(cls, init_dict: Dict[str, Union[str, float, int]]) -> CobotMagicCfg:
        cfg = cls()
        cfg._build_defaults(init_dict)
        cfg._prepare_joint_drive_overrides(init_dict)
        return merge_robot_cfg(cfg, init_dict)

    def _prepare_joint_drive_overrides(self, init_dict: dict) -> None:
        """Let caller patterns replace matching defaults without rule overlap."""
        overrides = init_dict.get("joint_drive_props")
        if not isinstance(overrides, dict):
            return
        parts = dict(self.control_parts)
        if isinstance(init_dict.get("control_parts"), dict):
            parts.update(init_dict["control_parts"])
        joint_names = [name for names in self.control_parts.values() for name in names]
        for field in ("stiffness", "damping", "max_effort", "max_velocity"):
            provided = overrides.get(field)
            defaults = getattr(self.joint_drive_props, field)
            if not isinstance(provided, dict) or not isinstance(defaults, dict):
                continue
            shadowed = {
                name
                for name in joint_names
                if any(
                    re.fullmatch(expression, name)
                    for pattern in provided
                    for expression in parts.get(pattern, [pattern])
                )
            }
            remaining = {}
            for pattern, value in defaults.items():
                if pattern in provided:
                    continue
                matched = [name for name in joint_names if re.fullmatch(pattern, name)]
                if shadowed.isdisjoint(matched):
                    remaining[pattern] = value
                else:
                    remaining.update(
                        {name: value for name in matched if name not in shadowed}
                    )
            setattr(self.joint_drive_props, field, remaining)

    def _build_defaults(self, init_dict: dict | None = None) -> None:
        """Populate default urdf/control/solver/physics for CobotMagic."""
        from embodichain.lab.sim.sensors import CameraCfg

        init_dict = init_dict or {}
        self.arm_variant = init_dict.get("arm_variant", "legacy")
        if self.arm_variant not in ("legacy", "competition"):
            raise ValueError(
                "CobotMagic arm_variant must be 'legacy' or 'competition'."
            )
        self.sensors = [
            CameraCfg(
                uid=f"cam_{side}_wrist",
                width=640,
                height=480,
                enable_mask=True,
                intrinsics=(
                    488.1665344238281,
                    488.1665344238281,
                    322.7323303222656,
                    213.17434692382812,
                ),
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    parent=f"{side}_link6",
                    pos=(-0.08, 0.0, 0.04),
                    quat=(0.69034543, -0.69034543, -0.15304635, 0.15304635),
                ),
            )
            for side in ("right", "left")
        ]
        arm_urdf = get_data_path("CobotMagicArm/CobotMagicWithGripperV100.urdf")
        if self.arm_variant == "competition":
            arm_urdf = _competition_urdf(arm_urdf)
        left_arm_xpos = np.array(
            [
                [1.0, 0.0, 0.0, 0.233],
                [0.0, 1.0, 0.0, 0.300],
                [0.0, 0.0, 1.0, 0.000],
                [0.0, 0.0, 0.0, 1.000],
            ]
        )
        right_arm_xpos = np.array(
            [
                [1.0, 0.0, 0.0, 0.233],
                [0.0, 1.0, 0.0, -0.300],
                [0.0, 0.0, 1.0, 0.000],
                [0.0, 0.0, 0.0, 1.000],
            ]
        )
        self.uid = "CobotMagic"
        self.urdf_cfg = URDFCfg(
            components=[
                {
                    "component_type": "left_arm",
                    "urdf_path": arm_urdf,
                    "transform": left_arm_xpos,
                },
                {
                    "component_type": "right_arm",
                    "urdf_path": arm_urdf,
                    "transform": right_arm_xpos,
                },
            ]
        )
        self.control_parts = {
            "left_arm": [
                "left_joint1",
                "left_joint2",
                "left_joint3",
                "left_joint4",
                "left_joint5",
                "left_joint6",
            ],
            "left_eef": ["left_joint7", "left_joint8"],
            "right_arm": [
                "right_joint1",
                "right_joint2",
                "right_joint3",
                "right_joint4",
                "right_joint5",
                "right_joint6",
            ],
            "right_eef": ["right_joint7", "right_joint8"],
        }
        self.solver_cfg = {
            "left_arm": OPWSolverCfg(
                end_link_name="left_link6",
                root_link_name="left_arm_base",
                tcp=np.array(
                    [[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0.143], [0, 0, 0, 1]]
                ),
            ),
            "right_arm": OPWSolverCfg(
                end_link_name="right_link6",
                root_link_name="right_arm_base",
                tcp=np.array(
                    [[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0.143], [0, 0, 0, 1]]
                ),
            ),
        }
        self.joint_drive_props = JointDrivePropertiesCfg(
            drive_type="force",
            stiffness={
                "left_joint[1-2]": 3e4,
                "right_joint[1-2]": 3e4,
                "left_joint3": 2e4,
                "right_joint3": 2e4,
                "left_joint4": 1.2e4,
                "right_joint4": 1.2e4,
                "left_joint5": 8e3,
                "right_joint5": 8e3,
                "left_joint6": 4e3,
                "right_joint6": 4e3,
                "left_joint[7-8]": 2e3,
                "right_joint[7-8]": 2e3,
            },
            damping={
                "left_joint[1-2]": 6e2,
                "right_joint[1-2]": 6e2,
                "left_joint3": 4e2,
                "right_joint3": 4e2,
                "left_joint4": 2.4e2,
                "right_joint4": 2.4e2,
                "left_joint5": 1.6e2,
                "right_joint5": 1.6e2,
                "left_joint6": 8e1,
                "right_joint6": 8e1,
                "left_joint[7-8]": 7e1,
                "right_joint[7-8]": 7e1,
            },
            max_effort={
                "left_joint[1-6]": 100.0,
                "right_joint[1-6]": 100.0,
                # Calibrated simulation budget for each coupled gripper.
                # This is a simulation calibration, not a direct copy of
                # per-joint URDF limits or product clamping-force ratings.
                "left_joint[7-8]": 40.0,
                "right_joint[7-8]": 40.0,
            },
            # Standard PiPER quick-start manual: 180/195/180/225/225/225 deg/s.
            # Keep joint 6's stricter 3 rad/s asset limit. Apply these caps to
            # physical drives and planning metadata; they are not V100 ratings.
            max_velocity={
                "left_joint[13]": np.pi,
                "right_joint[13]": np.pi,
                "left_joint2": np.deg2rad(195.0),
                "right_joint2": np.deg2rad(195.0),
                "left_joint[45]": np.deg2rad(225.0),
                "right_joint[45]": np.deg2rad(225.0),
                "left_joint6": 3.0,
                "right_joint6": 3.0,
                # Qualified simulated grasp speed, not a product specification.
                "left_joint[7-8]": 0.25,
                "right_joint[7-8]": 0.25,
            },
        )
        self.root_props = ArticulationRootPropertiesCfg(
            min_position_iters=8,
            min_velocity_iters=2,
        )
        self.attrs = RigidBodyPhysicsCfg(
            collision_props=CollisionPropertiesCfg(
                contact_offset=0.001,
                rest_offset=0.0,
            ),
            material_props=RigidBodyMaterialCfg(
                static_friction=0.95,
                dynamic_friction=0.9,
            ),
        )

    def build_pk_serial_chain(
        self, device: torch.device = torch.device("cpu"), **kwargs
    ) -> Dict[str, "pk.SerialChain"]:
        from embodichain.lab.sim.utility.solver_utils import (
            create_pk_serial_chain,
        )

        return {
            part: create_pk_serial_chain(
                urdf_path=self.urdf_cfg.components[part]["urdf_path"],
                device=device,
                end_link_name="link6",
                root_link_name="base_link",
            )
            for part in ("left_arm", "right_arm")
        }


if __name__ == "__main__":
    import argparse

    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import RenderCfg, physics_cfg_for_backend
    from embodichain.extensions.robots import CobotMagicCfg

    parser = argparse.ArgumentParser(description="Launch the CobotMagic robot")
    parser.add_argument(
        "--physics",
        choices=("default", "newton"),
        default="default",
        help="Physics backend to launch (default: default).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Runtime device override; otherwise the selected backend default is used.",
    )
    args = parser.parse_args()

    torch.set_printoptions(precision=5, sci_mode=False)

    config = SimulationManagerCfg(
        headless=True,
        device=args.device,
        num_envs=2,
        physics_cfg=physics_cfg_for_backend(args.physics),
        render_cfg=RenderCfg(renderer="fast-rt"),
    )
    sim = SimulationManager(config)

    config = {
        "init_pos": [0.0, 0.0, 1.0],
    }

    cfg = CobotMagicCfg.from_dict(config)
    robot = sim.add_robot(cfg=cfg)
    sim.prepare()
    sim.open_window()
    from IPython import embed

    embed()  # noqa: E702

    print("CobotMagic added to the simulation.")
