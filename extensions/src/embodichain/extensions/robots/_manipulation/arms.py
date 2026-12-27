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

"""Robot and mounted gripper configurations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from embodichain.data import get_data_path
from embodichain.extensions.robots import URRobotCfg
from embodichain.lab.sim.cfg import (
    JointDrivePropertiesCfg,
    LinkPhysicsOverrideCfg,
    NewtonCollisionPropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RobotCfg,
    URDFCfg,
)
from embodichain.lab.sim.motion.solvers import FEPSolverCfg
from embodichain.lab.sim.utility.cfg_utils import merge_robot_cfg
from embodichain.utils import configclass

from .tcp_presets import (
    ToolPoint,
    RobotPreset as TutorialRobot,
    sample_tool_tcp,
)

if TYPE_CHECKING:
    import pytorch_kinematics as pk


from ._defaults import (
    _FRANKA_TUTORIAL_BASE_ROTATION,
    _UR_TUTORIAL_QPOS_LIMITS,
    GRIPPER_HAND_JOINT_PATTERN,
    GRIPPER_URDF_PATH,
    ROBOTIQ_2F_140_URDF_PATH,
    ROBOTIQ_HAND_JOINT_PATTERN,
)

TUTORIAL_ROBOTS = ("ur5", "franka", "ur10")


def create_ur5_gripper_robot_cfg(
    init_pos: Sequence[float] = (0.0, 0.0, 0.0),
    init_qpos: Sequence[float] | None = None,
    tcp_z: float | None = None,
    *,
    tcp_point: ToolPoint = "default",
    **kwargs: object,
) -> RobotCfg:
    """Build a UR5 arm + DH_PGI_140_80 gripper robot configuration.

    The arm is taken from :class:`~embodichain.extensions.robots.universal_robots.ur_robot.URRobotCfg`
    so the URDF, joint names and drive defaults match the canonical UR family
    config. The gripper and tool-center-point offset are added on top to match
    the existing atomic-skill tutorial setups.

    .. attention::
        :class:`~embodichain.lab.sim.cfg.URDFCfg` defaults to upper-casing joint
        names during multi-component assembly. The override dict passed to
        :meth:`URRobotCfg.from_dict` sets
        ``urdf_cfg.name_case = {"joint": "lower", "link": "lower"}`` so the
        assembled robot keeps the source URDF's lowercase joint names
        (``joint1``..``joint6`` and ``gripper_finger1_joint_1``), matching the
        control parts produced by
        :class:`~embodichain.extensions.robots.universal_robots.ur_robot.URRobotCfg`.

    Args:
        init_pos: Initial root position of the robot in the arena.
        tcp_z: Explicit local-Z override; omission uses the UR5/PGI preset.
        tcp_point: Named sample tool point in the fixture preset.

    Returns:
        A fully populated :class:`~embodichain.lab.sim.cfg.RobotCfg`.
    """
    qpos = (
        [0.0, -1.57, 1.57, -1.57, -1.57, 0.0, 0.0, 0.0]
        if init_qpos is None
        else list(init_qpos)
    )
    return URRobotCfg.from_dict(
        {
            "robot_type": "ur5",
            "uid": "UR5",
            "urdf_cfg": {
                "components": [
                    {
                        "component_type": "hand",
                        "urdf_path": GRIPPER_URDF_PATH,
                    }
                ],
            },
            "control_parts": {
                "eef": [GRIPPER_HAND_JOINT_PATTERN],
            },
            "joint_drive_props": {
                "stiffness": {
                    "arm": 5e4,
                    GRIPPER_HAND_JOINT_PATTERN: 1e3,
                },
                "damping": {
                    "arm": 5e3,
                    GRIPPER_HAND_JOINT_PATTERN: 1e2,
                },
                "max_effort": {
                    "arm": 1e6,
                    GRIPPER_HAND_JOINT_PATTERN: 1e4,
                },
            },
            "solver_cfg": {
                "arm": {
                    "tcp": sample_tool_tcp("ur5", point=tcp_point, tcp_z=tcp_z),
                    "user_qpos_limits": _UR_TUTORIAL_QPOS_LIMITS,
                }
            },
            "init_qpos": qpos,
            "init_pos": init_pos,
        }
    )


_FRANKA_URDF_DIR: dict[str, str] = {
    "panda": "Panda",
}

# Default init_qpos: arm in a neutral ready pose, fingers open.
# Derived from the Isaac Lab Franka Emika Panda reference configuration.
_FRANKA_DEFAULT_INIT_QPOS = [
    0.0,  # Joint1
    -0.569,  # Joint2
    0.0,  # Joint3
    -2.810,  # Joint4
    0.0,  # Joint5
    3.037,  # Joint6
    0.741,  # Joint7
    0.04,  # finger_joint1
    0.04,  # finger_joint2 (mimic of finger_joint1)
]

_FRANKA_ARM_JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]

# DH Robotics PGI-140-80 parallel gripper mounted on the arm-only Panda flange.
_PGI_URDF_PATH = "DH_PGI_140_80/DH_PGI_140_80.urdf"
_PGI_JOINT = "gripper_finger1_joint_1"
_PGI_FINGER_LINKS = ["gripper_finger1_link_1", "gripper_finger2_link_1"]
_PGI_TCP = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.17],
    [0.0, 0.0, 0.0, 1.0],
]


def _newton_gripper_contacts(link_names_expr: list[str]) -> LinkPhysicsOverrideCfg:
    """Return the Newton fingertip contact group for the given finger links."""
    return LinkPhysicsOverrideCfg(
        link_names_expr=list(link_names_expr),
        attrs=RigidBodyPhysicsCfg(
            collision_props=NewtonCollisionPropertiesCfg(condim=4),
            material_props=NewtonRigidBodyMaterialCfg(
                ke=40000.0,
                kd=400.0,
                torsional_friction=0.1,
                rolling_friction=0.01,
            ),
        ),
    )


def _resolve_robot_type(init_dict: dict, default: str) -> str:
    """Return the requested Franka variant, rejecting unknown ones."""
    robot_type = init_dict.get("robot_type", default)
    if robot_type not in _FRANKA_URDF_DIR:
        raise ValueError(
            f"Unknown Franka robot_type: {robot_type!r}. "
            f"Expected one of {sorted(_FRANKA_URDF_DIR)}."
        )
    return robot_type


@configclass
class _FrankaPgiCfg(RobotCfg):
    """Scene-local Panda and PGI assembly, outside the official robot catalog.

    The arm-only Panda URDF is assembled with the ``DH_PGI_140_80`` parallel
    gripper on the ``fr3_link8`` flange. The configuration owns the whole
    assembly: the ``arm`` and ``eef`` control parts, the PGI finger drive and
    open initial state, the PGI tool center point, and the Newton fingertip
    contacts on the PGI finger links. End-effector settings are owned by this
    explicit assembly rather than the bare Franka arm preset.

    The arm solver and the FK/IK serial chain both end at ``fr3_link8`` on the
    arm URDF used by the assembly. The solver's ``tcp`` gives the PGI tool
    center point in that frame; :meth:`build_pk_serial_chain` returns the
    flange pose without it.

    Example:

        cfg = _FrankaPgiCfg.from_dict({"init_pos": [0.5, 0.0, 0.0]})
        robot = sim.add_robot(cfg=cfg)
    """

    robot_type: str = "panda"

    @classmethod
    def from_dict(cls, init_dict: dict[str, Any]) -> _FrankaPgiCfg:
        """Initialize ``_FrankaPgiCfg`` from a dictionary.

        Args:
            init_dict: Dictionary of configuration parameters. ``robot_type``
                selects the Franka arm variant (currently ``"panda"``). All
                other keys are merged on top of the defaults via
                :func:`merge_robot_cfg`.

        Returns:
            A ``_FrankaPgiCfg`` instance.
        """
        cfg = cls()
        cfg._build_defaults(init_dict)
        return merge_robot_cfg(cfg, init_dict)

    def _build_defaults(self, init_dict: dict | None = None) -> None:
        """Populate the arm-only Panda and PGI assembly defaults.

        Args:
            init_dict: The raw override dict passed to ``from_dict``.
                ``robot_type`` is read from here (falling back to the class
                default).
        """
        init_dict = init_dict or {}
        self.robot_type = _resolve_robot_type(init_dict, self.robot_type)
        self.uid = "FrankaPandaPgi"

        self.urdf_cfg = URDFCfg(
            components=[
                {
                    "component_type": "arm",
                    "urdf_path": self._pk_urdf_path,
                    "transform": np.eye(4),
                },
                {
                    "component_type": "hand",
                    "urdf_path": get_data_path(_PGI_URDF_PATH),
                    "transform": np.eye(4),
                },
            ]
        )

        self.control_parts = {
            "arm": list(_FRANKA_ARM_JOINTS),
            "eef": [_PGI_JOINT],
        }

        self.solver_cfg = {
            "arm": FEPSolverCfg(
                end_link_name="fr3_link8",
                root_link_name="base",
                tcp=[list(row) for row in _PGI_TCP],
                redundancy_search=True,
            ),
        }

        self.joint_drive_props = JointDrivePropertiesCfg(
            drive_type="force",
            stiffness={"fr3_joint[1-7]": 1e4, _PGI_JOINT: 1e3},
            damping={"fr3_joint[1-7]": 1e3, _PGI_JOINT: 1e2},
            max_effort={"fr3_joint[1-7]": 1e5, _PGI_JOINT: 1e4},
        )
        self.link_attrs = {
            "newton_gripper_contacts": _newton_gripper_contacts(_PGI_FINGER_LINKS)
        }

        # Arm in the stock ready pose; both PGI finger joints open.
        self.init_qpos = [*_FRANKA_DEFAULT_INIT_QPOS[:7], 0.0, 0.0]

    @property
    def _pk_urdf_path(self) -> str:
        """Arm-only URDF used by both the assembly and the FK/IK chain."""
        urdf_dir = _FRANKA_URDF_DIR[self.robot_type]
        return get_data_path(f"Franka/{urdf_dir}/{urdf_dir}.urdf")

    def build_pk_serial_chain(
        self, device: torch.device = torch.device("cpu"), **kwargs: Any
    ) -> dict[str, pk.SerialChain]:
        """Build the pytorch-kinematics serial chain for the arm.

        The chain uses the arm solver's root and end links, so its end pose is
        the ``fr3_link8`` flange; compose it with the solver ``tcp`` to obtain
        the PGI tool center point.

        Args:
            device: The device to which the chain will be moved. Defaults to CPU.
            **kwargs: Additional arguments for building the serial chain.

        Returns:
            A ``{"arm": pk.SerialChain}`` mapping.
        """
        from embodichain.lab.sim.utility.solver_utils import create_pk_serial_chain

        solver = self.solver_cfg["arm"]
        chain = create_pk_serial_chain(
            urdf_path=self._pk_urdf_path,
            device=device,
            end_link_name=solver.end_link_name,
            root_link_name=solver.root_link_name,
        )
        return {"arm": chain}


def create_franka_panda_robot_cfg(
    init_pos: Sequence[float] = (0.0, 0.0, 0.0),
    init_qpos: Sequence[float] | None = None,
    *,
    tcp_z: float | None = None,
    tcp_point: ToolPoint = "default",
    **kwargs: object,
) -> RobotCfg:
    """Build the Franka arm + PGI gripper configuration for the tutorials.

    The local assembly configuration owns the assembly,
    control parts, drives, gripper contacts, and flange kinematic chain. The
    sample owns its placement, initial pose, and TCP calibration in
    ``tcp_presets.py``. The shared scenes place manipulation targets on the
    robot's negative-X side, so the base is rotated 180 degrees.

    Args:
        init_pos: Initial root position of the robot in the arena.
        init_qpos: Optional full robot joint configuration.
        tcp_z: Explicit local-Z override; omission uses the Franka/PGI preset.
        tcp_point: Named sample tool point in the fixture preset.

    Returns:
        A fully populated :class:`~embodichain.lab.sim.cfg.RobotCfg`.
    """
    overrides = {
        "uid": "FrankaPanda",
        "init_pos": init_pos,
        "init_rot": _FRANKA_TUTORIAL_BASE_ROTATION,
        "solver_cfg": {
            "arm": {
                "tcp": sample_tool_tcp("franka", point=tcp_point, tcp_z=tcp_z),
            }
        },
    }
    if init_qpos is not None:
        overrides["init_qpos"] = list(init_qpos)
    return _FrankaPgiCfg.from_dict(overrides)


def create_ur10_robotiq_robot_cfg(
    init_pos: Sequence[float] = (0.0, 0.0, 0.0),
    init_qpos: Sequence[float] | None = None,
    *,
    tcp_point: ToolPoint = "default",
    **kwargs: object,
) -> RobotCfg:
    """Build a UR10 arm with a six-DOF Robotiq 2F-140 gripper.

    The hand control part is intentionally expressed as one regular expression.
    Robot materialization expands it over the six active finger/knuckle joints
    while excluding the gripper's fixed joints. The solver TCP includes the
    Robotiq mounting rotation and its 0.21 m tool offset. Legacy PGI ``tcp_z``
    arguments do not replace this fixture's full mounting transform.

    Args:
        init_pos: Initial root position of the robot in the arena.
        init_qpos: Optional full 12-DOF arm-plus-hand configuration.
        tcp_point: Named sample tool point; Robotiq uses one calibrated pose.

    Returns:
        A UR10/Robotiq configuration exposing ``arm`` and six-joint ``eef``
        control parts.
    """
    qpos = (
        [0.0, -1.57, 1.57, -1.57, -1.57, 0.0] + [0.0] * 6
        if init_qpos is None
        else list(init_qpos)
    )
    if len(qpos) != 12:
        raise ValueError(
            "UR10/Robotiq init_qpos must contain 12 values: six arm and six "
            f"gripper joints, got {len(qpos)}."
        )
    return URRobotCfg.from_dict(
        {
            "robot_type": "ur10",
            "uid": "UR10Robotiq2F140",
            "urdf_cfg": {
                "components": [
                    {
                        "component_type": "hand",
                        "urdf_path": get_data_path(ROBOTIQ_2F_140_URDF_PATH),
                    }
                ],
            },
            "control_parts": {
                "eef": [ROBOTIQ_HAND_JOINT_PATTERN],
            },
            "joint_drive_props": {
                "stiffness": {ROBOTIQ_HAND_JOINT_PATTERN: 1e3},
                "damping": {ROBOTIQ_HAND_JOINT_PATTERN: 1e2},
                "max_effort": {ROBOTIQ_HAND_JOINT_PATTERN: 1e3},
            },
            "solver_cfg": {
                "arm": {
                    "tcp": sample_tool_tcp("ur10", point=tcp_point),
                    "user_qpos_limits": _UR_TUTORIAL_QPOS_LIMITS,
                }
            },
            "init_qpos": qpos,
            "init_pos": init_pos,
        }
    )


def create_tutorial_robot_cfg(
    robot_type: TutorialRobot,
    init_pos: Sequence[float] = (0.0, 0.0, 0.0),
    init_qpos: Sequence[float] | None = None,
    **kwargs: object,
) -> RobotCfg:
    """Build a selected tutorial arm with the common PGI gripper contract.

    Args:
        robot_type: Tutorial robot family to construct.
        init_pos: Initial root position of the robot in its arena.
        init_qpos: Optional full robot joint configuration.

    Returns:
        A UR5, Franka, or UR10/Robotiq robot configuration exposing ``arm``
        and ``eef``.

    Raises:
        ValueError: If ``robot_type`` is not supported.
    """
    if robot_type == "ur5":
        return create_ur5_gripper_robot_cfg(
            init_pos=init_pos,
            init_qpos=init_qpos,
            **kwargs,
        )
    if robot_type == "franka":
        return create_franka_panda_robot_cfg(
            init_pos=init_pos,
            init_qpos=init_qpos,
            **kwargs,
        )
    if robot_type == "ur10":
        return create_ur10_robotiq_robot_cfg(
            init_pos=init_pos,
            init_qpos=init_qpos,
            **kwargs,
        )
    raise ValueError(
        f"Unsupported tutorial robot {robot_type!r}; expected one of {TUTORIAL_ROBOTS}."
    )


__all__: list[str] = []
