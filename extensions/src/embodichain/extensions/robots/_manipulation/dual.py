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

"""Calibrated base transforms and gripper mounts for two-arm fixtures."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np

from embodichain.data import get_data_path
from embodichain.lab.sim.cfg import (
    RobotCfg,
)
from embodichain.lab.sim.robots import build_dual_arm_cfg
from embodichain.lab.sim.motion.solvers import PytorchSolverCfg
from ._defaults import ROBOTIQ_2F_140_URDF_PATH, ROBOTIQ_HAND_JOINT_PATTERN
from .arms import create_tutorial_robot_cfg
from .tcp_presets import sample_tool_tcp, RobotPreset as TutorialRobot

DUAL_UR5_INIT_POS = (1.95, 0.0, 0.1)
DUAL_UR5_INIT_ROT = (0.0, 0.0, -90.0)


def make_yaw_transform(xyz: tuple[float, float, float], yaw: float) -> np.ndarray:
    """Build a homogeneous transform from translation and world yaw."""
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = np.array(
        (
            (cos_yaw, -sin_yaw, 0.0),
            (sin_yaw, cos_yaw, 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float32,
    )
    transform[:3, 3] = np.asarray(xyz, dtype=np.float32)
    return transform


def create_dual_tutorial_robot_cfg(
    *,
    robot_type: TutorialRobot,
    uid: str,
    urdf_name: str,
    tcp_z: float | None = None,
    gripper: Literal["robotiq_2f_140", "pgc_140_50"] | None = None,
    solver: Literal["ur", "pytorch"] = "ur",
    ur_ik_nearest_weight: Sequence[float] | None = None,
    pytorch_num_samples: int = 30,
    init_pos: Sequence[float] = DUAL_UR5_INIT_POS,
    init_rot: Sequence[float] = DUAL_UR5_INIT_ROT,
    left_arm_home: Sequence[float] | None = None,
    right_arm_home: Sequence[float] | None = None,
    hand_stiffness: float = 1e3,
    hand_damping: float = 1e2,
    hand_max_effort: float = 1e4,
) -> RobotCfg:
    """Build a dual tutorial robot from the selected arm and hand.

    Franka retains its preset FEP analytical solver and redundancy search.
    ``solver="ur"`` selects the analytical solver for UR5 and UR10, while
    ``solver="pytorch"`` explicitly selects numerical IK for any preset.
    UR5 and Franka default to the PGI hand; Handover explicitly selects either
    Robotiq 2F-140 or PGC-140-50. Each TCP includes the mounting rotation and an
    independently calibrated tool offset. Control-part names and downstream
    action bindings stay identical across robot choices.

    Args:
        robot_type: Arm family to mount on both sides.
        uid: Simulation robot identifier.
        urdf_name: Cache name for the assembled dual-arm URDF.
        tcp_z: Optional explicit PGI local-Z override for Python callers.
            Omission selects the fixture's handover TCP; UR10/Robotiq uses
            its separate calibrated mounting transform.
        gripper: Explicit Handover gripper selection. Each uses its full
            fixture TCP instead of the PGI ``tcp_z`` override.
        solver: UR solver selection; Franka retains its preset unless
            ``"pytorch"`` is explicitly selected.
        ur_ik_nearest_weight: Optional nearest-solution weights for UR IK.
        pytorch_num_samples: Seed count when explicitly selecting PyTorch IK.
        init_pos: Root position of the assembled robot.
        init_rot: Root xyz Euler rotation in degrees.
        left_arm_home: Optional left-arm initial configuration.
        right_arm_home: Optional right-arm initial configuration.
        hand_stiffness: Hand joint drive stiffness.
        hand_damping: Hand joint drive damping.
        hand_max_effort: Hand joint maximum effort.

    Returns:
        A dual-arm robot configuration with two matching grippers.
    """
    if gripper not in (None, "robotiq_2f_140", "pgc_140_50"):
        raise ValueError(f"Unknown dual sample gripper {gripper!r}")
    base_cfg = create_tutorial_robot_cfg(robot_type)
    if gripper is not None:
        hand_path, hand_pattern, hand_dof = (
            ("DH_PGC_140_50/DH_PGC_140_50.urdf", "finger1_joint", 2)
            if gripper == "pgc_140_50"
            else (ROBOTIQ_2F_140_URDF_PATH, ROBOTIQ_HAND_JOINT_PATTERN, 6)
        )
        old_hand_patterns = tuple(base_cfg.control_parts["eef"])
        hand_component = base_cfg.urdf_cfg.components["hand"]
        base_cfg.urdf_cfg.add_component(
            "hand",
            get_data_path(hand_path),
            hand_component["transform"],
            **hand_component.get("params", {}),
        )
        base_cfg.control_parts["eef"] = [hand_pattern]
        base_cfg.init_qpos = (
            base_cfg.init_qpos[: len(base_cfg.control_parts["arm"])] + [0.0] * hand_dof
        )
        # Remove selectors belonging to the replaced hand before adding drives.
        for field in base_cfg.joint_drive_props.__dataclass_fields__:
            rules = getattr(base_cfg.joint_drive_props, field)
            if isinstance(rules, dict):
                for pattern in old_hand_patterns:
                    rules.pop(pattern, None)
    tcp = sample_tool_tcp(
        robot_type,
        point="handover",
        tcp_z=tcp_z if robot_type != "ur10" and gripper is None else None,
        gripper=gripper,
    )
    base_solver = base_cfg.solver_cfg["arm"]
    if solver == "ur":
        base_solver.tcp = tcp
        if robot_type in {"ur5", "ur10"}:
            base_solver.ik_nearest_weight = ur_ik_nearest_weight
    else:
        base_solver = PytorchSolverCfg(
            end_link_name=base_solver.end_link_name,
            root_link_name=base_solver.root_link_name,
            tcp=tcp,
            num_samples=pytorch_num_samples,
            user_qpos_limits=base_solver.user_qpos_limits,
        )
        base_cfg.solver_cfg["arm"] = base_solver

    hand_joint_pattern = base_cfg.control_parts["eef"][0]
    for property_name, value in (
        ("stiffness", hand_stiffness),
        ("damping", hand_damping),
        ("max_effort", hand_max_effort),
    ):
        getattr(base_cfg.joint_drive_props, property_name)[hand_joint_pattern] = value

    arm_facing_rotation = make_yaw_transform(
        (0.0, 0.0, 0.0),
        math.radians(float(base_cfg.init_rot[2])),
    )
    mounts = {
        "left": make_yaw_transform((-0.3, -1.45, 0.4), np.pi / 2) @ arm_facing_rotation,
        "right": make_yaw_transform((0.3, -1.45, 0.4), np.pi / 2) @ arm_facing_rotation,
    }
    cfg = build_dual_arm_cfg(base_cfg, mounts)

    # ``build_dual_arm_cfg`` duplicates the arm component and all control
    # parts. Tutorial robots intentionally keep their gripper as a separate
    # URDF component, so mount one copy on each assembled arm as well.
    cfg.urdf_cfg.fname = urdf_name
    hand_component = base_cfg.urdf_cfg.components["hand"]
    for side in ("left", "right"):
        cfg.urdf_cfg.add_component(
            f"{side}_hand",
            hand_component["urdf_path"],
            hand_component["transform"],
            **hand_component.get("params", {}),
        )

    arm_dof = len(base_cfg.control_parts["arm"])
    base_arm_home = list(base_cfg.init_qpos[:arm_dof])
    base_hand_home = list(base_cfg.init_qpos[arm_dof:])
    if left_arm_home is None:
        left_arm_home = base_arm_home
    if right_arm_home is None:
        right_arm_home = base_arm_home
    if len(left_arm_home) != arm_dof or len(right_arm_home) != arm_dof:
        raise ValueError(
            f"Dual {robot_type} arm homes must each contain {arm_dof} joints."
        )

    cfg.uid = uid
    cfg.init_pos = list(init_pos)
    cfg.init_rot = list(init_rot)
    # DexSim traverses the two arm branches breadth-first, so their active
    # joints appear left/right interleaved even though the URDF components are
    # emitted one after the other. Match that runtime order before appending
    # the two gripper components.
    cfg.init_qpos = (
        [
            qpos
            for joint_pair in zip(left_arm_home, right_arm_home, strict=True)
            for qpos in joint_pair
        ]
        + base_hand_home
        + base_hand_home
    )
    return cfg


__all__: list[str] = []
