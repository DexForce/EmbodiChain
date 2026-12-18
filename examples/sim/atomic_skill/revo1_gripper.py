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

"""A UR5 with a Revo1 right hand and one validated cylinder grasp."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import TYPE_CHECKING

import numpy as np

from embodichain.compute.kinematics.hand import HandFK
from embodichain.extensions.robots import URRobotCfg
from embodichain.extensions.robots.brainco.revo1 import BrainCoRevo1Cfg
from embodichain.lab.sim.atomic_skills import ControlPartCommandProfile
from embodichain.lab.sim.cfg import RobotCfg

if TYPE_CHECKING:
    from embodichain.lab.sim.objects import Robot

__all__ = ["Revo1Gripper", "load_revo1_gripper"]


# Cylinder candidate 57 from the Revo1 validation tutorial. Keep the original
# precision so the packaged example and a validated.npz replay start identically.
_OBJECT_FROM_TCP = [
    [
        -0.21669557911626608,
        0.9465278799071561,
        -0.23901464086940435,
        -0.11225303153795108,
    ],
    [
        -0.12491241828679335,
        0.21593665950211477,
        0.9683843487173949,
        -0.08506492761563954,
    ],
    [
        0.9682148076481847,
        0.23970050404939075,
        0.07144056697183165,
        -0.03173107794904616,
    ],
    [0.0, 0.0, 0.0, 1.0],
]
# Measured after the same candidate passed lift, shake and hold.
_HELD_OBJECT_FROM_TCP = [
    [
        -0.3316963016986847,
        0.8839726448059082,
        -0.3294994533061981,
        -0.09550190716981888,
    ],
    [
        -0.13511107861995697,
        0.30115896463394165,
        0.9439534544944763,
        -0.09359224140644073,
    ],
    [0.9336608648300171, 0.357624888420105, 0.019541174173355103, -0.04067598283290863],
    [0.0, 0.0, 0.0, 1.0],
]
_PREGRASP = [0.04, 1.0836748745026454, 0.025, 0.025, 0.025, 0.025]
_CONTACT = [
    0.24615161585170722,
    1.0836748745026454,
    0.3555536783411748,
    0.46361497668627594,
    0.5337411514232259,
    0.468662317304463,
]
_GRASP = [
    0.3661516158517072,
    1.0836748745026454,
    0.4605536783411748,
    0.49361497668627596,
    0.5337411514232259,
    0.468662317304463,
]


@dataclass(frozen=True, slots=True)
class Revo1Gripper:
    """Robot and grasp commands in the right hand's six active joint coordinates."""

    robot_cfg: RobotCfg
    candidate_id: int
    object_from_tcp: np.ndarray
    measured_object_from_tcp: np.ndarray
    mesh_vertices: np.ndarray
    mesh_triangles: np.ndarray
    joint_names: tuple[str, ...]
    pregrasp_qpos: np.ndarray
    contact_qpos: np.ndarray
    target_qpos: np.ndarray

    def profile(self, robot: Robot) -> ControlPartCommandProfile:
        """Bind the three finger commands in the mounted hand's control order."""
        names = [robot.joint_names[i] for i in robot.get_joint_ids("eef")]
        if sorted(names) != sorted(self.joint_names):
            raise ValueError(f"Cannot bind Revo1 commands to eef joints {names}")
        order = [self.joint_names.index(name) for name in names]
        q = robot.get_qpos()
        return ControlPartCommandProfile.joint_positions(
            open=q.new_tensor(self.pregrasp_qpos[order]),
            contact=q.new_tensor(self.contact_qpos[order]),
            grasp=q.new_tensor(self.target_qpos[order]),
        )


def _robot_cfg(source: BrainCoRevo1Cfg, pregrasp: np.ndarray) -> RobotCfg:
    hand = HandFK(source.fpath, active_names=source.control_parts["eef"])
    # UR5 IK seed 8 cm behind candidate 57 along the palm Z axis.
    arm = [-0.200686, -1.685317, -2.089106, 4.039072, -1.982624, 1.752506]
    # Align the hand's +Y finger direction with the flange's +Z. Use the same
    # mounting offset in the physical assembly and in the analytic solver.
    ee_from_palm = np.array(
        [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0.02], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    passive = [j for j in hand.full_names if j not in hand.active_names]
    cfg = URRobotCfg.from_dict(
        {
            "robot_type": "ur5",
            "uid": "ur5_revo1",
            "urdf_cfg": {
                "components": [
                    {
                        "component_type": "hand",
                        "urdf_path": source.fpath,
                        "transform": ee_from_palm,
                    }
                ]
            },
            "control_parts": {"eef": list(hand.active_names)},
            "solver_cfg": {"arm": {"tcp": ee_from_palm}},
            "root_props": {
                "fixed_base": True,
                "min_position_iters": 16,
                "min_velocity_iters": 4,
            },
            "joint_drive_props": {
                "target_mode": {
                    "arm": "position_velocity",
                    "eef": "position_velocity",
                    **{re.escape(j): "none" for j in passive},
                },
                "stiffness": {"arm": 1e5, "eef": 3.0},
                "damping": {"eef": 0.06},
                "max_effort": {"eef": 0.4},
            },
            "attrs": {
                "material_props": {"static_friction": 0.8, "dynamic_friction": 0.8}
            },
        }
    )
    # The simulator can reorder a branched hand during URDF assembly.
    cfg.init_qpos_joint_names = [*cfg.control_parts["arm"], *hand.full_names]
    cfg.init_qpos = [*arm, *hand.expand(pregrasp).tolist()]
    cfg.validate()
    return cfg


def load_revo1_gripper(
    grasps: str | Path | None = None, candidate_id: int | None = None
) -> Revo1Gripper:
    """Use the built-in cylinder grasp or select a row from a validation archive.

    Args:
        grasps: Path to a right-hand cylinder validated.npz. Defaults to the
            built-in sample, or the tutorial output if a different ID is given.
        candidate_id: Original generator ID. Defaults to the first validated row.
    """
    source = BrainCoRevo1Cfg.from_dict({"side": "right"})
    joints = tuple(source.control_parts["eef"])
    if grasps is None and candidate_id in (None, 57):
        import trimesh

        cylinder = trimesh.creation.cylinder(radius=0.022, height=0.14, sections=32)
        vertices, triangles = np.asarray(cylinder.vertices), np.asarray(cylinder.faces)
        candidate_id = 57
        pose = np.array(_OBJECT_FROM_TCP)
        held = np.array(_HELD_OBJECT_FROM_TCP)
        pregrasp, contact, target = np.array([_PREGRASP, _CONTACT, _GRASP])
    else:
        path = Path(
            grasps or "outputs/dexterous_grasps/revo1_validation/cylinder/validated.npz"
        )
        with np.load(path, allow_pickle=False) as data:
            if "measured_object_from_tcp" not in data:
                raise ValueError("Expected a validated Revo1 grasp archive")
            ids = data["candidate_ids"]
            if not len(ids):
                raise ValueError("No successful grasps in the validation archive")
            if candidate_id is None:
                candidate_id = int(ids[0])
            matches = np.flatnonzero(ids == candidate_id)
            if len(matches) != 1:
                raise ValueError(
                    f"Expected one validated grasp with ID {candidate_id}, found {len(matches)}"
                )
            row = matches[0]
            vertices, triangles = data["mesh_vertices"], data["mesh_triangles"]
            if not np.allclose(
                np.ptp(vertices, axis=0), [0.044, 0.044, 0.14], atol=1e-6
            ):
                raise ValueError("Expected the Revo1 tutorial cylinder in metres")
            names = data["joint_names"].tolist()
            if sorted(names) != sorted(joints):
                raise ValueError("Expected a Revo1 right-hand validation archive")
            order = [names.index(name) for name in joints]
            pose = data["object_from_tcp"][row]
            held = data["measured_object_from_tcp"][row]
            pregrasp = data["pregrasp_qpos"][row, order]
            contact = data["contact_qpos"][row, order]
            target = data["target_qpos"][row, order]

    return Revo1Gripper(
        robot_cfg=_robot_cfg(source, pregrasp),
        candidate_id=candidate_id,
        object_from_tcp=pose,
        measured_object_from_tcp=held,
        mesh_vertices=vertices,
        mesh_triangles=triangles,
        joint_names=joints,
        pregrasp_qpos=pregrasp,
        contact_qpos=contact,
        target_qpos=target,
    )
