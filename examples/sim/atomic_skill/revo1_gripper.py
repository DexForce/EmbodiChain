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

"""A UR5 with a Revo1 right hand and a validated mesh grasp."""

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
    # One IK seed shared by all candidate pregrasps.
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
    """Load a mesh and its paired commands from a validation archive.

    Args:
        grasps: Right-hand validated.npz. Defaults to the packaged sample archive.
        candidate_id: Original generator ID. Defaults to the first validated row.
    """
    source = BrainCoRevo1Cfg.from_dict({"side": "right"})
    joints = tuple(source.control_parts["eef"])
    path = (
        Path(grasps)
        if grasps is not None
        else Path(__file__).with_name("revo1_sample.npz")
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
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or not len(vertices)
            or not np.isfinite(vertices).all()
            or triangles.ndim != 2
            or triangles.shape[1] != 3
            or not len(triangles)
            or triangles.dtype.kind not in "iu"
            or triangles.min() < 0
            or triangles.max() >= len(vertices)
        ):
            raise ValueError("Expected a valid triangle mesh in metres")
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
