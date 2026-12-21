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

"""A UR10 or UR5 with a Revo1 right hand and a validated mesh grasp."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET

import numpy as np

from embodichain.compute.kinematics.hand import HandFK
from embodichain.extensions.robots import URRobotCfg
from embodichain.extensions.robots.brainco.revo1 import BrainCoRevo1Cfg
from embodichain.lab.sim.atomic_skills import ControlPartCommandProfile
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.lab.sim.utility._gripper_setup import _hard_mimic_compliance
from examples.sim.atomic_skill.defaults import REVO1_ARMS, REVO1_NEWTON_MIMIC_SOLREF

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


def _robot_cfg(
    source: BrainCoRevo1Cfg, pregrasp: np.ndarray, robot: str, physics: str
) -> RobotCfg:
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
            "robot_type": robot,
            "uid": f"{robot}_revo1",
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
            # Match the validation rig. Only PhysX accepts compliance overrides.
            "mimic_compliance": (
                _hard_mimic_compliance(ET.parse(source.fpath).getroot())
                if physics == "default"
                else None
            ),
            "solver_cfg": {"arm": {"tcp": ee_from_palm}},
            "root_props": {
                "fixed_base": True,
                "newton_mimic_solref": (
                    REVO1_NEWTON_MIMIC_SOLREF if physics == "newton" else None
                ),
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


def _check_validation(
    path: Path, data: np.lib.npyio.NpzFile, row: int, urdf: Path
) -> None:
    """Bind the selected commands and held pose to the same physical trial."""
    records = path.with_name("trials.json")
    candidates = path.with_name("candidates.npz")
    if not records.is_file() or not candidates.is_file():
        raise ValueError("Keep trials.json and candidates.npz beside validated.npz")
    report = json.loads(records.read_text())
    if report.get("hand_urdf_sha256") != hashlib.sha256(urdf.read_bytes()).hexdigest():
        raise ValueError("Validation used a different hand URDF")
    cid = int(data["candidate_ids"][row])
    matches = [t for t in report["trials"] if t.get("candidate_id") == cid]
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous trial for candidate {cid}")
    trial = matches[0]
    if not (
        trial.get("status") == "ok"
        and trial.get("success") is True
        and trial.get("hand_support_contact") is False
        and trial.get("lift_success") is True
        and (trial.get("disturbance") or {}).get("success") is True
        and (trial.get("hold") or {}).get("success") is True
    ):
        raise ValueError(f"Candidate {cid} did not pass lift, disturbance and hold")
    with np.load(candidates, allow_pickle=False) as original:
        if any(
            not np.array_equal(data[k], original[k])
            for k in ("mesh_vertices", "mesh_triangles")
        ):
            raise ValueError("Target mesh does not match the validation run")
    if data["joint_names"].tolist() != trial.get("joint_names"):
        raise ValueError("Joint order does not match the validation run")
    hold = trial["measured"]["hold"]
    for key, expected in (
        ("object_from_palm", trial["object_from_tcp"]),
        ("object_from_tcp", trial["object_from_tcp"]),
        ("measured_object_from_tcp", hold["object_from_tcp"]),
        ("pregrasp_qpos", trial["pregrasp_qpos"]),
        ("contact_qpos", trial["contact_qpos"]),
        ("target_qpos", trial["target_qpos"]),
    ):
        value = data[key][row]
        if not np.isfinite(value).all() or not np.array_equal(value, expected):
            raise ValueError(f"Candidate {cid} has mismatched {key}")


def load_revo1_gripper(
    grasps: str | Path,
    candidate_id: int | None = None,
    *,
    robot: str = "ur10",
    physics: str = "default",
) -> Revo1Gripper:
    """Load a mesh and its paired commands from a validation archive.

    Args:
        grasps: Right-hand validated.npz beside its trials and candidate files.
        candidate_id: Original generator ID. Defaults to the first validated row.
        robot: UR arm to mount the right hand on, either ``ur10`` or ``ur5``.
        physics: Backend for the mounted hand, either ``newton`` or ``default``.

    Returns:
        A mounted hand configuration and one verified palm pose and command set.
    """
    if robot not in REVO1_ARMS:
        raise ValueError(f"Revo1 requires an arm in {REVO1_ARMS}, got {robot!r}")
    source = BrainCoRevo1Cfg.from_dict({"side": "right"})
    joints = tuple(source.control_parts["eef"])
    path = Path(grasps).expanduser()
    with np.load(path, allow_pickle=False) as data:
        if "measured_object_from_tcp" not in data or "object_from_palm" not in data:
            raise ValueError("Expected a validated Revo1 palm pose archive")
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
        _check_validation(path, data, row, Path(source.fpath))
        # The Revo1 IK tool is mounted at the palm root.
        pose = data["object_from_palm"][row]
        held = data["measured_object_from_tcp"][row]
        pregrasp = data["pregrasp_qpos"][row, order]
        contact = data["contact_qpos"][row, order]
        target = data["target_qpos"][row, order]

    return Revo1Gripper(
        robot_cfg=_robot_cfg(source, pregrasp, robot, physics),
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
