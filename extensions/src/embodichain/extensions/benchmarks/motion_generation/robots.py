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

"""Zero-simulator 5-robot kinematics, MorphIt collision spheres, and lazy Sim configs."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
import torch

from embodichain.compute.kinematics.pose_fk import KinematicModel
from embodichain.data import get_data_path
from embodichain.data.robot_asset import (
    FixedAttachment,
    RobotAssetSpec,
    freeze_robot_asset,
    load_robot_asset,
)

__all__ = [
    "BUILTIN_ROBOT_IDS",
    "BenchmarkRobot",
    "BenchmarkRobotKinematics",
    "CollisionSphereSet",
    "RobotAttachmentSpec",
    "RobotFKResult",
    "RobotSpec",
    "build_sim_robot_cfg",
    "canonical_robot_id",
    "orientation_distance_rad",
    "quat_to_rotmat",
    "resolve_benchmark_robot",
    "rotmat_to_quat",
]

_SPHERE_CATALOG_PATH = Path(__file__).parent / "data" / "collision_spheres.json"

BUILTIN_ROBOT_IDS: tuple[str, ...] = (
    "franka",
    "piper",
    "ur5",
    "tianji_left",
    "w1",
)

_ROBOT_ALIASES: dict[str, str] = {
    "franka": "franka",
    "franka_panda": "franka",
    "franka_robotiq": "franka",
    "FrankaNMG-v0": "franka",
    "piper": "piper",
    "PiperNMG-v0": "piper",
    "ur5": "ur5",
    "UR5NMG-v0": "ur5",
    "tianji_left": "tianji_left",
    "TianjiLeftNMG-v0": "tianji_left",
    "w1": "w1",
    "W1NMG-v0": "w1",
}


@dataclass(frozen=True)
class RobotAttachmentSpec:
    """Fixed URDF attachment (e.g. Robotiq 2F-140 mounted on FR3 flange)."""

    urdf: str
    parent_link: str
    joint_name: str
    position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpy_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class RobotSpec:
    """Declarative robot kinematics & default motion-budget specification."""

    id: str
    urdf: str
    joint_names: tuple[str, ...]
    tcp_link: str
    velocity_limit_rad_s: tuple[float, ...]
    acceleration_limit_rad_s2: tuple[float, ...]
    control_dt_s: float = 0.05
    workspace_scale_m: float = 1.0
    policy_reference_link: str | None = None
    tcp_offset: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    policy_reference_offset: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    default_joint_positions: tuple[tuple[str, float], ...] = ()
    attachments: tuple[RobotAttachmentSpec, ...] = ()


_BUILTIN_SPECS: dict[str, RobotSpec] = {
    "franka": RobotSpec(
        id="franka",
        urdf="embodichain://Franka/Panda/Panda.urdf",
        joint_names=tuple(f"fr3_joint{i}" for i in range(1, 8)),
        tcp_link="fr3_link8",
        tcp_offset=(
            0.0,
            0.0,
            0.2,
            0.0,
            0.0,
            0.7071067811865475,
            0.7071067811865476,
        ),
        velocity_limit_rad_s=(2.0,) * 7,
        acceleration_limit_rad_s2=(4.0,) * 7,
        attachments=(
            RobotAttachmentSpec(
                urdf="embodichain://Robotiq/robotiq_arg2f_140/robotiq_arg2f_140.urdf",
                parent_link="fr3_link8",
                joint_name="nmg_robotiq_mount",
            ),
        ),
    ),
    "piper": RobotSpec(
        id="piper",
        urdf="embodichain://CobotMagicArm/CobotMagicWithGripperV100.urdf",
        joint_names=tuple(f"joint{i}" for i in range(1, 7)),
        tcp_link="gripper_base",
        tcp_offset=(0.0, 0.0, 0.143, 0.0, 0.0, 1.0, 0.0),
        velocity_limit_rad_s=(2.0,) * 6,
        acceleration_limit_rad_s2=(4.0,) * 6,
    ),
    "ur5": RobotSpec(
        id="ur5",
        urdf="embodichain://UniversalRobots/UR5/UR5.urdf",
        joint_names=tuple(f"joint{i}" for i in range(1, 7)),
        tcp_link="ee_link",
        velocity_limit_rad_s=(2.0,) * 6,
        acceleration_limit_rad_s2=(4.0,) * 6,
    ),
    "tianji_left": RobotSpec(
        id="tianji_left",
        urdf="embodichain://TianjiMarvin/robot_acd.urdf",
        joint_names=(
            "SHOULDER_PITCH_L_J1",
            "SHOULDER_ROLL_L_J2",
            "ELBOW_PITCH_L_J3",
            "ELBOW_YAW_L_J4",
            "WRIST_PITCH_L_J5",
            "WRIST_YAW_L_J6",
            "WRIST_ROLL_L_J7",
        ),
        tcp_link="left_ee",
        velocity_limit_rad_s=(2.0,) * 7,
        acceleration_limit_rad_s2=(4.0,) * 7,
    ),
    "w1": RobotSpec(
        id="w1",
        urdf="embodichain://DexforceW1LeftArmV021/left_arm.urdf",
        joint_names=tuple(f"LEFT_J{i}" for i in range(1, 8)),
        tcp_link="left_ee",
        velocity_limit_rad_s=(0.8726646259971648,) * 7,
        acceleration_limit_rad_s2=(2.0,) * 7,
    ),
}


@dataclass(frozen=True)
class CollisionSphereSet:
    """Calibrated MorphIt link sphere decomposition and self-collision pair indices."""

    frame_indices: tuple[int, ...]
    centers_m: tuple[tuple[float, float, float], ...]
    radii_m: tuple[float, ...]
    pair_indices: tuple[tuple[int, int], ...]

    @property
    def num_spheres(self) -> int:
        return len(self.radii_m)

    @property
    def num_pairs(self) -> int:
        return len(self.pair_indices)


@dataclass(frozen=True)
class BenchmarkRobot:
    """Resolved robot kinematics, limits, asset digest, and MorphIt spheres."""

    robot_id: str
    spec: RobotSpec
    asset: RobotAssetSpec
    joint_names: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    velocity_limit_rad_s: tuple[float, ...]
    acceleration_limit_rad_s2: tuple[float, ...]
    control_dt_s: float
    workspace_scale_m: float
    tcp_link: str
    policy_reference_link: str
    tcp_offset: tuple[float, ...]
    policy_reference_offset: tuple[float, ...]
    full_joint_names: tuple[str, ...]
    controlled_joint_indices: tuple[int, ...]
    default_joint_position: tuple[float, ...]
    kinematic_chain: tuple[tuple[float, ...], ...]
    collision_spheres: CollisionSphereSet
    reach_radius_bound_m: float

    @property
    def dof(self) -> int:
        return len(self.joint_names)

    def kinematics(
        self,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> BenchmarkRobotKinematics:
        return _cached_kinematics(self.robot_id, str(torch.device(device)), dtype, self)


@dataclass(frozen=True)
class RobotFKResult:
    """Batched serial-chain FK outputs in the robot policy reference frame."""

    tcp_position: torch.Tensor  # (..., 3)
    tcp_quaternion: torch.Tensor  # (..., 4) xyzw
    tcp_matrix: torch.Tensor  # (..., 4, 4)
    frame_positions: torch.Tensor  # (..., dof + 1, 3)
    frame_rotations: torch.Tensor  # (..., dof + 1, 3, 3)


def canonical_robot_id(robot_id: str) -> str:
    """Map legacy env or embodiment aliases onto canonical builtin robot IDs."""
    if robot_id in _ROBOT_ALIASES:
        return _ROBOT_ALIASES[robot_id]
    raise ValueError(
        f"Unknown robot_id {robot_id!r}; supported: {sorted(_ROBOT_ALIASES)}"
    )


def _resolve_asset_locator(locator: str) -> str:
    if locator.startswith("embodichain://"):
        return str(
            Path(get_data_path(locator.removeprefix("embodichain://"))).resolve(
                strict=True
            )
        )
    return str(Path(locator).resolve(strict=True))


def _joint_endpoint(node: ET.Element, tag: str) -> str:
    child = node.find(tag)
    if child is None or "link" not in child.attrib:
        raise ValueError("Robot asset joints require parent and child links")
    return child.attrib["link"]


def _ancestor_joints(
    link: str, joints: dict[str, ET.Element], by_child: dict[str, str]
) -> set[str]:
    chain: set[str] = set()
    while link in by_child:
        name = by_child[link]
        chain.add(name)
        link = _joint_endpoint(joints[name], "parent")
    return chain


def _compose_pose64(
    a_pos: tuple[float, float, float],
    a_quat: tuple[float, float, float, float],
    b_pos: tuple[float, float, float],
    b_quat: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    ax, ay, az, aw = a_quat
    bx, by, bz = b_pos
    tx = 2.0 * (ay * bz - az * by)
    ty = 2.0 * (az * bx - ax * bz)
    tz = 2.0 * (ax * by - ay * bx)
    rx = bx + aw * tx + (ay * tz - az * ty)
    ry = by + aw * ty + (az * tx - ax * tz)
    rz = bz + aw * tz + (ax * ty - ay * tx)
    pos = (a_pos[0] + rx, a_pos[1] + ry, a_pos[2] + rz)

    qbx, qby, qbz, qbw = b_quat
    qx = aw * qbx + qbw * ax + (ay * qbz - az * qby)
    qy = aw * qby + qbw * ay + (az * qbx - ax * qbz)
    qz = aw * qbz + qbw * az + (ax * qby - ay * qbx)
    qw = aw * qbw - (ax * qbx + ay * qby + az * qbz)
    qnorm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    return pos, (qx / qnorm, qy / qnorm, qz / qnorm, qw / qnorm)


def _extract_serial_kinematic_chain(
    urdf_xml: str,
    full_names: tuple[str, ...],
    default_q: tuple[float, ...],
    controlled_indices: tuple[int, ...],
    policy_reference_link: str,
    policy_reference_offset: tuple[float, ...],
    tcp_link: str,
    tcp_offset: tuple[float, ...],
) -> tuple[tuple[float, ...], ...]:
    model = KinematicModel.from_urdf(urdf_xml, full_names)
    poses_pos: list[tuple[float, float, float]] = [
        (model.origins[0][0], model.origins[0][1], model.origins[0][2])
    ]
    poses_quat: list[tuple[float, float, float, float]] = [
        (
            model.origins[0][3],
            model.origins[0][4],
            model.origins[0][5],
            model.origins[0][6],
        )
    ]
    for idx in range(1, len(model.link_names)):
        orig = model.origins[idx]
        rel_p = (orig[0], orig[1], orig[2])
        rel_q = (orig[3], orig[4], orig[5], orig[6])
        kind = model.joint_types[idx]
        if kind:
            val = default_q[model.joint_indices[idx]]
            ax, ay, az = model.axes[idx]
            if kind == 1:
                s, c = math.sin(0.5 * val), math.cos(0.5 * val)
                rel_p, rel_q = _compose_pose64(
                    rel_p, rel_q, (0.0, 0.0, 0.0), (s * ax, s * ay, s * az, c)
                )
            else:
                rel_p, rel_q = _compose_pose64(
                    rel_p, rel_q, (val * ax, val * ay, val * az), (0.0, 0.0, 0.0, 1.0)
                )
        p_pos, p_quat = _compose_pose64(
            poses_pos[model.parents[idx]], poses_quat[model.parents[idx]], rel_p, rel_q
        )
        poses_pos.append(p_pos)
        poses_quat.append(p_quat)

    ref_idx = model.link_names.index(policy_reference_link)
    ref_p, ref_q = _compose_pose64(
        poses_pos[ref_idx],
        poses_quat[ref_idx],
        (
            policy_reference_offset[0],
            policy_reference_offset[1],
            policy_reference_offset[2],
        ),
        (
            policy_reference_offset[3],
            policy_reference_offset[4],
            policy_reference_offset[5],
            policy_reference_offset[6],
        ),
    )
    inv_ref_q = (-ref_q[0], -ref_q[1], -ref_q[2], ref_q[3])
    rot_ref_p, _ = _compose_pose64(
        (0.0, 0.0, 0.0), inv_ref_q, ref_p, (0.0, 0.0, 0.0, 1.0)
    )
    acc_p = (-rot_ref_p[0], -rot_ref_p[1], -rot_ref_p[2])
    acc_q = inv_ref_q

    tcp_idx = model.link_names.index(tcp_link)
    chain_links: list[int] = []
    cur = tcp_idx
    while cur != 0:
        chain_links.append(cur)
        cur = model.parents[cur]
    chain_links.reverse()

    full_to_ctrl = {
        full_idx: ctrl_idx for ctrl_idx, full_idx in enumerate(controlled_indices)
    }
    segments: list[tuple[float, ...]] = []
    for link_idx in chain_links:
        orig = model.origins[link_idx]
        acc_p, acc_q = _compose_pose64(
            acc_p,
            acc_q,
            (orig[0], orig[1], orig[2]),
            (orig[3], orig[4], orig[5], orig[6]),
        )
        kind = model.joint_types[link_idx]
        j_idx = model.joint_indices[link_idx]
        if kind and j_idx in full_to_ctrl:
            ax, ay, az = model.axes[link_idx]
            segments.append(
                (*acc_p, *acc_q, ax, ay, az, float(kind), float(full_to_ctrl[j_idx]))
            )
            acc_p = (0.0, 0.0, 0.0)
            acc_q = (0.0, 0.0, 0.0, 1.0)
        elif kind:
            val = default_q[j_idx]
            ax, ay, az = model.axes[link_idx]
            if kind == 1:
                s, c = math.sin(0.5 * val), math.cos(0.5 * val)
                acc_p, acc_q = _compose_pose64(
                    acc_p, acc_q, (0.0, 0.0, 0.0), (s * ax, s * ay, s * az, c)
                )
            else:
                acc_p, acc_q = _compose_pose64(
                    acc_p, acc_q, (val * ax, val * ay, val * az), (0.0, 0.0, 0.0, 1.0)
                )

    end_p, end_q = _compose_pose64(
        acc_p,
        acc_q,
        (tcp_offset[0], tcp_offset[1], tcp_offset[2]),
        (tcp_offset[3], tcp_offset[4], tcp_offset[5], tcp_offset[6]),
    )
    segments.append((*end_p, *end_q, 0.0, 0.0, 0.0, 0.0, -1.0))
    return tuple(segments)


def _collision_binding_sha256(
    asset_sha256: str,
    policy_reference_link: str,
    policy_reference_offset: tuple[float, ...],
    kinematic_chain: tuple[tuple[float, ...], ...],
    lower: tuple[float, ...],
    upper: tuple[float, ...],
) -> str:
    payload = {
        "asset_sha256": asset_sha256,
        "policy_reference_link": policy_reference_link,
        "policy_reference_offset": [
            round(float(v), 9) for v in policy_reference_offset
        ],
        "kinematic_chain": [
            [round(float(v), 9) for v in row] for row in kinematic_chain
        ],
        "lower": [round(float(v), 9) for v in lower],
        "upper": [round(float(v), 9) for v in upper],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=1)
def _load_sphere_catalog() -> (
    tuple[dict[str, CollisionSphereSet], dict[str, CollisionSphereSet]]
):
    if not _SPHERE_CATALOG_PATH.is_file():
        return {}, {}
    data = json.loads(_SPHERE_CATALOG_PATH.read_text(encoding="utf-8"))
    entries = data.get("entries", {}) if isinstance(data, dict) else {}
    by_hash: dict[str, CollisionSphereSet] = {}
    by_robot: dict[str, CollisionSphereSet] = {}
    for digest, item in entries.items():
        if not isinstance(item, dict):
            continue
        spheres = CollisionSphereSet(
            frame_indices=tuple(int(i) for i in item["frame_indices"]),
            centers_m=tuple(
                (float(c[0]), float(c[1]), float(c[2])) for c in item["centers_m"]
            ),
            radii_m=tuple(float(r) for r in item["radii_m"]),
            pair_indices=tuple((int(p[0]), int(p[1])) for p in item["pair_indices"]),
        )
        by_hash[str(digest)] = spheres
        if "robot_id" in item and str(item["robot_id"]):
            by_robot[str(item["robot_id"])] = spheres
    return by_hash, by_robot


@lru_cache(maxsize=16)
def resolve_benchmark_robot(robot: str | RobotSpec) -> BenchmarkRobot:
    """Resolve a builtin robot ID/alias or custom ``RobotSpec`` without constructing a simulator."""
    if isinstance(robot, str):
        cid = canonical_robot_id(robot)
        spec = _BUILTIN_SPECS[cid]
    elif isinstance(robot, RobotSpec):
        spec = robot
    else:
        raise TypeError(f"Expected robot ID string or RobotSpec, got {type(robot)!r}")

    urdf_path = _resolve_asset_locator(spec.urdf)
    asset = load_robot_asset(
        urdf_path,
        attachments=tuple(
            FixedAttachment(
                _resolve_asset_locator(att.urdf),
                att.parent_link,
                att.joint_name,
                att.position_m,
                att.rpy_rad,
            )
            for att in spec.attachments
        ),
    )
    xml = ET.fromstring(asset.urdf_xml)
    joints = {node.attrib["name"]: node for node in xml.findall("joint")}
    by_child = {_joint_endpoint(node, "child"): name for name, node in joints.items()}

    controlled = set(spec.joint_names)
    reference = spec.policy_reference_link or asset.root_link
    tcp_chain = _ancestor_joints(spec.tcp_link, joints, by_child)

    lower: list[float] = []
    upper: list[float] = []
    urdf_vel: list[float] = []
    for name in spec.joint_names:
        node = joints[name]
        limit = node.find("limit")
        if limit is None or "lower" not in limit.attrib or "upper" not in limit.attrib:
            raise ValueError(f"Controlled joint {name} lacks lower/upper limits")
        lower.append(float(limit.attrib["lower"]))
        upper.append(float(limit.attrib["upper"]))
        raw_v = limit.attrib.get("velocity")
        urdf_vel.append(float(raw_v) if raw_v is not None else math.inf)

    effective_vel = tuple(
        min(v_cfg, v_cap)
        for v_cfg, v_cap in zip(spec.velocity_limit_rad_s, urdf_vel, strict=True)
    )

    defaults = dict(spec.default_joint_positions)
    freeze: dict[str, float] = {}
    for name, node in joints.items():
        if node.find("mimic") is None:
            continue
        leader = name
        visited: set[str] = set()
        while (mimic := joints[leader].find("mimic")) is not None:
            visited.add(leader)
            leader = mimic.attrib["joint"]
        if leader not in tcp_chain and leader not in controlled:
            freeze[leader] = defaults.get(leader, 0.0)
            freeze.update((f, defaults[f]) for f in visited if f in defaults)

    asset = freeze_robot_asset(asset, freeze)
    full_names = asset.movable_joint_names
    default_q = tuple(defaults.get(name, 0.0) for name in full_names)
    controlled_indices = tuple(full_names.index(name) for name in spec.joint_names)

    kinematic_chain = _extract_serial_kinematic_chain(
        asset.urdf_xml,
        full_names,
        default_q,
        controlled_indices,
        reference,
        spec.policy_reference_offset,
        spec.tcp_link,
        spec.tcp_offset,
    )

    lower_t = tuple(lower)
    upper_t = tuple(upper)
    binding_hash = _collision_binding_sha256(
        asset.sha256,
        reference,
        spec.policy_reference_offset,
        kinematic_chain,
        lower_t,
        upper_t,
    )
    by_hash, by_robot = _load_sphere_catalog()
    spheres = by_hash.get(binding_hash) or by_robot.get(spec.id)
    if spheres is None:
        spheres = CollisionSphereSet((), (), (), ())

    # Conservative geometric upper bound on ||tcp_position|| in policy reference frame:
    # sum of link translation norms along the chain (triangle inequality).
    reach_bound = sum(math.hypot(seg[0], seg[1], seg[2]) for seg in kinematic_chain)

    return BenchmarkRobot(
        robot_id=spec.id,
        spec=spec,
        asset=asset,
        joint_names=spec.joint_names,
        lower=lower_t,
        upper=upper_t,
        velocity_limit_rad_s=effective_vel,
        acceleration_limit_rad_s2=spec.acceleration_limit_rad_s2,
        control_dt_s=spec.control_dt_s,
        workspace_scale_m=spec.workspace_scale_m,
        tcp_link=spec.tcp_link,
        policy_reference_link=reference,
        tcp_offset=spec.tcp_offset,
        policy_reference_offset=spec.policy_reference_offset,
        full_joint_names=full_names,
        controlled_joint_indices=controlled_indices,
        default_joint_position=default_q,
        kinematic_chain=kinematic_chain,
        collision_spheres=spheres,
        reach_radius_bound_m=reach_bound,
    )


def quat_to_rotmat(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Convert ``(..., 4)`` unit xyzw quaternions to ``(..., 3, 3)`` rotation matrices."""
    q = quat_xyzw / quat_xyzw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    x, y, z, w = q.unbind(-1)
    return torch.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ),
        dim=-1,
    ).unflatten(-1, (3, 3))


def rotmat_to_quat(rot: torch.Tensor) -> torch.Tensor:
    """Convert ``(..., 3, 3)`` rotation matrices to canonical ``(..., 4)`` xyzw quaternions."""
    r00, r01, r02 = rot[..., 0, 0], rot[..., 0, 1], rot[..., 0, 2]
    r10, r11, r12 = rot[..., 1, 0], rot[..., 1, 1], rot[..., 1, 2]
    r20, r21, r22 = rot[..., 2, 0], rot[..., 2, 1], rot[..., 2, 2]

    t0 = 1.0 + r00 - r11 - r22
    t1 = 1.0 - r00 + r11 - r22
    t2 = 1.0 - r00 - r11 + r22
    t3 = 1.0 + r00 + r11 + r22

    c0 = torch.stack((t0, r10 + r01, r02 + r20, r21 - r12), dim=-1)
    c1 = torch.stack((r10 + r01, t1, r21 + r12, r02 - r20), dim=-1)
    c2 = torch.stack((r02 + r20, r21 + r12, t2, r10 - r01), dim=-1)
    c3 = torch.stack((r21 - r12, r02 - r20, r10 - r01, t3), dim=-1)

    candidates = torch.stack((c0, c1, c2, c3), dim=-2)
    scores = torch.stack((t0, t1, t2, t3), dim=-1)
    best = (
        scores.argmax(dim=-1, keepdim=True).unsqueeze(-1).expand(*rot.shape[:-2], 1, 4)
    )
    q = candidates.gather(-2, best).squeeze(-2)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    sign = torch.where(q[..., 3:4] >= 0.0, 1.0, -1.0)
    return q * sign


def orientation_distance_rad(
    q1_xyzw: torch.Tensor, q2_xyzw: torch.Tensor
) -> torch.Tensor:
    """Numerically exact SO(3) geodesic angle [rad] for ``(..., 4)`` xyzw quaternions."""
    a = q1_xyzw / q1_xyzw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    b = q2_xyzw / q2_xyzw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    sign = torch.where((a * b).sum(dim=-1, keepdim=True) >= 0.0, 1.0, -1.0)
    aligned = b * sign
    diff = torch.linalg.vector_norm(a - aligned, dim=-1)
    total = torch.linalg.vector_norm(a + aligned, dim=-1)
    return 4.0 * torch.atan2(diff, total)


class BenchmarkRobotKinematics:
    """Batched analytical Rodrigues serial-chain FK + MorphIt sphere tensors."""

    def __init__(
        self,
        robot: BenchmarkRobot,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.robot = robot
        self.device = torch.device(device)
        self.dtype = dtype
        dof = robot.dof
        rows = torch.tensor(
            robot.kinematic_chain, dtype=torch.float64, device=self.device
        )
        step_pos = rows[:dof, :3]
        step_rot = quat_to_rotmat(rows[:dof, 3:7])
        axis = rows[:dof, 7:10]
        axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        outer = axis.unsqueeze(-1) * axis.unsqueeze(-2)
        eye3 = torch.eye(3, dtype=torch.float64, device=self.device)
        i_minus = eye3.unsqueeze(0) - outer
        ax, ay, az = axis.unbind(-1)
        z0 = torch.zeros_like(ax)
        skew = torch.stack((z0, -az, ay, az, z0, -ax, -ay, ax, z0), dim=-1).unflatten(
            -1, (3, 3)
        )
        is_pris = (rows[:dof, 10:11] == 2.0).to(torch.float64)
        ctrl_order = torch.tensor(
            [int(round(float(v))) for v in rows[:dof, 11].tolist()],
            dtype=torch.int64,
            device=self.device,
        )
        end_pos = rows[dof, :3]
        end_rot = quat_to_rotmat(rows[dof, 3:7])

        self.step_pos = step_pos.to(dtype)
        self.step_rot = step_rot.to(dtype)
        self.step_axis = axis.to(dtype)
        self.axis_outer = outer.to(dtype)
        self.axis_i_minus_outer = i_minus.to(dtype)
        self.axis_skew = skew.to(dtype)
        self.is_prismatic = is_pris.to(dtype)
        self._is_prismatic_flags: tuple[bool, ...] = tuple(
            float(v) > 0.5 for v in is_pris[:, 0].detach().cpu().tolist()
        )
        self.ctrl_order = ctrl_order
        inv_order = [0] * dof
        for chain_i, ctrl_j in enumerate(ctrl_order.detach().cpu().tolist()):
            inv_order[int(ctrl_j)] = chain_i
        self.inv_ctrl_order = torch.tensor(
            inv_order, dtype=torch.int64, device=self.device
        )
        self._compiled_core: Any = None
        self._use_compiled: bool = False
        self.end_pos = end_pos.to(dtype)
        self.end_rot = end_rot.to(dtype)
        self.lower = torch.tensor(robot.lower, dtype=dtype, device=self.device)
        self.upper = torch.tensor(robot.upper, dtype=dtype, device=self.device)

        spheres = robot.collision_spheres
        if spheres.num_spheres > 0:
            self.sphere_frame = torch.tensor(
                spheres.frame_indices, dtype=torch.int64, device=self.device
            )
            self.sphere_center = torch.tensor(
                spheres.centers_m, dtype=dtype, device=self.device
            )
            self.sphere_radius = torch.tensor(
                spheres.radii_m, dtype=dtype, device=self.device
            )
        else:
            self.sphere_frame = torch.empty((0,), dtype=torch.int64, device=self.device)
            self.sphere_center = torch.empty((0, 3), dtype=dtype, device=self.device)
            self.sphere_radius = torch.empty((0,), dtype=dtype, device=self.device)

        if spheres.num_pairs > 0:
            pairs = torch.tensor(
                spheres.pair_indices, dtype=torch.int64, device=self.device
            )
            self.pair_idx_a = pairs[:, 0].contiguous()
            self.pair_idx_b = pairs[:, 1].contiguous()
            self.pair_radii_sum = self.sphere_radius.index_select(
                0, self.pair_idx_a
            ) + self.sphere_radius.index_select(0, self.pair_idx_b)
        else:
            self.pair_idx_a = torch.empty((0,), dtype=torch.int64, device=self.device)
            self.pair_idx_b = torch.empty((0,), dtype=torch.int64, device=self.device)
            self.pair_radii_sum = torch.empty((0,), dtype=dtype, device=self.device)

    def _forward_flat(self, q_flat: torch.Tensor) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        dof = self.robot.dof
        n = q_flat.shape[0]
        q_chain = q_flat.index_select(1, self.ctrl_order)

        cur_p = q_flat.new_zeros((n, 3))
        cur_r = (
            torch.eye(3, dtype=self.dtype, device=self.device)
            .unsqueeze(0)
            .expand(n, 3, 3)
            .clone()
        )
        frame_p = [cur_p]
        frame_r = [cur_r]

        cos_q = torch.cos(q_chain)
        sin_q = torch.sin(q_chain)

        for i in range(dof):
            sp = self.step_pos[i]
            sr = self.step_rot[i]
            cur_p = cur_p + torch.matmul(cur_r, sp)
            cur_r = torch.matmul(cur_r, sr)

            if self._is_prismatic_flags[i]:
                qi = q_chain[:, i : i + 1]
                ax_w = torch.matmul(cur_r, self.step_axis[i])
                cur_p = cur_p + qi * ax_w
            else:
                ci = cos_q[:, i].view(n, 1, 1)
                si = sin_q[:, i].view(n, 1, 1)
                r_joint = (
                    self.axis_outer[i].unsqueeze(0)
                    + ci * self.axis_i_minus_outer[i].unsqueeze(0)
                    + si * self.axis_skew[i].unsqueeze(0)
                )
                cur_r = torch.matmul(cur_r, r_joint)
            frame_p.append(cur_p)
            frame_r.append(cur_r)

        tcp_p = cur_p + torch.matmul(cur_r, self.end_pos)
        tcp_r = torch.matmul(cur_r, self.end_rot)
        tcp_q = rotmat_to_quat(tcp_r)

        tcp_mat = q_flat.new_zeros((n, 4, 4))
        tcp_mat[:, :3, :3] = tcp_r
        tcp_mat[:, :3, 3] = tcp_p
        tcp_mat[:, 3, 3] = 1.0

        fp_flat = torch.stack(frame_p, dim=1)
        fr_flat = torch.stack(frame_r, dim=1)
        return tcp_p, tcp_q, tcp_mat, fp_flat, fr_flat

    def set_use_compiled(self, enabled: bool) -> None:
        """Toggle whether forward() dispatches to the compiled kernel when available."""
        self._use_compiled = bool(enabled) and (self._compiled_core is not None)

    def enable_compile(self, *, warmup_batch_size: int = 16) -> None:
        """Opt-in TorchInductor fusion for fixed-DOF batched FK with pre-warmed shapes."""
        if self._compiled_core is not None:
            self._use_compiled = True
            return
        try:
            import dexsim.utility  # noqa: F401
        except ImportError:
            pass
        self._compiled_core = torch.compile(self._forward_flat, dynamic=True)
        with torch.no_grad():
            for n_warm in (max(1, warmup_batch_size), max(2, warmup_batch_size * 4)):
                dummy = torch.zeros(
                    (n_warm, self.robot.dof), dtype=self.dtype, device=self.device
                )
                _ = self._compiled_core(dummy)
        self._use_compiled = True
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def forward(self, joint_position: torch.Tensor) -> RobotFKResult:
        """Evaluate TCP pose & all serial link frames for ``(..., D)`` joint tensor."""
        dof = self.robot.dof
        if joint_position.shape[-1] != dof:
            raise ValueError(
                f"Expected trailing DOF {dof}, got shape {tuple(joint_position.shape)}"
            )
        q_in = joint_position.to(device=self.device, dtype=self.dtype)
        lead_shape = q_in.shape[:-1]
        q_flat = q_in.reshape(-1, dof)
        core = (
            self._compiled_core
            if (
                self._use_compiled
                and self._compiled_core is not None
                and not q_flat.requires_grad
            )
            else self._forward_flat
        )
        tcp_p, tcp_q, tcp_mat, fp_flat, fr_flat = core(q_flat)
        return RobotFKResult(
            tcp_position=tcp_p.reshape(*lead_shape, 3),
            tcp_quaternion=tcp_q.reshape(*lead_shape, 4),
            tcp_matrix=tcp_mat.reshape(*lead_shape, 4, 4),
            frame_positions=fp_flat.reshape(*lead_shape, dof + 1, 3),
            frame_rotations=fr_flat.reshape(*lead_shape, dof + 1, 3, 3),
        )

    def spatial_jacobian(
        self,
        joint_position: torch.Tensor,
        *,
        fk: RobotFKResult | None = None,
    ) -> tuple[RobotFKResult, torch.Tensor]:
        """Return ``(fk, J_spatial)`` with analytical ``(..., 6, D)`` geometric Jacobian."""
        fk_res = self.forward(joint_position) if fk is None else fk
        dof = self.robot.dof
        f_pos = fk_res.frame_positions[..., 1:, :]
        f_rot = fk_res.frame_rotations[..., 1:, :, :]
        axes_w = torch.matmul(f_rot, self.step_axis.unsqueeze(-1)).squeeze(-1)
        r_arm = fk_res.tcp_position.unsqueeze(-2) - f_pos
        jv_rev = torch.linalg.cross(axes_w, r_arm, dim=-1)
        pris_mask = self.is_prismatic.view(*([1] * (f_pos.ndim - 2)), dof, 1) > 0.5
        jv_chain = torch.where(pris_mask, axes_w, jv_rev)
        jw_chain = torch.where(pris_mask, torch.zeros_like(axes_w), axes_w)
        j_chain = torch.cat((jv_chain, jw_chain), dim=-1).transpose(-1, -2)
        j_ctrl = j_chain.index_select(-1, self.inv_ctrl_order)
        return fk_res, j_ctrl

    def forward_tcp_matrix(self, joint_position: torch.Tensor) -> torch.Tensor:
        """Return ``(..., 4, 4)`` TCP homogeneous transform in policy reference frame."""
        return self.forward(joint_position).tcp_matrix


@lru_cache(maxsize=32)
def _cached_kinematics(
    robot_id: str,
    device_str: str,
    dtype: torch.dtype,
    robot: BenchmarkRobot,
) -> BenchmarkRobotKinematics:
    return BenchmarkRobotKinematics(robot, device=device_str, dtype=dtype)


def build_sim_robot_cfg(robot: BenchmarkRobot) -> Any:
    """Lazily construct a headless SimulationManager ``RobotCfg`` aligned with ``robot`` TCP.

    Only called when a simulator-backed baseline such as ``cuRobo`` is selected.
    """
    from embodichain.extensions.robots import (
        CobotMagicCfg,
        DexforceW1Cfg,
        FrankaCfg,
        TianjiMarvinCfg,
        URRobotCfg,
    )
    from embodichain.lab.sim.cfg import ArticulationRootPropertiesCfg, RobotCfg, URDFCfg
    from embodichain.lab.sim.motion.solvers import PytorchSolverCfg
    from embodichain.utils.math import xyz_quat_to_4x4_matrix

    tcp_mat = (
        xyz_quat_to_4x4_matrix(torch.tensor([robot.tcp_offset], dtype=torch.float64))[0]
        .numpy()
        .copy()
    )
    has_offset = not np.allclose(tcp_mat, np.eye(4), atol=1e-9)
    end_link = robot.tcp_link

    def _attach_tcp_sensor(urdf_cfg: Any, frame_name: str) -> str:
        xml = ET.Element("robot", name=frame_name)
        ET.SubElement(xml, "link", name=frame_name)
        joint = ET.SubElement(
            xml, "joint", name=f"{robot.tcp_link}_to_{frame_name}", type="fixed"
        )
        ET.SubElement(joint, "parent", link=robot.tcp_link)
        ET.SubElement(joint, "child", link=frame_name)
        payload = ET.tostring(xml, encoding="utf-8", xml_declaration=True)
        digest = hashlib.sha256(payload).hexdigest()[:12]
        sensor_dir = (
            Path.home()
            / ".cache"
            / "embodichain"
            / "benchmarks"
            / "motion_generation"
            / "sensors"
        )
        sensor_dir.mkdir(parents=True, exist_ok=True)
        path = sensor_dir / f"{frame_name}_{digest}.urdf"
        if not path.is_file():
            path.write_bytes(payload)
        urdf_cfg.add_sensor(
            frame_name,
            sensor_source=str(path),
            parent_component="arm",
            parent_link=robot.tcp_link,
            transform=tcp_mat,
        )
        return frame_name

    rid = robot.robot_id
    if rid == "franka":
        cfg = FrankaCfg.from_dict({"arm_model": "fr3"})
        cfg.uid = "bench_franka"
        if robot.spec.attachments:
            att = robot.spec.attachments[0]
            cfg.urdf_cfg.add_component(
                "hand", _resolve_asset_locator(att.urdf), np.eye(4)
            )
            cfg.init_qpos = [*cfg.init_qpos[:7], *([0.0] * 6)]
        if has_offset:
            end_link = _attach_tcp_sensor(cfg.urdf_cfg, "bench_franka_tcp")
        cfg.articulation_props = ArticulationRootPropertiesCfg(fixed_base=True)
        cfg.solver_cfg = {
            "arm": PytorchSolverCfg(
                root_link_name=robot.policy_reference_link,
                end_link_name=end_link,
                tcp=np.eye(4).tolist(),
                num_samples=16,
            )
        }
        return cfg

    if rid == "piper":
        cfg = RobotCfg()
        cfg.uid = "bench_piper"
        urdf_path = _resolve_asset_locator(robot.spec.urdf)
        cfg.urdf_cfg = URDFCfg(
            fname="bench_piper_gripper",
            force_assembly=False,
            components=[
                {
                    "component_type": "arm",
                    "urdf_path": urdf_path,
                    "transform": np.eye(4),
                }
            ],
        )
        if has_offset:
            end_link = _attach_tcp_sensor(cfg.urdf_cfg, "bench_piper_tcp")
        assembled = cfg.urdf_cfg.assemble_urdf()
        cfg.urdf_cfg = URDFCfg(
            components=[
                {
                    "component_type": "arm",
                    "urdf_path": assembled,
                    "transform": np.eye(4),
                }
            ]
        )
        native = CobotMagicCfg.from_dict({})
        cfg.control_parts = {
            "arm": list(robot.joint_names),
            "eef": ["joint7", "joint8"],
        }
        cfg.init_qpos = [0.0, 1.0, -1.2, 0.0, 0.6, 0.0, 0.05, 0.05]
        cfg.attrs = native.attrs
        cfg.root_props = native.root_props
        cfg.root_props.fixed_base = True
        cfg.solver_cfg = {
            "arm": PytorchSolverCfg(
                root_link_name=robot.policy_reference_link,
                end_link_name=end_link,
                tcp=np.eye(4).tolist(),
                num_samples=16,
            )
        }
        return cfg

    if rid == "ur5":
        cfg = URRobotCfg.from_dict({"uid": "bench_ur5", "robot_type": "ur5"})
        cfg.solver_cfg = {
            "arm": PytorchSolverCfg(
                root_link_name=robot.policy_reference_link,
                end_link_name=robot.tcp_link,
                tcp=tcp_mat.tolist(),
                num_samples=16,
            )
        }
        return cfg

    if rid == "tianji_left":
        cfg = TianjiMarvinCfg.from_dict({"uid": "bench_tianji_left"})
        cfg.control_parts["arm"] = list(robot.joint_names)
        cfg.solver_cfg["arm"] = PytorchSolverCfg(
            root_link_name=robot.policy_reference_link,
            end_link_name=robot.tcp_link,
            tcp=tcp_mat.tolist(),
            num_samples=16,
        )
        return cfg

    if rid == "w1":
        cfg = DexforceW1Cfg.from_dict({"uid": "bench_w1"})
        cfg.control_parts["arm"] = list(robot.joint_names)
        cfg.solver_cfg["arm"] = PytorchSolverCfg(
            root_link_name=robot.policy_reference_link,
            end_link_name=robot.tcp_link,
            tcp=tcp_mat.tolist(),
            num_samples=16,
        )
        return cfg

    # Generic custom RobotSpec fallback
    cfg = RobotCfg()
    cfg.uid = f"bench_{robot.robot_id}"
    cfg.urdf_cfg = URDFCfg(
        components=[
            {
                "component_type": "arm",
                "urdf_path": _resolve_asset_locator(robot.spec.urdf),
                "transform": np.eye(4),
            }
        ]
    )
    cfg.control_parts = {"arm": list(robot.joint_names)}
    cfg.init_qpos = list(robot.default_joint_position)
    cfg.articulation_props = ArticulationRootPropertiesCfg(fixed_base=True)
    cfg.solver_cfg = {
        "arm": PytorchSolverCfg(
            root_link_name=robot.policy_reference_link,
            end_link_name=robot.tcp_link,
            tcp=tcp_mat.tolist(),
            num_samples=16,
        )
    }
    return cfg
