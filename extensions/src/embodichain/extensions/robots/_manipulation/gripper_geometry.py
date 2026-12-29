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

"""Explicit URDF/open-state geometry for the mounted example grippers."""

from __future__ import annotations

from embodichain.robot_registry import resolve_gripper_defaults
from embodichain.lab.sim.utility.gripper_geometry import (
    build_gripper_collision_geometry,
)

from pathlib import Path
from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET

import re
from collections.abc import Sequence

import torch
import numpy as np
from ._defaults import DEFAULT_GRIPPER_CLOSE_QPOS, ROBOTIQ_HAND_JOINT_PATTERN

from embodichain.data import get_data_path

from embodichain.toolkits.graspkit.pg_grasp import FixedGripperCollisionGeometry

if TYPE_CHECKING:
    from embodichain.lab.sim.cfg import RobotCfg
    from embodichain.lab.sim.objects import Robot


def _descendant_links(joints: list[ET.Element], root_link: str) -> set[str]:
    descendants = {root_link}
    while True:
        extended = descendants | {
            joint.find("child").attrib["link"]
            for joint in joints
            if joint.find("parent").attrib["link"] in descendants
        }
        if extended == descendants:
            break
        descendants = extended
    return descendants


def geometry_from_asset(
    asset: str,
    *,
    root_from_tcp: np.ndarray,
    root_from_grasp: np.ndarray,
    joint_positions: dict[str, float],
    root_link: str | None = None,
) -> FixedGripperCollisionGeometry:
    """Use every collision link in an explicitly opened gripper subtree.

    Both transforms are expressed in the source gripper root. The canonical
    contact frame has X along jaw opening and Z along approach. ``root_link``
    is required for a hand embedded in a full robot asset.
    """
    path = get_data_path(asset)
    document = ET.parse(path).getroot()
    links = {node.attrib["name"]: node for node in document.findall("link")}
    joints = document.findall("joint")
    if root_link is None:
        children = {joint.find("child").attrib["link"] for joint in joints}
        roots = links.keys() - children
        if len(roots) != 1:
            raise ValueError(f"Expected one source gripper root in {path}.")
        root_link = next(iter(roots))
    descendants = _descendant_links(joints, root_link)
    collision_links = tuple(
        name
        for name, link in links.items()
        if name in descendants and link.find("collision") is not None
    )
    return FixedGripperCollisionGeometry.from_urdf(
        path,
        root_link=root_link,
        tcp_link=root_link,
        collision_links=collision_links,
        joint_positions=joint_positions,
        link_from_tcp=root_from_tcp,
        grasp_from_tcp=np.linalg.inv(root_from_grasp) @ root_from_tcp,
        point_spacing=0.012,
    )


def _mounted_hand_binding(
    robot_cfg: RobotCfg, arm_control_part: str, geometry: FixedGripperCollisionGeometry
) -> dict:
    """Map native geometry names through the same naming rules as robot assembly."""
    from embodichain.toolkits.urdf_assembly.name_normalizer import NameNormalizer

    for binding in (robot_cfg.gripper_bindings or {}).values():
        if binding["declaration"]["motion_part"] == arm_control_part:
            return binding

    assembly = robot_cfg.urdf_cfg
    naming = NameNormalizer(
        assembly.name_case if assembly else {"joint": "original", "link": "original"}
    )
    component = (
        "hand"
        if arm_control_part == "arm"
        else arm_control_part.removesuffix("_arm") + "_hand"
    )
    prefix = (
        NameNormalizer.resolve_component_prefixes(assembly.component_prefix)[component]
        if assembly
        else None
    )
    source = geometry.provenance
    joints = ET.parse(source["urdf_path"]).findall("joint")
    links = _descendant_links(joints, source["root_link"])
    joint_names = [
        j.attrib["name"]
        for j in joints
        if j.get("type") != "fixed"
        and j.find("child").get("link") in links
        and j.find("parent").get("link") in links
    ]
    return {
        "joint_names": {
            j: naming.component_name("joint", j, prefix) for j in joint_names
        },
        "link_names": {
            link: naming.component_name("link", link, prefix) for link in links
        },
    }


def mounted_gripper_geometry(
    robot_cfg: RobotCfg, *, arm_control_part: str = "arm"
) -> tuple[dict[str, object], FixedGripperCollisionGeometry]:
    """Bind the known mounted PGI, PGC or Robotiq fixture to its actual TCP.

    Unknown hardware must supply its own explicit geometry. The identity is
    read from the mounted URDF, never guessed from the robot or joint count.
    """
    component_name = (
        "hand"
        if arm_control_part == "arm"
        else arm_control_part.removesuffix("_arm") + "_hand"
    )
    component = robot_cfg.urdf_cfg.components[component_name]
    asset = component["urdf_path"]
    root_from_tcp = np.linalg.inv(np.asarray(component["transform"])) @ np.asarray(
        robot_cfg.solver_cfg[arm_control_part].tcp
    )
    name = Path(asset).stem.lower()
    if name == "dh_pgi_140_80":
        return (
            {
                **resolve_gripper_defaults("DHPGI14080"),
                "model_id": "dh_pgi_140_80",
                "min_opening_width": 0.003,
                "max_opening_width": 0.1,
            },
            build_gripper_collision_geometry(
                resolve_gripper_defaults("DHPGI14080"), root_from_tcp=root_from_tcp
            ),
        )
    root_from_grasp = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    if name == "robotiq_arg2f_140":
        model = {
            **resolve_gripper_defaults("RobotiqArg2F140"),
            "model_id": "robotiq_2f_140",
            "min_opening_width": 0.005,
            "max_opening_width": 0.14,
        }
        root_from_grasp[2, 3] = 0.21
    elif name == "dh_pgc_140_50":
        model = {
            "model_id": name,
            "min_opening_width": 0.002,
            "max_opening_width": 0.05,
            "pad_links": ["finger1_link", "finger2_link"],
            "control_parts": {"eef": ["finger1_joint", "finger2_joint"]},
        }
        root_from_grasp[2, 3] = 0.12
    elif name == "dh_pgc_140_50_m":
        # The modified long-finger fixture declares its contact TCP explicitly
        # in each caller. Preserve those task calibrations and aperture bounds;
        # collision surfaces still come only from this distinct source asset.
        model = {
            "model_id": name,
            "min_opening_width": 0.003,
            "max_opening_width": 0.088,
            "pad_links": ["finger1", "finger2"],
            "control_parts": {"eef": ["FINGER1", "FINGER2"]},
        }
        root_from_grasp = root_from_tcp.copy()
    else:
        raise ValueError(f"No declared open-state geometry for mounted URDF {asset!r}.")
    # These two example fixtures explicitly command zero to open every active
    # hand joint; dependent mimic values are resolved by the URDF loader.
    document = ET.parse(get_data_path(asset)).getroot()
    opened = {
        joint.attrib["name"]: 0.0
        for joint in document.findall("joint")
        if joint.attrib["type"] != "fixed" and joint.find("mimic") is None
    }
    return model, geometry_from_asset(
        asset,
        root_from_tcp=root_from_tcp,
        root_from_grasp=root_from_grasp,
        joint_positions=opened,
    )


def get_hand_open_close_qpos(
    robot: Robot,
    *,
    hand_control_part: str = "eef",
    close_qpos: float | Sequence[float] = DEFAULT_GRIPPER_CLOSE_QPOS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return open and closed positions for a tutorial parallel gripper.

    PGI and PGC hands use their lower position limit as the open command. A Robotiq
    2F-140 hand is recognized from its six expanded finger/knuckle joint names;
    its open command is zero and a scalar close magnitude is negated for the
    three knuckle joints according to the URDF mimic directions. Supplying a
    sequence always uses those explicit signed per-joint positions.

    Args:
        robot: Robot containing the gripper control part.
        hand_control_part: Name of the gripper control part.
        close_qpos: Desired scalar close magnitude or explicit per-joint closed
            positions, clamped to joint limits.

    Returns:
        Open and closed joint-position tensors on the robot device.
    """
    hand_limits = robot.get_qpos_limits(name=hand_control_part)[0].to(
        device=robot.device, dtype=torch.float32
    )
    hand_joint_names = tuple(robot.cfg.control_parts.get(hand_control_part, ()))
    is_robotiq_2f_140 = len(hand_joint_names) == 6 and all(
        re.fullmatch(ROBOTIQ_HAND_JOINT_PATTERN, joint_name)
        for joint_name in hand_joint_names
    )
    if isinstance(close_qpos, Sequence) and not isinstance(close_qpos, (str, bytes)):
        hand_close = torch.as_tensor(
            close_qpos,
            device=robot.device,
            dtype=torch.float32,
        )
        if hand_close.shape != (hand_limits.shape[0],):
            raise ValueError(
                "close_qpos must contain one value per hand joint; expected "
                f"{hand_limits.shape[0]}, got {tuple(hand_close.shape)}."
            )
    else:
        hand_close = torch.full_like(hand_limits[:, 1], float(close_qpos))
        if is_robotiq_2f_140:
            directions = torch.tensor(
                [
                    -1.0 if "knuckle_joint" in joint_name else 1.0
                    for joint_name in hand_joint_names
                ],
                device=robot.device,
                dtype=torch.float32,
            )
            hand_close = hand_close * directions
    hand_open = (
        torch.zeros_like(hand_limits[:, 0]) if is_robotiq_2f_140 else hand_limits[:, 0]
    )
    return hand_open, torch.clamp(
        hand_close,
        min=hand_limits[:, 0],
        max=hand_limits[:, 1],
    )


__all__ = [
    "geometry_from_asset",
    "mounted_gripper_geometry",
    "get_hand_open_close_qpos",
]
