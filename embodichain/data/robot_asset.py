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

"""XML-only fixed-root robot assets, attachments and fixed joint derivatives.

No visual/collision resources are opened and no simulation module is imported.
The source files remain unchanged. Resolved records retain the complete link tree
and source joint identities, including joints baked into fixed transforms.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

__all__ = [
    "FixedAttachment",
    "RobotAssetSpec",
    "load_robot_asset",
    "freeze_robot_asset",
]


@dataclass(frozen=True)
class FixedAttachment:
    """A complete URDF attached at its root without changing native names.

    Args:
        path: Source URDF path.
        parent_link: Existing link in the accumulating assembly.
        joint_name: Unique name for the new fixed mounting joint.
        position_m: Parent-to-root translation in metres.
        rpy_rad: Parent-to-root roll, pitch, yaw in radians.
    """

    path: str
    parent_link: str
    joint_name: str
    position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpy_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        for name in ("position_m", "rpy_rad"):
            values = tuple(getattr(self, name))
            if len(values) != 3 or not all(math.isfinite(v) for v in values):
                raise ValueError(f"{name} requires three finite components")
            object.__setattr__(self, name, values)
        if not all((self.path, self.parent_link, self.joint_name)):
            raise ValueError("Attachment path, parent and joint name are required")


@dataclass(frozen=True)
class RobotAssetSpec:
    """Resolved immutable XML and provenance, independent of control or scenes.

    Construct with :func:`load_robot_asset` / :func:`freeze_robot_asset`.
    ``source_sha256`` pairs absolute source paths with original byte hashes.
    ``source_joint_names`` records (source path, original name, assembled name).
    ``resource_references`` records (source path, original URI, resolved URI);
    resources are referenced but never loaded. All native link names and geometry
    are retained. ``fixed_joint_positions`` records every baked coordinate.
    """

    urdf_xml: str
    root_link: str
    link_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    movable_joint_names: tuple[str, ...]
    source_sha256: tuple[tuple[str, str], ...]
    source_joint_names: tuple[tuple[str, str, str], ...]
    resource_references: tuple[tuple[str, str, str], ...]
    fixed_joint_positions: tuple[tuple[str, float], ...]
    sha256: str

    def __post_init__(self) -> None:
        for name in ("link_names", "joint_names", "movable_joint_names"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for name in (
            "source_sha256",
            "source_joint_names",
            "resource_references",
            "fixed_joint_positions",
        ):
            object.__setattr__(
                self, name, tuple(tuple(item) for item in getattr(self, name))
            )


def _tree(xml: ET.Element) -> tuple[list[str], dict[str, ET.Element], str]:
    links = [node.attrib["name"] for node in xml.findall("link")]
    joints = {node.attrib["name"]: node for node in xml.findall("joint")}
    if not links or len(set(links)) != len(links):
        raise ValueError("Asset link names must be nonempty and unique")
    if len(joints) != len(xml.findall("joint")):
        raise ValueError("Asset joint names must be unique")
    children: set[str] = set()
    adjacency: dict[str, list[str]] = {}
    for joint in joints.values():
        parent, child = joint.find("parent"), joint.find("child")
        if parent is None or child is None:
            raise ValueError("Every joint requires parent and child")
        p, c = parent.get("link"), child.get("link")
        if p not in links or c not in links or c in children:
            raise ValueError("Asset joints must form a tree of declared links")
        if joint.get("type") not in ("fixed", "revolute", "continuous", "prismatic"):
            raise ValueError(f"Unsupported joint type: {joint.get('type')}")
        if joint.get("type") == "fixed" and joint.find("mimic") is not None:
            raise ValueError("A fixed joint cannot have a mimic coordinate")
        children.add(c)
        adjacency.setdefault(p, []).append(c)
    roots = set(links) - children
    if len(roots) != 1:
        raise ValueError("Asset requires exactly one fixed root")
    root = next(iter(roots))
    pending, visited = [root], set()
    while pending:
        link = pending.pop()
        if link in visited:
            raise ValueError("Asset joint graph contains a cycle")
        visited.add(link)
        pending.extend(adjacency.get(link, ()))
    if visited != set(links):
        raise ValueError("Asset contains disconnected links or a cycle")
    return links, joints, root


def _vector(
    node: ET.Element | None, key: str, default: tuple[float, ...]
) -> tuple[float, ...]:
    value = None if node is None else node.get(key)
    values = default if value is None else tuple(map(float, value.split()))
    if len(values) != len(default) or not all(math.isfinite(v) for v in values):
        raise ValueError(f"URDF {key} must have {len(default)} finite components")
    return values


def _rotation(rpy: tuple[float, ...]) -> list[list[float]]:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def _materials_equal(first: ET.Element, second: ET.Element) -> bool:
    """Compare URDF <material> definitions semantically, ignoring formatting."""
    first_attr = {k: v for k, v in first.attrib.items() if k != "name"}
    second_attr = {k: v for k, v in second.attrib.items() if k != "name"}
    if first_attr != second_attr:
        return False

    def extract(node: ET.Element):
        colors: list[tuple[float, ...]] = []
        textures: list[tuple[tuple[str, str], ...]] = []
        others: list[tuple[str, tuple[tuple[str, str], ...], str]] = []
        for child in node:
            if (
                child.tag == "color"
                and set(child.attrib) == {"rgba"}
                and len(child) == 0
            ):
                values = tuple(float(v) for v in child.attrib["rgba"].split())
                if len(values) != 4 or not all(map(math.isfinite, values)):
                    return None
                colors.append(values)
            elif child.tag == "texture" and len(child) == 0:
                textures.append(tuple(sorted(child.attrib.items())))
            else:
                others.append(
                    (
                        child.tag,
                        tuple(sorted(child.attrib.items())),
                        (child.text or "").strip(),
                    )
                )
        return colors, textures, others

    parsed_a, parsed_b = extract(first), extract(second)
    if parsed_a is None or parsed_b is None:
        return False
    colors_a, tex_a, other_a = parsed_a
    colors_b, tex_b, other_b = parsed_b
    if len(colors_a) != len(colors_b) or tex_a != tex_b or other_a != other_b:
        return False
    return all(
        all(
            math.isclose(ca, cb, rel_tol=0.0, abs_tol=1e-9)
            for ca, cb in zip(ra_c, rb_c)
        )
        for ra_c, rb_c in zip(colors_a, colors_b)
    )


def _bake(joint: ET.Element, value: float) -> None:
    kind = joint.get("type")
    if kind == "fixed":
        if value != 0:
            raise ValueError("An already fixed joint only accepts zero")
        return
    limit = joint.find("limit")
    if kind in ("revolute", "prismatic"):
        if limit is None or "lower" not in limit.attrib or "upper" not in limit.attrib:
            raise ValueError("Bounded frozen joints require limits")
        if (
            not float(limit.get("lower")) - 1e-9
            <= value
            <= float(limit.get("upper")) + 1e-9
        ):
            raise ValueError(f"Fixed position exceeds limits for {joint.get('name')}")
    origin = joint.find("origin")
    xyz = _vector(origin, "xyz", (0.0, 0.0, 0.0))
    rotation = _rotation(_vector(origin, "rpy", (0.0, 0.0, 0.0)))
    axis = _vector(joint.find("axis"), "xyz", (1.0, 0.0, 0.0))
    norm = math.sqrt(sum(x * x for x in axis))
    if not norm:
        raise ValueError("Joint axis must be nonzero")
    axis = tuple(x / norm for x in axis)
    if kind == "prismatic":
        xyz = tuple(
            xyz[i] + value * sum(rotation[i][j] * axis[j] for j in range(3))
            for i in range(3)
        )
    else:
        c, s = math.cos(value), math.sin(value)
        x, y, z = axis
        skew = ((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0))
        motion = [
            [
                c * float(i == j) + (1 - c) * axis[i] * axis[j] + s * skew[i][j]
                for j in range(3)
            ]
            for i in range(3)
        ]
        rotation = [
            [sum(rotation[i][k] * motion[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)
        ]
    pitch = math.atan2(-rotation[2][0], math.hypot(rotation[0][0], rotation[1][0]))
    if abs(math.cos(pitch)) > 1e-10:
        rpy = (
            math.atan2(rotation[2][1], rotation[2][2]),
            pitch,
            math.atan2(rotation[1][0], rotation[0][0]),
        )
    else:
        rpy = (math.atan2(-rotation[1][2], rotation[1][1]), pitch, 0.0)
    if origin is None:
        origin = ET.SubElement(joint, "origin")
    origin.set("xyz", " ".join(format(x, ".17g") for x in xyz))
    origin.set("rpy", " ".join(format(x, ".17g") for x in rpy))
    joint.set("type", "fixed")
    for tag in (
        "axis",
        "limit",
        "mimic",
        "dynamics",
        "safety_controller",
        "calibration",
    ):
        for node in joint.findall(tag):
            joint.remove(node)


def load_robot_asset(
    path: str | Path,
    *,
    attachments: Sequence[FixedAttachment] = (),
    fixed_joint_positions: Mapping[str, float] | None = None,
) -> RobotAssetSpec:
    """Assemble XML and bake explicitly fixed joints, including fixed mimics.

    Args:
        path: Root URDF. Relative resource URIs resolve against their own source.
        attachments: Ordered fixed-root attachments with collision-free names.
        fixed_joint_positions: Optional coordinates to bake with
            :func:`freeze_robot_asset`. Omit to retain original mimic relations.

    Returns:
        Complete asset geometry and immutable source/derivation provenance.

    Raises:
        ValueError: Invalid topology, name collisions, unsupported joint types,
            unresolved dynamic mimic coupling (when freezing is requested) or
            inconsistent fixed coordinates.
    """
    sources, names, resources = [], [], []

    def read(source_path: str | Path) -> ET.Element:
        source = Path(source_path).resolve(strict=True)
        content = source.read_bytes()
        document = ET.fromstring(content)
        if document.tag != "robot":
            raise ValueError("URDF root element must be robot")
        _, joints, _ = _tree(document)
        sources.append((str(source), hashlib.sha256(content).hexdigest()))
        names.extend((str(source), name, name) for name in joints)
        for node in document.findall(".//mesh") + document.findall(".//texture"):
            uri = node.get("filename")
            if uri:
                resolved = uri if "://" in uri else str((source.parent / uri).resolve())
                resources.append((str(source), uri, resolved))
                node.set("filename", resolved)
        return document

    xml = read(path)
    for attachment in attachments:
        links, joints, _ = _tree(xml)
        other = read(attachment.path)
        other_links, other_joints, other_root = _tree(other)
        if attachment.parent_link not in links:
            raise ValueError("Attachment parent link is absent")
        if (
            set(links) & set(other_links)
            or set(joints) & set(other_joints)
            or attachment.joint_name in set(joints) | set(other_joints)
        ):
            raise ValueError("Attachment link/joint names must not collide")
        materials = {node.get("name"): node for node in xml.findall("material")}
        for node in other:
            if node.tag == "material" and node.get("name") in materials:
                if not _materials_equal(node, materials[node.get("name")]):
                    raise ValueError("Attachment material names must not conflict")
                continue
            xml.append(deepcopy(node))
        joint = ET.SubElement(xml, "joint", name=attachment.joint_name, type="fixed")
        ET.SubElement(joint, "parent", link=attachment.parent_link)
        ET.SubElement(joint, "child", link=other_root)
        ET.SubElement(
            joint,
            "origin",
            xyz=" ".join(map(str, attachment.position_m)),
            rpy=" ".join(map(str, attachment.rpy_rad)),
        )
    links, joints, root = _tree(xml)
    output = ET.tostring(xml, encoding="unicode")
    asset = RobotAssetSpec(
        output,
        root,
        tuple(links),
        tuple(joints),
        tuple(name for name, joint in joints.items() if joint.get("type") != "fixed"),
        tuple(sources),
        tuple(names),
        tuple(resources),
        (),
        hashlib.sha256(output.encode()).hexdigest(),
    )
    return (
        asset
        if fixed_joint_positions is None
        else freeze_robot_asset(asset, fixed_joint_positions)
    )


def freeze_robot_asset(
    asset: RobotAssetSpec, fixed_joint_positions: Mapping[str, float]
) -> RobotAssetSpec:
    """Bake independent coordinates and their mimic followers into fixed joints.

    Args:
        asset: Complete asset produced by :func:`load_robot_asset`.
        fixed_joint_positions: Explicit independent coordinates to freeze.
            Dependent mimic positions are derived. An explicitly supplied
            follower coordinate must agree with its dependency. Every remaining
            mimic must depend exclusively on fixed coordinates.

    Returns:
        An immutable derivative retaining all links and source identities.

    Raises:
        ValueError: Dynamic/cyclic mimic dependencies, inconsistent coordinates,
            unknown joints or out-of-limit fixed coordinates.
    """
    xml = ET.fromstring(asset.urdf_xml)
    _, joints, _ = _tree(xml)
    fixed = dict(fixed_joint_positions)
    if set(fixed) - set(joints) or any(not math.isfinite(v) for v in fixed.values()):
        raise ValueError("Fixed coordinates must name existing joints and be finite")
    existing = dict(asset.fixed_joint_positions)
    for name, value in fixed.items():
        if name in existing and not math.isclose(
            value, existing[name], rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError(
                f"Joint {name!r} is already frozen at {existing[name]}, got {value}"
            )
    resolved: dict[str, float] = {}

    def coordinate(name: str, pending: frozenset[str] = frozenset()) -> float:
        if name in pending:
            raise ValueError("Mimic dependencies contain a cycle")
        if name in resolved:
            return resolved[name]
        if name in existing:
            resolved[name] = existing[name]
            return existing[name]
        mimic = joints[name].find("mimic")
        if mimic is None:
            if name not in fixed:
                raise ValueError("Mimic dependencies must all be explicitly fixed")
            value = fixed[name]
        else:
            leader = mimic.get("joint")
            if leader not in joints:
                raise ValueError("Mimic references an absent joint")
            multiplier, offset = float(mimic.get("multiplier", "1")), float(
                mimic.get("offset", "0")
            )
            if not all(map(math.isfinite, (multiplier, offset))):
                raise ValueError("Mimic multiplier and offset must be finite")
            value = multiplier * coordinate(leader, pending | {name}) + offset
            if name in fixed and not math.isclose(fixed[name], value, abs_tol=1e-9):
                raise ValueError("Fixed mimic coordinate disagrees with its dependency")
        resolved[name] = value
        return value

    for name, joint in joints.items():
        if name in fixed or joint.find("mimic") is not None:
            coordinate(name)
    for name, value in resolved.items():
        if name not in existing:
            _bake(joints[name], value)
    output = ET.tostring(xml, encoding="unicode")
    return replace(
        asset,
        urdf_xml=output,
        movable_joint_names=tuple(
            name for name, joint in joints.items() if joint.get("type") != "fixed"
        ),
        fixed_joint_positions=tuple(
            sorted(dict(asset.fixed_joint_positions, **resolved).items())
        ),
        sha256=hashlib.sha256(output.encode()).hexdigest(),
    )
