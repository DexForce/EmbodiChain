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

"""Compose file-backed URDF attachments without rewriting their source assets."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from xml.etree import ElementTree as ET

from embodichain.data import get_data_path

__all__: list[str] = []


def _tree(path: Path) -> ET.Element:
    if path.suffix.lower() != ".urdf":
        raise ValueError(f"URDF attachments require a .urdf file, got {path}.")
    root = ET.parse(path).getroot()
    if root.tag != "robot":
        raise ValueError(f"{path} must have a URDF robot root.")
    return root


def _assets(path: Path, node: ET.Element, target: Path, roots: dict[Path, str]) -> None:
    for mesh in node.findall(".//mesh"):
        filename = mesh.attrib["filename"]
        if filename.startswith("asset://"):
            resolved = get_data_path(filename.removeprefix("asset://"))
        elif filename.startswith("package://"):
            package, _, relative = filename.removeprefix("package://").partition("/")
            parent = next((p for p in path.parents if p.name == package), None)
            if parent is None or not relative:
                raise ValueError(f"Cannot resolve {filename!r} from {path}.")
            resolved = parent / relative
        else:
            resolved = path.parent / filename
        resource = Path(resolved).resolve(strict=True)
        alias = roots.get(resource.parent)
        if alias is None:
            alias = f"mesh_{len(roots)}"
            (target.parent / alias).symlink_to(
                resource.parent, target_is_directory=True
            )
            roots[resource.parent] = alias
        mesh.set("filename", f"{alias}/{resource.name}")


def _compose_urdf(
    source: str, attachments: Sequence[Mapping[str, object]], target: Path
) -> str:
    path = Path(source).resolve()
    robot = _tree(path)
    roots: dict[Path, str] = {}
    _assets(path, robot, target, roots)
    links = {link.attrib["name"] for link in robot.findall("link")}
    joints = {joint.attrib["name"] for joint in robot.findall("joint")}
    materials = {node.attrib["name"] for node in robot.findall("material")}
    for spec in attachments:
        if (
            not isinstance(spec, Mapping)
            or set(spec) - {"file_path", "root_links"}
            or not isinstance(spec.get("file_path"), str)
        ):
            raise ValueError(
                "An attachment requires file_path and optional root_links."
            )
        fragment = Path(get_data_path(spec["file_path"])).resolve()
        part = _tree(fragment)
        children = {link.attrib["name"]: link for link in part.findall("link")}
        named_joints = part.findall("joint")
        parent_of = lambda joint: joint.find("parent").attrib["link"]
        child_of = lambda joint: joint.find("child").attrib["link"]
        root_links = spec.get("root_links")
        if root_links is not None:
            if (
                not isinstance(root_links, (list, tuple))
                or not root_links
                or any(
                    not isinstance(name, str) or name not in children
                    for name in root_links
                )
            ):
                raise ValueError(f"Attachment {fragment} has invalid root_links.")
            descendants = defaultdict(list)
            for joint in named_joints:
                descendants[parent_of(joint)].append(child_of(joint))
            pending, selected = list(root_links), set()
            while pending:
                name = pending.pop()
                if name not in selected:
                    selected.add(name)
                    pending.extend(descendants[name])
            children = {
                name: node for name, node in children.items() if name in selected
            }
            named_joints = [
                joint for joint in named_joints if child_of(joint) in selected
            ]
        previous = links.intersection(children)
        if previous or not children:
            raise ValueError(
                f"Invalid attachment links in {fragment}: {sorted(previous)}."
            )
        for joint in named_joints:
            name = joint.attrib["name"]
            if (
                name in joints
                or child_of(joint) not in children
                or parent_of(joint) not in (links | children.keys())
            ):
                raise ValueError(
                    f"Invalid or duplicate attachment joint {name!r} in {fragment}."
                )
            joints.add(name)
        for material in part.findall("material"):
            name = material.attrib["name"]
            if name not in materials:
                robot.append(material)
                materials.add(name)
        for link in children.values():
            _assets(fragment, link, target, roots)
        links.update(children)
        robot.extend([*children.values(), *named_joints])
    ET.ElementTree(robot).write(target, encoding="utf-8")
    return str(target)
