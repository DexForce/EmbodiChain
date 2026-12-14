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

"""Generic rigid routing between explicitly named links in an assembled robot."""

from __future__ import annotations

from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET

import torch

from embodichain.utils.math import matrix_from_quat, quat_from_euler_xyz

if TYPE_CHECKING:
    from embodichain.lab.sim.objects.robot import Robot


@lru_cache(maxsize=128)
def _fixed_path(
    path: str, modified_ns: int, size: int, source: str, target: str
) -> torch.Tensor:
    root = ET.parse(path).getroot()
    links = {link.attrib["name"] for link in root.findall("link")}
    if source not in links or target not in links:
        raise ValueError(
            "Scene TCP binding names must exist in the assembled robot URDF"
        )
    adjacency = {name: [] for name in links}
    for joint in root.findall("joint"):
        if joint.attrib.get("type") != "fixed":
            continue
        parent, child = joint.find("parent"), joint.find("child")
        if parent is None or child is None:
            raise ValueError("Fixed robot joints require parent and child links")
        origin = joint.find("origin")
        values = {} if origin is None else origin.attrib
        xyz = torch.tensor(
            [float(v) for v in values.get("xyz", "0 0 0").split()], dtype=torch.float64
        )
        rpy = torch.tensor(
            [float(v) for v in values.get("rpy", "0 0 0").split()], dtype=torch.float64
        )
        if (
            xyz.shape != (3,)
            or rpy.shape != (3,)
            or not torch.isfinite(xyz).all()
            or not torch.isfinite(rpy).all()
        ):
            raise ValueError("Fixed robot joint origins require finite xyz/rpy triples")
        transform = torch.eye(4, dtype=torch.float64)
        transform[:3, :3] = matrix_from_quat(quat_from_euler_xyz(*rpy.unbind()))
        transform[:3, 3] = xyz
        a, b = parent.attrib["link"], child.attrib["link"]
        adjacency[a].append((b, transform))
        adjacency[b].append((a, torch.linalg.inv(transform)))
    pending = deque([(source, torch.eye(4, dtype=torch.float64))])
    seen = {source}
    while pending:
        name, transform = pending.popleft()
        if name == target:
            return transform
        for neighbor, edge in adjacency[name]:
            if neighbor not in seen:
                seen.add(neighbor)
                pending.append((neighbor, transform @ edge))
    raise ValueError(
        "Solver and model TCP links must be connected only by fixed joints"
    )


def fixed_link_transform(
    robot: Robot, source: str, target: str, device: torch.device
) -> torch.Tensor:
    """Return source_T_target; reject a relation crossing any movable joint."""
    if source == target:
        return torch.eye(4, device=device, dtype=torch.float32)
    filename = getattr(getattr(robot, "cfg", None), "fpath", None)
    if not isinstance(filename, (str, Path)):
        raise ValueError(
            "Different solver/model TCP links require an assembled robot URDF to prove a fixed relation"
        )
    path = Path(filename).resolve(strict=True)
    stat = path.stat()
    return (
        _fixed_path(str(path), stat.st_mtime_ns, stat.st_size, source, target)
        .to(device=device, dtype=torch.float32)
        .clone()
    )
