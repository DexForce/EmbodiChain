# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Unit-density collision mass properties expressed in the URDF link frame."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from embodichain.toolkits.acd._geometry import parse_vec3, rpy_to_rotation_matrix
from embodichain.toolkits.acd._resources import URDFResources
from embodichain.utils import logger

__all__ = ["link_properties", "mesh_properties"]


def mesh_properties(
    path: Path,
    density: float = 1.0,
    scale: str | None = None,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Read the central inertia in the scaled mesh frame."""
    import trimesh

    mesh = trimesh.load(str(path), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        if not mesh.geometry:
            logger.log_warning(f"Mesh scene {path} has no geometry.")
            return None
        mesh = mesh.to_geometry()
    if scale:
        mesh.apply_scale(parse_vec3(scale))
    if not mesh.is_watertight:
        logger.log_warning(
            f"Mesh {path} is not watertight. Inertia computation may be inaccurate."
        )
    mesh.density = density
    return (
        float(mesh.mass),
        np.asarray(mesh.center_mass),
        np.asarray(mesh.moment_inertia),
    )


def _local_properties(
    geometry: ET.Element,
    resources: URDFResources,
) -> tuple[float, np.ndarray, np.ndarray]:
    if geometry.tag == "mesh":
        path = resources.resolve(geometry)
        if path is None:
            raise FileNotFoundError(
                f"Cannot compute inertia for {geometry.get('filename')}"
            )
        result = mesh_properties(path, scale=geometry.get("scale"))
        if result is None:
            raise ValueError(f"Missing mass properties for {path}")
        return result
    if geometry.tag == "box":
        size = np.asarray(parse_vec3(geometry.get("size")))
        mass = float(np.prod(size))
        diagonal = mass / 12 * (size @ size - size**2)
    elif geometry.tag == "sphere":
        radius = float(geometry.attrib["radius"])
        mass = 4 * math.pi * radius**3 / 3
        diagonal = np.full(3, 0.4 * mass * radius**2)
    elif geometry.tag == "cylinder":
        radius, length = float(geometry.attrib["radius"]), float(
            geometry.attrib["length"]
        )
        mass = math.pi * radius**2 * length
        transverse = mass * (3 * radius**2 + length**2) / 12
        diagonal = [transverse, transverse, mass * radius**2 / 2]
    else:
        raise ValueError(f"Unsupported collision geometry for inertia: {geometry.tag}")
    return mass, np.zeros(3), np.diag(diagonal)


def link_properties(
    link: ET.Element,
    resources: URDFResources,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Sum transformed central inertias using the parallel axis theorem."""
    parts = []
    for collision in link.findall("collision"):
        shape = collision.find("./geometry/*")
        if shape is None:
            raise ValueError(f"Missing collision geometry for {link.get('name')}")
        mass, center, inertia = _local_properties(shape, resources)
        origin = collision.find("origin")
        if origin is not None:
            rotation = rpy_to_rotation_matrix(parse_vec3(origin.get("rpy")))
            center = rotation @ center + parse_vec3(origin.get("xyz"))
            inertia = rotation @ inertia @ rotation.T
        if (
            not math.isfinite(mass)
            or mass <= 0
            or not np.isfinite(center).all()
            or not np.isfinite(inertia).all()
        ):
            raise ValueError(
                f"Invalid collision mass properties for {link.get('name')}"
            )
        parts.append((mass, center, inertia))

    if not parts:
        return None
    total = sum(mass for mass, _, _ in parts)
    com = sum(mass * center for mass, center, _ in parts) / total
    tensor = np.zeros((3, 3))
    for mass, center, inertia in parts:
        offset = center - com
        tensor += inertia + mass * (
            (offset @ offset) * np.eye(3) - np.outer(offset, offset)
        )
    return total, com, tensor
