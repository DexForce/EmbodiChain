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

"""Validate fitted chains against the robot used for execution."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from .profile import _array

__all__: list[str] = []


def _kinematics(path: str | Path) -> dict[str, dict[str, Any]]:
    """Read the physical joint convention without running package code."""
    joints = {}
    for j in ElementTree.parse(path).getroot().findall("joint"):
        name = j.attrib["name"]
        if name in joints:
            raise ValueError(f"Duplicate joint {name}")

        def vector(element: str, key: str, default: str) -> np.ndarray:
            child = j.find(element)
            raw = default if child is None else child.get(key, default)
            return _array([float(v) for v in raw.split()], (3,), name).numpy()

        origin = np.eye(4)
        origin[:3, :3] = Rotation.from_euler(
            "xyz", vector("origin", "rpy", "0 0 0")
        ).as_matrix()
        origin[:3, 3] = vector("origin", "xyz", "0 0 0")
        joints[name] = dict(
            kind=j.attrib["type"],
            parent=j.find("parent").attrib["link"],
            child=j.find("child").attrib["link"],
            origin=origin.tolist(),
            axis=vector("axis", "xyz", "1 0 0").tolist(),
        )
    return joints


def _check_kinematics(path: str | Path, expected: dict[str, Any]) -> None:
    native = _kinematics(path)
    for name, target in expected.items():
        actual = native.get(name)
        if actual is None or any(
            actual[k] != target[k] for k in ("parent", "child", "kind")
        ):
            raise ValueError(f"{name}: incompatible joint topology or type")
        for field in ("axis", "origin"):
            if not np.allclose(actual[field], target[field], atol=1e-6, rtol=0):
                raise ValueError(f"{name}: {field} differs from calibrated URDF")
