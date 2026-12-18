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

"""NumPy hand kinematics from URDF, independent of any physics engine."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation

from .pose_fk import KinematicModel

__all__ = ["HandFK"]

_Array = NDArray[np.float64]


class HandFK:
    """Root-relative kinematics with explicitly coupled scalar URDF joints.

    The full movable joint order follows the URDF. Link order is parent before
    child, with the root at position zero. Input limits include all follower
    constraints. Coordinates are in radians and metres.

    Args:
        urdf: File containing a single rooted tree, without floating joints.
        active_names: All independent joint names in command order. Defaults to
            the independent joints in XML order.
    """

    active_names: tuple[str, ...]
    full_names: tuple[str, ...]
    link_names: tuple[str, ...]
    root: str
    limits: _Array
    source_indices: NDArray[np.intp]
    """Active coordinate driving each full joint, including chained mimics."""

    def __init__(
        self, urdf: str | Path, *, active_names: Sequence[str] | None = None
    ) -> None:
        robot = ET.parse(Path(urdf).expanduser()).getroot()
        mimics = {}
        # Only the full-coordinate FK view omits the extracted constraints.
        for joint in robot.findall("joint"):
            node = joint.find("mimic")
            if node is not None:
                if joint.get("type") == "fixed":
                    raise ValueError("A fixed joint cannot be a mimic follower")
                mimics[joint.attrib["name"]] = node
                joint.remove(node)
        self.model = KinematicModel.from_urdf(ET.tostring(robot, encoding="unicode"))
        self.link_names = self.model.link_names
        self.root = self.link_names[0]
        self.full_names = self.model.joint_names
        active = tuple(n for n in self.full_names if n not in mimics)
        self.active_names = active if active_names is None else tuple(active_names)
        if len(self.active_names) != len(active) or set(self.active_names) != set(
            active
        ):
            raise ValueError(
                "active_names must name all independent joints exactly once"
            )
        self._compile_mimics(mimics)
        # Precompute fixed transforms and Rodrigues coefficients. The CPU
        # distance loop consumes double precision matrices, often one pose
        # per step. Avoid per-step tensor and quaternion conversions.
        origins = np.asarray(self.model.origins)
        self._origins = np.tile(np.eye(4), (len(origins), 1, 1))
        self._origins[:, :3, 3] = origins[:, :3]
        self._origins[:, :3, :3] = Rotation.from_quat(origins[:, 3:]).as_matrix()
        self._axes = np.asarray(self.model.axes)
        self._skew = np.cross(self._axes[:, None, :], np.eye(3)).swapaxes(-1, -2)
        self._square = self._skew @ self._skew

    def _compile_mimics(self, mimics: dict[str, ET.Element]) -> None:
        # Each scalar joint depends on at most one independent coordinate.
        resolved = {name: (i, 1.0, 0.0) for i, name in enumerate(self.active_names)}
        pending: set[str] = set()

        def resolve(name: str) -> tuple[int, float, float]:
            if name in resolved:
                return resolved[name]
            if name not in self.full_names or name in pending:
                raise ValueError(f"Missing, fixed or cyclic mimic target {name!r}")
            pending.add(name)
            mimic = mimics[name]
            i, a, b = resolve(mimic.get("joint", ""))
            scale = float(mimic.get("multiplier", "1"))
            a, b = a * scale, b * scale + float(mimic.get("offset", "0"))
            if not np.isfinite([a, b]).all():
                raise ValueError(f"Invalid mimic coefficients on {name}")
            pending.remove(name)
            resolved[name] = i, a, b
            return resolved[name]

        self.limits = np.tile([-np.inf, np.inf], (len(self.active_names), 1))
        self.source_indices = np.empty(len(self.full_names), dtype=np.intp)
        self._scale = np.empty(len(self.full_names))
        self._bias = np.empty(len(self.full_names))
        for j, name in enumerate(self.full_names):
            i, a, b = resolve(name)
            self.source_indices[j], self._scale[j], self._bias[j] = i, a, b
            lo, hi = self.model.position_limits[j]
            if a == 0.0:
                if not lo <= b <= hi:
                    raise ValueError(f"Constant mimic outside limits on {name}")
                continue
            low, high = sorted(((lo - b) / a, (hi - b) / a))
            self.limits[i] = max(self.limits[i, 0], low), min(self.limits[i, 1], high)
            if self.limits[i, 0] > self.limits[i, 1]:
                raise ValueError(
                    f"Incompatible mimic limits for {self.active_names[i]}"
                )
        self.limits.flags.writeable = False
        self.source_indices.flags.writeable = False

    def expand(self, q: ArrayLike) -> _Array:
        """Expand active positions to all movable joints without clipping.

        Args:
            q: Positions in active_names order, shape (..., D).

        Returns:
            Positions in full_names order, shape (..., F).

        Raises:
            ValueError: A coordinate is missing, nonfinite or outside its limits.
        """
        values = np.asarray(q, dtype=np.float64)
        if values.ndim < 1 or values.shape[-1] != len(self.active_names):
            raise ValueError(f"Expected (..., {len(self.active_names)}) positions")
        bad = (
            (~np.isfinite(values))
            | (values < self.limits[:, 0])
            | (values > self.limits[:, 1])
        )
        if bad.any():
            i = int(np.argwhere(bad)[0, -1])
            raise ValueError(
                f"Invalid position for {self.active_names[i]}, expected {self.limits[i]}"
            )
        return values[..., self.source_indices] * self._scale + self._bias

    def fk(self, q: ArrayLike) -> _Array:
        """Evaluate the kinematic tree for every input hand pose.

        Args:
            q: Independent joint positions in active_names order, shape (..., D).

        Returns:
            Float64 root_from_link transforms in link_names order with shape
            (..., L, 4, 4). The root transform is identity.
        """
        full = self.expand(q)
        out = np.empty((*full.shape[:-1], len(self.link_names), 4, 4))
        out[..., 0, :, :] = np.eye(4)
        for i, parent in enumerate(self.model.parents[1:], 1):
            pose = out[..., i, :, :]
            np.matmul(out[..., parent, :, :], self._origins[i], out=pose)
            j = self.model.joint_indices[i]
            if j == -1:
                continue
            t = full[..., j, None, None]
            rotation = pose[..., :3, :3]
            if self.model.joint_types[i] == 2:
                pose[..., :3, 3] += (rotation @ self._axes[i]) * t[..., 0]
            else:
                delta = (
                    np.eye(3)
                    + np.sin(t) * self._skew[i]
                    + (1 - np.cos(t)) * self._square[i]
                )
                rotation[...] = rotation @ delta
        return out
