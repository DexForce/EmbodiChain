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

"""Robot calibration and command layout for native skill fitting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from embodichain.utils import configclass

__all__ = ["RobotProfile"]


@configclass
class RobotProfile:
    """Explicit robot calibration and command layout, independent of objects."""

    joint_names: tuple[str, ...] = ()
    control_parts: dict[str, list[str]] = {}
    participants: dict[str, dict[str, str]] = {}
    solvers: dict[str, dict[str, Any]] = {}
    base_poses: dict[str, list[list[float]]] = {}
    hand_commands: dict[str, dict[str, list[float]]] = {}
    lower: list[float] = []
    upper: list[float] = []
    velocity_limits: list[float] = []
    acceleration_limits: list[float] = []
    calibration_revision: str = ""
    simulation: dict[str, Any] = {}
    """Explicit run-task physics overlays, independent of FK/TCP calibration."""

    @classmethod
    def load(cls, path: str | Path) -> RobotProfile:
        """Load a closed profile; resolve solver URDF paths against the file."""
        source = Path(path).resolve()
        raw = json.loads(source.read_text())
        allowed = set(cls.__dataclass_fields__)
        if set(raw) - allowed:
            raise ValueError(
                f"Unknown robot profile fields: {sorted(set(raw) - allowed)}"
            )
        raw["joint_names"] = tuple(raw.get("joint_names", ()))
        result = cls(**raw)
        result.validate()
        result.check()
        for solver in result.solvers.values():
            model = Path(solver["urdf_path"]).expanduser()
            solver["urdf_path"] = str(
                (source.parent / model).resolve() if not model.is_absolute() else model
            )
        return result

    def check(self) -> None:
        """Validate named layout, finite limits and explicit endpoint commands."""
        names = self.joint_names
        if not names or len(set(names)) != len(names) or not self.calibration_revision:
            raise ValueError(
                "Profile needs unique joint names and a calibration revision."
            )
        allowed_physics = {"root_props", "joint_drive_props", "attrs", "link_attrs"}
        if (
            not isinstance(self.simulation, dict)
            or self.simulation.keys() - allowed_physics
            or any(not isinstance(v, dict) for v in self.simulation.values())
        ):
            raise ValueError(
                "simulation permits only root_props, joint_drive_props, attrs and link_attrs mappings; "
                "robot model, placement and control parts remain profile-owned."
            )
        json.dumps(self.simulation, allow_nan=False)
        for key in ("lower", "upper", "velocity_limits", "acceleration_limits"):
            value = np.asarray(getattr(self, key), dtype=float)
            if value.shape != (len(names),) or not np.isfinite(value).all():
                raise ValueError(f"{key} must be one finite value per joint.")
        if (
            np.any(np.asarray(self.lower) >= self.upper)
            or np.any(np.asarray(self.velocity_limits) <= 0)
            or np.any(np.asarray(self.acceleration_limits) <= 0)
        ):
            raise ValueError("Profile has invalid position or derivative limits.")
        for part, joints in self.control_parts.items():
            if (
                not joints
                or len(set(joints)) != len(joints)
                or not set(joints) <= set(names)
            ):
                raise ValueError(f"Invalid explicit joint list for {part}.")
        for role, endpoints in self.participants.items():
            if set(endpoints) != {"motion", "grasp"}:
                raise ValueError(f"{role} must bind motion and grasp.")
            arm, hand = endpoints["motion"], endpoints["grasp"]
            if arm not in self.solvers or hand not in self.hand_commands:
                raise ValueError(f"{role} lacks a solver or command profile.")
            if arm not in self.control_parts or hand not in self.control_parts:
                raise ValueError("Endpoint refers to an undeclared control part.")
        for part, commands in self.hand_commands.items():
            if set(commands) != {"open", "grasp"} or part not in self.control_parts:
                raise ValueError("Hand profiles require exactly open/grasp commands.")
            for values in commands.values():
                ids = [names.index(n) for n in self.control_parts[part]]
                if (
                    len(values) != len(ids)
                    or not np.isfinite(values).all()
                    or np.any(np.asarray(values) < np.asarray(self.lower)[ids])
                    or np.any(np.asarray(values) > np.asarray(self.upper)[ids])
                ):
                    raise ValueError("Hand command is invalid or outside joint limits.")
            if np.linalg.norm(np.subtract(commands["open"], commands["grasp"])) < 1e-8:
                raise ValueError("Open and grasp commands must be distinguishable.")

    def metadata(self) -> dict[str, Any]:
        """Return a JSON-compatible copy for fit provenance."""
        return {key: getattr(self, key) for key in self.__dataclass_fields__}
