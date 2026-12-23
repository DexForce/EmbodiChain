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

"""Bind robot-owned tracking calibration to the ordered motion joints."""

from __future__ import annotations

from importlib.resources import files
from importlib import import_module
from dataclasses import MISSING
import math
from typing import Any

import numpy as np
import yaml
from embodichain.utils import configclass
from .locomotion_profiles import load_locomotion_robot_profile

__all__: list[str] = []


@configclass
class TrackingProfile:
    """Ordered control, link and reflection data shared by simulation and learning."""

    robot: str = MISSING
    root: str = MISSING
    torso: str = MISSING
    tracked_links: tuple[str, ...] = MISSING
    joint_names: tuple[str, ...] = MISSING
    rest: tuple[float, ...] = MISSING
    scale: tuple[float, ...] = MISSING
    drives: dict[str, dict[str, float]] = MISSING
    mirror_pairs: list[list[str]] = MISSING
    negated_joints: list[str] = MISSING
    absolute_joints: tuple[str, ...] = ()
    model_weights: tuple[float, ...] = ()
    calibration: str | None = None
    motion_path: str | None = None
    replay_asset: str | None = None
    head: str | None = None
    feet: tuple[str, ...] = ()
    head_geometry: tuple[float, ...] = ()

    def reference_weights(self, full_residual: bool) -> list[float]:
        """Return one for reference-relative joints and zero for rest-relative joints."""
        return [
            float(full_residual or name not in self.absolute_joints)
            for name in self.joint_names
        ]

    def prepare_robot(self, robot: Any) -> Any:
        """Prepare geometry before compiling a forward-only articulation."""
        if self.calibration:
            return import_module(self.calibration).prepare_robot(robot, self.drives)
        from embodichain.lab.sim.cfg import JointDrivePropertiesCfg

        robot.joint_drive_props = JointDrivePropertiesCfg(
            target_mode="position", **self.drives
        )
        return robot

    def validate_model(self, model: Any) -> None:
        """Reject non-floating models and reordered or missing joints."""
        if self.calibration:
            # Calibration providers also validate the joint layout for retargeting.
            import_module(self.calibration).validate_model(model)
            return
        names = tuple(
            model.joint(i).name.removeprefix("arena_0_") for i in range(1, model.njnt)
        )
        n = len(self.joint_names)
        if (model.nq, model.nv) != (7 + n, 6 + n) or names != self.joint_names:
            raise ValueError("Unexpected floating model or tracking joint order")

    def reflection(self) -> tuple[list[int], list[float]]:
        """Validate an involution on the actual joint order before allocating a scene."""
        names = self.joint_names
        known = set(names)
        if (
            len(known) != len(names)
            or not names
            or len(self.rest) != len(names)
            or len(self.scale) != len(names)
        ):
            raise ValueError("Invalid tracking joint layout")
        if not all(math.isfinite(v) and v > 0 for v in self.scale):
            raise ValueError("Expected finite positive tracking action scales")
        if not set(self.absolute_joints).issubset(known) or not set(
            self.negated_joints
        ).issubset(known):
            raise ValueError("Unknown tracking joint")
        pairs = {}
        for left, right in self.mirror_pairs:
            if (
                left not in known
                or right not in known
                or left == right
                or left in pairs
                or right in pairs
            ):
                raise ValueError("Expected disjoint mirror pairs of known joints")
            pairs[left], pairs[right] = right, left
        indices = [names.index(pairs.get(n, n)) for n in names]
        signs = [-1.0 if n in self.negated_joints else 1.0 for n in names]
        if any(signs[i] != signs[j] for i, j in enumerate(indices)):
            raise ValueError("Paired joint signs must define an involution")
        for i, j in enumerate(indices):
            if not math.isclose(self.scale[i], self.scale[j]) or not math.isclose(
                self.rest[i], signs[i] * self.rest[j], abs_tol=1e-9
            ):
                raise ValueError(
                    "Mirrored joints require symmetric rest positions and scales"
                )
        return indices, signs


def load_tracking_profile(key: str) -> TrackingProfile:
    """Load a vendor/model resource, keeping the calibrated drives with their owner."""
    parts = key.split("/")
    if len(parts) != 2 or not all(p.isidentifier() for p in parts):
        raise ValueError("Expected a vendor/model tracking profile")
    folder = files(__package__).joinpath(*parts)
    data = yaml.safe_load(folder.joinpath("tracking.yaml").read_text())
    if data.pop("calibrated", False):
        provider = import_module("." + ".".join(parts) + "._tracking", __package__)
        data.update(
            calibration=provider.__name__,
            joint_names=provider.JOINTS,
            rest=provider.REST,
            scale=provider.SCALES,
            drives=provider.drives(),
            tracked_links=provider.TRACKED_LINKS,
        )
    elif "joint_names" not in data:
        p = load_locomotion_robot_profile(data["robot"])["robot"]
        names = tuple(p["joint_names"])
        rest = data.pop("rest")
        if not set(rest).issubset(names):
            raise ValueError("Unknown resting joint in tracking profile")
        data.update(
            joint_names=names,
            rest=tuple(rest.get(n, 0.0) for n in names),
            scale=tuple(
                0.25 * e / k
                for e, k in zip(p["effort_limit"], p["stiffness"], strict=True)
            ),
            drives={
                k: dict(zip(names, p[v], strict=True))
                for k, v in (
                    ("stiffness", "stiffness"),
                    ("damping", "damping"),
                    ("armature", "armature"),
                    ("max_effort", "effort_limit"),
                    ("max_velocity", "velocity_limit"),
                )
            },
        )
    for name in (
        "joint_names",
        "rest",
        "scale",
        "tracked_links",
        "absolute_joints",
        "feet",
        "head_geometry",
    ):
        if name in data:
            data[name] = tuple(data[name])
    if "model_weights" in data:
        weights = yaml.safe_load(folder.joinpath(data["model_weights"]).read_text())
        data["model_weights"] = tuple(weights[n] for n in data["joint_names"])
    profile = TrackingProfile(**data)
    profile.validate()
    profile.reflection()
    if not all(math.isfinite(v) for v in profile.rest) or not profile.tracked_links:
        raise ValueError("Expected finite rest positions and tracked links")
    if any(set(field) != set(profile.joint_names) for field in profile.drives.values()):
        raise ValueError("Tracking drives must match the ordered joints")
    if profile.head and (len(profile.head_geometry) != 4 or not profile.feet):
        raise ValueError("Contact metrics require head geometry and feet")
    return profile


def signed_turn_windows(x: np.ndarray) -> list[tuple[int, int, float]]:
    """Find upright turns of more than 270 degrees in 2.2 second windows.

    Args:
        x: One 50 Hz clip of MuJoCo states or poses. Columns 3 through 6
            contain the torso quaternion in WXYZ order.

    Returns:
        Non-overlapping (first frame, last frame, signed yaw in degrees)
        tuples in time order. Frame indices are local to the clip.
    """
    from scipy.spatial.transform import Rotation

    width = round(2.2 * 50)
    if len(x) <= width:
        return []
    rot = Rotation.from_quat(x[:, [4, 5, 6, 3]]).as_matrix()
    yaw = np.degrees(np.unwrap(np.arctan2(rot[:, 1, 0], rot[:, 0, 0])))
    diff = yaw[width:] - yaw[:-width]
    upright = np.convolve(rot[:, 2, 2] > 0.45, np.ones(width + 1), "valid") == width + 1
    ids = np.flatnonzero((abs(diff) > 270) & upright)
    events = []
    for i in ids[np.argsort(-abs(diff[ids]))]:
        if all(abs(i - lo) > width for lo, _, _ in events):
            events.append((int(i), int(i + width), float(diff[i])))
    return sorted(events)
