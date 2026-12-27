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

from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
from dataclasses import MISSING, asdict
import json
import math
import os
import re
from typing import TYPE_CHECKING

import yaml
from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT
from embodichain.utils import configclass
from .locomotion_profiles import load_locomotion_robot_profile

if TYPE_CHECKING:
    from embodichain.compute.motion import RetargetRig
    from embodichain.lab.sim.cfg import LinkPhysicsOverrideCfg


__all__: list[str] = []


@configclass
class MotionProfile:
    """Geometry and ordered joint coordinates shared by offline and live motion."""

    robot: str = MISSING
    root: str = MISSING
    joint_names: tuple[str, ...] = MISSING
    rest: tuple[float, ...] = MISSING
    max_velocity: dict[str, float] = {}
    replay_asset: str | None = None
    feet: tuple[str, ...] = ()
    foot_pad_radius: float = 0.0
    foot_pad_centers: list[list[float]] | None = None

    def collision_asset(self, source: Path) -> Path:
        """Materialize configured local sphere contacts for feet with authored boxes."""
        if not self.foot_pad_centers:
            return source
        model = ET.parse(source).getroot()
        for name in self.feet:
            foot = model.find(f"link[@name='{name}']")
            if (
                foot is None
                or len(foot.findall("collision")) != 1
                or foot.find("collision/geometry/box") is None
            ):
                raise ValueError(f"Expected one foot box on {name}.")
            foot.remove(foot.find("collision"))
            for i, center in enumerate(self.foot_pad_centers):
                pad = ET.SubElement(foot, "collision", name=f"{name}_pad_{i}")
                ET.SubElement(pad, "origin", xyz=" ".join(f"{v:g}" for v in center))
                ET.SubElement(
                    ET.SubElement(pad, "geometry"),
                    "sphere",
                    radius=f"{self.foot_pad_radius:g}",
                )
        return _cache_collision_asset(source, model)


@configclass
class TrackingProfile(MotionProfile):
    """Control, tracking and reflection data used by the live deployment."""

    torso: str = MISSING
    tracked_links: tuple[str, ...] = MISSING
    scale: tuple[float, ...] = MISSING
    drives: dict[str, dict[str, float]] = MISSING
    mirror_pairs: list[list[str]] | None = None
    negated_joints: list[str] | None = None
    absolute_joints: tuple[str, ...] = ()
    model_weights: tuple[float, ...] = ()
    floor: dict | None = None
    motion_path: str | None = None
    head: str | None = None
    head_geometry: tuple[float, ...] = ()

    def reference_weights(self, full_residual: bool) -> list[float]:
        """Return one for reference-relative joints and zero for rest-relative joints."""
        return [
            float(full_residual or name not in self.absolute_joints)
            for name in self.joint_names
        ]

    def validate_layout(self) -> None:
        """Validate control coordinates without assuming bilateral symmetry."""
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
        if not set(self.absolute_joints).issubset(known):
            raise ValueError("Unknown tracking joint")

    def reflection(self) -> tuple[list[int], list[float]]:
        """Require a signed involution only when the method uses reflection."""
        if self.mirror_pairs is None or self.negated_joints is None:
            raise ValueError(
                "Symmetry requires explicit mirror_pairs and negated_joints"
            )
        names = self.joint_names
        known = set(names)
        if not set(self.negated_joints).issubset(known):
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


def source_collision_overrides(urdf: str) -> dict[str, LinkPhysicsOverrideCfg]:
    """Prevent the importer from adding collision shapes to bare URDF links."""
    from embodichain.lab.sim.cfg import (
        CollisionPropertiesCfg,
        LinkPhysicsOverrideCfg,
        RigidBodyPhysicsCfg,
    )

    excluded = [
        re.escape(link.attrib["name"])
        for link in ET.fromstring(urdf).findall("link")
        if link.find("collision") is None
    ]
    if not excluded:
        return {}
    return {
        "source_without_collision": LinkPhysicsOverrideCfg(
            link_names_expr=excluded,
            attrs=RigidBodyPhysicsCfg(
                collision_props=CollisionPropertiesCfg(collision_enabled=False)
            ),
        )
    }


def _cache_collision_asset(source: Path, model: ET.Element) -> Path:
    """Publish a content-addressed URDF without changing the source or its meshes."""
    # DexSim resolves meshes relative to the derived URDF. Link each asset
    # folder once so auxiliary material and texture paths remain valid.
    meshes: dict[str, Path] = {}
    for mesh in model.iter("mesh"):
        local = Path(mesh.attrib["filename"])
        if (
            local.is_absolute()
            or ".." in local.parts
            or "://" in mesh.attrib["filename"]
        ):
            raise ValueError("Foot pad conversion requires local relative mesh names")
        name = local.parts[0]
        meshes[name] = (source.parent / name).resolve(strict=True)
    content = ET.tostring(model, encoding="utf-8", xml_declaration=True)
    key = sha256(
        b"\0".join([os.fsencode(source.name), content, *map(bytes, meshes.values())])
    ).hexdigest()
    cache = Path(EMBODICHAIN_DEFAULT_DATA_ROOT) / "derived" / "motion_tracking"
    target = cache / key
    path = target / source.name
    if not path.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as scratch:
            staged = Path(scratch) / "model"
            staged.mkdir()
            for name, asset in meshes.items():
                (staged / name).symlink_to(asset, target_is_directory=asset.is_dir())
            (staged / path.name).write_bytes(content)
            try:
                staged.rename(target)
            except OSError:
                if not path.is_file():  # A concurrent worker may have published it.
                    raise
    return path


def load_motion_profile(key: str) -> MotionProfile:
    """Load the shared kinematic layout without requiring a tracking task."""
    parts = key.split("/")
    if len(parts) != 2 or not all(p.isidentifier() for p in parts):
        raise ValueError("Expected a vendor/model motion profile")
    folder = files(__package__).joinpath(*parts)
    data = yaml.safe_load(folder.joinpath("motion.yaml").read_text())
    if "joint_names" not in data:
        robot = load_locomotion_robot_profile(data["robot"])["robot"]
        data["joint_names"] = robot["joint_names"]
        data["max_velocity"] = dict(
            zip(robot["joint_names"], robot["velocity_limit"], strict=True)
        )
    names = tuple(data["joint_names"])
    rest = data["rest"]
    if isinstance(rest, dict):
        if not set(rest).issubset(names):
            raise ValueError("Unknown resting joint in motion profile")
        data["rest"] = [rest.get(n, 0.0) for n in names]
    for name in ("joint_names", "rest", "feet"):
        if name in data:
            data[name] = tuple(data[name])
    profile = MotionProfile(**data)
    profile.validate()
    if (
        not names
        or len(set(names)) != len(names)
        or len(profile.rest) != len(names)
        or not all(map(math.isfinite, profile.rest))
        or (profile.max_velocity and set(profile.max_velocity) != set(names))
    ):
        raise ValueError("Invalid motion joint layout")
    if profile.foot_pad_centers is not None or profile.foot_pad_radius:
        if (
            not profile.feet
            or not profile.foot_pad_centers
            or not math.isfinite(profile.foot_pad_radius)
            or profile.foot_pad_radius <= 0
            or any(
                len(row) != 3 or not all(map(math.isfinite, row))
                for row in profile.foot_pad_centers
            )
        ):
            raise ValueError("Expected feet, finite pad centers and a positive radius")
    return profile


def load_tracking_profile(key: str) -> TrackingProfile:
    """Add task-specific controls and scoring to the shared motion profile."""
    layout = load_motion_profile(key)
    folder = files(__package__).joinpath(*key.split("/"))
    data = yaml.safe_load(folder.joinpath("tracking.yaml").read_text())
    names = layout.joint_names
    if "drives" not in data:
        p = load_locomotion_robot_profile(layout.robot)["robot"]
        if tuple(p["joint_names"]) != names:
            raise ValueError("Drive order differs from motion joint layout")
        data.update(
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
                )
            },
        )
    if layout.max_velocity:
        data["drives"]["max_velocity"] = layout.max_velocity
    for name in ("scale", "tracked_links", "absolute_joints", "head_geometry"):
        if name in data:
            data[name] = tuple(data[name])
    if "model_weights" in data:
        weights = yaml.safe_load(folder.joinpath(data["model_weights"]).read_text())
        data["model_weights"] = tuple(weights[n] for n in names)
    profile = TrackingProfile(**asdict(layout), **data)
    profile.validate()
    profile.validate_layout()
    if not profile.tracked_links:
        raise ValueError("Expected tracked links")
    if any(set(field) != set(names) for field in profile.drives.values()):
        raise ValueError("Tracking drives must match the ordered joints")
    if profile.head and (len(profile.head_geometry) != 4 or not profile.feet):
        raise ValueError("Contact metrics require head geometry and feet")
    return profile


def load_retarget_rig(
    key: str, *, asset: Path | None = None, source: Path | None = None
) -> RetargetRig:
    """Prefer explicit geometry, then the model declared by a prepared source."""
    from embodichain.data import get_data_path
    from embodichain.compute.motion import RetargetRig

    profile = load_motion_profile(key)
    if asset is None and source is not None:
        spec = source / "preparation.json"
        if spec.is_file():
            local = json.loads(spec.read_text(encoding="utf-8")).get("robot_file")
            if local:
                asset = (source / local).resolve()
                if not asset.is_relative_to(source.resolve()):
                    raise ValueError(
                        "Prepared robot_file must be inside the source directory"
                    )
    if asset is None:
        if not profile.replay_asset:
            raise ValueError("Retargeting requires a URDF asset")
        asset = Path(get_data_path(profile.replay_asset))
    file = files(__package__).joinpath(*key.split("/"), "retargeting.yaml")
    speeds = profile.max_velocity
    rig = RetargetRig(
        asset=profile.collision_asset(asset.expanduser().resolve(strict=True)),
        joints=profile.joint_names,
        rest=profile.rest,
        root=profile.root,
        rates=tuple(speeds[n] for n in profile.joint_names) if speeds else (),
        **yaml.safe_load(file.read_text(encoding="utf-8")),
    )
    rig.check()
    return rig
