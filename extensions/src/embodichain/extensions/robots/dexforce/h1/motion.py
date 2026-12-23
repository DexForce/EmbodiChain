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

"""Floating-base DexForce H1 robot configuration for motion tracking."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any, Literal
import xml.etree.ElementTree as ET

from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT
from embodichain.lab.sim.cfg import (
    CollisionPropertiesCfg,
    JointDrivePropertiesCfg,
    LinkPhysicsOverrideCfg,
    RigidBodyPhysicsCfg,
)

from .cfg import DexforceH1Cfg

__all__ = ["h1_motion_robot_cfg"]

# Ankle-local (fore-aft position, lateral half-width) in millimetres.
# Each nonzero width gives a pair of pads. The lowest point is z = -41 mm.
_SOLE_MM = ((-89, 0), (-80, 19), (-55, 31), (75, 39), (140, 21), (149, 0))


def _sphere_urdf(source: Path, model: ET.Element) -> Path:
    """Replace only the two foot boxes in an isolated, reusable H1 description."""
    positions = [(x, y) for x, w in _SOLE_MM for y in ((-w, w) if w else (0,))]
    for side in ("l", "r"):
        name = f"{side}_ankle_x_link"
        foot = model.find(f"link[@name='{name}']")
        if (
            foot is None
            or len(foot.findall("collision")) != 1
            or foot.find("collision/geometry/box") is None
        ):
            raise ValueError(f"Expected one H1 foot box on {name}.")
        foot.remove(foot.findall("collision")[0])
        for i, (x, y) in enumerate(positions):
            pad = ET.SubElement(foot, "collision", name=f"{side}_foot_pad_{i}")
            ET.SubElement(pad, "origin", xyz=f"{x/1000:g} {y/1000:g} -0.036")
            ET.SubElement(ET.SubElement(pad, "geometry"), "sphere", radius="0.005")

    # DexSim resolves mesh paths relative to the URDF. Share the source GLBs
    # and include their directory in the key so different asset roots never mix.
    content = ET.tostring(model, encoding="utf-8", xml_declaration=True)
    glb = (
        (source.parent / "glb").resolve(strict=True)
        if model.find(".//mesh") is not None
        else None
    )
    key = sha256((bytes(glb) if glb is not None else b"") + b"\0" + content).hexdigest()
    cache = Path(EMBODICHAIN_DEFAULT_DATA_ROOT) / "derived" / "DexforceH1" / "motion"
    target = cache / key
    path = target / "h1.urdf"
    if not path.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as scratch:
            staged = Path(scratch) / "model"
            staged.mkdir()
            if glb is not None:
                (staged / "glb").symlink_to(glb, target_is_directory=True)
            (staged / path.name).write_bytes(content)
            try:
                staged.rename(target)
            except OSError:
                # A second training process may have published the same model.
                if not path.is_file():
                    raise
    return path


def h1_motion_robot_cfg(
    *,
    foot_collision: Literal["box", "spheres"] = "box",
    fpath: str | None = None,
    joint_drive_props: JointDrivePropertiesCfg | dict[str, Any] | None = None,
) -> DexforceH1Cfg:
    """Build a floating, self-colliding H1 for motion training and replay.

    Args:
        foot_collision: Keep the authored boxes or use ten 5 mm spheres per foot.
        fpath: Optional H1 URDF. Mesh references require a sibling glb directory.
        joint_drive_props: Optional training-specific drive calibration.

    Returns:
        A fresh robot configuration for SimulationManager.add_robot. Only links
        with authored collision geometry participate in rigid contacts.

    Raises:
        ValueError: If the selection is unknown or a foot box cannot be replaced.
    """
    if foot_collision not in ("box", "spheres"):
        raise ValueError(
            f"Unknown H1 foot_collision {foot_collision!r}. Expected 'box' or 'spheres'."
        )
    fields: dict[str, Any] = {
        "root_props": {"fixed_base": False, "self_collision_enabled": True},
        "build_pk_chain": False,
        "solver_cfg": {},
    }
    if fpath is not None:
        fields["fpath"] = fpath
    if joint_drive_props is not None:
        fields["joint_drive_props"] = joint_drive_props
    cfg = DexforceH1Cfg.from_dict(fields)
    source = Path(cfg.fpath)
    model = ET.parse(source).getroot()
    # DexSim #301: the Skeleton importer may synthesize collision meshes from
    # visuals. Use the source declarations, not the already populated cache.
    visual_only = [
        re.escape(link.attrib["name"])
        for link in model.iterfind("link")
        if link.find("visual") is not None and link.find("collision") is None
    ]
    if visual_only:
        cfg.link_attrs = {
            "h1_visual_only": LinkPhysicsOverrideCfg(
                link_names_expr=visual_only,
                attrs=RigidBodyPhysicsCfg(
                    collision_props=CollisionPropertiesCfg(
                        collision_enabled=False, contact_offset=None, rest_offset=None
                    )
                ),
            )
        }
    if foot_collision == "spheres":
        cfg.fpath = str(_sphere_urdf(source, model))
    return cfg
