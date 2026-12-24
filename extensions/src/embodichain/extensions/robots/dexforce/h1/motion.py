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

from pathlib import Path
import re
from typing import Any, Literal
import xml.etree.ElementTree as ET

from ..._motion import load_tracking_profile
from embodichain.lab.sim.cfg import (
    CollisionPropertiesCfg,
    JointDrivePropertiesCfg,
    LinkPhysicsOverrideCfg,
    RigidBodyPhysicsCfg,
)

from .cfg import DexforceH1Cfg

__all__ = ["h1_motion_robot_cfg"]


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
        cfg.fpath = str(load_tracking_profile("dexforce/h1").collision_asset(source))
    return cfg
