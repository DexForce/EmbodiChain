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
from typing import Any, Literal

from ..._motion import load_tracking_profile, source_collision_overrides
from embodichain.lab.sim.cfg import (
    JointDrivePropertiesCfg,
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
    cfg.link_attrs = source_collision_overrides(source.read_text())
    if foot_collision == "spheres":
        cfg.fpath = str(load_tracking_profile("dexforce/h1").collision_asset(source))
    return cfg
