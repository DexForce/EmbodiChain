# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Reusable physical furniture, counters, workbenches, and articulated fixtures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = [
    "make_bedside_cabinet_articulation",
    "make_counter_cfg",
    "make_drawer_articulation",
    "make_floor_cfg",
    "make_microwave_articulation",
    "make_pedestal_cfg",
    "make_static_box_cfg",
    "make_workbench_cfg",
]


def _pbr_material(
    base_color: list[float],
    *,
    metallic: float = 0.0,
    roughness: float = 0.65,
) -> Any:
    from embodichain.lab.sim.material import VisualMaterialCfg

    return VisualMaterialCfg(
        base_color=list(base_color),
        metallic=float(metallic),
        roughness=float(roughness),
    )


def _surface_physics(
    *, static_friction: float = 0.85, dynamic_friction: float = 0.75
) -> Any:
    from embodichain.lab.sim.cfg import RigidBodyPhysicsCfg

    return RigidBodyPhysicsCfg.from_dict(
        {
            "material_props": {
                "static_friction": float(static_friction),
                "dynamic_friction": float(dynamic_friction),
                "restitution": 0.0,
            }
        }
    )


def make_static_box_cfg(
    uid: str,
    *,
    size: tuple[float, float, float],
    init_pos: tuple[float, float, float],
    init_rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    base_color: list[float] | None = None,
    metallic: float = 0.0,
    roughness: float = 0.65,
    static_friction: float = 0.85,
    dynamic_friction: float = 0.75,
) -> Any:
    """Create a static rigid box collider with calibrated PBR material."""
    from embodichain.lab.sim.cfg import RigidObjectCfg
    from embodichain.lab.sim.shapes import CubeCfg

    mat = (
        _pbr_material(base_color, metallic=metallic, roughness=roughness)
        if base_color is not None
        else None
    )
    return RigidObjectCfg(
        uid=uid,
        shape=CubeCfg(size=[float(v) for v in size], visual_material=mat),
        body_type="static",
        init_pos=tuple(float(v) for v in init_pos),
        init_rot=tuple(float(v) for v in init_rot),
        attrs=_surface_physics(
            static_friction=static_friction, dynamic_friction=dynamic_friction
        ),
    )


def make_floor_cfg(
    uid: str = "floor",
    *,
    size_xy: tuple[float, float] = (8.0, 8.0),
    thickness: float = 0.06,
    base_color: list[float] | None = None,
) -> Any:
    """Create a static Z=0 top-surface floor slab."""
    return make_static_box_cfg(
        uid,
        size=(size_xy[0], size_xy[1], thickness),
        init_pos=(0.0, 0.0, -thickness * 0.5),
        base_color=base_color or [0.42, 0.44, 0.47, 1.0],
        roughness=0.82,
        static_friction=0.95,
        dynamic_friction=0.85,
    )


def make_counter_cfg(
    uid: str,
    *,
    size: tuple[float, float, float],
    center_xy: tuple[float, float],
    base_z: float = 0.0,
    base_color: list[float] | None = None,
) -> Any:
    """Create a static kitchen counter module whose bottom rests at ``base_z``."""
    return make_static_box_cfg(
        uid,
        size=size,
        init_pos=(center_xy[0], center_xy[1], base_z + size[2] * 0.5),
        base_color=base_color or [0.84, 0.82, 0.78, 1.0],
        roughness=0.52,
        static_friction=0.9,
        dynamic_friction=0.8,
    )


def make_workbench_cfg(
    uid: str = "assembly_workbench",
    *,
    size: tuple[float, float, float] = (1.40, 0.80, 0.75),
    center_xy: tuple[float, float] = (0.0, 0.30),
    base_color: list[float] | None = None,
) -> Any:
    """Create a static industrial assembly workbench with matte steel-grey top."""
    return make_static_box_cfg(
        uid,
        size=size,
        init_pos=(center_xy[0], center_xy[1], size[2] * 0.5),
        base_color=base_color or [0.30, 0.34, 0.39, 1.0],
        metallic=0.25,
        roughness=0.55,
        static_friction=0.85,
        dynamic_friction=0.75,
    )


def make_pedestal_cfg(
    uid: str = "robot_pedestal",
    *,
    size: tuple[float, float, float] = (0.36, 0.36, 0.40),
    center_xy: tuple[float, float] = (0.0, -0.45),
    base_color: list[float] | None = None,
) -> Any:
    """Create a static robot mounting pedestal resting on Z=0."""
    return make_static_box_cfg(
        uid,
        size=size,
        init_pos=(center_xy[0], center_xy[1], size[2] * 0.5),
        base_color=base_color or [0.22, 0.25, 0.30, 1.0],
        metallic=0.4,
        roughness=0.45,
    )


def make_microwave_articulation(
    urdf_path: Path,
    *,
    uid: str = "microwave",
    init_pos: tuple[float, float, float] = (-0.34, 0.44, 0.40),
    init_rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    door_open_rad: float = 0.0,
) -> Any:
    """Create the calibrated articulated Microwave appliance fixture."""
    from embodichain.lab.sim.cfg import (
        ArticulationCfg,
        ArticulationRootPropertiesCfg,
        JointDrivePropertiesCfg,
        RigidBodyPhysicsCfg,
    )

    kwargs: dict[str, Any] = {
        "uid": uid,
        "fpath": str(urdf_path),
        "asset_physics_mode": "overlay",
        "root_props": ArticulationRootPropertiesCfg(fixed_base=True),
        "init_pos": tuple(float(v) for v in init_pos),
        "init_rot": tuple(float(v) for v in init_rot),
        "joint_drive_props": JointDrivePropertiesCfg(drive_type="none"),
        "attrs": RigidBodyPhysicsCfg.from_dict(
            {
                "material_props": {
                    "static_friction": 1.0,
                    "dynamic_friction": 1.0,
                }
            }
        ),
    }
    if abs(door_open_rad) > 1e-6:
        # Bind opening angle explicitly by joint name so backend joint order cannot
        # assign the door angle to button_joint.
        kwargs["init_qpos"] = [float(door_open_rad), 0.0, 0.0, 0.0]
        kwargs["init_qpos_joint_names"] = (
            "door_hinge",
            "turntable_joint",
            "knob_joint",
            "button_joint",
        )
    return ArticulationCfg(**kwargs)


def make_bedside_cabinet_articulation(
    urdf_path: Path,
    *,
    uid: str = "cabinet_drawer",
    init_pos: tuple[float, float, float] = (0.98, 0.36, 0.0),
    init_rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Any:
    """Create the calibrated articulated BedsideCabinet drawer fixture."""
    from embodichain.lab.sim.cfg import (
        ArticulationCfg,
        ArticulationRootPropertiesCfg,
        JointDrivePropertiesCfg,
        RigidBodyPhysicsCfg,
    )

    return ArticulationCfg(
        uid=uid,
        fpath=str(urdf_path),
        asset_physics_mode="overlay",
        root_props=ArticulationRootPropertiesCfg(fixed_base=True),
        init_pos=tuple(float(v) for v in init_pos),
        init_rot=tuple(float(v) for v in init_rot),
        joint_drive_props=JointDrivePropertiesCfg(drive_type="none", friction=0.1),
        attrs=RigidBodyPhysicsCfg.from_dict(
            {
                "material_props": {
                    "static_friction": 1.0,
                    "dynamic_friction": 1.0,
                }
            }
        ),
    )


def make_drawer_articulation(
    urdf_path: Path,
    *,
    uid: str = "drawer",
    init_pos: tuple[float, float, float] = (-1.10, 0.0, 0.0),
    init_rot: tuple[float, float, float] = (0.0, 0.0, 90.0),
) -> Any:
    """Create the calibrated articulated Drawer storage unit."""
    from embodichain.lab.sim.cfg import (
        ArticulationCfg,
        ArticulationRootPropertiesCfg,
        JointDrivePropertiesCfg,
        RigidBodyPhysicsCfg,
    )

    return ArticulationCfg(
        uid=uid,
        fpath=str(urdf_path),
        asset_physics_mode="overlay",
        root_props=ArticulationRootPropertiesCfg(fixed_base=True),
        init_pos=tuple(float(v) for v in init_pos),
        init_rot=tuple(float(v) for v in init_rot),
        joint_drive_props=JointDrivePropertiesCfg(drive_type="none", friction=0.1),
        attrs=RigidBodyPhysicsCfg.from_dict(
            {
                "material_props": {
                    "static_friction": 1.0,
                    "dynamic_friction": 1.0,
                }
            }
        ),
    )
