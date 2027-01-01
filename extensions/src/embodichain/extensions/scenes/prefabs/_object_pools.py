# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Reusable object pools and trays with calibrated physics and Z-up bounds."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ._assets import load_zup_mesh

__all__ = [
    "build_assembly_bin_cfg",
    "build_assembly_tray_cfg",
    "build_kitchen_prop_pool",
]


def _dynamic_physics(
    *,
    mass: float,
    static_friction: float = 0.8,
    dynamic_friction: float = 0.7,
    restitution: float = 0.0,
) -> Any:
    from embodichain.lab.sim.cfg import RigidBodyPhysicsCfg

    return RigidBodyPhysicsCfg.from_dict(
        {
            "mass_props": {"mass": float(mass)},
            "material_props": {
                "static_friction": float(static_friction),
                "dynamic_friction": float(dynamic_friction),
                "restitution": float(restitution),
            },
        }
    )


def build_assembly_tray_cfg(
    tray_glb_path: Path,
    *,
    uid: str = "parts_tray",
    init_pos: tuple[float, float, float],
    init_rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 0.9,
    needs_rendering: bool = False,
) -> tuple[Any, tuple[float, float, float], tuple[float, float, float]]:
    """Build a static Z-up ``PlasticTray`` bin using triangle_mesh collision.

    Returns ``(RigidObjectCfg, bmin_zup, bmax_zup)``.
    """
    from embodichain.lab.sim.cfg import (
        RigidBodyPhysicsCfg,
        RigidObjectCfg,
        VisualElementCfg,
    )
    from embodichain.lab.sim.material import VisualMaterialCfg
    from embodichain.lab.sim.shapes import MeshCfg, MeshCollisionCfg

    verts, faces, bmin, bmax = load_zup_mesh(tray_glb_path, scale=scale, source_up="Y")
    visuals = (
        [
            VisualElementCfg(
                representation=MeshCfg(fpath=str(tray_glb_path)),
                scale=float(scale),
            )
        ]
        if needs_rendering
        else None
    )
    cfg = RigidObjectCfg(
        uid=uid,
        shape=MeshCfg(
            vertices=verts,
            triangles=faces,
            collision=MeshCollisionCfg(approximation="triangle_mesh"),
            visual_material=VisualMaterialCfg(
                base_color=[0.18, 0.42, 0.68, 1.0], roughness=0.45
            ),
        ),
        visuals=visuals,
        body_type="static",
        init_pos=(
            float(init_pos[0]),
            float(init_pos[1]),
            float(init_pos[2]) - float(bmin[2]),
        ),
        init_rot=tuple(float(v) for v in init_rot),
        attrs=RigidBodyPhysicsCfg.from_dict(
            {
                "material_props": {
                    "static_friction": 0.75,
                    "dynamic_friction": 0.65,
                    "restitution": 0.0,
                }
            }
        ),
    )
    return cfg, bmin, bmax


def build_assembly_bin_cfg(
    bin_obj_path: Path,
    *,
    uid: str = "metal_bin",
    init_pos: tuple[float, float, float],
    init_rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 0.85,
    needs_rendering: bool = False,
) -> tuple[Any, tuple[float, float, float], tuple[float, float, float]]:
    """Build a static Z-up ``ContainerMetal`` output bin with triangle_mesh collision."""
    from embodichain.lab.sim.cfg import (
        RigidBodyPhysicsCfg,
        RigidObjectCfg,
        VisualElementCfg,
    )
    from embodichain.lab.sim.material import VisualMaterialCfg
    from embodichain.lab.sim.shapes import MeshCfg, MeshCollisionCfg

    verts, faces, bmin, bmax = load_zup_mesh(bin_obj_path, scale=scale, source_up="Z")
    visuals = (
        [
            VisualElementCfg(
                representation=MeshCfg(fpath=str(bin_obj_path)),
                scale=float(scale),
            )
        ]
        if needs_rendering
        else None
    )
    cfg = RigidObjectCfg(
        uid=uid,
        shape=MeshCfg(
            vertices=verts,
            triangles=faces,
            collision=MeshCollisionCfg(approximation="triangle_mesh"),
            visual_material=VisualMaterialCfg(
                base_color=[0.58, 0.61, 0.65, 1.0], metallic=0.8, roughness=0.35
            ),
        ),
        visuals=visuals,
        body_type="static",
        init_pos=(
            float(init_pos[0]),
            float(init_pos[1]),
            float(init_pos[2]) - float(bmin[2]),
        ),
        init_rot=tuple(float(v) for v in init_rot),
        attrs=RigidBodyPhysicsCfg.from_dict(
            {
                "material_props": {
                    "static_friction": 0.65,
                    "dynamic_friction": 0.55,
                    "restitution": 0.0,
                }
            }
        ),
    )
    return cfg, bmin, bmax


def build_kitchen_prop_pool(
    asset_paths: Mapping[str, Path],
    *,
    surface_z: float,
    clutter_level: str = "standard",
) -> tuple[list[Any], dict[str, tuple[float, float]]]:
    """Build calibrated manipulable kitchen tabletop props resting on ``surface_z``.

    Returns ``(entity_cfgs, half_extents_xy_by_uid)``.
    """
    from embodichain.lab.sim.cfg import RigidObjectCfg
    from embodichain.lab.sim.material import VisualMaterialCfg
    from embodichain.lab.sim.shapes import (
        CubeCfg,
        CylinderCfg,
        MeshCfg,
        MeshCollisionCfg,
    )

    props: list[Any] = []
    half_extents: dict[str, tuple[float, float]] = {}

    if "coffee_cup" in asset_paths:
        verts, faces, bmin, bmax = load_zup_mesh(
            asset_paths["coffee_cup"], scale=1.0, source_up="Z"
        )
        props.append(
            RigidObjectCfg(
                uid="coffee_cup",
                shape=MeshCfg(
                    vertices=verts,
                    triangles=faces,
                    collision=MeshCollisionCfg(approximation="convex_hull"),
                    visual_material=VisualMaterialCfg(
                        base_color=[0.92, 0.90, 0.86, 1.0], roughness=0.32
                    ),
                ),
                body_type="dynamic",
                init_pos=(0.30, 0.28, surface_z - bmin[2] + 0.001),
                attrs=_dynamic_physics(mass=0.18),
            )
        )
        half_extents["coffee_cup"] = (
            max((bmax[0] - bmin[0]) * 0.5, 0.025),
            max((bmax[1] - bmin[1]) * 0.5, 0.025),
        )

    props.append(
        RigidObjectCfg(
            uid="prep_block",
            shape=CubeCfg(
                size=[0.055, 0.055, 0.055],
                visual_material=VisualMaterialCfg(
                    base_color=[0.84, 0.36, 0.22, 1.0], roughness=0.5
                ),
            ),
            body_type="dynamic",
            init_pos=(0.14, 0.34, surface_z + 0.0285),
            attrs=_dynamic_physics(mass=0.09),
        )
    )
    half_extents["prep_block"] = (0.032, 0.032)

    if clutter_level in {"standard", "dense"}:
        props.append(
            RigidObjectCfg(
                uid="condiment_box",
                shape=CubeCfg(
                    size=[0.065, 0.045, 0.095],
                    visual_material=VisualMaterialCfg(
                        base_color=[0.24, 0.56, 0.42, 1.0], roughness=0.48
                    ),
                ),
                body_type="dynamic",
                init_pos=(0.44, 0.48, surface_z + 0.0485),
                attrs=_dynamic_physics(mass=0.14),
            )
        )
        half_extents["condiment_box"] = (0.038, 0.028)

        if "paper_cup" in asset_paths:
            verts, faces, bmin, bmax = load_zup_mesh(
                asset_paths["paper_cup"], scale=1.0, source_up="Z"
            )
            props.append(
                RigidObjectCfg(
                    uid="paper_cup",
                    shape=MeshCfg(
                        vertices=verts,
                        triangles=faces,
                        collision=MeshCollisionCfg(approximation="convex_hull"),
                        visual_material=VisualMaterialCfg(
                            base_color=[0.95, 0.94, 0.90, 1.0], roughness=0.7
                        ),
                    ),
                    body_type="dynamic",
                    init_pos=(0.56, 0.26, surface_z - bmin[2] + 0.001),
                    attrs=_dynamic_physics(mass=0.06),
                )
            )
            half_extents["paper_cup"] = (
                max((bmax[0] - bmin[0]) * 0.5, 0.04),
                max((bmax[1] - bmin[1]) * 0.5, 0.04),
            )

    if clutter_level == "dense":
        props.append(
            RigidObjectCfg(
                uid="spice_jar",
                shape=CylinderCfg(
                    radius=0.028,
                    half_height=0.044,
                    visual_material=VisualMaterialCfg(
                        base_color=[0.88, 0.68, 0.18, 1.0], roughness=0.35
                    ),
                ),
                body_type="dynamic",
                init_pos=(0.24, 0.52, surface_z + 0.045),
                attrs=_dynamic_physics(mass=0.15),
            )
        )
        half_extents["spice_jar"] = (0.034, 0.034)

        if "bottle" in asset_paths:
            verts, faces, bmin, bmax = load_zup_mesh(
                asset_paths["bottle"], scale=0.85, source_up="Z"
            )
            props.append(
                RigidObjectCfg(
                    uid="drink_bottle",
                    shape=MeshCfg(
                        vertices=verts,
                        triangles=faces,
                        collision=MeshCollisionCfg(approximation="convex_hull"),
                        visual_material=VisualMaterialCfg(
                            base_color=[0.22, 0.48, 0.78, 1.0], roughness=0.25
                        ),
                    ),
                    body_type="dynamic",
                    init_pos=(0.64, 0.44, surface_z - bmin[2] + 0.001),
                    attrs=_dynamic_physics(mass=0.28),
                )
            )
            half_extents["drink_bottle"] = (
                max((bmax[0] - bmin[0]) * 0.5, 0.035),
                max((bmax[1] - bmin[1]) * 0.5, 0.035),
            )

    return props, half_extents
