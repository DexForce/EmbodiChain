# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Pure-metadata official scene catalog registered via ``embodichain.scenes``.

Keep this module strictly free of runtime imports (no ``torch``, ``dexsim``,
``open3d``, ``embodichain.lab``, or ``embodichain.data``) so cold CLI and MCP
discovery stays lightweight.
"""

from __future__ import annotations

from typing import Any

_USD_PROVIDER = "embodichain.extensions.scenes._providers:UsdDataSceneProvider"
_KITCHEN_WORKCELL_PROVIDER = (
    "embodichain.extensions.scenes._providers:KitchenWorkcellSceneProvider"
)
_CABINET_WORKCELL_PROVIDER = (
    "embodichain.extensions.scenes._providers:CabinetStorageWorkcellSceneProvider"
)
_TABLETOP_RECIPE_PROVIDER = (
    "embodichain.extensions.scenes._providers:TabletopFourBasesSceneProvider"
)

_ROOM_PROVIDER_BASE = {
    "camera_eye": [2.2, -2.0, 1.8],
    "camera_target": [0.4, 0.0, 0.8],
}


def _simready_room_spec(
    scene_id: str,
    title: str,
    asset_class: str,
    subdir: str,
    *,
    floor_bounds_note: str,
    rendering: str = "unverified",
    physical_stepping: str = "unverified",
) -> dict[str, Any]:
    return {
        "scene_id": scene_id,
        "title": title,
        "description": (
            f"SimReady room USD bundle ({asset_class}) with Z-up metre GLB visuals "
            f"and a static USD floor collider ({floor_bounds_note})."
        ),
        "kind": "usd",
        "provider_path": _USD_PROVIDER,
        "runtime": {
            "physics_backends": ("default", "newton"),
            "default_physics_backend": "newton",
            "coordinate_frame": "Z-up",
            "units": "m",
            "enable_ground_plane": False,
            "visual_only": False,
            "deterministic_reset": True,
            "supports_viewer": True,
            "supports_viser": True,
            "supports_web": True,
            "supports_headless": True,
            "default_physics_dt": 0.01,
        },
        "anchors": (
            {
                "name": "robot_mount_center",
                "pos": (0.0, 0.0, 0.0),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "robot_mount",
                "description": "Centered floor mount in Z-up metres.",
            },
            {
                "name": "camera_overview",
                "pos": (2.2, -2.0, 1.8),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "camera_view",
                "description": "Interior overview camera position.",
            },
        ),
        "entities": (
            {
                "uid": "floor",
                "kind": "static_collider",
                "body_type": "static",
                "has_collider": True,
                "role": "floor",
                "source_asset": f"{asset_class}/{subdir}/collision/floor.usda",
            },
            {
                "uid": "room_visual",
                "kind": "visual",
                "has_collider": False,
                "role": "room_shell",
                "source_asset": f"{asset_class}/{subdir}/visual/room.glb",
            },
        ),
        "artifacts": {
            "requires_prepare": True,
            "data_assets": (asset_class,),
            "entry_path": f"{asset_class}/{subdir}/{subdir}.usda",
            "source": "DexForceAI/embodichain_data",
            "license": None,
            "attribution": (
                f"Official EmbodiChain {asset_class} room archive; retains original "
                "source materials and reports under the extracted bundle."
            ),
        },
        "evidence": {
            "rendering": rendering,
            "physical_stepping": physical_stepping,
            "robot_interaction": "unverified",
            "task_execution": "unverified",
            "rl_readiness": "unverified",
            "notes": {
                "scope": "Floor has a static collider; walls and room decor are visual-only.",
            },
        },
        "tags": ("room", "simready", "usd", "static-floor"),
        "source": "official",
        "status": "verified",
        "provider_config": {
            **_ROOM_PROVIDER_BASE,
            "data_asset": asset_class,
            "entry_subpath": f"{asset_class}/{subdir}/{subdir}.usda",
        },
    }


def _gaussian_scene_spec(
    scene_id: str,
    title: str,
    asset_class: str,
    *,
    description: str,
    license_name: str | None,
    attribution: str,
) -> dict[str, Any]:
    return {
        "scene_id": scene_id,
        "title": title,
        "description": description,
        "kind": "usd",
        "provider_path": _USD_PROVIDER,
        "runtime": {
            "physics_backends": ("default", "newton"),
            "default_physics_backend": "default",
            "coordinate_frame": "Z-up",
            "units": "m",
            "enable_ground_plane": False,
            "visual_only": True,
            "deterministic_reset": True,
            "supports_viewer": True,
            "supports_viser": False,
            "supports_web": True,
            "supports_headless": True,
            "default_physics_dt": 0.01,
        },
        "anchors": (
            {
                "name": "origin",
                "pos": (0.0, 0.0, 0.0),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "generic",
                "description": "Captured scene origin in Z-up metres.",
            },
        ),
        "entities": (
            {
                "uid": "gaussian_background",
                "kind": "visual",
                "has_collider": False,
                "role": "visual_background",
                "source_asset": f"{asset_class}/asset.usda",
            },
        ),
        "artifacts": {
            "requires_prepare": True,
            "data_assets": (asset_class,),
            "entry_path": f"{asset_class}/asset.usda",
            "revision": "3ec5b1fb7d320599c54f07bc20d4c49d570a2e2b",
            "source": "DexForceAI/embodichain_data",
            "license": license_name,
            "attribution": attribution,
        },
        "evidence": {
            "rendering": "unverified",
            "physical_stepping": "unsupported",
            "robot_interaction": "unsupported",
            "task_execution": "unsupported",
            "rl_readiness": "unsupported",
            "notes": {
                "scope": "Visual-only 3D Gaussian Splatting background with no colliders.",
            },
        },
        "tags": ("gaussian", "3dgs", "visual-only", "usd"),
        "source": "official",
        "status": "example",
        "provider_config": {
            "data_asset": asset_class,
            "entry_subpath": f"{asset_class}/asset.usda",
            "camera_eye": [1.6, -1.6, 1.4],
            "camera_target": [0.0, 0.0, 0.3],
        },
    }


SCENE_SPECS: dict[str, dict[str, Any]] = {
    "kitchen-appliance-workcell": {
        "scene_id": "kitchen-appliance-workcell",
        "title": "Kitchen Appliance Workcell",
        "description": (
            "Interactive SimReady kitchen counter workcell combining an articulated "
            "microwave (hinged door, turntable, knob, button), an articulated "
            "under-counter cabinet drawer, manipulable tabletop props, and an "
            "optional DemoStudio visual shell skipped in headless mode."
        ),
        "kind": "hybrid",
        "provider_path": _KITCHEN_WORKCELL_PROVIDER,
        "runtime": {
            "physics_backends": ("default", "newton"),
            "default_physics_backend": "newton",
            "coordinate_frame": "Z-up",
            "units": "m",
            "enable_ground_plane": False,
            "visual_only": False,
            "deterministic_reset": True,
            "supports_viewer": True,
            "supports_viser": True,
            "supports_web": True,
            "supports_headless": True,
            "default_physics_dt": 0.01,
        },
        "anchors": (
            {
                "name": "robot_mount_front",
                "pos": (0.0, -0.45, 0.40),
                "rot_euler_xyz_deg": (0.0, 0.0, 90.0),
                "role": "robot_mount",
                "description": "Tabletop manipulator pedestal mount facing +Y toward the appliances.",
            },
            {
                "name": "robot_mount_mobile",
                "pos": (0.0, -0.95, 0.0),
                "rot_euler_xyz_deg": (0.0, 0.0, 90.0),
                "role": "robot_mount",
                "description": "Floor mount for a mobile manipulator or humanoid facing +Y.",
            },
            {
                "name": "countertop_center",
                "pos": (0.25, 0.36, 0.40),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "workspace",
                "description": "Right-hand countertop prep workspace at Z=0.40 m.",
            },
            {
                "name": "microwave_front",
                "pos": (-0.34, 0.12, 0.40),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "workspace",
                "description": "Approach anchor in front of the microwave door handle.",
            },
            {
                "name": "drawer_front",
                "pos": (0.98, -0.05, 0.0),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "workspace",
                "description": "Approach anchor in front of the sliding cabinet drawer.",
            },
            {
                "name": "camera_overview",
                "pos": (1.45, -1.65, 1.55),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "camera_view",
                "description": "Three-quarter overview camera framing counter, microwave, and cabinet.",
            },
        ),
        "entities": (
            {
                "uid": "floor",
                "kind": "static_collider",
                "body_type": "static",
                "has_collider": True,
                "role": "floor",
            },
            {
                "uid": "work_counter",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "support_surface",
            },
            {
                "uid": "robot_pedestal",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "robot_support",
            },
            {
                "uid": "microwave",
                "kind": "articulation",
                "has_collider": True,
                "mass_kg": 11.4,
                "role": "appliance",
                "source_asset": "Microwave/microwave.urdf",
                "joints": (
                    {
                        "name": "door_hinge",
                        "joint_type": "revolute",
                        "limits": (0.0, 1.91986218),
                        "role": "door",
                    },
                    {
                        "name": "turntable_joint",
                        "joint_type": "continuous",
                        "role": "turntable",
                    },
                    {
                        "name": "knob_joint",
                        "joint_type": "revolute",
                        "limits": (-2.35619449, 2.35619449),
                        "role": "dial",
                    },
                    {
                        "name": "button_joint",
                        "joint_type": "prismatic",
                        "limits": (0.0, 0.006),
                        "role": "button",
                    },
                ),
            },
            {
                "uid": "cabinet_drawer",
                "kind": "articulation",
                "has_collider": True,
                "role": "storage",
                "source_asset": "BedsideCabinet/bedside_cabinet.urdf",
                "joints": (
                    {
                        "name": "cabinet_to_drawer",
                        "joint_type": "prismatic",
                        "limits": (0.0, 0.228),
                        "role": "drawer",
                    },
                ),
            },
            {
                "uid": "coffee_cup",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.18,
                "role": "manipulable_object",
                "source_asset": "CoffeeCup/cup.ply",
            },
            {
                "uid": "prep_block",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.08,
                "role": "manipulable_object",
            },
            {
                "uid": "condiment_box",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.12,
                "role": "manipulable_object",
            },
        ),
        "artifacts": {
            "requires_prepare": True,
            "data_assets": ("Microwave", "BedsideCabinet", "CoffeeCup", "DemoStudio"),
            "source": "DexForceAI/embodichain_data",
            "license": "Apache-2.0",
            "attribution": (
                "Composed from official EmbodiChain Microwave, BedsideCabinet, "
                "CoffeeCup, and optional DemoStudio visual shell bundles."
            ),
        },
        "evidence": {
            "rendering": "verified",
            "physical_stepping": "verified",
            "robot_interaction": "unverified",
            "task_execution": "unverified",
            "rl_readiness": "unverified",
            "notes": {
                "presentation": "DemoStudio room shell is presentation-only and skipped headless.",
                "verified_backends": "default (CPU) and newton (CUDA) stepping, restore_state, repeat, and hybrid render.",
            },
        },
        "tags": (
            "kitchen",
            "interactive",
            "articulated",
            "simready",
            "workcell",
            "microwave",
            "drawer",
        ),
        "source": "official",
        "status": "verified",
        "provider_config": {
            "presentation_room_asset": "DemoStudio/demo_studio/visual/room.glb",
            "camera_eye": [1.45, -1.65, 1.55],
            "camera_target": [0.10, 0.35, 0.45],
        },
    },
    "cabinet-storage-workcell": {
        "scene_id": "cabinet-storage-workcell",
        "title": "Cabinet Storage Workcell",
        "description": (
            "Reusable articulated drawer-storage physical workcell matching the "
            "drawer_storage manipulation environment: fixed-base sliding drawer, "
            "pickup table, robot pedestal, and graspable cube."
        ),
        "kind": "fragment",
        "provider_path": _CABINET_WORKCELL_PROVIDER,
        "runtime": {
            "physics_backends": ("default", "newton"),
            "default_physics_backend": "default",
            "coordinate_frame": "Z-up",
            "units": "m",
            "enable_ground_plane": True,
            "visual_only": False,
            "deterministic_reset": True,
            "supports_viewer": True,
            "supports_viser": True,
            "supports_web": True,
            "supports_headless": True,
            "default_physics_dt": 0.01,
        },
        "anchors": (
            {
                "name": "robot_mount",
                "pos": (-0.10, 0.0, 0.20),
                "rot_euler_xyz_deg": (0.0, 0.0, 180.0),
                "role": "robot_mount",
                "description": "Robot pedestal top aligned with the drawer_storage task.",
            },
            {
                "name": "pickup_surface",
                "pos": (-0.35, 0.45, 0.40),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "workspace",
                "description": "Pickup table top supporting the storage cube.",
            },
            {
                "name": "drawer_front",
                "pos": (-0.75, 0.0, 0.0),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "workspace",
                "description": "Front clearance zone of the sliding cabinet drawer.",
            },
            {
                "name": "camera_overview",
                "pos": (0.75, -1.35, 1.30),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "camera_view",
                "description": "Overview framing drawer, pedestal, and pickup table.",
            },
        ),
        "entities": (
            {
                "uid": "pickup_table",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "support_surface",
            },
            {
                "uid": "robot_pedestal",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "robot_support",
            },
            {
                "uid": "cube",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.05,
                "role": "manipulable_object",
            },
            {
                "uid": "drawer",
                "kind": "articulation",
                "has_collider": True,
                "role": "storage",
                "source_asset": "Drawer/model_split_links_with_inertials.urdf",
                "joints": (
                    {
                        "name": "cabinet_to_drawer",
                        "joint_type": "prismatic",
                        "limits": (0.0, 0.285),
                        "role": "drawer",
                    },
                ),
            },
        ),
        "artifacts": {
            "requires_prepare": True,
            "data_assets": ("Drawer",),
            "source": "DexForceAI/embodichain_data",
            "license": "Apache-2.0",
            "attribution": (
                "Shared physical workcell using the official EmbodiChain Drawer URDF."
            ),
        },
        "evidence": {
            "rendering": "verified",
            "physical_stepping": "verified",
            "robot_interaction": "unverified",
            "task_execution": "unverified",
            "rl_readiness": "unverified",
            "notes": {
                "alignment": "Geometry and joint friction match drawer_storage/env.yaml.",
                "verified_backends": "default (CPU) and newton (CUDA) stepping, restore_state, repeat, and hybrid render.",
            },
        },
        "tags": (
            "storage",
            "drawer",
            "interactive",
            "articulated",
            "simready",
            "workcell",
        ),
        "source": "official",
        "status": "verified",
        "provider_config": {
            "camera_eye": [0.75, -1.35, 1.30],
            "camera_target": [-0.55, 0.15, 0.35],
        },
    },
    "tabletop-four-bases": {
        "scene_id": "tabletop-four-bases",
        "title": "Tabletop Four Bases (Procedural SceneRecipe)",
        "description": (
            "Seeded procedural tabletop layout built from TabletopFourBases via "
            "lab.sim.scene.SceneRecipe: four support-group bases (serving tray, "
            "cutting board, tray, saucer) and their supported tabletop objects."
        ),
        "kind": "procedural",
        "provider_path": _TABLETOP_RECIPE_PROVIDER,
        "runtime": {
            "physics_backends": ("default", "newton"),
            "default_physics_backend": "newton",
            "coordinate_frame": "Z-up",
            "units": "m",
            "enable_ground_plane": True,
            "visual_only": False,
            "deterministic_reset": True,
            "supports_viewer": True,
            "supports_viser": True,
            "supports_web": True,
            "supports_headless": True,
            "default_physics_dt": 0.01,
            "default_seed": 7,
        },
        "anchors": (
            {
                "name": "robot_mount_front",
                "pos": (0.0, -0.95, 0.0),
                "rot_euler_xyz_deg": (0.0, 0.0, 90.0),
                "role": "robot_mount",
                "description": "Floor mount centered in front of the dining table.",
            },
            {
                "name": "tabletop_center",
                "pos": (0.0, 0.0, 0.9935),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "workspace",
                "description": "Measured tabletop support surface center.",
            },
            {
                "name": "camera_overview",
                "pos": (0.0, -1.55, 1.95),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "camera_view",
                "description": "Elevated overview of all four tabletop base groups.",
            },
        ),
        "entities": (
            {
                "uid": "table",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "mass_kg": 10.0,
                "role": "support_surface",
                "source_asset": "TabletopFourBases/scene_export/mesh_assets/table/table.glb",
            },
            {
                "uid": "serving_tray_001",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "base_tray",
            },
            {
                "uid": "bottle_001",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.01,
                "role": "manipulable_object",
            },
            {
                "uid": "mug_001",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.01,
                "role": "manipulable_object",
            },
            {
                "uid": "cutting_board_001",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "base_board",
            },
            {
                "uid": "apple_001",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.01,
                "role": "manipulable_object",
            },
            {
                "uid": "orange_001",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.01,
                "role": "manipulable_object",
            },
            {
                "uid": "tray_001",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "base_tray",
            },
            {
                "uid": "cube_001",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.01,
                "role": "manipulable_object",
            },
            {
                "uid": "cylinder_001",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.01,
                "role": "manipulable_object",
            },
            {
                "uid": "saucer_001",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "base_saucer",
            },
            {
                "uid": "mug_002",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.01,
                "role": "manipulable_object",
            },
        ),
        "artifacts": {
            "requires_prepare": True,
            "data_assets": ("TabletopFourBases",),
            "entry_path": "TabletopFourBases/scene_export/scene_config.json",
            "source": "DexForceAI/embodichain_data",
            "license": "Apache-2.0",
            "attribution": "Official EmbodiChain TabletopFourBases portable scene export.",
        },
        "evidence": {
            "rendering": "verified",
            "physical_stepping": "verified",
            "robot_interaction": "unverified",
            "task_execution": "unverified",
            "rl_readiness": "unverified",
            "notes": {
                "recipe": "Supports seeded XY placement via lab.sim.scene.SceneRecipe.",
                "verified_backends": "default (CPU) and newton (CUDA) stepping, restore_state, repeat, and hybrid render.",
            },
        },
        "tags": ("tabletop", "procedural", "scene-recipe", "interactive", "simready"),
        "source": "official",
        "status": "verified",
        "provider_config": {
            "data_asset": "TabletopFourBases",
            "export_subpath": "TabletopFourBases/scene_export",
            "camera_eye": [0.0, -1.55, 1.95],
            "camera_target": [0.0, 0.0, 1.05],
        },
    },
    "demo-studio": _simready_room_spec(
        "demo-studio",
        "Demo Studio Room",
        "DemoStudio",
        "demo_studio",
        floor_bounds_note="5.6 x 5.2 m floor top at Z=0",
        rendering="verified",
        physical_stepping="verified",
    ),
    "wood-lab": _simready_room_spec(
        "wood-lab",
        "Wood Lab Room",
        "WoodLab",
        "wood_lab",
        floor_bounds_note="static USD floor collider",
    ),
    "industrial-workshop": _simready_room_spec(
        "industrial-workshop",
        "Industrial Workshop Room",
        "IndustrialWorkshop",
        "industrial_workshop",
        floor_bounds_note="static USD floor collider",
    ),
    "clean-lab": _simready_room_spec(
        "clean-lab",
        "Clean Lab Room",
        "CleanLab",
        "clean_lab",
        floor_bounds_note="static USD floor collider",
    ),
    "g1-rough-terrains": {
        "scene_id": "g1-rough-terrains",
        "title": "Unitree G1 Rough Terrains",
        "description": (
            "Locomotion rough terrain asset bundle registered through "
            "G1RoughTerrains for Newton uneven-terrain experiments."
        ),
        "kind": "usd",
        "provider_path": _USD_PROVIDER,
        "runtime": {
            "physics_backends": ("newton",),
            "default_physics_backend": "newton",
            "coordinate_frame": "Z-up",
            "units": "m",
            "enable_ground_plane": False,
            "visual_only": False,
            "deterministic_reset": True,
            "supports_viewer": True,
            "supports_viser": True,
            "supports_web": True,
            "supports_headless": True,
            "default_physics_dt": 0.005,
        },
        "anchors": (
            {
                "name": "robot_spawn_origin",
                "pos": (0.0, 0.0, 0.8),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "robot_mount",
                "description": "Default bipedal spawn elevation above terrain origin.",
            },
        ),
        "entities": (
            {
                "uid": "terrain",
                "kind": "terrain",
                "body_type": "static",
                "has_collider": True,
                "role": "terrain",
                "source_asset": "G1RoughTerrains",
            },
        ),
        "artifacts": {
            "requires_prepare": True,
            "data_assets": ("G1RoughTerrains",),
            "source": "DexForceAI/embodichain_data",
            "license": None,
            "attribution": "EmbodiChain G1RoughTerrains locomotion terrain bundle.",
        },
        "evidence": {
            "rendering": "unverified",
            "physical_stepping": "unverified",
            "robot_interaction": "unverified",
            "task_execution": "unverified",
            "rl_readiness": "unverified",
        },
        "tags": ("terrain", "locomotion", "newton"),
        "source": "official",
        "status": "example",
        "provider_config": {
            "data_asset": "G1RoughTerrains",
            "auto_discover_usd": True,
            "camera_eye": [4.0, -4.0, 3.0],
            "camera_target": [0.0, 0.0, 0.0],
        },
    },
    "robosplatter-office-gs": _gaussian_scene_spec(
        "robosplatter-office-gs",
        "RoboSplatter Office (3DGS)",
        "RoboSplatterOfficeGS",
        description=(
            "Visual-only metre/Z-up RoboSplatter office Gaussian scan with "
            "no collision geometry."
        ),
        license_name="Apache-2.0",
        attribution="RoboSplatter office scan (Apache-2.0); visual-only USD package.",
    ),
    "discoverse-lab3-gs": _gaussian_scene_spec(
        "discoverse-lab3-gs",
        "DISCOVERSE Lab3 (3DGS)",
        "DiscoverseLab3GS",
        description=(
            "Visual-only metre/Z-up DISCOVERSE lab3 Gaussian background; upstream "
            "model license is not separately declared."
        ),
        license_name=None,
        attribution="DISCOVERSE lab3 Gaussian background; retains upstream provenance.",
    ),
    "robosimgs-tabletop-gs": _gaussian_scene_spec(
        "robosimgs-tabletop-gs",
        "RoboSimGS Tabletop (3DGS)",
        "RoboSimGSTabletopGS",
        description=(
            "Visual-only metre/Z-up RoboSimGS tabletop scan with captured tabletop "
            "near Z=0 and no collision geometry."
        ),
        license_name="MIT",
        attribution="RoboSimGS single-view tabletop (MIT); visual-only USD package.",
    ),
}

__all__ = ["SCENE_SPECS"]
