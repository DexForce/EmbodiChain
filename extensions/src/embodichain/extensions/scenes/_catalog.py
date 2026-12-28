# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Pure-metadata official scene catalog registered via ``embodichain.scenes``.

Keep this module strictly free of runtime imports (no ``torch``, ``dexsim``,
``open3d``, ``embodichain.lab``, or ``embodichain.data``) so cold CLI and MCP
discovery stays lightweight.
"""

from __future__ import annotations

from typing import Any

_USD_PROVIDER = "embodichain.extensions.scenes._usd_rooms:UsdDataSceneProvider"
_ROBOCASA_KITCHEN_PROVIDER = (
    "embodichain.extensions.scenes.household.kitchen:RobocasaKitchenSceneProvider"
)
_KITCHEN_WORKCELL_PROVIDER = (
    "embodichain.extensions.scenes.household.kitchen:KitchenWorkcellSceneProvider"
)
_INDUSTRIAL_ASSEMBLY_PROVIDER = "embodichain.extensions.scenes.assembly.workbench:IndustrialAssemblyWorkbenchSceneProvider"
_CABINET_WORKCELL_PROVIDER = "embodichain.extensions.scenes.assembly.workbench:CabinetStorageWorkcellSceneProvider"
_TABLETOP_RECIPE_PROVIDER = (
    "embodichain.extensions.scenes.assembly.workbench:TabletopFourBasesSceneProvider"
)
_LOCOMOTION_COURSE_PROVIDER = "embodichain.extensions.scenes.locomotion.terrain_course:LocomotionTerrainCourseSceneProvider"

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
    "robocasa-kitchen": {
        "scene_id": "robocasa-kitchen",
        "title": "RoboCasa Kitchen (Household & Mobile Manipulation)",
        "description": (
            "Canonical household and mobile-manipulation kitchen scene supporting "
            "an offline multi-env modular L-shaped kitchen (articulated microwave, "
            "under-counter cabinet, side storage drawer, center island, and kitchen "
            "props) as well as robot-free converted RoboCasa365 USD kitchen presets "
            "(open_microwave, collect_washing, set_bowls, load_fridge; CC BY 4.0)."
        ),
        "kind": "hybrid",
        "provider_path": _ROBOCASA_KITCHEN_PROVIDER,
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
            "default_seed": 0,
        },
        "anchors": (
            {
                "name": "robot_mount_mobile",
                "pos": (0.0, -0.58, 0.0),
                "rot_euler_xyz_deg": (0.0, 0.0, 90.0),
                "role": "robot_mount",
                "description": "Mobile manipulator base spawn inside the central navigation corridor facing +Y.",
            },
            {
                "name": "robot_mount_tabletop",
                "pos": (0.35, -0.02, 0.82),
                "rot_euler_xyz_deg": (0.0, 0.0, 90.0),
                "role": "robot_mount",
                "description": "Counter-edge manipulator mount facing the prep workspace.",
            },
            {
                "name": "microwave_front",
                "pos": (-0.54, 0.02, 0.82),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "workspace",
                "description": "Approach anchor in front of the articulated microwave door.",
            },
            {
                "name": "countertop_prep_center",
                "pos": (0.45, 0.40, 0.82),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "workspace",
                "description": "Right-hand countertop prep workspace center.",
            },
            {
                "name": "island_center",
                "pos": (0.25, -1.45, 0.82),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "workspace",
                "description": "Center kitchen island staging surface.",
            },
            {
                "name": "camera_overview",
                "pos": (1.85, -2.25, 2.05),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "camera_view",
                "description": "Elevated three-quarter view of the L-shaped kitchen, appliances, and island.",
            },
        ),
        "regions": (
            {
                "name": "countertop_prep_zone",
                "bounds_min": (0.02, 0.12, 0.82),
                "bounds_max": (0.90, 0.68, 1.22),
                "role": "workspace",
                "support_uid": "main_counter",
                "description": "Right-hand main counter prep area clear of microwave door sweep.",
            },
            {
                "name": "door_sweep_clearance",
                "bounds_min": (-0.82, 0.04, 0.82),
                "bounds_max": (-0.08, 0.46, 1.22),
                "role": "exclusion",
                "support_uid": "main_counter",
                "description": "Exclusion zone kept clear so the microwave door swings unobstructed.",
            },
            {
                "name": "navigation_corridor",
                "bounds_min": (-0.85, -1.08, 0.0),
                "bounds_max": (1.10, -0.04, 1.80),
                "role": "navigation",
                "support_uid": "floor",
                "description": "Obstacle-free mobile base corridor between counters and island.",
            },
            {
                "name": "island_drop_zone",
                "bounds_min": (-0.28, -1.68, 0.82),
                "bounds_max": (0.78, -1.22, 1.17),
                "role": "storage",
                "support_uid": "island_counter",
                "description": "Island staging surface for mobile pick-and-place.",
            },
        ),
        "params": (
            {
                "name": "task_preset",
                "value_type": "enum",
                "default": "modular_kitchen",
                "choices": (
                    "modular_kitchen",
                    "open_microwave",
                    "collect_washing",
                    "set_bowls",
                    "load_fridge",
                ),
                "description": "Offline modular kitchen or robot-free converted RoboCasa365 USD preset.",
            },
            {
                "name": "clutter_level",
                "value_type": "enum",
                "default": "standard",
                "choices": ("sparse", "standard", "dense"),
                "description": "Kitchen countertop prop density (modular_kitchen preset).",
            },
            {
                "name": "counter_height_m",
                "value_type": "float",
                "default": 0.82,
                "min_value": 0.70,
                "max_value": 0.95,
                "description": "Countertop elevation in metres (modular_kitchen preset).",
            },
            {
                "name": "door_initial_open_deg",
                "value_type": "float",
                "default": 0.0,
                "min_value": 0.0,
                "max_value": 60.0,
                "description": "Initial microwave door hinge opening angle in degrees.",
            },
            {
                "name": "layout_seed",
                "value_type": "int",
                "default": 0,
                "min_value": 0,
                "max_value": 1000000,
                "description": "Deterministic SceneRecipe seed for kitchen prop layout.",
            },
        ),
        "expansion_presets": (
            {
                "preset_id": "counter_clutter",
                "description": "Randomize kitchen props on main_counter while preserving microwave door-sweep clearance.",
                "support_uid": "main_counter",
                "parent_by_uid": {
                    "coffee_cup": "main_counter",
                    "prep_block": "main_counter",
                    "condiment_box": "main_counter",
                    "paper_cup": "main_counter",
                },
                "movable_entity_ids": (
                    "coffee_cup",
                    "prep_block",
                    "condiment_box",
                    "paper_cup",
                ),
                "fixed_entity_ids": (
                    "floor",
                    "main_counter",
                    "side_counter",
                    "island_counter",
                    "microwave",
                    "cabinet_drawer",
                    "storage_drawer",
                ),
                "joint_init_ranges": {
                    "microwave": {"door_hinge": (0.0, 1.05)},
                    "cabinet_drawer": {"cabinet_to_drawer": (0.0, 0.16)},
                },
                "custom_source": True,
            },
        ),
        "presentation_packs": (
            {
                "pack_id": "demo-studio",
                "title": "Demo Studio Room Shell",
                "description": "Render-only studio interior enclosure and balanced studio lighting.",
                "room_shell_asset": "DemoStudio/demo_studio/visual/room.glb",
                "lighting_preset": "studio",
                "default": True,
            },
            {
                "pack_id": "wood-lab",
                "title": "Wood Lab Room Shell",
                "description": "Warm residential-style wood interior enclosure.",
                "room_shell_asset": "WoodLab/wood_lab/visual/room.glb",
                "lighting_preset": "studio",
            },
            {
                "pack_id": "clean-lab",
                "title": "Clean Lab Room Shell",
                "description": "Bright neutral laboratory enclosure.",
                "room_shell_asset": "CleanLab/clean_lab/visual/room.glb",
                "lighting_preset": "clean-lab",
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
                "uid": "main_counter",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "support_surface",
            },
            {
                "uid": "side_counter",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "support_surface",
            },
            {
                "uid": "island_counter",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "support_surface",
            },
            {
                "uid": "backsplash_wall",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "wall",
            },
            {
                "uid": "microwave",
                "kind": "articulation",
                "has_collider": True,
                "mass_kg": 11.4,
                "role": "appliance",
                "source_asset": "Microwave/microwave.urdf",
                "control_hints": (
                    {
                        "joint_name": "door_hinge",
                        "control_mode": "revolute",
                        "closed_qpos": 0.0,
                        "open_qpos": 1.57,
                        "description": "Hinged microwave door opened by pulling the front handle.",
                    },
                ),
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
                "uid": "storage_drawer",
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
            {
                "uid": "kitchen_tray",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "container",
                "source_asset": "PlasticTray/plastic_tray.glb",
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
                "mass_kg": 0.09,
                "role": "manipulable_object",
            },
            {
                "uid": "condiment_box",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.14,
                "role": "manipulable_object",
            },
            {
                "uid": "paper_cup",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.06,
                "role": "manipulable_object",
                "source_asset": "PaperCup/paper_cup.ply",
            },
        ),
        "artifacts": {
            "requires_prepare": True,
            "data_assets": (
                "Microwave",
                "BedsideCabinet",
                "Drawer",
                "PlasticTray",
                "CoffeeCup",
                "PaperCup",
            ),
            "source": "DexForceAI/embodichain_data + RoboCasa365",
            "license": "CC-BY-4.0 / Apache-2.0",
            "attribution": (
                "Modular kitchen uses EmbodiChain Apache-2.0 assets; RoboCasa365 "
                "USD presets derive from RoboCasa365 under CC BY 4.0 with "
                "preserved ATTRIBUTION.md and LICENSES/."
            ),
        },
        "evidence": {
            "rendering": "verified",
            "physical_stepping": "verified",
            "robot_interaction": "unverified",
            "task_execution": "unverified",
            "rl_readiness": "verified",
            "notes": {
                "verified_backends": (
                    "Newton CUDA (num_envs=4) and Default CPU (num_envs=2) stepping, "
                    "restore_state, repeat, hybrid render, and RoboCasa365 open_microwave "
                    "robot-free USD conversion & rendering."
                ),
            },
        },
        "tags": (
            "household",
            "kitchen",
            "robocasa",
            "mobile-manipulation",
            "articulated",
            "canonical",
            "simready",
        ),
        "source": "official",
        "status": "verified",
        "supports_editable_gensim": False,
        "provider_config": {
            "camera_eye": [2.15, -2.55, 2.25],
            "camera_target": [-0.05, 0.0, 0.78],
        },
    },
    "industrial-assembly-workbench": {
        "scene_id": "industrial-assembly-workbench",
        "title": "Industrial Assembly Workbench (Precision Tabletop)",
        "description": (
            "Canonical tabletop precision and industrial assembly workcell featuring "
            "a procedural parametric hollow socket fixture plate (configurable "
            "hole_shape & clearance_mm), matching precision peg and hardware parts, "
            "incoming PlasticTray & output ContainerMetal bins, and an optional "
            "articulated side tool drawer."
        ),
        "kind": "hybrid",
        "provider_path": _INDUSTRIAL_ASSEMBLY_PROVIDER,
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
            "default_seed": 0,
        },
        "anchors": (
            {
                "name": "robot_mount_front",
                "pos": (0.0, -0.02, 0.75),
                "rot_euler_xyz_deg": (0.0, 0.0, 90.0),
                "role": "robot_mount",
                "description": "Front single-arm tabletop manipulator mount flush on workbench edge facing +Y.",
            },
            {
                "name": "robot_mount_dual_arm",
                "pos": (0.0, -0.62, 0.0),
                "rot_euler_xyz_deg": (0.0, 0.0, 90.0),
                "role": "robot_mount",
                "description": "Floor mount for a bimanual or humanoid torso centered before the workbench.",
            },
            {
                "name": "fixture_socket_center",
                "pos": (0.0, 0.28, 0.762),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "workspace",
                "description": "Center of the precision socket cavity inside fixture_plate.",
            },
            {
                "name": "parts_tray_center",
                "pos": (-0.48, 0.34, 0.76),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "workspace",
                "description": "Center of incoming PlasticTray component bin.",
            },
            {
                "name": "metal_bin_center",
                "pos": (0.48, 0.34, 0.76),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "workspace",
                "description": "Center of finished-assembly ContainerMetal bin.",
            },
            {
                "name": "camera_overview",
                "pos": (0.95, -1.05, 1.55),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "camera_view",
                "description": "Elevated three-quarter view of workbench, socket fixture, trays, and drawer.",
            },
        ),
        "regions": (
            {
                "name": "assembly_zone",
                "bounds_min": (-0.34, -0.02, 0.75),
                "bounds_max": (0.34, 0.56, 1.10),
                "role": "workspace",
                "support_uid": "assembly_workbench",
                "description": "Central precision assembly area around fixture_plate.",
            },
            {
                "name": "parts_staging_zone",
                "bounds_min": (-0.32, 0.00, 0.75),
                "bounds_max": (0.32, 0.16, 0.95),
                "role": "workspace",
                "support_uid": "assembly_workbench",
                "description": "Front staging strip for pegs, pins, sleeves, and blocks.",
            },
            {
                "name": "parts_pickup_tray",
                "bounds_min": (-0.62, 0.24, 0.75),
                "bounds_max": (-0.34, 0.44, 0.90),
                "role": "storage",
                "support_uid": "parts_tray",
                "description": "Left-wing incoming PlasticTray storage zone.",
            },
            {
                "name": "output_bin_zone",
                "bounds_min": (0.36, 0.22, 0.75),
                "bounds_max": (0.60, 0.46, 0.90),
                "role": "storage",
                "support_uid": "metal_bin",
                "description": "Right-wing output ContainerMetal zone.",
            },
            {
                "name": "fixture_mount_pad",
                "bounds_min": (-0.10, 0.18, 0.75),
                "bounds_max": (0.10, 0.38, 0.83),
                "role": "exclusion",
                "support_uid": "assembly_workbench",
                "description": "Occupied footprint of fixture_plate.",
            },
        ),
        "params": (
            {
                "name": "hole_shape",
                "value_type": "enum",
                "default": "round",
                "choices": ("round", "square", "hex"),
                "description": "Cross-sectional geometry of the precision socket and matching target peg.",
            },
            {
                "name": "clearance_mm",
                "value_type": "float",
                "default": 2.0,
                "min_value": 0.5,
                "max_value": 5.0,
                "description": "Radial assembly clearance between target_peg and fixture_plate socket in mm.",
            },
            {
                "name": "part_count",
                "value_type": "int",
                "default": 4,
                "min_value": 2,
                "max_value": 6,
                "description": "Number of manipulable industrial assembly parts placed on the workbench.",
            },
            {
                "name": "include_drawer",
                "value_type": "bool",
                "default": True,
                "description": "Include the articulated side tool_drawer beside the workbench.",
            },
            {
                "name": "layout_seed",
                "value_type": "int",
                "default": 0,
                "min_value": 0,
                "max_value": 1000000,
                "description": "Deterministic SceneRecipe seed for part staging poses.",
            },
        ),
        "expansion_presets": (
            {
                "preset_id": "parts_tray_randomization",
                "description": "Randomize assembly parts within parts_staging_zone with 3.5 cm gripper clearance.",
                "support_uid": "assembly_workbench",
                "parent_by_uid": {
                    "target_peg": "assembly_workbench",
                    "locator_pin_1": "assembly_workbench",
                    "hex_block_1": "assembly_workbench",
                    "sleeve_1": "assembly_workbench",
                },
                "movable_entity_ids": (
                    "target_peg",
                    "locator_pin_1",
                    "hex_block_1",
                    "sleeve_1",
                ),
                "fixed_entity_ids": (
                    "floor",
                    "assembly_workbench",
                    "fixture_plate",
                    "parts_tray",
                    "metal_bin",
                    "tool_drawer",
                ),
                "physics_ranges": {
                    "target_peg": {"static_friction": (0.4, 1.0), "mass": (0.05, 0.15)},
                },
                "custom_source": True,
            },
            {
                "preset_id": "fixture_and_parts",
                "description": "Jointly perturb fixture_plate XY/yaw and staging parts while preventing overlap.",
                "support_uid": "assembly_workbench",
                "parent_by_uid": {
                    "fixture_plate": "assembly_workbench",
                    "target_peg": "assembly_workbench",
                    "locator_pin_1": "assembly_workbench",
                    "hex_block_1": "assembly_workbench",
                    "sleeve_1": "assembly_workbench",
                },
                "movable_entity_ids": (
                    "fixture_plate",
                    "target_peg",
                    "locator_pin_1",
                    "hex_block_1",
                    "sleeve_1",
                ),
                "fixed_entity_ids": (
                    "floor",
                    "assembly_workbench",
                    "parts_tray",
                    "metal_bin",
                    "tool_drawer",
                ),
                "custom_source": True,
            },
        ),
        "presentation_packs": (
            {
                "pack_id": "demo-studio",
                "title": "Demo Studio Shell",
                "description": "Default studio presentation shell.",
                "room_shell_asset": "DemoStudio/demo_studio/visual/room.glb",
                "lighting_preset": "studio",
                "default": True,
            },
            {
                "pack_id": "industrial-workshop",
                "title": "Industrial Workshop Shell",
                "description": "Factory floor visual enclosure and warm overhead workshop lighting.",
                "room_shell_asset": "IndustrialWorkshop/industrial_workshop/visual/room.glb",
                "lighting_preset": "industrial-workshop",
            },
            {
                "pack_id": "clean-lab",
                "title": "Clean Lab Shell",
                "description": "High-contrast cleanroom visual enclosure.",
                "room_shell_asset": "CleanLab/clean_lab/visual/room.glb",
                "lighting_preset": "clean-lab",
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
                "uid": "assembly_workbench",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "support_surface",
            },
            {
                "uid": "fixture_plate",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "assembly_fixture",
            },
            {
                "uid": "parts_tray",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "container",
                "source_asset": "PlasticTray/plastic_tray.glb",
            },
            {
                "uid": "metal_bin",
                "kind": "rigid",
                "body_type": "static",
                "has_collider": True,
                "role": "container",
                "source_asset": "ContainerMetal/container_metal.obj",
            },
            {
                "uid": "tool_drawer",
                "kind": "articulation",
                "has_collider": True,
                "role": "storage",
                "source_asset": "Drawer/model_split_links_with_inertials.urdf",
                "when_params": {"include_drawer": True},
                "control_hints": (
                    {
                        "joint_name": "cabinet_to_drawer",
                        "control_mode": "prismatic",
                        "closed_qpos": 0.0,
                        "open_qpos": 0.24,
                        "description": "Sliding storage drawer beside the workbench.",
                    },
                ),
                "joints": (
                    {
                        "name": "cabinet_to_drawer",
                        "joint_type": "prismatic",
                        "limits": (0.0, 0.285),
                        "role": "drawer",
                    },
                ),
            },
            {
                "uid": "target_peg",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.08,
                "role": "assembly_part",
            },
            {
                "uid": "locator_pin_1",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.05,
                "role": "assembly_part",
            },
            {
                "uid": "hex_block_1",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.09,
                "role": "assembly_part",
            },
            {
                "uid": "sleeve_1",
                "kind": "rigid",
                "body_type": "dynamic",
                "has_collider": True,
                "mass_kg": 0.07,
                "role": "assembly_part",
            },
        ),
        "artifacts": {
            "requires_prepare": True,
            "data_assets": ("PlasticTray", "ContainerMetal", "Drawer"),
            "source": "DexForceAI/embodichain_data + procedural",
            "license": "Apache-2.0",
            "attribution": (
                "Combines procedural parametric socket/peg geometry with official "
                "EmbodiChain PlasticTray, ContainerMetal, and Drawer assets."
            ),
        },
        "evidence": {
            "rendering": "verified",
            "physical_stepping": "verified",
            "robot_interaction": "verified",
            "task_execution": "unverified",
            "rl_readiness": "verified",
            "notes": {
                "verified_backends": (
                    "Newton CUDA (num_envs=4) and Default CPU (num_envs=2) stepping, "
                    "restore_state, repeat, hybrid render, and live 4-env EmbodiedEnv "
                    "with FrankaPanda mounted at robot_mount_front."
                ),
            },
        },
        "tags": (
            "tabletop",
            "assembly",
            "industrial",
            "precision",
            "peg-in-hole",
            "articulated",
            "canonical",
            "simready",
        ),
        "source": "official",
        "status": "verified",
        "supports_editable_gensim": False,
        "provider_config": {
            "camera_eye": [1.15, -1.25, 1.65],
            "camera_target": [0.15, 0.25, 0.72],
        },
    },
    "locomotion-terrain-course": {
        "scene_id": "locomotion-terrain-course",
        "title": "Locomotion Terrain Course (Procedural Curriculum Grid)",
        "description": (
            "Canonical zero-download procedural locomotion terrain and curriculum "
            "grid generator supporting flat, slope, stairs_up, stairs_down, "
            "stepping_stones, narrow_bridge, rough_heightfield, and curriculum_grid "
            "with HeightScanner and TerrainCurriculum compatibility plus obstacle "
            "corridor expansion."
        ),
        "kind": "procedural",
        "provider_path": _LOCOMOTION_COURSE_PROVIDER,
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
            "default_physics_dt": 0.005,
            "default_seed": 0,
        },
        "anchors": (
            {
                "name": "robot_spawn_origin",
                "pos": (-6.0, -9.0, 0.85),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "robot_mount",
                "description": "Obstacle-free bipedal/quadruped spawn elevation above tile (0, 0).",
            },
            {
                "name": "goal_pad",
                "pos": (6.0, 9.0, 0.85),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "workspace",
                "description": "High-difficulty destination tile center at grid corner (-1, -1).",
            },
            {
                "name": "camera_overview",
                "pos": (17.0, -18.5, 13.0),
                "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "role": "camera_view",
                "description": "Elevated overview framing all curriculum rows and terrain columns.",
            },
        ),
        "regions": (
            {
                "name": "start_pad",
                "bounds_min": (-7.25, -10.25, 0.0),
                "bounds_max": (-4.75, -7.75, 2.0),
                "role": "spawn",
                "support_uid": "terrain_mesh",
                "description": "Obstacle-free initial spawn pad on tile (0, 0).",
            },
            {
                "name": "goal_zone",
                "bounds_min": (4.8, 7.8, 0.0),
                "bounds_max": (7.2, 10.2, 2.0),
                "role": "navigation",
                "support_uid": "terrain_mesh",
                "description": "Destination zone on highest-difficulty tile.",
            },
            {
                "name": "curriculum_grid_bounds",
                "bounds_min": (-9.0, -12.0, -0.6),
                "bounds_max": (9.0, 12.0, 3.0),
                "role": "navigation",
                "support_uid": "terrain_mesh",
                "description": "Full traversable bounds of default 3x4 curriculum grid.",
            },
        ),
        "params": (
            {
                "name": "terrain_type",
                "value_type": "enum",
                "default": "curriculum_grid",
                "choices": (
                    "flat",
                    "slope",
                    "stairs_up",
                    "stairs_down",
                    "stepping_stones",
                    "narrow_bridge",
                    "rough_heightfield",
                    "curriculum_grid",
                ),
                "description": "Single locomotion terrain archetype or multi-tile curriculum_grid.",
            },
            {
                "name": "difficulty",
                "value_type": "float",
                "default": 0.6,
                "min_value": 0.0,
                "max_value": 1.0,
                "description": "Normalized difficulty scaling slope grade, step height, gaps, and roughness.",
            },
            {
                "name": "tile_size_m",
                "value_type": "float",
                "default": 6.0,
                "min_value": 4.0,
                "max_value": 12.0,
                "description": "Width and length of each square terrain tile in metres.",
            },
            {
                "name": "num_rows",
                "value_type": "int",
                "default": 3,
                "min_value": 1,
                "max_value": 6,
                "description": "Number of curriculum difficulty rows (used when terrain_type=curriculum_grid).",
            },
            {
                "name": "num_cols",
                "value_type": "int",
                "default": 4,
                "min_value": 1,
                "max_value": 6,
                "description": "Number of terrain archetype columns (used when terrain_type=curriculum_grid).",
            },
            {
                "name": "horizontal_scale",
                "value_type": "float",
                "default": 0.25,
                "min_value": 0.1,
                "max_value": 0.5,
                "description": "Heightfield grid spacing in metres.",
            },
            {
                "name": "obstacle_density",
                "value_type": "float",
                "default": 0.35,
                "min_value": 0.0,
                "max_value": 1.0,
                "description": "Density of low-profile corridor obstacles placed strictly outside spawn pads.",
            },
            {
                "name": "seed",
                "value_type": "int",
                "default": 0,
                "min_value": 0,
                "max_value": 1000000,
                "description": "Deterministic random seed for rough heightfields and obstacle placement.",
            },
        ),
        "expansion_presets": (
            {
                "preset_id": "obstacle_corridor",
                "description": "Randomize corridor obstacles across the terrain while keeping all tile spawn pads clear.",
                "support_uid": "terrain_mesh",
                "movable_entity_ids": (),
                "fixed_entity_ids": ("terrain_mesh",),
                "custom_source": True,
            },
            {
                "preset_id": "curriculum_difficulty_sweep",
                "description": "Deterministic obstacle placement variants across the curriculum grid.",
                "support_uid": "terrain_mesh",
                "movable_entity_ids": (),
                "fixed_entity_ids": ("terrain_mesh",),
                "custom_source": True,
            },
        ),
        "presentation_packs": (
            {
                "pack_id": "outdoor-studio",
                "title": "Outdoor Sunlight Studio",
                "description": "High-contrast directional daylight and sky fill for reading terrain slopes and steps.",
                "lighting_preset": "outdoor-studio",
                "default": True,
            },
            {
                "pack_id": "demo-studio",
                "title": "Demo Studio Shell",
                "description": "Optional indoor room shell for single-tile locomotion demos.",
                "room_shell_asset": "DemoStudio/demo_studio/visual/room.glb",
                "lighting_preset": "studio",
            },
        ),
        "entities": (
            {
                "uid": "terrain_mesh",
                "kind": "terrain",
                "body_type": "static",
                "has_collider": True,
                "role": "terrain",
            },
        ),
        "artifacts": {
            "requires_prepare": False,
            "data_assets": (),
            "source": "embodichain.extensions.scenes.locomotion (procedural)",
            "license": "Apache-2.0",
            "attribution": "Procedurally generated Z-up locomotion terrain course.",
        },
        "evidence": {
            "rendering": "verified",
            "physical_stepping": "verified",
            "robot_interaction": "unverified",
            "task_execution": "unverified",
            "rl_readiness": "verified",
            "notes": {
                "verified_backends": (
                    "Newton CUDA (num_envs=8) and Default CPU (num_envs=2) stepping, "
                    "restore_state, repeat, hybrid render, CUDA HeightScanner raycast, "
                    "and TerrainCurriculum compatibility."
                ),
            },
        },
        "tags": (
            "locomotion",
            "terrain",
            "curriculum",
            "procedural",
            "newton",
            "canonical",
            "simready",
        ),
        "source": "official",
        "status": "verified",
        "supports_editable_gensim": False,
        "provider_config": {
            "camera_eye": [17.0, -18.5, 13.0],
            "camera_target": [0.0, 0.0, 0.25],
        },
    },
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
                "control_hints": (
                    {
                        "joint_name": "door_hinge",
                        "control_mode": "revolute",
                        "closed_qpos": 0.0,
                        "open_qpos": 1.57,
                        "description": "Hinged microwave door opened by pulling the front handle.",
                    },
                ),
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
        "supports_editable_gensim": False,
        "presentation_packs": (
            {
                "pack_id": "demo-studio",
                "title": "Demo Studio Room Shell",
                "description": "Default studio room shell (skipped headless).",
                "room_shell_asset": "DemoStudio/demo_studio/visual/room.glb",
                "lighting_preset": "studio",
                "default": True,
            },
            {
                "pack_id": "wood-lab",
                "title": "Wood Lab Room Shell",
                "description": "Warm wood interior room shell.",
                "room_shell_asset": "WoodLab/wood_lab/visual/room.glb",
                "lighting_preset": "studio",
            },
        ),
        "expansion_presets": (
            {
                "preset_id": "counter_props",
                "description": "Sample non-overlapping countertop prop layouts via SceneRecipe.",
                "support_uid": "work_counter",
                "parent_by_uid": {
                    "coffee_cup": "work_counter",
                    "prep_block": "work_counter",
                    "condiment_box": "work_counter",
                },
                "movable_entity_ids": ("coffee_cup", "prep_block", "condiment_box"),
                "fixed_entity_ids": (
                    "floor",
                    "work_counter",
                    "robot_pedestal",
                    "microwave",
                    "cabinet_drawer",
                ),
            },
        ),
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
        "supports_editable_gensim": False,
        "expansion_presets": (
            {
                "preset_id": "pickup_cube",
                "description": "Randomize pickup cube pose on pickup_table via SceneRecipe.",
                "support_uid": "pickup_table",
                "parent_by_uid": {"cube": "pickup_table"},
                "movable_entity_ids": ("cube",),
                "fixed_entity_ids": ("pickup_table", "robot_pedestal", "drawer"),
            },
        ),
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
        "supports_editable_gensim": True,
        "expansion_presets": (
            {
                "preset_id": "four_bases_layout",
                "description": "Sample seeded tabletop arrangements for the four support base groups and their supported objects.",
                "support_uid": "table",
                "parent_by_uid": {
                    "serving_tray_001": "table",
                    "bottle_001": "serving_tray_001",
                    "mug_001": "serving_tray_001",
                    "cutting_board_001": "table",
                    "apple_001": "cutting_board_001",
                    "orange_001": "cutting_board_001",
                    "tray_001": "table",
                    "cube_001": "tray_001",
                    "cylinder_001": "tray_001",
                    "saucer_001": "table",
                    "mug_002": "saucer_001",
                },
                "movable_entity_ids": (
                    "serving_tray_001",
                    "bottle_001",
                    "mug_001",
                    "cutting_board_001",
                    "apple_001",
                    "orange_001",
                    "tray_001",
                    "cube_001",
                    "cylinder_001",
                    "saucer_001",
                    "mug_002",
                ),
                "fixed_entity_ids": ("table",),
            },
        ),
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
