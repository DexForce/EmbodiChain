# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Pure-metadata official Playground demo presets.

Registered through ``embodichain.playground_demos``. Each preset references
existing scene, robot, and policy IDs without importing runtime libraries.
"""

from __future__ import annotations

from typing import Any

DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "rp1-carry-walk": {
        "demo_id": "rp1-carry-walk",
        "title": "RoboParty RP1 · Level Carry Walk",
        "description": (
            "RP1 28-DOF humanoid carrying a 2.0 kg crate on level ground using "
            "the PartyMimic sparse5 actor with preserved wrist welds."
        ),
        "robot_id": "RoboPartyRP1",
        "variant": "28dof",
        "policy_id": "rp1-partymimic-sparse5",
        "scenario": "walk",
        "presentation": "partymimic-studio",
        "physics_backend": "newton",
        "assumptions": (
            {
                "name": "payload_mass_kg",
                "expected": 2.0,
                "tolerance": 1e-3,
                "invalidation_reason": (
                    "Changing payload_mass_kg invalidates the RP1 level-walk "
                    "crate dynamics and wrist-weld contact assumptions."
                ),
            },
            {
                "name": "wrist_welds",
                "expected": True,
                "invalidation_reason": (
                    "Disabling wrist_welds invalidates the RP1 carrying grasp "
                    "constraint contract."
                ),
            },
        ),
        "tags": ("humanoid", "carrying", "partymimic", "rp1", "official"),
        "source": "official",
        "status": "verified",
    },
    "rp1-carry-step": {
        "demo_id": "rp1-carry-step",
        "title": "RoboParty RP1 · Step-Up Carry (48 cm Platform)",
        "description": (
            "RP1 28-DOF humanoid carrying a 1.5 kg crate onto a 48 cm platform "
            "using the PartyMimic sparse5 actor, matched step-up reference, and "
            "studio presentation."
        ),
        "robot_id": "RoboPartyRP1",
        "variant": "28dof",
        "policy_id": "rp1-partymimic-sparse5",
        "scenario": "step-up",
        "presentation": "partymimic-studio",
        "physics_backend": "newton",
        "assumptions": (
            {
                "name": "platform_height_m",
                "expected": 0.48,
                "tolerance": 1e-3,
                "invalidation_reason": (
                    "Changing platform_height_m invalidates the step-up reference "
                    "clip and foot/platform contact assumptions; re-qualify the "
                    "reference and contact checks before launching."
                ),
            },
            {
                "name": "payload_mass_kg",
                "expected": 1.5,
                "tolerance": 1e-3,
                "invalidation_reason": (
                    "Changing payload_mass_kg invalidates the step-up carrying "
                    "dynamics and wrist-weld clearance assumptions."
                ),
            },
            {
                "name": "wrist_welds",
                "expected": True,
                "invalidation_reason": (
                    "Disabling wrist_welds invalidates the RP1 carrying grasp "
                    "constraint contract."
                ),
            },
        ),
        "tags": ("humanoid", "carrying", "step-up", "partymimic", "rp1", "official"),
        "source": "official",
        "status": "verified",
    },
    "microduck-basketball": {
        "demo_id": "microduck-basketball",
        "title": "MicroDuck · Basketball Motion Lab",
        "description": (
            "MicroDuck basketball actor with its physical basketball prop and "
            "optional Motion Lab court presentation (skipped headless)."
        ),
        "robot_id": "MicroDuck",
        "policy_id": "microduck-basketball",
        "scenario": "basketball",
        "presentation": "motion-lab",
        "physics_backend": "newton",
        "assumptions": (
            {
                "name": "prop_basketball",
                "expected": True,
                "invalidation_reason": (
                    "Removing the physical basketball body invalidates the "
                    "microduck-basketball interaction rollout."
                ),
            },
        ),
        "tags": ("biped", "microduck", "motion-lab", "basketball"),
        "source": "official",
        "status": "experimental",
    },
    "microduck-roulade": {
        "demo_id": "microduck-roulade",
        "title": "MicroDuck · Roulade Motion Lab",
        "description": (
            "MicroDuck roulade release actor with optional Motion Lab court "
            "presentation."
        ),
        "robot_id": "MicroDuck",
        "policy_id": "microduck-roulade",
        "scenario": "roulade",
        "presentation": "motion-lab",
        "physics_backend": "newton",
        "tags": ("biped", "microduck", "motion-lab", "roulade"),
        "source": "official",
        "status": "example",
    },
    "microduck-walking": {
        "demo_id": "microduck-walking",
        "title": "MicroDuck · Walking Motion Lab",
        "description": (
            "Default MicroDuck walking release actor with optional Motion Lab "
            "court presentation."
        ),
        "robot_id": "MicroDuck",
        "policy_id": "microduck-walking",
        "scenario": "walking",
        "presentation": "motion-lab",
        "physics_backend": "newton",
        "tags": ("biped", "microduck", "motion-lab", "walking"),
        "source": "official",
        "status": "example",
    },
    "kitchen-workcell-preview": {
        "demo_id": "kitchen-workcell-preview",
        "title": "Kitchen Appliance Workcell · Interactive Preview",
        "description": (
            "Open the SimReady kitchen appliance workcell (microwave, sliding "
            "cabinet drawer, and tabletop props) with optional studio room shell."
        ),
        "scene_id": "kitchen-appliance-workcell",
        "presentation": "studio-shell",
        "physics_backend": "newton",
        "runtime_defaults": {"simulate": True, "steps": 60},
        "tags": ("scene", "kitchen", "interactive", "simready"),
        "source": "official",
        "status": "verified",
    },
    "cabinet-workcell-preview": {
        "demo_id": "cabinet-workcell-preview",
        "title": "Cabinet Storage Workcell · Interactive Preview",
        "description": (
            "Open the shared articulated drawer-storage physical workcell with "
            "deterministic state reset."
        ),
        "scene_id": "cabinet-storage-workcell",
        "physics_backend": "default",
        "runtime_defaults": {"simulate": True, "steps": 60},
        "tags": ("scene", "storage", "drawer", "interactive", "simready"),
        "source": "official",
        "status": "verified",
    },
    "robocasa-kitchen-preview": {
        "demo_id": "robocasa-kitchen-preview",
        "title": "RoboCasa Kitchen · Household & Mobile Manipulation",
        "description": (
            "Preview the canonical L-shaped household kitchen (articulated microwave, "
            "under-counter cabinet, storage drawer, island, and kitchen props) with "
            "deterministic stepping and optional studio shell."
        ),
        "scene_id": "robocasa-kitchen",
        "presentation": "demo-studio",
        "physics_backend": "newton",
        "seed": 0,
        "runtime_defaults": {"simulate": True, "steps": 60},
        "tags": ("scene", "household", "kitchen", "robocasa", "mobile-manipulation"),
        "source": "official",
        "status": "verified",
    },
    "industrial-assembly-preview": {
        "demo_id": "industrial-assembly-preview",
        "title": "Industrial Assembly Workbench · Precision Peg-in-Hole",
        "description": (
            "Preview the canonical industrial assembly workbench with procedural "
            "hollow socket fixture plate, precision peg, component trays, and "
            "articulated tool drawer."
        ),
        "scene_id": "industrial-assembly-workbench",
        "presentation": "demo-studio",
        "physics_backend": "newton",
        "seed": 0,
        "runtime_defaults": {"simulate": True, "steps": 60},
        "tags": ("scene", "tabletop", "assembly", "industrial", "precision"),
        "source": "official",
        "status": "verified",
    },
    "locomotion-course-preview": {
        "demo_id": "locomotion-course-preview",
        "title": "Locomotion Terrain Course · Procedural Curriculum Grid",
        "description": (
            "Preview the zero-download procedural locomotion curriculum grid "
            "(slopes, stairs, stepping stones, rough heightfield) with outdoor "
            "lighting and obstacle corridor."
        ),
        "scene_id": "locomotion-terrain-course",
        "presentation": "outdoor-studio",
        "physics_backend": "newton",
        "seed": 0,
        "runtime_defaults": {"simulate": True, "steps": 40},
        "tags": ("scene", "locomotion", "terrain", "curriculum", "procedural"),
        "source": "official",
        "status": "verified",
    },
    "tabletop-four-bases-layout": {
        "demo_id": "tabletop-four-bases-layout",
        "title": "Tabletop Four Bases · Seeded SceneRecipe Layout",
        "description": (
            "Generate a deterministic seeded tabletop layout from "
            "TabletopFourBases via SceneRecipe and verify physical stepping."
        ),
        "scene_id": "tabletop-four-bases",
        "physics_backend": "newton",
        "seed": 7,
        "runtime_defaults": {"simulate": True, "steps": 60},
        "tags": ("scene", "tabletop", "procedural", "scene-recipe"),
        "source": "official",
        "status": "verified",
    },
}

__all__ = ["DEMO_PRESETS"]
