# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Draft 2020-12 JSON Schema export for Task Program YAML/JSON configurations."""

from __future__ import annotations

from typing import Any

from .authoring import REGISTERED_CALL_SHORTHANDS

__all__ = ["SCHEMA_KINDS", "build_task_program_json_schema"]

SCHEMA_KINDS: tuple[str, ...] = (
    "program",
    "integration",
    "execution_policy",
    "deployment",
)
"""Supported configuration kinds for :func:`build_task_program_json_schema`."""

_DRAFT_2020_12 = "https://json-schema.org/draft/2020-12/schema"
_IDENTIFIER: dict[str, Any] = {
    "type": "string",
    "minLength": 1,
    "pattern": r"^\S(.*\S)?$",
}
_VEC3: dict[str, Any] = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 3,
    "maxItems": 3,
}
_QUAT_XYZW: dict[str, Any] = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 4,
    "maxItems": 4,
    "description": "Unit quaternion in [x, y, z, w] order. Identity is [0, 0, 0, 1].",
}
_ROT_MAT3: dict[str, Any] = {
    "type": "array",
    "items": _VEC3,
    "minItems": 3,
    "maxItems": 3,
    "description": "3x3 rotation matrix rows.",
}
_POSE_TRANSFORM: dict[str, Any] = {
    "description": "Pose transform as 16-element flat 4x4 matrix or {position, quaternion_xyzw|rotation_matrix|yaw_deg|euler_xyz_deg}.",
    "anyOf": [
        {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 16,
            "maxItems": 16,
        },
        {
            "type": "object",
            "required": ["position"],
            "properties": {
                "position": {
                    **_VEC3,
                    "description": "Translation [x, y, z] in metres.",
                },
                "quaternion_xyzw": _QUAT_XYZW,
                "rotation_matrix": _ROT_MAT3,
                "yaw_deg": {
                    "type": "number",
                    "description": "Yaw rotation around +Z in degrees.",
                },
                "euler_xyz_deg": {
                    **_VEC3,
                    "description": "Intrinsic XYZ Euler angles [rx, ry, rz] in degrees.",
                },
            },
            "additionalProperties": False,
        },
    ],
}
_RESOURCES: dict[str, Any] = {
    "type": "object",
    "additionalProperties": _IDENTIFIER,
    "description": "Optional slot-to-resource overrides (e.g. {primary: right}).",
}
_TARGET_REF: dict[str, Any] = {
    "anyOf": [
        {
            **_IDENTIFIER,
            "description": "Shorthand name of a target declared under top-level targets.",
        },
        {
            "type": "object",
            "required": ["kind", "target"],
            "properties": {
                "kind": {"const": "target_ref"},
                "target": _IDENTIFIER,
            },
            "additionalProperties": False,
        },
    ]
}


def _program_schema() -> dict[str, Any]:
    """Build the JSON Schema for Task Program source files (program.yaml)."""
    pose_props: dict[str, Any] = {
        "position": {**_VEC3, "description": "Object position [x, y, z] in metres."},
        "quaternion_xyzw": _QUAT_XYZW,
        "yaw_deg": {
            "type": "number",
            "description": "Shorthand yaw rotation around +Z in degrees (mutually exclusive with quaternion_xyzw and euler_xyz_deg).",
        },
        "euler_xyz_deg": {
            **_VEC3,
            "description": "Shorthand extrinsic XYZ Euler angles [roll, pitch, yaw] in degrees.",
        },
    }

    builtin_call_bodies: dict[str, dict[str, Any]] = {
        "pick": {
            "type": "object",
            "required": ["object"],
            "properties": {
                "object": {
                    **_IDENTIFIER,
                    "description": "Semantic entity_id of the object to pick.",
                },
                "grasp": {
                    **_IDENTIFIER,
                    "description": "Optional grasp affordance entity_id.",
                },
                "resources": _RESOURCES,
            },
            "additionalProperties": False,
        },
        "place": {
            "type": "object",
            "required": ["object"],
            "properties": {
                "object": {
                    **_IDENTIFIER,
                    "description": "Semantic entity_id of the held object.",
                },
                "at": {
                    **_TARGET_REF,
                    "description": "Named pose target for placement.",
                },
                "on": {
                    **_IDENTIFIER,
                    "description": "Support surface entity_id or affordance.",
                },
                "inside": {
                    **_IDENTIFIER,
                    "description": "Container entity_id or affordance.",
                },
                "resources": _RESOURCES,
            },
            "additionalProperties": False,
        },
        "hand_over": {
            "type": "object",
            "required": ["object"],
            "properties": {
                "object": {
                    **_IDENTIFIER,
                    "description": "Semantic entity_id to transfer between arms.",
                },
                "final_target": {
                    **_TARGET_REF,
                    "description": "Optional delivery pose target.",
                },
                "resources": _RESOURCES,
            },
            "additionalProperties": False,
        },
        "move_held_object": {
            "type": "object",
            "required": ["object", "at"],
            "properties": {
                "object": {
                    **_IDENTIFIER,
                    "description": "Semantic entity_id of the held object.",
                },
                "at": {
                    **_TARGET_REF,
                    "description": "Named pose target for verified retained transport.",
                },
                "resources": _RESOURCES,
            },
            "additionalProperties": False,
        },
        "demo_skill": {
            "type": "object",
            "required": ["skill"],
            "properties": {
                "skill": {
                    **_IDENTIFIER,
                    "description": "Registered Demo Skill alias declared in integration.yaml.",
                },
                "roles": {
                    "type": "object",
                    "additionalProperties": _IDENTIFIER,
                    "description": "Mapping from Demo Skill roles to semantic scene entity_ids.",
                },
                "resources": _RESOURCES,
            },
            "additionalProperties": False,
        },
        "registered": {
            "type": "object",
            "required": ["call_id"],
            "properties": {
                "call_id": {
                    **_IDENTIFIER,
                    "description": "Allowlisted registered call identifier (e.g. simulation.park).",
                },
                "arguments": {
                    "type": "object",
                    "description": "Declarative call arguments matching the registered lowerer.",
                },
                "resources": _RESOURCES,
            },
            "additionalProperties": False,
        },
    }

    shorthand_registered_bodies: dict[str, dict[str, Any]] = {
        alias: {
            "type": "object",
            "description": f"Shorthand for registered call {call_id!r}.",
            "properties": {"resources": _RESOURCES},
            "additionalProperties": True,
        }
        for alias, call_id in sorted(REGISTERED_CALL_SHORTHANDS.items())
    }

    explicit_calls: list[dict[str, Any]] = []
    for kind_name, body in builtin_call_bodies.items():
        if kind_name == "demo_skill":
            continue
        explicit_calls.append(
            {
                "type": "object",
                "required": ["kind", *body.get("required", [])],
                "properties": {"kind": {"const": kind_name}, **body["properties"]},
                "additionalProperties": False,
            }
        )

    shorthand_call_nodes: list[dict[str, Any]] = [
        {
            "type": "object",
            "required": [name],
            "properties": {name: body},
            "additionalProperties": False,
        }
        for name, body in {**builtin_call_bodies, **shorthand_registered_bodies}.items()
    ]

    post_policy_bodies: dict[str, dict[str, Any]] = {
        "wait_stable": {
            "type": "object",
            "required": ["entity"],
            "properties": {
                "entity": {
                    **_IDENTIFIER,
                    "description": "Semantic entity_id to wait until settled.",
                },
                "preset": {
                    **_IDENTIFIER,
                    "description": "Named settle preset (default: rigid_object).",
                },
            },
            "additionalProperties": False,
        },
        "hold": {
            "type": "object",
            "required": ["object", "at", "duration_s"],
            "properties": {
                "object": _IDENTIFIER,
                "at": _TARGET_REF,
                "duration_s": {"type": "number", "exclusiveMinimum": 0},
                "position_tolerance": {"type": "number", "exclusiveMinimum": 0},
                "orientation_tolerance": {"type": "number", "exclusiveMinimum": 0},
            },
            "additionalProperties": False,
        },
    }
    post_policy_variants: list[dict[str, Any]] = []
    for name, body in post_policy_bodies.items():
        post_policy_variants.append(
            {
                "type": "object",
                "required": ["kind", *body["required"]],
                "properties": {"kind": {"const": name}, **body["properties"]},
                "additionalProperties": False,
            }
        )
        post_policy_variants.append(
            {
                "type": "object",
                "required": [name],
                "properties": {name: body},
                "additionalProperties": False,
            }
        )

    validator_bodies: dict[str, dict[str, Any]] = {
        "object_near_target": {
            "type": "object",
            "required": ["object", "target"],
            "properties": {
                "object": _IDENTIFIER,
                "target": _IDENTIFIER,
                "position_tolerance": {"type": "number", "exclusiveMinimum": 0},
            },
            "additionalProperties": False,
        },
        "object_near_relative_target": {
            "type": "object",
            "required": ["object", "reference", "displacement"],
            "properties": {
                "object": _IDENTIFIER,
                "reference": _IDENTIFIER,
                "displacement": _VEC3,
                "position_tolerance": {"type": "number", "exclusiveMinimum": 0},
            },
            "additionalProperties": False,
        },
        "object_lifted": {
            "type": "object",
            "required": ["object"],
            "properties": {
                "object": _IDENTIFIER,
                "minimum_lift": {"type": "number", "exclusiveMinimum": 0},
            },
            "additionalProperties": False,
        },
        "object_relative_position": {
            "type": "object",
            "required": ["object", "reference"],
            "properties": {
                "object": _IDENTIFIER,
                "reference": _IDENTIFIER,
                "position_offset": _VEC3,
                "position_tolerance": {
                    "anyOf": [
                        {"type": "number", "exclusiveMinimum": 0},
                        {
                            "type": "array",
                            "items": {
                                "anyOf": [
                                    {"type": "number", "exclusiveMinimum": 0},
                                    {"type": "null"},
                                ]
                            },
                            "minItems": 3,
                            "maxItems": 3,
                        },
                    ]
                },
                "reference_frame": {"enum": ["world_axes", "parent"]},
            },
            "additionalProperties": False,
        },
        "object_upright": {
            "type": "object",
            "required": ["object"],
            "properties": {
                "object": _IDENTIFIER,
                "maximum_tilt_degrees": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 180,
                },
            },
            "additionalProperties": False,
        },
        "articulation_joint_position": {
            "type": "object",
            "required": ["articulation", "joint"],
            "properties": {
                "articulation": _IDENTIFIER,
                "joint": _IDENTIFIER,
                "minimum_position": {"type": "number"},
                "maximum_position": {"type": "number"},
            },
            "additionalProperties": False,
        },
        "condition": {
            "type": "object",
            "required": ["ref"],
            "properties": {
                "ref": {
                    **_IDENTIFIER,
                    "description": "Exported rule name from evaluation.component.",
                },
            },
            "additionalProperties": False,
        },
    }
    validator_variants: list[dict[str, Any]] = []
    for name, body in validator_bodies.items():
        validator_variants.append(
            {
                "type": "object",
                "required": ["kind", *body["required"]],
                "properties": {"kind": {"const": name}, **body["properties"]},
                "additionalProperties": False,
            }
        )
        validator_variants.append(
            {
                "type": "object",
                "required": [name],
                "properties": {name: body},
                "additionalProperties": False,
            }
        )

    return {
        "$schema": _DRAFT_2020_12,
        "$id": "https://embodichain.dev/schemas/task-program/program.schema.json",
        "title": "EmbodiChain Task Program",
        "description": "Provider- and embodiment-independent declarative Task Program (program.yaml).",
        "type": "object",
        "required": ["program_id", "program"],
        "properties": {
            "program_id": {
                **_IDENTIFIER,
                "description": "Stable identifier matching integration.yaml.program_id.",
            },
            "instruction": {
                **_IDENTIFIER,
                "description": "Optional overall natural-language task instruction for recorded datasets.",
            },
            "targets": {
                "type": "object",
                "description": "Optional named pose targets (defaults to {}).",
                "additionalProperties": {"$ref": "#/$defs/target"},
            },
            "program": {
                "$ref": "#/$defs/node",
                "description": "Root task flow (shorthand list, segment, repeat, parallel, or explicit AST node).",
            },
            "rewards": {
                "type": ["object", "null"],
                "description": "Optional declarative stage reward specification.",
            },
        },
        "additionalProperties": False,
        "$defs": {
            "pose": {
                "type": "object",
                "required": ["position"],
                "properties": pose_props,
                "additionalProperties": False,
            },
            "target": {
                "anyOf": [
                    {
                        "type": "object",
                        "required": ["position"],
                        "properties": {
                            "kind": {"const": "pose"},
                            "frame": {"const": "world"},
                            **pose_props,
                        },
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "required": ["entity", "position"],
                        "properties": {
                            "kind": {"const": "scene_relative"},
                            "entity": _IDENTIFIER,
                            "frame": {"enum": ["parent", "world_axes"]},
                            **pose_props,
                        },
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "required": ["values"],
                        "properties": {
                            "kind": {"const": "cyclic_pose"},
                            "values": {
                                "type": "array",
                                "minItems": 1,
                                "items": {"$ref": "#/$defs/pose"},
                            },
                        },
                        "additionalProperties": False,
                    },
                ]
            },
            "barrier": {
                "type": "object",
                "required": ["kind", "name"],
                "properties": {
                    "kind": {"const": "barrier"},
                    "name": _IDENTIFIER,
                    "timeout_steps": {"type": "integer", "minimum": 1},
                    "failure_policy": {"const": "fail_fast"},
                },
                "additionalProperties": False,
            },
            "segment_evidence": {
                "type": "object",
                "required": ["kind", "ref"],
                "properties": {
                    "kind": {
                        "enum": [
                            "held",
                            "released",
                            "call_effect",
                            "validator",
                            "post_policy",
                            "condition",
                            "unsupported",
                        ]
                    },
                    "ref": {"anyOf": [_IDENTIFIER, {"type": "integer", "minimum": 0}]},
                    "assurance": {"enum": ["projected", "verified"]},
                    "required": {"type": "boolean"},
                },
                "additionalProperties": False,
            },
            "segment_contract": {
                "type": "object",
                "required": ["outcomes"],
                "properties": {
                    "prerequisites": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/segment_evidence"},
                    },
                    "outcomes": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"$ref": "#/$defs/segment_evidence"},
                    },
                },
                "additionalProperties": False,
            },
            "post_policy": {"anyOf": post_policy_variants},
            "validator": {"anyOf": validator_variants},
            "explicit_call": {"anyOf": explicit_calls},
            "node": {
                "anyOf": [
                    {
                        "type": "array",
                        "minItems": 1,
                        "items": {"$ref": "#/$defs/node"},
                        "description": "Shorthand sequence of steps or segments.",
                    },
                    {
                        "type": "object",
                        "required": ["segment", "steps"],
                        "properties": {
                            "segment": _IDENTIFIER,
                            "instruction": _IDENTIFIER,
                            "steps": {"$ref": "#/$defs/node"},
                            "contract": {"$ref": "#/$defs/segment_contract"},
                            "post": {
                                "type": "array",
                                "items": {"$ref": "#/$defs/post_policy"},
                            },
                            "validators": {
                                "type": "array",
                                "items": {"$ref": "#/$defs/validator"},
                            },
                        },
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "required": ["repeat"],
                        "properties": {
                            "repeat": {
                                "type": "object",
                                "required": ["count", "body"],
                                "properties": {
                                    "count": {
                                        "type": "integer",
                                        "minimum": 1,
                                        "maximum": 1000,
                                    },
                                    "body": {"$ref": "#/$defs/node"},
                                },
                                "additionalProperties": False,
                            }
                        },
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "required": ["sequence"],
                        "properties": {
                            "sequence": {
                                "type": "object",
                                "required": ["items"],
                                "properties": {
                                    "items": {
                                        "type": "array",
                                        "minItems": 1,
                                        "items": {"$ref": "#/$defs/node"},
                                    }
                                },
                                "additionalProperties": False,
                            }
                        },
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "required": ["parallel"],
                        "properties": {
                            "parallel": {
                                "type": "object",
                                "required": ["branches", "barrier"],
                                "properties": {
                                    "branches": {
                                        "type": "array",
                                        "minItems": 2,
                                        "items": {"$ref": "#/$defs/node"},
                                    },
                                    "barrier": {"$ref": "#/$defs/barrier"},
                                },
                                "additionalProperties": False,
                            }
                        },
                        "additionalProperties": False,
                    },
                    *shorthand_call_nodes,
                    {
                        "type": "object",
                        "required": ["kind", "items"],
                        "properties": {
                            "kind": {"const": "sequence"},
                            "items": {
                                "type": "array",
                                "minItems": 1,
                                "items": {"$ref": "#/$defs/node"},
                            },
                        },
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "required": ["kind", "count", "body"],
                        "properties": {
                            "kind": {"const": "repeat"},
                            "count": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 1000,
                            },
                            "body": {"$ref": "#/$defs/node"},
                        },
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "required": ["kind", "name", "steps"],
                        "properties": {
                            "kind": {"const": "segment"},
                            "name": _IDENTIFIER,
                            "instruction": _IDENTIFIER,
                            "steps": {"$ref": "#/$defs/node"},
                            "contract": {"$ref": "#/$defs/segment_contract"},
                            "post": {
                                "type": "array",
                                "items": {"$ref": "#/$defs/post_policy"},
                            },
                            "validators": {
                                "type": "array",
                                "items": {"$ref": "#/$defs/validator"},
                            },
                        },
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "required": ["kind", "call"],
                        "properties": {
                            "kind": {"const": "invoke"},
                            "call": {"$ref": "#/$defs/explicit_call"},
                        },
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "required": ["kind", "branches", "barrier"],
                        "properties": {
                            "kind": {"const": "parallel"},
                            "branches": {
                                "type": "array",
                                "minItems": 2,
                                "items": {"$ref": "#/$defs/node"},
                            },
                            "barrier": {"$ref": "#/$defs/barrier"},
                        },
                        "additionalProperties": False,
                    },
                ]
            },
        },
    }


def _integration_schema() -> dict[str, Any]:
    """Build the JSON Schema for Task Program integration files (integration.yaml)."""
    affordance_schema: dict[str, Any] = {
        "anyOf": [
            {
                "type": "object",
                "required": ["entity_id", "kind"],
                "properties": {
                    "entity_id": _IDENTIFIER,
                    "kind": {"const": "antipodal_grasp"},
                    "native_name": _IDENTIFIER,
                    "revision": _IDENTIFIER,
                    "aliases": {"type": "array", "items": _IDENTIFIER},
                    "relative_pose": _POSE_TRANSFORM,
                    "mesh_env_id": {"type": "integer", "minimum": 0},
                    "internal_axis": _VEC3,
                    "grasp_link": _IDENTIFIER,
                },
                "additionalProperties": False,
            },
            {
                "type": "object",
                "required": ["entity_id", "kind"],
                "properties": {
                    "entity_id": _IDENTIFIER,
                    "kind": {"enum": ["support_surface", "container"]},
                    "native_name": _IDENTIFIER,
                    "is_default": {"type": "boolean"},
                    "revision": _IDENTIFIER,
                    "aliases": {"type": "array", "items": _IDENTIFIER},
                    "object_target_pose": _POSE_TRANSFORM,
                    "object_target_frame": {"enum": ["parent", "world_axes"]},
                    "release_clearance": {"type": "number", "minimum": 0},
                },
                "additionalProperties": False,
            },
        ]
    }
    from embodichain.lab.task_program.semantics.scene import (
        SceneCollisionRole,
        SceneCollisionWorldMode,
        SceneDynamics,
    )

    dynamics_enum = {"enum": [item.value for item in SceneDynamics]}
    collision_role_enum = {"enum": [item.value for item in SceneCollisionRole]}
    collision_world_mode_enum = {
        "enum": [item.value for item in SceneCollisionWorldMode]
    }
    return {
        "$schema": _DRAFT_2020_12,
        "$id": "https://embodichain.dev/schemas/task-program/integration.schema.json",
        "title": "EmbodiChain Task Program Integration",
        "description": "Semantic scene binding, task profile defaults, skill options, and allowlisted runtime services (integration.yaml).",
        "type": "object",
        "required": ["program_id", "scene_binding"],
        "properties": {
            "integration_id": {
                **_IDENTIFIER,
                "description": "Optional stable integration ID (defaults to '<program_id>_integration').",
            },
            "program_id": {
                **_IDENTIFIER,
                "description": "Program identifier that must match program.yaml.program_id.",
            },
            "requires": {
                "type": "object",
                "description": "Optional scene and embodiment compatibility contracts.",
                "properties": {
                    "scene_contract": _IDENTIFIER,
                    "embodiment_contract": {
                        **_IDENTIFIER,
                        "description": "Required embodiment skill_profile contract_id, or 'any'.",
                    },
                },
                "additionalProperties": False,
            },
            "scene_binding": {
                "type": "object",
                "description": "Logical scene entities mapped to native physical UIDs.",
                "properties": {
                    "contract_id": _IDENTIFIER,
                    "registry_id": _IDENTIFIER,
                    "collision_world_mode": collision_world_mode_enum,
                    "rigid_objects": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["entity_id"],
                            "properties": {
                                "entity_id": _IDENTIFIER,
                                "simulation_uid": _IDENTIFIER,
                                "aliases": {"type": "array", "items": _IDENTIFIER},
                                "dynamics": dynamics_enum,
                                "collision_role": collision_role_enum,
                                "semantic_type": _IDENTIFIER,
                                "default_grasp_affordance": _IDENTIFIER,
                                "affordances": {
                                    "type": "array",
                                    "items": affordance_schema,
                                },
                            },
                            "additionalProperties": False,
                        },
                    },
                    "articulations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["entity_id"],
                            "properties": {
                                "entity_id": _IDENTIFIER,
                                "simulation_uid": _IDENTIFIER,
                                "aliases": {"type": "array", "items": _IDENTIFIER},
                                "dynamics": dynamics_enum,
                                "collision_role": collision_role_enum,
                                "semantic_type": _IDENTIFIER,
                                "affordances": {
                                    "type": "array",
                                    "items": affordance_schema,
                                },
                            },
                            "additionalProperties": False,
                        },
                    },
                    "rigidized_articulations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["entity_id", "locked_qpos"],
                            "properties": {
                                "entity_id": _IDENTIFIER,
                                "simulation_uid": _IDENTIFIER,
                                "locked_qpos": {
                                    "type": "object",
                                    "additionalProperties": {"type": "number"},
                                },
                                "aliases": {"type": "array", "items": _IDENTIFIER},
                                "dynamics": dynamics_enum,
                                "collision_role": {"const": "none"},
                                "semantic_type": _IDENTIFIER,
                                "default_grasp_affordance": _IDENTIFIER,
                                "joint_position_tolerance": {
                                    "type": "number",
                                    "exclusiveMinimum": 0,
                                },
                                "link_transform_tolerance": {
                                    "type": "number",
                                    "exclusiveMinimum": 0,
                                },
                                "affordances": {
                                    "type": "array",
                                    "items": affordance_schema,
                                },
                            },
                            "additionalProperties": False,
                        },
                    },
                    "links": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": [
                                "entity_id",
                                "articulation_id",
                                "native_link_name",
                            ],
                            "properties": {
                                "entity_id": _IDENTIFIER,
                                "articulation_id": _IDENTIFIER,
                                "native_link_name": _IDENTIFIER,
                                "aliases": {"type": "array", "items": _IDENTIFIER},
                                "dynamics": dynamics_enum,
                                "semantic_type": _IDENTIFIER,
                                "affordances": {
                                    "type": "array",
                                    "items": affordance_schema,
                                },
                            },
                            "additionalProperties": False,
                        },
                    },
                    "cables": {"type": "array", "items": {"type": "object"}},
                },
                "additionalProperties": False,
            },
            "profile": {
                "type": "object",
                "description": "Optional task-level defaults, skill options, and effect monitors. Omitted subsections use deterministic defaults.",
                "properties": {
                    "defaults": {
                        "type": "object",
                        "additionalProperties": _RESOURCES,
                        "description": "Optional per-skill resource slot defaults.",
                    },
                    "skill_options": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "object",
                            "properties": {
                                "kind": {
                                    "enum": [
                                        "pick_up",
                                        "place",
                                        "hand_over",
                                        "move_held_object",
                                        "move_end_effector",
                                        "move_joints",
                                        "slide",
                                        "pour",
                                        "axis_align",
                                        "coordinated_pickment",
                                        "push_object",
                                        "press",
                                        "twist",
                                        "open_door",
                                        "execute_demo_skill",
                                        "observed_cartesian_control",
                                    ]
                                }
                            },
                        },
                        "description": "Per-call Atomic Skill option templates (kind is inferred for known call keys).",
                    },
                    "action_options": {
                        "type": "object",
                        "description": "Deprecated alias for skill_options.",
                    },
                    "effect_monitors": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "object",
                            "properties": {
                                "monitor_id": _IDENTIFIER,
                                "revision": _IDENTIFIER,
                                "params": {"type": "object"},
                            },
                            "additionalProperties": False,
                        },
                        "description": "Effect monitors for verified policies (omission auto-populates builtin.composite_effect rev 1).",
                    },
                    "skill_presets": {
                        "type": "object",
                        "additionalProperties": _IDENTIFIER,
                    },
                    "grounding_providers": {
                        "type": "object",
                        "additionalProperties": _IDENTIFIER,
                    },
                },
                "additionalProperties": False,
            },
            "runtime_services": {
                "type": "object",
                "description": "Optional allowlisted task-specific runtime services.",
                "properties": {
                    "grasp_pose_generators": {"type": "object"},
                    "grasp_pose_generator_overrides": {"type": "object"},
                    "hand_geometries": {"type": "object"},
                    "handover_pose_providers": {
                        "type": "array",
                        "items": {"type": "object"},
                    },
                    "registered_semantic_lowerers": {
                        "type": "array",
                        "items": {"type": "object"},
                    },
                    "parallel_safety": {
                        "oneOf": [
                            {"const": "calibrated_empty_arena"},
                            {
                                "type": "object",
                                "required": ["kind"],
                                "properties": {
                                    "kind": {"const": "calibrated_workcell"},
                                    "pad_contacts": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "required": ["eef", "object"],
                                            "properties": {
                                                "eef": _IDENTIFIER,
                                                "object": _IDENTIFIER,
                                            },
                                            "additionalProperties": False,
                                        },
                                    },
                                },
                                "additionalProperties": False,
                            },
                        ]
                    },
                    "control_part_evidence": {"type": "object"},
                    "settle_presets": {"type": "object"},
                    "cable_material": {"type": "object"},
                    "nominal_motion_sources": {
                        "type": "array",
                        "items": {"type": "object"},
                    },
                    "demo_skills": {"type": "object"},
                },
                "additionalProperties": False,
            },
            "asset_requirements": {"type": "object"},
        },
        "additionalProperties": False,
    }


def _execution_policy_schema() -> dict[str, Any]:
    """Build the JSON Schema for Task Program execution policies."""
    from embodichain.lab.sim.atomic_skills.policies import DynamicCollisionMode

    dynamic_collision_modes = [item.value for item in DynamicCollisionMode]
    return {
        "$schema": _DRAFT_2020_12,
        "$id": "https://embodichain.dev/schemas/task-program/execution_policy.schema.json",
        "title": "EmbodiChain Task Program Execution Policy",
        "description": "Motion, tracking, recovery, runner, and effect-assurance settings for Task Program execution.",
        "type": "object",
        "required": [
            "policy_id",
            "preset_id",
            "motion",
            "tracking",
            "recovery",
            "workflow_recovery",
            "runner",
            "effect_assurance",
        ],
        "properties": {
            "policy_id": _IDENTIFIER,
            "preset_id": _IDENTIFIER,
            "requires": {
                "type": "object",
                "description": "Optional embodiment contract requirement. Omit or set 'any' for an arm-agnostic policy.",
                "properties": {"embodiment_contract": _IDENTIFIER},
                "additionalProperties": False,
            },
            "required_planner": _IDENTIFIER,
            "planner": {
                "type": "object",
                "required": ["type"],
                "properties": {
                    "type": _IDENTIFIER,
                    "config": {"type": "object"},
                },
                "additionalProperties": False,
            },
            "motion": {
                "type": "object",
                "required": ["sample_count"],
                "properties": {
                    "strategy": {"enum": ["ik_interp", "motion_gen"]},
                    "sample_count": {"type": "integer", "minimum": 2},
                    "velocity_limit": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0,
                    },
                    "acceleration_limit": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0,
                    },
                    "dynamic_collision_mode": {"enum": dynamic_collision_modes},
                    "velocity_targets": _IDENTIFIER,
                    "interpolation_mode": {"enum": ["adaptive", "fixed_grid"]},
                    "interpolate_position_step": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0,
                    },
                    "ik_seed_mode": {"enum": ["batched", "sequential"]},
                    "plan_opts": {
                        "type": "object",
                        "required": ["kind"],
                        "properties": {
                            "kind": {"const": "trapezoidal"},
                            "stop_at_waypoints": {"type": "boolean"},
                            "blend_tolerance": {"type": "number", "minimum": 0},
                            "collinearity_tolerance": {"type": "number", "minimum": 0},
                        },
                        "additionalProperties": False,
                    },
                    "phase_paths": {"type": "object"},
                    "sample_count_retries": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 2},
                    },
                    "segment_sample_count_retries": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 2},
                    },
                    "segment_continuous_ik_recovery": {"type": "boolean"},
                    "require_final_velocity": {"type": "boolean"},
                    "final_velocity_rejection": _IDENTIFIER,
                },
                "additionalProperties": False,
            },
            "tracking": {
                "anyOf": [
                    {
                        "type": "object",
                        "required": ["kind"],
                        "properties": {
                            "kind": {"const": "timed"},
                            "settle_duration": {"type": "number", "minimum": 0},
                            "boundary_reference_bridge": {"type": "boolean"},
                            "boundary_stop": {"type": "boolean"},
                            "boundary_position_tolerance": {
                                "type": "number",
                                "minimum": 0,
                            },
                            "boundary_velocity_tolerance": {
                                "type": "number",
                                "minimum": 0,
                            },
                            "boundary_timeout": {"type": "number", "minimum": 0},
                        },
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "required": [
                            "kind",
                            "in_flight_max_abs_error",
                            "terminal_max_abs_error",
                        ],
                        "properties": {
                            "kind": {"const": "joint_position"},
                            "in_flight_max_abs_error": {
                                "type": "number",
                                "exclusiveMinimum": 0,
                            },
                            "terminal_max_abs_error": {
                                "type": "number",
                                "exclusiveMinimum": 0,
                            },
                            "terminal_settle_timeout": {
                                "type": "number",
                                "minimum": 0,
                            },
                            "consecutive_violations": {
                                "type": "integer",
                                "minimum": 1,
                            },
                            "consecutive_acceptances": {
                                "type": "integer",
                                "minimum": 1,
                            },
                            "grace_period": {"type": "number", "minimum": 0},
                            "boundary_reference_bridge": {"type": "boolean"},
                            "boundary_stop": {"type": "boolean"},
                            "boundary_position_tolerance": {
                                "type": "number",
                                "minimum": 0,
                            },
                            "boundary_velocity_tolerance": {
                                "type": "number",
                                "minimum": 0,
                            },
                            "boundary_timeout": {"type": "number", "minimum": 0},
                        },
                        "additionalProperties": False,
                    },
                ]
            },
            "recovery": {
                "type": "object",
                "properties": {
                    "max_replans": {"type": "integer", "minimum": 0},
                    "max_skill_retries": {"type": "integer", "minimum": 0},
                    "max_action_retries": {"type": "integer", "minimum": 0},
                    "skill_timeout": {"type": "number", "exclusiveMinimum": 0},
                    "action_timeout": {"type": "number", "exclusiveMinimum": 0},
                    "goal_translation_threshold": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                    },
                    "goal_rotation_threshold": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                    },
                    "retry_all_failed_plans": {"type": "boolean"},
                    "planning_budget": {"type": ["object", "null"]},
                    "planning_recovery": {"type": ["object", "null"]},
                },
                "additionalProperties": False,
            },
            "workflow_recovery": {
                "type": "object",
                "required": ["max_recovery_attempts"],
                "properties": {
                    "max_recovery_attempts": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 100,
                    }
                },
                "additionalProperties": False,
            },
            "runner": {
                "type": "object",
                "required": [
                    "hold_on_completion",
                    "hold_during_effect_verification",
                ],
                "properties": {
                    "hold_on_completion": {"type": "boolean"},
                    "hold_during_effect_verification": {"type": "boolean"},
                    "minimum_cycle_time": {"type": "number", "minimum": 0},
                    "command_timeout": {"type": "number", "exclusiveMinimum": 0},
                    "safe_stop_timeout": {"type": "number", "exclusiveMinimum": 0},
                },
                "additionalProperties": False,
            },
            "effect_assurance": {
                "enum": ["projected", "verified"],
                "description": "'projected' advances semantic state after command completion; 'verified' requires measured effect evidence.",
            },
        },
        "additionalProperties": False,
    }


def _deployment_schema() -> dict[str, Any]:
    """Build the JSON Schema for runnable Task Program deployments (task.<embodiment>.yaml)."""
    component_selector_or_str: dict[str, Any] = {
        "anyOf": [
            {
                **_IDENTIFIER,
                "description": "Short official component name or relative/package YAML path.",
            },
            {
                "type": "object",
                "required": ["component"],
                "properties": {
                    "component": _IDENTIFIER,
                    "overrides": {"type": "object"},
                },
                "additionalProperties": False,
            },
            {
                "type": "object",
                "required": ["inline"],
                "properties": {"inline": {"type": "object"}},
                "additionalProperties": False,
            },
        ]
    }
    return {
        "$schema": _DRAFT_2020_12,
        "$id": "https://embodichain.dev/schemas/task-program/deployment.schema.json",
        "title": "EmbodiChain Task Program Deployment",
        "description": "Runnable Gym deployment binding an environment, embodiment, and Task Program (task.<embodiment>.yaml).",
        "type": "object",
        "required": ["id", "task_program"],
        "properties": {
            "id": {
                **_IDENTIFIER,
                "description": "Unique Gym environment ID (e.g. MyPickPlace-Franka-v1).",
            },
            "environment": {
                "description": "Reusable physical environment component or default/newton variant map.",
                "anyOf": [
                    {
                        "type": "object",
                        "required": ["component"],
                        "properties": {"component": _IDENTIFIER},
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "default": _IDENTIFIER,
                            "newton": _IDENTIFIER,
                        },
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "required": ["variants"],
                        "properties": {
                            "variants": {
                                "type": "object",
                                "properties": {
                                    "default": _IDENTIFIER,
                                    "newton": _IDENTIFIER,
                                },
                                "additionalProperties": False,
                            }
                        },
                        "additionalProperties": False,
                    },
                ],
            },
            "embodiment": {
                "description": "Official embodiment name (e.g. franka_panda), component path, or {component, overrides, camera_overrides}.",
                "anyOf": [
                    _IDENTIFIER,
                    {
                        "type": "object",
                        "required": ["component"],
                        "properties": {
                            "component": _IDENTIFIER,
                            "overrides": {"type": "object"},
                            "camera_overrides": {"type": "object"},
                        },
                        "additionalProperties": False,
                    },
                ],
            },
            "task_program": {
                "type": "object",
                "required": ["program", "integration", "execution_policy"],
                "properties": {
                    "program": component_selector_or_str,
                    "integration": component_selector_or_str,
                    "execution_policy": {
                        "description": "Official policy name (e.g. open_loop, trajectory_open_loop, verified_motion_gen), YAML path, or {component, overrides}.",
                        **component_selector_or_str,
                    },
                    "execution": {"enum": ["expert", "policy"]},
                    "action_owners": {
                        "type": "object",
                        "additionalProperties": {"const": "policy"},
                    },
                    "tcp_symmetry": {"enum": ["z_roll_180", "none"]},
                },
                "additionalProperties": False,
            },
            "evaluation": {
                "type": "object",
                "required": ["component"],
                "properties": {"component": _IDENTIFIER},
                "additionalProperties": False,
            },
            "objective": {
                "type": "object",
                "required": ["component"],
                "properties": {"component": _IDENTIFIER},
                "additionalProperties": False,
            },
            "expansion": {"type": "object"},
            "real2sim": {"type": "object"},
            "rl_task": {"type": "object"},
            "ground_plane_visible": {"type": ["boolean", "null"]},
        },
        "additionalProperties": True,
    }


def build_task_program_json_schema(kind: str = "program") -> dict[str, Any]:
    """Return a Draft 2020-12 JSON Schema for one Task Program configuration kind.

    Args:
        kind: One of ``"program"``, ``"integration"``, ``"execution_policy"``,
            or ``"deployment"``.

    Returns:
        JSON-serializable schema dictionary suitable for IDE validation and
        YAML Language Server ``$schema`` annotations.

    Raises:
        ValueError: If ``kind`` is not in :data:`SCHEMA_KINDS`.
    """
    builders = {
        "program": _program_schema,
        "integration": _integration_schema,
        "execution_policy": _execution_policy_schema,
        "deployment": _deployment_schema,
    }
    if kind not in builders:
        raise ValueError(
            f"Unsupported schema kind {kind!r}; expected one of {list(SCHEMA_KINDS)}."
        )
    return builders[kind]()
