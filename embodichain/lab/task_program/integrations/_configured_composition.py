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

"""Compose configured Task Program deployments from typed YAML components."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from embodichain.lab.evaluation import PredicateRegistry
    from embodichain.lab.task_program.language.schema import TaskProgramCfg
    from .catalog import TaskProgramIntegrationCatalog

from embodichain.lab.task_program.language.authoring import (
    NormalizedTaskProgram,
    REGISTERED_CALL_SHORTHANDS,
)
from embodichain.lab.task_program.language.schema import TaskProgramIntegrationCfg
from embodichain.utils.config_paths import (
    resolve_component_path,
    resolve_config_path,
)
from embodichain.planner_registry import planner_type_names
from embodichain.utils.utility import load_config

from .composition import (
    ConfiguredTaskProgramDeployment as _ConfiguredTaskProgramDeployment,
)
from ._program_overrides import _ProgramComponentOverrides
from .configured import (
    _ConfiguredTaskProgramAdapterFactory,
    _decode_configured_task_program_integration,
    _decode_motion_policy,
    _decode_recovery_policy,
    _identifier,
    _identifier_mapping,
    _normalize_skill_options_key,
    _normalize_recovery_policy_keys,
    _mapping,
)

__all__: list[str] = []

_RUNTIME_SERVICE_FIELDS = frozenset(
    {
        "grasp_pose_generators",
        "hand_geometries",
        "handover_pose_providers",
        "registered_semantic_lowerers",
        "control_part_evidence",
        "settle_presets",
        "cable_material",
    }
)
_TASK_RUNTIME_SERVICE_FIELDS = _RUNTIME_SERVICE_FIELDS | frozenset(
    {"grasp_pose_generator_overrides", "nominal_motion_sources"}
)
_GRASP_GENERATOR_OVERRIDE_FIELDS = frozenset(
    {
        "angle_weight",
        "center_weight",
        "sample_count",
        "max_candidates",
        "approach_direction_samples",
        "validation_approach_directions",
        "validation_support_up_axis",
        "validation_physics_config",
        "closing_mode",
        "preload_ratio",
        "point_spacing",
        "filter_ground_collision",
        "tcp_symmetry",
        "force_refresh",
    }
)
_EXECUTION_POLICY_OVERRIDE_FIELDS = {
    "motion": frozenset(
        {
            "sample_count",
            "velocity_limit",
            "acceleration_limit",
            "dynamic_collision_mode",
            "ik_seed_mode",
        }
    ),
    "recovery": frozenset({"skill_timeout", "goal_rotation_threshold"}),
}
_CALL_TO_SKILL_KIND: dict[str, str] = {
    "pick": "pick_up",
    "place": "place",
    "hand_over": "hand_over",
    "move_held_object": "move_held_object",
    "simulation.move_held_object": "move_held_object",
    "simulation.articulation_link_slide": "slide",
    "simulation.park": "move_joints",
    "simulation.move_end_effector": "move_end_effector",
    "simulation.pour": "pour",
    "simulation.axis_align": "axis_align",
    "simulation.coordinated_transport": "coordinated_pickment",
    "simulation.push_object": "push_object",
    "simulation.press": "press",
    "simulation.twist": "twist",
    "simulation.open_door": "open_door",
    "simulation.place_relative": "place",
    "simulation.kinematic_joint_replay": "move_joints",
    "simulation.joint_trajectory_phase": "move_joints",
    "simulation.cable_pickup": "pick_up",
    "simulation.cable_place": "place",
    "simulation.material_slice": "move_end_effector",
}
_LOWERER_KIND_TO_CALL_AND_SKILL: dict[str, tuple[str, str]] = {
    "articulation_link_slide": ("simulation.articulation_link_slide", "slide"),
    "park": ("simulation.park", "move_joints"),
    "move_end_effector": ("simulation.move_end_effector", "move_end_effector"),
    "move_held_object": ("simulation.move_held_object", "move_held_object"),
    "pour": ("simulation.pour", "pour"),
    "axis_align": ("simulation.axis_align", "axis_align"),
    "coordinated_transport": (
        "simulation.coordinated_transport",
        "coordinated_pickment",
    ),
    "push_object": ("simulation.push_object", "push_object"),
    "press": ("simulation.press", "press"),
    "twist": ("simulation.twist", "twist"),
    "open_door": ("simulation.open_door", "open_door"),
    "place_relative": ("simulation.place_relative", "place"),
    "kinematic_joint_replay": ("simulation.kinematic_joint_replay", "move_joints"),
    "joint_trajectory_phase": ("simulation.joint_trajectory_phase", "move_joints"),
    "material_slice": ("simulation.material_slice", "move_end_effector"),
}
_SINGLE_SLOT_SKILL_KINDS = frozenset(
    {
        "pick_up",
        "place",
        "move_held_object",
        "slide",
        "move_joints",
        "move_end_effector",
        "pour",
        "axis_align",
        "push_object",
        "press",
        "twist",
        "open_door",
        "execute_demo_skill",
    }
)
_GRASP_REQUIRED_SKILL_KINDS = frozenset(
    {"pick_up", "place", "slide", "pour", "axis_align"}
)
_VERIFIED_MONITOR_BUILTIN_CALLS = frozenset(
    {"pick", "place", "hand_over", "move_held_object"}
)
_DEFAULT_EFFECT_MONITOR = {
    "monitor_id": "builtin.composite_effect",
    "revision": "1",
}


def _canonical_call_key(key: str) -> str:
    """Expand a registered-call shorthand key to its canonical semantic call ID."""
    return REGISTERED_CALL_SHORTHANDS.get(key, key)


def _normalize_call_keyed_mapping(
    raw: Mapping[str, object], *, path: str
) -> dict[str, object]:
    """Normalize shorthand call keys while rejecting duplicate canonical collisions."""
    result: dict[str, object] = {}
    for key, value in raw.items():
        name = _identifier(key, path=f"{path} keys")
        canonical = _canonical_call_key(name)
        if canonical in result:
            raise ValueError(
                f"{path} declares duplicate call key {canonical!r} "
                f"(conflicts with shorthand {name!r})."
            )
        result[canonical] = deepcopy(value)
    return result


def _normalize_profile_defaults(
    raw: Mapping[str, object], *, path: str
) -> dict[str, object]:
    """Normalize semantic-call aliases in profile.defaults to atomic skill IDs."""
    result: dict[str, object] = {}
    for key, value in raw.items():
        name = _identifier(key, path=f"{path} keys")
        canonical_call = _canonical_call_key(name)
        skill_key = _CALL_TO_SKILL_KIND.get(canonical_call, name)
        if skill_key in result:
            raise ValueError(
                f"{path} declares duplicate skill default {skill_key!r} "
                f"(conflicts with alias {name!r})."
            )
        result[skill_key] = deepcopy(value)
    return result


def _infer_default_skill_options(
    runtime_services: Mapping[str, object],
) -> dict[str, dict[str, object]]:
    """Build standard default skill_options when profile.skill_options is omitted."""
    options: dict[str, dict[str, object]] = {
        "pick": {"kind": "pick_up"},
        "place": {"kind": "place"},
    }
    if runtime_services.get("handover_pose_providers"):
        options["hand_over"] = {"kind": "hand_over"}
    lowerers = runtime_services.get("registered_semantic_lowerers", ())
    if isinstance(lowerers, Sequence) and not isinstance(lowerers, (str, bytes)):
        for item in lowerers:
            if isinstance(item, Mapping):
                kind = item.get("kind")
                if isinstance(kind, str) and kind in _LOWERER_KIND_TO_CALL_AND_SKILL:
                    call_id, skill_kind = _LOWERER_KIND_TO_CALL_AND_SKILL[kind]
                    options.setdefault(call_id, {"kind": skill_kind})
    return options


def _infer_profile_defaults(
    *,
    skill_profile: Mapping[str, object],
    skill_options: Mapping[str, object],
) -> dict[str, dict[str, str]]:
    """Infer unambiguous resource defaults from the selected embodiment profile."""
    resources = skill_profile.get("resources", ())
    if not isinstance(resources, Sequence) or isinstance(resources, (str, bytes)):
        return {}
    by_id: dict[str, Mapping[str, object]] = {}
    for resource in resources:
        if isinstance(resource, Mapping) and isinstance(
            resource.get("resource_id"), str
        ):
            by_id[resource["resource_id"]] = resource
    default_primary: str | None = None
    if "primary_manipulator" in by_id:
        default_primary = "primary_manipulator"
    elif len(by_id) == 1:
        default_primary = next(iter(by_id))

    def _endpoint_ids(resource_id: str) -> set[str]:
        resource = by_id.get(resource_id, {})
        endpoints = resource.get("endpoints", ())
        if not isinstance(endpoints, Sequence) or isinstance(endpoints, (str, bytes)):
            return set()
        return {
            ep["endpoint_id"]
            for ep in endpoints
            if isinstance(ep, Mapping) and isinstance(ep.get("endpoint_id"), str)
        }

    defaults: dict[str, dict[str, str]] = {}
    primary_endpoints = (
        _endpoint_ids(default_primary) if default_primary is not None else set()
    )
    for entry in skill_options.values():
        if not isinstance(entry, Mapping):
            continue
        skill_kind = entry.get("kind")
        if not isinstance(skill_kind, str):
            continue
        if skill_kind in _SINGLE_SLOT_SKILL_KINDS and default_primary is not None:
            if "motion" not in primary_endpoints:
                continue
            if (
                skill_kind in _GRASP_REQUIRED_SKILL_KINDS
                and "grasp" not in primary_endpoints
            ):
                continue
            defaults.setdefault(skill_kind, {"primary": default_primary})
        elif skill_kind == "hand_over" and {"left", "right"} <= set(by_id):
            left_eps = _endpoint_ids("left")
            right_eps = _endpoint_ids("right")
            if {"motion", "grasp"} <= left_eps and {"motion", "grasp"} <= right_eps:
                defaults.setdefault(
                    "hand_over", {"source": "left", "destination": "right"}
                )
    return defaults


def _infer_effect_monitors(
    *,
    effect_assurance: object,
    skill_options: Mapping[str, object],
    runtime_services: Mapping[str, object],
) -> dict[str, dict[str, object]]:
    """Derive standard effect monitors when profile.effect_monitors is omitted."""
    if effect_assurance != "verified":
        return {}
    has_routed_transport = False
    lowerers = runtime_services.get("registered_semantic_lowerers", ())
    if isinstance(lowerers, Sequence) and not isinstance(lowerers, (str, bytes)):
        has_routed_transport = any(
            isinstance(item, Mapping)
            and item.get("kind") == "move_held_object"
            and "routes" in item
            for item in lowerers
        )
    monitors: dict[str, dict[str, object]] = {}
    for call_id in skill_options:
        if call_id in _VERIFIED_MONITOR_BUILTIN_CALLS or (
            call_id == "simulation.move_held_object" and has_routed_transport
        ):
            monitors[call_id] = deepcopy(_DEFAULT_EFFECT_MONITOR)
    return monitors


def _component_path(
    value: object,
    *,
    base_dir: Path,
    path: str,
    suffixes: frozenset[str],
    category: str | None = None,
) -> Path:
    """Resolve one packaged, named, or owner-relative Task Program component path."""
    selected = _identifier(value, path=path)
    component_path = (
        resolve_component_path(selected, category=category, base_dir=base_dir).resolve()
        if category is not None
        else resolve_config_path(selected, base_dir=base_dir).resolve()
    )
    if component_path.suffix.lower() not in suffixes:
        rendered = sorted(suffixes)
        raise ValueError(f"{path} must use one of {rendered}: {component_path}.")
    if not component_path.is_file():
        raise FileNotFoundError(f"{path} is not a file: {component_path}.")
    return component_path


def _owned_mapping(value: object, *, path: str) -> dict[str, object]:
    """Return an independently owned exact string-keyed mapping."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping.")
    if not all(type(key) is str for key in value):
        raise TypeError(f"{path} keys must be exact strings.")
    return deepcopy(dict(value))


def _owned_sequence(value: object, *, path: str) -> list[object]:
    """Return an independently owned non-string sequence."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{path} must be a sequence.")
    return deepcopy(list(value))


def _load_yaml_component(path: Path, *, field_name: str) -> dict[str, object]:
    """Load one YAML component mapping."""
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError(f"{field_name} must be a YAML file: {path}.")
    return _owned_mapping(load_config(path), path=field_name)


def _decode_planner_config(value: object, *, path: str) -> dict[str, object]:
    """Decode an executable-free planner selection from an execution policy."""
    config = _mapping(
        value,
        path=path,
        required=frozenset({"type"}),
        optional=frozenset({"config"}),
    )
    planner_type = _identifier(config["type"], path=f"{path}.type")
    if planner_type not in planner_type_names():
        raise ValueError(
            f"{path}.type must be one of {sorted(planner_type_names())}, "
            f"got {planner_type!r}."
        )
    options = config.get("config", {})
    if not isinstance(options, Mapping):
        raise TypeError(f"{path}.config must be a mapping.")
    planner_config = {
        "type": planner_type,
        "config": deepcopy(dict(options)),
    }
    from .simulation.environment import _planner_cfg_from_config

    _planner_cfg_from_config(planner_config, robot_uid="__configured_policy__")
    return planner_config


def _merge_runtime_services(
    skill_profile_services: object,
    task_services: object,
) -> dict[str, object]:
    """Compose disjoint typed runtime-service fields without deep merging."""
    skill_profile = _mapping(
        skill_profile_services,
        path="embodiment component.skill_profile.runtime_services",
        required=frozenset(),
        optional=_RUNTIME_SERVICE_FIELDS,
    )
    task = _mapping(
        task_services,
        path="integration.runtime_services",
        required=frozenset(),
        optional=_TASK_RUNTIME_SERVICE_FIELDS,
    )
    result: dict[str, object] = {}

    skill_profile_generators = _owned_mapping(
        skill_profile.get("grasp_pose_generators", {}),
        path=(
            "embodiment component.skill_profile.runtime_services."
            "grasp_pose_generators"
        ),
    )
    task_generators = _owned_mapping(
        task.get("grasp_pose_generators", {}),
        path="integration.runtime_services.grasp_pose_generators",
    )
    duplicate_generators = sorted(set(skill_profile_generators) & set(task_generators))
    if duplicate_generators:
        raise ValueError(
            "Skill profile and task runtime services define duplicate grasp generator "
            f"targets: {duplicate_generators}."
        )
    generators = {
        **skill_profile_generators,
        **task_generators,
    }
    generator_overrides = _owned_mapping(
        task.get("grasp_pose_generator_overrides", {}),
        path="integration.runtime_services.grasp_pose_generator_overrides",
    )
    for target_id, override_value in generator_overrides.items():
        if target_id not in generators:
            raise ValueError(
                f"Grasp generator override target {target_id!r} is not declared "
                "by the selected skill profile."
            )
        overrides = _mapping(
            override_value,
            path=(
                "integration.runtime_services.grasp_pose_generator_overrides."
                f"{target_id}"
            ),
            required=frozenset(),
            optional=_GRASP_GENERATOR_OVERRIDE_FIELDS,
        )
        generator = _owned_mapping(
            generators[target_id],
            path=f"runtime_services.grasp_pose_generators.{target_id}",
        )
        generator.update(deepcopy(dict(overrides)))
        generators[target_id] = generator
    if generators:
        result["grasp_pose_generators"] = generators

    profile_hands = _owned_mapping(
        skill_profile.get("hand_geometries", {}),
        path="embodiment component.skill_profile.runtime_services.hand_geometries",
    )
    task_hands = _owned_mapping(
        task.get("hand_geometries", {}),
        path="integration.runtime_services.hand_geometries",
    )
    duplicates = sorted(set(profile_hands) & set(task_hands))
    if duplicates:
        raise ValueError(
            f"Hand geometry targets must have exactly one owner; duplicates: {duplicates}."
        )
    if profile_hands or task_hands:
        result["hand_geometries"] = {**profile_hands, **task_hands}

    for field_name in (
        "handover_pose_providers",
        "registered_semantic_lowerers",
    ):
        skill_profile_values = _owned_sequence(
            skill_profile.get(field_name, ()),
            path=(
                "embodiment component.skill_profile.runtime_services." f"{field_name}"
            ),
        )
        task_values = _owned_sequence(
            task.get(field_name, ()),
            path=f"integration.runtime_services.{field_name}",
        )
        if skill_profile_values or task_values:
            result[field_name] = [*skill_profile_values, *task_values]

    skill_profile_evidence = skill_profile.get("control_part_evidence")
    task_evidence = task.get("control_part_evidence")
    if skill_profile_evidence is not None and task_evidence is not None:
        raise ValueError(
            "control_part_evidence must be owned by exactly one skill profile or "
            "task component."
        )
    evidence = task_evidence if task_evidence is not None else skill_profile_evidence
    if evidence is not None:
        result["control_part_evidence"] = deepcopy(evidence)
    if "cable_material" in skill_profile and "cable_material" in task:
        raise ValueError("cable_material must have exactly one owner.")
    if "cable_material" in task or "cable_material" in skill_profile:
        result["cable_material"] = deepcopy(
            task.get("cable_material", skill_profile.get("cable_material"))
        )
    if "nominal_motion_sources" in task:
        result["nominal_motion_sources"] = _owned_sequence(
            task["nominal_motion_sources"],
            path="integration.runtime_services.nominal_motion_sources",
        )
    if "settle_presets" in skill_profile or "settle_presets" in task:
        profile_presets = _owned_mapping(
            skill_profile.get("settle_presets", {}),
            path="skill_profile.runtime_services.settle_presets",
        )
        task_presets = _owned_mapping(
            task.get("settle_presets", {}),
            path="integration.runtime_services.settle_presets",
        )
        duplicate = set(profile_presets) & set(task_presets)
        if duplicate:
            raise ValueError(f"Duplicate settle-preset ownership: {sorted(duplicate)}.")
        result["settle_presets"] = {**profile_presets, **task_presets}
    return result


def _resolve_execution_policy(
    value: object,
    *,
    base_dir: Path,
) -> tuple[Path | None, dict[str, object]]:
    """Load a policy path or component selector with bounded scalar overrides."""
    selection_path = "task_program.execution_policy"
    overrides: Mapping[str, object] = {}
    component_field = selection_path
    inline = isinstance(value, Mapping) and "inline" in value
    if inline:
        component = None
    elif isinstance(value, str):
        component = value
    else:
        selection = _mapping(
            value,
            path=selection_path,
            required=frozenset({"component"}),
            optional=frozenset({"overrides"}),
        )
        component = selection["component"]
        component_field = f"{selection_path}.component"
        overrides = _mapping(
            selection.get("overrides", {}),
            path=f"{selection_path}.overrides",
            required=frozenset(),
            optional=frozenset(_EXECUTION_POLICY_OVERRIDE_FIELDS),
        )
    policy_path = (
        None
        if inline
        else _component_path(
            component,
            base_dir=base_dir,
            path=component_field,
            suffixes=frozenset({".yaml", ".yml"}),
            category="execution_policies",
        )
    )
    raw_policy = (
        _inline_component(value, path=selection_path)
        if inline
        else _load_yaml_component(policy_path, field_name="execution policy")
    )
    policy = dict(
        _mapping(
            raw_policy,
            path="execution policy",
            required=frozenset(
                {
                    "policy_id",
                    "preset_id",
                    "motion",
                    "tracking",
                    "recovery",
                    "workflow_recovery",
                    "runner",
                    "effect_assurance",
                }
            ),
            optional=frozenset({"requires", "required_planner", "planner"}),
        )
    )
    if "requires" in policy:
        policy_req = _mapping(
            policy["requires"],
            path="execution policy.requires",
            required=frozenset(),
            optional=frozenset({"embodiment_contract"}),
        )
        if "embodiment_contract" in policy_req:
            _identifier(
                policy_req["embodiment_contract"],
                path="execution policy.requires.embodiment_contract",
            )
    _identifier(policy["policy_id"], path="execution policy.policy_id")
    policy["recovery"] = _normalize_recovery_policy_keys(
        policy["recovery"], path="execution policy.recovery"
    )
    for group, values in overrides.items():
        if group == "recovery":
            values = _normalize_recovery_policy_keys(
                values, path=f"{selection_path}.overrides.recovery"
            )
        patch = _mapping(
            values,
            path=f"{selection_path}.overrides.{group}",
            required=frozenset(),
            optional=_EXECUTION_POLICY_OVERRIDE_FIELDS[group],
        )
        merged = _owned_mapping(policy[group], path=f"execution policy.{group}")
        merged.update(deepcopy(dict(patch)))
        policy[group] = merged
    # Reuse the production value decoders after patching. Policy identity,
    # contracts, planner, tracking and effect assurance remain component-owned.
    _decode_motion_policy(policy["motion"], path="execution policy.motion")
    _decode_recovery_policy(policy["recovery"], path="execution policy.recovery")
    if "planner" in policy:
        policy["planner"] = _decode_planner_config(
            policy["planner"],
            path="execution policy.planner",
        )
        required_planner = policy.get("required_planner")
        if (
            required_planner is not None
            and required_planner != policy["planner"]["type"]
        ):
            raise ValueError(
                "execution policy.required_planner must match "
                "execution policy.planner.type when both are declared."
            )
    return policy_path, policy


def _apply_integration_overrides(
    source: object, overrides: object
) -> dict[str, object]:
    """Apply closed deployment tuning to an owned integration declaration."""
    result = _owned_mapping(source, path="task integration")
    patch = _mapping(
        overrides,
        path="integration.overrides",
        required=frozenset(),
        optional=frozenset({"integration_id", "requires", "profile"}),
    )
    if "integration_id" in patch:
        result["integration_id"] = _identifier(
            patch["integration_id"], path="integration.overrides.integration_id"
        )
    if "requires" in patch:
        requirements = _mapping(
            patch["requires"],
            path="integration.overrides.requires",
            required=frozenset(),
            optional=frozenset({"embodiment_contract"}),
        )
        result.setdefault("requires", {})
        result["requires"] = _owned_mapping(
            result["requires"], path="task integration.requires"
        )
        result["requires"].update(deepcopy(dict(requirements)))
    if "profile" in patch:
        result["profile"] = _owned_mapping(
            _normalize_skill_options_key(
                result.get("profile", {}), path="task integration.profile"
            ),
            path="task integration.profile",
        )
        profile = _mapping(
            patch["profile"],
            path="integration.overrides.profile",
            required=frozenset(),
            optional=frozenset({"defaults", "skill_options"}),
        )
        defaults = _owned_mapping(
            profile.get("defaults", {}), path="integration.overrides.profile.defaults"
        )
        for name, value in defaults.items():
            existing = result["profile"].get("defaults", {})
            canonical_name = _canonical_call_key(name)
            existing_by_canonical = {_canonical_call_key(k): k for k in existing}
            target_key = existing_by_canonical.get(canonical_name)
            if target_key is None:
                raise ValueError(
                    f"Integration override names undeclared resource default {name!r}."
                )
            resources = _mapping(
                value,
                path=f"integration.overrides.profile.defaults.{name}",
                required=frozenset(),
                optional=frozenset(existing[target_key]),
            )
            existing[target_key] = deepcopy(dict(existing[target_key]))
            for slot, resource in resources.items():
                existing[target_key][slot] = _identifier(
                    resource,
                    path=f"integration.overrides.profile.defaults.{name}.{slot}",
                )
        options = _owned_mapping(
            profile.get("skill_options", {}),
            path="integration.overrides.profile.skill_options",
        )
        allowed = frozenset(
            {
                "pre_grasp_distance",
                "lift_height",
                "hand_interp_steps",
                "grasp_settle_steps",
                "release_settle_steps",
                "approach_alignment_max_angle",
                "approach_along_grasp_axis",
                "cartesian_lift",
                "cartesian_approach",
                "fixed_object_to_eef",
                "preserve_current_object_orientation",
            }
        )
        if options and "skill_options" not in result["profile"]:
            result["profile"]["skill_options"] = _infer_default_skill_options(
                result.get("runtime_services", {})
            )
        for name, value in options.items():
            existing = result["profile"].get("skill_options", {})
            canonical_name = _canonical_call_key(name)
            existing_by_canonical = {_canonical_call_key(k): k for k in existing}
            target_key = existing_by_canonical.get(canonical_name)
            if target_key is None:
                raise ValueError(
                    f"Integration override names undeclared skill {name!r}."
                )
            fields = _mapping(
                value,
                path=f"integration.overrides.profile.skill_options.{name}",
                required=frozenset(),
                optional=allowed,
            )
            base_entry = deepcopy(dict(existing[target_key]))
            if "kind" not in base_entry and canonical_name in _CALL_TO_SKILL_KIND:
                base_entry["kind"] = _CALL_TO_SKILL_KIND[canonical_name]
            existing[target_key] = {
                **base_entry,
                **deepcopy(dict(fields)),
            }
    return result


def _select_integration(
    value: object, *, base_dir: Path
) -> tuple[dict[str, object], Path]:
    """Select and validate integration declarations without loading runtime assets."""
    integration_selector = value
    overrides = None
    if (
        isinstance(integration_selector, Mapping)
        and "component" in integration_selector
    ):
        selector = _mapping(
            integration_selector,
            path="task_program.integration",
            required=frozenset({"component"}),
            optional=frozenset({"overrides"}),
        )
        integration_selector = selector["component"]
        overrides = _owned_mapping(
            selector.get("overrides", {}), path="integration.overrides"
        )
    if isinstance(integration_selector, Mapping):
        integration_path = None
        integration_source = _inline_component(
            integration_selector, path="task_program.integration"
        )
    else:
        integration_path = _component_path(
            integration_selector,
            base_dir=base_dir,
            path="task_program.integration",
            suffixes=frozenset({".yaml", ".yml"}),
        )
        integration_source = _load_yaml_component(
            integration_path, field_name="task integration"
        )
    if overrides is not None:
        integration_source = _apply_integration_overrides(integration_source, overrides)
    integration_base = base_dir if integration_path is None else integration_path.parent
    integration = _mapping(
        integration_source,
        path="task integration",
        required=frozenset({"program_id", "scene_binding"}),
        optional=frozenset(
            {
                "integration_id",
                "requires",
                "profile",
                "runtime_services",
                "asset_requirements",
            }
        ),
    )
    integration = deepcopy(dict(integration))
    program_id = _identifier(
        integration["program_id"], path="task integration.program_id"
    )
    integration.setdefault("integration_id", f"{program_id}_integration")
    if "asset_requirements" in integration:
        from embodichain.lab.task_program.semantics.asset_requirements import (
            AssetRequirements,
        )

        AssetRequirements.from_dict(integration["asset_requirements"])
    return integration, integration_base


def _resolve_integration(value: object, *, base_dir: Path) -> dict[str, object]:
    """Resolve a selected integration's runtime assets for actual deployment."""
    integration, integration_base = _select_integration(value, base_dir=base_dir)
    if "runtime_services" in integration:
        runtime_services = _owned_mapping(
            integration["runtime_services"], path="integration.runtime_services"
        )
        if "demo_skills" in runtime_services:
            from embodichain.data._references import _resolve_data_reference

            runtime_services["demo_skills"] = _owned_mapping(
                runtime_services["demo_skills"], path="runtime_services.demo_skills"
            )
            for alias, entry in runtime_services["demo_skills"].items():
                if not isinstance(entry, dict) or "asset_manifest" not in entry:
                    raise ValueError(f"Demo Skill {alias!r} requires asset_manifest")
                entry["asset_manifest"] = str(
                    _resolve_data_reference(
                        entry["asset_manifest"], base_dir=integration_base
                    )
                )
        if "registered_semantic_lowerers" in runtime_services:
            for lowerer in runtime_services["registered_semantic_lowerers"]:
                if not isinstance(lowerer, dict):
                    continue
                field = {
                    "demo_skill": "asset_manifest",
                }.get(lowerer.get("kind"))
                if field is not None and field in lowerer:
                    from embodichain.data._references import _resolve_data_reference

                    lowerer[field] = str(
                        _resolve_data_reference(
                            lowerer[field], base_dir=integration_base
                        )
                    )
        if "nominal_motion_sources" in runtime_services:
            sources = _owned_sequence(
                runtime_services["nominal_motion_sources"],
                path="integration.runtime_services.nominal_motion_sources",
            )
            resolved_sources = []
            for index, item in enumerate(sources):
                value = _owned_mapping(
                    item,
                    path=f"integration.runtime_services.nominal_motion_sources[{index}]",
                )
                manifest_key = (
                    "asset_manifest"
                    if value.get("provider_id") == "demo_skill"
                    else "prototype_manifest"
                )
                if manifest_key not in value:
                    raise ValueError(f"nominal source requires {manifest_key}")
                from embodichain.data._references import _resolve_data_reference

                value[manifest_key] = str(
                    _component_path(
                        str(
                            _resolve_data_reference(
                                value[manifest_key],
                                base_dir=integration_base,
                            )
                        ),
                        base_dir=integration_base,
                        path=f"integration.runtime_services.nominal_motion_sources[{index}].{manifest_key}",
                        suffixes=frozenset({".json"}),
                    )
                )
                resolved_sources.append(value)
            runtime_services["nominal_motion_sources"] = resolved_sources
        integration["runtime_services"] = runtime_services
    return integration


def _select_program(
    value: object, *, base_dir: Path
) -> Path | Mapping[str, object] | _ProgramComponentOverrides:
    """Resolve the program selector and retain any owned deployment overrides."""
    field = "task_program.program"
    if isinstance(value, Mapping) and "component" not in value:
        return _inline_component(value, path=field)
    selector = (
        _mapping(
            value,
            path=field,
            required=frozenset({"component"}),
            optional=frozenset({"overrides"}),
        )
        if isinstance(value, Mapping)
        else None
    )
    source = _component_path(
        value if selector is None else selector["component"],
        base_dir=base_dir,
        path=field if selector is None else f"{field}.component",
        suffixes=frozenset({".json", ".yaml", ".yml"}),
    )
    if selector is None or "overrides" not in selector:
        return source

    return _ProgramComponentOverrides(
        source, _owned_mapping(selector["overrides"], path=f"{field}.overrides")
    )


def _resolve_task_program_components(
    value: object,
    *,
    base_dir: Path,
) -> tuple[
    Path | Mapping[str, object] | _ProgramComponentOverrides,
    Mapping[str, object],
    Mapping[str, object],
]:
    """Resolve program, task integration, and execution policy selections."""
    declaration = _mapping(
        value,
        path="task_program",
        required=frozenset({"program", "integration", "execution_policy"}),
        optional=frozenset({"execution", "action_owners", "tcp_symmetry"}),
    )
    execution = declaration.get("execution", "expert")
    if execution not in ("expert", "policy"):
        raise ValueError("task_program.execution must be expert or policy.")
    if "tcp_symmetry" in declaration and declaration["tcp_symmetry"] not in (
        "z_roll_180",
        "none",
    ):
        raise ValueError("task_program.tcp_symmetry must be 'z_roll_180' or 'none'.")
    if "action_owners" in declaration and execution != "policy":
        raise ValueError("task_program.action_owners requires policy execution.")
    program_source = _select_program(declaration["program"], base_dir=base_dir)
    integration = _resolve_integration(declaration["integration"], base_dir=base_dir)
    _, policy = _resolve_execution_policy(
        declaration["execution_policy"], base_dir=base_dir
    )
    return program_source, integration, policy


def _collect_program_semantic_calls(program_source: object) -> frozenset[str]:
    """Best-effort offline scan of semantic call IDs referenced by a program source.

    Used strictly for ergonomic defaults (auto-enabling stateless ``park`` and
    filling omitted default ``skill_options``). Syntax or schema validation is
    left entirely to the strict program loader so authored errors stay intact.
    """
    from embodichain.lab.task_program.language.authoring import NormalizedTaskProgram
    from embodichain.lab.task_program.language.loader import _read_task_program_data

    declaration: object = None
    try:
        if isinstance(program_source, NormalizedTaskProgram):
            declaration = program_source.declaration
        elif isinstance(program_source, _ProgramComponentOverrides):
            declaration = _read_task_program_data(program_source.path)
        elif isinstance(program_source, Path):
            declaration = _read_task_program_data(program_source)
        elif isinstance(program_source, Mapping):
            declaration = program_source
    except Exception:
        return frozenset()
    if not isinstance(declaration, Mapping):
        return frozenset()

    calls: set[str] = set()
    builtin_calls = frozenset({"pick", "place", "hand_over", "move_held_object"})

    def walk(node: object, depth: int) -> None:
        if depth > 48:
            return
        if isinstance(node, list):
            for item in node:
                walk(item, depth + 1)
            return
        if not isinstance(node, Mapping):
            return
        kind = node.get("kind")
        if kind == "invoke":
            call = node.get("call")
            if isinstance(call, Mapping):
                ckind = call.get("kind")
                if isinstance(ckind, str) and ckind in builtin_calls:
                    calls.add(ckind)
                elif ckind == "registered" and isinstance(call.get("call_id"), str):
                    calls.add(call["call_id"])
            return
        if kind == "sequence":
            walk(node.get("items"), depth + 1)
            return
        if kind == "repeat":
            walk(node.get("body"), depth + 1)
            return
        if kind == "segment":
            walk(node.get("steps"), depth + 1)
            return
        if kind == "parallel":
            walk(node.get("branches"), depth + 1)
            return
        if "segment" in node and "steps" in node:
            walk(node.get("steps"), depth + 1)
            return
        if len(node) == 1:
            key, val = next(iter(node.items()))
            if not isinstance(key, str):
                return
            if key == "repeat" and isinstance(val, Mapping):
                walk(val.get("body"), depth + 1)
            elif key == "sequence" and isinstance(val, Mapping):
                walk(val.get("items"), depth + 1)
            elif key == "parallel" and isinstance(val, Mapping):
                walk(val.get("branches"), depth + 1)
            elif key in builtin_calls:
                calls.add(key)
            elif key in REGISTERED_CALL_SHORTHANDS:
                calls.add(REGISTERED_CALL_SHORTHANDS[key])
            elif key == "registered" and isinstance(val, Mapping):
                cid = val.get("call_id")
                if isinstance(cid, str):
                    calls.add(cid)

    walk(declaration.get("program"), 0)
    return frozenset(calls)


def _skill_profile_has_motion_endpoint(skill_profile: Mapping[str, object]) -> bool:
    """Return True when the embodiment exposes at least one motion endpoint."""
    resources = skill_profile.get("resources", ())
    if not isinstance(resources, Sequence) or isinstance(resources, (str, bytes)):
        return False
    for resource in resources:
        if not isinstance(resource, Mapping):
            continue
        endpoints = resource.get("endpoints", ())
        if isinstance(endpoints, Sequence) and not isinstance(endpoints, (str, bytes)):
            for ep in endpoints:
                if isinstance(ep, Mapping) and ep.get("endpoint_id") == "motion":
                    return True
    return False


def _compose_integration_payload(
    *,
    task: Mapping[str, object],
    policy: Mapping[str, object],
    skill_profile: Mapping[str, object],
    scene: Mapping[str, object],
    program_calls: frozenset[str] = frozenset(),
) -> dict[str, object]:
    """Compose the existing strict integration payload from typed owners."""
    program_id = (
        _identifier(task["program_id"], path="task integration.program_id")
        if "program_id" in task
        else None
    )
    requirements = _mapping(
        task.get("requires", {}),
        path="task integration.requires",
        required=frozenset(),
        optional=frozenset({"scene_contract", "embodiment_contract"}),
    )
    required_scene = (
        _identifier(
            requirements["scene_contract"],
            path="task integration.requires.scene_contract",
        )
        if "scene_contract" in requirements
        else None
    )
    required_embodiment = (
        _identifier(
            requirements["embodiment_contract"],
            path="task integration.requires.embodiment_contract",
        )
        if "embodiment_contract" in requirements
        else None
    )
    if required_embodiment == "any":
        required_embodiment = None

    scene_contract = (
        _identifier(scene["contract_id"], path="scene binding.contract_id")
        if "contract_id" in scene
        else None
    )
    if (
        required_scene is not None
        and scene_contract is not None
        and scene_contract != required_scene
    ):
        raise ValueError(
            f"Scene contract {scene_contract!r} does not satisfy required "
            f"contract {required_scene!r}."
        )
    effective_scene_contract = (
        scene_contract
        or required_scene
        or (f"{program_id}_scene" if program_id is not None else "default_scene")
    )
    embodiment_contract = _identifier(
        skill_profile["contract_id"],
        path="embodiment component.skill_profile.contract_id",
    )
    policy_requirements = _mapping(
        policy.get("requires", {}),
        path="execution policy.requires",
        required=frozenset(),
        optional=frozenset({"embodiment_contract"}),
    )
    policy_embodiment_contract = (
        _identifier(
            policy_requirements["embodiment_contract"],
            path="execution policy.requires.embodiment_contract",
        )
        if "embodiment_contract" in policy_requirements
        else None
    )
    if policy_embodiment_contract == "any":
        policy_embodiment_contract = None

    if required_embodiment is not None and embodiment_contract != required_embodiment:
        raise ValueError(
            f"Embodiment contract {embodiment_contract!r} does not satisfy "
            f"required contract {required_embodiment!r}."
        )
    if policy_embodiment_contract is not None:
        if (
            required_embodiment is not None
            and policy_embodiment_contract != required_embodiment
        ):
            raise ValueError(
                "Execution policy requires embodiment contract "
                f"{policy_embodiment_contract!r}, not {required_embodiment!r}."
            )
        if embodiment_contract != policy_embodiment_contract:
            raise ValueError(
                f"Embodiment contract {embodiment_contract!r} does not satisfy "
                f"execution policy contract {policy_embodiment_contract!r}."
            )

    runtime_services = _merge_runtime_services(
        skill_profile.get("runtime_services", {}),
        task.get("runtime_services", {}),
    )
    if "simulation.park" in program_calls and _skill_profile_has_motion_endpoint(
        skill_profile
    ):
        existing_lowerers = runtime_services.get("registered_semantic_lowerers")
        has_park = isinstance(existing_lowerers, Sequence) and any(
            isinstance(item, Mapping) and item.get("kind") == "park"
            for item in existing_lowerers
        )
        if not has_park:
            updated_lowerers = (
                list(existing_lowerers)
                if isinstance(existing_lowerers, Sequence)
                else []
            )
            updated_lowerers.append({"kind": "park"})
            runtime_services["registered_semantic_lowerers"] = updated_lowerers
    profile = _mapping(
        _normalize_skill_options_key(
            task.get("profile", {}), path="task integration.profile"
        ),
        path="task integration.profile",
        required=frozenset(),
        optional=frozenset(
            {
                "defaults",
                "skill_options",
                "effect_monitors",
                "skill_presets",
                "grounding_providers",
            }
        ),
    )

    declared_lowerer_calls: dict[str, str] = {}
    for item in runtime_services.get("registered_semantic_lowerers", ()):
        if isinstance(item, Mapping):
            lkind = item.get("kind")
            if isinstance(lkind, str) and lkind in _LOWERER_KIND_TO_CALL_AND_SKILL:
                cid, skind = _LOWERER_KIND_TO_CALL_AND_SKILL[lkind]
                declared_lowerer_calls[cid] = skind

    if "skill_options" in profile:
        raw_skill_options = _owned_mapping(
            profile["skill_options"], path="task integration.profile.skill_options"
        )
        skill_options = _normalize_call_keyed_mapping(
            raw_skill_options, path="task integration.profile.skill_options"
        )
        for call_key, entry in list(skill_options.items()):
            if (
                isinstance(entry, Mapping)
                and "kind" not in entry
                and call_key in _CALL_TO_SKILL_KIND
            ):
                skill_options[call_key] = {
                    "kind": _CALL_TO_SKILL_KIND[call_key],
                    **entry,
                }
        # Incrementally fill default skill_options for calls referenced by the
        # program (built-in or declared registered lowerers) so authors only
        # need to write entries with non-default tuning parameters.
        for call_id in sorted(program_calls):
            if call_id in skill_options:
                continue
            if call_id in ("pick", "place", "hand_over", "move_held_object"):
                skill_options[call_id] = {"kind": _CALL_TO_SKILL_KIND[call_id]}
            elif call_id in declared_lowerer_calls:
                skill_options[call_id] = {"kind": declared_lowerer_calls[call_id]}
        for cid, skind in declared_lowerer_calls.items():
            if cid not in skill_options:
                skill_options[cid] = {"kind": skind}
    else:
        skill_options = _infer_default_skill_options(runtime_services)

    if "defaults" in profile:
        raw_defaults = _owned_mapping(
            profile["defaults"], path="task integration.profile.defaults"
        )
        defaults = _normalize_profile_defaults(
            raw_defaults, path="task integration.profile.defaults"
        )
    else:
        defaults = _infer_profile_defaults(
            skill_profile=skill_profile,
            skill_options=skill_options,
        )

    if "effect_monitors" in profile:
        raw_monitors = _owned_mapping(
            profile["effect_monitors"], path="task integration.profile.effect_monitors"
        )
        effect_monitors = _normalize_call_keyed_mapping(
            raw_monitors, path="task integration.profile.effect_monitors"
        )
        for call_key, entry in list(effect_monitors.items()):
            if (
                isinstance(entry, Mapping)
                and "monitor_id" not in entry
                and "revision" not in entry
                and set(entry).issubset({"params"})
            ):
                effect_monitors[call_key] = {
                    **_DEFAULT_EFFECT_MONITOR,
                    **entry,
                }
    else:
        effect_monitors = _infer_effect_monitors(
            effect_assurance=policy["effect_assurance"],
            skill_options=skill_options,
            runtime_services=runtime_services,
        )

    preset = {
        "preset_id": deepcopy(policy["preset_id"]),
        "skill_options": deepcopy(skill_options),
        "motion": deepcopy(policy["motion"]),
        "tracking": deepcopy(policy["tracking"]),
        "recovery": deepcopy(policy["recovery"]),
        "workflow_recovery": deepcopy(policy["workflow_recovery"]),
        "runner": deepcopy(policy["runner"]),
        "effect_assurance": deepcopy(policy["effect_assurance"]),
        "effect_monitors": deepcopy(effect_monitors),
    }
    if "planner" in policy:
        preset["required_planner"] = deepcopy(policy["planner"]["type"])
    elif "required_planner" in policy:
        preset["required_planner"] = deepcopy(policy["required_planner"])

    scene_payload = {
        key: deepcopy(value) for key, value in scene.items() if key != "contract_id"
    }
    scene_payload.setdefault("registry_id", effective_scene_contract)
    for rigid_obj in scene_payload.get("rigid_objects", ()):
        if isinstance(rigid_obj, dict) and rigid_obj.get("graspable") is True:
            entity_id = rigid_obj.get("entity_id")
            if isinstance(entity_id, str):
                implicit_id = f"{entity_id}_grasp"
                explicit_affs = rigid_obj.get("affordances")
                if isinstance(explicit_affs, list) and any(
                    isinstance(a, Mapping) and a.get("entity_id") == implicit_id
                    for a in explicit_affs
                ):
                    raise ValueError(
                        f"task integration.scene_binding.rigid_objects.{entity_id}.graspable "
                        f"conflicts with explicit affordance {implicit_id!r}."
                    )
                affs = list(explicit_affs) if isinstance(explicit_affs, list) else []
                affs.insert(0, {"entity_id": implicit_id, "kind": "antipodal_grasp"})
                rigid_obj.pop("graspable", None)
                rigid_obj["affordances"] = affs
    robot_profile = {
        "profile_id": deepcopy(skill_profile["profile_id"]),
        "resources": deepcopy(skill_profile["resources"]),
        "command_presets": deepcopy(skill_profile["command_presets"]),
        "defaults": deepcopy(defaults),
        "presets": [preset],
        "default_preset": None,
        "skill_presets": deepcopy(profile.get("skill_presets", {})),
        "grounding_providers": deepcopy(profile.get("grounding_providers", {})),
    }
    payload: dict[str, object] = {
        "scene": scene_payload,
        "robot_profile": robot_profile,
    }
    if runtime_services:
        payload["runtime_services"] = runtime_services
    return payload


def _load_configured_task_program_deployment(
    *,
    task_program: object,
    skill_profile: object,
    base_dir: str | Path,
    evaluation: Mapping[str, object] | None = None,
    evaluation_registry: PredicateRegistry | None = None,
) -> _ConfiguredTaskProgramDeployment:
    """Compose Task Program metadata after Gym resolves physical components."""
    selected_base_dir = Path(base_dir).expanduser()
    program_source, task, policy = _resolve_task_program_components(
        task_program,
        base_dir=selected_base_dir,
    )
    from .demo_skill import _prepare_named_demo_skills, _bind_named_demo_sources

    named_demo_sources = _prepare_named_demo_skills(task)
    selected_skill_profile = _mapping(
        skill_profile,
        path="embodiment component.skill_profile",
        required=frozenset(
            {"contract_id", "profile_id", "resources", "command_presets"}
        ),
        optional=frozenset({"runtime_services", "evaluation_links"}),
    )
    scene_binding = _mapping(
        task["scene_binding"],
        path="task integration.scene_binding",
        required=frozenset(),
        optional=frozenset(
            {
                "contract_id",
                "registry_id",
                "rigid_objects",
                "cables",
                "rigidized_articulations",
                "articulations",
                "links",
                "collision_world_mode",
            }
        ),
    )
    program_calls = _collect_program_semantic_calls(program_source)
    payload = _compose_integration_payload(
        task=task,
        policy=policy,
        skill_profile=selected_skill_profile,
        scene=scene_binding,
        program_calls=program_calls,
    )
    if "tcp_symmetry" in task_program:
        generators = payload.get("runtime_services", {}).get(
            "grasp_pose_generators", {}
        )
        for generator in generators.values():
            generator["tcp_symmetry"] = task_program["tcp_symmetry"]
    planner_config = deepcopy(policy.get("planner"))
    integration = _decode_configured_task_program_integration(
        payload,
        planner_config=planner_config,
        evaluation=evaluation,
        evaluation_registry=evaluation_registry,
        evaluation_robot_links=_identifier_mapping(
            selected_skill_profile.get("evaluation_links", {}),
            path="embodiment component.skill_profile.evaluation_links",
        ),
    )
    integration_id = _identifier(
        task["integration_id"],
        path="task integration.integration_id",
    )
    program_id = _identifier(
        task["program_id"],
        path="task integration.program_id",
    )
    selection = TaskProgramIntegrationCfg(
        robot_profile=integration.registration.robot_profile_binding.profile_id,
        scene_registry=integration.registration.scene_binding.registry_id,
        runtime_preset=_identifier(
            policy["preset_id"],
            path="execution policy.preset_id",
        ),
    )
    factory = cast(_ConfiguredTaskProgramAdapterFactory, integration.adapter_factory)
    catalog = integration.registration.catalog
    if isinstance(program_source, _ProgramComponentOverrides):
        program_source = program_source.load(demo_skills=catalog.demo_skill_calls)
    if (
        factory.nominal_motion_sources
        or named_demo_sources
        or isinstance(program_source, Mapping)
    ):
        from .nominal import _ConfiguredTaskProgramNominalSources

        program = _load_deployment_program(
            program_source, selection=selection, catalog=catalog
        )
        if program.program_id != program_id:
            raise ValueError(
                "configured nominal sources require the integration's program_id"
            )
        compiled = catalog.preflight(program)
        if named_demo_sources:
            from dataclasses import replace

            factory = replace(
                factory,
                nominal_motion_sources=_bind_named_demo_sources(
                    compiled, named_demo_sources, factory.nominal_motion_sources
                ),
            )
            from dataclasses import asdict
            import hashlib
            import json

            source_identity = [
                {
                    key: value
                    for key, value in asdict(item).items()
                    if key not in {"asset_manifest", "prototype_manifest"}
                }
                for item in factory.nominal_motion_sources
            ]
            fingerprint = hashlib.sha256(
                json.dumps(
                    {
                        "integration": integration.integration_fingerprint,
                        "nominal_motion_sources": source_identity,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode()
            ).hexdigest()
            factory = replace(factory, integration_fingerprint=fingerprint)
            integration = replace(
                integration,
                adapter_factory=factory,
                integration_fingerprint=fingerprint,
            )
        if factory.nominal_motion_sources:
            _ConfiguredTaskProgramNominalSources(
                compiled, factory.nominal_motion_sources
            )
    normalized_program = None
    program_declaration = None
    if isinstance(program_source, NormalizedTaskProgram):
        normalized_program = program_source
        program_declaration = program_source.declaration
    elif isinstance(program_source, Mapping):
        program_declaration = deepcopy(dict(program_source))
    composed_integration = deepcopy(dict(task))
    composed_integration["requires"] = deepcopy(dict(task.get("requires", {})))
    composed_integration["profile"] = {
        "defaults": deepcopy(payload["robot_profile"]["defaults"]),
        "skill_options": deepcopy(
            payload["robot_profile"]["presets"][0]["skill_options"]
        ),
        "effect_monitors": deepcopy(
            payload["robot_profile"]["presets"][0]["effect_monitors"]
        ),
        **(
            {"skill_presets": deepcopy(payload["robot_profile"]["skill_presets"])}
            if payload["robot_profile"].get("skill_presets")
            else {}
        ),
        **(
            {
                "grounding_providers": deepcopy(
                    payload["robot_profile"]["grounding_providers"]
                )
            }
            if payload["robot_profile"].get("grounding_providers")
            else {}
        ),
    }
    resolved_scene_binding = deepcopy(dict(scene_binding))
    resolved_scene_binding.setdefault("registry_id", payload["scene"]["registry_id"])
    return _ConfiguredTaskProgramDeployment(
        integration_id=integration_id,
        program_id=program_id,
        program_path=program_source if isinstance(program_source, Path) else None,
        program_declaration=program_declaration,
        selection=selection,
        integration=integration,
        scene_binding=resolved_scene_binding,
        planner_config=planner_config,
        _normalized_program=normalized_program,
        _composed_declarations={
            "integration": composed_integration,
            "execution_policy": deepcopy(policy),
            "runtime_services": deepcopy(payload.get("runtime_services", {})),
        },
    )


def _inline_component(value: object, *, path: str) -> dict[str, object]:
    """Own an explicit inline declaration without reading a component file."""
    selection = _mapping(value, path=path, required=frozenset({"inline"}))
    return _owned_mapping(selection["inline"], path=f"{path}.inline")


def _load_deployment_program(
    source: Path | Mapping[str, object] | NormalizedTaskProgram,
    *,
    selection: TaskProgramIntegrationCfg,
    catalog: TaskProgramIntegrationCatalog,
) -> TaskProgramCfg:
    """Use the same strict decoder for authored and calibrated programs."""
    from embodichain.lab.task_program import decode_task_program
    from embodichain.lab.task_program.language.loader import (
        _bind_task_program_integration,
        load_task_program,
    )

    if isinstance(source, NormalizedTaskProgram):
        from embodichain.lab.task_program.language.decoder import (
            _decode_normalized_task_program,
        )

        return _decode_normalized_task_program(
            NormalizedTaskProgram(
                _bind_task_program_integration(source.declaration, selection),
                source.source_map,
            ),
            validation_context=catalog,
        )
    if isinstance(source, Mapping):
        return decode_task_program(
            _bind_task_program_integration(dict(source), selection),
            validation_context=catalog,
        )
    return load_task_program(source, integration=selection, validation_context=catalog)
