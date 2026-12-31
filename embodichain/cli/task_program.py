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

"""Inspect, scaffold, and export schemas for configured Task Program deployments."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from contextlib import redirect_stdout
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from embodichain.lab.gym.utils.composition import ResolvedGymComponents
    from embodichain.lab.task_program.integrations.composition import (
        ConfiguredTaskProgramDeployment,
    )

__all__: list[str] = []


def _has_path(value: object, path: tuple[str, ...]) -> bool:
    """Check an authored field without guessing through scalar overrides."""
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            return False
        value = value[key]
    return True


def _configuration_view(
    payload: Mapping[str, object],
    physical: ResolvedGymComponents,
    deployment: ConfiguredTaskProgramDeployment,
    path: Path,
) -> dict[str, object]:
    """Explain production-composed declarations and their authored owners."""
    from dataclasses import asdict, fields, is_dataclass

    from embodichain.lab.task_program.integrations.catalog import _canonical_value
    from embodichain.lab.task_program.integrations.configured import (
        _RECOVERY_POLICY_KEY_ALIASES,
        _normalize_skill_options_key,
    )
    from embodichain.lab.task_program.semantics.effects import CompositeEffectMonitorCfg
    from embodichain.utils.config_paths import (
        resolve_component_path,
        resolve_config_path,
    )
    from embodichain.utils.utility import load_config

    task_program = physical.config["task_program"]
    declarations = deployment._composed_declarations
    integration = declarations["integration"]
    policy = declarations["execution_policy"]

    def source(
        value: object,
        prefix: tuple[str, ...],
        *,
        category: str | None = None,
    ) -> tuple[Path, tuple[str, ...]]:
        if isinstance(value, Mapping):
            if "component" in value:
                value = value["component"]
            else:
                return path, prefix + (("inline",) if "inline" in value else ())
        if isinstance(value, str):
            resolved = (
                resolve_component_path(value, category=category, base_dir=path.parent)
                if category is not None
                else resolve_config_path(value, base_dir=path.parent)
            )
            return resolved.resolve(), ()
        return path, prefix

    environment = payload.get("environment")
    if isinstance(environment, Mapping) and "component" not in environment:
        variants = environment.get("variants", environment)
        environment = variants[physical.config["physics"]]
    environment_source, _ = source(environment, ())
    embodiment_source, _ = source(
        payload.get("embodiment"), ("robot",), category="embodiments"
    )
    program_source, _ = source(task_program["program"], ("task_program", "program"))
    integration_selector = task_program["integration"]
    policy_selector = task_program["execution_policy"]
    integration_source, integration_prefix = source(
        integration_selector, ("task_program", "integration")
    )
    policy_source, policy_prefix = source(
        policy_selector,
        ("task_program", "execution_policy"),
        category="execution_policies",
    )
    authored_integration = (
        load_config(integration_source)
        if integration_source != path
        else integration_selector.get("inline", integration_selector)
    )
    authored_policy = (
        load_config(policy_source)
        if policy_source != path
        else policy_selector.get("inline", policy_selector)
    )
    integration = dict(integration)
    integration["profile"] = _normalize_skill_options_key(
        integration.get("profile", {}), path="integration.profile"
    )
    parameters: list[dict[str, object]] = []

    def authored_path(
        scope: str, declaration: Mapping[str, object], keys: tuple[str, ...]
    ) -> tuple[str, ...]:
        if (
            scope == "integration"
            and keys[:2] == ("profile", "skill_options")
            and "action_options" in declaration.get("profile", {})
        ):
            return ("profile", "action_options", *keys[2:])
        if scope == "execution_policy" and keys[:1] == ("recovery",):
            for old, new in _RECOVERY_POLICY_KEY_ALIASES.items():
                if keys == ("recovery", new) and old in declaration.get("recovery", {}):
                    return ("recovery", old)
        return keys

    def origin(scope: str, keys: tuple[str, ...]) -> dict[str, object]:
        selector = integration_selector if scope == "integration" else policy_selector
        patch = selector.get("overrides", {}) if isinstance(selector, Mapping) else {}
        patch_keys = authored_path(scope, patch, keys)
        if _has_path(patch, patch_keys):
            return {
                "file": str(path),
                "path": ["task_program", scope, "overrides", *patch_keys],
                "kind": "deployment_override",
            }
        owner, prefix = (
            (integration_source, integration_prefix)
            if scope == "integration"
            else (policy_source, policy_prefix)
        )
        declaration = (
            authored_integration if scope == "integration" else authored_policy
        )
        authored_keys = authored_path(scope, declaration, keys)
        kind = "component" if owner != path else "inline"
        if not _has_path(declaration, authored_keys):
            kind = "derived"
            while authored_keys and not _has_path(declaration, authored_keys):
                authored_keys = authored_keys[:-1]
        return {
            "file": str(owner),
            "path": [*prefix, *authored_keys],
            "kind": kind,
        }

    def collect(scope: str, value: object, keys: tuple[str, ...] = ()) -> None:
        if isinstance(value, Mapping) and value:
            for key, child in value.items():
                collect(scope, child, (*keys, key))
        else:
            parameters.append(
                {
                    "scope": scope,
                    "path": list(keys),
                    "value": _canonical_value(value),
                    "source": origin(scope, keys),
                }
            )

    for key in ("requires", "profile"):
        collect("integration", integration[key], (key,))
    collect("execution_policy", policy)
    monitor_parameters: list[dict[str, object]] = []
    presets = deployment.integration.registration.robot_profile_binding.presets
    for name, ref in presets[0].effect_monitors.items():
        if ref.monitor_id != "builtin.composite_effect" or ref.revision != "1":
            continue
        configured = ref.params
        resolved = asdict(CompositeEffectMonitorCfg(**configured))
        for field, value in resolved.items():
            keys = ("profile", "effect_monitors", name, "params", field)
            monitor_parameters.append(
                {
                    "monitor": name,
                    "parameter": field,
                    "value": value,
                    "source": (
                        origin("integration", keys)
                        if field in configured
                        else {
                            "kind": "sdk_default",
                            "type": "CompositeEffectMonitorCfg",
                            "field": field,
                        }
                    ),
                }
            )

    def unpack(value: object) -> object:
        # Fingerprint serialization intentionally omits inactive extensions;
        # inspection must retain those SDK defaults as well.
        if is_dataclass(value) and not isinstance(value, type):
            return {
                field.name: unpack(getattr(value, field.name))
                for field in fields(value)
            }
        if isinstance(value, Mapping):
            return {key: unpack(child) for key, child in value.items()}
        if isinstance(value, (tuple, list)):
            return [unpack(child) for child in value]
        return value

    service_sources = {}
    if physical.embodiment_skill_profile.get("runtime_services"):
        service_sources["embodiment"] = {
            "file": str(embodiment_source),
            "path": ["skill_profile", "runtime_services"],
        }
    if integration.get("runtime_services"):
        service_sources["integration"] = {
            "file": str(integration_source),
            "path": [*integration_prefix, "runtime_services"],
        }

    return {
        "components": {
            "deployment": str(path),
            "environment": str(environment_source),
            "embodiment": str(embodiment_source),
            "integration": str(integration_source),
            "execution_policy": str(policy_source),
            "program": str(program_source),
        },
        "physics": {
            "value": physical.config.get("physics"),
            "source": {"file": str(environment_source), "path": ["physics"]},
        },
        "parameters": parameters,
        "resources": physical.embodiment_skill_profile["resources"],
        "resource_source": {
            "file": str(embodiment_source),
            "path": ["skill_profile", "resources"],
        },
        "runtime_services": {
            "values": _canonical_value(declarations["runtime_services"]),
            "sources": service_sources,
        },
        "runtime_presets": _canonical_value(unpack(presets)),
        "monitor_parameters": monitor_parameters,
        "scope": (
            "Parameters trace composed integration/policy declarations. Runtime presets "
            "also include SDK option defaults. Built-in composite monitor defaults "
            "are resolved without physical evidence; other monitor defaults require "
            "their provider. No simulator or runtime measurement is constructed."
        ),
    }


def _inspect_deployment(
    path: str | Path,
    *,
    explain: bool = False,
    strict_contracts: bool = False,
    check_readiness: bool = False,
    selected_backend: str | None = None,
) -> dict[str, object]:
    """Decode, compose, and preflight one configured Task Program deployment.

    Args:
        path: Runnable Gym deployment containing a `task_program` selection.
        explain: Include normalized declarations, resolved values and authored owners.
        strict_contracts: Require an instruction and acceptance contract on each segment.
        check_readiness: Include offline grasp cache checks and preparation commands.
        selected_backend: Select an authored environment variant before composition.

    Returns:
        JSON-compatible program statistics and optional composed values/owners.

    Raises:
        FileNotFoundError: If the deployment or one selected component is absent.
        TypeError: If a decoded configuration value has the wrong shape.
        ValueError: If component, contract, scene, or program validation fails.
    """
    from embodichain.utils.config_paths import resolve_config_path

    deployment_path = resolve_config_path(path).resolve()
    if not deployment_path.is_file():
        raise FileNotFoundError(
            f"Task Program deployment is not a file: {deployment_path}."
        )
    from embodichain.lab.gym.utils._component_composition import (
        _resolve_environment_component,
        _resolve_gym_components,
        _validate_scene_binding_targets,
        _validate_task_modes,
    )
    from embodichain.lab.task_program.integrations._configured_composition import (
        _load_configured_task_program_deployment,
    )
    from embodichain.utils.utility import load_config

    payload = load_config(deployment_path)
    if not isinstance(payload, Mapping):
        raise TypeError("Runnable Task Program deployment must decode to a mapping.")

    _validate_task_modes(payload)
    # Keep the original selectors for the source paths in the explanation.
    config = payload
    if selected_backend is not None and "environment" in payload:
        config, _ = _resolve_environment_component(
            payload, base_dir=deployment_path.parent, selected_backend=selected_backend
        )
    physical = _resolve_gym_components(
        config,
        base_dir=deployment_path.parent,
    )
    task_program = physical.config.get("task_program")
    if task_program is None:
        raise ValueError("Runnable deployment does not declare task_program.")
    if physical.embodiment_skill_profile is None:
        raise ValueError(
            "Configured Task Program deployment must select an embodiment "
            "component with skill_profile."
        )
    if physical.scene_config is None:
        raise ValueError(
            "Configured Task Program deployment must select or declare a "
            "physical scene."
        )

    deployment = _load_configured_task_program_deployment(
        task_program=task_program,
        skill_profile=physical.embodiment_skill_profile,
        evaluation=physical.evaluation,
        base_dir=deployment_path.parent,
    )
    _validate_scene_binding_targets(
        deployment.scene_binding,
        simulation=physical.scene_config,
        usd_scene_inventory=physical.usd_scene_inventory,
    )

    from embodichain.lab.task_program.integrations.demo_skill import (
        _ConfiguredDemoSkillSource,
    )

    if (
        any(
            isinstance(source, _ConfiguredDemoSkillSource)
            for source in deployment.integration.adapter_factory.nominal_motion_sources
        )
        and physical.config.get("num_envs", 1) != 1
    ):
        raise ValueError("configured Demo Skills require num_envs == 1")
    registration = deployment.integration.registration
    registration.assert_unchanged()
    catalog = registration.catalog
    program = deployment.load_program()
    if program.program_id != deployment.program_id:
        raise ValueError(
            "Task integration expects program_id "
            f"{deployment.program_id!r}, got {program.program_id!r}."
        )
    if (
        isinstance(task_program, Mapping)
        and task_program.get("execution", "expert") == "policy"
    ):
        # Use the production decoder/validator, without mutating Gym's registry.
        from embodichain.lab.gym.utils.gym_utils import config_to_cfg

        config_to_cfg(dict(config), source_path=deployment_path, _register_env=False)
    compiled = catalog.preflight(program, strict_contracts=strict_contracts)
    segments = tuple(compiled.iter_segments())
    calls = tuple(c.call for segment in segments for c in segment.calls)
    semantic_calls = sorted({call.semantic_id for call in calls})

    environment_id = physical.config.get("id")
    if type(environment_id) is not str or not environment_id:
        raise ValueError("Runnable deployment must declare a non-empty string id.")
    summary = {
        "deployment": str(deployment_path),
        "environment_id": environment_id,
        "physics": physical.config.get("physics"),
        "program_id": program.program_id,
        "integration_id": deployment.integration_id,
        "scene_registry": deployment.selection.scene_registry,
        "robot_profile": deployment.selection.robot_profile,
        "runtime_preset": deployment.selection.runtime_preset,
        "execution": task_program.get("execution", "expert"),
        "action_owners": task_program.get("action_owners", {}),
        "segment_count": compiled.segment_count,
        "call_count": len(calls),
        "semantic_calls": semantic_calls,
    }
    if physical.usd_scene_inventory is not None:
        inventory = physical.usd_scene_inventory
        logical = {
            item.get("simulation_uid", item["entity_id"]): item["entity_id"]
            for field in ("rigid_objects", "articulations", "rigidized_articulations")
            for item in deployment.scene_binding.get(field, ())
        }
        summary["usd_scene"] = {
            **inventory,
            "bindings": [
                {
                    "source_prim_path": inventory["resource_source_paths"][key],
                    "simulation_uid": uid,
                    "kind": inventory["resource_types"][key],
                    "entity_id": logical.get(uid),
                }
                for key, uid in inventory["resource_uids"].items()
            ],
        }
    if explain:
        from embodichain.lab.task_program.integrations.catalog import _canonical_value
        from embodichain.lab.task_program.integrations._program_identity import (
            task_program_fingerprint,
        )

        source_map = getattr(program, "__authoring_source_map__", None)
        summary["normalized_program"] = (
            None if source_map is None else source_map.declaration
        )
        summary["program_fingerprint"] = task_program_fingerprint(compiled)
        summary["contracts"] = catalog.semantic_planning_catalog(
            preset_id=deployment.selection.runtime_preset
        )
        summary["targets"] = _canonical_value(program.targets)
        summary["scene_binding"] = _canonical_value(deployment.scene_binding)
        summary["evaluation"] = _canonical_value(physical.evaluation)
        summary["calls"] = [
            dict(
                index=c.call_index,
                segment=s.segment_id,
                semantic_id=c.call.semantic_id,
                source_path=list(c.source_path),
                authored_path=(
                    list(source_map.original_path(c.source_path))
                    if source_map
                    else list(c.source_path)
                ),
                call=c.call.to_metadata(),
                resource_ids={
                    **(
                        dict(
                            catalog.robot_profile.defaults[
                                catalog.call_catalog.discover(c.call).skill_id
                            ].resources
                        )
                        if catalog.call_catalog.discover(c.call).skill_id
                        in catalog.robot_profile.defaults
                        else {}
                    ),
                    **dict(c.call.resources),
                },
            )
            for s in segments
            for c in s.calls
        ]
        summary["segments"] = [
            {
                "id": segment.segment_id,
                "instruction": segment.instruction,
                "calls": [call.call_index for call in segment.calls],
                "parallel_branches": (
                    [
                        [call.call_index for call in branch.calls]
                        for branch in segment.parallel_block.branches
                    ]
                    if segment.parallel_block is not None
                    else []
                ),
                "contract": _canonical_value(segment.contract),
                "validators": _canonical_value(segment.validators),
            }
            for segment in segments
        ]
        summary["nominal_sources"] = _canonical_value(
            deployment.integration.adapter_factory.nominal_motion_sources
        )
        summary["limitations"] = {
            "demo_skill_batch_size": 1,
            "configured_sources_require_sequential": True,
        }
        summary["resolved_configuration"] = _configuration_view(
            payload, physical, deployment, deployment_path
        )
    if check_readiness:
        summary["readiness"] = _check_deployment_readiness(
            deployment_path, payload, physical, deployment, summary
        )
    return summary


def _check_deployment_readiness(
    deployment_path: Path,
    payload: Mapping[str, object],
    physical: object,
    deployment: object,
    summary: Mapping[str, object],
) -> dict[str, object]:
    """Perform offline execution-readiness checks without launching a simulator."""
    from embodichain.lab.sim.atomic_skills._grasp_selection import SAMPLED_GRASP_SKILLS

    declarations = deployment._composed_declarations
    runtime_services = declarations.get("runtime_services", {})
    generators = (
        runtime_services.get("grasp_pose_generators", {})
        if isinstance(runtime_services, Mapping)
        else {}
    )
    presets = deployment.integration.registration.robot_profile_binding.presets
    preset = presets[0] if presets else None
    semantic_calls = list(summary.get("semantic_calls", ()))
    catalog = deployment.integration.registration.catalog.call_catalog

    sampled_calls: list[str] = []
    for call_id in semantic_calls:
        try:
            desc = catalog.descriptors.get(call_id)
        except Exception:
            desc = None
        skill_id = getattr(desc, "skill_id", None)
        if skill_id not in SAMPLED_GRASP_SKILLS:
            continue
        opt = preset.skill_option_templates.get(call_id) if preset is not None else None
        if getattr(opt, "fixed_object_to_eef", None) is not None:
            continue
        sampled_calls.append(call_id)

    requires_grasp_cache = bool(sampled_calls and generators)
    cache_root = Path(
        os.environ.get("EMBODICHAIN_CACHE_DIR")
        or Path.home() / ".cache" / "embodichain"
    )
    validated_dir = cache_root / "grasp_annotator_cache" / "validated"
    cached_count = (
        len(list(validated_dir.glob("*.pt"))) if validated_dir.is_dir() else 0
    )

    env_sel = payload.get("environment")
    multi_backend = isinstance(env_sel, Mapping) and "component" not in env_sel
    physics = str(summary.get("physics", "default"))
    physics_flag = f" --physics {physics}" if multi_backend else ""
    prepare_cmd = (
        f"embodichain affordance precompute-grasp-cache --gym-config "
        f"{deployment_path}{physics_flag}"
    )

    actions: list[str] = []
    if requires_grasp_cache:
        actions.append(
            f"Deployment uses sampled grasps for {sampled_calls}. If execution reports "
            f"_MissingLabelKey, run: `{prepare_cmd}` (or pass `--auto-prepare-grasp-cache` to `run-task`)."
        )

    return {
        "requires_sampled_grasp_cache": requires_grasp_cache,
        "sampled_grasp_calls": sampled_calls,
        "grasp_cache_dir": str(validated_dir),
        "grasp_cache_files_found": cached_count,
        "prepare_command": prepare_cmd if requires_grasp_cache else None,
        "recommended_actions": actions,
    }


def _render_program_graph(summary: Mapping[str, object], style: str) -> str:
    """Render a compiled Task Program segment/call graph in ASCII or Mermaid."""
    env_id = str(summary["environment_id"])
    program_id = str(summary["program_id"])
    calls = {c["index"]: c for c in summary.get("calls", ())}
    segments = list(summary.get("segments", ()))

    if style == "mermaid":
        lines = [
            "flowchart TD",
            f'  start(["{env_id} ({program_id})"])',
        ]
        prev_id = "start"
        for s_idx, seg in enumerate(segments):
            seg_node = f"seg_{s_idx}"
            seg_name = str(seg["id"]).split(":")[-1]
            branches = seg.get("parallel_branches") or []
            lanes = branches if branches else [seg.get("calls", ())]
            call_labels: list[str] = []
            for lane in lanes:
                parts = []
                for c_idx in lane:
                    c = calls.get(c_idx, {})
                    sem = c.get("semantic_id", "?")
                    res = c.get("resource_ids") or {}
                    res_str = (
                        f" [{', '.join(f'{k}={v}' for k, v in res.items())}]"
                        if res
                        else ""
                    )
                    parts.append(f"{c_idx}: {sem}{res_str}")
                call_labels.append(" -> ".join(parts))
            body = " | ".join(call_labels)
            vals = len(seg.get("validators") or ())
            val_suffix = f" ({vals} validators)" if vals else ""
            label = f"{seg_name}: {body}{val_suffix}".replace('"', "'")
            lines.append(f'  {seg_node}["{label}"]')
            lines.append(f"  {prev_id} --> {seg_node}")
            prev_id = seg_node
        lines.append('  done(["Done"])')
        lines.append(f"  {prev_id} --> done")
        return "\n".join(lines)

    # Default: crisp ASCII tree
    lines = [
        f"Program Graph: {env_id} (program_id={program_id}, physics={summary['physics']})"
    ]
    for s_idx, seg in enumerate(segments):
        is_last = s_idx == len(segments) - 1
        branch_char = "└──" if is_last else "├──"
        cont_char = "   " if is_last else "│  "
        seg_id = str(seg["id"])
        inst = seg.get("instruction")
        inst_part = f'  "{inst}"' if inst else ""
        lines.append(f"{branch_char} [{s_idx}] {seg_id}{inst_part}")
        branches = seg.get("parallel_branches") or []
        if branches:
            lines.append(f"{cont_char} ├── parallel ({len(branches)} branches):")
            for b_idx, lane in enumerate(branches):
                step_text = " -> ".join(
                    f"#{i} {calls[i]['semantic_id']}({calls[i].get('resource_ids') or {}})"
                    for i in lane
                    if i in calls
                )
                lines.append(f"{cont_char} │   branch {b_idx}: {step_text}")
        else:
            for c_idx in seg.get("calls", ()):
                c = calls.get(c_idx, {})
                res = c.get("resource_ids") or {}
                res_str = (
                    " [" + ", ".join(f"{k}={v}" for k, v in res.items()) + "]"
                    if res
                    else ""
                )
                lines.append(
                    f"{cont_char} ├── call #{c_idx}: {c.get('semantic_id', '?')}{res_str}"
                )
        vals = seg.get("validators") or []
        if vals:
            val_names = [
                v.get("kind", "validator") if isinstance(v, Mapping) else str(v)
                for v in vals
            ]
            lines.append(f"{cont_char} └── validators: {', '.join(val_names)}")
    return "\n".join(lines)


def _add_inspect_arguments(parser: argparse.ArgumentParser) -> None:
    """Add arguments shared with the repository inspector wrapper."""
    parser.add_argument(
        "deployments",
        nargs="+",
        type=Path,
        help="Runnable task.<embodiment>.yaml deployment paths.",
    )
    parser.add_argument(
        "--strict-contracts",
        action="store_true",
        help="Require a structurally complete segment contract on every segment.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit one machine-readable result object.",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Include compiled calls, bindings, parameter sources, and acceptance conditions.",
    )
    parser.add_argument(
        "--graph",
        choices=("ascii", "mermaid"),
        default=None,
        help="Render the compiled Task Program flow graph (ascii or mermaid).",
    )
    parser.add_argument(
        "--check-readiness",
        action="store_true",
        help="Check offline execution readiness (sampled grasp caches and prepare commands).",
    )


def _run_inspections(args: argparse.Namespace) -> int:
    """Print the result of preflighting every requested deployment."""
    summaries: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    need_explain = bool(args.explain or getattr(args, "graph", None))
    check_readiness = bool(getattr(args, "check_readiness", False))
    for path in args.deployments:
        try:
            with redirect_stdout(sys.stderr):
                summary = _inspect_deployment(
                    path,
                    explain=need_explain,
                    strict_contracts=args.strict_contracts,
                    check_readiness=check_readiness,
                )
                if getattr(args, "graph", None):
                    summary["graph"] = _render_program_graph(summary, args.graph)
                summaries.append(summary)
        except Exception as error:
            errors.append(
                {
                    "deployment": str(path.expanduser().resolve()),
                    "error_type": type(error).__name__,
                    "message": str(error),
                }
            )

    if args.json:
        print(
            json.dumps(
                {"deployments": summaries, "errors": errors},
                indent=2,
                sort_keys=True,
            )
        )
    else:
        for summary in summaries:
            print(
                "[PASS] "
                f"{summary['environment_id']}: "
                f"{summary['segment_count']} segments, "
                f"{summary['call_count']} calls "
                f"({', '.join(summary['semantic_calls'])}); physics={summary['physics']}"
            )
            if getattr(args, "graph", None) and "graph" in summary:
                print(summary["graph"])
            if check_readiness and "readiness" in summary:
                readiness = summary["readiness"]
                if readiness["requires_sampled_grasp_cache"]:
                    print(
                        "  [READINESS] Sampled grasps used by "
                        f"{readiness['sampled_grasp_calls']}; "
                        f"local validated cache dir has {readiness['grasp_cache_files_found']} file(s)."
                    )
                    print(f"  [PREPARE]   {readiness['prepare_command']}")
                else:
                    print(
                        "  [READINESS] No sampled grasp cache required (fixed grasps or non-grasp skills)."
                    )
            if args.explain:
                view = summary["resolved_configuration"]
                print(
                    "  Composed declarations and owners; --json also includes typed runtime defaults."
                )
                print(
                    f"  physics: {view['physics']['value']} <- {view['physics']['source']['file']}"
                )
                for name, owner in view["components"].items():
                    print(f"  {name}: {owner}")
                calls = {call["index"]: call for call in summary["calls"]}
                for segment in summary["segments"]:
                    branches = segment["parallel_branches"]
                    lanes = branches or [segment["calls"]]
                    steps = " | ".join(
                        " -> ".join(
                            f"{index} {calls[index]['semantic_id']}" for index in lane
                        )
                        for lane in lanes
                    )
                    mode = " (parallel branches)" if branches else ""
                    print(f"  {segment['id']}{mode}: {steps}")
                    outcomes = (segment["contract"] or {}).get("outcomes", [])
                    if outcomes or segment["validators"]:
                        print(
                            f"    {len(outcomes)} declared outcomes, "
                            f"{len(segment['validators'])} validators"
                        )
                for resource in view["resources"]:
                    for endpoint in resource.get("endpoints", []):
                        print(
                            f"  resource.{resource['resource_id']}.{endpoint['endpoint_id']} "
                            f"-> {endpoint['control_part']} <- {view['resource_source']['file']}"
                        )
                for parameter in view["parameters"]:
                    source = parameter["source"]
                    field = ".".join([parameter["scope"], *parameter["path"]])
                    value = json.dumps(parameter["value"], ensure_ascii=False)
                    authored = ".".join(source["path"])
                    qualifier = " (derived)" if source["kind"] == "derived" else ""
                    print(
                        f"  {field} = {value} <- {source['file']}:{authored}{qualifier}"
                    )
                for parameter in view["monitor_parameters"]:
                    source = parameter["source"]
                    owner = (
                        f"{source['file']}:{'.'.join(source['path'])}"
                        if "file" in source
                        else f"SDK default ({source['type']})"
                    )
                    print(
                        f"  monitor.{parameter['monitor']}.{parameter['parameter']} "
                        f"= {parameter['value']} <- {owner}"
                    )
        for error in errors:
            print(
                "[FAIL] "
                f"{error['deployment']}: "
                f"{error['error_type']}: {error['message']}",
                file=sys.stderr,
            )
    return 1 if errors else 0


def _slugify(value: str) -> str:
    """Convert an arbitrary task name into a lowercase snake_case identifier."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_").lower()
    if not slug or slug[0].isdigit():
        slug = f"task_{slug}" if slug else "my_task"
    return slug


def _pascal_case(slug: str) -> str:
    """Convert a snake_case identifier into PascalCase for a Gym ID."""
    return "".join(part.capitalize() for part in slug.split("_") if part)


def _collect_component_inventory(kind: str = "all") -> dict[str, object]:
    """Gather official Task Program components and calls without starting simulation."""
    from embodichain.lab.task_program.language.authoring import (
        REGISTERED_CALL_SHORTHANDS,
    )
    from embodichain.utils._yaml import safe_load_yaml
    from embodichain.utils.config_paths import (
        list_official_components,
        resolve_component_path,
    )

    inventory: dict[str, object] = {}

    if kind in ("all", "embodiments"):
        embodiments: list[dict[str, object]] = []
        for name in list_official_components("embodiments"):
            path = resolve_component_path(name, category="embodiments")
            data = safe_load_yaml(path.read_text(encoding="utf-8")) or {}
            skill_profile = (
                data.get("skill_profile")
                if isinstance(data.get("skill_profile"), Mapping)
                else None
            )
            resources = [
                item["resource_id"]
                for item in (skill_profile or {}).get("resources", ())
                if isinstance(item, Mapping)
                and isinstance(item.get("resource_id"), str)
            ]
            embodiments.append(
                {
                    "name": name,
                    "embodiment_id": data.get("embodiment_id", name),
                    "has_skill_profile": skill_profile is not None,
                    "embodiment_contract": (
                        skill_profile.get("contract_id") if skill_profile else None
                    ),
                    "resources": resources,
                }
            )
        inventory["embodiments"] = embodiments

    if kind in ("all", "execution_policies"):
        policies: list[dict[str, object]] = []
        for name in list_official_components("execution_policies"):
            path = resolve_component_path(name, category="execution_policies")
            data = safe_load_yaml(path.read_text(encoding="utf-8")) or {}
            requires = data.get("requires")
            contract = (
                requires.get("embodiment_contract")
                if isinstance(requires, Mapping)
                else None
            ) or "any"
            motion = (
                data.get("motion") if isinstance(data.get("motion"), Mapping) else {}
            )
            policies.append(
                {
                    "name": name,
                    "policy_id": data.get("policy_id", name),
                    "preset_id": data.get("preset_id"),
                    "effect_assurance": data.get("effect_assurance"),
                    "strategy": motion.get("strategy", "ik_interp"),
                    "embodiment_contract": contract,
                }
            )
        inventory["execution_policies"] = policies

    if kind in ("all", "expansion_policies"):
        inventory["expansion_policies"] = [
            {"name": name} for name in list_official_components("expansion_policies")
        ]

    if kind in ("all", "calls"):
        inventory["calls"] = {
            "builtin": [
                {"name": "pick", "description": "Pick up a registered object."},
                {
                    "name": "place",
                    "description": "Place a held object at a target, on a support, or inside a container.",
                },
                {
                    "name": "hand_over",
                    "description": "Transfer an object between two robot resources.",
                },
                {
                    "name": "move_held_object",
                    "description": "Transport a held object while retaining verified grasp.",
                },
            ],
            "registered_shorthands": [
                {"shorthand": alias, "call_id": call_id}
                for alias, call_id in sorted(REGISTERED_CALL_SHORTHANDS.items())
            ],
        }
    return inventory


def _run_schema(args: argparse.Namespace) -> int:
    """Export Draft 2020-12 JSON Schema(s) for Task Program config files."""
    from embodichain.lab.task_program.language.json_schema import (
        SCHEMA_KINDS,
        build_task_program_json_schema,
    )

    if args.kind == "all":
        output_dir = Path(args.output or ".").expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for schema_kind in SCHEMA_KINDS:
            target = output_dir / f"{schema_kind}.schema.json"
            payload = build_task_program_json_schema(schema_kind)
            target.write_text(
                json.dumps(payload, indent=2, sort_keys=False) + "\n",
                encoding="utf-8",
            )
            written.append(target)
        for path in written:
            print(f"Wrote {path}")
        return 0

    payload = build_task_program_json_schema(args.kind)
    rendered = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    if args.output is None:
        sys.stdout.write(rendered)
        return 0

    target = Path(args.output).expanduser()
    if target.is_dir() or str(args.output).endswith(("/", os.sep)):
        target.mkdir(parents=True, exist_ok=True)
        target = target / f"{args.kind}.schema.json"
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rendered, encoding="utf-8")
    print(f"Wrote {target.resolve()}")
    return 0


def _run_list_components(args: argparse.Namespace) -> int:
    """Print available official Task Program components and call shorthands."""
    inventory = _collect_component_inventory(args.kind)
    if args.json:
        print(json.dumps(inventory, indent=2, sort_keys=True))
        return 0

    if "embodiments" in inventory:
        print("Embodiments (use directly as `embodiment: <name>`):")
        for item in inventory["embodiments"]:
            if not item["has_skill_profile"]:
                status = "no skill_profile (non-Task-Program)"
            else:
                resources = ", ".join(item["resources"]) or "-"
                status = (
                    f"contract={item['embodiment_contract']} resources=[{resources}]"
                )
            print(f"  {item['name']:<40} {status}")
    if "execution_policies" in inventory:
        print("Execution policies (use directly as `execution_policy: <name>`):")
        for item in inventory["execution_policies"]:
            print(
                f"  {item['name']:<44} "
                f"assurance={item['effect_assurance']:<9} "
                f"strategy={item['strategy']:<10} "
                f"contract={item['embodiment_contract']}"
            )
    if "expansion_policies" in inventory:
        print("Expansion policies:")
        for item in inventory["expansion_policies"]:
            print(f"  {item['name']}")
    if "calls" in inventory:
        print("Built-in Semantic Calls:")
        for item in inventory["calls"]["builtin"]:
            print(f"  {item['name']:<22} {item['description']}")
        print("Registered Call Shorthands (expand to `registered.call_id`):")
        for item in inventory["calls"]["registered_shorthands"]:
            print(f"  {item['shorthand']:<22} -> {item['call_id']}")
    return 0


def _extract_scene_entities_from_env(
    env_payload: Mapping[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]], str | None]:
    """Extract rigid objects, articulations, and a default dynamic target from env YAML."""
    sim = env_payload.get("simulation")
    scene = sim if isinstance(sim, Mapping) else env_payload
    rigid_objects: list[dict[str, object]] = []
    articulations: list[dict[str, object]] = []
    first_dynamic: str | None = None
    seen_rigid: set[str] = set()

    for field_name, default_dynamics in (
        ("rigid_object", "dynamic"),
        ("background", "static"),
    ):
        entries = scene.get(field_name, ())
        if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
            continue
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            uid = entry.get("uid")
            if not isinstance(uid, str) or not uid or uid in seen_rigid:
                continue
            seen_rigid.add(uid)
            body_type = entry.get("body_type", default_dynamics)
            dynamics = "dynamic" if body_type == "dynamic" else "static"
            binding: dict[str, object] = {"entity_id": uid, "dynamics": dynamics}
            if dynamics == "dynamic":
                binding["affordances"] = [
                    {"entity_id": f"{uid}_grasp", "kind": "antipodal_grasp"}
                ]
                if first_dynamic is None:
                    first_dynamic = uid
            rigid_objects.append(binding)

    art_entries = scene.get("articulation", ())
    if isinstance(art_entries, Sequence) and not isinstance(art_entries, (str, bytes)):
        for entry in art_entries:
            if isinstance(entry, Mapping) and isinstance(entry.get("uid"), str):
                articulations.append({"entity_id": entry["uid"], "dynamics": "dynamic"})
    return rigid_objects, articulations, first_dynamic


def _starter_env_yaml(task_slug: str, physics: str) -> str:
    """Return a clean starter physical environment YAML."""
    physics_block = (
        "physics_config:\n"
        "  physics_dt: 0.01\n"
        "  gravity: [0.0, 0.0, -9.81]\n"
        "  num_substeps: 10\n"
        "  collision_cfg: null\n"
        "  solver_cfg:\n"
        "    solver_type: dexuni\n"
        if physics == "newton"
        else ""
    )
    return (
        f"environment_id: {task_slug}\n"
        f"physics: {physics}\n"
        "max_episodes: 1\n"
        "max_episode_steps: 1200\n"
        "num_envs: 1\n"
        "arena_space: 2.5\n"
        f"{physics_block}\n"
        "simulation:\n"
        "  light:\n"
        "    direct:\n"
        "      - uid: main_light\n"
        "        light_type: sun\n"
        "        color: [0.6, 0.6, 0.6]\n"
        "        intensity: 5.0\n"
        "        direction: [0.0, 0.0, -1.0]\n"
        "  background: []\n"
        "  rigid_object:\n"
        "    - uid: cube\n"
        "      shape:\n"
        "        shape_type: Cube\n"
        "        size: [0.05, 0.05, 0.05]\n"
        "      body_type: dynamic\n"
        "      init_pos: [-0.42, -0.08, 0.025]\n"
        "      attrs:\n"
        "        mass_props:\n"
        "          mass: 0.05\n"
        "  rigid_object_group: []\n"
        "  articulation: []\n\n"
        "env:\n"
        "  sim_steps_per_control: 4\n"
        "  events: {}\n"
    )


def _relpath_posix(target: Path, base: Path) -> str:
    """Return a POSIX relative path from ``base`` to ``target`` when possible."""
    resolved_target = target.resolve()
    resolved_base = base.resolve()
    try:
        return Path(os.path.relpath(resolved_target, resolved_base)).as_posix()
    except ValueError:
        return resolved_target.as_posix()


def _run_init(args: argparse.Namespace) -> int:
    """Scaffold a minimal, preflight-verified Task Program task directory."""
    import yaml

    from embodichain.lab.task_program.language.json_schema import (
        SCHEMA_KINDS,
        build_task_program_json_schema,
    )
    from embodichain.utils._yaml import safe_load_yaml
    from embodichain.utils.config_paths import (
        list_official_components,
        resolve_component_path,
        resolve_config_path,
    )

    output_dir = Path(args.output_dir).expanduser().resolve()
    task_slug = _slugify(args.name or output_dir.name)
    embodiment_path = resolve_component_path(args.embodiment, category="embodiments")
    official_embodiments = set(list_official_components("embodiments"))
    embodiment_ref = (
        args.embodiment
        if args.embodiment in official_embodiments
        else _relpath_posix(embodiment_path, output_dir)
    )
    embodiment_data = safe_load_yaml(embodiment_path.read_text(encoding="utf-8")) or {}
    skill_profile = embodiment_data.get("skill_profile")
    if not isinstance(skill_profile, Mapping):
        raise ValueError(
            f"Embodiment {args.embodiment!r} does not declare a skill_profile "
            "and cannot be used for a Task Program deployment."
        )
    policy_path = resolve_component_path(args.policy, category="execution_policies")
    official_policies = set(list_official_components("execution_policies"))
    policy_ref = (
        args.policy
        if args.policy in official_policies
        else _relpath_posix(policy_path, output_dir)
    )
    policy_data = safe_load_yaml(policy_path.read_text(encoding="utf-8")) or {}
    policy_req = (
        policy_data.get("requires", {}).get("embodiment_contract")
        if isinstance(policy_data.get("requires"), Mapping)
        else None
    )
    emb_contract = skill_profile.get("contract_id")
    if (
        policy_req
        and policy_req != "any"
        and emb_contract
        and policy_req != emb_contract
    ):
        raise ValueError(
            f"Execution policy {args.policy!r} requires contract {policy_req!r}, "
            f"which does not match embodiment {args.embodiment!r} ({emb_contract!r}). "
            "Try an arm-agnostic policy such as 'open_loop' or 'verified_motion_gen'."
        )

    embodiment_stem = _slugify(embodiment_path.stem)
    gym_id = f"{_pascal_case(task_slug)}-{_pascal_case(embodiment_stem)}-v1"
    deployment_file = output_dir / f"task.{embodiment_path.stem}.yaml"
    program_file = output_dir / "task_program" / "program.yaml"
    integration_file = output_dir / "task_program" / "integration.yaml"
    env_file = output_dir / "env.yaml"

    single_file = bool(getattr(args, "single_file", False))
    targets_to_write = (
        [deployment_file]
        if single_file
        else [deployment_file, program_file, integration_file]
    )
    if args.env is None:
        targets_to_write.append(env_file)
    if args.with_schema:
        schema_dir = output_dir / "schemas"
        targets_to_write.extend(
            schema_dir / f"{schema_kind}.schema.json" for schema_kind in SCHEMA_KINDS
        )
    if not args.force:
        existing = [p for p in targets_to_write if p.exists()]
        if existing:
            raise FileExistsError(
                f"Refusing to overwrite existing file(s): {[str(p) for p in existing]}. "
                "Pass --force to overwrite."
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    if not single_file:
        (output_dir / "task_program").mkdir(parents=True, exist_ok=True)

    if args.env is not None:
        resolved_env = resolve_config_path(args.env).resolve()
        if not resolved_env.is_file():
            raise FileNotFoundError(f"Environment file not found: {resolved_env}")
        env_payload = safe_load_yaml(resolved_env.read_text(encoding="utf-8")) or {}
        env_ref = Path(os.path.relpath(resolved_env, output_dir)).as_posix()
    else:
        env_text = _starter_env_yaml(task_slug, args.physics)
        env_file.write_text(env_text, encoding="utf-8")
        env_payload = safe_load_yaml(env_text) or {}
        env_ref = "env.yaml"

    rigid_objects, articulations, primary_obj = _extract_scene_entities_from_env(
        env_payload
    )
    if primary_obj is None:
        if rigid_objects:
            primary_obj = str(rigid_objects[0]["entity_id"])
            rigid_objects[0]["affordances"] = [
                {"entity_id": f"{primary_obj}_grasp", "kind": "antipodal_grasp"}
            ]
        else:
            raise ValueError(
                "Selected environment declares no rigid_object or background entities "
                "to bind into a starter Task Program."
            )

    schema_headers: dict[str, str] = {}
    if args.with_schema:
        schema_dir = output_dir / "schemas"
        schema_dir.mkdir(parents=True, exist_ok=True)
        for schema_kind in SCHEMA_KINDS:
            (schema_dir / f"{schema_kind}.schema.json").write_text(
                json.dumps(build_task_program_json_schema(schema_kind), indent=2)
                + "\n",
                encoding="utf-8",
            )
        schema_headers["deployment"] = (
            "# yaml-language-server: $schema=./schemas/deployment.schema.json\n"
        )
        schema_headers["program"] = (
            "# yaml-language-server: $schema=../schemas/program.schema.json\n"
        )
        schema_headers["integration"] = (
            "# yaml-language-server: $schema=../schemas/integration.schema.json\n"
        )

    resources = [
        item["resource_id"]
        for item in skill_profile.get("resources", ())
        if isinstance(item, Mapping) and isinstance(item.get("resource_id"), str)
    ]
    needs_explicit_arm = "primary_manipulator" not in resources and len(resources) > 1

    scene_binding: dict[str, object] = {"rigid_objects": rigid_objects}
    if articulations:
        scene_binding["articulations"] = articulations
    integration_doc: dict[str, object] = {
        "program_id": task_slug,
        "scene_binding": scene_binding,
    }
    if needs_explicit_arm:
        integration_doc["profile"] = {
            "defaults": {
                "pick_up": {"primary": resources[0]},
                "place": {"primary": resources[0]},
            }
        }

    program_doc: dict[str, object] = {
        "program_id": task_slug,
        "instruction": f"Pick up {primary_obj} and place it at drop_pose.",
        "targets": {
            "drop_pose": {"position": [-0.42, 0.08, 0.05]},
            "rest_pose": {"position": [-0.42, 0.08, 0.025]},
        },
        "program": [
            {
                "segment": f"pick_{primary_obj}",
                "instruction": f"Grasp and lift {primary_obj}.",
                "steps": {"pick": {"object": primary_obj}},
            },
            {
                "segment": f"place_{primary_obj}",
                "instruction": f"Place {primary_obj} at drop_pose and verify settling.",
                "steps": {"place": {"object": primary_obj, "at": "drop_pose"}},
                "post": [{"wait_stable": {"entity": primary_obj}}],
                "validators": [
                    {
                        "object_near_target": {
                            "object": primary_obj,
                            "target": "rest_pose",
                            "position_tolerance": 0.03,
                        }
                    }
                ],
            },
        ],
    }

    if single_file:
        deployment_doc: dict[str, object] = {
            "id": gym_id,
            "environment": {"component": env_ref},
            "embodiment": embodiment_ref,
            "task_program": {
                "program": {"inline": program_doc},
                "integration": {"inline": integration_doc},
                "execution_policy": policy_ref,
            },
        }
    else:
        deployment_doc = {
            "id": gym_id,
            "environment": {"component": env_ref},
            "embodiment": embodiment_ref,
            "task_program": {
                "program": "task_program/program.yaml",
                "integration": "task_program/integration.yaml",
                "execution_policy": policy_ref,
            },
        }

    from embodichain.lab.task_program.language.migrate import dump_concise_yaml

    def _dump(doc: Mapping[str, object], header: str = "") -> str:
        return header + dump_concise_yaml(dict(doc))

    if not single_file:
        program_file.write_text(
            _dump(program_doc, schema_headers.get("program", "")), encoding="utf-8"
        )
        integration_file.write_text(
            _dump(integration_doc, schema_headers.get("integration", "")),
            encoding="utf-8",
        )
    deployment_file.write_text(
        _dump(deployment_doc, schema_headers.get("deployment", "")), encoding="utf-8"
    )

    with redirect_stdout(sys.stderr):
        summary = _inspect_deployment(deployment_file)

    mode_label = "single-file " if single_file else ""
    print(f"Created {mode_label}Task Program deployment: {deployment_file}")
    print(f"  environment_id : {summary['environment_id']}")
    print(f"  physics        : {summary['physics']}")
    print(
        f"  segments/calls : {summary['segment_count']} segments, {summary['call_count']} calls"
    )
    print("  preflight      : PASS")
    if single_file:
        print(
            f"Next step: embodichain task-program split {deployment_file}  (when ready for multi-robot reuse)"
        )
    else:
        print(
            f"Next step: embodichain task-program inspect {deployment_file} --explain"
        )
    return 0


def _capture_parity_fingerprint(deployment_path: Path) -> dict[str, object]:
    """Capture canonical deployment fingerprints for lossless refactor verification."""
    from embodichain.lab.gym.utils._component_composition import _resolve_gym_components
    from embodichain.lab.task_program.integrations._configured_composition import (
        _load_configured_task_program_deployment,
    )
    from embodichain.utils.utility import load_config

    summary = _inspect_deployment(deployment_path, explain=True)
    payload = load_config(deployment_path)
    physical = _resolve_gym_components(payload, base_dir=deployment_path.parent)
    composed = _load_configured_task_program_deployment(
        task_program=physical.config["task_program"],
        skill_profile=physical.embodiment_skill_profile,
        evaluation=physical.evaluation,
        base_dir=deployment_path.parent,
    )
    return {
        "environment_id": summary["environment_id"],
        "physics": summary["physics"],
        "execution": summary["execution"],
        "program_id": summary["program_id"],
        "integration_id": summary["integration_id"],
        "scene_registry": summary["scene_registry"],
        "robot_profile": summary["robot_profile"],
        "runtime_preset": summary["runtime_preset"],
        "segment_count": summary["segment_count"],
        "call_count": summary["call_count"],
        "semantic_calls": summary["semantic_calls"],
        "calls": [
            {
                "index": c["index"],
                "segment": c["segment"],
                "semantic_id": c["semantic_id"],
                "resource_ids": c["resource_ids"],
            }
            for c in summary["calls"]
        ],
        "program_fingerprint": summary["program_fingerprint"],
        "integration_fingerprint": composed.integration.integration_fingerprint,
        "targets": summary["targets"],
        "_components": summary["resolved_configuration"]["components"],
    }


def _parity_matches(before: Mapping[str, object], after: Mapping[str, object]) -> bool:
    for key, val in before.items():
        if key.startswith("_"):
            continue
        if after.get(key) != val:
            return False
    return True


def _run_split(args: argparse.Namespace) -> int:
    """Split an inline single-file Task Program deployment into standard component files."""
    from embodichain.lab.task_program.language.migrate import dump_concise_yaml
    from embodichain.utils._yaml import safe_load_yaml
    from embodichain.utils.config_paths import resolve_config_path

    source_path = resolve_config_path(args.deployment).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Deployment file not found: {source_path}")

    with redirect_stdout(sys.stderr):
        before = _capture_parity_fingerprint(source_path)

    doc = deepcopy(safe_load_yaml(source_path.read_text(encoding="utf-8")))
    tp = doc.get("task_program")
    if not isinstance(tp, dict):
        raise ValueError("Deployment does not declare a task_program mapping.")

    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir is not None
        else source_path.parent
    )
    out_task_path = (
        out_dir / source_path.name if out_dir != source_path.parent else source_path
    )
    tp_dir = out_dir / "task_program"

    extracted: list[tuple[Path, str]] = []
    if isinstance(tp.get("program"), dict) and "inline" in tp["program"]:
        prog_path = tp_dir / "program.yaml"
        extracted.append((prog_path, dump_concise_yaml(tp["program"]["inline"])))
        tp["program"] = "task_program/program.yaml"
    if isinstance(tp.get("integration"), dict) and "inline" in tp["integration"]:
        integ_path = tp_dir / "integration.yaml"
        extracted.append((integ_path, dump_concise_yaml(tp["integration"]["inline"])))
        tp["integration"] = "task_program/integration.yaml"
    if (
        isinstance(tp.get("execution_policy"), dict)
        and "inline" in tp["execution_policy"]
    ):
        pol_path = tp_dir / "execution_policy.yaml"
        extracted.append(
            (pol_path, dump_concise_yaml(tp["execution_policy"]["inline"]))
        )
        tp["execution_policy"] = "task_program/execution_policy.yaml"

    if not extracted:
        print(f"No inline task_program sections to split in {source_path}.")
        return 0

    out_is_separate = out_task_path.resolve() != source_path.resolve()
    if not args.force:
        conflict_targets = [p for p, _ in extracted]
        if out_is_separate:
            conflict_targets.append(out_task_path)
        conflicts = [p for p in conflict_targets if p.exists()]
        if conflicts:
            raise FileExistsError(
                f"Refusing to overwrite existing file(s): {[str(p) for p in conflicts]}. "
                "Pass --force to overwrite."
            )

    if out_dir != source_path.parent:
        from embodichain.utils.config_paths import (
            list_official_components,
            resolve_component_path,
        )

        official_embodiments = set(list_official_components("embodiments"))
        official_policies = set(list_official_components("execution_policies"))

        def _rebase_selector(
            value: object, *, category: str | None = None, official: set[str] = set()
        ) -> object:
            if isinstance(value, str):
                if value in official:
                    return value
                resolved = (
                    resolve_component_path(
                        value, category=category, base_dir=source_path.parent
                    )
                    if category is not None
                    else resolve_config_path(value, base_dir=source_path.parent)
                )
                return _relpath_posix(resolved, out_dir)
            if isinstance(value, dict) and isinstance(value.get("component"), str):
                comp = value["component"]
                if comp not in official:
                    resolved = (
                        resolve_component_path(
                            comp, category=category, base_dir=source_path.parent
                        )
                        if category is not None
                        else resolve_config_path(comp, base_dir=source_path.parent)
                    )
                    value["component"] = _relpath_posix(resolved, out_dir)
            return value

        def _rebase_environment(env_val: object) -> object:
            if isinstance(env_val, str):
                return _rebase_selector(env_val)
            if not isinstance(env_val, dict):
                return env_val
            if isinstance(env_val.get("component"), str):
                _rebase_selector(env_val)
                return env_val
            if isinstance(env_val.get("variants"), dict):
                for variant_key, variant_val in list(env_val["variants"].items()):
                    env_val["variants"][variant_key] = _rebase_selector(variant_val)
            for backend_key, backend_val in list(env_val.items()):
                if backend_key == "variants":
                    continue
                if isinstance(backend_val, str) or (
                    isinstance(backend_val, dict)
                    and isinstance(backend_val.get("component"), str)
                ):
                    env_val[backend_key] = _rebase_selector(backend_val)
            return env_val

        if "environment" in doc:
            doc["environment"] = _rebase_environment(doc["environment"])
        if "evaluation" in doc:
            doc["evaluation"] = _rebase_selector(doc["evaluation"])
        if "embodiment" in doc:
            doc["embodiment"] = _rebase_selector(
                doc["embodiment"],
                category="embodiments",
                official=official_embodiments,
            )
        for tp_key, cat, off in (
            ("program", None, set()),
            ("integration", None, set()),
            ("execution_policy", "execution_policies", official_policies),
        ):
            if tp_key in tp and not (
                isinstance(tp[tp_key], str)
                and tp[tp_key].startswith("task_program/")
                and any(
                    target_path == out_dir / tp[tp_key] for target_path, _ in extracted
                )
            ):
                tp[tp_key] = _rebase_selector(tp[tp_key], category=cat, official=off)

    all_writes: list[tuple[Path, str]] = [
        *extracted,
        (out_task_path, dump_concise_yaml(doc)),
    ]
    prior_bytes: dict[Path, bytes | None] = {
        target_path: (target_path.read_bytes() if target_path.exists() else None)
        for target_path, _ in all_writes
    }
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        tp_dir.mkdir(parents=True, exist_ok=True)
        for target_path, text in all_writes:
            target_path.write_text(text, encoding="utf-8")
        with redirect_stdout(sys.stderr):
            after = _capture_parity_fingerprint(out_task_path)
        if not _parity_matches(before, after):
            raise ValueError("Split changed compiled program or integration identity.")
    except Exception:
        for target_path, old_bytes in prior_bytes.items():
            if old_bytes is None:
                if target_path.exists():
                    target_path.unlink()
            else:
                target_path.write_bytes(old_bytes)
        raise

    print(f"Split {source_path} -> {out_task_path}")
    for target_path, _ in extracted:
        print(f"  wrote {target_path}")
    print("  parity: EXACT MATCH (program_fingerprint & integration_fingerprint)")
    return 0


def _run_migrate(args: argparse.Namespace) -> int:
    """Migrate Task Program deployments to concise P0/P1/P2 syntax with zero drift."""
    from embodichain.lab.task_program.language.migrate import (
        dump_concise_yaml,
        migrate_deployment_dict,
        migrate_integration_dict,
        migrate_program_dict,
    )
    from embodichain.utils._yaml import override_config_files, safe_load_yaml
    from embodichain.utils.config_paths import resolve_config_path

    # Collect deployment paths (accepting files or directories containing task*.yaml)
    deployments: list[Path] = []
    seen_deps: set[Path] = set()
    for raw_target in args.paths:
        target = resolve_config_path(raw_target).resolve()
        candidates = sorted(target.rglob("task*.yaml")) if target.is_dir() else [target]
        for cand in candidates:
            if cand in seen_deps or not cand.is_file():
                continue
            try:
                loaded = safe_load_yaml(cand.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(loaded, Mapping) and "task_program" in loaded:
                seen_deps.add(cand)
                deployments.append(cand)

    if not deployments:
        print("No Task Program deployment files found.", file=sys.stderr)
        return 1

    # Capture baseline parity for every requested deployment
    baselines: dict[Path, dict[str, object]] = {}
    prog_users: dict[Path, list[Path]] = {}
    integ_users: dict[Path, list[Path]] = {}
    for dep in deployments:
        with redirect_stdout(sys.stderr):
            snap = _capture_parity_fingerprint(dep)
        baselines[dep] = snap
        comps = snap["_components"]
        p_path = Path(comps["program"]).resolve()
        i_path = Path(comps["integration"]).resolve()
        if p_path != dep:
            prog_users.setdefault(p_path, []).append(dep)
        if i_path != dep:
            integ_users.setdefault(i_path, []).append(dep)

    # Also discover sibling deployments sharing any migrated program or integration
    # so single-file migrations never drop defaults/fields relied on by siblings.
    sibling_scan_dirs: set[Path] = {dep.parent for dep in deployments}
    for shared_path in (*prog_users.keys(), *integ_users.keys()):
        sibling_scan_dirs.add(shared_path.parent)
        if shared_path.parent.name == "task_program":
            sibling_scan_dirs.add(shared_path.parent.parent)
    for scan_dir in sorted(sibling_scan_dirs):
        if not scan_dir.is_dir():
            continue
        for sib in sorted(scan_dir.glob("task*.yaml")):
            sib_resolved = sib.resolve()
            if sib_resolved in baselines or not sib_resolved.is_file():
                continue
            try:
                loaded = safe_load_yaml(sib_resolved.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not (isinstance(loaded, Mapping) and "task_program" in loaded):
                continue
            try:
                with redirect_stdout(sys.stderr):
                    sib_snap = _capture_parity_fingerprint(sib_resolved)
            except Exception:
                continue
            sib_comps = sib_snap["_components"]
            sib_prog = Path(sib_comps["program"]).resolve()
            sib_integ = Path(sib_comps["integration"]).resolve()
            matched = False
            if sib_prog in prog_users:
                prog_users[sib_prog].append(sib_resolved)
                matched = True
            if sib_integ in integ_users:
                integ_users[sib_integ].append(sib_resolved)
                matched = True
            if matched:
                baselines[sib_resolved] = sib_snap

    write_mode = bool(args.write)
    changed_files: list[dict[str, object]] = []
    reverted_files: list[dict[str, object]] = []
    pending_writes: dict[Path, str] = {}

    def _verify_overrides(
        candidate_overrides: Mapping[Path, str], affected_deps: Sequence[Path]
    ) -> tuple[bool, str]:
        merged = {**pending_writes, **candidate_overrides}
        try:
            with override_config_files(merged):
                for dep in affected_deps:
                    with redirect_stdout(sys.stderr):
                        after = _capture_parity_fingerprint(dep)
                    if not _parity_matches(baselines[dep], after):
                        return False, f"parity mismatch on {dep.name}"
            return True, ""
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def _try_update_file(
        file_path: Path, new_text: str, affected_deps: list[Path]
    ) -> bool:
        orig_text = file_path.read_text(encoding="utf-8")
        if new_text == orig_text:
            return False
        ok, reason = _verify_overrides({file_path: new_text}, affected_deps)
        if not ok:
            reverted_files.append({"file": str(file_path), "reason": reason})
            return False
        pending_writes[file_path] = new_text
        changed_files.append(
            {
                "file": str(file_path),
                "before_lines": len(orig_text.splitlines()),
                "after_lines": len(new_text.splitlines()),
                "delta_lines": len(new_text.splitlines()) - len(orig_text.splitlines()),
            }
        )
        return True

    # 1. Deployments
    for dep in deployments:
        doc = safe_load_yaml(dep.read_text(encoding="utf-8"))
        prog_calls = frozenset(baselines[dep]["semantic_calls"])
        new_doc = migrate_deployment_dict(
            doc, base_dir=dep.parent, program_calls=prog_calls
        )
        _try_update_file(dep, dump_concise_yaml(new_doc), [dep])

    # 2. Programs
    for prog_path, deps in sorted(prog_users.items()):
        doc = safe_load_yaml(prog_path.read_text(encoding="utf-8"))
        new_doc = migrate_program_dict(doc)
        _try_update_file(prog_path, dump_concise_yaml(new_doc), deps)

    # 3. Integrations (with progressive safe profile-subsection omission, all in memory)
    for integ_path, deps in sorted(integ_users.items()):
        orig_text = integ_path.read_text(encoding="utf-8")
        doc = safe_load_yaml(orig_text)
        shared_calls: frozenset[str] = frozenset.intersection(
            *(frozenset(baselines[d]["semantic_calls"]) for d in deps)
        )
        cand = migrate_integration_dict(doc, program_calls=shared_calls)

        # Test basic + P2 migration first
        ok, reason = _verify_overrides({integ_path: dump_concise_yaml(cand)}, deps)
        if not ok:
            # Fall back without program_calls stripping if an override expects explicit keys
            cand = migrate_integration_dict(doc, program_calls=frozenset())
            ok, reason = _verify_overrides({integ_path: dump_concise_yaml(cand)}, deps)
            if not ok:
                reverted_files.append(
                    {"file": str(integ_path), "reason": reason or "parity mismatch"}
                )
                continue

        # Progressive omission of redundant profile subsections when parity holds
        for subkey in ("defaults", "effect_monitors", "skill_options"):
            if isinstance(cand.get("profile"), dict) and subkey in cand["profile"]:
                trial = deepcopy(cand)
                trial["profile"].pop(subkey)
                if not trial["profile"]:
                    trial.pop("profile")
                trial_ok, _ = _verify_overrides(
                    {integ_path: dump_concise_yaml(trial)}, deps
                )
                if trial_ok:
                    cand = trial

        final_text = dump_concise_yaml(cand)
        if final_text != orig_text:
            pending_writes[integ_path] = final_text
            changed_files.append(
                {
                    "file": str(integ_path),
                    "before_lines": len(orig_text.splitlines()),
                    "after_lines": len(final_text.splitlines()),
                    "delta_lines": len(final_text.splitlines())
                    - len(orig_text.splitlines()),
                }
            )

    if write_mode and pending_writes:
        prior_bytes = {
            file_path: file_path.read_bytes() for file_path in pending_writes
        }
        try:
            for file_path, text in pending_writes.items():
                file_path.write_text(text, encoding="utf-8")
        except Exception:
            for file_path, old_bytes in prior_bytes.items():
                file_path.write_bytes(old_bytes)
            raise

    total_delta = sum(int(item["delta_lines"]) for item in changed_files)
    report = {
        "mode": "write" if write_mode else ("check" if args.check else "dry_run"),
        "deployments_checked": len(deployments),
        "files_changed": len(changed_files),
        "total_delta_lines": total_delta,
        "changed": changed_files,
        "reverted": reverted_files,
    }
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        verb = "Migrated" if write_mode else "Would migrate"
        print(
            f"{verb} {len(changed_files)} file(s) across {len(deployments)} deployment(s) "
            f"(net {total_delta:+d} lines; parity verified 100%)."
        )
        for item in changed_files[:20]:
            print(
                f"  {item['file']}: {item['before_lines']} -> {item['after_lines']} "
                f"({item['delta_lines']:+d} lines)"
            )
        if len(changed_files) > 20:
            print(f"  ... and {len(changed_files) - 20} more file(s).")
        if reverted_files:
            print(f"Skipped/reverted {len(reverted_files)} file(s) to preserve parity.")
    if args.check and changed_files:
        return 1
    return 0


def _inspect_cli(argv: Sequence[str] | None = None) -> int:
    """Run the original repository-script command line."""
    parser = argparse.ArgumentParser(
        description="Statically resolve and preflight configured Task Program deployments."
    )
    _add_inspect_arguments(parser)
    return _run_inspections(parser.parse_args(argv))


def main(argv: Sequence[str] | None = None) -> None:
    """Run the Task Program CLI.

    Args:
        argv: Arguments excluding the executable name.
    """
    from embodichain.lab.task_program.language.json_schema import SCHEMA_KINDS

    parser = argparse.ArgumentParser(prog="embodichain task-program")
    commands = parser.add_subparsers(dest="command", required=True)

    inspect_parser = commands.add_parser(
        "inspect", help="Resolve and preflight runnable deployment configurations."
    )
    _add_inspect_arguments(inspect_parser)

    schema_parser = commands.add_parser(
        "schema",
        help="Export Draft 2020-12 JSON Schema(s) for Task Program YAML/JSON configs.",
    )
    schema_parser.add_argument(
        "--kind",
        choices=(*SCHEMA_KINDS, "all"),
        default="program",
        help="Configuration schema to export (default: program).",
    )
    schema_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output file path (single kind) or directory (when --kind all).",
    )

    list_parser = commands.add_parser(
        "list-components",
        help="List official embodiments, execution policies, and call shorthands.",
    )
    list_parser.add_argument(
        "--kind",
        choices=(
            "all",
            "embodiments",
            "execution_policies",
            "expansion_policies",
            "calls",
        ),
        default="all",
        help="Component group to list (default: all).",
    )
    list_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON.",
    )

    init_parser = commands.add_parser(
        "init",
        help="Scaffold a minimal, preflight-verified Task Program task directory.",
    )
    init_parser.add_argument(
        "output_dir",
        type=Path,
        help="Destination directory for the new Task Program task.",
    )
    init_parser.add_argument(
        "--name",
        default=None,
        help="Task name/identifier (defaults to output_dir name).",
    )
    init_parser.add_argument(
        "--env",
        default=None,
        help="Existing physical env.yaml to bind instead of generating a starter env.yaml.",
    )
    init_parser.add_argument(
        "--embodiment",
        default="franka_panda",
        help="Official embodiment component name or YAML path (default: franka_panda).",
    )
    init_parser.add_argument(
        "--policy",
        default="open_loop",
        help="Official execution policy name or YAML path (default: open_loop).",
    )
    init_parser.add_argument(
        "--physics",
        choices=("default", "newton"),
        default="default",
        help="Physics backend for the generated starter env.yaml (default: default).",
    )
    init_parser.add_argument(
        "--single-file",
        action="store_true",
        help="Write a single-file prototype task.<embodiment>.yaml with inline program and integration.",
    )
    init_parser.add_argument(
        "--with-schema",
        action="store_true",
        help="Write local JSON Schemas and add yaml-language-server $schema headers.",
    )
    init_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing scaffold files.",
    )

    split_parser = commands.add_parser(
        "split",
        help="Split an inline single-file Task Program deployment into standard component files.",
    )
    split_parser.add_argument(
        "deployment",
        type=Path,
        help="Runnable deployment YAML containing inline program and/or integration sections.",
    )
    split_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Target directory for split files (defaults to the deployment's directory).",
    )
    split_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing task_program/*.yaml files.",
    )

    migrate_parser = commands.add_parser(
        "migrate",
        help="Losslessly migrate Task Program deployments to concise P0/P1/P2 syntax with parity checks.",
    )
    migrate_parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Deployment YAML file(s) or task directories to migrate.",
    )
    migrate_parser.add_argument(
        "--write",
        action="store_true",
        help="Apply changes in place (with automatic rollback on any parity mismatch).",
    )
    migrate_parser.add_argument(
        "--check",
        action="store_true",
        help="Exit with status 1 if any file can be simplified (dry-run).",
    )
    migrate_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable migration summary JSON.",
    )

    args = parser.parse_args(argv)
    handlers = {
        "inspect": _run_inspections,
        "schema": _run_schema,
        "list-components": _run_list_components,
        "init": _run_init,
        "split": _run_split,
        "migrate": _run_migrate,
    }
    if handlers[args.command](args):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
