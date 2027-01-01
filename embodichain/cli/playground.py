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

"""Unified CLI for discovering, inspecting, preparing, and running policies."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import Any

from prettytable import PrettyTable, TableStyle

from embodichain.cli._visualization import add_viewer_args_to_parser
from embodichain.cli.playground_export import (
    demo_launch,
    playground_launch,
    scene_launch,
)
from embodichain.demo_registry import (
    DemoPresetSpec,
    get_demo_spec,
    list_demo_specs,
    load_demo_manifest,
    validate_demo_preset,
)
from embodichain.policy_registry import (
    VALID_POLICY_FAMILIES,
    PolicySpec,
    check_robot_policy_compatibility,
    get_policy_spec,
    list_policy_specs,
    load_policy_manifest,
)
from embodichain.scene_registry import (
    VALID_SCENE_KINDS,
    SceneSpec,
    get_scene_spec,
    list_scene_specs,
    load_scene_manifest,
)

__all__: list[str] = []

_EXTRA_MODULE_MAP: dict[str, str] = {
    "huggingface-hub": "huggingface_hub",
    "huggingface_hub": "huggingface_hub",
    "onnxruntime": "onnxruntime",
    "policy-deploy": "onnxruntime",
    "torch": "torch",
    "pyyaml": "yaml",
    "yaml": "yaml",
}


def _use_color(color: bool | None) -> bool:
    if color is not None:
        return color
    return "NO_COLOR" not in os.environ and sys.stdout.isatty()


def _terminal_width(width: int | None) -> int:
    return max(80, min(width or shutil.get_terminal_size((120, 24)).columns, 120))


def _check_extra_installed(extra_name: str) -> bool:
    module_name = _EXTRA_MODULE_MAP.get(
        extra_name.lower(), extra_name.replace("-", "_")
    )
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _probe_artifact_status(
    spec: PolicySpec, *, cache_dir: Path | None = None
) -> dict[str, Any]:
    """Lazily query the policy provider for local cache readiness."""
    try:
        from embodichain.lab.policy.provider import (
            PlaygroundArtifactProvider,
            default_policy_cache_dir,
            resolve_policy_provider,
        )

        provider = resolve_policy_provider(spec)
        root = default_policy_cache_dir(cache_dir)
        status = (
            provider.playground_artifact_status(spec, cache_dir=root)
            if isinstance(provider, PlaygroundArtifactProvider)
            else provider.artifact_status(spec, cache_dir=root)
        )
        return status.to_dict()
    except Exception as exc:  # pragma: no cover - defensive fallback
        return {
            "ready": False,
            "cache_dir": str(cache_dir) if cache_dir is not None else None,
            "missing": [],
            "paths": {},
            "error": str(exc),
        }


def _collect_filtered_specs(
    args: argparse.Namespace,
) -> tuple[list[PolicySpec], dict[str, Path]]:
    """Collect policies from the registry and optional local manifest files."""
    specs = list(
        list_policy_specs(
            robot_id=args.robot,
            variant=args.variant,
            family=args.family,
            physics_backend=args.physics,
            execution_mode=args.mode,
            session_attachable=True if args.session_ready else None,
            tags=args.tag or None,
        )
    )
    manifests: dict[str, Path] = {}
    existing_ids = {spec.policy_id for spec in specs}
    for manifest_path in args.manifest or ():
        manifest_spec = load_policy_manifest(manifest_path)
        if manifest_spec.policy_id in existing_ids:
            continue
        if args.robot is not None:
            compat = check_robot_policy_compatibility(
                args.robot, manifest_spec, variant=args.variant
            )
            if not compat.compatible:
                continue
        if args.family is not None and manifest_spec.family != args.family:
            continue
        if (
            args.physics is not None
            and args.physics not in manifest_spec.runtime.physics_backends
        ):
            continue
        if (
            args.mode is not None
            and manifest_spec.interface.execution_mode != args.mode
        ):
            continue
        if args.session_ready and not manifest_spec.runtime.supports_session_attach:
            continue
        if args.tag and not set(args.tag).issubset(manifest_spec.tags):
            continue
        manifests[manifest_spec.policy_id] = manifest_path
        specs.append(manifest_spec)
        existing_ids.add(manifest_spec.policy_id)

    specs.sort(
        key=lambda item: (
            item.robot.robot_id.casefold(),
            not item.default_for_robot,
            item.policy_id.casefold(),
        )
    )
    return specs, manifests


def _format_policy_table(
    specs: Sequence[PolicySpec],
    *,
    readiness: Mapping[str, Mapping[str, Any]] | None = None,
    color: bool | None = None,
    width: int | None = None,
) -> str:
    """Format registered policies as a bounded terminal table."""
    use_color = _use_color(color)
    bounded_width = _terminal_width(width)
    include_ready = readiness is not None

    table = PrettyTable()
    table.set_style(TableStyle.SINGLE_BORDER)
    label = "policy" if len(specs) == 1 else "policies"
    table.title = f"EmbodiChain · Policy Catalog · {len(specs)} {label}"

    headers = [
        "Policy ID",
        "Robot",
        "Family",
        "Mode",
        "Physics",
        "Hz",
        "Session",
        "Summary",
    ]
    if include_ready:
        headers.append("Ready")
    table.field_names = headers
    table.align = "l"

    num_cols = len(headers)
    overhead = 3 * num_cols + 1
    available_width = bounded_width - overhead

    if bounded_width < 100:
        mode_w = 5
        physics_w = 7
        hz_w = 4
        session_w = 7
        ready_w = 5 if include_ready else 0
        family_w = 10
        robot_w = 10
        policy_w = 14 if not include_ready else 12
        summary_w = 8
    else:
        policy_w = min(24, max(14, int(available_width * 0.22)))
        robot_w = min(16, max(10, int(available_width * 0.14)))
        family_w = min(15, max(9, int(available_width * 0.13)))
        mode_w = 10 if bounded_width >= 110 else 6
        physics_w = 7
        hz_w = 4
        session_w = 7
        ready_w = 5 if include_ready else 0
        summary_w = 10

    used_fixed = (
        policy_w + robot_w + family_w + mode_w + physics_w + hz_w + session_w + ready_w
    )
    if available_width - used_fixed >= summary_w:
        summary_w = available_width - used_fixed
    else:
        overflow = (used_fixed + summary_w) - available_width
        for name in ("policy", "family", "robot", "mode", "summary"):
            if overflow <= 0:
                break
            if name == "policy":
                cut = min(overflow, max(0, policy_w - 9))
                policy_w -= cut
            elif name == "family":
                cut = min(overflow, max(0, family_w - 6))
                family_w -= cut
            elif name == "robot":
                cut = min(overflow, max(0, robot_w - 7))
                robot_w -= cut
            elif name == "mode":
                cut = min(overflow, max(0, mode_w - 4))
                mode_w -= cut
            else:
                cut = min(overflow, max(0, summary_w - 4))
                summary_w -= cut
            overflow -= cut

    max_width: dict[str, int] = {
        "Policy ID": policy_w,
        "Robot": robot_w,
        "Family": family_w,
        "Mode": mode_w,
        "Physics": physics_w,
        "Hz": hz_w,
        "Session": session_w,
        "Summary": summary_w,
    }
    if include_ready:
        max_width["Ready"] = ready_w
    table.max_width = max_width

    table.header = False
    table.add_row(table.field_names, divider=True)

    for index, spec in enumerate(specs):
        policy_label = (
            f"{spec.policy_id}*" if spec.default_for_robot else spec.policy_id
        )
        robot_label = spec.robot.robot_id
        if spec.robot.default_variant:
            robot_label = f"{robot_label}\n({spec.robot.default_variant})"
        mode_text = spec.interface.execution_mode
        if bounded_width < 100:
            mode_text = "cont" if mode_text == "continuous" else "epis"
        physics_text = ",".join(spec.runtime.physics_backends)
        hz_val = spec.runtime.control_frequency_hz
        hz_text = (
            f"{hz_val:.0f}" if abs(hz_val - round(hz_val)) < 1e-3 else f"{hz_val:.1f}"
        )
        session_text = "yes" if spec.runtime.supports_session_attach else "no"
        row = [
            policy_label,
            robot_label,
            spec.family,
            mode_text,
            physics_text,
            hz_text,
            session_text,
            spec.title,
        ]
        if include_ready and readiness is not None:
            status = readiness.get(spec.policy_id, {})
            ready_text = "yes" if status.get("ready") else "prep"
            row.append(ready_text)
        table.add_row(row)
        if index < len(specs) - 1:
            table.add_divider()

    lines = table.get_string().splitlines()
    if lines:
        lines[0] = f"╭{lines[0][1:-1]}╮"
        lines[-1] = f"╰{lines[-1][1:-1]}╯"
    if use_color:
        expected_cells = num_cols + 2
        for idx, line in enumerate(lines):
            cells = line.split("│")
            if len(cells) == expected_cells:
                color_map = [
                    (1, "1;36"),
                    (2, "1;32"),
                    (3, "1;33"),
                    (7, "1;36"),
                ]
                if include_ready:
                    color_map.append((num_cols, "1;32"))
                for column, code in color_map:
                    if cells[column].strip():
                        cells[column] = f"\033[{code}m{cells[column]}\033[0m"
                lines[idx] = "│".join(cells)
            elif "EmbodiChain ·" in line:
                lines[idx] = f"\033[1;36m{line}\033[0m"
    return "\n".join(lines)


def _format_policy_info(
    spec: PolicySpec,
    *,
    robot_id: str,
    variant: str | None,
    physics_backend: str | None,
    artifact_status: Mapping[str, Any] | None = None,
    manifest: Path | None = None,
) -> str:
    """Format detailed inspection output for one policy."""
    compat = check_robot_policy_compatibility(
        robot_id, spec, variant=variant, physics_backend=physics_backend
    )
    lines: list[str] = [
        f"Policy: {spec.policy_id}"
        + (" (default for robot)" if spec.default_for_robot else ""),
        f"Title: {spec.title}",
        f"Family: {spec.family}  |  Source: {spec.source}  |  Status: {spec.status}",
        f"Description: {spec.description}",
    ]
    if spec.tags:
        lines.append(f"Tags: {', '.join(spec.tags)}")

    lines.append("")
    lines.append("Robot Binding:")
    lines.append(f"  Robot ID: {spec.robot.robot_id}")
    if spec.robot.variants is not None:
        lines.append(
            f"  Variants: {', '.join(spec.robot.variants)} "
            f"(default: {spec.robot.default_variant or '-'})"
        )
    elif spec.robot.default_variant is not None:
        lines.append(f"  Default Variant: {spec.robot.default_variant}")
    if spec.robot.control_parts:
        lines.append(f"  Control Parts: {', '.join(spec.robot.control_parts)}")
    if spec.robot.required_dof is not None:
        lines.append(f"  Required DOF: {spec.robot.required_dof}")
    compat_label = "compatible" if compat.compatible else "INCOMPATIBLE"
    lines.append(
        f"  Compatibility ({robot_id}"
        + (f"/{variant}" if variant else "")
        + f"): {compat_label}"
    )
    for reason in compat.reasons:
        lines.append(f"    [error] {reason}")
    for warn in compat.warnings:
        lines.append(f"    [warning] {warn}")

    lines.append("")
    lines.append("Runtime:")
    lines.append(
        f"  Physics Backends: {', '.join(spec.runtime.physics_backends)} "
        f"(default: {spec.runtime.default_physics_backend})"
    )
    lines.append(
        f"  Timing: physics_dt={spec.runtime.physics_dt}s, "
        f"decimation={spec.runtime.sim_steps_per_control}, "
        f"control={spec.runtime.control_frequency_hz:.2f} Hz"
    )
    lines.append(
        f"  Modes: viewer={spec.runtime.supports_viewer}, "
        f"web={spec.runtime.supports_web}, "
        f"headless={spec.runtime.supports_headless}, "
        f"scene_mode={spec.runtime.scene_mode}"
    )
    if spec.runtime.default_task_id:
        lines.append(f"  Default Task ID: {spec.runtime.default_task_id}")

    lines.append("")
    lines.append("Interface & DexPilot Session:")
    lines.append(
        f"  Kind: {spec.interface.kind}  |  Execution Mode: {spec.interface.execution_mode}"
    )
    lines.append(
        f"  DexPilot Session Attachable: {spec.runtime.supports_session_attach}"
    )
    if spec.interface.roles:
        roles_str = ", ".join(f"{k}={v}" for k, v in spec.interface.roles.items())
        lines.append(f"  Roles: {roles_str}")
    if spec.interface.commands:
        lines.append(f"  Commands: {', '.join(sorted(spec.interface.commands))}")
    if spec.interface.default_command is not None:
        lines.append(f"  Default Command: {list(spec.interface.default_command)}")
    if spec.interface.scenarios:
        lines.append(
            f"  Scenarios: {', '.join(spec.interface.scenarios)} "
            f"(default: {spec.interface.default_scenario or '-'})"
        )
    if spec.interface.default_duration_s is not None:
        lines.append(f"  Default Duration: {spec.interface.default_duration_s}s")
    lines.append(
        f"  Keymap: {spec.interface.keymap_support}  |  "
        f"Dry Run: {spec.interface.supports_dry_run}  |  "
        f"Outcome: {spec.interface.supports_outcome}"
    )

    lines.append("")
    lines.append("Artifacts & Dependencies:")
    lines.append(f"  Requires Prepare: {spec.artifacts.requires_prepare}")
    if spec.artifacts.pretrained_model_id:
        lines.append(f"  Pretrained Model ID: {spec.artifacts.pretrained_model_id}")
    if spec.artifacts.license:
        lines.append(f"  License: {spec.artifacts.license}")
    if spec.artifacts.optional_extras:
        extras_status = [
            f"{name} ({'installed' if _check_extra_installed(name) else 'missing'})"
            for name in spec.artifacts.optional_extras
        ]
        lines.append(f"  Optional Extras: {', '.join(extras_status)}")
    if artifact_status is not None:
        ready_label = "yes" if artifact_status.get("ready") else "no (needs prepare)"
        lines.append(f"  Local Cache Ready: {ready_label}")
        if artifact_status.get("cache_dir"):
            lines.append(f"  Cache Directory: {artifact_status['cache_dir']}")
        missing = artifact_status.get("missing") or []
        if missing:
            lines.append(f"  Missing Artifacts: {', '.join(str(m) for m in missing)}")
        if artifact_status.get("error"):
            lines.append(f"  Cache Check Note: {artifact_status['error']}")

    lines.append("")
    lines.append("Quickstart:")
    launch = playground_launch(spec, manifest=manifest)
    if launch["launches"]:
        default = next(
            (
                item
                for item in launch["launches"]
                if item["scenario"] == spec.interface.default_scenario
            ),
            launch["launches"][0],
        )
        lines.append(f"  {default['run']}")
        if launch["auto_prepare"]:
            lines.append("  Missing artifacts are prepared on first run.")
        for cmd in default["prepare"]:
            lines.append(f"  Preload: {cmd}")
    else:
        hint = spec.provider_config.get("standalone_playground_hint")
        lines.append(
            f"  {hint}"
            if hint
            else f"  Standalone Playground launch is unsupported (scene_mode={spec.runtime.scene_mode})."
        )
    return "\n".join(lines)


def _add_list_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--robot",
        default=None,
        help="Filter policies compatible with this robot catalog ID.",
    )
    parser.add_argument(
        "--variant",
        default=None,
        help="Filter policies compatible with this robot variant (requires --robot).",
    )
    parser.add_argument(
        "--family",
        default=None,
        choices=VALID_POLICY_FAMILIES,
        help="Filter by policy family.",
    )
    parser.add_argument(
        "--physics",
        default=None,
        choices=("default", "newton"),
        help="Filter by supported physics backend.",
    )
    parser.add_argument(
        "--mode",
        default=None,
        choices=("continuous", "episodic"),
        help="Filter by execution mode.",
    )
    parser.add_argument(
        "--tag",
        action="append",
        default=None,
        help="Require one or more policy tags (repeatable).",
    )
    parser.add_argument(
        "--session-ready",
        action="store_true",
        help="Only show policies attachable to DexSim Session / DexPilot.",
    )
    parser.add_argument(
        "--ready",
        action="store_true",
        help="Inspect local artifact cache readiness for each listed policy.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override local policy cache directory when checking --ready.",
    )
    parser.add_argument(
        "--manifest",
        action="append",
        type=Path,
        default=None,
        help="Include one or more local policy manifest YAML files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON instead of a table.",
    )


def _handle_list(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    try:
        specs, manifests = _collect_filtered_specs(args)
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))

    readiness: dict[str, dict[str, Any]] | None = None
    if args.ready:
        readiness = {
            spec.policy_id: _probe_artifact_status(spec, cache_dir=args.cache_dir)
            for spec in specs
        }

    if args.as_json:
        payload: list[dict[str, Any]] = []
        for spec in specs:
            entry = spec.to_dict()
            entry["playground"] = playground_launch(
                spec, manifest=manifests.get(spec.policy_id)
            )
            if readiness is not None:
                entry["artifact_status"] = readiness[spec.policy_id]
            payload.append(entry)
        print(json.dumps(payload, indent=2))
        return

    if not specs:
        print("No matching policies found.")
        return

    print(_format_policy_table(specs, readiness=readiness))
    print(
        "* marks the default policy for its robot. "
        "Run 'embodichain playground info <POLICY_ID>' or "
        "'embodichain playground run <POLICY_ID>'."
    )


def _handle_info(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.policy_id and args.manifest is not None:
        parser.error("Pass either a policy_id or --manifest, not both.")
    if not args.policy_id and args.manifest is None:
        parser.error("Specify a policy_id or --manifest to inspect.")

    try:
        spec = (
            load_policy_manifest(args.manifest)
            if args.manifest is not None
            else get_policy_spec(args.policy_id)
        )
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))

    robot_id = args.robot or spec.robot.robot_id
    compat = check_robot_policy_compatibility(
        robot_id,
        spec,
        variant=args.variant,
        physics_backend=args.physics,
    )
    artifact_status = (
        _probe_artifact_status(spec, cache_dir=args.cache_dir)
        if not args.no_cache_check
        else None
    )

    if args.as_json:
        payload = {
            "policy": spec.to_dict(),
            "playground": playground_launch(spec, manifest=args.manifest),
            "compatibility": compat.to_dict(),
            "optional_extras": {
                name: _check_extra_installed(name)
                for name in spec.artifacts.optional_extras
            },
            "artifact_status": artifact_status,
        }
        print(json.dumps(payload, indent=2))
        return

    print(
        _format_policy_info(
            spec,
            robot_id=robot_id,
            variant=args.variant,
            physics_backend=args.physics,
            artifact_status=artifact_status,
            manifest=args.manifest,
        )
    )


@contextmanager
def _progress_output(as_json: bool) -> Iterator[None]:
    """Keep Python and native simulation progress off the CLI's JSON stream."""
    if not as_json:
        yield
        return
    stdout = sys.stdout
    with redirect_stdout(sys.stderr):
        if stdout is not sys.__stdout__:
            yield
            return
        stdout.flush()
        saved = os.dup(1)
        try:
            os.dup2(2, 1)
            yield
        finally:
            os.dup2(saved, 1)
            os.close(saved)


def _handle_prepare(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if not (args.policy_ids or args.robot or args.manifest or args.all):
        parser.error("Specify at least one policy_id, --robot, --manifest, or --all.")

    specs: list[PolicySpec] = []
    seen: set[str] = set()
    try:
        if args.all:
            for spec in list_policy_specs():
                if spec.policy_id not in seen:
                    specs.append(spec)
                    seen.add(spec.policy_id)
        if args.robot is not None:
            for spec in list_policy_specs(robot_id=args.robot, variant=args.variant):
                if spec.policy_id not in seen:
                    specs.append(spec)
                    seen.add(spec.policy_id)
        for policy_id in args.policy_ids or ():
            spec = get_policy_spec(policy_id)
            if spec.policy_id not in seen:
                specs.append(spec)
                seen.add(spec.policy_id)
        for manifest_path in args.manifest or ():
            spec = load_policy_manifest(manifest_path)
            if spec.policy_id not in seen:
                specs.append(spec)
                seen.add(spec.policy_id)
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))

    if not specs:
        print("No matching policies to prepare.")
        return

    from embodichain.lab.policy.composition import compose_robot_policy
    from embodichain.lab.policy.provider import PlaygroundRunOptions

    results: list[dict[str, Any]] = []
    for spec in specs:
        target_robot = (
            args.robot
            if args.robot is not None and args.robot == spec.robot.robot_id
            else spec.robot.robot_id
        )
        target_variant = (
            args.variant
            if args.robot is not None and args.robot == spec.robot.robot_id
            else None
        )
        composed = compose_robot_policy(
            target_robot,
            spec,
            variant=target_variant,
            cache_dir=args.cache_dir,
        )
        with _progress_output(args.as_json):
            prepared = composed.prepare_playground(
                PlaygroundRunOptions(
                    headless=True,
                    cache_dir=args.cache_dir,
                    revision=args.revision,
                    offline=args.offline,
                )
            )
        results.append(
            {
                "policy_id": spec.policy_id,
                "robot_id": composed.robot_id,
                "artifacts": prepared.to_dict(),
            }
        )

    if args.as_json:
        print(json.dumps(results, indent=2))
        return

    for item in results:
        artifacts = item["artifacts"]
        print(f"Prepared {item['policy_id']} ({item['robot_id']}):")
        print(f"  cache_dir: {artifacts['cache_dir']}")
        for key, path in sorted(artifacts["paths"].items()):
            print(f"  {key}: {path}")


def _parse_json_mapping(
    raw: str | None, *, flag_name: str, parser: argparse.ArgumentParser
) -> dict[str, Any] | None:
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        parser.error(f"{flag_name} must be valid JSON: {error}")
    if not isinstance(parsed, dict):
        parser.error(f"{flag_name} must be a JSON object.")
    return parsed


def _probe_scene_artifact_status(
    spec: SceneSpec, *, data_root: Path | None = None
) -> dict[str, Any]:
    """Lazily query a scene provider for local asset cache readiness."""
    try:
        from embodichain.lab.policy.scene_session import resolve_scene_provider

        provider = resolve_scene_provider(spec)
        status = provider.artifact_status(spec, data_root=data_root)
        return status.to_dict()
    except Exception as exc:  # pragma: no cover - defensive fallback
        return {
            "ready": False,
            "data_root": str(data_root) if data_root is not None else None,
            "missing": [],
            "paths": {},
            "error": str(exc),
        }


def _collect_filtered_scenes(
    args: argparse.Namespace,
) -> tuple[list[SceneSpec], dict[str, Path]]:
    """Collect reusable scenes from the registry and optional local manifests."""
    interactive_filter = True if getattr(args, "interactive", False) else None
    visual_filter = True if getattr(args, "visual_only", False) else None
    specs = list(
        list_scene_specs(
            kind=args.kind,
            physics_backend=args.physics,
            interactive=interactive_filter,
            visual_only=visual_filter,
            tags=args.tag or None,
        )
    )
    manifests: dict[str, Path] = {}
    existing_ids = {spec.scene_id for spec in specs}
    for manifest_path in args.manifest or ():
        manifest_spec = load_scene_manifest(manifest_path)
        if manifest_spec.scene_id in existing_ids:
            continue
        if args.kind is not None and manifest_spec.kind != args.kind:
            continue
        if (
            args.physics is not None
            and args.physics not in manifest_spec.runtime.physics_backends
        ):
            continue
        if interactive_filter is not None and not manifest_spec.is_interactive():
            continue
        if visual_filter is not None and not manifest_spec.runtime.visual_only:
            continue
        if args.tag and not set(args.tag).issubset(manifest_spec.tags):
            continue
        manifests[manifest_spec.scene_id] = manifest_path
        specs.append(manifest_spec)
        existing_ids.add(manifest_spec.scene_id)
    specs.sort(key=lambda item: (item.kind, item.scene_id.casefold()))
    return specs, manifests


def _format_scene_table(
    specs: Sequence[SceneSpec],
    *,
    readiness: Mapping[str, Mapping[str, Any]] | None = None,
    color: bool | None = None,
    width: int | None = None,
) -> str:
    """Format registered reusable scenes as a bounded terminal table."""
    use_color = _use_color(color)
    bounded_width = _terminal_width(width)
    include_ready = readiness is not None

    table = PrettyTable()
    table.set_style(TableStyle.SINGLE_BORDER)
    label = "scene" if len(specs) == 1 else "scenes"
    table.title = f"EmbodiChain · Scene Catalog · {len(specs)} {label}"

    headers = [
        "Scene ID",
        "Kind",
        "Physics",
        "Interactive",
        "Anchors",
        "Summary",
    ]
    if include_ready:
        headers.append("Ready")
    table.field_names = headers
    table.align = "l"

    num_cols = len(headers)
    overhead = 3 * num_cols + 1
    available_width = bounded_width - overhead
    scene_w = min(28, max(16, int(available_width * 0.28)))
    kind_w = 10
    physics_w = 14
    inter_w = 11
    anchors_w = 7
    ready_w = 5 if include_ready else 0
    summary_w = max(
        10,
        available_width
        - (scene_w + kind_w + physics_w + inter_w + anchors_w + ready_w),
    )
    max_width: dict[str, int] = {
        "Scene ID": scene_w,
        "Kind": kind_w,
        "Physics": physics_w,
        "Interactive": inter_w,
        "Anchors": anchors_w,
        "Summary": summary_w,
    }
    if include_ready:
        max_width["Ready"] = ready_w
    table.max_width = max_width
    table.header = False
    table.add_row(table.field_names, divider=True)

    for index, spec in enumerate(specs):
        interactive_label = (
            "visual-only"
            if spec.runtime.visual_only
            else ("yes" if spec.is_interactive() else "static")
        )
        row = [
            spec.scene_id,
            spec.kind,
            ",".join(spec.runtime.physics_backends),
            interactive_label,
            str(len(spec.anchors)),
            spec.title,
        ]
        if include_ready and readiness is not None:
            status = readiness.get(spec.scene_id, {})
            row.append("yes" if status.get("ready") else "prep")
        table.add_row(row)
        if index < len(specs) - 1:
            table.add_divider()

    lines = table.get_string().splitlines()
    if lines:
        lines[0] = f"╭{lines[0][1:-1]}╮"
        lines[-1] = f"╰{lines[-1][1:-1]}╯"
    if use_color:
        expected_cells = num_cols + 2
        for idx, line in enumerate(lines):
            cells = line.split("│")
            if len(cells) == expected_cells:
                for col, code in ((1, "1;36"), (2, "1;33"), (4, "1;32")):
                    if cells[col].strip():
                        cells[col] = f"\033[{code}m{cells[col]}\033[0m"
                lines[idx] = "│".join(cells)
            elif "EmbodiChain ·" in line:
                lines[idx] = f"\033[1;36m{line}\033[0m"
    return "\n".join(lines)


def _format_scene_info(
    spec: SceneSpec,
    *,
    artifact_status: Mapping[str, Any] | None = None,
    manifest: Path | None = None,
) -> str:
    """Format detailed inspection output for one reusable scene."""
    lines: list[str] = [
        f"Scene: {spec.scene_id}",
        f"Title: {spec.title}",
        f"Kind: {spec.kind}  |  Source: {spec.source}  |  Status: {spec.status}",
        f"Fingerprint: {spec.fingerprint()}",
        f"Description: {spec.description}",
    ]
    if spec.tags:
        lines.append(f"Tags: {', '.join(spec.tags)}")

    lines.extend(
        [
            "",
            "Runtime & Coordinates:",
            (
                f"  Frame: {spec.runtime.coordinate_frame} ({spec.runtime.units})  |  "
                f"Visual Only: {spec.runtime.visual_only}  |  "
                f"Ground Plane: {spec.runtime.enable_ground_plane}"
            ),
            (
                f"  Physics Backends: {', '.join(spec.runtime.physics_backends)} "
                f"(default: {spec.runtime.default_physics_backend}, dt={spec.runtime.default_physics_dt}s)"
            ),
            (
                f"  Modes: viewer={spec.runtime.supports_viewer}, "
                f"viser={spec.runtime.supports_viser}, "
                f"web={spec.runtime.supports_web}, "
                f"headless={spec.runtime.supports_headless}"
            ),
            f"  Deterministic Reset: {spec.runtime.deterministic_reset}  |  "
            f"Multi-Env: {spec.supports_multi_env}  |  "
            f"Editable GenSim Export: {spec.supports_editable_gensim}",
        ]
    )

    if spec.params:
        lines.append("")
        lines.append(f"Parameters ({len(spec.params)}):")
        for param in spec.params:
            bounds = ""
            if param.choices:
                bounds = f" choices={list(param.choices)}"
            elif param.min_value is not None or param.max_value is not None:
                bounds = f" range=[{param.min_value}, {param.max_value}]"
            lines.append(
                f"  - {param.name} ({param.value_type}, default={param.default!r}{bounds})"
                + (f" — {param.description}" if param.description else "")
            )

    if spec.regions:
        lines.append("")
        lines.append(f"Semantic Regions ({len(spec.regions)}):")
        for region in spec.regions:
            bmin = ", ".join(f"{v:.2f}" for v in region.bounds_min)
            bmax = ", ".join(f"{v:.2f}" for v in region.bounds_max)
            lines.append(
                f"  - {region.name} [{region.role}] min=({bmin}) max=({bmax})"
                + (f" support={region.support_uid}" if region.support_uid else "")
            )

    if spec.expansion_presets:
        lines.append("")
        lines.append(f"Expansion Presets ({len(spec.expansion_presets)}):")
        for preset in spec.expansion_presets:
            lines.append(
                f"  - {preset.preset_id} (support={preset.support_uid or '-'}, "
                f"movable={len(preset.movable_entity_ids)})"
                + (f" — {preset.description}" if preset.description else "")
            )

    if spec.presentation_packs:
        lines.append("")
        lines.append(f"Presentation Packs ({len(spec.presentation_packs)}):")
        for pack in spec.presentation_packs:
            suffix = " (default)" if pack.default else ""
            lines.append(
                f"  - {pack.pack_id}{suffix}: {pack.title} [lighting={pack.lighting_preset}]"
            )

    lines.append("")
    lines.append(f"Anchors ({len(spec.anchors)}):")
    if spec.anchors:
        for anchor in spec.anchors:
            pos_str = ", ".join(f"{v:.3f}" for v in anchor.pos)
            lines.append(
                f"  - {anchor.name} [{anchor.role}] pos=({pos_str})"
                + (f" — {anchor.description}" if anchor.description else "")
            )
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append(f"Declared Entities ({len(spec.entities)}):")
    for entity in spec.entities:
        parts = [f"kind={entity.kind}"]
        if entity.body_type:
            parts.append(f"body={entity.body_type}")
        parts.append(f"collider={entity.has_collider}")
        if entity.mass_kg is not None:
            parts.append(f"mass={entity.mass_kg}kg")
        if entity.joints:
            joint_list = ", ".join(j.name for j in entity.joints)
            parts.append(f"joints=[{joint_list}]")
        lines.append(f"  - {entity.uid}: {', '.join(parts)}")

    ev = spec.evidence
    lines.extend(
        [
            "",
            "Independent Capability Evidence:",
            (
                f"  rendering={ev.rendering}  |  physical_stepping={ev.physical_stepping}  |  "
                f"robot_interaction={ev.robot_interaction}"
            ),
            f"  task_execution={ev.task_execution}  |  rl_readiness={ev.rl_readiness}",
            "",
            "Artifacts & Provenance:",
            f"  Data Assets: {', '.join(spec.artifacts.data_assets) or '(none)'}",
            f"  Source: {spec.artifacts.source or '(unspecified)'}  |  License: {spec.artifacts.license or 'undeclared'}",
        ]
    )
    if spec.artifacts.attribution:
        lines.append(f"  Attribution: {spec.artifacts.attribution}")
    if artifact_status is not None:
        ready_label = "yes" if artifact_status.get("ready") else "no (needs prepare)"
        lines.append(f"  Local Cache Ready: {ready_label}")
        if artifact_status.get("missing"):
            lines.append(
                f"  Missing Assets: {', '.join(str(m) for m in artifact_status['missing'])}"
            )

    launch = scene_launch(spec, manifest=manifest)
    lines.extend(["", "Quickstart:"])
    if launch["launches"]:
        lines.append(f"  {launch['launches'][0]['run']}")
    lines.append(f"  Validate: {launch['validate']}")
    return "\n".join(lines)


def _format_demo_table(
    specs: Sequence[DemoPresetSpec],
    *,
    color: bool | None = None,
    width: int | None = None,
) -> str:
    """Format registered demo presets as a bounded terminal table."""
    use_color = _use_color(color)
    bounded_width = _terminal_width(width)
    table = PrettyTable()
    table.set_style(TableStyle.SINGLE_BORDER)
    label = "demo" if len(specs) == 1 else "demos"
    table.title = f"EmbodiChain · Playground Demos · {len(specs)} {label}"
    headers = ["Demo ID", "Scene", "Robot", "Policy", "Scenario", "Summary"]
    table.field_names = headers
    table.align = "l"
    num_cols = len(headers)
    overhead = 3 * num_cols + 1
    available_width = bounded_width - overhead
    demo_w = min(24, max(14, int(available_width * 0.22)))
    scene_w = min(20, max(10, int(available_width * 0.18)))
    robot_w = 13
    policy_w = min(22, max(12, int(available_width * 0.20)))
    scenario_w = 10
    summary_w = max(
        8, available_width - (demo_w + scene_w + robot_w + policy_w + scenario_w)
    )
    table.max_width = {
        "Demo ID": demo_w,
        "Scene": scene_w,
        "Robot": robot_w,
        "Policy": policy_w,
        "Scenario": scenario_w,
        "Summary": summary_w,
    }
    table.header = False
    table.add_row(table.field_names, divider=True)
    for index, spec in enumerate(specs):
        table.add_row(
            [
                spec.demo_id,
                spec.scene_id or "-",
                spec.robot_id or "-",
                spec.policy_id or "-",
                spec.scenario or "-",
                spec.title,
            ]
        )
        if index < len(specs) - 1:
            table.add_divider()
    lines = table.get_string().splitlines()
    if lines:
        lines[0] = f"╭{lines[0][1:-1]}╮"
        lines[-1] = f"╰{lines[-1][1:-1]}╯"
    if use_color:
        expected_cells = num_cols + 2
        for idx, line in enumerate(lines):
            cells = line.split("│")
            if len(cells) == expected_cells:
                for col, code in ((1, "1;36"), (2, "1;33"), (3, "1;32")):
                    if cells[col].strip():
                        cells[col] = f"\033[{code}m{cells[col]}\033[0m"
                lines[idx] = "│".join(cells)
            elif "EmbodiChain ·" in line:
                lines[idx] = f"\033[1;36m{line}\033[0m"
    return "\n".join(lines)


def _add_scene_list_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--kind",
        default=None,
        choices=VALID_SCENE_KINDS,
        help="Filter by scene kind.",
    )
    parser.add_argument(
        "--physics",
        default=None,
        choices=("default", "newton"),
        help="Filter by supported physics backend.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Only show scenes with dynamic rigid or articulated physical entities.",
    )
    parser.add_argument(
        "--visual-only",
        action="store_true",
        help="Only show visual-only scenes without colliders.",
    )
    parser.add_argument(
        "--tag",
        action="append",
        default=None,
        help="Require one or more scene tags (repeatable).",
    )
    parser.add_argument(
        "--ready",
        action="store_true",
        help="Inspect local asset cache readiness for each listed scene.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override local EmbodiChain data root when checking --ready.",
    )
    parser.add_argument(
        "--manifest",
        action="append",
        type=Path,
        default=None,
        help="Include one or more local scene manifest YAML files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON instead of a table.",
    )


def _handle_scene_list(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    try:
        specs, manifests = _collect_filtered_scenes(args)
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))

    readiness: dict[str, dict[str, Any]] | None = None
    if args.ready:
        readiness = {
            spec.scene_id: _probe_scene_artifact_status(spec, data_root=args.data_root)
            for spec in specs
        }

    if args.as_json:
        payload: list[dict[str, Any]] = []
        for spec in specs:
            entry = spec.to_dict()
            entry["playground"] = scene_launch(
                spec, manifest=manifests.get(spec.scene_id)
            )
            if readiness is not None:
                entry["artifact_status"] = readiness[spec.scene_id]
            payload.append(entry)
        print(json.dumps(payload, indent=2))
        return

    if not specs:
        print("No matching scenes found.")
        return

    print(_format_scene_table(specs, readiness=readiness))
    print(
        "Run 'embodichain playground scene info <SCENE_ID>' or "
        "'embodichain playground run --scene <SCENE_ID>'."
    )


def _handle_scene_info(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    if args.scene_id and args.manifest is not None:
        parser.error("Pass either a scene_id or --manifest, not both.")
    if not args.scene_id and args.manifest is None:
        parser.error("Specify a scene_id or --manifest to inspect.")

    try:
        spec = (
            load_scene_manifest(args.manifest)
            if args.manifest is not None
            else get_scene_spec(args.scene_id)
        )
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))

    artifact_status = (
        _probe_scene_artifact_status(spec, data_root=args.data_root)
        if not args.no_cache_check
        else None
    )
    if args.as_json:
        payload = {
            "scene": spec.to_dict(),
            "playground": scene_launch(spec, manifest=args.manifest),
            "artifact_status": artifact_status,
        }
        print(json.dumps(payload, indent=2))
        return

    print(
        _format_scene_info(
            spec, artifact_status=artifact_status, manifest=args.manifest
        )
    )


def _handle_scene_prepare(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    if not (args.scene_ids or args.manifest or args.all):
        parser.error("Specify at least one scene_id, --manifest, or --all.")

    specs: list[SceneSpec] = []
    seen: set[str] = set()
    try:
        if args.all:
            for spec in list_scene_specs():
                if spec.scene_id not in seen:
                    specs.append(spec)
                    seen.add(spec.scene_id)
        for scene_id in args.scene_ids or ():
            spec = get_scene_spec(scene_id)
            if spec.scene_id not in seen:
                specs.append(spec)
                seen.add(spec.scene_id)
        for manifest_path in args.manifest or ():
            spec = load_scene_manifest(manifest_path)
            if spec.scene_id not in seen:
                specs.append(spec)
                seen.add(spec.scene_id)
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))

    from embodichain.lab.sim.scene.provider import resolve_scene_provider

    scene_overrides = _parse_json_mapping(
        getattr(args, "scene_params", None),
        flag_name="--scene-params",
        parser=parser,
    )
    presentation_pack = getattr(args, "presentation_pack", None)

    results: list[dict[str, Any]] = []
    for spec in specs:
        provider = resolve_scene_provider(spec)
        with _progress_output(args.as_json):
            try:
                prepared = provider.prepare(
                    spec,
                    data_root=args.data_root,
                    offline=args.offline,
                    include_presentation=presentation_pack is not None,
                    presentation_pack=presentation_pack,
                    params=scene_overrides or None,
                )  # type: ignore[call-arg]
            except TypeError:
                prepared = provider.prepare(
                    spec, data_root=args.data_root, offline=args.offline
                )
        results.append({"scene_id": spec.scene_id, "artifacts": prepared.to_dict()})

    if args.as_json:
        print(json.dumps(results, indent=2))
        return
    for item in results:
        print(f"Prepared scene {item['scene_id']}:")
        print(f"  data_root: {item['artifacts']['data_root']}")
        for key, path in sorted(item["artifacts"]["paths"].items()):
            print(f"  {key}: {path}")


def _handle_scene_validate(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    if args.scene_id and args.manifest is not None:
        parser.error("Pass either a scene_id or --manifest, not both.")
    if not args.scene_id and args.manifest is None:
        parser.error("Specify a scene_id or --manifest to validate.")
    if (
        args.manifest is not None
        and args.report is not None
        and args.manifest.expanduser().resolve() == args.report.expanduser().resolve()
    ):
        parser.error("--report cannot point to the same path as --manifest.")

    try:
        spec = (
            load_scene_manifest(args.manifest)
            if args.manifest is not None
            else get_scene_spec(args.scene_id)
        )
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))

    from embodichain.lab.policy.scene_session import (
        SceneRunOptions,
        validate_scene_spec,
    )

    scene_overrides = _parse_json_mapping(
        getattr(args, "scene_params", None),
        flag_name="--scene-params",
        parser=parser,
    )
    num_envs = getattr(args, "num_envs", 1) or 1
    opts = SceneRunOptions(
        headless=True,
        viewer=False,
        simulate=not spec.runtime.visual_only,
        steps=args.steps,
        seed=args.seed,
        physics_backend=args.physics,
        sim_device=args.sim_device,
        gpu_id=0 if args.gpu_id is None else args.gpu_id,
        renderer=args.renderer,
        presentation_pack=getattr(args, "presentation_pack", None),
        num_envs=num_envs,
        check_reset=not args.no_check_reset,
        screenshot_path=args.screenshot,
        report_path=args.report,
        data_root=args.data_root,
        offline=args.offline,
        auto_prepare=not args.offline,
        scene_overrides=scene_overrides or {},
    )
    try:
        with _progress_output(args.as_json):
            report = validate_scene_spec(
                spec,
                data_root=args.data_root,
                offline=args.offline,
                runtime=args.runtime,
                num_envs=num_envs,
                check_expansion=getattr(args, "check_expansion", None),
                check_gym=bool(getattr(args, "check_gym", False)),
                check_gensim_export=bool(getattr(args, "check_gensim_export", False)),
                options=opts,
            )
    except (ValueError, TypeError, FileNotFoundError) as error:
        parser.error(str(error))

    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        status_label = "PASSED" if report.passed else "FAILED"
        print(f"Scene validation [{status_label}]: {report.scene_id}")
        for check in report.checks:
            print(f"  [{check['status']}] {check['name']}: {check['message']}")
        for warn in report.warnings:
            print(f"  [warning] {warn}")
    if not report.passed:
        raise SystemExit(1)


def _handle_scene_export_gensim(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    if args.scene_id and args.manifest is not None:
        parser.error("Pass either a scene_id or --manifest, not both.")
    if not args.scene_id and args.manifest is None:
        parser.error("Specify a scene_id or --manifest to export.")

    try:
        spec = (
            load_scene_manifest(args.manifest)
            if args.manifest is not None
            else get_scene_spec(args.scene_id)
        )
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))

    scene_overrides = _parse_json_mapping(
        getattr(args, "scene_params", None),
        flag_name="--scene-params",
        parser=parser,
    )
    from embodichain.lab.sim.scene.provider import (
        GenSimEditableSceneProvider,
        SceneBuildOptions,
        resolve_scene_provider,
    )
    from embodichain.lab.sim.scene.providers import _verify_gensim_editor_import

    provider = resolve_scene_provider(spec)
    if not isinstance(provider, GenSimEditableSceneProvider):
        parser.error(f"Scene {spec.scene_id!r} does not support GenSim export.")
    try:
        with _progress_output(args.as_json):
            try:
                artifacts = provider.prepare(
                    spec,
                    data_root=args.data_root,
                    offline=args.offline,
                    include_presentation=False,
                    params=scene_overrides or None,
                )  # type: ignore[call-arg]
            except TypeError:
                artifacts = provider.prepare(
                    spec, data_root=args.data_root, offline=args.offline
                )
            build_opts = SceneBuildOptions(
                physics_backend=args.physics or spec.runtime.default_physics_backend,
                seed=args.seed,
                params=scene_overrides or {},
                include_presentation=False,
                needs_rendering=False,
            )
            exported_dir = provider.export_editable_gensim(
                spec,
                artifacts=artifacts,
                options=build_opts,
                output_dir=args.output,
            )
            editor_ok, editor_err = _verify_gensim_editor_import(exported_dir)
    except (ValueError, TypeError, FileNotFoundError) as error:
        parser.error(str(error))

    payload: dict[str, Any] = {
        "scene_id": spec.scene_id,
        "output_dir": str(exported_dir),
        "scene_config": str(exported_dir / "scene_config.json"),
        "scene_graph": str(exported_dir / "scene_graph.json"),
        "editable": bool(editor_ok),
        "export_mode": "editable" if editor_ok else "portable",
    }
    if not editor_ok and editor_err:
        payload["editor_note"] = editor_err
    if args.as_json:
        print(json.dumps(payload, indent=2))
        return
    if editor_ok:
        print(f"Exported editable GenSim bundle for {spec.scene_id}: {exported_dir}")
    else:
        print(f"Exported portable GenSim bundle for {spec.scene_id}: {exported_dir}")
        if editor_err:
            print(
                "  note: portable GenSimSceneProvider bundle "
                f"(not directly editable by SceneExportImporter: {editor_err})"
            )
    print(f"  scene_config: {payload['scene_config']}")
    print(f"  scene_graph: {payload['scene_graph']}")


def _handle_demo_list(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    try:
        specs = list(
            list_demo_specs(
                scene_id=args.scene,
                robot_id=args.robot,
                policy_id=args.policy,
                tags=args.tag or None,
            )
        )
        manifests: dict[str, Path] = {}
        existing_ids = {spec.demo_id for spec in specs}
        required_tags = {tag.casefold() for tag in (args.tag or ())}
        for manifest_path in args.manifest or ():
            manifest_spec = load_demo_manifest(manifest_path)
            if manifest_spec.demo_id in existing_ids:
                continue
            if args.scene is not None and (
                manifest_spec.scene_id is None
                or manifest_spec.scene_id.casefold() != args.scene.casefold()
            ):
                continue
            if args.robot is not None and (
                manifest_spec.robot_id is None
                or manifest_spec.robot_id.casefold() != args.robot.casefold()
            ):
                continue
            if args.policy is not None and (
                manifest_spec.policy_id is None
                or manifest_spec.policy_id.casefold() != args.policy.casefold()
            ):
                continue
            if required_tags and not required_tags.issubset(
                {t.casefold() for t in manifest_spec.tags}
            ):
                continue
            manifests[manifest_spec.demo_id] = manifest_path
            specs.append(manifest_spec)
            existing_ids.add(manifest_spec.demo_id)
        specs.sort(key=lambda item: item.demo_id.casefold())
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))

    if args.as_json:
        payload = []
        for spec in specs:
            entry = spec.to_dict()
            entry["playground"] = demo_launch(
                spec, manifest=manifests.get(spec.demo_id)
            )
            payload.append(entry)
        print(json.dumps(payload, indent=2))
        return

    if not specs:
        print("No matching demos found.")
        return

    print(_format_demo_table(specs))
    print(
        "Run 'embodichain playground demo info <DEMO_ID>' or "
        "'embodichain playground run --demo <DEMO_ID>'."
    )


def _handle_demo_info(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    if args.demo_id and args.manifest is not None:
        parser.error("Pass either a demo_id or --manifest, not both.")
    if not args.demo_id and args.manifest is None:
        parser.error("Specify a demo_id or --manifest to inspect.")

    try:
        spec = (
            load_demo_manifest(args.manifest)
            if args.manifest is not None
            else get_demo_spec(args.demo_id)
        )
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))

    policy_overrides = _parse_json_mapping(
        args.policy_params, flag_name="--policy-params", parser=parser
    )
    scene_overrides = _parse_json_mapping(
        args.scene_params, flag_name="--scene-params", parser=parser
    )
    validation = validate_demo_preset(
        spec,
        physics_backend=args.physics,
        policy_overrides=policy_overrides,
        scene_overrides=scene_overrides,
    )

    if args.as_json:
        payload = {
            "demo": spec.to_dict(),
            "validation": validation.to_dict(),
            "playground": demo_launch(spec, manifest=args.manifest),
        }
        print(json.dumps(payload, indent=2))
        return

    lines = [
        f"Demo: {spec.demo_id}",
        f"Title: {spec.title}",
        f"Source: {spec.source}  |  Status: {spec.status}",
        f"Description: {spec.description}",
        "",
        "Bound Components:",
        f"  Scene: {spec.scene_id or '-'}",
        f"  Robot: {spec.robot_id or '-'}"
        + (f" ({spec.variant})" if spec.variant else ""),
        f"  Policy: {spec.policy_id or '-'}",
        f"  Scenario: {spec.scenario or '-'}  |  Presentation: {spec.presentation or '-'}",
        f"  Physics Backend: {spec.physics_backend or '-'}  |  Seed: {spec.seed if spec.seed is not None else '-'}",
        "",
        f"Validation: {'valid' if validation.valid else 'INVALID'}",
    ]
    for reason in validation.reasons:
        lines.append(f"  [error] {reason}")
    for warn in validation.warnings:
        lines.append(f"  [warning] {warn}")
    if spec.assumptions:
        lines.append("")
        lines.append("Guarded Assumptions:")
        for item in spec.assumptions:
            lines.append(
                f"  - {item.name} == {item.expected!r}: {item.invalidation_reason}"
            )
    launch = demo_launch(spec, manifest=args.manifest)
    lines.extend(["", "Quickstart:", f"  {launch['run']}", f"  {launch['headless']}"])
    print("\n".join(lines))


def _handle_run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.policy_id and args.policy and args.policy_id != args.policy:
        parser.error(
            f"Conflicting policy selectors: positional {args.policy_id!r} vs --policy {args.policy!r}."
        )
    selected_policy = args.policy or args.policy_id
    selected_scene = getattr(args, "scene", None)
    selected_gensim = getattr(args, "gensim", None)
    selected_demo = getattr(args, "demo", None)

    if sum(x is not None for x in (selected_scene, selected_gensim, selected_demo)) > 1:
        parser.error("Specify only one of --scene, --gensim, or --demo.")
    if selected_demo is not None and (
        selected_policy is not None or args.config is not None or args.run is not None
    ):
        parser.error(
            "--demo cannot be combined with a policy selector, --config, or --run."
        )
    if (selected_scene is not None or selected_gensim is not None) and (
        selected_policy is not None or args.config is not None or args.run is not None
    ):
        parser.error(
            "--scene / --gensim independent launch cannot be combined with --policy, --config, or --run yet."
        )

    is_viser = bool(getattr(args, "viser", False))
    if args.headless and (args.viewer or args.web):
        parser.error("--headless cannot be combined with --viewer or --web.")

    if selected_scene is not None or selected_gensim is not None:
        if selected_gensim is not None and args.manifest is not None:
            parser.error("--gensim cannot be combined with --manifest.")
        if (
            args.manifest is not None
            and getattr(args, "report", None) is not None
            and args.manifest.expanduser().resolve()
            == args.report.expanduser().resolve()
        ):
            parser.error("--report cannot point to the same path as --manifest.")
        if selected_scene is not None and args.manifest is not None:
            try:
                manifest_scene = load_scene_manifest(args.manifest)
            except (ValueError, TypeError, OSError) as error:
                parser.error(str(error))
            if manifest_scene.scene_id.casefold() != selected_scene.casefold():
                parser.error(
                    f"--scene {selected_scene!r} does not match manifest scene_id "
                    f"{manifest_scene.scene_id!r}."
                )
        scene_overrides = _parse_json_mapping(
            getattr(args, "scene_params", None),
            flag_name="--scene-params",
            parser=parser,
        )
        from embodichain.lab.policy.scene_session import (
            SceneRunOptions,
            run_scene_playground,
        )

        scene_opts = SceneRunOptions(
            viewer=not args.headless and not is_viser,
            viser=is_viser,
            web=bool(args.web),
            headless=bool(args.headless) or is_viser,
            simulate=bool(getattr(args, "simulate", False)),
            steps=getattr(args, "steps", None),
            seed=args.seed,
            physics_backend=args.physics,
            sim_device=args.sim_device,
            gpu_id=0 if args.gpu_id is None else args.gpu_id,
            renderer=args.renderer,
            presentation=False if getattr(args, "no_presentation", False) else None,
            presentation_pack=getattr(args, "presentation_pack", None),
            num_envs=args.num_envs if args.num_envs is not None else 1,
            check_reset=bool(getattr(args, "check_reset", False)),
            report_path=getattr(args, "report", None),
            screenshot_path=getattr(args, "screenshot", None),
            output_dir=args.output,
            data_root=getattr(args, "data_root", None),
            offline=args.offline,
            auto_prepare=not args.no_auto_prepare,
            viser_host=getattr(args, "viser_host", "127.0.0.1"),
            viser_port=getattr(args, "viser_port", 8080),
            viser_fps=getattr(args, "viser_fps", None),
            viser_image_fps=getattr(args, "viser_image_fps", None),
            viser_soft_body_fps=getattr(args, "viser_soft_body_fps", None),
            viser_env_ids=getattr(args, "viser_env_ids", None),
            web_port=getattr(args, "web_port", None),
            web_fps=getattr(args, "web_fps", None),
            scene_overrides=scene_overrides or {},
        )
        try:
            with _progress_output(args.as_json):
                scene_result = run_scene_playground(
                    None if args.manifest is not None else selected_scene,
                    manifest=args.manifest,
                    gensim=selected_gensim,
                    options=scene_opts,
                )
        except (ValueError, TypeError, FileNotFoundError) as error:
            parser.error(str(error))

        if args.as_json:
            print(json.dumps(scene_result.to_dict(), indent=2))
            return
        print(
            f"Playground scene finished: scene={scene_result.scene_id}, "
            f"kind={scene_result.kind}, mode={scene_result.mode}, "
            f"physics={scene_result.physics_backend}, reason={scene_result.reason}, "
            f"physics_steps={scene_result.physics_steps}, resets={scene_result.resets}"
        )
        if scene_result.report_path is not None:
            print(f"  report: {scene_result.report_path}")
        if scene_result.screenshot_path is not None:
            print(f"  screenshot: {scene_result.screenshot_path}")
        return

    if selected_demo is not None:
        if (
            args.manifest is not None
            and getattr(args, "report", None) is not None
            and args.manifest.expanduser().resolve()
            == args.report.expanduser().resolve()
        ):
            parser.error("--report cannot point to the same path as --manifest.")
        try:
            demo_spec = (
                load_demo_manifest(args.manifest)
                if args.manifest is not None
                else get_demo_spec(selected_demo)
            )
        except (ValueError, TypeError, OSError) as error:
            parser.error(str(error))
        if (
            args.manifest is not None
            and demo_spec.demo_id.casefold() != selected_demo.casefold()
        ):
            parser.error(
                f"--demo {selected_demo!r} does not match manifest demo_id "
                f"{demo_spec.demo_id!r}."
            )
        if is_viser and demo_spec.policy_id is not None:
            parser.error(
                "--viser is supported for --scene and scene-based --demo launches; "
                "use --viewer, --web, or --headless for policy demos."
            )
        policy_overrides = _parse_json_mapping(
            args.policy_params, flag_name="--policy-params", parser=parser
        )
        scene_overrides = _parse_json_mapping(
            getattr(args, "scene_params", None),
            flag_name="--scene-params",
            parser=parser,
        )
        from embodichain.lab.policy.provider import PlaygroundRunOptions
        from embodichain.lab.policy.scene_session import (
            SceneRunOptions,
            run_demo_playground,
        )

        demo_policy_opts = PlaygroundRunOptions(
            viewer=not args.headless,
            web=bool(args.web),
            headless=bool(args.headless),
            renderer=args.renderer,
            device=args.device,
            sim_device=args.sim_device,
            gpu_id=0 if args.gpu_id is None else args.gpu_id,
            physics_backend=args.physics,
            seed=args.seed,
            episodes=args.episodes,
            num_envs=args.num_envs,
            control_steps=args.control_steps,
            duration=args.duration,
            command=tuple(args.command) if args.command is not None else None,
            scenario=args.scenario,
            keymap="wasd" if args.keymap is None else args.keymap,
            termination_behavior=args.termination_behavior,
            output_dir=args.output,
            record_video=args.record_video,
            checkpoint_override=args.checkpoint,
            cache_dir=args.cache_dir,
            revision=args.revision,
            offline=args.offline,
            auto_prepare=not args.no_auto_prepare,
            web_port=getattr(args, "web_port", None),
        )
        demo_scene_opts = SceneRunOptions(
            viewer=not args.headless and not is_viser,
            viser=is_viser,
            web=bool(args.web),
            headless=bool(args.headless) or is_viser,
            simulate=bool(getattr(args, "simulate", False)),
            steps=getattr(args, "steps", None),
            seed=args.seed,
            physics_backend=args.physics,
            sim_device=args.sim_device,
            gpu_id=0 if args.gpu_id is None else args.gpu_id,
            renderer=args.renderer,
            presentation=False if getattr(args, "no_presentation", False) else None,
            presentation_pack=getattr(args, "presentation_pack", None),
            num_envs=args.num_envs if args.num_envs is not None else 1,
            check_reset=bool(getattr(args, "check_reset", False)),
            report_path=getattr(args, "report", None),
            screenshot_path=getattr(args, "screenshot", None),
            output_dir=args.output,
            data_root=getattr(args, "data_root", None),
            offline=args.offline,
            auto_prepare=not args.no_auto_prepare,
            viser_host=getattr(args, "viser_host", "127.0.0.1"),
            viser_port=getattr(args, "viser_port", 8080),
            viser_fps=getattr(args, "viser_fps", None),
            viser_image_fps=getattr(args, "viser_image_fps", None),
            viser_soft_body_fps=getattr(args, "viser_soft_body_fps", None),
            viser_env_ids=getattr(args, "viser_env_ids", None),
            web_port=getattr(args, "web_port", None),
            web_fps=getattr(args, "web_fps", None),
        )
        try:
            with _progress_output(args.as_json):
                demo_result = run_demo_playground(
                    None if args.manifest is not None else selected_demo,
                    manifest=args.manifest,
                    physics_backend=args.physics,
                    policy_overrides=policy_overrides,
                    scene_overrides=scene_overrides,
                    policy_options=demo_policy_opts,
                    scene_options=demo_scene_opts,
                )
        except (ValueError, TypeError, FileNotFoundError) as error:
            parser.error(str(error))

        if args.as_json:
            print(json.dumps(demo_result.to_dict(), indent=2))
            return
        if hasattr(demo_result, "scene_id"):
            print(
                f"Playground demo finished: demo={selected_demo}, "
                f"scene={demo_result.scene_id}, mode={demo_result.mode}, "
                f"physics={demo_result.physics_backend}, reason={demo_result.reason}"
            )
        else:
            print(
                f"Playground demo finished: demo={selected_demo}, "
                f"policy={demo_result.policy_id}, robot={demo_result.robot_id}, "
                f"mode={demo_result.mode}, physics={demo_result.physics_backend}, "
                f"reason={demo_result.reason}"
            )
        return

    if is_viser:
        parser.error(
            "--viser is supported for --scene and scene-based --demo launches; "
            "use --viewer, --web, or --headless for policy runs."
        )

    explicit_fields: list[str] = []
    if args.web:
        viewer = True
        headless = False
        explicit_fields.extend(("web", "viewer", "headless"))
    elif args.headless:
        viewer = False
        headless = True
        explicit_fields.extend(("web", "viewer", "headless"))
    elif args.viewer:
        viewer = True
        headless = False
        explicit_fields.extend(("web", "viewer", "headless"))
    else:
        viewer = True
        headless = False

    robot_overrides = _parse_json_mapping(
        args.robot_params, flag_name="--robot-params", parser=parser
    )
    policy_overrides = _parse_json_mapping(
        args.policy_params, flag_name="--policy-params", parser=parser
    )

    from embodichain.lab.policy.playground import run_playground
    from embodichain.lab.policy.provider import PlaygroundRunOptions

    extra: dict[str, Any] = {}
    if getattr(args, "web_fps", None) is not None:
        extra["web_fps"] = args.web_fps
        explicit_fields.append("extra")

    for cli_attr, opt_field in (
        ("renderer", "renderer"),
        ("device", "device"),
        ("sim_device", "sim_device"),
        ("gpu_id", "gpu_id"),
        ("physics", "physics_backend"),
        ("seed", "seed"),
        ("episodes", "episodes"),
        ("num_envs", "num_envs"),
        ("control_steps", "control_steps"),
        ("duration", "duration"),
        ("command", "command"),
        ("scenario", "scenario"),
        ("keymap", "keymap"),
        ("termination_behavior", "termination_behavior"),
        ("output", "output_dir"),
        ("record_video", "record_video"),
        ("checkpoint", "checkpoint_override"),
        ("cache_dir", "cache_dir"),
        ("revision", "revision"),
        ("web_port", "web_port"),
    ):
        if getattr(args, cli_attr, None) is not None:
            explicit_fields.append(opt_field)
    if args.offline:
        explicit_fields.append("offline")
    if args.no_auto_prepare:
        explicit_fields.append("auto_prepare")

    options = PlaygroundRunOptions(
        viewer=viewer,
        web=bool(args.web),
        headless=headless,
        renderer=args.renderer,
        device=args.device,
        sim_device=args.sim_device,
        gpu_id=0 if args.gpu_id is None else args.gpu_id,
        physics_backend=args.physics,
        seed=args.seed,
        episodes=args.episodes,
        num_envs=args.num_envs,
        control_steps=args.control_steps,
        duration=args.duration,
        command=tuple(args.command) if args.command is not None else None,
        scenario=args.scenario,
        keymap="wasd" if args.keymap is None else args.keymap,
        termination_behavior=args.termination_behavior,
        output_dir=args.output,
        record_video=args.record_video,
        checkpoint_override=args.checkpoint,
        cache_dir=args.cache_dir,
        revision=args.revision,
        offline=args.offline,
        auto_prepare=not args.no_auto_prepare,
        web_port=getattr(args, "web_port", None),
        extra=extra,
        explicit_fields=tuple(dict.fromkeys(explicit_fields)),
    )

    try:
        with _progress_output(args.as_json):
            result = run_playground(
                robot=args.robot,
                policy=selected_policy,
                variant=args.variant,
                manifest=args.manifest,
                config=args.config,
                run_dir=args.run,
                robot_overrides=robot_overrides,
                policy_overrides=policy_overrides,
                options=options,
            )
    except (ValueError, TypeError, FileNotFoundError) as error:
        parser.error(str(error))

    if args.as_json:
        print(json.dumps(result.to_dict(), indent=2))
        return

    sim_time_text = (
        f"{result.simulation_time:.2f}s"
        if result.simulation_time is not None
        else "n/a"
    )
    ctrl_steps_text = (
        str(result.control_steps) if result.control_steps is not None else "n/a"
    )
    print(
        f"Playground finished: policy={result.policy_id}, robot={result.robot_id}, "
        f"mode={result.mode}, physics={result.physics_backend}, "
        f"reason={result.reason}, sim_time={sim_time_text}, "
        f"control_steps={ctrl_steps_text}"
    )
    if result.report_path is not None:
        print(f"  report: {result.report_path}")
    if result.video_path is not None:
        print(f"  video: {result.video_path}")


def build_parser() -> argparse.ArgumentParser:
    """Build the ``embodichain playground`` command parser."""
    parser = argparse.ArgumentParser(
        prog="embodichain playground",
        description=(
            "Discover, inspect, prepare, and run EmbodiChain robot policies "
            "in a unified Playground."
        ),
    )
    subparsers = parser.add_subparsers(
        dest="subcommand",
        metavar="SUBCOMMAND",
        title="subcommands",
    )

    list_parser = subparsers.add_parser(
        "list",
        help="List registered runnable policies with robot and capability filters.",
        description="List registered runnable policies without importing heavy runtimes.",
    )
    _add_list_arguments(list_parser)

    info_parser = subparsers.add_parser(
        "info",
        help="Inspect one policy's robot binding, runtime timing, DexPilot schema, and cache.",
        description="Inspect detailed metadata and compatibility for one policy.",
    )
    info_parser.add_argument(
        "policy_id",
        nargs="?",
        default=None,
        help="Registered policy ID to inspect.",
    )
    info_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Inspect a local policy manifest YAML instead of a registered ID.",
    )
    info_parser.add_argument(
        "--robot",
        default=None,
        help="Check compatibility against this robot ID (defaults to policy's bound robot).",
    )
    info_parser.add_argument(
        "--variant",
        default=None,
        help="Check compatibility against this robot variant.",
    )
    info_parser.add_argument(
        "--physics",
        default=None,
        choices=("default", "newton"),
        help="Validate compatibility against this physics backend.",
    )
    info_parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override local policy cache directory.",
    )
    info_parser.add_argument(
        "--no-cache-check",
        action="store_true",
        help="Skip probing local artifact cache status (zero runtime imports).",
    )
    info_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON.",
    )

    prepare_parser = subparsers.add_parser(
        "prepare",
        help="Download and verify local artifacts for one or more policies.",
        description="Download and verify model weights and assets into the shared cache.",
    )
    prepare_parser.add_argument(
        "policy_ids",
        nargs="*",
        help="Registered policy IDs to prepare.",
    )
    prepare_parser.add_argument(
        "--robot",
        default=None,
        help="Prepare all policies registered for this robot ID.",
    )
    prepare_parser.add_argument(
        "--variant",
        default=None,
        help="Optional robot variant filter (requires --robot).",
    )
    prepare_parser.add_argument(
        "--all",
        action="store_true",
        help="Prepare all registered policies.",
    )
    prepare_parser.add_argument(
        "--manifest",
        action="append",
        type=Path,
        default=None,
        help="Prepare one or more local policy manifest YAML files.",
    )
    prepare_parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override shared policy cache directory.",
    )
    prepare_parser.add_argument(
        "--revision",
        default=None,
        help="Optional remote revision/commit pin for downloaded artifacts.",
    )
    prepare_parser.add_argument(
        "--offline",
        action="store_true",
        help="Verify cached files only without performing network downloads.",
    )
    prepare_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON.",
    )

    scene_parser = subparsers.add_parser(
        "scene",
        help="Discover, inspect, prepare, and validate reusable SimReady scenes.",
        description="Discover, inspect, prepare, and validate reusable scenes.",
    )
    scene_subparsers = scene_parser.add_subparsers(
        dest="scene_subcommand",
        metavar="SCENE_CMD",
        title="scene subcommands",
    )
    scene_list_parser = scene_subparsers.add_parser(
        "list",
        help="List registered reusable scenes without importing simulation runtimes.",
    )
    _add_scene_list_arguments(scene_list_parser)

    scene_info_parser = scene_subparsers.add_parser(
        "info",
        help="Inspect one scene's anchors, entities, colliders, joints, and evidence.",
    )
    scene_info_parser.add_argument(
        "scene_id", nargs="?", default=None, help="Registered scene ID to inspect."
    )
    scene_info_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Inspect a local scene manifest YAML instead of a registered ID.",
    )
    scene_info_parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override local EmbodiChain data root.",
    )
    scene_info_parser.add_argument(
        "--no-cache-check",
        action="store_true",
        help="Skip probing local asset cache status (zero runtime imports).",
    )
    scene_info_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON.",
    )

    scene_prepare_parser = scene_subparsers.add_parser(
        "prepare",
        help="Download and verify local data assets for one or more scenes.",
    )
    scene_prepare_parser.add_argument(
        "scene_ids", nargs="*", help="Registered scene IDs to prepare."
    )
    scene_prepare_parser.add_argument(
        "--all", action="store_true", help="Prepare all registered scenes."
    )
    scene_prepare_parser.add_argument(
        "--manifest",
        action="append",
        type=Path,
        default=None,
        help="Prepare one or more local scene manifest YAML files.",
    )
    scene_prepare_parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override local EmbodiChain data root.",
    )
    scene_prepare_parser.add_argument(
        "--scene-params",
        default=None,
        help="JSON object of scene parameters (for example task_preset) to prepare.",
    )
    scene_prepare_parser.add_argument(
        "--presentation-pack",
        default=None,
        help="Optional visual presentation pack to prepare alongside physical assets.",
    )
    scene_prepare_parser.add_argument(
        "--offline",
        action="store_true",
        help="Verify cached files only without network downloads.",
    )
    scene_prepare_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON.",
    )

    scene_validate_parser = scene_subparsers.add_parser(
        "validate",
        help="Validate static dependencies/metadata and optional physics stepping and reset.",
    )
    scene_validate_parser.add_argument(
        "scene_id", nargs="?", default=None, help="Registered scene ID to validate."
    )
    scene_validate_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Validate a local scene manifest YAML file.",
    )
    scene_validate_parser.add_argument(
        "--runtime",
        action="store_true",
        help="Also load the scene in SimulationManager to test stepping and deterministic reset.",
    )
    scene_validate_parser.add_argument(
        "--physics",
        default=None,
        choices=("default", "newton"),
        help="Physics backend for --runtime validation.",
    )
    scene_validate_parser.add_argument(
        "--steps",
        type=int,
        default=40,
        help="Physics step count for --runtime validation (default: 40).",
    )
    scene_validate_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for procedural SceneRecipe scenes.",
    )
    scene_validate_parser.add_argument(
        "--sim-device",
        default=None,
        help="Simulation device override (for example cpu, cuda:0).",
    )
    scene_validate_parser.add_argument(
        "--gpu-id",
        type=int,
        default=None,
        help="GPU index for simulation and rendering (default: 0).",
    )
    scene_validate_parser.add_argument(
        "--renderer",
        default=None,
        help="Renderer override when capturing a screenshot.",
    )
    scene_validate_parser.add_argument(
        "--no-check-reset",
        action="store_true",
        help="Skip deterministic reset round-trip verification during --runtime.",
    )
    scene_validate_parser.add_argument(
        "--screenshot",
        type=Path,
        default=None,
        help="Optional offscreen PNG screenshot path during --runtime validation.",
    )
    scene_validate_parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Write structured validation report JSON to this path.",
    )
    scene_validate_parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override local EmbodiChain data root.",
    )
    scene_validate_parser.add_argument(
        "--offline",
        action="store_true",
        help="Require assets to already exist locally without downloads.",
    )
    scene_validate_parser.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="Number of parallel environments for --runtime multi-env RL-readiness check (default: 1).",
    )
    scene_validate_parser.add_argument(
        "--check-expansion",
        nargs="?",
        const="auto",
        default=None,
        help="Verify ExpansionEngine candidate generation (optionally naming one preset_id).",
    )
    scene_validate_parser.add_argument(
        "--check-gym",
        action="store_true",
        help="Verify Gym scene adapter expansion and anchor mapping.",
    )
    scene_validate_parser.add_argument(
        "--check-gensim-export",
        action="store_true",
        help=(
            "Verify GenSim scene_export/ export and re-import round-trip "
            "(also checks SceneExportImporter editability for scenes that "
            "advertise supports_editable_gensim)."
        ),
    )
    scene_validate_parser.add_argument(
        "--scene-params",
        default=None,
        help="JSON object of scene parameters to validate.",
    )
    scene_validate_parser.add_argument(
        "--presentation-pack",
        default=None,
        help="Optional visual presentation pack to validate.",
    )
    scene_validate_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit validation report as JSON.",
    )

    scene_export_parser = scene_subparsers.add_parser(
        "export-gensim",
        help=(
            "Export a registered scene into a GenSim scene_export/ directory "
            "(editable or portable depending on the scene)."
        ),
    )
    scene_export_parser.add_argument(
        "scene_id", nargs="?", default=None, help="Registered scene ID to export."
    )
    scene_export_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Export a local scene manifest YAML file.",
    )
    scene_export_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination directory for scene_config.json, scene_graph.json, and mesh_assets/.",
    )
    scene_export_parser.add_argument(
        "--physics",
        default=None,
        choices=("default", "newton"),
        help="Optional physics backend context.",
    )
    scene_export_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional deterministic layout seed.",
    )
    scene_export_parser.add_argument(
        "--scene-params",
        default=None,
        help="JSON object of scene parameter overrides.",
    )
    scene_export_parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override local EmbodiChain data root.",
    )
    scene_export_parser.add_argument(
        "--offline",
        action="store_true",
        help="Require assets to already exist locally without downloads.",
    )
    scene_export_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit export paths as JSON.",
    )

    demo_parser = subparsers.add_parser(
        "demo",
        help="Discover and inspect saved reproducible Playground demo presets.",
        description="Discover and inspect saved Playground demo presets.",
    )
    demo_subparsers = demo_parser.add_subparsers(
        dest="demo_subcommand",
        metavar="DEMO_CMD",
        title="demo subcommands",
    )
    demo_list_parser = demo_subparsers.add_parser(
        "list",
        help="List registered saved demo presets without importing runtimes.",
    )
    demo_list_parser.add_argument(
        "--scene", default=None, help="Filter demos referencing this scene ID."
    )
    demo_list_parser.add_argument(
        "--robot", default=None, help="Filter demos referencing this robot ID."
    )
    demo_list_parser.add_argument(
        "--policy", default=None, help="Filter demos referencing this policy ID."
    )
    demo_list_parser.add_argument(
        "--tag",
        action="append",
        default=None,
        help="Require one or more demo tags (repeatable).",
    )
    demo_list_parser.add_argument(
        "--manifest",
        action="append",
        type=Path,
        default=None,
        help="Include one or more local demo manifest YAML files.",
    )
    demo_list_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON.",
    )

    demo_info_parser = demo_subparsers.add_parser(
        "info",
        help="Inspect one demo preset, its bindings, and assumption validation.",
    )
    demo_info_parser.add_argument(
        "demo_id", nargs="?", default=None, help="Registered demo ID to inspect."
    )
    demo_info_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Inspect a local demo manifest YAML file.",
    )
    demo_info_parser.add_argument(
        "--physics",
        default=None,
        choices=("default", "newton"),
        help="Validate compatibility against this physics backend.",
    )
    demo_info_parser.add_argument(
        "--policy-params",
        default=None,
        help="JSON object of candidate policy overrides to check against assumptions.",
    )
    demo_info_parser.add_argument(
        "--scene-params",
        default=None,
        help="JSON object of candidate scene overrides to check against assumptions.",
    )
    demo_info_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON.",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Launch a robot and policy in the interactive or headless Playground.",
        description=(
            "Launch any registered policy, local manifest, declarative YAML "
            "composition, or trained RL run directory in the Playground."
        ),
    )
    run_parser.add_argument(
        "policy_id",
        nargs="?",
        default=None,
        help="Registered policy ID to launch.",
    )
    run_parser.add_argument(
        "--policy",
        default=None,
        help="Explicit registered policy ID selector.",
    )
    run_parser.add_argument(
        "--scene",
        default=None,
        help="Registered reusable scene ID to open independently.",
    )
    run_parser.add_argument(
        "--gensim",
        type=Path,
        default=None,
        help="Local GenSim scene_export/, scene_usd/, or scene_package.zip path to open.",
    )
    run_parser.add_argument(
        "--presentation-pack",
        default=None,
        help="Named visual presentation pack for --scene launches.",
    )
    run_parser.add_argument(
        "--demo",
        default=None,
        help="Registered saved Playground demo preset ID to validate and run.",
    )
    run_parser.add_argument(
        "--robot",
        default=None,
        help="Robot catalog ID. When passed alone, runs that robot's default policy.",
    )
    run_parser.add_argument(
        "--variant",
        default=None,
        help="Robot catalog variant override.",
    )
    run_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Declarative RobotPolicyCfg YAML file.",
    )
    run_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Local policy manifest YAML file.",
    )
    run_parser.add_argument(
        "--run",
        type=Path,
        default=None,
        help="Local train-rl run directory containing run-manifest.json.",
    )
    run_parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Override a checkpoint or supply a required local policy model.",
    )
    run_parser.add_argument(
        "--physics",
        default=None,
        choices=("default", "newton"),
        help="Override physics backend (must be supported by the policy).",
    )
    run_parser.add_argument(
        "--device",
        default=None,
        help="Inference device (for example cpu, cuda, cuda:0).",
    )
    run_parser.add_argument(
        "--sim-device",
        default=None,
        help="Simulation device override.",
    )
    run_parser.add_argument(
        "--gpu-id",
        type=int,
        default=None,
        help="GPU index for simulation and rendering (default: 0).",
    )
    run_parser.add_argument(
        "--renderer",
        default=None,
        help="Renderer backend override.",
    )
    run_parser.add_argument(
        "--viewer",
        action="store_true",
        help="Launch interactive desktop viewer (default unless --headless or --web).",
    )
    run_parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening a viewer window.",
    )
    add_viewer_args_to_parser(run_parser, allow_viser=True)
    run_parser.add_argument(
        "--simulate",
        action="store_true",
        help="Advance physics immediately when launching a --scene session.",
    )
    run_parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Finite physics step limit for --scene launches (requires --simulate).",
    )
    run_parser.add_argument(
        "--no-presentation",
        action="store_true",
        help="Skip optional render-only presentation assets for --scene launches.",
    )
    run_parser.add_argument(
        "--check-reset",
        action="store_true",
        help="Run a deterministic reset verification during headless --scene launches.",
    )
    run_parser.add_argument(
        "--scene-params",
        default=None,
        help="JSON object of scene overrides (checked against guarded --demo assumptions).",
    )
    run_parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override local EmbodiChain data root for --scene launches.",
    )
    run_parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON report path for --scene launches.",
    )
    run_parser.add_argument(
        "--screenshot",
        type=Path,
        default=None,
        help="Optional offscreen PNG screenshot path for --scene launches.",
    )
    run_parser.add_argument(
        "--command",
        type=float,
        nargs="+",
        default=None,
        help="Constant command vector (for example --command 0.8 0.0 0.0).",
    )
    run_parser.add_argument(
        "--scenario",
        default=None,
        help="Named command/evaluation scenario supported by the policy.",
    )
    run_parser.add_argument(
        "--keymap",
        default=None,
        help="Interactive keyboard preset (default: wasd).",
    )
    run_parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Simulation duration in seconds before stopping.",
    )
    run_parser.add_argument(
        "--control-steps",
        type=int,
        default=None,
        help="Maximum policy control steps to execute.",
    )
    run_parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Number of episodes for Gym-based RL evaluation sessions.",
    )
    run_parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Number of parallel environments (for vectorized RL runs).",
    )
    run_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for deterministic rollouts.",
    )
    run_parser.add_argument(
        "--termination-behavior",
        default=None,
        choices=("auto_reset", "pause", "stop", "continue"),
        help="Action when a policy reports termination.",
    )
    run_parser.add_argument(
        "--robot-params",
        default=None,
        help="JSON object of keyword overrides passed to the RobotCfg constructor.",
    )
    run_parser.add_argument(
        "--policy-params",
        default=None,
        help="JSON object of overrides merged into provider_config.",
    )
    run_parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override shared policy cache directory.",
    )
    run_parser.add_argument(
        "--revision",
        default=None,
        help="Optional remote revision/commit pin when auto-preparing artifacts.",
    )
    run_parser.add_argument(
        "--offline",
        action="store_true",
        help="Disallow network downloads; require artifacts to be cached locally.",
    )
    run_parser.add_argument(
        "--no-auto-prepare",
        action="store_true",
        help="Fail instead of automatically downloading missing artifacts.",
    )
    run_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional directory for reports or captured outputs.",
    )
    run_parser.add_argument(
        "--record-video",
        type=Path,
        default=None,
        help="Optional output video file path.",
    )
    run_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit final PlaygroundResult summary as JSON.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for ``embodichain playground``."""
    parser = build_parser()
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        parser.print_help()
        return
    args = parser.parse_args(arguments)
    if args.subcommand == "list":
        _handle_list(args, parser)
    elif args.subcommand == "info":
        _handle_info(args, parser)
    elif args.subcommand == "prepare":
        from embodichain.data._asset_registry import _asset_access

        with _asset_access(offline=args.offline):
            _handle_prepare(args, parser)
    elif args.subcommand == "scene":
        sub = getattr(args, "scene_subcommand", None)
        if sub == "list":
            _handle_scene_list(args, parser)
        elif sub == "info":
            _handle_scene_info(args, parser)
        elif sub == "prepare":
            _handle_scene_prepare(args, parser)
        elif sub == "validate":
            _handle_scene_validate(args, parser)
        elif sub == "export-gensim":
            _handle_scene_export_gensim(args, parser)
        else:
            parser.parse_args(["scene", "--help"])
    elif args.subcommand == "demo":
        sub = getattr(args, "demo_subcommand", None)
        if sub == "list":
            _handle_demo_list(args, parser)
        elif sub == "info":
            _handle_demo_info(args, parser)
        else:
            parser.parse_args(["demo", "--help"])
    elif args.subcommand == "run":
        _handle_run(args, parser)
    else:  # pragma: no cover
        parser.print_help()


def list_scenes_main(argv: Sequence[str] | None = None) -> None:
    """Alias entry point for ``embodichain list-scene``."""
    parser = argparse.ArgumentParser(
        prog="embodichain list-scene",
        description=(
            "List registered reusable scenes with capability filters "
            "(alias for 'embodichain playground scene list')."
        ),
    )
    _add_scene_list_arguments(parser)
    args = parser.parse_args(argv)
    _handle_scene_list(args, parser)


def list_main(argv: Sequence[str] | None = None) -> None:
    """Alias entry point for ``embodichain list-policy``."""
    parser = argparse.ArgumentParser(
        prog="embodichain list-policy",
        description=(
            "List registered runnable policies with robot and capability filters "
            "(alias for 'embodichain playground list')."
        ),
    )
    _add_list_arguments(parser)
    args = parser.parse_args(argv)
    _handle_list(args, parser)


if __name__ == "__main__":
    main()
