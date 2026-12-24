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

"""Lightweight policy catalog, robot-binding discovery, and compatibility checks.

Each ``embodichain.policies`` entry point provides a mapping from policy IDs to
pure-metadata specifications. Catalogs must defer imports of runtime models,
PyTorch, ONNX Runtime, DexSim, and simulation modules so CLI and MCP discovery
remain fast and runtime-free.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from threading import RLock
from typing import Any

from embodichain.robot_registry import _robot_specs

__all__ = [
    "CompatibilityResult",
    "PolicyArtifactSpec",
    "PolicyInterfaceSpec",
    "PolicyRuntimeSpec",
    "PolicySpec",
    "RobotBindingSpec",
    "VALID_POLICY_FAMILIES",
    "check_robot_policy_compatibility",
    "clear_policy_registry_cache",
    "find_policies_for_robot",
    "get_policy_spec",
    "list_policy_ids",
    "list_policy_specs",
    "load_policy_manifest",
    "register_policy_spec",
    "robot_policy_index",
    "unregister_policy_spec",
]

_POLICY_ENTRY_POINT_GROUP = "embodichain.policies"
VALID_POLICY_FAMILIES: tuple[str, ...] = (
    "act",
    "atomic_skill",
    "custom",
    "motion_profile",
    "motion_tracking",
    "onnx_controller",
    "rl_bundle",
)
_VALID_FAMILIES = frozenset(VALID_POLICY_FAMILIES)
_VALID_SOURCES = frozenset({"official", "community", "local", "custom"})
_VALID_STATUSES = frozenset({"verified", "example", "experimental"})
_VALID_EXECUTION_MODES = frozenset({"continuous", "episodic"})
_VALID_INTERFACE_KINDS = frozenset(
    {"velocity_command", "reference_clip", "autonomous_skill", "goal_pose", "none"}
)
_VALID_PHYSICS_BACKENDS = frozenset({"default", "newton"})
_VALID_SCENE_MODES = frozenset({"playground", "task_env", "custom_scene"})


@dataclass(frozen=True, slots=True)
class RobotBindingSpec:
    """Declare which integrated robot and structural contract a policy requires."""

    robot_id: str
    variants: tuple[str, ...] | None = None
    default_variant: str | None = None
    control_parts: tuple[str, ...] = ()
    required_dof: int | None = None
    required_joints: tuple[str, ...] | None = None
    required_sensors: tuple[Mapping[str, Any], ...] = ()
    robot_overrides: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "robot_id": self.robot_id,
            "variants": list(self.variants) if self.variants is not None else None,
            "default_variant": self.default_variant,
            "control_parts": list(self.control_parts),
            "required_dof": self.required_dof,
            "required_joints": (
                list(self.required_joints) if self.required_joints is not None else None
            ),
            "required_sensors": [deepcopy(dict(s)) for s in self.required_sensors],
            "robot_overrides": deepcopy(dict(self.robot_overrides)),
        }


@dataclass(frozen=True, slots=True)
class PolicyInterfaceSpec:
    """Declare interactive controls, execution semantics, and DexPilot capability schema."""

    kind: str = "none"
    execution_mode: str = "continuous"
    roles: Mapping[str, str] = field(default_factory=lambda: {"robot": "articulation"})
    commands: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    command_fields: tuple[str, ...] = ()
    default_command: tuple[float, ...] | None = None
    command_bounds: tuple[tuple[float, ...], tuple[float, ...]] | None = None
    keymap_support: bool = False
    scenarios: tuple[str, ...] = ()
    default_scenario: str | None = None
    default_duration_s: float | None = None
    supports_dry_run: bool = False
    supports_outcome: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "kind": self.kind,
            "execution_mode": self.execution_mode,
            "roles": dict(self.roles),
            "commands": {k: deepcopy(dict(v)) for k, v in self.commands.items()},
            "command_fields": list(self.command_fields),
            "default_command": (
                list(self.default_command) if self.default_command is not None else None
            ),
            "command_bounds": (
                [list(self.command_bounds[0]), list(self.command_bounds[1])]
                if self.command_bounds is not None
                else None
            ),
            "keymap_support": self.keymap_support,
            "scenarios": list(self.scenarios),
            "default_scenario": self.default_scenario,
            "default_duration_s": self.default_duration_s,
            "supports_dry_run": self.supports_dry_run,
            "supports_outcome": self.supports_outcome,
        }


@dataclass(frozen=True, slots=True)
class PolicyRuntimeSpec:
    """Declare physics backend, cadence, and presentation/session support."""

    physics_backends: tuple[str, ...]
    default_physics_backend: str
    physics_dt: float
    sim_steps_per_control: int
    supports_viewer: bool = True
    supports_web: bool = False
    supports_headless: bool = True
    supports_session_attach: bool = False
    apply_drive_control: bool = False
    scene_mode: str = "playground"
    default_task_id: str | None = None

    @property
    def control_dt(self) -> float:
        """Return control period in seconds."""
        return self.physics_dt * self.sim_steps_per_control

    @property
    def control_frequency_hz(self) -> float:
        """Return control frequency in Hz."""
        return 1.0 / self.control_dt

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "physics_backends": list(self.physics_backends),
            "default_physics_backend": self.default_physics_backend,
            "physics_dt": self.physics_dt,
            "sim_steps_per_control": self.sim_steps_per_control,
            "control_dt": self.control_dt,
            "control_frequency_hz": self.control_frequency_hz,
            "supports_viewer": self.supports_viewer,
            "supports_web": self.supports_web,
            "supports_headless": self.supports_headless,
            "supports_session_attach": self.supports_session_attach,
            "apply_drive_control": self.apply_drive_control,
            "scene_mode": self.scene_mode,
            "default_task_id": self.default_task_id,
        }


@dataclass(frozen=True, slots=True)
class PolicyArtifactSpec:
    """Declare artifact download, caching, extra dependencies, and provenance."""

    requires_prepare: bool = False
    cache_subdir: str | None = None
    pretrained_model_id: str | None = None
    optional_extras: tuple[str, ...] = ()
    license: str | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "requires_prepare": self.requires_prepare,
            "cache_subdir": self.cache_subdir,
            "pretrained_model_id": self.pretrained_model_id,
            "optional_extras": list(self.optional_extras),
            "license": self.license,
            "provenance": deepcopy(dict(self.provenance)),
        }


@dataclass(frozen=True, slots=True)
class PolicySpec:
    """Complete pure-metadata descriptor for one runnable EmbodiChain policy."""

    policy_id: str
    title: str
    description: str
    family: str
    provider_path: str
    robot: RobotBindingSpec
    runtime: PolicyRuntimeSpec
    interface: PolicyInterfaceSpec = field(default_factory=PolicyInterfaceSpec)
    artifacts: PolicyArtifactSpec = field(default_factory=PolicyArtifactSpec)
    tags: tuple[str, ...] = ()
    source: str = "official"
    status: str = "verified"
    default_for_robot: bool = False
    provider_config: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "policy_id": self.policy_id,
            "title": self.title,
            "description": self.description,
            "family": self.family,
            "provider_path": self.provider_path,
            "robot": self.robot.to_dict(),
            "runtime": self.runtime.to_dict(),
            "interface": self.interface.to_dict(),
            "artifacts": self.artifacts.to_dict(),
            "tags": list(self.tags),
            "source": self.source,
            "status": self.status,
            "default_for_robot": self.default_for_robot,
            "provider_config": deepcopy(dict(self.provider_config)),
        }

    def to_capability_summary(self, *, needs_prepare: bool) -> dict[str, Any]:
        """Project metadata into the read-only DexPilot MCP capability summary."""
        commands: dict[str, Any] = {}
        for name, template in self.interface.commands.items():
            if "fields" in template:
                commands[name] = {"fields": list(template["fields"])}
            else:
                commands[name] = {"roles": sorted(_extract_roles(template))}
        summary: dict[str, Any] = {
            "id": self.policy_id,
            "robot_id": self.robot.robot_id,
            "variants": (
                list(self.robot.variants) if self.robot.variants is not None else None
            ),
            "default_variant": self.robot.default_variant,
            "family": self.family,
            "description": self.description,
            "execution_mode": self.interface.execution_mode,
            "supports_dry_run": self.interface.supports_dry_run,
            "supports_outcome": self.interface.supports_outcome,
            "default_duration_s": self.interface.default_duration_s,
            "roles": dict(self.interface.roles),
            "commands": commands,
            "source": "policy_registry",
        }
        if needs_prepare:
            summary["needs_prepare"] = True
        return summary


@dataclass(frozen=True, slots=True)
class CompatibilityResult:
    """Outcome of checking a robot selection against a policy specification."""

    compatible: bool
    robot_id: str
    policy_id: str
    resolved_variant: str | None
    resolved_physics_backend: str | None
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "compatible": self.compatible,
            "robot_id": self.robot_id,
            "policy_id": self.policy_id,
            "resolved_variant": self.resolved_variant,
            "resolved_physics_backend": self.resolved_physics_backend,
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
        }


_REGISTRY_LOCK = RLock()
_MANUAL_SPECS: dict[str, PolicySpec] = {}
_DISCOVERED_SPECS: dict[str, PolicySpec] | None = None


def _extract_roles(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value[1:]} if value.startswith("$") and len(value) > 1 else set()
    if isinstance(value, Mapping):
        return set().union(*(_extract_roles(v) for v in value.values()))
    if isinstance(value, (list, tuple)):
        return set().union(*(_extract_roles(v) for v in value))
    return set()


def _require_nonempty_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise TypeError(
            f"{field_name} must be a non-empty string without outer whitespace."
        )
    return value


def _normalize_str_tuple(
    value: object, field_name: str, *, allow_none: bool = False
) -> tuple[str, ...] | None:
    if value is None:
        return None if allow_none else ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{field_name} must be a sequence of strings.")
    result = tuple(_require_nonempty_str(item, f"{field_name}[]") for item in value)
    if len(set(result)) != len(result):
        raise ValueError(f"{field_name} must not contain duplicate entries.")
    return result


def _normalize_float_tuple(value: object, field_name: str) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{field_name} must be a sequence of finite numbers.")
    out: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"{field_name} entries must be finite numbers.")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"{field_name} entries must be finite numbers.")
        out.append(number)
    return tuple(out)


def _normalize_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be a boolean.")
    return value


def _validate_module_symbol(value: object, field_name: str) -> str:
    text = _require_nonempty_str(value, field_name)
    module_name, sep, symbol = text.partition(":")
    if (
        not sep
        or not module_name
        or not symbol
        or any(not part.isidentifier() for part in module_name.split("."))
    ):
        raise ValueError(f"{field_name} must use the 'module:Symbol' format.")
    if any(not part.isidentifier() for part in symbol.split(".")):
        raise ValueError(f"{field_name} symbol must be a valid Python identifier.")
    return text


def _parse_robot_binding(
    raw: RobotBindingSpec | Mapping[str, Any], policy_id: str
) -> RobotBindingSpec:
    if isinstance(raw, RobotBindingSpec):
        data = raw.to_dict()
    elif isinstance(raw, Mapping):
        data = dict(raw)
    else:
        raise TypeError(f"Policy {policy_id!r} robot binding must be a mapping.")
    robot_id = _require_nonempty_str(
        data.get("robot_id"), f"{policy_id}.robot.robot_id"
    )
    variants = _normalize_str_tuple(
        data.get("variants"), f"{policy_id}.robot.variants", allow_none=True
    )
    default_variant = data.get("default_variant")
    if default_variant is not None:
        default_variant = _require_nonempty_str(
            default_variant, f"{policy_id}.robot.default_variant"
        )
        if variants is not None and default_variant not in variants:
            raise ValueError(
                f"Policy {policy_id!r} default_variant {default_variant!r} "
                f"is not in variants {variants}."
            )
    control_parts = _normalize_str_tuple(
        data.get("control_parts"), f"{policy_id}.robot.control_parts"
    )
    assert control_parts is not None
    required_dof = data.get("required_dof")
    if required_dof is not None and (
        isinstance(required_dof, bool)
        or not isinstance(required_dof, int)
        or required_dof < 0
    ):
        raise TypeError(
            f"Policy {policy_id!r} required_dof must be a nonnegative integer or None."
        )
    required_joints = _normalize_str_tuple(
        data.get("required_joints"),
        f"{policy_id}.robot.required_joints",
        allow_none=True,
    )
    raw_sensors = data.get("required_sensors") or ()
    if isinstance(raw_sensors, (str, bytes)) or not isinstance(raw_sensors, Sequence):
        raise TypeError(
            f"Policy {policy_id!r} required_sensors must be a sequence of mappings."
        )
    sensors: list[dict[str, Any]] = []
    for item in raw_sensors:
        if not isinstance(item, Mapping):
            raise TypeError(
                f"Policy {policy_id!r} required_sensors entries must be mappings."
            )
        sensors.append(deepcopy(dict(item)))
    overrides = data.get("robot_overrides") or {}
    if not isinstance(overrides, Mapping):
        raise TypeError(f"Policy {policy_id!r} robot_overrides must be a mapping.")
    return RobotBindingSpec(
        robot_id=robot_id,
        variants=variants,
        default_variant=default_variant,
        control_parts=control_parts,
        required_dof=required_dof,
        required_joints=required_joints,
        required_sensors=tuple(sensors),
        robot_overrides=deepcopy(dict(overrides)),
    )


def _parse_runtime_spec(
    raw: PolicyRuntimeSpec | Mapping[str, Any], policy_id: str
) -> PolicyRuntimeSpec:
    if isinstance(raw, PolicyRuntimeSpec):
        data = raw.to_dict()
    elif isinstance(raw, Mapping):
        data = dict(raw)
    else:
        raise TypeError(f"Policy {policy_id!r} runtime must be a mapping.")
    backends = _normalize_str_tuple(
        data.get("physics_backends"), f"{policy_id}.runtime.physics_backends"
    )
    if not backends:
        raise ValueError(
            f"Policy {policy_id!r} runtime.physics_backends must not be empty."
        )
    invalid = set(backends) - _VALID_PHYSICS_BACKENDS
    if invalid:
        raise ValueError(
            f"Policy {policy_id!r} has unsupported physics_backends: {sorted(invalid)}."
        )
    default_backend = _require_nonempty_str(
        data.get("default_physics_backend", backends[0]),
        f"{policy_id}.runtime.default_physics_backend",
    )
    if default_backend not in backends:
        raise ValueError(
            f"Policy {policy_id!r} default_physics_backend {default_backend!r} "
            f"must be in physics_backends {backends}."
        )
    physics_dt = data.get("physics_dt")
    if (
        isinstance(physics_dt, bool)
        or not isinstance(physics_dt, (int, float))
        or not math.isfinite(physics_dt)
        or physics_dt <= 0
    ):
        raise ValueError(
            f"Policy {policy_id!r} runtime.physics_dt must be finite and positive."
        )
    sim_steps = data.get("sim_steps_per_control")
    if isinstance(sim_steps, bool) or not isinstance(sim_steps, int) or sim_steps < 1:
        raise ValueError(
            f"Policy {policy_id!r} runtime.sim_steps_per_control must be a positive integer."
        )
    scene_mode = _require_nonempty_str(
        data.get("scene_mode", "playground"), f"{policy_id}.runtime.scene_mode"
    )
    if scene_mode not in _VALID_SCENE_MODES:
        raise ValueError(f"Policy {policy_id!r} unsupported scene_mode {scene_mode!r}.")
    default_task_id = data.get("default_task_id")
    if default_task_id is not None:
        default_task_id = _require_nonempty_str(
            default_task_id, f"{policy_id}.runtime.default_task_id"
        )
    return PolicyRuntimeSpec(
        physics_backends=backends,
        default_physics_backend=default_backend,
        physics_dt=float(physics_dt),
        sim_steps_per_control=sim_steps,
        supports_viewer=_normalize_bool(
            data.get("supports_viewer", True), f"{policy_id}.runtime.supports_viewer"
        ),
        supports_web=_normalize_bool(
            data.get("supports_web", False), f"{policy_id}.runtime.supports_web"
        ),
        supports_headless=_normalize_bool(
            data.get("supports_headless", True),
            f"{policy_id}.runtime.supports_headless",
        ),
        supports_session_attach=_normalize_bool(
            data.get("supports_session_attach", False),
            f"{policy_id}.runtime.supports_session_attach",
        ),
        apply_drive_control=_normalize_bool(
            data.get("apply_drive_control", False),
            f"{policy_id}.runtime.apply_drive_control",
        ),
        scene_mode=scene_mode,
        default_task_id=default_task_id,
    )


def _parse_interface_spec(
    raw: PolicyInterfaceSpec | Mapping[str, Any] | None, policy_id: str
) -> PolicyInterfaceSpec:
    if raw is None:
        return PolicyInterfaceSpec()
    if isinstance(raw, PolicyInterfaceSpec):
        data = raw.to_dict()
    elif isinstance(raw, Mapping):
        data = dict(raw)
    else:
        raise TypeError(f"Policy {policy_id!r} interface must be a mapping.")
    kind = _require_nonempty_str(
        data.get("kind", "none"), f"{policy_id}.interface.kind"
    )
    if kind not in _VALID_INTERFACE_KINDS:
        raise ValueError(f"Policy {policy_id!r} unsupported interface kind {kind!r}.")
    execution_mode = _require_nonempty_str(
        data.get("execution_mode", "continuous"),
        f"{policy_id}.interface.execution_mode",
    )
    if execution_mode not in _VALID_EXECUTION_MODES:
        raise ValueError(
            f"Policy {policy_id!r} unsupported execution_mode {execution_mode!r}."
        )
    raw_roles = data.get("roles")
    if raw_roles is None:
        roles: dict[str, str] = {"robot": "articulation"}
    else:
        if not isinstance(raw_roles, Mapping):
            raise TypeError(f"Policy {policy_id!r} interface.roles must be a mapping.")
        roles = {
            _require_nonempty_str(
                k, f"{policy_id}.interface.roles key"
            ): _require_nonempty_str(v, f"{policy_id}.interface.roles[{k!r}]")
            for k, v in raw_roles.items()
        }
    raw_commands = data.get("commands") or {}
    if not isinstance(raw_commands, Mapping):
        raise TypeError(f"Policy {policy_id!r} interface.commands must be a mapping.")
    commands: dict[str, dict[str, Any]] = {}
    for cmd_name, template in raw_commands.items():
        name = _require_nonempty_str(cmd_name, f"{policy_id}.interface.commands key")
        if not isinstance(template, Mapping):
            raise TypeError(
                f"Policy {policy_id!r} interface.commands[{name!r}] must be a mapping."
            )
        commands[name] = deepcopy(dict(template))
    command_fields = _normalize_str_tuple(
        data.get("command_fields"), f"{policy_id}.interface.command_fields"
    )
    assert command_fields is not None
    default_command = _normalize_float_tuple(
        data.get("default_command"), f"{policy_id}.interface.default_command"
    )
    raw_bounds = data.get("command_bounds")
    command_bounds: tuple[tuple[float, ...], tuple[float, ...]] | None = None
    if raw_bounds is not None:
        if (
            isinstance(raw_bounds, (str, bytes))
            or not isinstance(raw_bounds, Sequence)
            or len(raw_bounds) != 2
        ):
            raise ValueError(
                f"Policy {policy_id!r} command_bounds must be a (low, high) pair."
            )
        low = _normalize_float_tuple(
            raw_bounds[0], f"{policy_id}.interface.command_bounds[0]"
        )
        high = _normalize_float_tuple(
            raw_bounds[1], f"{policy_id}.interface.command_bounds[1]"
        )
        assert low is not None and high is not None
        if len(low) != len(high) or any(lo > hi for lo, hi in zip(low, high)):
            raise ValueError(
                f"Policy {policy_id!r} command_bounds low must match high and satisfy low <= high."
            )
        command_bounds = (low, high)
    scenarios = _normalize_str_tuple(
        data.get("scenarios"), f"{policy_id}.interface.scenarios"
    )
    assert scenarios is not None
    default_scenario = data.get("default_scenario")
    if default_scenario is not None:
        default_scenario = _require_nonempty_str(
            default_scenario, f"{policy_id}.interface.default_scenario"
        )
        if scenarios and default_scenario not in scenarios:
            raise ValueError(
                f"Policy {policy_id!r} default_scenario {default_scenario!r} "
                f"not in scenarios {scenarios}."
            )
    default_duration = data.get("default_duration_s")
    if default_duration is not None:
        if (
            isinstance(default_duration, bool)
            or not isinstance(default_duration, (int, float))
            or not math.isfinite(default_duration)
            or default_duration <= 0
        ):
            raise ValueError(
                f"Policy {policy_id!r} default_duration_s must be finite and positive."
            )
        default_duration = float(default_duration)
    return PolicyInterfaceSpec(
        kind=kind,
        execution_mode=execution_mode,
        roles=roles,
        commands=commands,
        command_fields=command_fields,
        default_command=default_command,
        command_bounds=command_bounds,
        keymap_support=_normalize_bool(
            data.get("keymap_support", False),
            f"{policy_id}.interface.keymap_support",
        ),
        scenarios=scenarios,
        default_scenario=default_scenario,
        default_duration_s=default_duration,
        supports_dry_run=_normalize_bool(
            data.get("supports_dry_run", False),
            f"{policy_id}.interface.supports_dry_run",
        ),
        supports_outcome=_normalize_bool(
            data.get("supports_outcome", False),
            f"{policy_id}.interface.supports_outcome",
        ),
    )


def _parse_artifact_spec(
    raw: PolicyArtifactSpec | Mapping[str, Any] | None, policy_id: str
) -> PolicyArtifactSpec:
    if raw is None:
        return PolicyArtifactSpec()
    if isinstance(raw, PolicyArtifactSpec):
        data = raw.to_dict()
    elif isinstance(raw, Mapping):
        data = dict(raw)
    else:
        raise TypeError(f"Policy {policy_id!r} artifacts must be a mapping.")
    cache_subdir = data.get("cache_subdir")
    if cache_subdir is not None:
        cache_subdir = _require_nonempty_str(
            cache_subdir, f"{policy_id}.artifacts.cache_subdir"
        )
    pretrained_model_id = data.get("pretrained_model_id")
    if pretrained_model_id is not None:
        pretrained_model_id = _require_nonempty_str(
            pretrained_model_id, f"{policy_id}.artifacts.pretrained_model_id"
        )
    optional_extras = _normalize_str_tuple(
        data.get("optional_extras"), f"{policy_id}.artifacts.optional_extras"
    )
    assert optional_extras is not None
    license_text = data.get("license")
    if license_text is not None:
        license_text = _require_nonempty_str(
            license_text, f"{policy_id}.artifacts.license"
        )
    provenance = data.get("provenance") or {}
    if not isinstance(provenance, Mapping):
        raise TypeError(f"Policy {policy_id!r} artifacts.provenance must be a mapping.")
    return PolicyArtifactSpec(
        requires_prepare=_normalize_bool(
            data.get("requires_prepare", False),
            f"{policy_id}.artifacts.requires_prepare",
        ),
        cache_subdir=cache_subdir,
        pretrained_model_id=pretrained_model_id,
        optional_extras=optional_extras,
        license=license_text,
        provenance=deepcopy(dict(provenance)),
    )


def _normalize_policy_spec(
    raw: PolicySpec | Mapping[str, Any], *, expected_id: str | None = None
) -> PolicySpec:
    if isinstance(raw, PolicySpec):
        data = raw.to_dict()
    elif isinstance(raw, Mapping):
        data = dict(raw)
    else:
        raise TypeError("Policy catalog entry must be a PolicySpec or mapping.")
    policy_id = _require_nonempty_str(data.get("policy_id", expected_id), "policy_id")
    if any(ch.isspace() for ch in policy_id):
        raise ValueError(f"Policy ID {policy_id!r} must not contain whitespace.")
    if expected_id is not None and policy_id != expected_id:
        raise ValueError(
            f"Catalog key {expected_id!r} does not match policy_id {policy_id!r}."
        )
    title = _require_nonempty_str(data.get("title", policy_id), f"{policy_id}.title")
    description = _require_nonempty_str(
        data.get("description", title), f"{policy_id}.description"
    )
    family = _require_nonempty_str(data.get("family"), f"{policy_id}.family")
    if family not in _VALID_FAMILIES:
        raise ValueError(f"Policy {policy_id!r} unsupported family {family!r}.")
    provider_path = _validate_module_symbol(
        data.get("provider_path"), f"{policy_id}.provider_path"
    )
    source = _require_nonempty_str(
        data.get("source", "official"), f"{policy_id}.source"
    )
    if source not in _VALID_SOURCES:
        raise ValueError(f"Policy {policy_id!r} unsupported source {source!r}.")
    status = _require_nonempty_str(
        data.get("status", "verified"), f"{policy_id}.status"
    )
    if status not in _VALID_STATUSES:
        raise ValueError(f"Policy {policy_id!r} unsupported status {status!r}.")
    tags = _normalize_str_tuple(data.get("tags"), f"{policy_id}.tags")
    assert tags is not None
    provider_config = data.get("provider_config") or {}
    if not isinstance(provider_config, Mapping):
        raise TypeError(f"Policy {policy_id!r} provider_config must be a mapping.")
    return PolicySpec(
        policy_id=policy_id,
        title=title,
        description=description,
        family=family,
        provider_path=provider_path,
        robot=_parse_robot_binding(data.get("robot"), policy_id),
        runtime=_parse_runtime_spec(data.get("runtime"), policy_id),
        interface=_parse_interface_spec(data.get("interface"), policy_id),
        artifacts=_parse_artifact_spec(data.get("artifacts"), policy_id),
        tags=tags,
        source=source,
        status=status,
        default_for_robot=_normalize_bool(
            data.get("default_for_robot", False),
            f"{policy_id}.default_for_robot",
        ),
        provider_config=deepcopy(dict(provider_config)),
    )


def _iter_policy_entry_points() -> tuple[Any, ...]:
    """Return installed ``embodichain.policies`` entry points defensively."""
    discovered = []
    for entry_point in metadata.entry_points(group=_POLICY_ENTRY_POINT_GROUP):
        if getattr(entry_point, "group", None) != _POLICY_ENTRY_POINT_GROUP:
            continue
        discovered.append(entry_point)
    discovered.sort(key=lambda ep: (getattr(ep, "name", ""), getattr(ep, "value", "")))
    return tuple(discovered)


def _discover_policy_specs() -> dict[str, PolicySpec]:
    global _DISCOVERED_SPECS
    with _REGISTRY_LOCK:
        if _DISCOVERED_SPECS is None:
            specs: dict[str, PolicySpec] = {}
            for entry_point in _iter_policy_entry_points():
                catalog = entry_point.load()
                if not isinstance(catalog, Mapping):
                    raise TypeError(
                        f"Policy catalog {entry_point.name!r} must provide a mapping."
                    )
                for key, raw_spec in catalog.items():
                    key_str = _require_nonempty_str(key, "policy catalog key")
                    if key_str in specs:
                        raise ValueError(
                            f"Duplicate policy ID {key_str!r} in catalog {entry_point.name!r}."
                        )
                    specs[key_str] = _normalize_policy_spec(
                        raw_spec, expected_id=key_str
                    )
            _DISCOVERED_SPECS = specs
        merged = dict(_DISCOVERED_SPECS)
        merged.update(_MANUAL_SPECS)
        return merged


def clear_policy_registry_cache() -> None:
    """Clear cached entry-point discovery results (retains manual registrations)."""
    global _DISCOVERED_SPECS
    with _REGISTRY_LOCK:
        _DISCOVERED_SPECS = None


def register_policy_spec(
    spec: PolicySpec | Mapping[str, Any], *, override: bool = False
) -> PolicySpec:
    """Register one policy specification programmatically without runtime imports.

    Args:
        spec: A :class:`PolicySpec` or raw dictionary matching the catalog schema.
        override: Allow replacing an existing policy ID.

    Returns:
        The validated and normalized :class:`PolicySpec`.

    Raises:
        ValueError: If the policy ID already exists and ``override`` is False, or
            validation fails.
        TypeError: If fields have invalid types.
    """
    normalized = _normalize_policy_spec(spec)
    with _REGISTRY_LOCK:
        existing = _discover_policy_specs()
        if not override and normalized.policy_id in existing:
            raise ValueError(f"Policy {normalized.policy_id!r} is already registered.")
        _MANUAL_SPECS[normalized.policy_id] = normalized
    return normalized


def unregister_policy_spec(policy_id: str) -> None:
    """Remove a previously manually registered policy specification.

    Args:
        policy_id: Exact policy identifier registered via :func:`register_policy_spec`.

    Raises:
        KeyError: If ``policy_id`` was not manually registered.
    """
    with _REGISTRY_LOCK:
        if policy_id not in _MANUAL_SPECS:
            raise KeyError(f"Policy {policy_id!r} is not in manual registrations.")
        del _MANUAL_SPECS[policy_id]


def list_policy_ids() -> tuple[str, ...]:
    """List all registered policy IDs in sorted order without importing runtimes."""
    return tuple(sorted(_discover_policy_specs()))


def get_policy_spec(policy_id: str) -> PolicySpec:
    """Return one registered policy specification by exact ID.

    Args:
        policy_id: Exact registered policy identifier.

    Returns:
        Normalized :class:`PolicySpec`.

    Raises:
        ValueError: If ``policy_id`` is empty or unknown.
    """
    if not isinstance(policy_id, str) or not policy_id:
        raise ValueError("Policy ID must be a nonempty string.")
    specs = _discover_policy_specs()
    if policy_id not in specs:
        available = tuple(sorted(specs))
        raise ValueError(
            f"Unknown policy {policy_id!r}. Available policy IDs: {available}. "
            "Install official policies with "
            "'python -m pip install -e . -e ./extensions' from the repository root "
            "or register a custom policy spec."
        )
    return specs[policy_id]


def _resolve_canonical_robot(
    robot_id: str, variant: str | None
) -> tuple[str, str | None, Mapping[str, Any] | None]:
    """Normalize robot aliases declared via ``variant_of`` in robot_registry."""
    robot_specs = _robot_specs()
    spec = robot_specs.get(robot_id)
    if spec is None:
        return robot_id, variant, None
    parent = spec.get("variant_of")
    if parent and parent in robot_specs:
        parent_spec = robot_specs[parent]
        parent_variants = parent_spec.get("variants") or {}
        if variant is None:
            if robot_id in parent_variants:
                return parent, robot_id, parent_spec
            # Example: FrankaPanda has variant_of="Franka", defaults={"arm_model": "panda"}.
            spec_defaults = spec.get("defaults") or {}
            for candidate_name, candidate_profile in parent_variants.items():
                if candidate_profile.get("defaults") == spec_defaults:
                    return parent, candidate_name, parent_spec
        return parent, variant, parent_spec
    return robot_id, variant, spec


def _matches_robot(spec: PolicySpec, robot_id: str, variant: str | None) -> bool:
    canonical_query, canonical_variant, _ = _resolve_canonical_robot(robot_id, variant)
    canonical_policy_robot, policy_alias_variant, _ = _resolve_canonical_robot(
        spec.robot.robot_id, None
    )
    if canonical_query != canonical_policy_robot:
        return False
    effective_variant = canonical_variant
    if effective_variant is None:
        return True
    if spec.robot.variants is not None:
        return effective_variant in spec.robot.variants
    if policy_alias_variant is not None:
        return effective_variant == policy_alias_variant
    return True


def list_policy_specs(
    *,
    robot_id: str | None = None,
    variant: str | None = None,
    family: str | None = None,
    physics_backend: str | None = None,
    execution_mode: str | None = None,
    session_attachable: bool | None = None,
    source: str | None = None,
    tags: Sequence[str] | None = None,
) -> tuple[PolicySpec, ...]:
    """List registered policy specifications with optional metadata filters.

    Args:
        robot_id: Optional robot catalog ID filter.
        variant: Optional robot variant filter (requires ``robot_id`` when set).
        family: Optional policy family filter (e.g. ``rl_bundle``).
        physics_backend: Optional physics backend filter (``default`` or ``newton``).
        execution_mode: Optional execution mode filter (``continuous`` or ``episodic``).
        session_attachable: Optional filter for DexPilot / ControlHub attach support.
        source: Optional source filter (``official``, ``community``, ``local``, ``custom``).
        tags: Optional required tag subset.

    Returns:
        Tuple of matching :class:`PolicySpec` records sorted by robot and policy ID.
    """
    if variant is not None and robot_id is None:
        raise ValueError("Filtering by variant requires robot_id.")
    required_tags = frozenset(tags or ())
    results: list[PolicySpec] = []
    for spec in _discover_policy_specs().values():
        if robot_id is not None and not _matches_robot(spec, robot_id, variant):
            continue
        if family is not None and spec.family != family:
            continue
        if (
            physics_backend is not None
            and physics_backend not in spec.runtime.physics_backends
        ):
            continue
        if (
            execution_mode is not None
            and spec.interface.execution_mode != execution_mode
        ):
            continue
        if (
            session_attachable is not None
            and spec.runtime.supports_session_attach is not session_attachable
        ):
            continue
        if source is not None and spec.source != source:
            continue
        if required_tags and not required_tags.issubset(spec.tags):
            continue
        results.append(spec)
    results.sort(
        key=lambda item: (
            item.robot.robot_id.casefold(),
            not item.default_for_robot,
            item.policy_id.casefold(),
        )
    )
    return tuple(results)


def find_policies_for_robot(
    robot_id: str,
    *,
    variant: str | None = None,
    physics_backend: str | None = None,
    family: str | None = None,
    execution_mode: str | None = None,
    session_attachable: bool | None = None,
    tags: Sequence[str] | None = None,
) -> tuple[PolicySpec, ...]:
    """Discover all registered policies applicable to an integrated robot.

    Args:
        robot_id: Registered robot ID (or variant alias such as ``ur5``).
        variant: Optional robot variant ID.
        physics_backend: Optional required physics backend.
        family: Optional policy family filter.
        execution_mode: Optional execution mode filter.
        session_attachable: Optional DexPilot session attachability filter.
        tags: Optional required tag subset.

    Returns:
        Matching :class:`PolicySpec` records with the robot's default policy first.
    """
    _require_nonempty_str(robot_id, "robot_id")
    return list_policy_specs(
        robot_id=robot_id,
        variant=variant,
        family=family,
        physics_backend=physics_backend,
        execution_mode=execution_mode,
        session_attachable=session_attachable,
        tags=tags,
    )


def robot_policy_index(
    *, session_attachable: bool | None = None
) -> dict[str, tuple[PolicySpec, ...]]:
    """Group registered policies by canonical robot ID without runtime imports.

    Args:
        session_attachable: Optional filter for DexPilot session attach support.

    Returns:
        Mapping from robot ID to its sorted matching :class:`PolicySpec` tuple.
    """
    grouped: dict[str, list[PolicySpec]] = {}
    for spec in list_policy_specs(session_attachable=session_attachable):
        canonical_robot, _, _ = _resolve_canonical_robot(spec.robot.robot_id, None)
        grouped.setdefault(canonical_robot, []).append(spec)
    return {robot_id: tuple(items) for robot_id, items in sorted(grouped.items())}


def check_robot_policy_compatibility(
    robot_id: str,
    policy: str | PolicySpec,
    *,
    variant: str | None = None,
    physics_backend: str | None = None,
    robot_cfg: Any | None = None,
) -> CompatibilityResult:
    """Validate whether a robot selection and optional RobotCfg satisfy a policy.

    Args:
        robot_id: Target robot catalog ID (or alias).
        policy: Registered policy ID or :class:`PolicySpec`.
        variant: Optional explicit robot variant ID.
        physics_backend: Optional explicit physics backend to validate.
        robot_cfg: Optional live/assembled ``RobotCfg`` for structural inspection.

    Returns:
        :class:`CompatibilityResult` detailing compatibility, resolved variant
        and backend, blocking reasons, and non-blocking warnings.
    """
    spec = (
        get_policy_spec(policy)
        if isinstance(policy, str)
        else _normalize_policy_spec(policy)
    )
    canonical_robot, canonical_variant, robot_catalog_spec = _resolve_canonical_robot(
        robot_id, variant
    )
    policy_robot, policy_alias_variant, _ = _resolve_canonical_robot(
        spec.robot.robot_id, None
    )

    reasons: list[str] = []
    warnings: list[str] = []

    if canonical_robot != policy_robot:
        reasons.append(
            f"Policy {spec.policy_id!r} targets robot {spec.robot.robot_id!r}, "
            f"not {robot_id!r}."
        )

    resolved_variant = canonical_variant
    if resolved_variant is None:
        resolved_variant = spec.robot.default_variant or policy_alias_variant
    if resolved_variant is None and robot_catalog_spec is not None:
        resolved_variant = robot_catalog_spec.get("default_variant")

    if spec.robot.variants is not None:
        if resolved_variant is None:
            reasons.append(
                f"Policy {spec.policy_id!r} requires one of variants "
                f"{spec.robot.variants}, but no variant was selected."
            )
        elif resolved_variant not in spec.robot.variants:
            reasons.append(
                f"Variant {resolved_variant!r} is incompatible with policy "
                f"{spec.policy_id!r}; supported variants: {spec.robot.variants}."
            )

    if robot_catalog_spec is None:
        warnings.append(
            f"Robot {robot_id!r} is not installed in embodichain.robots; "
            "skipping catalog DOF and control-part checks."
        )
    else:
        declared_variants = robot_catalog_spec.get("variants") or {}
        if resolved_variant is not None and declared_variants:
            if resolved_variant not in declared_variants:
                reasons.append(
                    f"Unknown variant {resolved_variant!r} for robot {canonical_robot!r}; "
                    f"available: {tuple(declared_variants)}."
                )
                profile = robot_catalog_spec
            else:
                profile = {**robot_catalog_spec, **declared_variants[resolved_variant]}
        else:
            profile = robot_catalog_spec

        catalog_parts = profile.get("control_parts")
        if spec.robot.control_parts and isinstance(catalog_parts, Mapping):
            missing_parts = [
                part for part in spec.robot.control_parts if part not in catalog_parts
            ]
            if missing_parts:
                reasons.append(
                    f"Robot {canonical_robot!r} (variant={resolved_variant!r}) is missing "
                    f"required control_parts {missing_parts}."
                )
        catalog_dof = profile.get("dof")
        if (
            spec.robot.required_dof is not None
            and isinstance(catalog_dof, int)
            and catalog_dof < spec.robot.required_dof
        ):
            reasons.append(
                f"Robot {canonical_robot!r} has {catalog_dof} control DOF, "
                f"but policy {spec.policy_id!r} requires at least {spec.robot.required_dof}."
            )

    if robot_cfg is not None:
        cfg_parts = getattr(robot_cfg, "control_parts", None)
        if spec.robot.control_parts and isinstance(cfg_parts, Mapping):
            missing_cfg_parts = [
                part for part in spec.robot.control_parts if part not in cfg_parts
            ]
            if missing_cfg_parts:
                reasons.append(
                    f"Provided RobotCfg is missing required control_parts {missing_cfg_parts}."
                )

    resolved_backend = (
        physics_backend
        if physics_backend is not None
        else spec.runtime.default_physics_backend
    )
    if resolved_backend not in spec.runtime.physics_backends:
        reasons.append(
            f"Policy {spec.policy_id!r} only supports physics backends "
            f"{spec.runtime.physics_backends}, got {resolved_backend!r}."
        )

    return CompatibilityResult(
        compatible=not reasons,
        robot_id=canonical_robot,
        policy_id=spec.policy_id,
        resolved_variant=resolved_variant,
        resolved_physics_backend=resolved_backend,
        reasons=tuple(reasons),
        warnings=tuple(warnings),
    )


def _resolve_manifest_paths(data: dict[str, Any], base_dir: Path) -> None:
    """Resolve explicit local paths inside a YAML/JSON policy manifest."""
    provider_cfg = data.get("provider_config")
    if not isinstance(provider_cfg, dict):
        return
    for key in ("checkpoint", "run_dir", "config", "gym_config", "spec", "clip"):
        value = provider_cfg.get(key)
        if isinstance(value, str) and value:
            candidate = Path(value).expanduser()
            if not candidate.is_absolute():
                provider_cfg[key] = str((base_dir / candidate).resolve())
    for group in ("models", "resources"):
        mapping = provider_cfg.get(group)
        if isinstance(mapping, dict):
            for k, value in list(mapping.items()):
                if isinstance(value, str) and value:
                    candidate = Path(value).expanduser()
                    if not candidate.is_absolute():
                        mapping[k] = str((base_dir / candidate).resolve())


def load_policy_manifest(
    path: str | Path, *, register: bool = False, override: bool = False
) -> PolicySpec:
    """Load a local YAML or JSON policy manifest (``schema_version: 1``).

    Args:
        path: Path to a ``.yaml``, ``.yml``, or ``.json`` manifest file.
        register: Whether to register the loaded specification in memory.
        override: Allow replacing an existing policy ID when ``register=True``.

    Returns:
        Validated :class:`PolicySpec` with local paths resolved relative to the
        manifest's parent directory.
    """
    resolved = Path(path).expanduser().resolve()
    text = resolved.read_text(encoding="utf-8")
    if resolved.suffix.lower() == ".json":
        payload = json.loads(text)
    else:
        import yaml

        payload = yaml.safe_load(text)
    if not isinstance(payload, Mapping):
        raise TypeError(f"Policy manifest must contain a mapping: {resolved}")
    schema_version = payload.get("schema_version")
    if schema_version != 1:
        raise ValueError(
            f"Unsupported policy manifest schema_version {schema_version!r} in {resolved}; expected 1."
        )
    data = deepcopy(dict(payload))
    data.pop("schema_version", None)
    data.setdefault("source", "local")
    _resolve_manifest_paths(data, resolved.parent)
    spec = _normalize_policy_spec(data)
    if register:
        return register_policy_spec(spec, override=override)
    return spec
