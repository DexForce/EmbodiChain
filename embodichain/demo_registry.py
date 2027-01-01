# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Lightweight Playground demo preset catalog and pre-launch validation.

A saved **demo preset** combines existing scene, robot, policy, scenario, and
presentation IDs alongside explicit physical assumptions. Changing an
assumption-guarded parameter invalidates the preset before simulation starts.
Catalogs must remain pure metadata with zero runtime imports.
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

from embodichain.policy_registry import (
    PolicySpec,
    check_robot_policy_compatibility,
    get_policy_spec,
)
from embodichain.robot_registry import _robot_specs
from embodichain.scene_registry import (
    SceneSpec,
    check_scene_compatibility,
    get_scene_spec,
)

__all__ = [
    "DemoAssumptionSpec",
    "DemoPresetSpec",
    "DemoValidationResult",
    "clear_demo_registry_cache",
    "get_demo_spec",
    "list_demo_ids",
    "list_demo_specs",
    "load_demo_manifest",
    "register_demo_spec",
    "unregister_demo_spec",
    "validate_demo_preset",
]

_DEMO_ENTRY_POINT_GROUP = "embodichain.playground_demos"
_VALID_SOURCES = frozenset({"official", "community", "local", "custom"})
_VALID_STATUSES = frozenset({"verified", "example", "experimental"})
_VALID_PHYSICS_BACKENDS = frozenset({"default", "newton"})
_VALID_MODES = frozenset({"viewer", "viser", "web", "headless"})


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _require_nonempty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{label} must be a non-empty string.")
    return value.strip()


@dataclass(frozen=True, slots=True)
class DemoAssumptionSpec:
    """Guard one physical or reference assumption bound by a saved demo preset."""

    name: str
    expected: Any
    invalidation_reason: str
    tolerance: float | None = None

    def matches(self, actual: Any) -> bool:
        """Return whether ``actual`` satisfies the recorded assumption."""
        if isinstance(self.expected, bool) or isinstance(actual, bool):
            return type(actual) is type(self.expected) and actual == self.expected
        if _is_finite_real(self.expected) and _is_finite_real(actual):
            tol = 1e-6 if self.tolerance is None else self.tolerance
            return math.isclose(float(actual), float(self.expected), abs_tol=tol)
        return actual == self.expected

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "name": self.name,
            "expected": deepcopy(self.expected),
            "tolerance": self.tolerance,
            "invalidation_reason": self.invalidation_reason,
        }


@dataclass(frozen=True, slots=True)
class DemoPresetSpec:
    """Declarative composition referencing existing scene, robot, and policy IDs."""

    demo_id: str
    title: str
    description: str
    scene_id: str | None = None
    robot_id: str | None = None
    variant: str | None = None
    policy_id: str | None = None
    scenario: str | None = None
    presentation: str | None = None
    physics_backend: str | None = None
    seed: int | None = None
    anchor: str | None = None
    runtime_defaults: Mapping[str, Any] = field(default_factory=dict)
    policy_overrides: Mapping[str, Any] = field(default_factory=dict)
    scene_overrides: Mapping[str, Any] = field(default_factory=dict)
    assumptions: tuple[DemoAssumptionSpec, ...] = ()
    tags: tuple[str, ...] = ()
    source: str = "official"
    status: str = "verified"

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "demo_id": self.demo_id,
            "title": self.title,
            "description": self.description,
            "scene_id": self.scene_id,
            "robot_id": self.robot_id,
            "variant": self.variant,
            "policy_id": self.policy_id,
            "scenario": self.scenario,
            "presentation": self.presentation,
            "physics_backend": self.physics_backend,
            "seed": self.seed,
            "anchor": self.anchor,
            "runtime_defaults": deepcopy(dict(self.runtime_defaults)),
            "policy_overrides": deepcopy(dict(self.policy_overrides)),
            "scene_overrides": deepcopy(dict(self.scene_overrides)),
            "assumptions": [item.to_dict() for item in self.assumptions],
            "tags": list(self.tags),
            "source": self.source,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class DemoValidationResult:
    """Structured pre-launch validation summary for one demo preset."""

    valid: bool
    demo_id: str
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    invalidated_assumptions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "valid": self.valid,
            "demo_id": self.demo_id,
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
            "invalidated_assumptions": list(self.invalidated_assumptions),
        }


def _parse_assumption(raw: Any, demo_id: str) -> DemoAssumptionSpec:
    if isinstance(raw, DemoAssumptionSpec):
        spec = raw
    elif isinstance(raw, Mapping):
        name = _require_nonempty_str(
            raw.get("name"), f"Demo {demo_id!r} assumption.name"
        )
        if "expected" not in raw:
            raise ValueError(
                f"Demo {demo_id!r} assumption {name!r} must declare 'expected'."
            )
        reason = _require_nonempty_str(
            raw.get("invalidation_reason"),
            f"Demo {demo_id!r} assumption {name!r} invalidation_reason",
        )
        tolerance = raw.get("tolerance")
        if tolerance is not None:
            if not _is_finite_real(tolerance) or float(tolerance) < 0.0:
                raise ValueError(
                    f"Demo {demo_id!r} assumption {name!r} tolerance must be non-negative."
                )
            tolerance = float(tolerance)
        spec = DemoAssumptionSpec(
            name=name,
            expected=deepcopy(raw["expected"]),
            invalidation_reason=reason,
            tolerance=tolerance,
        )
    else:
        raise TypeError(
            f"Demo {demo_id!r} assumption must be a mapping or DemoAssumptionSpec."
        )
    return spec


def _normalize_demo_spec(
    raw: DemoPresetSpec | Mapping[str, Any], *, expected_id: str | None = None
) -> DemoPresetSpec:
    if isinstance(raw, DemoPresetSpec):
        spec = raw
    elif isinstance(raw, Mapping):
        demo_id = _require_nonempty_str(raw.get("demo_id", expected_id), "demo_id")
        if "/" in demo_id:
            raise ValueError(f"demo_id cannot contain '/': {demo_id!r}.")
        title = _require_nonempty_str(raw.get("title"), f"Demo {demo_id!r} title")
        description = _require_nonempty_str(
            raw.get("description"), f"Demo {demo_id!r} description"
        )
        optional_strings: dict[str, str | None] = {}
        for field_name in (
            "scene_id",
            "robot_id",
            "variant",
            "policy_id",
            "scenario",
            "presentation",
            "physics_backend",
            "anchor",
        ):
            val = raw.get(field_name)
            optional_strings[field_name] = (
                None
                if val is None
                else _require_nonempty_str(val, f"Demo {demo_id!r} {field_name}")
            )
        seed = raw.get("seed")
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            raise TypeError(f"Demo {demo_id!r} seed must be an int or None.")

        mappings: dict[str, dict[str, Any]] = {}
        for field_name in ("runtime_defaults", "policy_overrides", "scene_overrides"):
            val = raw.get(field_name) or {}
            if not isinstance(val, Mapping):
                raise TypeError(f"Demo {demo_id!r} {field_name} must be a mapping.")
            mappings[field_name] = deepcopy(dict(val))

        raw_assumptions = raw.get("assumptions") or ()
        if not isinstance(raw_assumptions, (list, tuple)):
            raise TypeError(f"Demo {demo_id!r} assumptions must be a sequence.")
        assumptions = tuple(
            _parse_assumption(item, demo_id) for item in raw_assumptions
        )

        raw_tags = raw.get("tags") or ()
        if not isinstance(raw_tags, (list, tuple)):
            raise TypeError(f"Demo {demo_id!r} tags must be a sequence.")
        tags = tuple(
            _require_nonempty_str(t, f"Demo {demo_id!r} tag") for t in raw_tags
        )

        source = _require_nonempty_str(
            raw.get("source", "official"), f"Demo {demo_id!r} source"
        )
        status = _require_nonempty_str(
            raw.get("status", "verified"), f"Demo {demo_id!r} status"
        )
        spec = DemoPresetSpec(
            demo_id=demo_id,
            title=title,
            description=description,
            scene_id=optional_strings["scene_id"],
            robot_id=optional_strings["robot_id"],
            variant=optional_strings["variant"],
            policy_id=optional_strings["policy_id"],
            scenario=optional_strings["scenario"],
            presentation=optional_strings["presentation"],
            physics_backend=optional_strings["physics_backend"],
            seed=seed,
            anchor=optional_strings["anchor"],
            runtime_defaults=mappings["runtime_defaults"],
            policy_overrides=mappings["policy_overrides"],
            scene_overrides=mappings["scene_overrides"],
            assumptions=assumptions,
            tags=tags,
            source=source,
            status=status,
        )
    else:
        raise TypeError("Demo specification must be a DemoPresetSpec or mapping.")

    if expected_id is not None and spec.demo_id != expected_id:
        raise ValueError(
            f"Demo catalog key {expected_id!r} does not match demo_id {spec.demo_id!r}."
        )
    if spec.scene_id is None and spec.policy_id is None:
        raise ValueError(
            f"Demo {spec.demo_id!r} must reference at least one of scene_id or policy_id."
        )
    if (
        spec.physics_backend is not None
        and spec.physics_backend not in _VALID_PHYSICS_BACKENDS
    ):
        raise ValueError(
            f"Demo {spec.demo_id!r} has unsupported physics_backend "
            f"{spec.physics_backend!r}."
        )
    if spec.source not in _VALID_SOURCES:
        raise ValueError(
            f"Demo {spec.demo_id!r} has unsupported source {spec.source!r}."
        )
    if spec.status not in _VALID_STATUSES:
        raise ValueError(
            f"Demo {spec.demo_id!r} has unsupported status {spec.status!r}."
        )
    assumption_names = [item.name for item in spec.assumptions]
    if len(set(assumption_names)) != len(assumption_names):
        raise ValueError(f"Demo {spec.demo_id!r} declares duplicate assumption names.")
    return spec


_CACHE_LOCK = RLock()
_ENTRY_POINT_SPECS: dict[str, DemoPresetSpec] | None = None
_MANUAL_SPECS: dict[str, DemoPresetSpec] = {}


def clear_demo_registry_cache() -> None:
    """Clear the cached entry-point demo preset catalog."""
    global _ENTRY_POINT_SPECS
    with _CACHE_LOCK:
        _ENTRY_POINT_SPECS = None


def _discover_demo_specs() -> dict[str, DemoPresetSpec]:
    global _ENTRY_POINT_SPECS
    with _CACHE_LOCK:
        if _ENTRY_POINT_SPECS is not None:
            return dict(_ENTRY_POINT_SPECS)

    discovered: dict[str, DemoPresetSpec] = {}
    seen_casefold: dict[str, str] = {}
    for entry_point in metadata.entry_points(group=_DEMO_ENTRY_POINT_GROUP):
        catalog = entry_point.load()
        if not isinstance(catalog, Mapping):
            raise TypeError(
                f"Demo catalog entry point {entry_point.name!r} must provide a mapping."
            )
        for key, raw_spec in catalog.items():
            spec = _normalize_demo_spec(raw_spec, expected_id=str(key))
            folded = spec.demo_id.casefold()
            if folded in seen_casefold:
                raise ValueError(
                    f"Duplicate demo ID {spec.demo_id!r} collides with "
                    f"{seen_casefold[folded]!r}."
                )
            seen_casefold[folded] = spec.demo_id
            discovered[spec.demo_id] = spec

    with _CACHE_LOCK:
        _ENTRY_POINT_SPECS = discovered
        return dict(discovered)


def _all_demo_specs() -> dict[str, DemoPresetSpec]:
    merged = _discover_demo_specs()
    with _CACHE_LOCK:
        for manual_id, manual_spec in _MANUAL_SPECS.items():
            folded = manual_id.casefold()
            stale = [key for key in merged if key.casefold() == folded]
            for key in stale:
                del merged[key]
            merged[manual_id] = manual_spec
    return merged


def register_demo_spec(
    spec: DemoPresetSpec | Mapping[str, Any], *, override: bool = False
) -> DemoPresetSpec:
    """Register a demo preset in the process-local runtime registry."""
    normalized = _normalize_demo_spec(spec)
    all_specs = _all_demo_specs()
    existing_key = next(
        (key for key in all_specs if key.casefold() == normalized.demo_id.casefold()),
        None,
    )
    if existing_key is not None and not override:
        raise ValueError(
            f"Demo {normalized.demo_id!r} is already registered as {existing_key!r}. "
            "Pass override=True to replace it."
        )
    with _CACHE_LOCK:
        folded = normalized.demo_id.casefold()
        for key in [k for k in _MANUAL_SPECS if k.casefold() == folded]:
            del _MANUAL_SPECS[key]
        _MANUAL_SPECS[normalized.demo_id] = normalized
    return normalized


def unregister_demo_spec(demo_id: str) -> None:
    """Remove a dynamically registered demo preset."""
    with _CACHE_LOCK:
        if demo_id not in _MANUAL_SPECS:
            raise KeyError(
                f"Demo {demo_id!r} is not dynamically registered and cannot be unregistered."
            )
        del _MANUAL_SPECS[demo_id]


def list_demo_ids() -> tuple[str, ...]:
    """Return sorted registered demo preset IDs without importing runtimes."""
    return tuple(sorted(_all_demo_specs(), key=str.casefold))


def get_demo_spec(demo_id: str) -> DemoPresetSpec:
    """Look up a registered :class:`DemoPresetSpec` by ID."""
    specs = _all_demo_specs()
    if demo_id in specs:
        return specs[demo_id]
    folded = demo_id.casefold()
    for key, spec in specs.items():
        if key.casefold() == folded:
            return spec
    available = ", ".join(sorted(specs)) or "<none>"
    raise ValueError(f"Unknown demo ID {demo_id!r}. Available demos: {available}.")


def list_demo_specs(
    *,
    scene_id: str | None = None,
    robot_id: str | None = None,
    policy_id: str | None = None,
    tags: Sequence[str] | None = None,
) -> tuple[DemoPresetSpec, ...]:
    """List registered demo presets matching optional filters."""
    required_tags = frozenset(tags or ())
    matched: list[DemoPresetSpec] = []
    for spec in _all_demo_specs().values():
        if scene_id is not None and (
            spec.scene_id is None or spec.scene_id.casefold() != scene_id.casefold()
        ):
            continue
        if robot_id is not None and (
            spec.robot_id is None or spec.robot_id.casefold() != robot_id.casefold()
        ):
            continue
        if policy_id is not None and (
            spec.policy_id is None or spec.policy_id.casefold() != policy_id.casefold()
        ):
            continue
        if required_tags and not required_tags.issubset(spec.tags):
            continue
        matched.append(spec)
    matched.sort(key=lambda item: item.demo_id.casefold())
    return tuple(matched)


def load_demo_manifest(
    path: str | Path, *, register: bool = False, override: bool = False
) -> DemoPresetSpec:
    """Load and validate a standalone ``schema_version: 1`` demo preset manifest."""
    resolved = Path(path).expanduser().resolve()
    text = resolved.read_text(encoding="utf-8")
    if resolved.suffix.lower() == ".json":
        payload = json.loads(text)
    else:
        import yaml

        payload = yaml.safe_load(text)
    if not isinstance(payload, Mapping):
        raise TypeError(f"Demo manifest must be a mapping: {resolved}")
    schema_version = payload.get("schema_version")
    if schema_version != 1:
        raise ValueError(
            f"Unsupported demo manifest schema_version {schema_version!r}; expected 1."
        )
    data = deepcopy(dict(payload))
    data.pop("schema_version", None)
    data.setdefault("source", "local")
    spec = _normalize_demo_spec(data)
    if register:
        return register_demo_spec(spec, override=override)
    return spec


def validate_demo_preset(
    demo: str | DemoPresetSpec,
    *,
    physics_backend: str | None = None,
    policy_overrides: Mapping[str, Any] | None = None,
    scene_overrides: Mapping[str, Any] | None = None,
    mode: str | None = None,
) -> DemoValidationResult:
    """Validate all component bindings and physical assumptions before launch."""
    spec = demo if isinstance(demo, DemoPresetSpec) else get_demo_spec(demo)
    reasons: list[str] = []
    warnings: list[str] = []
    invalidated: list[str] = []

    effective_backend = (
        physics_backend if physics_backend is not None else spec.physics_backend
    )
    if (
        effective_backend is not None
        and effective_backend not in _VALID_PHYSICS_BACKENDS
    ):
        reasons.append(f"Unsupported physics backend {effective_backend!r}.")

    if mode is not None and mode not in _VALID_MODES:
        reasons.append(
            f"Unsupported execution mode {mode!r}; expected one of {sorted(_VALID_MODES)}."
        )

    scene_spec: SceneSpec | None = None
    if spec.scene_id is not None:
        try:
            scene_spec = get_scene_spec(spec.scene_id)
        except ValueError as exc:
            reasons.append(str(exc))
        else:
            scene_compat = check_scene_compatibility(
                scene_spec,
                physics_backend=effective_backend,
                required_anchors=(spec.anchor,) if spec.anchor else (),
                mode=mode if mode in _VALID_MODES else None,
            )
            reasons.extend(scene_compat.reasons)
            warnings.extend(scene_compat.warnings)

    policy_spec: PolicySpec | None = None
    if spec.policy_id is not None:
        try:
            policy_spec = get_policy_spec(spec.policy_id)
        except ValueError as exc:
            reasons.append(str(exc))
        else:
            target_robot = spec.robot_id or policy_spec.robot.robot_id
            compat = check_robot_policy_compatibility(
                target_robot,
                policy_spec,
                variant=spec.variant,
                physics_backend=effective_backend,
            )
            reasons.extend(compat.reasons)
            warnings.extend(compat.warnings)
            if (
                spec.scenario is not None
                and policy_spec.interface.scenarios
                and spec.scenario not in policy_spec.interface.scenarios
            ):
                reasons.append(
                    f"Demo {spec.demo_id!r} selects scenario {spec.scenario!r}, "
                    f"which is not supported by policy {policy_spec.policy_id!r} "
                    f"({list(policy_spec.interface.scenarios)})."
                )
            if mode in {"viewer", "web", "headless"}:
                if not getattr(policy_spec.runtime, f"supports_{mode}"):
                    reasons.append(
                        f"Policy {policy_spec.policy_id!r} does not support mode {mode!r}."
                    )
            elif mode == "viser" and spec.scene_id is None:
                reasons.append(
                    f"Policy-only demo {spec.demo_id!r} does not support Viser mode."
                )
    elif spec.robot_id is not None:
        robots = _robot_specs()
        if spec.robot_id not in robots:
            reasons.append(f"Unknown robot ID {spec.robot_id!r}.")

    if spec.policy_id is not None and (
        spec.scene_id is not None or spec.anchor is not None
    ):
        reasons.append(
            f"Demo {spec.demo_id!r} combines policy {spec.policy_id!r} with "
            f"scene/anchor ({spec.scene_id!r}, {spec.anchor!r}), which is not yet "
            "supported by Playground demo dispatch."
        )

    merged_overrides: dict[str, Any] = {
        **dict(spec.scene_overrides),
        **dict(spec.policy_overrides),
        **dict(scene_overrides or {}),
        **dict(policy_overrides or {}),
    }
    if bool(merged_overrides.get("unloaded")):
        # PartyMimic unloaded runs unconditionally drop the crate and wrist welds (0 kg).
        merged_overrides["payload_mass_kg"] = 0.0
        merged_overrides["wrist_welds"] = False
    for assumption in spec.assumptions:
        if assumption.name in merged_overrides:
            actual = merged_overrides[assumption.name]
            if not assumption.matches(actual):
                invalidated.append(assumption.name)
                reasons.append(
                    f"Assumption {assumption.name!r} invalidated "
                    f"(expected {assumption.expected!r}, got {actual!r}): "
                    f"{assumption.invalidation_reason}"
                )

    return DemoValidationResult(
        valid=not reasons,
        demo_id=spec.demo_id,
        reasons=tuple(reasons),
        warnings=tuple(warnings),
        invalidated_assumptions=tuple(invalidated),
    )
