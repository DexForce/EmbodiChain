# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Playground demo presets and physical assumption invalidation."""

from __future__ import annotations

from collections.abc import Iterator
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest
import yaml

from embodichain import demo_registry as dr
from embodichain import policy_registry as pr
from embodichain import robot_registry as rr
from embodichain import scene_registry as sr

pytestmark = pytest.mark.no_sim


@pytest.fixture
def isolated_all_registries(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    entries = {
        "embodichain.robots": [
            metadata.EntryPoint(
                name="official",
                value="embodichain.extensions.robots._catalog:ROBOT_CONFIGS",
                group="embodichain.robots",
            )
        ],
        "embodichain.policies": [
            metadata.EntryPoint(
                name="official",
                value="embodichain.extensions.models.policy._catalog:POLICY_SPECS",
                group="embodichain.policies",
            )
        ],
        "embodichain.scenes": [
            metadata.EntryPoint(
                name="official",
                value="embodichain.extensions.scenes._catalog:SCENE_SPECS",
                group="embodichain.scenes",
            )
        ],
        "embodichain.playground_demos": [
            metadata.EntryPoint(
                name="official",
                value="embodichain.extensions.playground._demos:DEMO_PRESETS",
                group="embodichain.playground_demos",
            )
        ],
    }

    def fake_entry_points(*, group: str | None = None) -> list[Any]:
        if group is None:
            return [ep for group_eps in entries.values() for ep in group_eps]
        return list(entries.get(group, ()))

    rr._robot_specs.cache_clear()
    pr.clear_policy_registry_cache()
    pr._MANUAL_SPECS.clear()
    sr.clear_scene_registry_cache()
    sr._MANUAL_SPECS.clear()
    dr.clear_demo_registry_cache()
    dr._MANUAL_SPECS.clear()

    for mod in (rr, pr, sr, dr):
        monkeypatch.setattr(mod.metadata, "entry_points", fake_entry_points)
    yield
    dr._MANUAL_SPECS.clear()
    dr.clear_demo_registry_cache()
    sr._MANUAL_SPECS.clear()
    sr.clear_scene_registry_cache()
    pr._MANUAL_SPECS.clear()
    pr.clear_policy_registry_cache()
    rr._robot_specs.cache_clear()


def test_official_demo_presets_validate_against_registries(
    isolated_all_registries: None,
) -> None:
    """Every official demo preset references valid IDs and passes preflight validation."""
    demos = dr.list_demo_specs()
    demo_ids = {demo.demo_id for demo in demos}
    assert {
        "rp1-carry-walk",
        "rp1-carry-step",
        "microduck-basketball",
        "kitchen-workcell-preview",
        "cabinet-workcell-preview",
        "tabletop-four-bases-layout",
    } <= demo_ids

    for demo in demos:
        result = dr.validate_demo_preset(demo)
        assert result.valid, (demo.demo_id, result.reasons)
        assert result.invalidated_assumptions == ()


def test_demo_assumption_invalidation_rejects_modified_platform_height(
    isolated_all_registries: None,
) -> None:
    """Changing RP1 step-up platform height or payload invalidates the preset."""
    # Exact matching values remain valid.
    valid_check = dr.validate_demo_preset(
        "rp1-carry-step",
        scene_overrides={"platform_height_m": 0.48, "payload_mass_kg": 1.5},
        policy_overrides={"wrist_welds": True},
    )
    assert valid_check.valid
    assert valid_check.invalidated_assumptions == ()

    # Altered physical assumptions fail closed with actionable reasons.
    invalid_check = dr.validate_demo_preset(
        "rp1-carry-step",
        scene_overrides={"platform_height_m": 0.62, "payload_mass_kg": 2.5},
        policy_overrides={"wrist_welds": False},
    )
    assert not invalid_check.valid
    assert set(invalid_check.invalidated_assumptions) == {
        "platform_height_m",
        "payload_mass_kg",
        "wrist_welds",
    }
    assert any("platform_height_m" in reason for reason in invalid_check.reasons)

    # Unsupported backend or WebRTC mode on RP1 also fails closed.
    bad_mode = dr.validate_demo_preset(
        "rp1-carry-step", physics_backend="default", mode="web"
    )
    assert not bad_mode.valid
    assert len(bad_mode.reasons) >= 2


def test_demo_manifest_loading_and_invalid_bindings(
    tmp_path: Path,
    isolated_all_registries: None,
) -> None:
    """Demo manifests validate referenced scene/policy/robot bindings cleanly."""
    manifest = tmp_path / "custom_demo.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "demo_id": "custom-kitchen-demo",
                "title": "Custom Kitchen Demo",
                "description": "Local demo referencing kitchen-appliance-workcell.",
                "scene_id": "kitchen-appliance-workcell",
                "anchor": "robot_mount_front",
                "physics_backend": "newton",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    spec = dr.load_demo_manifest(manifest, register=True)
    assert dr.validate_demo_preset(spec).valid
    dr.unregister_demo_spec("custom-kitchen-demo")

    bad_manifest = tmp_path / "empty_demo.yaml"
    bad_manifest.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "demo_id": "missing-target",
                "title": "Missing Target",
                "description": "Neither scene_id nor policy_id declared.",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="at least one of scene_id or policy_id"):
        dr.load_demo_manifest(bad_manifest)


def test_demo_registry_case_insensitive_override_unloaded_and_mixed_rejection(
    isolated_all_registries: dict[str, list[Any]],
) -> None:
    """Demo registry enforces single case-insensitive keys, effective payload, and mixed-mode guard."""
    # Case-insensitive override replaces the prior entry so listing and lookup agree.
    orig = dr.get_demo_spec("rp1-carry-step")
    replacement = dr.DemoPresetSpec(
        demo_id="RP1-CARRY-STEP",
        title="Replaced RP1 Carry",
        description=orig.description,
        robot_id=orig.robot_id,
        policy_id=orig.policy_id,
        scenario=orig.scenario,
        physics_backend=orig.physics_backend,
        policy_overrides=orig.policy_overrides,
        assumptions=orig.assumptions,
    )
    dr.register_demo_spec(replacement, override=True)
    matching = [did for did in dr.list_demo_ids() if did.casefold() == "rp1-carry-step"]
    assert matching == ["RP1-CARRY-STEP"]
    assert dr.get_demo_spec("rp1-carry-step").title == "Replaced RP1 Carry"
    assert dr.get_demo_spec("RP1-CARRY-STEP").title == "Replaced RP1 Carry"

    # Both explicit payload_mass_kg=0 and unloaded=True invalidate the 1.5 kg assumption.
    zero_mass = dr.validate_demo_preset(
        "RP1-CARRY-STEP", policy_overrides={"payload_mass_kg": 0.0}
    )
    assert not zero_mass.valid
    assert "payload_mass_kg" in zero_mass.invalidated_assumptions

    unloaded = dr.validate_demo_preset(
        "RP1-CARRY-STEP", policy_overrides={"unloaded": True}
    )
    assert not unloaded.valid
    assert "payload_mass_kg" in unloaded.invalidated_assumptions

    # Mixed policy_id + scene_id / anchor presets fail closed until composition is supported.
    mixed = dr.DemoPresetSpec(
        demo_id="mixed-invalid-demo",
        title="Mixed Invalid Demo",
        description="Combines policy_id with scene_id and anchor.",
        robot_id="MicroDuck",
        policy_id="microduck-walking",
        scene_id="locomotion-terrain-course",
        anchor="robot_spawn_origin",
        physics_backend="newton",
    )
    mixed_check = dr.validate_demo_preset(mixed)
    assert not mixed_check.valid
    assert any(
        "combines policy" in r and "scene/anchor" in r for r in mixed_check.reasons
    )
