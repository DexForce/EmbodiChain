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

"""Tests for lightweight policy catalog discovery, compatibility, and manifests."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from embodichain import policy_registry as pr
from embodichain import robot_registry as rr

pytestmark = pytest.mark.no_sim


@pytest.fixture
def isolated_registries(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[dict[str, list[Any]]]:
    entries: dict[str, list[Any]] = {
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
    }
    rr._robot_specs.cache_clear()
    pr.clear_policy_registry_cache()
    pr._MANUAL_SPECS.clear()

    def fake_entry_points(*, group: str | None = None) -> list[Any]:
        if group is None:
            return [ep for group_eps in entries.values() for ep in group_eps]
        return list(entries.get(group, ()))

    monkeypatch.setattr(rr.metadata, "entry_points", fake_entry_points)
    monkeypatch.setattr(pr.metadata, "entry_points", fake_entry_points)
    yield entries
    pr._MANUAL_SPECS.clear()
    pr.clear_policy_registry_cache()
    rr._robot_specs.cache_clear()


def test_official_policy_catalog_matches_installed_robot_catalog(
    isolated_registries: dict[str, list[Any]],
) -> None:
    """Every official policy must bind to a valid robot, variant, control part, and DOF."""
    specs = pr.list_policy_specs()
    policy_ids = {spec.policy_id for spec in specs}
    assert {
        "dexforce-h1-motion-rwm-dexuni",
        "anymal-c-newton-velocity",
        "rp1-partymimic-sparse5",
    } <= policy_ids
    for prefix, robot_id in (
        ("g1", "UnitreeG1"),
        ("go1", "UnitreeGo1"),
        ("go2", "UnitreeGo2"),
        ("h1-2", "UnitreeH1_2"),
        ("anymal-c", "ANYmalC"),
        ("microduck", "MicroDuck"),
    ):
        for backend in ("default", "newton"):
            model = f"{prefix}-flat-ppo-{backend}"
            policy = pr.get_policy_spec(model)
            assert policy.artifacts.pretrained_model_id == model
            assert policy.robot.robot_id == robot_id
            assert policy.runtime.physics_backends == (backend,)
            assert policy.runtime.control_frequency_hz == 50
            assert policy.interface.kind == "velocity_command"

    robot_specs = rr._robot_specs()
    for spec in specs:
        assert spec.robot.robot_id in robot_specs, spec.policy_id
        compat = pr.check_robot_policy_compatibility(
            spec.robot.robot_id,
            spec.policy_id,
            variant=spec.robot.default_variant,
            physics_backend=spec.runtime.default_physics_backend,
        )
        assert compat.compatible, (spec.policy_id, compat.reasons)
        assert not compat.warnings, (spec.policy_id, compat.warnings)
        if spec.robot.variants is not None:
            for variant in spec.robot.variants:
                variant_compat = pr.check_robot_policy_compatibility(
                    spec.robot.robot_id, spec.policy_id, variant=variant
                )
                assert variant_compat.compatible, (
                    spec.policy_id,
                    variant,
                    variant_compat.reasons,
                )


def test_find_policies_for_robot_and_index(
    isolated_registries: dict[str, list[Any]],
) -> None:
    """Robot-centric discovery returns default policies first and indexes cleanly."""
    anymal = pr.find_policies_for_robot("ANYmalC")
    assert anymal[0].policy_id == "anymal-c-newton-velocity"
    assert anymal[0].default_for_robot is True

    g1 = pr.find_policies_for_robot("UnitreeG1", physics_backend="newton")
    assert [s.policy_id for s in g1] == ["g1-flat-ppo-newton", "g1-supermimic"]
    assert g1[1].interface.kind == "reference_clip"
    assert g1[1].runtime.control_frequency_hz == 50
    assert not g1[1].runtime.supports_session_attach
    default_backend = pr.find_policies_for_robot("UnitreeG1", physics_backend="default")
    assert [s.policy_id for s in default_backend] == ["g1-flat-ppo-default"]

    rp1_24 = pr.find_policies_for_robot("RoboPartyRP1", variant="24dof")
    assert rp1_24 == ()
    rp1_28 = pr.find_policies_for_robot("RoboPartyRP1", variant="28dof")
    assert [s.policy_id for s in rp1_28] == ["rp1-partymimic-sparse5", "rp1-xmimic-v2"]
    assert rp1_28[0].default_for_robot and not rp1_28[1].default_for_robot
    for variant in ("hand", "hand_fixed"):
        policies = pr.find_policies_for_robot("RoboPartyRP1", variant=variant)
        assert [spec.policy_id for spec in policies] == ["rp1-partymimic-sparse5"]

    duck = pr.find_policies_for_robot("MicroDuck")
    assert [p.policy_id for p in duck if p.default_for_robot] == ["microduck-walking"]
    assert {"microduck-roulade", "microduck-basketball", "microduck-jump"} <= {
        p.policy_id for p in duck
    }
    assert all(p.runtime.control_frequency_hz == 50 for p in duck)
    assert pr.get_policy_spec("microduck-basketball").runtime.sim_steps_per_control == 8

    index = pr.robot_policy_index(session_attachable=True)
    assert set(index) == {
        "ANYmalC",
        "UnitreeG1",
        "UnitreeGo1",
        "UnitreeGo2",
        "UnitreeH1_2",
        "MicroDuck",
    }
    for policies in pr.robot_policy_index().values():
        assert [p for p in policies if p.default_for_robot] == [policies[0]]


def test_compatibility_rejects_mismatched_robot_variant_and_physics(
    isolated_registries: dict[str, list[Any]],
) -> None:
    """Compatibility diagnostics report every blocking mismatch clearly."""
    wrong_robot = pr.check_robot_policy_compatibility(
        "UnitreeGo2", "g1-flat-ppo-newton"
    )
    assert not wrong_robot.compatible
    assert any("targets robot 'UnitreeG1'" in r for r in wrong_robot.reasons)

    wrong_backend = pr.check_robot_policy_compatibility(
        "UnitreeG1", "g1-flat-ppo-newton", physics_backend="default"
    )
    assert not wrong_backend.compatible
    assert any("physics backends" in r for r in wrong_backend.reasons)

    wrong_variant = pr.check_robot_policy_compatibility(
        "RoboPartyRP1", "rp1-partymimic-sparse5", variant="24dof"
    )
    assert not wrong_variant.compatible
    assert any("24dof" in r for r in wrong_variant.reasons)

    missing_part = pr.check_robot_policy_compatibility(
        "UnitreeG1",
        "g1-flat-ppo-newton",
        robot_cfg=SimpleNamespace(control_parts={"arm": ["j1"]}),
    )
    assert not missing_part.compatible
    assert any("control_parts" in r for r in missing_part.reasons)


def test_register_unregister_and_duplicate_rejection(
    isolated_registries: dict[str, list[Any]],
) -> None:
    """Programmatic registration validates schema and rejects accidental duplicates."""
    custom = {
        "policy_id": "custom-ur5-skill",
        "title": "Custom UR5 Skill",
        "description": "Custom test skill for UR5.",
        "family": "atomic_skill",
        "provider_path": "custom_pkg.provider:CustomProvider",
        "robot": {"robot_id": "ur5", "control_parts": ("arm",)},
        "runtime": {
            "physics_backends": ("default",),
            "default_physics_backend": "default",
            "physics_dt": 0.005,
            "sim_steps_per_control": 4,
            "supports_session_attach": True,
        },
        "interface": {
            "kind": "autonomous_skill",
            "execution_mode": "episodic",
            "roles": {"robot": "articulation", "object": "movable_object"},
            "commands": {"pick": {"skill": "pick_up", "goal": {"object": "$object"}}},
            "supports_dry_run": True,
            "supports_outcome": True,
        },
        "source": "custom",
    }
    registered = pr.register_policy_spec(custom)
    assert registered.policy_id == "custom-ur5-skill"
    assert registered.runtime.control_frequency_hz == pytest.approx(50.0)
    # Alias matching: querying URRobot with variant="ur5" matches policy targeting "ur5".
    found = pr.find_policies_for_robot("URRobot", variant="ur5")
    assert [s.policy_id for s in found] == ["custom-ur5-skill"]

    summary = registered.to_capability_summary(needs_prepare=False)
    assert summary["id"] == "custom-ur5-skill"
    assert summary["execution_mode"] == "episodic"
    assert summary["supports_dry_run"] is True
    assert summary["commands"] == {"pick": {"roles": ["object"]}}

    with pytest.raises(ValueError, match="already registered"):
        pr.register_policy_spec(custom)

    pr.unregister_policy_spec("custom-ur5-skill")
    with pytest.raises(ValueError, match="Unknown policy"):
        pr.get_policy_spec("custom-ur5-skill")


def test_load_policy_manifest_resolves_relative_paths(
    isolated_registries: dict[str, list[Any]], tmp_path: Path
) -> None:
    """YAML policy manifests resolve local model/checkpoint paths relative to the file."""
    manifest = tmp_path / "local_policy.yaml"
    manifest.write_text(
        """
schema_version: 1
policy_id: local-g1-walk
title: Local G1 Walk
description: Local test checkpoint
family: rl_bundle
provider_path: embodichain.extensions.models.policy._providers.rl_bundle:RLBundleProvider
robot:
  robot_id: UnitreeG1
  control_parts: [locomotion]
runtime:
  physics_backends: [newton]
  default_physics_backend: newton
  physics_dt: 0.005
  sim_steps_per_control: 4
provider_config:
  checkpoint: ./weights/policy.pt
  models:
    actor: ./weights/actor.onnx
""".strip(),
        encoding="utf-8",
    )
    spec = pr.load_policy_manifest(manifest, register=True)
    assert spec.source == "local"
    assert spec.provider_config["checkpoint"] == str(
        (tmp_path / "weights/policy.pt").resolve()
    )
    assert spec.provider_config["models"]["actor"] == str(
        (tmp_path / "weights/actor.onnx").resolve()
    )
    assert pr.get_policy_spec("local-g1-walk") == spec


def test_entry_point_discovery_ignores_foreign_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Foreign-group mocks on importlib.metadata.entry_points cannot pollute policies."""
    pr.clear_policy_registry_cache()
    foreign = SimpleNamespace(
        name="vendor",
        group="embodichain.robots",
        load=lambda: {"vendor.arm": {"class_path": "x:Y"}},
    )
    no_group = SimpleNamespace(
        name="vendor_no_group",
        load=lambda: {"vendor.arm": {"class_path": "x:Y"}},
    )
    monkeypatch.setattr(pr.metadata, "entry_points", lambda **_: [foreign, no_group])
    try:
        assert pr.list_policy_ids() == ()
    finally:
        pr.clear_policy_registry_cache()


def test_policy_registry_cold_import_keeps_runtime_modules_unloaded() -> None:
    """Discovering and inspecting policies must never import torch, dexsim, or lab."""
    root = Path(__file__).resolve().parents[1]
    script = """
import importlib.abc
import sys
from importlib import metadata

class RejectRuntimeImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (
            fullname in {"torch", "dexsim", "onnxruntime"}
            or fullname.startswith("embodichain.lab")
            or fullname.startswith("embodichain.data")
            or (
                fullname.startswith("embodichain.extensions.models.policy.")
                and fullname != "embodichain.extensions.models.policy._catalog"
            )
            or (
                fullname.startswith("embodichain.extensions.robots.")
                and fullname != "embodichain.extensions.robots._catalog"
            )
        ):
            raise AssertionError("Policy discovery imported runtime module: " + fullname)

sys.meta_path.insert(0, RejectRuntimeImports())
from embodichain import policy_registry as pr
from embodichain import robot_registry as rr

def eps(*, group=None):
    all_eps = [
        metadata.EntryPoint(
            name="official",
            value="embodichain.extensions.robots._catalog:ROBOT_CONFIGS",
            group="embodichain.robots",
        ),
        metadata.EntryPoint(
            name="official",
            value="embodichain.extensions.models.policy._catalog:POLICY_SPECS",
            group="embodichain.policies",
        ),
    ]
    return [ep for ep in all_eps if group is None or ep.group == group]

rr.metadata.entry_points = eps
pr.metadata.entry_points = eps
specs = pr.find_policies_for_robot("UnitreeG1")
assert [s.policy_id for s in specs] == ["g1-flat-ppo-newton", "g1-flat-ppo-default", "g1-supermimic"]
compat = pr.check_robot_policy_compatibility("UnitreeG1", "g1-flat-ppo-newton")
assert compat.compatible
index = pr.robot_policy_index()
assert {"ANYmalC", "RoboPartyRP1", "UnitreeG1"} <= set(index)
"""
    env = {"PYTHONPATH": f"{root}:{root / 'extensions' / 'src'}"}
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stderr == ""
