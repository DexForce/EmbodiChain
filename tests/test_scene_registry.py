# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for lightweight scene catalog discovery, compatibility, and manifests."""

from __future__ import annotations

import math
import subprocess
import sys
from collections.abc import Iterator
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest
import yaml

from embodichain import scene_registry as sr

pytestmark = pytest.mark.no_sim


@pytest.fixture
def isolated_scene_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[dict[str, list[Any]]]:
    entries: dict[str, list[Any]] = {
        "embodichain.scenes": [
            metadata.EntryPoint(
                name="official",
                value="embodichain.extensions.scenes._catalog:SCENE_SPECS",
                group="embodichain.scenes",
            )
        ],
    }
    sr.clear_scene_registry_cache()
    sr._MANUAL_SPECS.clear()

    def fake_entry_points(*, group: str | None = None) -> list[Any]:
        if group is None:
            return [ep for group_eps in entries.values() for ep in group_eps]
        return list(entries.get(group, ()))

    monkeypatch.setattr(sr.metadata, "entry_points", fake_entry_points)
    yield entries
    sr._MANUAL_SPECS.clear()
    sr.clear_scene_registry_cache()


def test_official_scene_catalog_metadata_and_invariants(
    isolated_scene_registry: dict[str, list[Any]],
) -> None:
    """Every official scene declares Z-up metres, valid anchors, and independent evidence."""
    specs = sr.list_scene_specs()
    scene_ids = {spec.scene_id for spec in specs}
    assert {
        "robocasa-kitchen",
        "industrial-assembly-workbench",
        "locomotion-terrain-course",
        "kitchen-appliance-workcell",
        "cabinet-storage-workcell",
        "tabletop-four-bases",
        "demo-studio",
        "wood-lab",
        "industrial-workshop",
        "clean-lab",
        "g1-rough-terrains",
        "robosplatter-office-gs",
        "discoverse-lab3-gs",
        "robosimgs-tabletop-gs",
    } <= scene_ids

    for spec in specs:
        assert spec.runtime.coordinate_frame == "Z-up"
        assert spec.runtime.units == "m"
        assert spec.runtime.default_physics_backend in spec.runtime.physics_backends
        for anchor in spec.anchors:
            norm_sq = sum(v * v for v in anchor.quat_xyzw)
            assert math.isclose(norm_sq, 1.0, abs_tol=1e-4)
            mat = anchor.to_matrix()
            assert len(mat) == 4 and all(len(row) == 4 for row in mat)
        if spec.runtime.visual_only:
            assert not spec.is_interactive()
            assert all(not entity.has_collider for entity in spec.entities)

    kitchen = sr.get_scene_spec("kitchen-appliance-workcell")
    assert kitchen.is_interactive()
    assert kitchen.has_articulations()
    assert {
        "robot_mount_front",
        "robot_mount_mobile",
        "microwave_front",
        "drawer_front",
    } <= set(kitchen.anchor_map())
    assert {"microwave", "cabinet_drawer", "coffee_cup"} <= set(kitchen.entity_map())


def test_scene_filtering_and_compatibility_rejection(
    isolated_scene_registry: dict[str, list[Any]],
) -> None:
    """Filters and compatibility checks reject incompatible scene pairings cleanly."""
    interactive_ids = {s.scene_id for s in sr.list_scene_specs(interactive=True)}
    assert interactive_ids == {
        "cabinet-storage-workcell",
        "industrial-assembly-workbench",
        "kitchen-appliance-workcell",
        "robocasa-kitchen",
        "tabletop-four-bases",
    }

    visual_ids = {s.scene_id for s in sr.list_scene_specs(visual_only=True)}
    assert visual_ids == {
        "discoverse-lab3-gs",
        "robosimgs-tabletop-gs",
        "robosplatter-office-gs",
    }

    gs_compat = sr.check_scene_compatibility(
        "robosplatter-office-gs",
        require_physical=True,
        require_articulated=True,
        mode="viser",
    )
    assert not gs_compat.compatible
    assert any("visual-only" in reason for reason in gs_compat.reasons)
    assert any("no articulated entities" in reason for reason in gs_compat.reasons)
    assert any("mode 'viser'" in reason for reason in gs_compat.reasons)

    terrain_compat = sr.check_scene_compatibility(
        "g1-rough-terrains",
        physics_backend="default",
        required_anchors=("missing_anchor",),
        required_roles=("appliance",),
    )
    assert not terrain_compat.compatible
    assert any("not 'default'" in reason for reason in terrain_compat.reasons)
    assert any("missing_anchor" in reason for reason in terrain_compat.reasons)
    assert any("appliance" in reason for reason in terrain_compat.reasons)

    kitchen_compat = sr.check_scene_compatibility(
        "kitchen-appliance-workcell",
        physics_backend="newton",
        require_physical=True,
        require_articulated=True,
        required_anchors=("robot_mount_front",),
        required_roles=("appliance", "storage"),
        mode="headless",
    )
    assert kitchen_compat.compatible
    assert kitchen_compat.reasons == ()


def test_scene_manifest_loading_and_validation_errors(
    tmp_path: Path,
    isolated_scene_registry: dict[str, list[Any]],
) -> None:
    """Local YAML manifests resolve relative paths and reject schema violations."""
    usd_file = tmp_path / "assets" / "room.usda"
    usd_file.parent.mkdir(parents=True)
    usd_file.write_text("#usda 1.0\n", encoding="utf-8")

    manifest_path = tmp_path / "local_room.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "scene_id": "local-test-room",
                "title": "Local Test Room",
                "description": "Manifest-backed scene.",
                "kind": "usd",
                "provider_path": "embodichain.extensions.scenes._providers:UsdDataSceneProvider",
                "runtime": {
                    "physics_backends": ["newton"],
                    "default_physics_backend": "newton",
                },
                "anchors": [
                    {
                        "name": "robot_mount",
                        "pos": [0.0, 0.0, 0.0],
                        "rot_euler_xyz_deg": [0.0, 0.0, 90.0],
                        "role": "robot_mount",
                    }
                ],
                "artifacts": {
                    "entry_path": "./assets/room.usda",
                    "source": "local-test",
                    "license": "Apache-2.0",
                },
                "provider_config": {"usd_file": "./assets/room.usda"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    spec = sr.load_scene_manifest(manifest_path, register=True)
    assert spec.scene_id == "local-test-room"
    assert spec.artifacts.entry_path == str(usd_file.resolve())
    assert spec.provider_config["usd_file"] == str(usd_file.resolve())
    assert sr.get_scene_spec("local-test-room").scene_id == "local-test-room"
    sr.unregister_scene_spec("local-test-room")

    bad_visual = tmp_path / "bad_visual.yaml"
    bad_visual.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "scene_id": "bad-visual",
                "title": "Bad Visual",
                "description": "Invalid collider on visual-only scene.",
                "kind": "usd",
                "provider_path": "pkg.mod:Provider",
                "runtime": {"visual_only": True},
                "entities": [
                    {"uid": "floor", "kind": "static_collider", "has_collider": True}
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cannot declare colliders"):
        sr.load_scene_manifest(bad_visual)


def test_scene_and_demo_cold_discovery_keeps_runtime_unloaded() -> None:
    """Scene and demo discovery must not import torch, dexsim, open3d, data, or lab."""
    root = Path(__file__).resolve().parents[1]
    script = """
import importlib.abc
import sys
from importlib import metadata

class RejectRuntimeImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (
            fullname in {"torch", "dexsim", "onnxruntime", "open3d"}
            or fullname.startswith("embodichain.lab")
            or fullname.startswith("embodichain.data")
            or (
                fullname.startswith("embodichain.extensions.scenes.")
                and fullname != "embodichain.extensions.scenes._catalog"
            )
            or (
                fullname.startswith("embodichain.extensions.playground.")
                and fullname != "embodichain.extensions.playground._demos"
            )
            or (
                fullname.startswith("embodichain.extensions.models.policy.")
                and fullname != "embodichain.extensions.models.policy._catalog"
            )
            or (
                fullname.startswith("embodichain.extensions.robots.")
                and fullname != "embodichain.extensions.robots._catalog"
            )
        ):
            raise AssertionError("Cold discovery imported runtime module: " + fullname)

sys.meta_path.insert(0, RejectRuntimeImports())
_EPS = [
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
    metadata.EntryPoint(
        name="official",
        value="embodichain.extensions.scenes._catalog:SCENE_SPECS",
        group="embodichain.scenes",
    ),
    metadata.EntryPoint(
        name="official",
        value="embodichain.extensions.playground._demos:DEMO_PRESETS",
        group="embodichain.playground_demos",
    ),
]
metadata.entry_points = lambda *, group=None: (
    _EPS if group is None else [ep for ep in _EPS if ep.group == group]
)

from embodichain import scene_registry as sr
from embodichain import demo_registry as dr
from embodichain.cli.main import main

assert "kitchen-appliance-workcell" in sr.list_scene_ids()
assert "rp1-carry-step" in dr.list_demo_ids()
assert dr.validate_demo_preset("rp1-carry-step").valid
main(["playground", "scene", "list", "--interactive", "--json"])
main(["list-scene", "--visual-only"])
main(["playground", "scene", "info", "kitchen-appliance-workcell", "--no-cache-check"])
main(["playground", "demo", "list", "--json"])
main(["playground", "demo", "info", "rp1-carry-step"])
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
    assert "kitchen-appliance-workcell" in result.stdout
    assert "rp1-carry-step" in result.stdout
    assert result.stderr == ""


def test_scene_params_fingerprint_anchor_euler_and_extended_compatibility(
    isolated_scene_registry: dict[str, list[Any]],
) -> None:
    """SceneParamSpec validation, fingerprints, anchor Euler conversion, and extended checks."""
    assembly = sr.get_scene_spec("industrial-assembly-workbench")
    resolved = sr.validate_scene_params(
        assembly, {"hole_shape": "hex", "clearance_mm": 1.5, "part_count": 3}
    )
    assert resolved["hole_shape"] == "hex"
    assert resolved["clearance_mm"] == pytest.approx(1.5)
    assert resolved["part_count"] == 3
    assert resolved["include_drawer"] is True

    with pytest.raises(ValueError, match="Unknown parameter"):
        sr.validate_scene_params(assembly, {"bogus_param": 1})
    with pytest.raises(ValueError, match="must be one of"):
        sr.validate_scene_params(assembly, {"hole_shape": "triangle"})
    with pytest.raises(ValueError, match="exceeds maximum"):
        sr.validate_scene_params(assembly, {"clearance_mm": 25.0})

    fp_a = assembly.fingerprint(params={"hole_shape": "round"}, seed=0)
    fp_a_repeat = assembly.fingerprint(params={"hole_shape": "round"}, seed=0)
    fp_b = assembly.fingerprint(params={"hole_shape": "hex"}, seed=0)
    fp_c = assembly.fingerprint(params={"hole_shape": "round"}, seed=7)
    assert fp_a == fp_a_repeat
    assert fp_a != fp_b
    assert fp_a != fp_c

    mount = assembly.anchor_map()["robot_mount_front"]
    euler = mount.to_euler_xyz_deg()
    assert euler == pytest.approx((0.0, 0.0, 90.0), abs=1e-3)

    bad_pack = sr.check_scene_compatibility(
        assembly,
        presentation_pack="nonexistent-pack",
        expansion_preset="nonexistent-preset",
        params={"hole_shape": "bad-shape"},
    )
    assert not bad_pack.compatible
    assert any("presentation pack" in r for r in bad_pack.reasons)
    assert any("expansion preset" in r for r in bad_pack.reasons)
    assert any("hole_shape" in r for r in bad_pack.reasons)


def test_extensions_scenes_runtime_providers_never_import_policy_or_playground() -> (
    None
):
    """Importing official scene providers must remain isolated from policy/playground/tasks."""
    import os

    root = Path(__file__).resolve().parents[1]
    script = """
import importlib.abc
import sys
from importlib import metadata

class RejectForbiddenDeps(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith((
            "embodichain.lab.policy",
            "embodichain.extensions.playground",
            "embodichain.extensions.tasks",
        )):
            raise AssertionError("extensions.scenes imported forbidden module: " + fullname)

sys.meta_path.insert(0, RejectForbiddenDeps())
_ORIG_EPS = metadata.entry_points
_SCENE_EP = metadata.EntryPoint(
    name="official",
    value="embodichain.extensions.scenes._catalog:SCENE_SPECS",
    group="embodichain.scenes",
)

def _patched_entry_points(*, group=None):
    if group == "embodichain.scenes":
        return metadata.EntryPoints([_SCENE_EP])
    if group is None:
        return metadata.EntryPoints([*_ORIG_EPS(), _SCENE_EP])
    return _ORIG_EPS(group=group)

metadata.entry_points = _patched_entry_points

from embodichain.scene_registry import get_scene_spec
from embodichain.lab.sim.scene.provider import resolve_scene_provider

for sid in (
    "robocasa-kitchen",
    "industrial-assembly-workbench",
    "locomotion-terrain-course",
    "kitchen-appliance-workcell",
    "cabinet-storage-workcell",
    "tabletop-four-bases",
    "demo-studio",
):
    prov = resolve_scene_provider(get_scene_spec(sid))
    assert prov is not None
"""
    env = {
        **os.environ,
        "PYTHONPATH": f"{root}:{root / 'extensions' / 'src'}",
    }
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (
        result.returncode == 0
    ), f"Subprocess failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    assert result.stderr == ""


def test_scene_registry_case_insensitive_override_replaces_existing_key(
    isolated_scene_registry: dict[str, list[Any]],
) -> None:
    """Case-insensitive override replaces the prior key so listing and lookup agree."""
    original = sr.get_scene_spec("demo-studio")
    replacement = sr.SceneSpec(
        scene_id="DEMO-STUDIO",
        title="Replaced Demo Studio",
        description=original.description,
        kind=original.kind,
        provider_path=original.provider_path,
        runtime=original.runtime,
        anchors=original.anchors,
        entities=original.entities,
        artifacts=original.artifacts,
    )
    sr.register_scene_spec(replacement, override=True)

    matching_ids = [
        sid for sid in sr.list_scene_ids() if sid.casefold() == "demo-studio"
    ]
    assert matching_ids == ["DEMO-STUDIO"]
    assert sr.get_scene_spec("demo-studio").title == "Replaced Demo Studio"
    assert sr.get_scene_spec("DEMO-STUDIO").title == "Replaced Demo Studio"


def test_scene_compatibility_tracks_parameter_conditional_entities(
    isolated_scene_registry: dict[str, list[Any]],
) -> None:
    """Structural compatibility evaluates entities active for the selected params."""
    with_drawer = sr.check_scene_compatibility(
        "industrial-assembly-workbench",
        params={"include_drawer": True},
        require_articulated=True,
        required_roles=["storage"],
    )
    assert with_drawer.compatible

    without_drawer = sr.check_scene_compatibility(
        "industrial-assembly-workbench",
        params={"include_drawer": False},
        require_articulated=True,
        required_roles=["storage"],
    )
    assert not without_drawer.compatible
    assert any("no articulated entities" in r for r in without_drawer.reasons)
    assert any("storage" in r for r in without_drawer.reasons)
