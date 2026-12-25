# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for Task Program CLI schema export, component listing, and init scaffolding."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from embodichain.cli.task_program import _inspect_deployment, main
from embodichain.lab.task_program.language.json_schema import (
    SCHEMA_KINDS,
    build_task_program_json_schema,
)
from embodichain.utils._yaml import safe_load_yaml

_REPO_ROOT = Path(__file__).parents[2]
_OFFICIAL_CONFIGS = _REPO_ROOT / "extensions/src/embodichain/extensions/tasks/configs"


@pytest.mark.parametrize("kind", SCHEMA_KINDS)
def test_exported_json_schema_is_valid_draft_2020_12(kind: str) -> None:
    schema = build_task_program_json_schema(kind)
    jsonschema.Draft202012Validator.check_schema(schema)


def test_json_schemas_validate_official_configs_and_reject_invalid_fields() -> None:
    sample_files = {
        "program": _OFFICIAL_CONFIGS
        / "tasks/manipulation/repeated_pick_place/task_program/program.yaml",
        "integration": _OFFICIAL_CONFIGS
        / "tasks/manipulation/repeated_pick_place/task_program/integration.yaml",
        "execution_policy": _OFFICIAL_CONFIGS
        / "components/execution_policies/open_loop.yaml",
        "deployment": _OFFICIAL_CONFIGS
        / "tasks/manipulation/repeated_pick_place/task.franka.yaml",
    }
    for kind, path in sample_files.items():
        validator = jsonschema.Draft202012Validator(
            build_task_program_json_schema(kind)
        )
        doc = safe_load_yaml(path.read_text(encoding="utf-8"))
        assert list(validator.iter_errors(doc)) == []

    program_validator = jsonschema.Draft202012Validator(
        build_task_program_json_schema("program")
    )
    assert list(
        program_validator.iter_errors(
            {"program_id": "bad", "program": [{"pick": {"object": "cube"}}], "speed": 1}
        )
    )


def test_cli_schema_and_list_components(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    schema_dir = tmp_path / "schemas"
    main(["schema", "--kind", "all", "--output", str(schema_dir)])
    for kind in SCHEMA_KINDS:
        schema_file = schema_dir / f"{kind}.schema.json"
        assert schema_file.is_file()
        loaded = json.loads(schema_file.read_text(encoding="utf-8"))
        assert loaded["$schema"] == "https://json-schema.org/draft/2020-12/schema"

    capsys.readouterr()
    main(["list-components", "--json"])
    inventory = json.loads(capsys.readouterr().out)
    embodiment_names = {item["name"] for item in inventory["embodiments"]}
    policy_names = {item["name"] for item in inventory["execution_policies"]}
    shorthand_names = {
        item["shorthand"] for item in inventory["calls"]["registered_shorthands"]
    }
    assert "franka_panda" in embodiment_names
    assert {"open_loop", "verified_ik", "verified_motion_gen"} <= policy_names
    assert {"slide", "park", "pour", "move_end_effector"} <= shorthand_names


def test_checked_in_json_schemas_match_generator() -> None:
    schema_dir = _REPO_ROOT / "schemas/task_program"
    for kind in SCHEMA_KINDS:
        path = schema_dir / f"{kind}.schema.json"
        assert path.is_file()
        assert json.loads(path.read_text(encoding="utf-8")) == (
            build_task_program_json_schema(kind)
        )


def test_init_single_file_and_split_preserve_fingerprints(tmp_path: Path) -> None:
    proto_dir = tmp_path / "single_proto"
    main(
        [
            "init",
            str(proto_dir),
            "--embodiment",
            "franka_panda",
            "--policy",
            "verified_ik",
            "--single-file",
        ]
    )
    deployment = proto_dir / "task.franka_panda.yaml"
    assert deployment.is_file()
    assert not (proto_dir / "task_program").exists()
    before = _inspect_deployment(deployment, explain=True)
    assert before["call_count"] == 2

    main(["split", str(deployment)])
    assert (proto_dir / "task_program" / "program.yaml").is_file()
    assert (proto_dir / "task_program" / "integration.yaml").is_file()
    after = _inspect_deployment(deployment, explain=True)
    assert after["program_fingerprint"] == before["program_fingerprint"]
    assert (
        after["resolved_configuration"]["runtime_presets"]
        == before["resolved_configuration"]["runtime_presets"]
    )


def test_inspect_graph_and_check_readiness(
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = _OFFICIAL_CONFIGS / "tasks/manipulation/open_drawer/task.franka.yaml"
    main(["inspect", str(target), "--graph", "mermaid", "--check-readiness", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["errors"] == []
    dep = report["deployments"][0]
    assert dep["graph"].startswith("flowchart TD")
    assert "simulation.articulation_link_slide" in dep["graph"]
    assert dep["readiness"]["requires_sampled_grasp_cache"] is True
    assert "precompute-grasp-cache" in dep["readiness"]["prepare_command"]

    main(["inspect", str(target), "--graph", "ascii"])
    ascii_out = capsys.readouterr().out
    assert "Program Graph:" in ascii_out
    assert "simulation.articulation_link_slide" in ascii_out


def test_migrate_cli_dry_run_check_and_write_roundtrip(tmp_path: Path) -> None:
    import yaml

    env_path = (
        _OFFICIAL_CONFIGS / "tasks/manipulation/repeated_pick_place/envs/default.yaml"
    )
    tp_dir = tmp_path / "task_program"
    tp_dir.mkdir(parents=True)
    (tp_dir / "program.yaml").write_text(
        yaml.safe_dump(
            {
                "program_id": "legacy_demo",
                "targets": {
                    "drop": {
                        "kind": "pose",
                        "frame": "world",
                        "position": [-0.4, 0.1, 0.05],
                        "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                    }
                },
                "program": {
                    "kind": "sequence",
                    "items": [
                        {
                            "kind": "invoke",
                            "call": {"kind": "pick", "object": "cube"},
                        },
                        {
                            "kind": "invoke",
                            "call": {
                                "kind": "place",
                                "object": "cube",
                                "at": {"kind": "target_ref", "target": "drop"},
                            },
                        },
                    ],
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (tp_dir / "integration.yaml").write_text(
        yaml.safe_dump(
            {
                "integration_id": "legacy_demo_integration",
                "program_id": "legacy_demo",
                "requires": {
                    "scene_contract": "legacy_scene",
                    "embodiment_contract": "single_arm_parallel_gripper",
                },
                "scene_binding": {
                    "contract_id": "legacy_scene",
                    "registry_id": "legacy_demo_scene",
                    "rigid_objects": [
                        {
                            "entity_id": "cube",
                            "simulation_uid": "cube",
                            "dynamics": "dynamic",
                            "affordances": [
                                {"entity_id": "cube_grasp", "kind": "antipodal_grasp"}
                            ],
                        }
                    ],
                },
                "profile": {
                    "defaults": {
                        "pick_up": {"primary": "primary_manipulator"},
                        "place": {"primary": "primary_manipulator"},
                    },
                    "skill_options": {
                        "pick": {"kind": "pick_up"},
                        "place": {"kind": "place"},
                    },
                    "effect_monitors": {},
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    deploy = tmp_path / "task.franka.yaml"
    deploy.write_text(
        yaml.safe_dump(
            {
                "id": "LegacyMigrateTest-v1",
                "environment": {"component": str(env_path.resolve())},
                "embodiment": {
                    "component": str(
                        (
                            _OFFICIAL_CONFIGS
                            / "components/embodiments/franka_panda.yaml"
                        ).resolve()
                    )
                },
                "task_program": {
                    "program": "task_program/program.yaml",
                    "integration": "task_program/integration.yaml",
                    "execution_policy": str(
                        (
                            _OFFICIAL_CONFIGS
                            / "components/execution_policies/open_loop.yaml"
                        ).resolve()
                    ),
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    before = _inspect_deployment(deploy, explain=True)
    with pytest.raises(SystemExit) as exc:
        main(["migrate", str(tmp_path), "--check"])
    assert exc.value.code == 1

    main(["migrate", str(tmp_path), "--write"])
    after = _inspect_deployment(deploy, explain=True)
    assert after["program_fingerprint"] == before["program_fingerprint"]
    migrated_integ = safe_load_yaml((tp_dir / "integration.yaml").read_text())
    rigid = migrated_integ["scene_binding"]["rigid_objects"][0]
    assert "simulation_uid" not in rigid
    assert rigid["affordances"] == [
        {"entity_id": "cube_grasp", "kind": "antipodal_grasp"}
    ]
    assert "profile" not in migrated_integ
    main(["migrate", str(tmp_path), "--check"])


def test_run_task_auto_prepare_grasp_cache_flag_invokes_preparer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import embodichain.lab.gym.envs.task_program._grasp_preparation as prep_mod
    import embodichain.lab.scripts.run_task as run_task

    calls: list[tuple[str, str | None]] = []

    def fake_prepare(gym_config: str, physics: str | None = None):
        calls.append((gym_config, physics))
        return iter(())

    monkeypatch.setattr(prep_mod, "prepare_deployment_grasps", fake_prepare)
    monkeypatch.setattr(run_task, "_run_task_expansion", lambda *a, **kw: False)
    monkeypatch.setattr(run_task, "_run_gym_task", lambda *a, **kw: None)

    run_task.cli(
        [
            "--gym_config",
            "dummy_task.yaml",
            "--physics",
            "newton",
            "--auto-prepare-grasp-cache",
        ]
    )
    assert calls == [("dummy_task.yaml", "newton")]

    # Preview mode skips grasp-cache precomputation.
    calls.clear()
    run_task.cli(
        [
            "--gym_config",
            "dummy_task.yaml",
            "--preview",
            "--auto-prepare-grasp-cache",
        ]
    )
    assert calls == []


def test_cli_init_scaffolds_standalone_and_existing_env_deployments(
    tmp_path: Path,
) -> None:
    standalone_dir = tmp_path / "my_pick_place"
    main(
        [
            "init",
            str(standalone_dir),
            "--embodiment",
            "franka_panda",
            "--policy",
            "open_loop",
            "--with-schema",
        ]
    )
    deployment = standalone_dir / "task.franka_panda.yaml"
    assert deployment.is_file()
    assert (standalone_dir / "schemas" / "program.schema.json").is_file()
    summary = _inspect_deployment(deployment, explain=True)
    assert summary["environment_id"] == "MyPickPlace-FrankaPanda-v1"
    assert summary["call_count"] == 2

    # Generated files must validate against the exported JSON Schemas.
    for kind, rel_path in (
        ("deployment", "task.franka_panda.yaml"),
        ("program", "task_program/program.yaml"),
        ("integration", "task_program/integration.yaml"),
    ):
        validator = jsonschema.Draft202012Validator(
            build_task_program_json_schema(kind)
        )
        doc = safe_load_yaml((standalone_dir / rel_path).read_text(encoding="utf-8"))
        assert list(validator.iter_errors(doc)) == []

    # Binding an existing official env.yaml with a dual-arm robot + verified policy.
    bound_dir = tmp_path / "bound_dual_arm"
    existing_env = (
        _OFFICIAL_CONFIGS / "tasks/manipulation/repeated_pick_place/envs/default.yaml"
    )
    main(
        [
            "init",
            str(bound_dir),
            "--env",
            str(existing_env),
            "--embodiment",
            "dual_ur5_dh_pgi_140_80",
            "--policy",
            "verified_motion_gen",
        ]
    )
    bound_deployment = bound_dir / "task.dual_ur5_dh_pgi_140_80.yaml"
    bound_summary = _inspect_deployment(bound_deployment, explain=True)
    assert bound_summary["physics"] == "default"
    assert (
        bound_summary["resolved_configuration"]["runtime_presets"][0][
            "effect_assurance"
        ]["value"]
        == "verified"
    )
