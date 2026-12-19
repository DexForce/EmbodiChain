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

"""Production-loader coverage for asset-bound Task Program deployments."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest
import yaml
import trimesh

from embodichain.data.asset_catalog import (
    AssetDescriptor,
    AssetQuery,
    Bounds3D,
    ExplicitAssetProvider,
    PreparationContext,
)
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils._component_composition import _resolve_gym_components
from embodichain.lab.task_program.integrations.asset_materialization import (
    MaterializedAssetDeployment,
    load_asset_requirements_from_deployment,
    materialize_asset_deployment,
    validate_materialized_deployment,
)
from embodichain.lab.task_program.semantics.asset_matching import resolve_asset_set
from embodichain.lab.task_program.semantics.asset_requirements import (
    AssetRequirements,
    AssetRoleRequirement,
    AssetRelationRequirement,
)

ROOT = Path(__file__).resolve().parents[4]
CONFIGS = ROOT / "extensions/src/embodichain/extensions/tasks/configs"
TASK = CONFIGS / "tasks/manipulation/repeated_pick_place"


def _write(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


@pytest.fixture
def deployment(tmp_path: Path):
    template = tmp_path / "template"
    template.mkdir()
    task = yaml.safe_load((TASK / "task.ur5.yaml").read_text())
    task.pop("expansion", None)
    task["id"] = "AssetMaterializationTest-v0"
    task["environment"] = {"component": "env.yaml"}
    task["embodiment"]["component"] = str(
        CONFIGS / "components/embodiments/ur5_dh_pgi_140_80.yaml"
    )
    task["task_program"] = {
        "program": "program.yaml",
        "integration": "integration.yaml",
        "execution_policy": str(
            CONFIGS / "components/execution_policies/trajectory_open_loop.yaml"
        ),
    }
    env = yaml.safe_load((TASK / "envs/default.yaml").read_text())
    env["env"]["dataset"] = {}
    target = deepcopy(env["simulation"]["rigid_object"][0])
    target.update(uid="platform", body_type="static", init_pos=[0.3, 0, 0.05])
    target["shape"]["size"] = [0.3, 0.3, 0.1]
    env["simulation"]["background"].append(target)
    integration = yaml.safe_load((TASK / "task_program/integration.yaml").read_text())
    integration["scene_binding"]["rigid_objects"].append(
        {
            "entity_id": "platform",
            "simulation_uid": "platform",
            "dynamics": "static",
            "semantic_type": "platform",
            "affordances": [
                {
                    "kind": "support_surface",
                    "entity_id": "platform_top",
                    "native_name": "top",
                }
            ],
        }
    )
    program = {
        "program_id": integration["program_id"],
        "instruction": "Place the cube on the platform.",
        "targets": {},
        "program": {
            "kind": "sequence",
            "items": [
                {
                    "kind": "segment",
                    "name": "pick",
                    "steps": {
                        "kind": "invoke",
                        "call": {"kind": "pick", "object": "cube"},
                    },
                },
                {
                    "kind": "segment",
                    "name": "place",
                    "steps": {
                        "kind": "invoke",
                        "call": {
                            "kind": "place",
                            "object": "cube",
                            "on": "platform_top",
                        },
                    },
                },
            ],
        },
    }
    requirements = AssetRequirements(
        roles={
            "source": AssetRoleRequirement(
                "cube", AssetQuery(category="cube", capabilities=("antipodal_grasp",))
            ),
            "target": AssetRoleRequirement(
                "platform",
                AssetQuery(category="platform", capabilities=("support_surface",)),
            ),
        },
        relations=(AssetRelationRequirement("supported_by", "source", "target"),),
    )
    integration["asset_requirements"] = requirements.to_dict()
    for name, data in (
        ("task", task),
        ("env", env),
        ("integration", integration),
        ("program", program),
    ):
        _write(template / f"{name}.yaml", data)
    prepared = {}
    for index, (role, category, extents, capabilities) in enumerate(
        (
            ("source", "cube", (0.06, 0.06, 0.08), ("antipodal_grasp",)),
            ("target", "platform", (0.3, 0.3, 0.12), ("support_surface",)),
        )
    ):
        folder = tmp_path / role
        folder.mkdir()
        mesh = folder / "model.obj"
        trimesh.creation.box(extents=extents).export(mesh)
        lower = tuple(-size / 2 for size in extents)
        upper = tuple(size / 2 for size in extents)
        descriptor = AssetDescriptor(
            asset_id=category,
            category=category,
            capabilities=capabilities,
            bounds_m=Bounds3D(lower, upper),
            support_region=(
                Bounds3D((-0.15, -0.15, 0.06), (0.15, 0.15, 0.06))
                if role == "target"
                else None
            ),
            normalized=True,
        )
        (folder / "asset.catalog.json").write_text(
            json.dumps({"descriptor": descriptor.to_dict(), "visual_path": "model.obj"})
        )
        provider = ExplicitAssetProvider([folder])
        candidate = provider.candidates(AssetQuery(), limit=1)[0]
        prepared[role] = [
            provider.materialize(
                candidate, context=PreparationContext(str(tmp_path / "cache"))
            )
        ]
    resolved = resolve_asset_set(requirements, prepared)
    return template / "task.yaml", requirements, resolved


@pytest.mark.parametrize("with_overrides", (False, True))
@pytest.mark.parametrize("uid_mode", ("omitted", "same", "different"))
def test_materialized_deployment_uses_production_loader_and_fresh_geometry(
    deployment, tmp_path, with_overrides, uid_mode
):
    source, requirements, resolved = deployment
    uid = "native_cube" if uid_mode == "different" else "cube"
    integration_path = source.parent / "integration.yaml"
    integration = yaml.safe_load(integration_path.read_text())
    cube = integration["scene_binding"]["rigid_objects"][0]
    if uid_mode == "omitted":
        cube.pop("simulation_uid", None)
    else:
        cube["simulation_uid"] = uid
    _write(integration_path, integration)
    env_path = source.parent / "env.yaml"
    env = yaml.safe_load(env_path.read_text())
    env["simulation"]["rigid_object"][0]["uid"] = uid
    _write(env_path, env)
    if with_overrides:
        program_path = source.parent / "program.yaml"
        program = yaml.safe_load(program_path.read_text())
        program["program"]["items"][0]["validators"] = [
            {"kind": "object_lifted", "object": "cube", "minimum_lift": 0.03}
        ]
        _write(program_path, program)
        task = yaml.safe_load(source.read_text())
        task["task_program"]["program"] = {
            "component": "program.yaml",
            "overrides": {
                "validators": {"pick": {"object_lifted": {"minimum_lift": 0.04}}}
            },
        }
        task["task_program"]["integration"] = {
            "component": "integration.yaml",
            "overrides": {
                "profile": {"skill_options": {"pick": {"lift_height": 0.08}}}
            },
        }
        task["task_program"]["execution_policy"] = {
            "component": task["task_program"]["execution_policy"],
            "overrides": {
                "motion": {"sample_count": 73, "velocity_limit": 0.15},
                "recovery": {"skill_timeout": 111.0},
            },
        }
        _write(source, task)
    assert (
        load_asset_requirements_from_deployment(source).to_dict()
        == requirements.to_dict()
    )
    original = source.read_bytes()
    result = materialize_asset_deployment(
        source, requirements, resolved, output_dir=tmp_path / "out"
    )
    config = yaml.safe_load(result.deployment_path.read_text())
    loaded = config_to_cfg(config, source_path=result.deployment_path)
    assert loaded is not None
    assert source.read_bytes() == original
    policy = yaml.safe_load((result.deployment_path.parent / "policy.yaml").read_text())
    assert config["task_program"]["execution_policy"] == "policy.yaml"
    assert policy["motion"]["sample_count"] == (73 if with_overrides else 40)
    assert policy["motion"]["strategy"] == "ik_interp"
    if with_overrides:
        assert policy["motion"]["velocity_limit"] == 0.15
        assert policy["recovery"]["skill_timeout"] == 111.0
        program_path = result.deployment_path.parent / config["task_program"]["program"]
        program = yaml.safe_load(program_path.read_text())
        assert program["program"]["items"][0]["validators"][0]["minimum_lift"] == 0.04
    assert config["physics"] == "default"
    assert config["rigid_object"][0]["uid"] == uid
    assert config["id"] != yaml.safe_load(source.read_text())["id"]
    assert config["rigid_object"][0]["init_pos"][2] == pytest.approx(0.04)
    assert config["rigid_object"][0]["shape"]["fpath"].startswith("./assets/")
    integration = yaml.safe_load(
        (result.deployment_path.parent / "integration.yaml").read_text()
    )
    assert integration["scene_binding"]["rigid_objects"][0]["entity_id"] == "cube"
    if with_overrides:
        assert integration["profile"]["skill_options"]["pick"]["lift_height"] == 0.08
    target = integration["scene_binding"]["rigid_objects"][1]["affordances"][0]
    assert target["object_target_pose"][11] == pytest.approx(0.10)
    assert target["object_target_frame"] == "parent"
    assert (
        load_asset_requirements_from_deployment(result.deployment_path).to_dict()
        == requirements.to_dict()
    )
    validate_materialized_deployment(result)


@pytest.mark.parametrize("invalid_uid", (None, "", 42))
def test_materialization_rejects_explicit_invalid_uid(
    deployment, tmp_path, invalid_uid
):
    source, requirements, resolved = deployment
    path = source.parent / "integration.yaml"
    integration = yaml.safe_load(path.read_text())
    integration["scene_binding"]["rigid_objects"][0]["simulation_uid"] = invalid_uid
    _write(path, integration)
    with pytest.raises(ValueError, match="simulation_uid must be a non-empty string"):
        materialize_asset_deployment(
            source, requirements, resolved, output_dir=tmp_path / "out"
        )


def test_materialized_files_can_move_and_detect_tampering(deployment, tmp_path):
    source, requirements, resolved = deployment
    result = materialize_asset_deployment(
        source, requirements, resolved, output_dir=tmp_path / "original"
    )
    moved = tmp_path / "relocated"
    shutil.move(result.deployment_path.parent, moved)
    restored = MaterializedAssetDeployment(
        moved / "task.yaml",
        resolved.set_id,
        moved / "assets.manifest.json",
        result.manifest_sha256,
    )
    validate_materialized_deployment(restored)
    config_to_cfg(
        yaml.safe_load(restored.deployment_path.read_text()),
        source_path=restored.deployment_path,
    )
    config = _resolve_gym_components(
        yaml.safe_load(restored.deployment_path.read_text()), base_dir=moved
    ).config
    assert Path(config["rigid_object"][0]["shape"]["fpath"]).is_relative_to(moved)
    (moved / "program.yaml").write_text("changed")
    with pytest.raises(ValueError, match="Materialized file changed"):
        validate_materialized_deployment(restored)


@pytest.mark.parametrize(
    "invalid",
    [
        "fixed_grasp",
        "local_axis",
        "absolute_target",
        "ambiguous_support",
        "pick_open_fraction",
        "pick_object_to_eef",
        "receive_object_to_eef",
    ],
)
def test_materialization_rejects_unadapted_calibration(deployment, tmp_path, invalid):
    source, requirements, resolved = deployment
    integration_path = source.parent / "integration.yaml"
    integration = yaml.safe_load(integration_path.read_text())
    if invalid == "fixed_grasp":
        integration["profile"]["skill_options"]["pick"]["fixed_object_to_eef"] = [
            1.0
        ] * 16
    elif invalid == "local_axis":
        integration["scene_binding"]["rigid_objects"][0]["affordances"][0][
            "internal_axis"
        ] = [0, 0, 1]
    elif invalid == "pick_open_fraction":
        integration["scene_binding"]["rigid_objects"][0]["affordances"][0][
            invalid
        ] = 0.4
    elif invalid in {"pick_object_to_eef", "receive_object_to_eef"}:
        integration["scene_binding"]["rigid_objects"][0]["affordances"][0][invalid] = [
            1,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            1,
        ]
    elif invalid == "ambiguous_support":
        integration["scene_binding"]["rigid_objects"][1]["affordances"].append(
            {
                "kind": "support_surface",
                "entity_id": "second_top",
                "native_name": "second",
            }
        )
    else:
        program_path = source.parent / "program.yaml"
        program = yaml.safe_load(program_path.read_text())
        call = program["program"]["items"][1]["steps"]["call"]
        call.pop("on")
        call["at"] = {
            "kind": "pose",
            "position": [0, 0, 0.1],
            "quaternion_xyzw": [0, 0, 0, 1],
        }
        _write(program_path, program)
    _write(integration_path, integration)
    with pytest.raises(
        ValueError, match=invalid if invalid.endswith("_to_eef") else None
    ):
        materialize_asset_deployment(
            source, requirements, resolved, output_dir=tmp_path / "out"
        )
    assert not (tmp_path / "out").exists()


def test_invalid_asset_requirements_rejected_by_production_composition(deployment):
    source, _, _ = deployment
    path = source.parent / "integration.yaml"
    integration = yaml.safe_load(path.read_text())
    integration["asset_requirements"]["unexpected"] = True
    _write(path, integration)
    with pytest.raises(ValueError, match="[Uu]nknown|unsupported"):
        config_to_cfg(yaml.safe_load(source.read_text()), source_path=source)


def test_explicit_local_mesh_paths_use_component_owner_and_preserve_data_ids(
    tmp_path, monkeypatch
):
    owner = tmp_path / "component"
    owner.mkdir()
    (owner / "mesh.obj").write_text("owner")
    shadow = tmp_path / "cwd"
    shadow.mkdir()
    (shadow / "mesh.obj").write_text("shadow")
    monkeypatch.chdir(shadow)
    _write(
        owner / "env.yaml",
        {
            "environment_id": "relative",
            "physics": "default",
            "env": {},
            "simulation": {
                "rigid_object": [
                    {
                        "uid": "local",
                        "shape": {"shape_type": "Mesh", "fpath": "./mesh.obj"},
                    },
                    {
                        "uid": "packaged",
                        "shape": {"shape_type": "Mesh", "fpath": "Dataset/mesh.obj"},
                    },
                ]
            },
        },
    )
    payload = {
        "id": "RelativeAssets-v0",
        "environment": {"component": "component/env.yaml"},
    }
    resolved = _resolve_gym_components(payload, base_dir=tmp_path).config
    assert resolved["rigid_object"][0]["shape"]["fpath"] == str(owner / "mesh.obj")
    assert resolved["rigid_object"][1]["shape"]["fpath"] == "Dataset/mesh.obj"


def test_nested_prepared_package_dependencies_are_bundled(deployment, tmp_path):
    source, requirements, resolved = deployment
    original = resolved.assets["source"]
    package = tmp_path / "nested"
    (package / "meshes").mkdir(parents=True)
    (package / "textures").mkdir()
    mesh = package / "meshes/model.obj"
    mesh.write_text(
        "mtllib ../textures/material.mtl\n" + Path(original.visual_path).read_text()
    )
    (package / "textures/material.mtl").write_text("newmtl paint\n")
    (package / "asset.catalog.json").write_text(
        json.dumps(
            {
                "descriptor": original.descriptor.to_dict(),
                "visual_path": "meshes/model.obj",
            }
        )
    )
    provider = ExplicitAssetProvider([package])
    asset = provider.materialize(
        provider.candidates(AssetQuery(), limit=1)[0],
        context=PreparationContext(str(tmp_path / "cache")),
    )
    replacement = resolve_asset_set(
        requirements,
        {"source": [asset], "target": [resolved.assets["target"]]},
    )
    result = materialize_asset_deployment(
        source, requirements, replacement, output_dir=tmp_path / "out"
    )
    root = result.deployment_path.parent / "assets" / asset.content_sha256
    assert (root / "meshes/model.obj").is_file()
    assert (root / "textures/material.mtl").is_file()
    validate_materialized_deployment(result)


def test_replacing_target_only_cannot_keep_stale_placement(deployment, tmp_path):
    source, requirements, resolved = deployment
    target_only = AssetRequirements({"target": requirements.roles["target"]})
    integration_path = source.parent / "integration.yaml"
    integration = yaml.safe_load(integration_path.read_text())
    integration["asset_requirements"] = target_only.to_dict()
    _write(integration_path, integration)
    selected = resolve_asset_set(target_only, {"target": [resolved.assets["target"]]})
    with pytest.raises(ValueError, match="source/target pair"):
        materialize_asset_deployment(
            source, target_only, selected, output_dir=tmp_path / "out"
        )


def test_placement_relation_cannot_bind_a_different_source(deployment, tmp_path):
    source, requirements, resolved = deployment
    program_path = source.parent / "program.yaml"
    program = yaml.safe_load(program_path.read_text())
    program["program"]["items"][1]["steps"]["call"]["object"] = "unmatched_source"
    _write(program_path, program)
    with pytest.raises(ValueError, match="source/target pair"):
        materialize_asset_deployment(
            source, requirements, resolved, output_dir=tmp_path / "out"
        )


def test_mutated_prepared_asset_rejected_before_configuration(deployment, tmp_path):
    source, requirements, resolved = deployment
    Path(resolved.assets["source"].visual_path).write_text("stale bytes")
    with pytest.raises(ValueError, match="files changed"):
        materialize_asset_deployment(
            source, requirements, resolved, output_dir=tmp_path / "out"
        )
    assert not (tmp_path / "out").exists()


def test_local_robot_resources_use_embodiment_owner(tmp_path, monkeypatch):
    owner = tmp_path / "robots"
    owner.mkdir()
    (owner / "robot.urdf").write_text("<robot name='local' />")
    _write(
        owner / "embodiment.yaml",
        {
            "embodiment_id": "local_robot",
            "simulation": {"uid": "robot", "urdf_cfg": {"fpath": "./robot.urdf"}},
            "sensor": [],
        },
    )
    monkeypatch.chdir(tmp_path)
    resolved = _resolve_gym_components(
        {
            "id": "LocalRobot-v0",
            "embodiment": {"component": "robots/embodiment.yaml"},
        },
        base_dir=tmp_path,
    ).config
    assert resolved["robot"]["urdf_cfg"]["fpath"] == str(owner / "robot.urdf")


def test_geometry_calibrated_expansion_requires_a_separate_template(
    deployment, tmp_path
):
    source, requirements, resolved = deployment
    raw = yaml.safe_load(source.read_text())
    raw["expansion"] = {"config": "old_geometry.yaml"}
    _write(source, raw)
    with pytest.raises(ValueError, match="expansion profiles"):
        materialize_asset_deployment(
            source, requirements, resolved, output_dir=tmp_path / "out"
        )


@pytest.mark.parametrize("target", ["platform", "platform_alias", "top_alias"])
def test_object_or_alias_placement_targets_use_adapted_affordance(
    deployment, tmp_path, target
):
    source, requirements, resolved = deployment
    integration_path = source.parent / "integration.yaml"
    integration = yaml.safe_load(integration_path.read_text())
    platform = integration["scene_binding"]["rigid_objects"][1]
    platform["aliases"] = ["platform_alias"]
    platform["affordances"][0]["aliases"] = ["top_alias"]
    _write(integration_path, integration)
    program_path = source.parent / "program.yaml"
    program = yaml.safe_load(program_path.read_text())
    program["program"]["items"][1]["steps"]["call"]["on"] = target
    _write(program_path, program)
    result = materialize_asset_deployment(
        source, requirements, resolved, output_dir=tmp_path / "out"
    )
    validate_materialized_deployment(result)


def test_object_target_only_replacement_requires_relation(deployment, tmp_path):
    source, requirements, resolved = deployment
    target_only = AssetRequirements({"target": requirements.roles["target"]})
    integration_path = source.parent / "integration.yaml"
    integration = yaml.safe_load(integration_path.read_text())
    integration["asset_requirements"] = target_only.to_dict()
    _write(integration_path, integration)
    program_path = source.parent / "program.yaml"
    program = yaml.safe_load(program_path.read_text())
    program["program"]["items"][1]["steps"]["call"]["on"] = "platform"
    _write(program_path, program)
    selected = resolve_asset_set(target_only, {"target": [resolved.assets["target"]]})
    with pytest.raises(ValueError, match="source/target pair"):
        materialize_asset_deployment(
            source, target_only, selected, output_dir=tmp_path / "out"
        )


def test_authoritative_local_pose_is_rejected(deployment, tmp_path):
    source, requirements, resolved = deployment
    env_path = source.parent / "env.yaml"
    env = yaml.safe_load(env_path.read_text())
    env["simulation"]["rigid_object"][0]["init_local_pose"] = [1.0] * 16
    _write(env_path, env)
    with pytest.raises(ValueError, match="init_local_pose"):
        materialize_asset_deployment(
            source, requirements, resolved, output_dir=tmp_path / "out"
        )


@pytest.mark.parametrize("change", ["empty_files", "bad_digest", "asset_metadata"])
def test_manifest_inventory_and_provenance_are_validated_without_optional_digest(
    deployment, tmp_path, change
):
    source, requirements, resolved = deployment
    result = materialize_asset_deployment(
        source, requirements, resolved, output_dir=tmp_path / "out"
    )
    manifest = json.loads(result.manifest_path.read_text())
    if change == "empty_files":
        manifest["files"] = {}
    elif change == "bad_digest":
        manifest["files"]["task.yaml"] = "not-a-hash"
    else:
        manifest["resolved_assets"]["assets"]["source"]["descriptor"][
            "category"
        ] = "changed"
    result.manifest_path.write_text(json.dumps(manifest))
    reconstructed = MaterializedAssetDeployment(
        result.deployment_path, result.asset_set_id, result.manifest_path
    )
    with pytest.raises(ValueError):
        validate_materialized_deployment(reconstructed)


def test_packaged_asset_id_is_not_shadowed_during_bundling(
    deployment, tmp_path, monkeypatch
):
    from embodichain.data import get_data_path

    source, requirements, resolved = deployment
    shadow = source.parent / "Dataset"
    shadow.mkdir()
    (shadow / "mesh.obj").write_text("shadow")
    data_root = tmp_path / "dataset_cache"
    (data_root / "Dataset").mkdir(parents=True)
    shutil.copy2(resolved.assets["source"].visual_path, data_root / "Dataset/mesh.obj")
    monkeypatch.setattr(
        "embodichain.data.get_data_path",
        lambda path: (
            str(data_root / path) if path == "Dataset/mesh.obj" else get_data_path(path)
        ),
    )
    env_path = source.parent / "env.yaml"
    env = yaml.safe_load(env_path.read_text())
    env["simulation"]["background"].append(
        {
            "uid": "backdrop",
            "body_type": "static",
            "shape": {"shape_type": "Mesh", "fpath": "Dataset/mesh.obj"},
        }
    )
    _write(env_path, env)
    result = materialize_asset_deployment(
        source, requirements, resolved, output_dir=tmp_path / "out"
    )
    config = yaml.safe_load(result.deployment_path.read_text())
    assert config["background"][1]["shape"]["fpath"] == "Dataset/mesh.obj"


def test_generated_asset_path_cannot_be_shadowed_by_the_template(deployment, tmp_path):
    source, requirements, resolved = deployment
    asset = resolved.assets["source"]
    shadow = source.parent / "assets" / asset.content_sha256 / "model.obj"
    shadow.parent.mkdir(parents=True)
    trimesh.creation.box(extents=(0.02, 0.02, 0.02)).export(shadow)
    result = materialize_asset_deployment(
        source, requirements, resolved, output_dir=tmp_path / "out"
    )
    config = _resolve_gym_components(
        yaml.safe_load(result.deployment_path.read_text()),
        base_dir=result.deployment_path.parent,
    ).config
    consumed = Path(config["rigid_object"][0]["shape"]["fpath"])
    assert consumed.read_bytes() == Path(asset.visual_path).read_bytes()
    validate_materialized_deployment(result)


def _local_backdrop(source, folder):
    folder.mkdir()
    mesh = folder / "model.obj"
    trimesh.creation.box(extents=(0.2, 0.2, 0.2)).export(mesh)
    env_path = source.parent / "env.yaml"
    env = yaml.safe_load(env_path.read_text())
    env["simulation"]["background"].append(
        {
            "uid": "backdrop",
            "body_type": "static",
            "shape": {"shape_type": "Mesh", "fpath": str(mesh)},
        }
    )
    _write(env_path, env)
    return mesh


def test_materialized_tcp_symmetry_reaches_generator_and_changes_identity(
    deployment, tmp_path
):
    from embodichain.lab.gym.utils.registration import get_env_spec

    source, requirements, resolved = deployment
    task = yaml.safe_load(source.read_text())
    identities = []
    for mode in ("none", "z_roll_180"):
        task["task_program"]["tcp_symmetry"] = mode
        _write(source, task)
        result = materialize_asset_deployment(
            source, requirements, resolved, output_dir=tmp_path / mode
        )
        config = yaml.safe_load(result.deployment_path.read_text())
        config_to_cfg(config, source_path=result.deployment_path)
        factory = get_env_spec(
            config["id"]
        ).task_program_adapter_factory.delegate._grasp_pose_generator_factories["eef"]
        assert factory().validated_labels.tcp_symmetry == mode
        identities.append(config["id"])
    assert identities[0] != identities[1]


def test_local_resource_content_changes_the_deployment_identity(deployment, tmp_path):
    source, requirements, resolved = deployment
    mesh = _local_backdrop(source, tmp_path / "resource")
    before = materialize_asset_deployment(
        source, requirements, resolved, output_dir=tmp_path / "before"
    )
    trimesh.creation.box(extents=(0.4, 0.4, 0.4)).export(mesh)
    after = materialize_asset_deployment(
        source, requirements, resolved, output_dir=tmp_path / "after"
    )
    identities = []
    for artifact in (before, after):
        task = yaml.safe_load(artifact.deployment_path.read_text())
        integration = yaml.safe_load(
            (artifact.deployment_path.parent / "integration.yaml").read_text()
        )
        identities.append(
            (
                task["id"],
                integration["integration_id"],
                integration["scene_binding"]["registry_id"],
            )
        )
    assert all(left != right for left, right in zip(*identities))


def test_local_mesh_bundles_only_dependencies_and_has_a_portable_identity(
    deployment, tmp_path
):
    source, requirements, resolved = deployment
    mesh = _local_backdrop(source, tmp_path / "resource")
    mesh.write_text("mtllib material.mtl\n" + mesh.read_text())
    (mesh.parent / "material.mtl").write_text("newmtl paint\nmap_Kd paint.png\n")
    (mesh.parent / "paint.png").write_bytes(b"texture bytes")
    (mesh.parent / "unrelated.bin").write_bytes(b"not part of the model")
    before = materialize_asset_deployment(
        source, requirements, resolved, output_dir=tmp_path / "before"
    )
    resources = before.deployment_path.parent / "resources"
    assert {path.name for path in resources.rglob("*") if path.is_file()} == {
        "model.obj",
        "material.mtl",
        "paint.png",
    }
    relocated = tmp_path / "relocated_resource"
    shutil.copytree(mesh.parent, relocated)
    env_path = source.parent / "env.yaml"
    env = yaml.safe_load(env_path.read_text())
    env["simulation"]["background"][-1]["shape"]["fpath"] = str(relocated / mesh.name)
    _write(env_path, env)
    after = materialize_asset_deployment(
        source, requirements, resolved, output_dir=tmp_path / "after"
    )
    assert (
        yaml.safe_load(before.deployment_path.read_text())["id"]
        == yaml.safe_load(after.deployment_path.read_text())["id"]
    )


def test_background_body_type_uses_the_production_static_default(deployment, tmp_path):
    source, requirements, resolved = deployment
    env_path = source.parent / "env.yaml"
    env = yaml.safe_load(env_path.read_text())
    env["simulation"]["background"][0].pop("body_type")
    _write(env_path, env)
    result = materialize_asset_deployment(
        source, requirements, resolved, output_dir=tmp_path / "out"
    )
    validate_materialized_deployment(result)


@pytest.mark.parametrize("missing", ["asset", "local_resource", "texture"])
def test_digest_free_validation_requires_the_complete_resource_inventory(
    deployment, tmp_path, missing
):
    source, requirements, resolved = deployment
    mesh = _local_backdrop(source, tmp_path / "resource")
    mesh.write_text("mtllib material.mtl\n" + mesh.read_text())
    (mesh.parent / "material.mtl").write_text("newmtl paint\nmap_Kd paint.png\n")
    (mesh.parent / "paint.png").write_bytes(b"texture bytes")
    result = materialize_asset_deployment(
        source, requirements, resolved, output_dir=tmp_path / "out"
    )
    manifest = json.loads(result.manifest_path.read_text())
    if missing == "asset":
        relative = f"assets/{resolved.assets['source'].content_sha256}/model.obj"
    else:
        name = "model.obj" if missing == "local_resource" else "paint.png"
        relative = next(
            key
            for key in manifest["files"]
            if key.startswith("resources/") and key.endswith("/" + name)
        )
    manifest["files"].pop(relative)
    result.manifest_path.write_text(json.dumps(manifest))
    restored = MaterializedAssetDeployment(
        result.deployment_path, result.asset_set_id, result.manifest_path
    )
    with pytest.raises(ValueError):
        validate_materialized_deployment(restored)


def test_local_robot_bundling_preserves_nested_dependencies_only(tmp_path):
    from embodichain.lab.task_program.integrations.asset_materialization import (
        _bundle_local_paths,
    )

    package = tmp_path / "robot"
    (package / "meshes").mkdir(parents=True)
    (package / "textures").mkdir()
    (package / "robot.urdf").write_text(
        '<robot name="local"><link name="base"><visual><geometry>'
        '<mesh filename="meshes/model.obj"/>'
        "</geometry></visual></link></robot>"
    )
    (package / "meshes/model.obj").write_text("mtllib ../textures/material.mtl\n")
    (package / "textures/material.mtl").write_text("newmtl paint\nmap_Kd paint.png\n")
    (package / "textures/paint.png").write_bytes(b"texture bytes")
    (package / "unrelated.bin").write_bytes(b"not a dependency")
    output = tmp_path / "out"
    config = {"urdf_path": str(package / "robot.urdf")}
    _bundle_local_paths(config, tmp_path / "task.yaml", output)
    bundled = output / Path(config["urdf_path"]).parent
    assert {
        path.relative_to(bundled).as_posix()
        for path in bundled.rglob("*")
        if path.is_file()
    } == {
        "robot.urdf",
        "meshes/model.obj",
        "textures/material.mtl",
        "textures/paint.png",
    }


@pytest.fixture
def replacement(deployment, tmp_path, monkeypatch, request):
    """Real packaged configurations with a narrow fake native replacement port."""
    from types import SimpleNamespace
    from unittest.mock import Mock
    import torch

    from embodichain.lab.task_program.integrations.configured import (
        _ConfiguredTaskProgramAdapterFactory,
    )

    source, requirements, resolved = deployment
    environment_path = source.parent / "env.yaml"
    environment = yaml.safe_load(environment_path.read_text())
    environment["env"]["events"] = {}
    environment["simulation"]["background"].append(
        {
            "uid": "fixed_table",
            "shape": {"shape_type": "Cube", "size": [1, 1, 0.1]},
            "body_type": "static",
            "init_pos": [0, 0, -0.1],
        }
    )
    _write(environment_path, environment)
    if getattr(request, "param", False):
        task = yaml.safe_load(source.read_text())
        task["objective"] = {"component": "objective.yaml"}
        _write(source, task)
        _write(
            source.parent / "objective.yaml",
            {
                "type": "ordered_stable_regions",
                "object_uid": "cube",
                "regions": [{"name": "goal", "lower": [-1, -1, 0], "upper": [1, 1, 1]}],
                "hold_seconds": 0.01,
                "max_linear_speed": 1.0,
                "max_angular_speed": 1.0,
            },
        )
    artifact = materialize_asset_deployment(
        source, requirements, resolved, output_dir=tmp_path / "replacement"
    )
    cfg = config_to_cfg(
        yaml.safe_load(artifact.deployment_path.read_text()),
        source_path=artifact.deployment_path,
    )

    def body(config):
        pose = torch.eye(4).unsqueeze(0)
        pose[:, :3, 3] = torch.tensor(config.init_pos)
        return SimpleNamespace(
            cfg=config,
            body_data=SimpleNamespace(
                lin_vel=torch.zeros(1, 3), ang_vel=torch.zeros(1, 3)
            ),
            get_local_pose=lambda to_matrix=False: (
                pose
                if to_matrix
                else torch.cat(
                    (pose[:, :3, 3], torch.tensor([[0.0, 0.0, 0.0, 1.0]])), dim=1
                )
            ),
        )

    bodies = {obj.uid: body(obj) for obj in (*cfg.rigid_object, *cfg.background)}
    sim = SimpleNamespace(
        get_rigid_object=lambda uid: bodies[uid], asset_uids=list(bodies)
    )

    def replace(configs):
        for config in configs:
            bodies[config.uid] = body(config)
        return [bodies[config.uid] for config in configs]

    sim.replace_rigid_objects = Mock(side_effect=replace)
    env = SimpleNamespace(
        num_envs=1,
        cfg=cfg,
        sim=sim,
        robot=object(),
        sensors={"camera": object()},
        event_manager=object(),
        _task_program_adapter=object(),
        _active_task_program_bridge=object(),
        _demo_episode_metadata=[{}],
        _traj_steps=torch.zeros(1, dtype=torch.long),
        _demo_steps=torch.zeros(1, dtype=torch.long),
        device=torch.device("cpu"),
        step_dt=0.01,
    )
    adapters = []

    def create_adapter(factory, target):
        adapter = SimpleNamespace(
            registration=factory.registration, environment=target, objects=dict(bodies)
        )
        adapters.append(adapter)
        return adapter

    monkeypatch.setattr(
        _ConfiguredTaskProgramAdapterFactory, "create_adapter", create_adapter
    )
    return SimpleNamespace(env=env, artifact=artifact, bodies=bodies, adapters=adapters)


def test_prepared_replacement_uses_existing_event_and_preserves_other_instances(
    replacement,
):
    from embodichain.lab.gym.envs.managers import FunctorCfg
    from embodichain.lab.gym.envs.managers.events import replace_assets_from_group

    env = replacement.env
    initial_robot, initial_camera, initial_events = (
        env.robot,
        env.sensors["camera"],
        env.event_manager,
    )
    old_objects = dict(replacement.bodies)
    previous_adapter = env._task_program_adapter
    term = replace_assets_from_group(
        FunctorCfg(params={"deployment": replacement.artifact}), env
    )
    term(env, [0], deployment=replacement.artifact)
    assert [cfg.uid for cfg in env.sim.replace_rigid_objects.call_args.args[0]] == [
        "cube",
        "platform",
    ]
    assert env.sim.replace_rigid_objects.call_count == 1
    assert all(
        replacement.bodies[uid] is not old_objects[uid] for uid in ("cube", "platform")
    )
    assert all(
        replacement.bodies[uid] is value
        for uid, value in old_objects.items()
        if uid not in {"cube", "platform"}
    )
    assert env.robot is initial_robot and env.sensors["camera"] is initial_camera
    assert env.event_manager is initial_events
    assert env._task_program_adapter is not previous_adapter
    assert replacement.adapters == [env._task_program_adapter]
    assert env._task_program_adapter.objects["cube"] is replacement.bodies["cube"]
    assert env._active_task_program_bridge is None
    assert (
        env._asset_generalization_manifest["asset_set_id"]
        == replacement.artifact.asset_set_id
    )


@pytest.mark.parametrize(
    "change", ["robot", "physics", "unselected", "uids", "control"]
)
def test_prepared_replacement_rejects_changed_environment_before_mutation(
    replacement, change
):
    from embodichain.lab.gym.envs._asset_replacement import _apply_asset_deployment

    env = replacement.env
    if change == "robot":
        env.cfg.robot.uid = "another_robot"
    elif change == "physics":
        env.cfg.sim_cfg.physics_cfg.gravity = (0, 0, -1)
    elif change == "unselected":
        unselected = next(obj for obj in env.cfg.background if obj.uid != "platform")
        unselected.init_pos = [1, 2, 3]
    elif change == "uids":
        env.cfg.background.pop()
    else:
        env.cfg.target_control_frequency = 123
    old_adapter = env._task_program_adapter
    with pytest.raises(ValueError, match="cannot change|preserve"):
        _apply_asset_deployment(env, replacement.artifact)
    env.sim.replace_rigid_objects.assert_not_called()
    assert env._task_program_adapter is old_adapter
    assert replacement.adapters == []


def test_prepared_replacement_propagates_native_failure_without_installing_new_binding(
    replacement,
):
    from embodichain.lab.gym.envs._asset_replacement import _apply_asset_deployment

    old = replacement.env._task_program_adapter
    failure = RuntimeError("native prepare failed")
    replacement.env.sim.replace_rigid_objects.side_effect = failure
    with pytest.raises(RuntimeError) as caught:
        _apply_asset_deployment(replacement.env, replacement.artifact)
    assert caught.value is failure
    assert replacement.env._task_program_adapter is old
    assert not hasattr(replacement.env, "_asset_generalization_manifest")


def test_prepared_replacement_refreshes_provenance_without_restarting_recorders(
    replacement,
):
    from types import SimpleNamespace
    from embodichain.lab.gym.envs._asset_replacement import _apply_asset_deployment
    from embodichain.data_pipeline.recording import stable_config_hash

    env = replacement.env
    env._recording_provenance = {"config_hash": "stale"}
    env._recording_run_uuid = "same-session"
    recorder = SimpleNamespace(
        _recording_provenance={"config_hash": "stale"}, curr_episode=5
    )
    env.dataset_manager = SimpleNamespace(
        _mode_functor_cfgs={"save": [SimpleNamespace(func=recorder)]}
    )
    _apply_asset_deployment(env, replacement.artifact)
    expected = stable_config_hash(env.cfg)
    assert env._recording_provenance["config_hash"] == expected
    assert env._demo_episode_metadata[0]["config_hash"] == expected
    assert recorder._recording_provenance["config_hash"] == expected
    assert env._recording_run_uuid == "same-session" and recorder.curr_episode == 5


@pytest.mark.parametrize("replacement", [True], indirect=True)
def test_prepared_replacement_rebinds_independent_objective_without_changing_criteria(
    replacement,
):
    from embodichain.lab.gym.envs._asset_replacement import _apply_asset_deployment
    from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv

    env = replacement.env
    EmbodiedEnv._initialize_physical_objective(env)
    objective = env.physical_objective
    old_body = env._physical_objective_object
    _apply_asset_deployment(env, replacement.artifact)
    assert env.physical_objective is objective
    assert env._physical_objective_object is env.sim.get_rigid_object("cube")
    assert env._physical_objective_object is not old_body
    EmbodiedEnv._update_physical_objective(env)


def test_affected_cached_event_rebinds_in_same_manager(replacement):
    from types import SimpleNamespace
    from embodichain.lab.gym.envs._asset_replacement import _refresh_manager_bindings
    from embodichain.lab.gym.envs.managers import Functor
    from embodichain.lab.gym.envs.managers.cfg import EventCfg, SceneEntityCfg
    from embodichain.lab.gym.envs.managers.event_manager import EventManager

    class CachedEvent(Functor):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.body = env.sim.get_rigid_object(cfg.params["entity_cfg"].uid)

        def __call__(self, env, env_ids, entity_cfg):
            env.observed_body = self.body

    env = replacement.env
    declaration = {
        "cached": EventCfg(
            func=CachedEvent, params={"entity_cfg": SceneEntityCfg(uid="cube")}
        )
    }
    manager = EventManager(declaration, env)
    env.event_manager = manager
    current = manager.get_functor_cfg("cached")
    old_term = current.func
    env.sim.replace_rigid_objects([env.cfg.rigid_object[0]])
    _refresh_manager_bindings(env, SimpleNamespace(events=declaration), {"cube"})
    assert manager.get_functor_cfg("cached") is current
    assert current.func is not old_term
    manager.apply("reset", env_ids=[0])
    assert env.observed_body is env.sim.get_rigid_object("cube")
    assert env.observed_body is not old_term.body


@pytest.mark.parametrize(
    "active", ["_scene_expansion_attempt_active", "_traj_steps", "_demo_steps"]
)
def test_prepared_replacement_requires_cleared_episode(replacement, active):
    import torch
    from embodichain.lab.gym.envs._asset_replacement import _apply_asset_deployment

    setattr(
        replacement.env, active, True if active.endswith("active") else torch.ones(1)
    )
    with pytest.raises(RuntimeError, match="episode"):
        _apply_asset_deployment(replacement.env, replacement.artifact)
    replacement.env.sim.replace_rigid_objects.assert_not_called()


def test_prepared_replacement_tampering_prevents_native_mutation(replacement):
    from embodichain.lab.gym.envs._asset_replacement import _apply_asset_deployment

    replacement.artifact.deployment_path.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        _apply_asset_deployment(replacement.env, replacement.artifact)
    replacement.env.sim.replace_rigid_objects.assert_not_called()


def test_materialized_deployment_keeps_named_evaluation_component(deployment, tmp_path):
    from embodichain.lab.gym.utils.registration import get_env_spec

    source, requirements, resolved = deployment
    config = yaml.safe_load(source.read_text())
    config["evaluation"] = {"component": "rules.yaml"}
    _write(source, config)
    program_path = source.parent / "program.yaml"
    program = yaml.safe_load(program_path.read_text())
    program["program"]["items"][1]["validators"] = [
        {"kind": "condition", "ref": "placed"}
    ]
    _write(program_path, program)
    component = {
        "graph": {
            "roots": ["placed"],
            "rules": {
                "placed": {
                    "kind": "near_target",
                    "bindings": {
                        "position": "rigid_objects/cube/pose",
                        "target": "rigid_objects/platform/pose",
                    },
                    "params": {"tolerance": 0.15},
                },
            },
        },
    }
    _write(source.parent / "rules.yaml", component)
    first = materialize_asset_deployment(
        source, requirements, resolved, output_dir=tmp_path / "first"
    )
    selected = yaml.safe_load(first.deployment_path.read_text())
    component_path = first.deployment_path.parent / selected["evaluation"]["component"]
    assert yaml.safe_load(component_path.read_text()) == component
    first_rule = get_env_spec(
        selected["id"]
    ).task_program_registration.evaluation_conditions["placed"]
    assert first_rule.required_fields == (
        "rigid_objects/cube/pose",
        "rigid_objects/platform/pose",
    )
    validate_materialized_deployment(first)

    component["graph"]["rules"]["placed"]["params"]["tolerance"] = 0.25
    _write(source.parent / "rules.yaml", component)
    second = materialize_asset_deployment(
        source, requirements, resolved, output_dir=tmp_path / "second"
    )
    assert yaml.safe_load(second.deployment_path.read_text())["id"] != selected["id"]


def test_requirements_lookup_does_not_resolve_runtime_assets(deployment, monkeypatch):
    source, requirements, _ = deployment
    path = source.parent / "integration.yaml"
    integration = yaml.safe_load(path.read_text())
    integration["runtime_services"] = {
        "nominal_motion_sources": [
            {
                "provider_id": "real2sim",
                "prototype_manifest": {
                    "asset": "Real2SimCarton",
                    "path": "inputs/measured/0/prototype.json",
                },
            }
        ]
    }
    _write(path, integration)
    task = yaml.safe_load(source.read_text())
    task["task_program"]["integration"] = {
        "component": "integration.yaml",
        "overrides": {"profile": {"skill_options": {"pick": {"lift_height": 0.08}}}},
    }
    _write(source, task)

    def offline(*args, **kwargs):
        raise AssertionError("Role-contract lookup must not load runtime assets")

    monkeypatch.setattr("embodichain.data._references._resolve_data_reference", offline)
    assert (
        load_asset_requirements_from_deployment(source).to_dict()
        == requirements.to_dict()
    )


@pytest.mark.parametrize("reference_mode", ["registry", "local", "absolute", "home"])
def test_materialized_demo_references_survive_relocation(
    deployment, tmp_path, monkeypatch, reference_mode
):
    import numpy as np
    from types import SimpleNamespace
    import embodichain.data as data
    from embodichain.data_pipeline.real2sim import (
        RobotDemonstration,
        DemoSkillSpec,
        DemoSkillPhase,
        DemoSkillConstraint,
        JointSpec,
        build_demo_skill,
        save_demo_skill,
    )

    source, requirements, resolved = deployment
    cache = tmp_path / "cache_a"
    artifact = build_demo_skill(
        RobotDemonstration(
            "teleop",
            "1",
            "specialized",
            ("a",),
            ("rad",),
            np.zeros((6, 1)),
            np.arange(6) * 0.02,
            "s",
            "a" * 64,
            "b" * 64,
        ),
        DemoSkillSpec(
            asset_id="task.trace",
            instruction="Trace",
            phases=(DemoSkillPhase("continuous", 0, 6),),
            constraints=(DemoSkillConstraint("done", "metric", "terminal"),),
        ),
        joints=(JointSpec("a", "revolute"),),
        control_dt=0.02,
    )
    manifest = save_demo_skill(artifact, cache / "skill")
    reference = {"asset": "ReviewDemo", "path": "skill/demo_skill.json"}
    if reference_mode == "local":
        reference = "../cache_a/skill/demo_skill.json"
    elif reference_mode == "absolute":
        reference = str(manifest)
    elif reference_mode == "home":
        import os

        # Exercise real home expansion without changing HOME or user files.
        reference = "~/" + Path(os.path.relpath(manifest, Path.home())).as_posix()
    original = data.get_data_class

    def asset_class(name):
        return (
            (lambda: SimpleNamespace(extract_dir=str(cache)))
            if name == "ReviewDemo"
            else original(name)
        )

    monkeypatch.setattr(data, "get_data_class", asset_class)
    path = source.parent / "integration.yaml"
    integration = yaml.safe_load(path.read_text())
    integration["runtime_services"] = {
        "demo_skills": {
            "trace": {
                "call_id": "task.trace",
                "asset_manifest": reference,
                "asset_sha256": artifact.content_sha256,
            }
        }
    }
    _write(path, integration)
    result = materialize_asset_deployment(
        source, requirements, resolved, output_dir=tmp_path / "exports" / "run"
    )
    exported = yaml.safe_load(
        (result.deployment_path.parent / "integration.yaml").read_text()
    )
    selected = exported["runtime_services"]["demo_skills"]["trace"]["asset_manifest"]
    deployment_path = result.deployment_path
    if reference_mode == "registry":
        assert selected == reference
        destination = tmp_path / "cache_b"
        cache.rename(destination)
        cache = destination
        assert (cache / manifest.relative_to(tmp_path / "cache_a")).is_file()
    elif reference_mode in {"absolute", "home"}:
        destination = tmp_path / "relocated" / "deeper" / "run"
        destination.parent.mkdir(parents=True)
        shutil.move(deployment_path.parent, destination)
        deployment_path = destination / deployment_path.name
        assert manifest.is_file()
    else:
        assert (deployment_path.parent / selected).resolve() == manifest
        destination = tmp_path.with_name(tmp_path.name + "-moved")
        tmp_path.rename(destination)
        assert not tmp_path.exists()
        deployment_path = destination / deployment_path.relative_to(tmp_path)
    config_to_cfg(
        yaml.safe_load(deployment_path.read_text()),
        source_path=deployment_path,
    )
    if reference_mode == "local":
        assert not Path(selected).is_absolute()
    elif reference_mode in {"absolute", "home"}:
        assert selected == reference
