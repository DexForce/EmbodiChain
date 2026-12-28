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

"""Native file jobs fail before execution for unsupported schemas and scopes."""

from __future__ import annotations
import json
from pathlib import Path

import pytest
import yaml

from embodichain.lab.expansion import ExpansionEngine, load_expansion_job


def test_cohort_job_matches_flat_format_with_owner_relative_paths(tmp_path):
    presets = tmp_path / "presets"
    presets.mkdir()
    (presets / "cohort.yaml").write_text(
        """execution: {mode: cohort, batch_size: 2, seed: 7}
trajectory: {motion_profile: motion.yaml, grasp_labels: [labels]}
validation: {collision_profile: replace-me.yaml}
physics:
  mass_scale: {cube: [0.98, 1.02]}
"""
    )
    nested = tmp_path / "nested.yaml"
    nested.write_text("""deployment: task.yaml
expansion:
  config: presets/cohort.yaml
  collection: {output_dir: output, target_episodes: 4}
  validation: {collision_profile: collision.yaml}
""")
    flat = tmp_path / "flat.json"
    flat.write_text(
        json.dumps(
            {
                "deployment": "task.yaml",
                "output_dir": "output",
                "batch_size": 2,
                "seed": 7,
                "target_episodes": 4,
                "motion_profile": "presets/motion.yaml",
                "grasp_labels": ["presets/labels"],
                "collision_profile": "collision.yaml",
                "mass_scale": {"cube": [0.98, 1.02]},
            }
        )
    )
    assert load_expansion_job(nested).to_dict() == load_expansion_job(flat).to_dict()


def test_rolling_preflight_resolves_legacy_preset_and_reports_capacity(
    tmp_path, capsys
):
    from embodichain.cli.expansion import main

    fixture = Path(__file__).parent / "fixtures/task_program_job.yaml"
    deployment = (
        Path(__file__).resolve().parents[3]
        / "examples/expansion/engine/task.default.yaml"
    )
    path = tmp_path / "job.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "deployment": str(deployment),
                "expansion": {
                    "config": str(fixture),
                    "execution": {"mode": "rolling", "batch_size": 3},
                    "collection": {"output_dir": "new", "episodes_per_operator": 2},
                },
            }
        )
    )
    assert main(["preflight", "--job", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["num_envs"] == 6
    assert report["target_episodes"] == 4
    assert report["operators"] == ["object_pose", "joint_residual"]
    assert report["supports_resume"] is False
    assert not (tmp_path / "new").exists()

    with pytest.raises(SystemExit, match="2"):
        main(["resume", "--job", str(path)])
    assert (
        "Rolling expansion requires a fresh output directory" in capsys.readouterr().err
    )


def test_task_program_declarations_are_pure_and_protect_contact_phases(tmp_path):
    import os
    import subprocess
    import sys
    from embodichain.lab.expansion import load_task_program_expansion

    path = Path(__file__).parent / "fixtures/task_program_job.yaml"
    code = "from embodichain.lab.expansion import load_task_program_expansion; import json,sys; value=load_task_program_expansion(sys.argv[1]); assert not any(k=='dexsim' or k.startswith('dexsim.') for k in sys.modules); print(json.dumps(value))"
    process = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ},
    )
    value = json.loads(process.stdout)
    assert (value["engine"]["workload_count"], value["engine"]["batch_size"]) == (2, 1)
    assert value["trajectory"]["operators"] == ["object_pose", "joint_residual"]
    value["engine"]["nominal_seed"] = 7
    nominal = tmp_path / "nominal.yaml"
    nominal.write_text(yaml.safe_dump(value))
    assert load_task_program_expansion(nominal)["engine"]["nominal_seed"] == 7
    value["engine"]["nominal_seed"] = True
    nominal.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="nominal_seed"):
        load_task_program_expansion(nominal)
    value["engine"]["nominal_seed"] = 7
    value["trajectory"]["free_phases"]["pick_up"] = ["approach", "lift"]
    invalid = tmp_path / "protected.yaml"
    invalid.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="protected free phase"):
        load_task_program_expansion(invalid)


def test_official_layout_jobs_load_without_simulation_imports():
    import subprocess
    import sys

    task_root = (
        Path(__file__).resolve().parents[3]
        / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation"
    )
    paths = sorted(task_root.glob("**/acceptance/scene_first/expansion.yaml"))
    assert paths
    code = """
import importlib.abc
import sys

class NoSimulator(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("dexsim", "embodichain.lab.sim", "embodichain.lab.gym")):
            raise AssertionError(f"configuration loader imported {fullname}")

sys.meta_path.insert(0, NoSimulator())
from embodichain.lab.expansion import load_task_program_expansion
for path in sys.argv[1:]:
    sampling = load_task_program_expansion(path)["scene_sampling"]
    assert sampling["layout"]["policy"] and sampling["task_mode"]["phases"]
    assert sampling["robot_anchors"]
"""
    result = subprocess.run(
        [sys.executable, "-c", code, *map(str, paths)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name", ["default", "newton", "rgbd", "motion"])
def test_example_preflight_resolves_owned_backend_and_budget(name, tmp_path):
    path = (
        Path(__file__).resolve().parents[3]
        / "examples/expansion/engine"
        / f"job.{name}.yaml"
    )
    cfg = load_expansion_job(path)
    cfg.output_dir = str(tmp_path / "untouched")
    engine = ExpansionEngine.from_job(cfg)
    report = engine.preflight()
    assert report["physics_backend"] == ("newton" if name == "newton" else "default")
    assert report["pending_numeric_bytes"] == cfg.batch_size * cfg.episode_byte_budget
    assert not Path(cfg.output_dir).exists()
    assert not report["capabilities"]["single_body_damping"]


def test_visual_profile_requires_media_capture():
    path = (
        Path(__file__).resolve().parents[3]
        / "examples/expansion/engine/job.default.yaml"
    )
    cfg = load_expansion_job(path)
    cfg.visual_profile_file = str(path.with_name("visual.yaml"))
    cfg.visual_profile = "blue"
    with pytest.raises(
        ValueError, match="visual_profile requires native media capture"
    ):
        ExpansionEngine.from_job(cfg).preflight()


def test_removed_render_profiles_are_rejected_at_job_load(tmp_path):
    path = tmp_path / "job.yaml"
    path.write_text(
        "deployment: task.yaml\noutput_dir: output\nrender_profiles: [blue]\n"
    )
    with pytest.raises(ValueError, match="unknown fields"):
        load_expansion_job(path)


def test_resource_changes_preserve_semantics_but_record_new_execution(tmp_path):
    from embodichain.lab.expansion.configured import preflight_expansion_job

    path = (
        Path(__file__).resolve().parents[3]
        / "examples/expansion/engine/job.default.yaml"
    )
    cfg = load_expansion_job(path)
    a = preflight_expansion_job(cfg)
    cfg.batch_size = 32
    cfg.max_attempts = 64
    cfg.target_episodes = 32
    cfg.episode_byte_budget *= 2 // 2
    cfg.output_dir = str(tmp_path)
    b = preflight_expansion_job(cfg)
    assert a["semantic_id"] == b["semantic_id"]
    assert a["execution_id"] != b["execution_id"]
    cfg.mass_scale = {"cube": (2.0, 3.0)}
    assert preflight_expansion_job(cfg)["semantic_id"] != a["semantic_id"]


@pytest.mark.parametrize("owner", ["environment", "scene"])
def test_deployment_snapshot_preserves_component_relative_assets(tmp_path, owner):
    import json
    import yaml
    from embodichain.lab.expansion.task_program_jobs import _prepare_deployment
    from embodichain.lab.gym.utils.composition import resolve_gym_components

    source = tmp_path / "source"
    source.mkdir()
    mesh = source / "mesh.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    simulation = {
        "rigid_object": [
            {"uid": "mesh", "shape": {"shape_type": "Mesh", "fpath": "./mesh.obj"}}
        ]
    }
    component = (
        {
            "environment_id": "mesh-test",
            "physics": "default",
            "simulation": simulation,
            "env": {},
        }
        if owner == "environment"
        else {"scene_id": "mesh-test", "simulation": simulation}
    )
    (source / "component.yaml").write_text(yaml.safe_dump(component))
    declaration = {"id": "SnapshotTest-v1", owner: {"component": "component.yaml"}}
    deployment = source / "deployment.yaml"
    deployment.write_text(yaml.safe_dump(declaration))
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    output = tmp_path / "output"
    output.mkdir()
    derived = _prepare_deployment(deployment, output)
    snapshot = json.loads(derived.read_text())
    resolved = resolve_gym_components(snapshot, base_dir=derived.parent).config
    assert resolved["rigid_object"][0]["shape"]["fpath"] == str(mesh)
    assert {p.name: p.read_bytes() for p in source.iterdir()} == before


@pytest.mark.parametrize("selector", ["path", "component", "inline"])
def test_expansion_boundary_policy_preserves_selector_and_original_file(
    tmp_path, selector
):
    import json
    from pathlib import Path
    import yaml
    from embodichain.lab.expansion.task_program_jobs import _prepare_deployment

    root = Path(__file__).resolve().parents[3]
    source = (
        root
        / "extensions/src/embodichain/extensions/tasks/configs/components/execution_policies/trajectory_open_loop.yaml"
    )
    policy = yaml.safe_load(source.read_text())
    owned = tmp_path / "policy.yaml"
    owned.write_text(yaml.safe_dump(policy))
    before = owned.read_bytes()
    selection = str(owned)
    if selector == "component":
        selection = {
            "component": str(owned),
            "overrides": {"motion": {"sample_count": 23}},
        }
    if selector == "inline":
        selection = {"inline": policy}
    env = tmp_path / "env.yaml"
    env.write_text("physics: default\n")
    deployment = tmp_path / "task.yaml"
    deployment.write_text(
        yaml.safe_dump(
            {
                "id": "test",
                "environment": {"component": str(env)},
                "task_program": {"execution_policy": selection},
            }
        )
    )
    output = tmp_path / "out"
    output.mkdir()
    prepared = json.loads(_prepare_deployment(deployment, output).read_text())
    result = yaml.safe_load(
        Path(prepared["task_program"]["execution_policy"]).read_text()
    )
    assert result["tracking"]["boundary_stop"] is True
    assert result["motion"]["sample_count"] == (
        23 if selector == "component" else policy["motion"]["sample_count"]
    )
    assert owned.read_bytes() == before


def test_derive_affordance_deployment_handles_omitted_profile(tmp_path):
    """Generator-only and built-in action_options overrides work when integration omits profile."""
    import json
    from pathlib import Path
    import yaml
    from embodichain.lab.expansion.task_program_jobs import (
        _load_deployment,
        derive_grasp_expansion_deployment,
    )
    from embodichain.lab.gym.utils.registration import REGISTERED_ENVS
    from gymnasium.envs.registration import registry as gym_registry

    root = Path(__file__).resolve().parents[3]
    deployment = (
        root
        / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation"
        / "repeated_pick_place/task.ur5.yaml"
    )
    derived_id = "TaskProgramRepeatedPickPlace-v1-Affordance-v1"
    try:
        derived_gen_only = derive_grasp_expansion_deployment(
            deployment,
            tmp_path / "gen_only",
            {
                "action_options": {},
                "grasp_generators": {"eef": {"sample_count": 32}},
            },
        )
        gen_doc = json.loads(derived_gen_only.read_text())
        emb = yaml.safe_load(Path(gen_doc["embodiment"]["component"]).read_text())
        assert (
            emb["skill_profile"]["runtime_services"]["grasp_pose_generators"]["eef"][
                "sample_count"
            ]
            == 32
        )
        REGISTERED_ENVS.pop(derived_id, None)
        gym_registry.pop(derived_id, None)
        _load_deployment(derived_gen_only)

        derived_with_action = derive_grasp_expansion_deployment(
            deployment,
            tmp_path / "with_action",
            {
                "action_options": {"pick": {"lift_height": 0.12}},
                "grasp_generators": {},
            },
        )
        act_doc = json.loads(derived_with_action.read_text())
        integ = yaml.safe_load(Path(act_doc["task_program"]["integration"]).read_text())
        assert integ["profile"]["skill_options"]["pick"] == {
            "kind": "pick_up",
            "lift_height": 0.12,
        }
        REGISTERED_ENVS.pop(derived_id, None)
        gym_registry.pop(derived_id, None)
        _load_deployment(derived_with_action)
    finally:
        REGISTERED_ENVS.pop(derived_id, None)
        gym_registry.pop(derived_id, None)
