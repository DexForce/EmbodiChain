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

"""Tests for task-bound Expansion Policy resolution in ``run-task``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from embodichain.cli import expansion as expansion_cli
from embodichain.lab.scripts import run_task
from embodichain.lab.scripts.run_task import (
    CollectionPlan,
    CollectionSelection,
    _create_parser,
    _pad_expansion_recipe_indices,
    _resolve_expansion_request,
    resolve_collection_plan,
)
from embodichain.lab.gym.utils.gym_utils import _apply_expansion_runtime_overlay
from embodichain.lab.sim.motion.expansion import CombinedExpansionProfile
from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config


@pytest.mark.parametrize("mode", ["cohort", "rolling"])
def test_task_and_job_dispatch_same_expansion_without_a_launcher_world(
    mode, tmp_path, monkeypatch, capsys
):
    from embodichain.lab.expansion import task_program_jobs, workflow

    calls = []

    def cohort(cfg, *, resume=False):
        assert cfg.grasp_labels == (str(tmp_path),)
        calls.append(
            (cfg.deployment, Path(cfg.output_dir).name, cfg.seed, cfg.batch_size)
        )
        return {"complete": True}

    def rolling(deployment, options, output, *, configuration_sha256, seed):
        assert options["trajectory"] == {"operators": ["object_pose"]}
        calls.append(
            (str(deployment), output.name, seed, options["engine"]["batch_size"])
        )
        return {"complete": True}

    monkeypatch.setattr(workflow, "run_expansion_job", cohort)
    monkeypatch.setattr(task_program_jobs, "_collect_task_program_expansion", rolling)
    monkeypatch.setattr(
        run_task,
        "build_env_cfg_from_args",
        lambda *_: pytest.fail(
            "launcher must hand off before building a Gym environment"
        ),
    )
    expansion = {
        "execution": {"mode": mode, "batch_size": 2, "seed": 13},
        "collection": {"output_dir": "task-output"},
    }
    if mode == "rolling":
        expansion["collection"]["episodes_per_operator"] = 3
        expansion.update(
            scene={
                "poses": {"cube": {"translation_m": [[0, 0]] * 3, "yaw_rad": [0, 0]}}
            },
            trajectory={"operators": ["object_pose"]},
            validation={
                "initial_checks": [],
                "final_checks": [],
                "events": [],
                "allowed_contacts": [],
                "mounting_contacts": [],
            },
        )
    task = tmp_path / "task.yaml"
    task.write_text(yaml.safe_dump({"id": "Expert-v1", "expansion": expansion}))
    label_args = ["--grasp-labels", str(tmp_path)] if mode == "cohort" else []
    run_task.cli(["--gym-config", str(task), *label_args])
    assert json.loads(capsys.readouterr().out)["complete"]

    expansion["collection"]["output_dir"] = "job-output"
    if mode == "cohort":
        expansion["trajectory"] = {"grasp_labels": ["."]}
    job = tmp_path / "job.yaml"
    job.write_text(yaml.safe_dump({"deployment": task.name, "expansion": expansion}))
    assert expansion_cli.main(["run", "--job", str(job)]) == 0
    assert json.loads(capsys.readouterr().out)["complete"]
    assert calls == [
        (str(task), "task-output", 13, 2),
        (str(task), "job-output", 13, 2),
    ]


def _resolve(path: str):
    args = _create_parser().parse_args(
        ["--gym-config", path, "--headless", "--device", "cpu"]
    )
    config = load_config(resolve_config_path(path))
    return _resolve_expansion_request(args, config)


def test_explicit_replay_takes_priority_over_task_bound_expansion(
    tmp_path, monkeypatch
):
    task = tmp_path / "task.yaml"
    task.write_text("id: Expert-v1\nexpansion:\n  execution: {mode: rolling}\n")

    def observer(*_):
        pass

    calls = []

    def replay(args, *, replay_observer):
        assert _resolve_expansion_request(args, load_config(task)) is None
        calls.append((args.replay_mode, replay_observer))

    monkeypatch.setattr(run_task, "_run_gym_task", replay)
    run_task.cli(
        [
            "--gym-config",
            str(task),
            "--replay",
            "--replay_trajectory",
            "saved.pt",
            "--replay_mode",
            "dynamic",
        ],
        replay_observer=observer,
    )
    assert calls == [("dynamic", observer)]


def test_repeated_pick_place_policy_component_merges_task_binding() -> None:
    request = _resolve(
        "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/"
        "task.ur5.yaml"
    )
    assert request is not None
    profile, candidate_indices, _, collection = request
    assert isinstance(profile, CombinedExpansionProfile)
    assert profile.source.source_id == "repeated_cube_pick_place"
    assert profile.source.call_count == 6
    assert profile.scene_randomization.reference_family_count == 4
    assert profile.trajectory.spatial.joint_offset_scale == 0.005
    # Without a smaller tolerance the declared amplitude would measure as a
    # duplicate of the reference and the variants would collapse into nominal.
    assert profile.trajectory.spatial.dedup_tolerance == 0.002
    assert (
        profile.trajectory.spatial.dedup_tolerance
        < profile.trajectory.spatial.joint_offset_scale
    )
    assert candidate_indices == ()
    assert collection["target_episodes"] == 64
    plan = resolve_collection_plan(
        args=_create_parser().parse_args(
            ["--gym-config", "task.yaml", "--headless", "--device", "cpu"]
        ),
        gym_config={},
        expansion_collection={"target_episodes": 64},
    )
    assert plan.target_episodes == 64
    assert plan.selection.take(0, 4) == (0, 1, 2, 3)


def test_open_drawer_policy_component_merges_phase_binding() -> None:
    request = _resolve(
        "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/open_drawer/"
        "task.ur5.yaml"
    )
    assert request is not None
    profile, candidate_indices, _, collection = request
    assert isinstance(profile, CombinedExpansionProfile)
    assert profile.source.source_id == "slide_open_drawer"
    assert profile.source.call_count == 1
    assert profile.source.phase_permissions["pull"] == ("joint_residual",)
    assert profile.visual.enabled is False
    assert (
        profile.trajectory.spatial.dedup_tolerance
        < profile.trajectory.spatial.joint_offset_scale
    )
    assert candidate_indices == ()
    assert collection["target_episodes"] == 3


def test_task_expansion_config_accepts_local_candidate_override() -> None:
    task_path = resolve_config_path(
        "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/"
        "task.ur5.yaml"
    )
    config = load_config(task_path)
    config["expansion"]["collection"] = {
        "target_episodes": 1,
        "selection": {"mode": "explicit", "recipe_indices": [32]},
    }
    args = _create_parser().parse_args(
        ["--gym-config", str(task_path), "--headless", "--device", "cpu"]
    )

    request = _resolve_expansion_request(args, config)

    assert request is not None
    assert request[1] == ()
    assert request[2].name == "repeated_pick_place.yaml"
    assert request[3]["target_episodes"] == 1
    assert request[3]["selection"]["recipe_indices"] == [32]


def test_collection_plan_cli_recipe_override_uses_explicit_mode() -> None:
    args = _create_parser().parse_args(
        [
            "--gym-config",
            "task.yaml",
            "--max_episodes",
            "4",
            "--expansion-recipe-indices",
            "0",
            "16",
            "32",
            "48",
            "--headless",
            "--device",
            "cpu",
        ]
    )
    plan = resolve_collection_plan(
        args,
        {},
        expansion_collection={
            "target_episodes": 64,
            "selection": {"mode": "sequential", "start_recipe_index": 0},
        },
        legacy_recipe_indices=(0, 16, 32, 48),
    )

    assert plan.target_episodes == 4
    assert plan.selection.mode == "explicit"
    assert plan.selection.recipe_indices == (0, 16, 32, 48)


def test_collection_plan_rejects_non_integer_numeric_values() -> None:
    args = _create_parser().parse_args(
        ["--gym-config", "task.yaml", "--headless", "--device", "cpu"]
    )
    with pytest.raises(ValueError, match="target_episodes"):
        resolve_collection_plan(
            args,
            {"collection": {"target_episodes": 4.5}},
        )


def test_expansion_recipe_padding_preserves_selected_rows() -> None:
    assert _pad_expansion_recipe_indices((4, 16), num_envs=4) == (4, 16, 16, 16)


def test_collection_plan_separates_target_from_parallel_capacity() -> None:
    plan = CollectionPlan(64, 3, CollectionSelection("sequential"))
    assert plan.batch_count(16) == 4
    assert plan.selection.take(16, 4) == (16, 17, 18, 19)


def test_collection_plan_rejects_explicit_target_mismatch() -> None:
    with pytest.raises(ValueError, match="equal target_episodes"):
        CollectionPlan(
            3,
            selection=CollectionSelection("explicit", recipe_indices=(0, 1)),
        )


def test_collection_plan_prefers_task_target_over_legacy_environment_default() -> None:
    args = _create_parser().parse_args(
        ["--gym-config", "task.yaml", "--headless", "--device", "cpu"]
    )
    plan = resolve_collection_plan(
        args,
        {"max_episodes": 1, "collection": {"target_episodes": 4}},
    )
    assert plan.target_episodes == 4


def test_collection_plan_cli_target_overrides_task_target() -> None:
    args = _create_parser().parse_args(
        [
            "--gym-config",
            "task.yaml",
            "--headless",
            "--device",
            "cpu",
            "--max_episodes",
            "5",
        ]
    )
    plan = resolve_collection_plan(args, {"collection": {"target_episodes": 4}})

    assert plan.target_episodes == 5


def test_collection_plan_rejects_conflicting_task_and_expansion_targets() -> None:
    args = _create_parser().parse_args(
        ["--gym-config", "task.yaml", "--headless", "--device", "cpu"]
    )
    with pytest.raises(ValueError, match="declared more than once"):
        resolve_collection_plan(
            args,
            {"collection": {"target_episodes": 4}},
            expansion_collection={"target_episodes": 8},
        )


def test_cli_collection_target_overrides_task_target() -> None:
    args = _create_parser().parse_args(
        [
            "--gym-config",
            "task.yaml",
            "--max_episodes",
            "5",
            "--headless",
            "--device",
            "cpu",
        ]
    )

    plan = resolve_collection_plan(
        args,
        {"collection": {"target_episodes": 64}},
    )

    assert plan.target_episodes == 5


def test_collection_plan_maps_legacy_max_episodes_as_fallback() -> None:
    args = _create_parser().parse_args(
        ["--gym-config", "task.yaml", "--headless", "--device", "cpu"]
    )
    plan = resolve_collection_plan(args, {"max_episodes": 5})

    assert plan.target_episodes == 5
    assert plan.selection.mode == "sequential"


def test_task_expansion_config_applies_runtime_overlay() -> None:
    task_path = resolve_config_path(
        "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/"
        "task.ur5.yaml"
    )
    with pytest.raises(ValueError, match="unsupported fields.*simulation"):
        _apply_expansion_runtime_overlay(
            {
                "num_envs": 1,
                "arena_space": 1.0,
                "simulation": {"light": {"direct": []}},
                "env": {"events": {}},
                "expansion": {"runtime": {"simulation": {"light": {}}}},
            },
            base_dir=task_path.parent,
        )

    resolved, _ = _apply_expansion_runtime_overlay(
        {
            "num_envs": 1,
            "arena_space": 1.0,
            "env": {"events": {}},
            "expansion": {
                "runtime": {
                    "num_envs": 16,
                    "arena_space": 2.5,
                    "env": {"events": {"expansion_profile_reset": {"mode": "reset"}}},
                }
            },
        },
        base_dir=task_path.parent,
    )

    assert resolved["num_envs"] == 16
    assert resolved["arena_space"] == 2.5
    assert resolved["env"]["events"]["expansion_profile_reset"]["mode"] == "reset"


def test_cli_expansion_profile_overrides_task_expansion_policy() -> None:
    task_path = resolve_config_path(
        "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/"
        "task.ur5.yaml"
    )
    policy_path = resolve_config_path(
        "extensions/src/embodichain/extensions/tasks/configs/components/expansion_policies/"
        "task_program_episode.yaml"
    )
    args = _create_parser().parse_args(
        [
            "--gym-config",
            str(task_path),
            "--expansion-profile",
            str(policy_path),
            "--headless",
            "--device",
            "cpu",
        ]
    )

    request = _resolve_expansion_request(args, load_config(task_path))

    assert request is not None
    assert request[0].source.source_id == "task_program_source"


@pytest.mark.parametrize(
    "unsupported", [None, "scene", "source", "capacity", "recipes", "video", "dataset"]
)
def test_native_skill_sequence_and_expansion_profile_coexist_without_task_program(
    tmp_path, unsupported
):
    import yaml
    from embodichain.lab.expansion._fitted_sequence import (
        validate_sequence_expansion,
        validate_sequence_collection,
        write_sequence_expansion_profile,
    )

    timeline = [
        dict(kind="demo_skill"),
        dict(kind="atomic_skill"),
        dict(kind="demo_skill"),
    ]
    manifest = tmp_path / "skills.yaml"
    manifest.write_text(
        yaml.safe_dump(dict(schema="native-skill-sequence/v1", timeline=timeline))
    )
    task = tmp_path / "task.yaml"
    task.write_text("id: EmbodiedEnv-v1\nphysics: default\n")
    write_sequence_expansion_profile(tmp_path, timeline)
    profile_path = tmp_path / "expansion.yaml"
    data = yaml.safe_load(profile_path.read_text())
    # A requested demo index is excluded at the native-only dispatch boundary.
    data["source"]["trajectory_call_indices"] = [0, 1, 2]
    if unsupported == "scene":
        data["scene_randomization"]["enabled"] = True
        data["scene_randomization"]["change_scope"] = "cube_initial_pose_only"
    if unsupported == "source":
        data["source"]["kind"] = "task_program"
    profile_path.write_text(yaml.safe_dump(data))
    args = _create_parser().parse_args(
        [
            "--gym_config",
            str(task),
            "--skill-sequence",
            str(manifest),
            "--expansion-profile",
            str(profile_path),
            "--headless",
        ]
    )
    resolved = _resolve_expansion_request(args, {})
    assert resolved is not None
    if unsupported in {"scene", "source", "capacity"}:
        with pytest.raises(ValueError):
            validate_sequence_expansion(
                resolved[0], manifest, 2 if unsupported == "capacity" else 1
            )
    else:
        assert (
            validate_sequence_expansion(resolved[0], manifest, 1)["timeline"]
            == timeline
        )
        if unsupported == "recipes":
            args.max_episodes = 4
        if unsupported == "video":
            args.expansion_save_video = True
        if unsupported == "dataset":
            args.expansion_dataset_dir = str(tmp_path / "dataset")
        if unsupported:
            with pytest.raises(ValueError):
                validate_sequence_collection(
                    args, {}, resolved[0], resolved[1], resolved[3]
                )
        else:
            plan = validate_sequence_collection(
                args, {}, resolved[0], resolved[1], resolved[3]
            )
            assert plan.target_episodes == 3
