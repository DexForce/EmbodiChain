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

from __future__ import annotations

import json
from pathlib import Path
import shutil
from unittest.mock import Mock

import pytest
import trimesh

from embodichain.gen_sim.action_agent_pipeline.generation import (
    action_agent_config as generation,
)
from embodichain.gen_sim.action_agent_pipeline.generation import (
    offline_task_migration as migration,
)
from embodichain.gen_sim.action_agent_pipeline.generation.offline_task_library import (
    build_offline_task_library,
)


@pytest.fixture
def history(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "EMBODICHAIN_TASK_SPEC_CACHE_DIR", str(tmp_path / "initial-cache")
    )
    monkeypatch.setenv("EMBODICHAIN_TASK_SPEC_CACHE", "on")
    for name in (
        "_call_task_router_llm",
        "_call_relative_task_llm",
        "_call_arrangement_task_llm",
        "_call_stacking_task_llm",
    ):
        monkeypatch.setattr(
            generation,
            name,
            Mock(side_effect=AssertionError("Live API must not be called")),
        )
    scene = tmp_path / "scenes/task0_0/gym_export"
    scene.mkdir(parents=True)
    objects = []
    for uid, pos, size in (
        ("table", [0, 0, 0.36], [1, 0.05, 1]),
        ("block_1", [0, 0.25, 0.42], [0.04] * 3),
        ("block_2", [0, -0.25, 0.42], [0.04] * 3),
    ):
        path = scene / f"{uid}.glb"
        trimesh.creation.box(extents=size).export(path)
        objects.append(
            {
                "uid": uid,
                "shape": {
                    "shape_type": "Mesh",
                    "fpath": str(path),
                    "compute_uv": False,
                },
                "init_pos": pos,
                "init_rot": [0, 0, 0],
                "body_scale": [1, 1, 1],
            }
        )
    (scene / "gym_config.json").write_text(
        json.dumps(
            {"id": "cache-test", "background": objects[:1], "rigid_object": objects[1:]}
        )
    )
    responses = {
        "task_router": {
            "route": "object_manipulation",
            "confidence": 1.0,
            "reason": "fixture",
            "candidate_objects": ["block_1", "block_2"],
        },
        "object_manipulation": {
            "manipulations": [
                {
                    "intent": "place_relative",
                    "moved_object": "block_1",
                    "reference_object": "block_2",
                    "goal_relation": "left_of",
                    "arm": "left",
                    "orientation_goal": "preserve",
                    "orientation_axis": "none",
                }
            ]
        },
    }
    en = "Move block_1 to the left of block_2"
    paths = generation.generate_action_agent_config_from_project(
        scene,
        tmp_path / "original-config",
        task_description=en,
        robot_profile="dual_ur5",
        task_spec_responses=responses,
    )
    summary = paths.summary
    # Historical exports recorded baked mappings for reference objects too.
    reference_mesh = next(
        m
        for m in summary["normalized_meshes"]
        if Path(m["source_path"]).stem == "block_2"
    )
    summary["body_scaled_meshes"].append(
        {
            "uid": "block_2",
            "source_path": reference_mesh["normalized_path"],
            "section": "rigid_object",
            "body_scale": [1, 1, 1],
            "glb_scale": [1, 1, 1],
        }
    )
    if "manipulations" not in summary:
        summary = {**summary, "manipulations": [{**summary, "active_arm": "left_arm"}]}
    log = tmp_path / "logs/0001/log.md"
    log.parent.mkdir(parents=True)
    log.write_text(
        "mode: auto\nTimestamp: 20260909_120000\nOutcome: completed\n\n## Task description\n\n"
        + en
        + "\n\n## Scene description\n\n\n## Logs\n\nGeneration summary:\n"
        + "".join(f"  {k}: {v!r}\n" for k, v in summary.items())
        + "Run with:\nTask agent output (precomputed):\n```json\n"
        + paths.task_graph.read_text()
        + "\n```\nTask success after execution: 1/1 environments succeeded.\n"
    )
    catalog = tmp_path / "catalog.py"
    catalog.write_text(
        "TASK_DESCRIPTIONS: dict = {(0,0): '把 block_1 放到 block_2 左边'}\nTASK_DESCRIPTIONS_EN: dict = {(0,0): "
        + repr(en)
        + "}\n"
    )
    library = tmp_path / "library"
    manifest = build_offline_task_library(
        log_root=tmp_path / "logs",
        scene_root=tmp_path / "scenes",
        task_catalog=catalog,
        output_dir=library,
    )
    assert manifest["counts"]["asset_matched_candidates"] == 1
    return library, manifest, log, scene


def test_recovery_discards_geometry_and_remaps_source_ids(history):
    library, manifest, _, _ = history
    result = migration.recover_task_responses(library, manifest, manifest["entries"][0])
    spec = result["responses"]["object_manipulation"]["manipulations"][0]
    assert spec["moved_object"] == "block_1"
    assert spec["reference_object"] == "block_2"
    assert spec["goal_relation"] == "left_of"
    assert not {
        "release_offset",
        "target_position",
        "body_scale",
        "robot_profile",
    }.intersection(spec)
    assert result["provenance"]["source"] == "offline_history_semantic_reconstruction"


@pytest.mark.parametrize("change", ["log", "scene", "graph"])
def test_changed_history_or_scene_is_not_migrated(history, change):
    library, manifest, log, scene = history
    if change == "log":
        log.write_text(log.read_text() + "changed")
    elif change == "scene":
        p = scene / "gym_config.json"
        c = json.loads(p.read_text())
        c["rigid_object"][0]["init_pos"][0] = 1
        p.write_text(json.dumps(c))
    else:
        p = library / manifest["entries"][0]["graph_path"]
        g = json.loads(p.read_text())
        g["task"] = "changed"
        p.write_text(json.dumps(g))
    with pytest.raises(ValueError):
        migration.recover_task_responses(library, manifest, manifest["entries"][0])


def test_migration_publishes_bilingual_cache_for_three_robots_without_api(
    history, tmp_path
):
    library, _, _, _ = history
    dest = tmp_path / "live-cache"
    report = migration.migrate_offline_task_cache(
        library=library, output_dir=tmp_path / "migration", cache_dir=dest
    )
    assert report["config_passes"] == report["live_cache_only_passes"] == 6
    assert report["errors"] == {}
    assert len(report["published_entries"]) == 4
    for p in dest.glob("*.json"):
        entry = json.loads(p.read_text())
        assert entry["provenance"]["validated_profiles"] == [
            "dual_ur5",
            "dual_ur10",
            "dual_franka",
        ]
        assert entry["provenance"]["validated_languages"] == ["en", "zh"]


def test_failed_robot_validation_prevents_task_publication(
    history, tmp_path, monkeypatch
):
    library, _, _, _ = history
    original = migration._validate_generated

    def validate(paths, profile):
        if profile == "dual_franka":
            raise ValueError("incompatible robot")
        return original(paths, profile)

    monkeypatch.setattr(migration, "_validate_generated", validate)
    report = migration.migrate_offline_task_cache(
        library=library,
        output_dir=tmp_path / "failed-migration",
        cache_dir=tmp_path / "live-cache",
    )
    assert report["published_entries"] == []
    assert "task0_0" in report["errors"]
    assert not list((tmp_path / "live-cache").glob("*.json"))


def test_empty_offline_responses_fail_closed_on_cache_miss(
    history, tmp_path, monkeypatch
):
    _, _, _, scene = history
    monkeypatch.setenv("EMBODICHAIN_TASK_SPEC_CACHE_DIR", str(tmp_path / "empty-cache"))
    with pytest.raises(ValueError, match="Offline task spec response missing"):
        generation.generate_action_agent_config_from_project(
            scene,
            tmp_path / "empty-output",
            task_description="new task",
            task_spec_responses={},
        )


def test_live_cache_failure_restores_preexisting_entries(
    history, tmp_path, monkeypatch
):
    library, _, _, _ = history
    dest = tmp_path / "live-cache"
    shutil.copytree(tmp_path / "initial-cache", dest)
    original_entries = {p.name: p.read_bytes() for p in dest.glob("*.json")}
    original = migration._validate_generated
    calls = 0

    def validate(paths, profile):
        nonlocal calls
        calls += 1
        if calls == 7:
            raise ValueError("live-cache validation failure")
        return original(paths, profile)

    monkeypatch.setattr(migration, "_validate_generated", validate)
    report = migration.migrate_offline_task_cache(
        library=library, output_dir=tmp_path / "rollback-migration", cache_dir=dest
    )
    assert report["published_entries"] == []
    assert "rolled back" in report["errors"]["task0_0"]
    assert {p.name: p.read_bytes() for p in dest.glob("*.json")} == original_entries
