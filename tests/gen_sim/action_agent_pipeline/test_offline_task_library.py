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

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from embodichain.gen_sim.action_agent_pipeline.generation.offline_task_library import (
    build_offline_task_library,
    extract_graphs,
    load_task_catalog,
)
from embodichain.gen_sim.action_agent_pipeline.generation.robot_profiles import (
    resolve_robot_profile,
)


def _graph() -> dict:
    return {
        "task": "current",
        "start": "start",
        "goal": "done",
        "nodes": [{"id": "start"}, {"id": "done"}],
        "edges": [
            {
                "id": "move",
                "source": "start",
                "target": "done",
                "left_arm_action": {
                    "atomic_action_class": "PickUp",
                    "robot_name": "left_arm",
                    "control": "arm",
                    "cfg": {},
                    "target_object": {"obj_name": "block", "affordance": "antipodal"},
                },
                "right_arm_action": None,
            }
        ],
    }


def _scene(root: Path, task: str, content: bytes = b"mesh-a") -> dict:
    scene = root / task / "gym_export"
    (scene / "mesh_assets").mkdir(parents=True)
    (scene / "mesh_assets/block.glb").write_bytes(content)
    config = {
        "rigid_object": [
            {
                "uid": "block_0",
                "shape": {"fpath": "mesh_assets/block.glb"},
                "init_pos": [0, 0, 0],
                "init_rot": [0, 0, 0],
            }
        ]
    }
    (scene / "gym_config.json").write_text(json.dumps(config))
    return config


def _summary(
    content: bytes = b"mesh-a", profile: str = "dual_ur5", scale: float = 1.0
) -> dict:
    return {
        "robot_profile": resolve_robot_profile(profile).summary(),
        "normalized_meshes": [
            {
                "source_path": "/old/staging/gym_export/mesh_assets/block.glb",
                "normalized_path": "/old/config/normalized/block.glb",
                "source_sha256": hashlib.sha256(content).hexdigest(),
                "transform": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                "policy_version": "test-normalize",
            }
        ],
        "body_scaled_meshes": [
            {
                "uid": "block",
                "section": "rigid_object",
                "source_path": "/old/config/normalized/block.glb",
                "body_scale": [scale] * 3,
                "glb_scale": [scale] * 3,
                "policy_version": "test-bake",
            }
        ],
    }


def _block(graph: dict, successes: int | None = 1) -> str:
    text = (
        "\x1b[92mTask agent output (precomputed):\n```json\n"
        + json.dumps(graph)
        + "\n```\x1b[0m\n"
    )
    if successes is not None:
        text += f"Task success after execution: {successes}/1 environments succeeded.\n"
    return text


def _log(
    root: Path,
    name: str,
    *,
    summary: dict | None = None,
    graph: dict | None = None,
    scene_text: str = "",
    blocks: str | None = None,
    command_profile: str = "dual_ur5",
) -> None:
    path = root / name / "log.md"
    path.parent.mkdir(parents=True)
    text = (
        "mode: auto\nTimestamp: 20260808_120000\nOutcome: completed\n\n"
        "## Task description\n\nMove the block\n\n## Scene description\n\n"
        + scene_text
        + "\n\n## Logs\n\n```text\n"
        "$ python -m embodichain.gen_sim.action_agent_pipeline.cli.generate_action_agent_config --robot-profile "
        + command_profile
        + "\n"
        "Generation summary:\n"
    )
    text += "".join(
        f"  {k}: {v!r}\n"
        for k, v in (summary if summary is not None else _summary()).items()
    )
    text += (
        "Run with:\n"
        + (blocks if blocks is not None else _block(graph or _graph()))
        + "\n```\n"
    )
    path.write_text(text)


@pytest.fixture
def library_inputs(tmp_path):
    logs, scenes = tmp_path / "logs", tmp_path / "scenes"
    _scene(scenes, "task0_0")
    catalog = tmp_path / "catalog.py"
    # Importing the catalog would execute this; AST extraction must not do so.
    catalog.write_text(
        "raise RuntimeError('must not execute')\nTASK_DESCRIPTIONS: dict = {(0, 0): 'Move the block'}\n"
    )
    return {
        "log_root": logs,
        "scene_root": scenes,
        "task_catalog": catalog,
        "output_dir": tmp_path / "library",
    }


def test_catalog_is_read_without_execution(library_inputs):
    assert load_task_catalog(library_inputs["task_catalog"]) == {
        "task0_0": {"zh": "Move the block"}
    }


def test_graph_extraction_keeps_outcomes_scoped_to_each_block():
    text = _block(_graph(), 1) + _block(_graph(), 0)
    first, second = list(extract_graphs(text))
    assert first["success_counts"] == [[1, 1]]
    assert second["success_counts"] == [[0, 1]]
    assert first["end_line"] < second["line"]


def test_result_after_new_command_is_not_attributed_to_previous_graph():
    text = (
        _block(_graph(), None)
        + "$ python -m another_run\nTask success after execution: 1/1 environments succeeded.\n"
    )
    assert list(extract_graphs(text))[0]["success_counts"] == []


def test_truncated_graph_does_not_hide_later_complete_block():
    text = 'Task agent output (precomputed):\n```json\n{"nodes": [' + _block(_graph())
    first, second = list(extract_graphs(text))
    assert "invalid_graph_json" in first["error"]
    assert second["graph"] == _graph()


def test_repeated_graphs_deduplicate_and_keep_provenance(library_inputs):
    _log(library_inputs["log_root"], "0001", blocks=_block(_graph()) * 2)
    _log(library_inputs["log_root"], "0002")
    report = build_offline_task_library(**library_inputs)
    assert report["counts"]["graph_blocks"] == 3
    assert report["counts"]["unique_graphs"] == 1
    assert len(report["entries"]) == 1
    entry = report["entries"][0]
    assert entry["status"] == "asset_matched_candidate"
    assert len(entry["observations"]) == 3
    assert entry["historical_execution"]["reported_successes"] == 3
    assert not entry["runtime_ready"]
    assert "unverified" in entry["initial_pose_match"]
    assert (
        json.loads((library_inputs["output_dir"] / entry["graph_path"]).read_text())
        == _graph()
    )
    assert (library_inputs["output_dir"] / "REPORT.md").is_file()


def test_same_graph_for_different_robot_or_scale_keeps_separate_entries(library_inputs):
    _log(library_inputs["log_root"], "0001")
    _log(
        library_inputs["log_root"],
        "0002",
        summary=_summary(profile="franka"),
        command_profile="franka",
    )
    _log(library_inputs["log_root"], "0003", summary=_summary(scale=1.3))
    report = build_offline_task_library(**library_inputs)
    assert len(report["entries"]) == 3
    assert report["counts"]["unique_graphs"] == 1
    assert len(report["selections"]) == 2


def test_same_description_disambiguated_by_full_mesh_fingerprint(library_inputs):
    _scene(library_inputs["scene_root"], "task0_1", b"mesh-b")
    library_inputs["task_catalog"].write_text(
        "TASK_DESCRIPTIONS: dict = {(0, 0): 'Move the block', (0, 1): 'Move the block'}\n"
    )
    _log(library_inputs["log_root"], "0001", summary=_summary(b"mesh-b"))
    entry = build_offline_task_library(**library_inputs)["entries"][0]
    assert entry["task_id"] == "task0_1"
    assert entry["status"] == "asset_matched_candidate"


@pytest.mark.parametrize(
    "change,reason",
    [
        ("mesh", "source_mesh_set_or_content_mismatch"),
        ("missing", "missing_historical_mesh_fingerprints"),
        ("edit", "scene_edit_requested"),
        ("object", "unresolved_graph_object_reference"),
        ("robot", "robot_profile_conflict"),
        ("arm_mapping", "robot_arm_mapping_changed"),
        ("legacy", "current_graph_schema_rejected"),
    ],
)
def test_incompatible_or_unproven_history_is_retained_for_review(
    library_inputs, change, reason
):
    summary, graph, scene_text, command = _summary(), _graph(), "", "dual_ur5"
    if change == "mesh":
        summary = _summary(b"changed")
    elif change == "missing":
        summary.pop("normalized_meshes")
    elif change == "edit":
        scene_text = "Add an obstacle"
    elif change == "object":
        graph["edges"][0]["left_arm_action"]["target_object"]["obj_name"] = "unknown"
    elif change == "robot":
        command = "franka"
    elif change == "arm_mapping":
        summary["robot_profile"]["agent_arm_slots"]["left"]["arm"] = "left_arm"
    elif change == "legacy":
        graph["edges"][0]["left_arm_action"] = {
            "fn": "must_never_execute",
            "kwargs": {},
        }
    _log(
        library_inputs["log_root"],
        "0001",
        summary=summary,
        graph=graph,
        scene_text=scene_text,
        command_profile=command,
    )
    report = build_offline_task_library(**library_inputs)
    assert reason in report["entries"][0]["reasons"]
    assert report["entries"][0]["status"] == "needs_review"
    assert report["selections"] == []


def test_later_generation_without_summary_does_not_inherit_metadata():
    text = "Generation summary:\n  robot_profile: {'id': 'dual_ur5'}\nRun with:\n"
    text += (
        "$ python -m embodichain.gen_sim.action_agent_pipeline.cli.generate_action_agent_config\n"
        + _block(_graph())
    )
    assert list(extract_graphs(text))[0]["summary"] == {}


def test_completed_without_task_success_is_not_marked_successful(library_inputs):
    _log(library_inputs["log_root"], "0001", blocks=_block(_graph(), None))
    entry = build_offline_task_library(**library_inputs)["entries"][0]
    assert entry["historical_execution"]["reported_successes"] == 0
    assert entry["historical_execution"]["reported_environments"] == 0


def test_selection_prefers_explicit_success_over_newer_failure(library_inputs):
    graph = _graph()
    alternate = deepcopy(graph)
    alternate["nodes"][0]["semantic"] = "variant"
    _log(library_inputs["log_root"], "0001", blocks=_block(graph, 1))
    _log(library_inputs["log_root"], "0002", blocks=_block(alternate, 0))
    report = build_offline_task_library(**library_inputs)
    chosen = next(
        e
        for e in report["entries"]
        if e["id"] == report["selections"][0]["preferred_candidate"]
    )
    assert chosen["historical_execution"]["reported_successes"] == 1


def test_nonempty_output_is_not_overwritten(library_inputs):
    _log(library_inputs["log_root"], "0001")
    build_offline_task_library(**library_inputs)
    original = (library_inputs["output_dir"] / "index.json").read_bytes()
    with pytest.raises(FileExistsError):
        build_offline_task_library(**library_inputs)
    assert (library_inputs["output_dir"] / "index.json").read_bytes() == original


def test_conflicting_robot_evidence_does_not_merge_into_valid_candidate(library_inputs):
    _log(library_inputs["log_root"], "0001")
    _log(library_inputs["log_root"], "0002", command_profile="franka")
    report = build_offline_task_library(**library_inputs)
    assert len(report["entries"]) == 2
    assert sorted(e["status"] for e in report["entries"]) == [
        "asset_matched_candidate",
        "needs_review",
    ]
    assert all(len(e["observations"]) == 1 for e in report["entries"])


def test_failed_only_history_is_marked_explicitly(library_inputs):
    _log(library_inputs["log_root"], "0001", blocks=_block(_graph(), 0))
    entry = build_offline_task_library(**library_inputs)["entries"][0]
    assert entry["historical_execution"]["status"] == "only_failures_observed"
    assert entry["runtime_ready"] is False


def test_robot_aliases_deduplicate_to_same_profile(library_inputs):
    _log(library_inputs["log_root"], "0001", command_profile="dual_ur5")
    _log(library_inputs["log_root"], "0002", command_profile="ur5")
    report = build_offline_task_library(**library_inputs)
    assert len(report["entries"]) == 1
    assert len(report["entries"][0]["observations"]) == 2
