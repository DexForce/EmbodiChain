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
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from embodichain.gen_sim.action_agent_pipeline.generation import (
    task_spec_cache as cache_module,
)
from embodichain.gen_sim.action_agent_pipeline.generation.task_spec_cache import (
    TaskSpecCache,
)


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBODICHAIN_TASK_SPEC_CACHE", "on")
    monkeypatch.setenv("EMBODICHAIN_TASK_SPEC_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(
        cache_module,
        "get_openai_compatible_llm_config",
        lambda **_: {
            "model": "test-model",
            "base_url": "https://example.test/v1",
            "api_key": "not-for-cache",
        },
    )


def _request(scene_dir):
    return {
        "project_name": scene_dir.name,
        "task_description": "Move the block forward",
        "scene_summary": [
            {
                "source_uid": "block_1",
                "mesh": str(scene_dir / "block.glb"),
                "init_pos": [0, 0, 0],
            }
        ],
        "model": None,
    }


def _builder(*, task_llm_caller, request, height=1):
    response = task_llm_caller(**request)
    if response["object"] != "block_1":
        raise ValueError("Unknown object")
    return {"object": response["object"], "height": height}


def _resolve(cache, caller, request, **kwargs):
    return cache.resolve(
        _builder,
        stage="object_manipulation",
        caller_parameter="task_llm_caller",
        task_llm_caller=caller,
        request=request,
        **kwargs,
    )


def test_hit_revalidates_and_recomputes_current_builder_parameters(tmp_path):
    caller = Mock(return_value={"object": "block_1"})
    first = TaskSpecCache(scene_dir=tmp_path, source_config={})
    assert _resolve(first, caller, _request(tmp_path), height=1)["height"] == 1
    assert not list((tmp_path / "cache").glob("*.json"))
    first.commit()
    second = TaskSpecCache(scene_dir=tmp_path, source_config={})
    assert _resolve(second, caller, _request(tmp_path), height=2)["height"] == 2
    assert caller.call_count == 1
    assert "not-for-cache" not in next((tmp_path / "cache").glob("*.json")).read_text()


def test_staging_paths_share_cache_but_mesh_content_changes_invalidate(tmp_path):
    caller = Mock(return_value={"object": "block_1"})
    for name in ("_gradio_pending_first", "_gradio_pending_second"):
        scene = tmp_path / name / "gym_export"
        scene.mkdir(parents=True)
        (scene / "block.glb").write_bytes(b"same mesh")
        source = {"shape": {"fpath": str(scene / "block.glb")}}
        cache = TaskSpecCache(scene_dir=scene, source_config=source)
        _resolve(cache, caller, _request(scene))
        cache.commit()
    assert caller.call_count == 1
    (scene / "block.glb").write_bytes(b"changed mesh")
    _resolve(
        TaskSpecCache(scene_dir=scene, source_config=source), caller, _request(scene)
    )
    assert caller.call_count == 2


@pytest.mark.parametrize(
    "change", ["task", "pose", "rotation", "model", "endpoint", "parser", "schema"]
)
def test_relevant_changes_miss_cache(tmp_path, monkeypatch, change):
    caller = Mock(return_value={"object": "block_1"})
    request = _request(tmp_path)
    source = {"init_rot": [0, 0, 0]}
    cache = TaskSpecCache(scene_dir=tmp_path, source_config=source)
    _resolve(cache, caller, request)
    cache.commit()
    if change == "task":
        request["task_description"] = "Move the block backward"
    elif change == "pose":
        request["scene_summary"][0]["init_pos"][0] = 1
    elif change == "rotation":
        source["init_rot"][0] = 90
    elif change == "model":
        monkeypatch.setattr(
            cache_module,
            "get_openai_compatible_llm_config",
            lambda **_: {
                "model": "another-model",
                "base_url": "https://example.test/v1",
            },
        )
    elif change == "endpoint":
        monkeypatch.setattr(
            cache_module,
            "get_openai_compatible_llm_config",
            lambda **_: {
                "model": "test-model",
                "base_url": "https://other.test/v1",
            },
        )
    elif change == "parser":
        monkeypatch.setattr(
            cache_module,
            "_PARSER_FILES",
            (*cache_module._PARSER_FILES, "task_spec_cache.py"),
        )
    else:
        monkeypatch.setattr(cache_module, "_SCHEMA_VERSION", "next-version")
    _resolve(TaskSpecCache(scene_dir=tmp_path, source_config=source), caller, request)
    assert caller.call_count == 2


@pytest.mark.parametrize("damage", ["json", "object", "envelope", "encoding"])
def test_corrupt_or_rejected_cache_falls_back_once(tmp_path, damage):
    caller = Mock(return_value={"object": "block_1"})
    cache = TaskSpecCache(scene_dir=tmp_path, source_config={})
    _resolve(cache, caller, _request(tmp_path))
    cache.commit()
    path = next((tmp_path / "cache").glob("*.json"))
    entry = json.loads(path.read_text())
    if damage == "json":
        path.write_text("{broken")
    elif damage == "encoding":
        path.write_bytes(b"\xff")
    elif damage == "envelope":
        path.write_text("[]")
    else:
        entry["response"]["object"] = "missing_object"
        path.write_text(json.dumps(entry))
    cache = TaskSpecCache(scene_dir=tmp_path, source_config={})
    assert _resolve(cache, caller, _request(tmp_path))["object"] == "block_1"
    cache.commit()
    assert caller.call_count == 2
    _resolve(
        TaskSpecCache(scene_dir=tmp_path, source_config={}), caller, _request(tmp_path)
    )
    assert caller.call_count == 2


def test_invalid_fresh_response_is_not_persisted(tmp_path):
    cache = TaskSpecCache(scene_dir=tmp_path, source_config={})
    caller = Mock(return_value={"object": "invalid"})
    with pytest.raises(ValueError, match="Unknown object"):
        _resolve(cache, caller, _request(tmp_path))
    cache.commit()
    assert not list((tmp_path / "cache").glob("*.json"))
    assert caller.call_count == 1


@pytest.mark.parametrize("mode", ["off", "refresh"])
def test_cache_controls(tmp_path, monkeypatch, mode):
    caller = Mock(return_value={"object": "block_1"})
    cache = TaskSpecCache(scene_dir=tmp_path, source_config={})
    _resolve(cache, caller, _request(tmp_path))
    cache.commit()
    path = next((tmp_path / "cache").glob("*.json"))
    old_content = path.read_text()
    caller.return_value = {"object": "block_1", "fresh": True}
    monkeypatch.setenv("EMBODICHAIN_TASK_SPEC_CACHE", mode)
    cache = TaskSpecCache(scene_dir=tmp_path, source_config={})
    _resolve(cache, caller, _request(tmp_path))
    cache.commit()
    assert caller.call_count == 2
    assert (path.read_text() == old_content) == (mode == "off")


def test_unwritable_cache_does_not_break_generation(tmp_path, monkeypatch):
    directory = tmp_path / "file-instead-of-directory"
    directory.write_text("occupied")
    monkeypatch.setenv("EMBODICHAIN_TASK_SPEC_CACHE_DIR", str(directory))
    cache = TaskSpecCache(scene_dir=tmp_path, source_config={})
    caller = Mock(return_value={"object": "block_1"})
    assert _resolve(cache, caller, _request(tmp_path))["object"] == "block_1"
    cache.commit()
    assert directory.read_text() == "occupied"


def _write_scene(scene_dir):
    import trimesh

    scene_dir.mkdir(parents=True)
    objects = []
    for uid, pos, extent in (
        ("table", [0, 0, 0.36], [1.0, 0.05, 1.0]),
        ("block_1", [0, 0.25, 0.42], [0.04, 0.04, 0.04]),
        ("block_2", [0, -0.25, 0.42], [0.04, 0.04, 0.04]),
    ):
        mesh = scene_dir / f"{uid}.glb"
        trimesh.creation.box(extents=extent).export(mesh)
        objects.append(
            {
                "uid": uid,
                "shape": {
                    "shape_type": "Mesh",
                    "fpath": str(mesh),
                    "compute_uv": False,
                },
                "init_pos": pos,
                "init_rot": [0, 0, 0],
                "body_scale": [1, 1, 1],
            }
        )
    config = {
        "id": "cache-test",
        "background": objects[:1],
        "rigid_object": objects[1:],
    }
    (scene_dir / "gym_config.json").write_text(json.dumps(config))


@pytest.mark.parametrize(
    "route", ["object_manipulation", "arrangement_line", "stacking"]
)
def test_config_generation_reuses_both_api_responses_across_staging_dirs(
    tmp_path, monkeypatch, route
):
    from embodichain.gen_sim.action_agent_pipeline.generation import (
        action_agent_config as generation,
    )

    descriptions = {
        "object_manipulation": "Move block_1 to the left of block_2",
        "arrangement_line": "Arrange the blocks in a row",
        "stacking": "Stack all blocks",
    }
    response = {
        "object_manipulation": {
            "moved_object": "block_1",
            "reference_object": "block_2",
            "goal_relation": "left_of",
        },
        "arrangement_line": {
            "objects": ["block_1", "block_2"],
            "order_by": "explicit",
            "order_direction": "given",
            "anchor": "table_center",
            "line_axis": "left_to_right",
        },
        "stacking": {
            "objects": ["block_1", "block_2"],
            "bottom_to_top": ["block_1", "block_2"],
            "stack_mode": "on_top",
            "order_by": "explicit",
            "anchor": "table_center",
        },
    }[route]
    router = Mock(
        return_value={
            "route": route,
            "confidence": 1.0,
            "reason": "test",
            "candidate_objects": [],
        }
    )
    parser = Mock(side_effect=lambda **_: deepcopy(response))
    monkeypatch.setattr(generation, "_call_task_router_llm", router)
    parser_name = {
        "object_manipulation": "_call_relative_task_llm",
        "arrangement_line": "_call_arrangement_task_llm",
        "stacking": "_call_stacking_task_llm",
    }[route]
    monkeypatch.setattr(generation, parser_name, parser)
    validation_name = {
        "object_manipulation": "_validate_relative_bundle",
        "arrangement_line": "_validate_arrangement_bundle",
        "stacking": "_validate_stacking_bundle",
    }[route]
    validator = Mock(wraps=getattr(generation, validation_name))
    monkeypatch.setattr(generation, validation_name, validator)
    graphs = []
    for index in range(2):
        scene = tmp_path / f"_gradio_pending_{index}" / "gym_export"
        _write_scene(scene)
        paths = generation.generate_action_agent_config_from_project(
            scene,
            tmp_path / f"output_{index}",
            task_description=descriptions[route],
        )
        graphs.append(json.loads(paths.task_graph.read_text()))
        assert paths.gym_config.is_file()
    assert router.call_count == parser.call_count == 1
    assert validator.call_count == 2
    assert graphs[0] == graphs[1]
    assert len(list((tmp_path / "cache").glob("*.json"))) == 2


def test_failed_bundle_validation_does_not_commit_responses(tmp_path, monkeypatch):
    from embodichain.gen_sim.action_agent_pipeline.generation import (
        action_agent_config as generation,
    )

    scene = tmp_path / "scene"
    _write_scene(scene)
    monkeypatch.setattr(
        generation,
        "_call_task_router_llm",
        lambda **_: {
            "route": "object_manipulation",
            "confidence": 1.0,
            "reason": "test",
        },
    )
    monkeypatch.setattr(
        generation,
        "_call_relative_task_llm",
        lambda **_: {
            "moved_object": "block_1",
            "reference_object": "block_2",
            "goal_relation": "left_of",
        },
    )
    monkeypatch.setattr(
        generation,
        "_validate_relative_bundle",
        Mock(side_effect=ValueError("invalid bundle")),
    )
    with pytest.raises(ValueError, match="invalid bundle"):
        generation.generate_action_agent_config_from_project(
            scene,
            tmp_path / "output",
            task_description="Move block_1 to the left of block_2",
        )
    assert not list((tmp_path / "cache").glob("*.json"))
