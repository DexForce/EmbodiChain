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
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts.ci.run_test_plan import build_commands
from scripts.ci import coverage_audit, run_test_plan, select_tests
from scripts.ci.select_tests import (
    ChangedPath,
    build_plan,
    collect_changed_paths,
    load_manifest,
    path_matches,
)

pytestmark = pytest.mark.no_sim


def _write(root: Path, relative: str, content: str = "") -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _manifest(*, rules=None, topics=None, full_pr_if=None, always=None):
    return {
        "version": 1,
        "rules": list(rules or []),
        "topics": dict(topics or {}),
        "full_pr_if": list(full_pr_if or []),
        "always": list(always or []),
    }


def test_path_matches_directory_and_glob_patterns() -> None:
    assert path_matches(
        "embodichain/lab/sim/objects/rigid.py", "embodichain/lab/sim/objects/**"
    )
    assert path_matches("tests/utils/test_nms.py", "tests/utils/test_*.py")
    assert not path_matches("tests/utils/test_nms.py", "tests/sim/**")


def test_repository_manifest_selectors_resolve() -> None:
    root = Path(__file__).resolve().parents[2]
    manifest = load_manifest(root / ".ci/test-impact.toml")
    configured = list(manifest.get("always", []))
    configured.extend(manifest.get("slow_tests_if", {}))
    configured.extend(manifest.get("gpu_tests_if", {}))
    for entry in (*manifest.get("rules", []), *manifest.get("topics", {}).values()):
        configured.extend(entry.get("tests", []))
        configured.extend(entry.get("contracts", []))

    assert configured
    missing = [
        value for value in configured if not select_tests._expand_selector(root, value)
    ]
    assert not missing, f"unresolved impact selectors: {missing}"


@pytest.mark.parametrize(
    ("source_path", "expected_selector"),
    [
        (
            "extensions/src/embodichain/extensions/robots/franka/panda.py",
            "tests/sim/robots/test_entrypoints.py",
        ),
        (
            "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/push_cube/env.json",
            "tests/test_task_program_package_data.py",
        ),
        (
            "extensions/src/embodichain/extensions/benchmarks/__init__.py",
            "tests/test_benchmark_package.py",
        ),
        (
            "extensions/src/embodichain/extensions/sensors/vlp16.py",
            "tests/sim/sensors/test_sensor_registry.py",
        ),
        (
            "extensions/src/embodichain/extensions/models/dynamics/rigidformer/__init__.py",
            "tests/models/dynamics/test_rigidformer_official.py",
        ),
        (
            "extensions/src/embodichain/extensions/models/policy/nmg/_model.py",
            "tests/sim/motion/planners/test_nmg_onnx_provider.py",
        ),
        (
            "extensions/src/embodichain/extensions/solvers/physics/nerd/provider.py",
            "tests/solvers/physics/nerd/test_provider.py",
        ),
        (
            "embodichain/cli/doctor.py",
            "tests/test_task_program_package_data.py",
        ),
        (
            "embodichain/lab/scripts/preview_joint_control.py",
            "tests/lab/scripts/test_preview_joint_control.py",
        ),
        (
            "embodichain/lab/scripts/run_task.py",
            "tests/lab/scripts/test_run_task.py",
        ),
        (
            "scripts/tutorials/atomic_skill/single_arm.py",
            "tests/visualization/test_example_tutorial_coverage.py",
        ),
        (
            "scripts/tutorials/visualization/viser_scene.py",
            "tests/visualization/test_runtime.py",
        ),
        (
            "embodichain/lab/sim/diff/_transition.py",
            "tests/gym/envs/test_differentiable_gym.py",
        ),
        (
            "extensions/src/embodichain/extensions/tasks/classic_control/differentiable_hover.py",
            "tests/gym/envs/test_differentiable_gym.py",
        ),
    ],
)
def test_repository_manifest_maps_supported_scripts(
    source_path: str,
    expected_selector: str,
) -> None:
    root = Path(__file__).resolve().parents[2]
    manifest = load_manifest(root / ".ci/test-impact.toml")

    plan = build_plan(
        root,
        [ChangedPath(source_path)],
        manifest,
        map_data={"topics": []},
    )

    assert plan.mode == "partial"
    assert expected_selector in plan.selectors


@pytest.mark.parametrize(
    "source_path",
    [
        "examples/sim/atomic_skill/defaults.py",
        "examples/sim/atomic_skill/host.py",
        "embodichain/cli/run_example.py",
        "embodichain/cli/_example_runner.py",
        "examples/sim/motion/planners/curobo_planner.py",
    ],
)
def test_example_changes_keep_launch_package_and_physical_smoke_coverage(
    source_path: str,
) -> None:
    root = Path(__file__).resolve().parents[2]
    plan = build_plan(
        root,
        [ChangedPath(source_path)],
        load_manifest(root / ".ci/test-impact.toml"),
        map_data={"topics": []},
    )

    assert plan.mode == "partial"
    assert {
        "tests/cli/test_run_example.py",
        "tests/test_example_package.py",
        "tests/examples/atomic_skill/test_run.py",
        "tests/examples/atomic_skill/test_host.py",
    } <= set(plan.selectors)
    smoke = "tests/examples/atomic_skill/test_smoke.py"
    assert smoke in plan.selectors
    # Source-only changes keep the normal non-slow PR policy. An edited slow
    # smoke must still run in the dedicated GPU lane, as in this repair.
    updated_smoke = build_plan(
        root,
        [ChangedPath(source_path), ChangedPath(smoke)],
        load_manifest(root / ".ci/test-impact.toml"),
        map_data={"topics": []},
    )
    assert smoke in updated_smoke.slow_lanes["slow-gpu"]


@pytest.mark.parametrize("with_map", [True, False], ids=["default", "without-map"])
def test_skill_only_change_selects_measured_grasp_regressions(with_map: bool) -> None:
    """A primitive change must exercise the physical examples in the PR GPU lane."""
    root = Path(__file__).resolve().parents[2]
    plan = build_plan(
        root,
        [ChangedPath("embodichain/lab/sim/atomic_skills/primitives/slide.py")],
        load_manifest(root / ".ci/test-impact.toml"),
        map_data=None if with_map else {"topics": []},
    )
    assert {
        "tests/examples/atomic_skill/test_grasp_outcomes.py",
        "tests/gym/envs/tasks/test_open_drawer.py",
        "tests/benchmark/task_program/test_demo_success_cube_sim.py",
    } <= set(plan.lanes["gpu"])
    assert not plan.slow_lanes


def test_unrelated_example_defers_only_physical_outcomes() -> None:
    root = Path(__file__).resolve().parents[2]
    manifest = load_manifest(root / ".ci/test-impact.toml")
    outcomes = "tests/examples/atomic_skill/test_grasp_outcomes.py"
    example = ChangedPath("examples/learning/partymimic/prepare.py")
    plan = build_plan(root, [example], manifest)
    assert plan.deferred_gpu == [outcomes]
    assert outcomes in plan.lanes["fast"] and outcomes not in plan.lanes["gpu"]
    for extra in (
        outcomes,
        "embodichain/cli/run_example.py",
        "embodichain/lab/sim/atomic_skills/primitives/slide.py",
    ):
        protected = build_plan(root, [example, ChangedPath(extra)], manifest)
        assert not protected.deferred_gpu
        assert outcomes in protected.lanes["gpu"]


def test_new_rl_registration_preserves_direct_and_impacted_coverage(
    tmp_path: Path,
) -> None:
    source = "extensions/src/embodichain/extensions/tasks/control/slide.py"
    config = "extensions/src/embodichain/extensions/tasks/configs/tasks/control/slide/env.yaml"
    test = "tests/gym/envs/tasks/test_slide.py"
    other = "tests/test_drawer.py"
    video = "tests/test_video.py"
    train = "embodichain/learning/rl/train.py"
    _write(
        tmp_path,
        source,
        "@register_env('Slide-v1', supports_rl=True)\nclass Slide: pass\n",
    )
    for f in [other, video]:
        _write(tmp_path, f, "def test_cuda(): pass\n")
    _write(tmp_path, test, "def test_cuda(): assert launch('Slide-v1')\n")
    manifest = _manifest(
        rules=[dict(paths=["extensions/**", train], tests=[test])],
        full_pr_if=["pyproject.toml"],
    )
    manifest["gpu_tests_if"] = {other: ["embodichain/drawer.py"], video: [train]}
    changed = [ChangedPath(p, status="A") for p in (source, config, test, train)]

    def plan(*extra: str) -> select_tests.TestPlan:
        return build_plan(
            tmp_path,
            [*changed, *(ChangedPath(p) for p in extra)],
            manifest,
            diff_text=f"+++ b/{source}\n+@register_env('Slide-v1', supports_rl=True)",
        )

    result = plan()
    assert result.mode == "full-pr"
    assert result.to_dict()["deferred_gpu"] == [other]
    assert f"--ignore={other}" in dict(build_commands(result.to_dict()))["gpu"]
    for path in [other, "pyproject.toml", "tests/helpers.py", "embodichain/unknown.py"]:
        assert not plan(path).deferred_gpu
    assert not build_plan(tmp_path, changed, manifest, force_full=True).deferred_gpu
    _write(tmp_path, test, "def test_cuda(): assert launch('Unrelated-v1')\n")
    assert not plan().deferred_gpu


@pytest.mark.parametrize(
    "source_path",
    [
        "embodichain/lab/sim/atomic_skills/primitives/hand_over.py",
        "embodichain/lab/sim/atomic_skills/_grasp_selection.py",
        "embodichain/lab/sim/affordance/grasp/grasp_validation.py",
        "embodichain/lab/sim/affordance/grasp/labeling.py",
        "examples/sim/atomic_skill/handover.py",
    ],
)
def test_handover_dependencies_select_full_budget_handoffs(source_path: str) -> None:
    """Keep both slow handoffs in partial and fallback PR plans without PyYAML."""
    root = Path(__file__).resolve().parents[2]
    plan = build_plan(
        root,
        [ChangedPath(source_path)],
        load_manifest(root / ".ci/test-impact.toml"),
        map_data={"topics": []},
    )
    outcomes = "tests/examples/atomic_skill/test_grasp_outcomes.py"
    assert plan.slow_lanes == {"slow-gpu": [outcomes]}
    commands = dict(build_commands(plan.to_dict(), lanes=["gpu"]))
    assert "not slow and gpu" in commands["gpu"]
    assert "slow and gpu" in commands["slow-gpu"]
    assert outcomes in commands["slow-gpu"]


def test_repository_manifest_maps_ik_tutorial_to_its_behavior_contracts() -> None:
    root = Path(__file__).resolve().parents[2]
    manifest = load_manifest(root / ".ci/test-impact.toml")

    plan = build_plan(
        root,
        [ChangedPath("scripts/tutorials/sim/ik_manipulability_selection.py")],
        manifest,
        map_data={"topics": []},
    )

    assert plan.mode == "partial"
    assert {
        "tests/sim/test_ik_manipulability_tutorial.py",
        "tests/sim/motion/solvers/test_ik_manipulability_selection.py",
        "tests/visualization/test_example_tutorial_coverage.py",
    } <= set(plan.selectors)


@pytest.mark.parametrize(
    "source_path",
    [
        "embodichain/lab/scripts/preview_widgets/new_unknown.py",
        "scripts/tutorials/atomic_skill/nested/new_unknown.py",
        "scripts/tutorials/visualization/nested/new_unknown.py",
    ],
)
def test_repository_manifest_keeps_nested_unknown_scripts_conservative(
    source_path: str,
) -> None:
    root = Path(__file__).resolve().parents[2]
    manifest = load_manifest(root / ".ci/test-impact.toml")

    plan = build_plan(
        root,
        [ChangedPath(source_path)],
        manifest,
        map_data={"topics": []},
    )

    assert plan.mode == "full-pr"
    assert "no impact rule or topic" in (plan.fallback_reason or "")


def test_data_pipeline_rule_covers_dataset_functor_consumer() -> None:
    root = Path(__file__).resolve().parents[2]
    manifest = load_manifest(root / ".ci/test-impact.toml")
    rule = next(rule for rule in manifest["rules"] if rule.get("id") == "data-pipeline")

    assert any(
        path_matches(
            "tests/gym/envs/managers/test_dataset_functors.py",
            pattern,
        )
        for pattern in rule["tests"]
    )
    plan = build_plan(
        root,
        [ChangedPath("embodichain/data_pipeline/depth_video/codec.py")],
        manifest,
        map_data={},
    )
    assert "tests/gym/envs/managers/test_dataset_functors.py" in plan.selectors


@pytest.mark.parametrize(
    ("asset_path", "payload"),
    [
        ("tests/data_pipeline/assets/depth.mp4", b"\x00\xff\x99"),
        ("tests/data_pipeline/assets/test_depth.mp4", b"\x00\xff\x99"),
        ("tests/data_pipeline/assets/annotations.json", b'{"fps": 30}\n'),
    ],
)
@pytest.mark.parametrize("global_change", [False, True])
def test_changed_test_asset_selects_full_coverage_without_parsing_media(
    tmp_path: Path, asset_path: str, payload: bytes, global_change: bool
) -> None:
    _write(tmp_path, asset_path)
    (tmp_path / asset_path).write_bytes(payload)
    _write(tmp_path, "tests/test_reader.py", "def test_read(): pass\n")
    changed = [ChangedPath(asset_path)]
    if global_change:
        changed.append(ChangedPath(".github/workflows/main.yml"))

    plan = build_plan(
        tmp_path,
        changed,
        _manifest(full_pr_if=[".github/**"]),
        map_data={"topics": []},
    )

    assert plan.mode == "full-pr"
    assert plan.selectors == ["tests"]
    assert all(asset_path not in selectors for selectors in plan.lanes.values())


def test_changed_test_asset_preserves_explicit_slow_test_coverage(
    tmp_path: Path,
) -> None:
    asset_path = "tests/assets/depth.mp4"
    _write(tmp_path, asset_path)
    (tmp_path / asset_path).write_bytes(b"\xff")
    slow_test = "tests/test_slow_reader.py"
    _write(
        tmp_path,
        slow_test,
        "import pytest\n@pytest.mark.slow\ndef test_read(): pass\n",
    )

    plan = build_plan(
        tmp_path,
        [ChangedPath(asset_path), ChangedPath(slow_test)],
        _manifest(),
        map_data={"topics": []},
    )

    assert plan.mode == "full-pr"
    assert plan.slow_lanes == {"slow-fast": [slow_test]}


def test_documentation_media_keeps_documentation_only_coverage(tmp_path: Path) -> None:
    asset_path = "tests/docs/assets/preview.png"
    _write(tmp_path, asset_path)
    (tmp_path / asset_path).write_bytes(b"\xff")
    _write(tmp_path, "tests/docs/test_preview.py", "def test_preview(): pass\n")

    plan = build_plan(
        tmp_path,
        [ChangedPath(asset_path)],
        _manifest(),
        map_data={"topics": []},
    )

    assert plan.mode == "docs-only"
    assert plan.lanes == {"docs": ["tests/docs"]}
    assert plan.slow_lanes == {}


def test_manifest_rejects_partial_rule_without_tests(tmp_path: Path) -> None:
    path = tmp_path / "test-impact.toml"
    path.write_text(
        'version = 1\n[[rules]]\npaths = ["embodichain/feature.py"]\n',
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="missing test selectors"):
        load_manifest(path)


def test_collect_changed_paths_preserves_renames(tmp_path: Path, monkeypatch) -> None:
    output = "R100\0old/module.py\0new/module.py\0M\0tests/test_new.py\0"
    monkeypatch.setattr(select_tests, "_git_output", lambda *_args: output)

    changed = collect_changed_paths(tmp_path, "base", "head")

    assert changed == [
        ChangedPath("new/module.py", status="R", old_path="old/module.py"),
        ChangedPath("tests/test_new.py", status="M"),
    ]


def test_rule_and_reverse_imports_select_consumer_tests(tmp_path: Path) -> None:
    _write(tmp_path, "embodichain/utils/nms.py", "def pose_nms():\n    return []\n")
    _write(
        tmp_path,
        "embodichain/toolkits/grasp.py",
        "from importlib import import_module\n"
        "pose_nms = import_module('embodichain.utils.nms').pose_nms\n",
    )
    _write(
        tmp_path,
        "tests/utils/test_nms.py",
        "from embodichain.utils.nms import pose_nms\n\ndef test_nms():\n    pose_nms()\n",
    )
    _write(
        tmp_path,
        "tests/toolkits/test_grasp.py",
        "from embodichain.toolkits.grasp import pose_nms\n\ndef test_grasp():\n    pose_nms()\n",
    )
    manifest = _manifest(
        rules=[
            {
                "id": "pose-nms",
                "paths": ["embodichain/utils/nms.py"],
                "tests": ["tests/utils/test_nms.py"],
                "resource_hints": ["gpu"],
                "risk": "medium",
                "include_reverse": True,
            }
        ],
        always=["tests/utils/test_nms.py"],
    )

    plan = build_plan(
        tmp_path,
        [ChangedPath("embodichain/utils/nms.py")],
        manifest,
    )

    assert plan.mode == "partial"
    assert "tests/utils/test_nms.py" in plan.selectors
    assert "tests/toolkits/test_grasp.py" in plan.selectors
    assert "gpu" in plan.resource_hints
    assert "gpu" in plan.lanes
    assert "reverse-import" in plan.reasons["tests/toolkits/test_grasp.py"]


def test_global_path_forces_full_pr_plan(tmp_path: Path) -> None:
    _write(tmp_path, "tests/test_smoke.py", "def test_smoke(): pass\n")
    manifest = _manifest(full_pr_if=["pyproject.toml"])

    plan = build_plan(tmp_path, [ChangedPath("pyproject.toml")], manifest)

    assert plan.mode == "full-pr"
    assert plan.selectors == ["tests"]
    assert plan.fallback_reason == "global-risk path: pyproject.toml"
    assert set(plan.lanes) == {"docs", "fast", "sim", "distributed", "gpu"}


def test_unmapped_source_falls_back_to_full_pr(tmp_path: Path) -> None:
    _write(tmp_path, "embodichain/new_module.py", "VALUE = 1\n")
    plan = build_plan(
        tmp_path,
        [ChangedPath("embodichain/new_module.py", status="A")],
        _manifest(),
    )

    assert plan.mode == "full-pr"
    assert "no impact rule or topic" in (plan.fallback_reason or "")


def test_mixed_diff_does_not_hide_an_unmapped_source(tmp_path: Path) -> None:
    _write(tmp_path, "tests/test_feature.py", "def test_feature(): pass\n")
    manifest = _manifest(
        rules=[
            {
                "paths": ["embodichain/feature.py"],
                "tests": ["tests/test_feature.py"],
            }
        ],
        always=["tests/test_feature.py"],
    )

    plan = build_plan(
        tmp_path,
        [ChangedPath("embodichain/feature.py"), ChangedPath("embodichain/unknown.py")],
        manifest,
    )

    assert plan.mode == "full-pr"
    assert "embodichain/unknown.py" in (plan.fallback_reason or "")


def test_mixed_diff_keeps_topic_fallback_for_unruled_source(tmp_path: Path) -> None:
    _write(tmp_path, "embodichain/leaf.py", "VALUE = 1\n")
    _write(tmp_path, "embodichain/domain.py", "VALUE = 2\n")
    _write(tmp_path, "tests/test_leaf.py", "def test_leaf(): pass\n")
    _write(tmp_path, "tests/test_domain.py", "def test_domain(): pass\n")
    manifest = _manifest(
        rules=[
            {
                "paths": ["embodichain/leaf.py"],
                "tests": ["tests/test_leaf.py"],
            }
        ],
        topics={"domain": {"tests": ["tests/test_domain.py"]}},
    )
    map_data = {
        "topics": [{"id": "domain", "source_of_truth": ["embodichain/domain.py"]}]
    }

    plan = build_plan(
        tmp_path,
        [ChangedPath("embodichain/leaf.py"), ChangedPath("embodichain/domain.py")],
        manifest,
        map_data=map_data,
    )

    assert plan.mode == "partial"
    assert set(plan.selectors) == {"tests/test_leaf.py", "tests/test_domain.py"}


def test_topic_without_tests_does_not_pass_on_smoke_only(tmp_path: Path) -> None:
    _write(tmp_path, "tests/test_smoke.py", "def test_smoke(): pass\n")
    map_data = {
        "topics": [{"id": "new-domain", "source_of_truth": ["embodichain/new.py"]}]
    }

    plan = build_plan(
        tmp_path,
        [ChangedPath("embodichain/new.py")],
        _manifest(always=["tests/test_smoke.py"]),
        map_data=map_data,
    )

    assert plan.mode == "full-pr"
    assert "no runnable test mapping" in (plan.fallback_reason or "")


def test_deleted_test_falls_back_to_full_pr(tmp_path: Path) -> None:
    plan = build_plan(
        tmp_path,
        [ChangedPath("tests/test_removed.py", status="D")],
        _manifest(),
    )

    assert plan.mode == "full-pr"
    assert "deleted test path" in (plan.fallback_reason or "")


def test_changed_slow_test_gets_a_narrow_slow_lane(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "tests/test_slow.py",
        "import pytest\n\n@pytest.mark.slow\ndef test_slow(): pass\n",
    )
    plan = build_plan(
        tmp_path,
        [ChangedPath("tests/test_slow.py")],
        _manifest(),
    )

    assert plan.mode == "partial"
    assert plan.slow_lanes == {"slow-fast": ["tests/test_slow.py"]}


def test_changed_slow_file_keeps_cpu_and_gpu_cases(tmp_path: Path) -> None:
    selector = "tests/test_mixed.py"
    _write(
        tmp_path,
        selector,
        "import pytest\n"
        "@pytest.mark.slow\ndef test_cpu(): pass\n"
        "@pytest.mark.slow\n@pytest.mark.gpu\ndef test_gpu(): pass\n",
    )

    plan = build_plan(tmp_path, [ChangedPath(selector)], _manifest())
    commands = dict(build_commands(plan.to_dict()))

    assert plan.mode == "partial"
    assert plan.slow_lanes == {"slow-fast": [selector], "slow-gpu": [selector]}
    assert "slow and not requires_sim and not gpu" in commands["slow-fast"]
    assert "slow and gpu" in commands["slow-gpu"]
    assert "--run-gpu" in commands["slow-gpu"]


def test_non_slow_gpu_marker_does_not_create_slow_gpu_lane(tmp_path: Path) -> None:
    selector = "tests/test_cpu_slow.py"
    _write(
        tmp_path,
        selector,
        "import pytest\n"
        "@pytest.mark.slow\ndef test_cpu(): pass\n"
        "@pytest.mark.gpu\ndef test_gpu_smoke(): pass\n",
    )

    plan = build_plan(tmp_path, [ChangedPath(selector)], _manifest())

    assert plan.slow_lanes == {"slow-fast": [selector]}


def test_parameter_level_slow_marker_gets_a_slow_lane(tmp_path: Path) -> None:
    selector = "tests/test_parameter_slow.py"
    _write(
        tmp_path,
        selector,
        "import pytest\n"
        "@pytest.mark.parametrize('value', [pytest.param(1, marks=pytest.mark.slow)])\n"
        "def test_parameter(value): pass\n",
    )

    plan = build_plan(tmp_path, [ChangedPath(selector)], _manifest())

    assert plan.slow_lanes == {"slow-fast": [selector]}


def test_sim_gpu_slow_case_skips_irrelevant_fast_lane(tmp_path: Path) -> None:
    selector = "tests/sim/test_sim_slow.py"
    _write(
        tmp_path,
        selector,
        "import pytest\n"
        "@pytest.mark.slow\n@pytest.mark.requires_sim\n@pytest.mark.gpu\n"
        "def test_sim_gpu(): pass\n",
    )

    plan = build_plan(tmp_path, [ChangedPath(selector)], _manifest())

    assert plan.slow_lanes == {"slow-gpu": [selector]}


def test_slow_rows_in_sim_directory_reach_all_resource_lanes(tmp_path: Path) -> None:
    file = "tests/sim/test_mixed.py"
    _write(
        tmp_path,
        file,
        """import pytest
@pytest.mark.no_sim
@pytest.mark.slow
def test_cpu(): pass
@pytest.mark.requires_sim
@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_placement(device): pass
""",
    )
    plan = build_plan(tmp_path, [ChangedPath(file)], _manifest())
    assert plan.slow_lanes == {
        lane: [file] for lane in ["slow-fast", "slow-gpu", "slow-sim"]
    }


def test_changed_slow_docs_test_stays_in_docs_lane(tmp_path: Path) -> None:
    selector = "tests/docs/test_slow.py"
    _write(
        tmp_path, selector, "import pytest\n@pytest.mark.slow\ndef test_slow(): pass\n"
    )

    plan = build_plan(tmp_path, [ChangedPath(selector)], _manifest())
    commands = dict(build_commands(plan.to_dict(), lanes=["docs"]))

    assert plan.mode == "docs-only"
    assert plan.slow_lanes == {"slow-docs": [selector]}
    assert "--confcutdir=tests/docs" in commands["slow-docs"]
    assert commands["slow-docs"][-2:] == ["-m", "slow"]


def test_slow_marker_in_fixture_text_does_not_force_full(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "tests/test_selector.py",
        'MARKER_TEXT = "pytest.mark.slow"\n\ndef test_selector(): pass\n',
    )

    plan = build_plan(
        tmp_path,
        [ChangedPath("tests/test_selector.py")],
        _manifest(),
    )

    assert plan.mode == "partial"


def test_changed_slow_test_keeps_full_pr_with_global_change(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "tests/test_slow.py",
        "import pytest\n\npytestmark = pytest.mark.slow\n\ndef test_slow(): pass\n",
    )

    plan = build_plan(
        tmp_path,
        [ChangedPath("pyproject.toml"), ChangedPath("tests/test_slow.py")],
        _manifest(full_pr_if=["pyproject.toml"]),
    )

    assert plan.mode == "full-pr"
    assert plan.slow_lanes == {"slow-fast": ["tests/test_slow.py"]}


def test_docs_only_plan_has_no_hardware_lanes(tmp_path: Path) -> None:
    _write(tmp_path, "tests/docs/test_docs.py", "def test_docs(): pass\n")
    plan = build_plan(
        tmp_path,
        [ChangedPath("docs/source/index.rst")],
        _manifest(),
    )

    assert plan.mode == "docs-only"
    assert plan.lanes == {"docs": ["tests/docs"]}
    assert plan.install == {"gensim": False, "curobo": False}


def test_design_document_is_docs_only(tmp_path: Path) -> None:
    _write(tmp_path, "tests/docs/test_docs.py", "def test_docs(): pass\n")

    plan = build_plan(
        tmp_path,
        [ChangedPath("design/ci.md")],
        _manifest(),
    )

    assert plan.mode == "docs-only"


def test_nested_readme_is_docs_only(tmp_path: Path) -> None:
    plan = build_plan(
        tmp_path,
        [ChangedPath("scripts/tutorials/visualization/README.md")],
        _manifest(),
        map_data={"topics": []},
    )

    assert plan.mode == "docs-only"


def test_changed_test_does_not_expand_a_whole_topic(tmp_path: Path) -> None:
    _write(tmp_path, "tests/sim/test_changed.py", "def test_changed(): pass\n")
    _write(tmp_path, "tests/sim/test_contract.py", "def test_contract(): pass\n")
    _write(tmp_path, "tests/sim/test_unrelated.py", "def test_unrelated(): pass\n")
    map_data = {
        "topics": [
            {
                "id": "simulation-system",
                "source_of_truth": ["embodichain/lab/sim/"],
                "watch_paths": ["tests/sim/"],
                "related_topics": [],
            }
        ]
    }
    manifest = _manifest(
        topics={
            "simulation-system": {
                "tests": ["tests/sim/**"],
                "contracts": ["tests/sim/test_contract.py"],
            }
        }
    )

    plan = build_plan(
        tmp_path,
        [ChangedPath("tests/sim/test_changed.py")],
        manifest,
        map_data=map_data,
    )

    assert "tests/sim/test_changed.py" in plan.selectors
    assert "tests/sim/test_contract.py" in plan.selectors
    assert "tests/sim/test_unrelated.py" not in plan.selectors


def test_related_topics_add_contracts_without_full_topic_tests(tmp_path: Path) -> None:
    _write(tmp_path, "embodichain/feature.py", "VALUE = 1\n")
    _write(tmp_path, "tests/test_feature.py", "def test_feature(): pass\n")
    _write(tmp_path, "tests/test_contract.py", "def test_contract(): pass\n")
    _write(tmp_path, "tests/test_unrelated.py", "def test_unrelated(): pass\n")
    map_data = {
        "topics": [
            {
                "id": "feature",
                "source_of_truth": ["embodichain/feature.py"],
                "related_topics": ["consumer"],
            },
            {"id": "consumer", "source_of_truth": [], "related_topics": []},
        ]
    }
    manifest = _manifest(
        topics={
            "feature": {"tests": ["tests/test_feature.py"]},
            "consumer": {
                "tests": ["tests/test_unrelated.py"],
                "contracts": ["tests/test_contract.py"],
            },
        }
    )

    plan = build_plan(
        tmp_path,
        [ChangedPath("embodichain/feature.py")],
        manifest,
        map_data=map_data,
    )

    assert "tests/test_feature.py" in plan.selectors
    assert "tests/test_contract.py" in plan.selectors
    assert "tests/test_unrelated.py" not in plan.selectors


def test_manifest_globs_expand_to_pytest_paths(tmp_path: Path) -> None:
    _write(tmp_path, "embodichain/lab/sim/objects/rigid.py", "VALUE = 1\n")
    _write(tmp_path, "tests/sim/objects/test_rigid.py", "def test_rigid(): pass\n")
    _write(
        tmp_path,
        "tests/sim/objects/test_articulation.py",
        "def test_articulation(): pass\n",
    )
    manifest = _manifest(
        rules=[
            {
                "id": "sim-objects",
                "paths": ["embodichain/lab/sim/objects/**"],
                "tests": ["tests/sim/objects/**"],
            }
        ]
    )

    plan = build_plan(
        tmp_path,
        [ChangedPath("embodichain/lab/sim/objects/rigid.py")],
        manifest,
    )

    assert "tests/sim/objects/test_rigid.py" in plan.selectors
    assert "tests/sim/objects/test_articulation.py" in plan.selectors
    assert all("*" not in selector for selector in plan.selectors)


def test_changed_registration_line_escalates_risk(tmp_path: Path) -> None:
    _write(tmp_path, "embodichain/feature.py", "def feature(): pass\n")
    manifest = _manifest(
        rules=[
            {
                "id": "feature",
                "paths": ["embodichain/feature.py"],
                "tests": [],
                "risk": "low",
            }
        ]
    )
    plan = build_plan(
        tmp_path,
        [ChangedPath("embodichain/feature.py")],
        manifest,
        diff_text="@@ -1 +1,2 @@\n+register_env('new')\n",
    )

    assert plan.mode == "full-pr"
    assert plan.risk == "high"


def test_import_graph_parse_warning_forces_full_pr(tmp_path: Path) -> None:
    _write(tmp_path, "embodichain/feature.py", "VALUE = 1\n")
    _write(tmp_path, "embodichain/broken.py", "def broken(:\n")
    _write(tmp_path, "tests/test_feature.py", "def test_feature(): pass\n")
    manifest = _manifest(
        rules=[
            {
                "id": "feature",
                "paths": ["embodichain/feature.py"],
                "tests": ["tests/test_feature.py"],
                "include_reverse": True,
            }
        ]
    )

    plan = build_plan(
        tmp_path,
        [ChangedPath("embodichain/feature.py")],
        manifest,
    )

    assert plan.mode == "full-pr"
    assert plan.risk == "high"
    assert plan.graph_warnings


def test_reverse_import_of_shared_fixture_forces_full_pr(tmp_path: Path) -> None:
    _write(tmp_path, "embodichain/feature.py", "VALUE = 1\n")
    _write(
        tmp_path,
        "tests/conftest.py",
        "from embodichain.feature import VALUE\n",
    )
    _write(tmp_path, "tests/test_feature.py", "def test_feature(): pass\n")
    map_data = {
        "topics": [
            {
                "id": "feature",
                "source_of_truth": ["embodichain/feature.py"],
                "watch_paths": [],
                "related_topics": [],
            }
        ]
    }
    manifest = _manifest(topics={"feature": {"tests": ["tests/test_feature.py"]}})

    plan = build_plan(
        tmp_path,
        [ChangedPath("embodichain/feature.py")],
        manifest,
        map_data=map_data,
    )

    assert plan.mode == "full-pr"
    assert "shared test fixture" in (plan.fallback_reason or "")


def test_force_full_includes_slow_lanes(tmp_path: Path) -> None:
    _write(tmp_path, "tests/test_smoke.py", "def test_smoke(): pass\n")
    plan = build_plan(
        tmp_path,
        [ChangedPath("embodichain/feature.py")],
        _manifest(),
        force_full=True,
    )

    assert plan.mode == "full"
    assert plan.slow_lanes == {}
    commands = dict(build_commands(plan.to_dict()))
    assert "not slow" not in commands["fast"]
    assert "not slow" not in commands["sim"]
    assert "slow or not slow" in commands["docs"]


def test_partial_commands_keep_resource_boundaries() -> None:
    plan = {
        "version": 1,
        "mode": "partial",
        "lanes": {
            "fast": ["tests/utils/test_nms.py"],
            "gpu": ["tests/utils/test_nms.py"],
        },
    }

    commands = dict(build_commands(plan))

    assert "not slow and not requires_sim and not gpu" in commands["fast"]
    assert "not slow and gpu" in commands["gpu"]
    assert "--run-gpu" in commands["gpu"]
    assert "-n" in commands["fast"]


def test_default_lane_order_runs_gpu_before_simulation() -> None:
    plan = {
        "version": 1,
        "mode": "partial",
        "lanes": {
            "sim": ["tests/sim/test_sample.py"],
            "distributed": ["tests/learning/test_rl_distributed.py"],
            "gpu": ["tests/utils/test_nms.py"],
        },
    }

    commands = build_commands(plan)

    assert [lane for lane, _command in commands] == [
        "distributed",
        "gpu",
        "sim",
    ]


def test_impacted_slow_lanes_run_after_regular_resource_lanes() -> None:
    plan = {
        "version": 1,
        "mode": "full-pr",
        "lanes": {
            "fast": ["tests"],
            "gpu": ["tests"],
            "sim": ["tests"],
        },
        "slow_lanes": {"slow-fast": ["tests/utils/test_nms.py"]},
    }

    commands = build_commands(plan)

    assert [lane for lane, _command in commands] == [
        "fast",
        "gpu",
        "sim",
        "slow-fast",
    ]


def test_partial_commands_run_only_impacted_slow_selectors() -> None:
    plan = {
        "version": 1,
        "mode": "full-pr",
        "lanes": {"fast": ["tests"]},
        "slow_lanes": {"slow-fast": ["tests/utils/test_nms.py"]},
    }

    commands = dict(build_commands(plan))

    assert "not slow" in " ".join(commands["fast"])
    assert "slow and not requires_sim and not gpu" in " ".join(commands["slow-fast"])
    assert "tests/utils/test_nms.py" in commands["slow-fast"]
    assert commands["slow-fast"][-5:] == [
        "--ignore=tests/docs",
        "-n",
        "4",
        "--dist",
        "load",
    ]


def test_slow_lane_can_run_without_a_regular_selector() -> None:
    plan = {
        "version": 1,
        "mode": "partial",
        "lanes": {},
        "slow_lanes": {"slow-gpu": ["tests/sim/test_slow_gpu.py"]},
    }

    commands = dict(build_commands(plan, lanes=["gpu"]))

    assert "slow and gpu" in " ".join(commands["slow-gpu"])
    assert "--run-gpu" in commands["slow-gpu"]


def test_runner_rejects_selectors_outside_tests() -> None:
    plan = {
        "version": 1,
        "mode": "partial",
        "lanes": {"fast": ["embodichain/private.py"]},
    }

    with pytest.raises(RuntimeError, match="outside tests"):
        build_commands(plan)


def test_runner_rejects_unexpanded_globs() -> None:
    plan = {
        "version": 1,
        "mode": "partial",
        "lanes": {"fast": ["tests/utils/test_*.py"]},
    }

    with pytest.raises(RuntimeError, match="unexpanded"):
        build_commands(plan)


@pytest.mark.parametrize("slow", [False, True], ids=["fast", "slow-fast"])
@pytest.mark.parametrize("override", [None, "3"], ids=["default", "override"])
def test_runner_budgets_cpu_threads_without_changing_parent_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slow: bool, override: str | None
) -> None:
    variables = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    for variable in variables:
        if override is None:
            monkeypatch.delenv(variable, raising=False)
        else:
            monkeypatch.setenv(variable, override)
    monkeypatch.setenv("EMBODICHAIN_TEST_ENV_SENTINEL", "inherited")
    parent_environment = dict(os.environ)
    environments: list[dict[str, str] | None] = []

    def run(
        *_args: object, env: dict[str, str] | None = None, **_kwargs: object
    ) -> SimpleNamespace:
        environments.append(env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_test_plan.subprocess, "run", run)
    plan = {
        "version": 1,
        "mode": "partial",
        "lanes": {} if slow else {"fast": ["tests/test_sample.py"]},
        "slow_lanes": {"slow-fast": ["tests/test_sample.py"]} if slow else {},
    }

    assert run_test_plan.run_plan(plan, root=tmp_path, lanes=["fast"]) == 0
    assert len(environments) == 1
    assert environments[0] == {
        **parent_environment,
        **{
            variable: override if override is not None else "1"
            for variable in variables
        },
    }
    assert environments[0] is not os.environ
    assert dict(os.environ) == parent_environment


def test_runner_preserves_environment_in_serial_resource_lanes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environments: list[dict[str, str] | None] = []

    def run(
        command: list[str], env: dict[str, str] | None = None, **_kwargs: object
    ) -> SimpleNamespace:
        environments.append(env)
        _write_collection_manifest(command, ["tests/test_sample.py"])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_test_plan.subprocess, "run", run)
    selectors = {
        "docs": ["tests/docs/test_sample.py"],
        "distributed": ["tests/learning/test_rl_distributed.py"],
        "gpu": ["tests/test_sample.py"],
        "sim": ["tests/test_sample.py"],
    }
    plan = {
        "version": 1,
        "mode": "partial",
        "lanes": selectors,
        "slow_lanes": {f"slow-{lane}": paths for lane, paths in selectors.items()},
    }

    assert run_test_plan.run_plan(plan, root=tmp_path) == 0
    assert environments == [None] * 12


def test_runner_distinguishes_empty_optional_lane_from_docs(
    tmp_path: Path, monkeypatch
) -> None:
    def run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        _write_collection_manifest(command, [])
        return SimpleNamespace(returncode=5)

    monkeypatch.setattr(run_test_plan.subprocess, "run", run)
    plan = {
        "version": 1,
        "mode": "partial",
        "selectors": ["tests/test_sample.py"],
        "lanes": {"sim": ["tests/test_sample.py"], "docs": ["tests/docs"]},
    }

    assert run_test_plan.run_plan(plan, root=tmp_path, lanes=["sim"]) == 0
    assert run_test_plan.run_plan(plan, root=tmp_path, lanes=["docs"]) == 5

    slow_plan = {
        "version": 1,
        "mode": "partial",
        "selectors": ["tests/test_sample.py"],
        "lanes": {"gpu": ["tests/test_sample.py"]},
        "slow_lanes": {"slow-gpu": ["tests/test_sample.py"]},
    }
    assert run_test_plan.run_plan(slow_plan, root=tmp_path, lanes=["gpu"]) == 0

    slow_docs_plan = {
        "version": 1,
        "mode": "docs-only",
        "selectors": ["tests/docs"],
        "lanes": {},
        "slow_lanes": {"slow-docs": ["tests/docs/test_sample.py"]},
    }
    assert run_test_plan.run_plan(slow_docs_plan, root=tmp_path, lanes=["docs"]) == 5


def _write_collection_manifest(command: list[str], files: list[str]) -> Path | None:
    option = next(
        (arg for arg in command if arg.startswith("--ci-collect-manifest=")), None
    )
    if option is None:
        return None
    path = Path(option.split("=", 1)[1])
    nodes = [f"{file}::TestContract::test_selected" for file in files]
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "files": files,
                "nodeids": nodes,
                "markers": {node: ["requires_sim"] for node in nodes},
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    "lane",
    ["gpu", "sim", "slow-gpu", "slow-sim"],
    ids=["accelerator", "simulation", "slow-accelerator", "slow-simulation"],
)
@pytest.mark.parametrize(
    "no_finalize_resource_lanes,freeze_native_imports",
    [(False, False), (True, False), (True, True)],
)
def test_runner_narrows_native_resource_nodes_and_preserves_original_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lane: str,
    no_finalize_resource_lanes: bool,
    freeze_native_imports: bool,
) -> None:
    original_selectors = [
        "tests/empty.py",
        "tests/resources",
        "tests/selected.py::TestContract::test_selected",
    ]
    files = [
        "tests/resources/test_first.py",
        "tests/resources/test_second.py",
        "tests/selected.py",
    ]
    calls = []

    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append((command, kwargs))
        manifest = _write_collection_manifest(command, files)
        if manifest is None:
            expected = next(
                arg for arg in command if arg.startswith("--ci-expected-collection=")
            )
            assert (
                json.loads(Path(expected.split("=", 1)[1]).read_text())["files"]
                == files
            )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_test_plan.subprocess, "run", run)
    slow = lane.startswith("slow-")
    base_lane = lane.removeprefix("slow-")
    plan = {
        "version": 1,
        "mode": "partial" if slow else "full",
        "lanes": {} if slow else {lane: original_selectors},
        "slow_lanes": {lane: original_selectors} if slow else {},
    }
    original = dict(build_commands(plan, lanes=[base_lane]))[lane]

    assert (
        run_test_plan.run_plan(
            plan,
            root=tmp_path,
            lanes=[base_lane],
            no_finalize_resource_lanes=no_finalize_resource_lanes,
            freeze_native_imports=freeze_native_imports,
        )
        == 0
    )

    assert len(calls) == 2
    discovery, execution = calls[0][0], calls[1][0]
    assert discovery[: len(original)] == original
    assert execution[2] == (
        "scripts.ci.pytest_no_finalize" if no_finalize_resource_lanes else "pytest"
    )
    assert "--collect-only" in discovery and "--collect-only" not in execution
    marker_index = execution.index("-m", 3)
    assert ("--freeze-native-imports" in execution) == freeze_native_imports
    assert "--freeze-native-imports" not in discovery
    node_start = 5 if freeze_native_imports else 4
    assert execution[node_start:marker_index] == [
        f"{file}::TestContract::test_selected" for file in files
    ]
    original_options = original[original.index("-m", 3) :]
    assert execution[marker_index : marker_index + len(original_options)] == (
        original_options
    )
    diagnostics = [
        "--exitfirst",
        "--verbose",
        "--tb=short",
        "-o",
        "faulthandler_timeout=120",
    ]
    assert execution[marker_index + len(original_options) : -1] == diagnostics
    assert "--exitfirst" not in discovery and "--verbose" not in discovery
    assert all(
        kwargs["env"] is None and kwargs["cwd"] == tmp_path for _, kwargs in calls
    )


@pytest.mark.parametrize("fail_chunk", [None, 1])
def test_resource_lane_restarts_native_process_between_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_chunk: int | None
) -> None:
    """Chunking preserves the discovered selection and stops on first failure."""
    nodes = [
        "tests/a.py::test_one",
        "tests/a.py::test_two",
        "tests/b.py::test_one",
        "tests/c.py::test_one",
        "tests/c.py::test_two",
    ]
    chunks: list[list[str]] = []
    monkeypatch.setattr(run_test_plan, "_GPU_NODES_PER_PROCESS", 2)

    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
        collected = next(
            (arg for arg in command if arg.startswith("--ci-collect-manifest=")), None
        )
        if collected is not None:
            Path(collected.split("=", 1)[1]).write_text(
                json.dumps(
                    {
                        "version": 1,
                        "files": ["tests/a.py", "tests/b.py", "tests/c.py"],
                        "nodeids": nodes,
                        "markers": {node: ["gpu"] for node in nodes},
                    }
                ),
                encoding="utf-8",
            )
            return SimpleNamespace(returncode=0)
        expected = next(
            arg for arg in command if arg.startswith("--ci-expected-collection=")
        )
        recorded = json.loads(Path(expected.split("=", 1)[1]).read_text())
        selected = command[5 : command.index("-m", 3)]
        assert selected == recorded["nodeids"]
        assert recorded["files"] == list(
            dict.fromkeys(node.split("::", 1)[0] for node in selected)
        )
        assert recorded["markers"] == {node: ["gpu"] for node in selected}
        chunks.append(selected)
        return SimpleNamespace(returncode=int(len(chunks) - 1 == fail_chunk))

    monkeypatch.setattr(run_test_plan.subprocess, "run", run)
    plan = {"version": 1, "mode": "full", "lanes": {"gpu": ["tests"]}}
    assert run_test_plan.run_plan(
        plan,
        root=tmp_path,
        lanes=["gpu"],
        no_finalize_resource_lanes=True,
        freeze_native_imports=True,
    ) == (0 if fail_chunk is None else 1)
    expected = [nodes[:2], nodes[2:3], nodes[3:]]
    assert chunks == expected[: 2 if fail_chunk is not None else 3]


def test_import_freezing_requires_owned_native_process(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires no_finalize_resource_lanes"):
        run_test_plan.run_plan(
            {"version": 1, "mode": "full", "lanes": {"sim": ["tests"]}},
            root=tmp_path,
            freeze_native_imports=True,
        )


@pytest.mark.parametrize("exit_code", [1, 2, 4])
def test_runner_stops_before_execution_when_resource_discovery_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exit_code: int
) -> None:
    calls = []

    def run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        calls.append(command)
        return SimpleNamespace(returncode=exit_code)

    monkeypatch.setattr(run_test_plan.subprocess, "run", run)
    plan = {"version": 1, "mode": "full", "lanes": {"sim": ["tests"]}}

    assert run_test_plan.run_plan(plan, root=tmp_path) == exit_code
    assert len(calls) == 1 and "--collect-only" in calls[0]


@pytest.mark.parametrize(
    "problem", ["missing", "version", "unsafe", "order", "markers"]
)
def test_runner_rejects_invalid_resource_collection_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    calls = []

    def run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        calls.append(command)
        path = _write_collection_manifest(command, ["tests/test_sample.py"])
        assert path is not None
        if problem == "missing":
            path.unlink()
        else:
            data = json.loads(path.read_text())
            if problem == "version":
                data["version"] = 99
            elif problem == "unsafe":
                data["files"] = ["/tmp/outside.py"]
            elif problem == "order":
                data["files"] = ["tests/other.py"]
            else:
                data["markers"] = {}
            path.write_text(json.dumps(data))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_test_plan.subprocess, "run", run)
    plan = {"version": 1, "mode": "full", "lanes": {"sim": ["tests"]}}

    with pytest.raises(RuntimeError):
        run_test_plan.run_plan(plan, root=tmp_path)
    assert len(calls) == 1


def test_runner_counts_resource_discovery_and_fresh_execution_in_lane_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = [0.0]
    calls = []

    def run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        calls.append(command)
        discovery = _write_collection_manifest(command, ["tests/test_sample.py"])
        clock[0] += 2 if discovery is not None else 5
        return SimpleNamespace(returncode=0 if discovery is not None else 1)

    monkeypatch.setattr(run_test_plan.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(run_test_plan.subprocess, "run", run)
    plan = {"version": 1, "mode": "full", "lanes": {"sim": ["tests"]}}

    assert run_test_plan.run_plan(plan, root=tmp_path) == 1
    assert len(calls) == 2
    assert "completed in 7.0s (exit 1)" in capsys.readouterr().out


def test_runner_dry_run_does_not_discover_or_execute_resource_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("dry-run must not start pytest")

    monkeypatch.setattr(run_test_plan.subprocess, "run", run)
    plan = {"version": 1, "mode": "full", "lanes": {"sim": ["tests"]}}

    assert run_test_plan.run_plan(plan, root=tmp_path, dry_run=True) == 0


@pytest.mark.parametrize(
    ("assertion", "summary", "exit_code"),
    [("True", "1 passed", 0), ("False", "1 failed", 1)],
)
def test_no_finalize_runner_preserves_pytest_result(
    tmp_path: Path, assertion: str, summary: str, exit_code: int
) -> None:
    test_file = tmp_path / "test_contract.py"
    finalizer_marker = tmp_path / "atexit-ran"
    test_file.write_text(
        "import atexit\n"
        "from pathlib import Path\n"
        f"atexit.register(lambda: Path({str(finalizer_marker)!r}).write_text('ran'))\n"
        f"def test_contract():\n    assert {assertion}\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.ci.pytest_no_finalize",
            "-q",
            str(test_file),
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == exit_code, result.stdout + result.stderr
    assert summary in result.stdout
    assert not finalizer_marker.exists()


@pytest.mark.parametrize("workers", [1, 8])
def test_cpu_worker_budget_does_not_parallelize_native_lanes(workers: int) -> None:
    plan = {
        "version": 1,
        "mode": "partial",
        "lanes": {"fast": ["tests"], "gpu": ["tests"], "sim": ["tests"]},
        "slow_lanes": {"slow-fast": ["tests"]},
    }
    commands = dict(build_commands(plan, cpu_workers=workers))
    for lane in ("fast", "slow-fast"):
        assert commands[lane][commands[lane].index("-n") + 1] == str(workers)
    for lane in ("gpu", "sim"):
        assert "-n" not in commands[lane]


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_invalid_cpu_worker_budget_is_rejected(workers: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        build_commands({"mode": "full", "lanes": {}}, cpu_workers=workers)


def test_metrics_and_duration_order_stay_inside_requested_lanes(tmp_path: Path) -> None:
    plan = {
        "mode": "full",
        "lanes": {"fast": ["tests"], "gpu": ["tests"], "sim": ["tests"]},
    }
    commands = dict(
        build_commands(
            plan, metrics_dir=tmp_path / "metrics", cpu_duration_history=tmp_path
        )
    )
    assert "--ci-duration-history" in commands["fast"]
    assert "--no-loadscope-reorder" in commands["fast"]
    for lane in ("gpu", "sim"):
        assert "--ci-duration-history" not in commands[lane]
        assert "--no-loadscope-reorder" not in commands[lane]
        assert "--ci-metrics-dir" in commands[lane]


def test_partial_cpu_history_keeps_unselected_cases_and_ignores_other_lanes(
    tmp_path: Path,
) -> None:
    from scripts.ci.duration_history import merge_history

    history = tmp_path / "history/history.json"
    history.parent.mkdir()
    history.write_text(
        json.dumps(
            {
                "version": 1,
                "phases": [
                    {"nodeid": "unselected", "group": "other", "seconds": 7.0},
                    {"nodeid": "updated", "group": "module", "seconds": 20.0},
                ],
            }
        )
    )
    metrics = tmp_path / "metrics"
    (metrics / "fast").mkdir(parents=True)
    (metrics / "gpu").mkdir()
    (metrics / "fast/gw0.json").write_text(
        json.dumps(
            {
                "exitstatus": 0,
                "phases": [
                    {"nodeid": "updated@module", "group": "module", "seconds": 1.0},
                    {"nodeid": "updated@module", "group": "module", "seconds": 2.0},
                ],
            }
        )
    )
    (metrics / "gpu/main.json").write_text(
        json.dumps(
            {
                "exitstatus": 0,
                "phases": [
                    {"nodeid": "updated", "group": "module", "seconds": 1000.0},
                ],
            }
        )
    )
    (metrics / "fast/failed.json").write_text(
        json.dumps(
            {
                "exitstatus": 1,
                "phases": [
                    {"nodeid": "unselected", "group": "other", "seconds": 9999.0},
                ],
            }
        )
    )
    merge_history(metrics, history)
    values = {
        row["nodeid"]: row["seconds"]
        for row in json.loads(history.read_text())["phases"]
    }
    assert values == {"unselected": 7.0, "updated": 3.0}


def _owned_import_gc_run(
    tmp_path: Path, program: str, preload_domain: bool = False
) -> subprocess.CompletedProcess[str]:
    """Exercise real bootstrap/exit behavior with stdlib dependency stand-ins."""
    test_file = tmp_path / "test_native_exit.py"
    test_file.write_text(program)
    wrapper = Path(__file__).parents[2] / "scripts/ci/pytest_no_finalize.py"
    driver = tmp_path / "driver.py"
    driver.write_text(f"""
import importlib.util, sys, types
spec = importlib.util.spec_from_file_location('owned_native', {str(wrapper)!r})
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
runner._NATIVE_IMPORTS = ()
if {preload_domain!r}:
    sys.modules['embodichain'] = types.ModuleType('embodichain')
    def forbidden_freeze():
        raise AssertionError('a preexisting domain graph must not be frozen')
    runner.gc.freeze = forbidden_freeze
runner.main(['--freeze-native-imports', '-q', {str(test_file)!r}])
""")
    environment = os.environ.copy()
    environment["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    environment.pop("PYTEST_ADDOPTS", None)
    environment.pop("PYTEST_PLUGINS", None)
    return subprocess.run(
        [sys.executable, str(driver)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_import_freezing_refuses_an_existing_domain(tmp_path: Path) -> None:
    result = _owned_import_gc_run(
        tmp_path, "def test_ordinary_contract(): assert True\n", preload_domain=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "domain or test modules already loaded" in result.stdout
    assert "1 passed" in result.stdout


@pytest.mark.parametrize("remaining_worlds", [0, 1])
@pytest.mark.parametrize("manager_count", [None, 0, 1])
def test_owned_import_gc_requires_native_release(
    tmp_path: Path, remaining_worlds: int, manager_count: int | None
) -> None:
    result = _owned_import_gc_run(
        tmp_path,
        f"""
import sys, types
native = types.ModuleType('dexsim')
native.get_world_num = lambda: {remaining_worlds}
sys.modules['dexsim'] = native
manager = types.ModuleType('embodichain.lab.sim.sim_manager')
manager.SimulationManager = types.SimpleNamespace(_instances={{i: object() for i in range({manager_count or 0})}})
if {manager_count is not None!r}:
    sys.modules[manager.__name__] = manager
def test_ordinary_contract(): assert True
""",
    )
    assert "1 passed" in result.stdout
    assert "static import objects" in result.stdout
    leaked = bool(remaining_worlds or manager_count)
    assert result.returncode == int(leaked), result.stdout + result.stderr
    if leaked:
        assert "native World/manager remain" in result.stderr


def test_every_map_topic_has_a_runnable_manifest_mapping() -> None:
    root = Path(__file__).resolve().parents[2]
    manifest = load_manifest(root / ".ci/test-impact.toml")
    map_data = select_tests._load_map(root / "agent_context/MAP.yaml")
    map_ids = {
        topic["id"]
        for topic in map_data.get("topics", [])
        if isinstance(topic, dict) and isinstance(topic.get("id"), str)
    }
    missing = sorted(map_ids - set(manifest.get("topics", {})))
    assert not missing, f"MAP.yaml topics missing from .ci/test-impact.toml: {missing}"


def test_deleted_doc_file_stays_docs_only(tmp_path: Path) -> None:
    _write(tmp_path, "tests/docs/test_docs.py", "def test_docs(): pass\n")
    plan = build_plan(
        tmp_path,
        [ChangedPath("docs/source/resources/publications/README.md", status="D")],
        _manifest(),
    )
    assert plan.mode == "docs-only"
    assert plan.lanes == {"docs": ["tests/docs"]}


def test_mixed_no_sim_and_real_sim_file_keeps_resource_lanes(tmp_path: Path) -> None:
    selector = "tests/sim/objects/test_mixed.py"
    _write(
        tmp_path,
        selector,
        "import pytest\n"
        "from embodichain.lab.sim import SimulationManager\n"
        "@pytest.mark.no_sim\n"
        "def test_cfg(): pass\n"
        "class TestMixedCPU:\n"
        "    def test_step(self): SimulationManager()\n"
        "class TestMixedCUDA:\n"
        "    def test_step(self): SimulationManager()\n",
    )
    plan = build_plan(tmp_path, [ChangedPath(selector)], _manifest())
    assert plan.mode == "partial"
    assert selector in plan.lanes["fast"]
    assert selector in plan.lanes["sim"]
    assert selector in plan.lanes["gpu"]


def test_parametrized_device_routes_to_accelerator_and_string_sim_stays_fast(
    tmp_path: Path,
) -> None:
    cuda_test = "tests/utils/test_device_modes.py"
    _write(
        tmp_path,
        cuda_test,
        "import pytest\n"
        "@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])\n"
        "def test_mode(device): pass\n",
    )
    string_test = "tests/test_strings.py"
    _write(
        tmp_path,
        string_test,
        "KEYWORDS = ['SimulationManager', 'requires_sim']\n"
        "def test_keywords(): assert KEYWORDS\n",
    )
    plan = build_plan(
        tmp_path,
        [ChangedPath(cuda_test), ChangedPath(string_test)],
        _manifest(),
    )
    assert plan.mode == "partial"
    assert cuda_test in plan.lanes["gpu"]
    assert string_test not in plan.lanes.get("sim", [])


def test_directory_glob_rule_does_not_broadcast_hints_to_cpu_tests(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "embodichain/pkg/mod.py", "X = 1\n")
    _write(tmp_path, "tests/pkg/test_cpu.py", "def test_cpu(): pass\n")
    _write(
        tmp_path,
        "tests/pkg/test_gpu.py",
        "import pytest\n@pytest.mark.gpu\ndef test_gpu(): pass\n",
    )
    manifest = _manifest(
        rules=[
            {
                "id": "pkg",
                "paths": ["embodichain/pkg/**"],
                "tests": ["tests/pkg/**"],
                "resource_hints": ["sim", "gpu"],
            }
        ]
    )
    plan = build_plan(tmp_path, [ChangedPath("embodichain/pkg/mod.py")], manifest)
    assert plan.mode == "partial"
    assert plan.lanes["fast"] == ["tests/pkg/test_cpu.py", "tests/pkg/test_gpu.py"]
    assert plan.lanes["gpu"] == ["tests/pkg/test_gpu.py"]
    assert "sim" not in plan.lanes


def test_content_risk_ignores_common_boilerplate_and_explains_escalations(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "embodichain/pkg/mod.py", "__all__ = ['Cfg']\n")
    _write(tmp_path, "tests/pkg/test_mod.py", "def test_mod(): pass\n")
    manifest = _manifest(
        rules=[
            {
                "id": "pkg",
                "paths": ["embodichain/pkg/**"],
                "tests": ["tests/pkg/test_mod.py"],
                "risk": "low",
            }
        ]
    )
    normal = build_plan(
        tmp_path,
        [ChangedPath("embodichain/pkg/mod.py")],
        manifest,
        diff_text=(
            "+++ b/embodichain/pkg/mod.py\n"
            "+__all__ = ['Cfg']\n"
            "+@configclass\n"
            "+# SimulationManager\n"
            "+++ b/tests/pkg/test_mod.py\n"
            "+register_env('test-only')\n"
        ),
    )
    assert normal.mode == "partial"

    high = build_plan(
        tmp_path,
        [ChangedPath("embodichain/pkg/mod.py")],
        manifest,
        diff_text="+++ b/embodichain/pkg/mod.py\n+register_env('prod')\n",
    )
    assert high.mode == "full-pr"
    assert high.fallback_reason and "register_env" in high.fallback_reason


def test_subdirectory_conftest_and_local_fixtures_stay_scoped(tmp_path: Path) -> None:
    _write(tmp_path, "embodichain/domain/helper.py", "VALUE = 1\n")
    _write(
        tmp_path,
        "tests/domain/conftest.py",
        "from embodichain.domain.helper import VALUE\n",
    )
    _write(tmp_path, "tests/domain/test_one.py", "def test_one(): pass\n")
    _write(tmp_path, "tests/domain/fixtures/case.yaml", "key: 1\n")
    _write(tmp_path, "tests/other/test_other.py", "def test_other(): pass\n")
    manifest = _manifest(
        rules=[
            {
                "id": "domain",
                "paths": ["embodichain/domain/**"],
                "tests": ["tests/domain/test_one.py"],
                "include_reverse": True,
            }
        ]
    )
    plan = build_plan(
        tmp_path,
        [
            ChangedPath("embodichain/domain/helper.py"),
            ChangedPath("tests/domain/fixtures/case.yaml"),
        ],
        manifest,
    )
    assert plan.mode == "partial"
    assert "tests/domain/test_one.py" in plan.selectors
    assert "tests/other/test_other.py" not in plan.selectors


def test_fast_lane_uses_loadfile_and_resource_sharding_balances_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = {
        "version": 1,
        "mode": "partial",
        "lanes": {"fast": ["tests"], "gpu": ["tests"]},
        "slow_lanes": {"slow-fast": ["tests"]},
    }
    commands = dict(build_commands(plan, cpu_workers=4))
    assert commands["fast"][commands["fast"].index("--dist") + 1] == "loadfile"
    assert commands["slow-fast"][commands["slow-fast"].index("--dist") + 1] == "load"

    # Duration-balanced sharding keeps every module intact and balances loads.
    nodes = [
        "tests/a.py::test_1",
        "tests/a.py::test_2",
        "tests/b.py::test_1",
        "tests/c.py::test_1",
    ]
    durations = {"tests/a.py": 100.0, "tests/b.py": 60.0, "tests/c.py": 50.0}
    shard1 = run_test_plan._select_shard_nodes(nodes, 1, 2, durations)
    shard2 = run_test_plan._select_shard_nodes(nodes, 2, 2, durations)
    assert shard1 == ["tests/a.py::test_1", "tests/a.py::test_2"]
    assert shard2 == ["tests/b.py::test_1", "tests/c.py::test_1"]

    # Empty shard in a small selection exits cleanly without executing pytest.
    history_dir = tmp_path / "history"
    history_dir.mkdir()
    (history_dir / "history.json").write_text(
        json.dumps({"version": 1, "phases": [], "file_durations": {"gpu": durations}}),
        encoding="utf-8",
    )
    executed: list[list[str]] = []

    def run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        collected = next(
            (arg for arg in command if arg.startswith("--ci-collect-manifest=")), None
        )
        if collected is not None:
            Path(collected.split("=", 1)[1]).write_text(
                json.dumps(
                    {
                        "version": 1,
                        "files": ["tests/a.py"],
                        "nodeids": ["tests/a.py::test_1"],
                        "markers": {"tests/a.py::test_1": ["gpu"]},
                    }
                ),
                encoding="utf-8",
            )
            return SimpleNamespace(returncode=0)
        executed.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_test_plan.subprocess, "run", run)
    assert (
        run_test_plan.run_plan(
            {"version": 1, "mode": "full", "lanes": {"gpu": ["tests"]}},
            root=tmp_path,
            lanes=["gpu"],
            cpu_duration_history=history_dir,
            shard_index=2,
            shard_total=2,
        )
        == 0
    )
    assert executed == []


def test_duration_history_records_resource_file_durations_without_polluting_cpu_phases(
    tmp_path: Path,
) -> None:
    from scripts.ci.duration_history import merge_history

    metrics = tmp_path / "metrics"
    (metrics / "gpu").mkdir(parents=True)
    (metrics / "sim").mkdir(parents=True)
    (metrics / "gpu/main-1.json").write_text(
        json.dumps(
            {
                "exitstatus": 0,
                "phases": [
                    {
                        "nodeid": "tests/g.py::test_a",
                        "group": "tests/g.py",
                        "seconds": 12.5,
                    },
                    {
                        "nodeid": "tests/g.py::test_b",
                        "group": "tests/g.py",
                        "seconds": 7.5,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (metrics / "sim/main-2.json").write_text(
        json.dumps(
            {
                "exitstatus": 0,
                "phases": [
                    {
                        "nodeid": "tests/s.py::test_a",
                        "group": "tests/s.py",
                        "seconds": 4.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    history = tmp_path / "history.json"
    merge_history(metrics, history)
    saved = json.loads(history.read_text(encoding="utf-8"))
    assert saved["phases"] == []
    assert saved["file_durations"]["gpu"] == {"tests/g.py": 20.0}
    assert saved["file_durations"]["sim"] == {"tests/s.py": 4.0}


def test_sharded_results_are_complete_despite_diverging_local_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the real manifest, skip reporting, and aggregate gate on tiny files."""
    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("PYTHONPATH", str(root))
    _write(tmp_path, "tests/conftest.py", (root / "tests/conftest.py").read_text())
    files = ["tests/test_a.py", "tests/test_b.py", "tests/test_c.py"]
    for file in files:
        _write(
            tmp_path, file, "import pytest\n@pytest.mark.gpu\ndef test_one(): pass\n"
        )
    _write(
        tmp_path,
        "tests/test_d.py",
        "import pytest\n@pytest.mark.gpu\n@pytest.mark.skip(reason='optional')\ndef test_skip(): pass\n",
    )
    plan = {
        "version": 1,
        "mode": "full",
        "lanes": {"fast": ["tests"], "gpu": ["tests"]},
        "gpu_file_durations": {files[0]: 100.0},
    }
    reports = tmp_path / "reports"
    for name, lanes, shard in (
        ("main", ["fast", "sim"], 1),
        ("gpu-1", ["gpu"], 1),
        ("gpu-2", ["gpu"], 2),
    ):
        directory = reports / ("test-coverage-" + name)
        directory.mkdir(parents=True)
        cache = tmp_path / ("cache-" + name)
        _write(
            cache,
            "history.json",
            json.dumps({"file_durations": {"gpu": {files[shard]: 100.0}}}),
        )
        assert (
            run_test_plan.run_plan(
                plan,
                root=tmp_path,
                lanes=lanes,
                cpu_duration_history=cache,
                shard_index=shard,
                shard_total=2 if name != "main" else 1,
                metrics_dir=tmp_path / ("metrics-" + name),
                coverage_output=directory / "coverage.json",
            )
            == 0
        )
    history = tmp_path / "combined.json"
    coverage_audit.merge_reports(reports, 2, history)
    assert set(json.loads(history.read_text())) == set(files) | {"tests/test_d.py"}
    first = json.loads((reports / "test-coverage-gpu-1/coverage.json").read_text())
    assert first["completed"] == [files[0] + "::test_one"]
    second = reports / "test-coverage-gpu-2/coverage.json"
    payload = json.loads(second.read_text())
    # Equal counts can hide both an omission and a duplicate.
    payload["completed"][0] = first["completed"][0]
    second.write_text(json.dumps(payload))
    with pytest.raises(RuntimeError, match="missing=1, unexpected=0, duplicate=1"):
        coverage_audit.merge_reports(reports, 2, history)
    payload["signature"] = "another checkout"
    second.write_text(json.dumps(payload))
    with pytest.raises(RuntimeError, match="different plans or inventories"):
        coverage_audit.merge_reports(reports, 2, history)


def test_incomplete_process_cannot_supply_pass_evidence(tmp_path: Path) -> None:
    node = "tests/test_a.py::test_case"
    with pytest.raises(RuntimeError, match="missing=1"):
        coverage_audit.audit_lane(tmp_path, [node])
    phases = [
        dict(nodeid=node, phase=k, outcome="passed", seconds=0.1)
        for k in ["setup", "call"]
    ]
    _write(tmp_path, "main-1.json", json.dumps({"exitstatus": 0, "phases": phases}))
    with pytest.raises(RuntimeError, match="teardown coverage mismatch"):
        coverage_audit.audit_lane(tmp_path, [node])
    phases.append(dict(nodeid=node, phase="teardown", outcome="passed", seconds=0.1))
    report = dict(exitstatus=0, phases=phases, native_final_resources={"worlds": 1})
    _write(tmp_path, "main-1.json", json.dumps(report))
    with pytest.raises(RuntimeError, match="Unclean native teardown"):
        coverage_audit.audit_lane(tmp_path, [node])


def test_live_markers_partition_mixed_rows_before_deferral() -> None:
    file = "tests/sim/test_mixed.py"
    plan = {
        "mode": "partial",
        "lanes": {"fast": [file]},
        "slow_lanes": {"slow-sim": [file]},
        "deferred_gpu": [file],
    }
    nodes = [file + "::test_parameter[" + str(i) + "]" for i in range(5)]
    tags = [
        ["gpu"],
        ["no_sim"],
        ["slow", "no_sim"],
        ["slow", "requires_sim"],
        ["slow", "gpu", "requires_sim"],
    ]
    assert coverage_audit.partition(
        plan, dict(zip(nodes, tags)), "tests/test_dist.py"
    ) == {
        "fast": [nodes[1]],
        "slow-fast": [nodes[2]],
        "slow-sim": [nodes[3]],
        "slow-gpu": [nodes[4]],
    }
