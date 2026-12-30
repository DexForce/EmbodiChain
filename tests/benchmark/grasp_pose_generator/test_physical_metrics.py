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

"""Grasp metric contracts for fixed attempt budgets and physical retention."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import files
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest
import numpy as np
import polars as pl
import torch
import yaml
from embodichain.extensions.benchmarks.grasp_pose_generator import cli
from embodichain.extensions.benchmarks.grasp_pose_generator.metrics import summarize
from embodichain.lab.sim.affordance.grasp import grasp_validation
from embodichain.lab.sim.cfg import MimicComplianceCfg, RigidObjectCfg
from embodichain.lab.sim.affordance.grasp.grasp_validation import (
    GraspValidator,
    _result,
)
from embodichain.lab.sim.utility import gripper_geometry
from embodichain.robot_registry import resolve_gripper_defaults, resolve_robot_cfg
from embodichain.utils.string import resolve_matching_names_values


def _trace(length=421):
    row = np.zeros((length, 19))
    row[:, 3:12] = np.eye(3).reshape(9)
    row[:, 12:15] = [0.09, 1, 1]
    return row


def test_ranking_missing_evidence_and_zero_padding():
    rows = []
    for rank in (1, 2, 3):
        trace = _trace()
        if rank != 3:
            trace[75:, 13:15] = 0
        rows.append(dict(_result(trace, True, False), rank=rank))
    case = dict(
        count=3,
        trials=rows,
        object="cube",
        category="boxes",
        gripper="hand",
        algorithm="test",
    )

    def scores():
        return summarize([case])["overall"]["algorithms"]["test"]["metrics"]

    assert scores() == {
        "Hit@10": 1,
        "Precision@10": 0.1,
    }
    diagnostics = summarize([case])["overall"]["algorithms"]["test"]["diagnostics"]
    assert diagnostics["disturbance"]["entered"] == 3
    assert diagnostics["disturbance"]["passed"] == 1
    assert diagnostics["hold"]["entered"] == 1
    rows[0].update(_result(_trace(), True, False))
    assert scores()["Precision@10"] == 0.2
    rows.pop()
    incomplete = summarize([case])
    assert incomplete["missing_cases"] == 1
    assert incomplete["by_category"]["boxes"]["algorithms"]["test"]["metrics"] is None


def test_all_rank_pass_rate_and_motion_percentiles():
    fallen = _trace()
    fallen[75:, 13:15] = 0
    miss = _result(fallen, True, False)
    hit = _result(_trace(), True, False)
    trials = [dict(miss, rank=rank) for rank in range(1, 11)]
    for rank, slip in ((11, 1.0), (12, 3.0)):
        trials.append(dict(hit, rank=rank, hold=hit["hold"] | {"slip_mm": slip}))
    pair = dict(gripper="hand", algorithm="test", category="boxes")
    cases = [
        dict(pair, object="box", count=12, trials=trials),
        dict(pair, object="empty", count=0, trials=[]),
    ]
    stats = summarize(iter(cases))["overall"]["algorithms"]["test"]
    assert stats["metrics"]["Hit@10"] == 0
    assert stats["flow"]["top10_returned"] == 10
    assert (stats["successful_trials"], stats["trials"]) == (2, 12)
    assert stats["trial_success_rate"] == pytest.approx(2 / 12)
    assert stats["diagnostics"]["hold"]["slip_mm_p50_p95"] == pytest.approx([2.0, 2.9])
    assert (
        summarize(cases[1:])["overall"]["algorithms"]["test"]["trial_success_rate"]
        is None
    )


def test_hold_retention_pools_only_trials_observed_at_each_cutoff():
    short = _trace(41)
    short[-1, 13:15] = 0
    short_trial = _result(short, False, False, hold_steps=40)
    long_trial = _result(_trace(301), False, False)
    pair = dict(gripper="hand", category="boxes", algorithm="test", count=1)
    cases = [
        dict(pair, object=name, trials=[dict(outcome, rank=1)])
        for name, outcome in (("short", short_trial), ("long", long_trial))
    ]
    stats = summarize(cases)["overall"]["algorithms"]["test"]
    assert stats["diagnostics"]["hold_retention"] == {
        "0.4": 0.0,
        "0.5": 1.0,
        "1.0": 1.0,
        "3.0": 1.0,
    }


def test_flow_pools_observed_stages_with_partial_cases_and_external_candidates():
    def trial(trace, rank, left, right):
        return dict(
            _result(trace, True, False),
            rank=rank,
            close_left_contact=left,
            close_right_contact=right,
        )

    missed = _trace()
    missed[0, 12] = 0
    no_drop = _trace()
    # One finger still holds the target, but both must touch at the end of the disturbance.
    no_drop[120, 14] = 0
    partial = dict(
        rank=4,
        status="missing",
        close_left_contact=False,
        close_right_contact=False,
        lift_success=True,
    )
    cases = [
        dict(
            category="boxes",
            object="box",
            gripper="A",
            algorithm="test",
            count=6,
            finished=False,
            candidate_source="antipodal",
            generation=dict(sampled_poses=24, collision_tested=16, collision_passed=9),
            trials=[
                trial(_trace(), 1, True, True),
                trial(missed, 2, True, False),
                trial(no_drop, 3, False, True),
                partial,
                dict(_result(_trace(), True, True, disturbance_lost=False), rank=5),
            ],
        ),
        dict(
            category="boxes",
            object="empty",
            gripper="A",
            algorithm="test",
            candidate_source="antipodal",
            count=0,
            trials=[],
            finished=True,
            generation=dict(sampled_poses=0, collision_tested=0, collision_passed=0),
        ),
        dict(
            category="cups",
            object="cup",
            gripper="B",
            algorithm="test",
            count=1,
            candidate_source="external",
            protocol={"enable_disturbance": False},
            trials=[dict(_result(_trace(301), False, False), rank=1)],
        ),
    ]
    stats = summarize(cases)
    overall = stats["overall"]["algorithms"]["test"]
    assert overall["missing_cases"] == 1 and overall["metrics"] is None
    assert (overall["successful_trials"], overall["trials"]) == (1, 1)
    flow = overall["flow"]
    expected_counts = dict(
        total_cases=3,
        selected_cases=3,
        generation_cases=2,
        sampled_cases=1,
        sampled_poses=24,
        collision_nonempty_cases=1,
        selected_poses=7,
        top10_returned=7,
        attempted_trials=6,
        observed_trials=4,
        close_bilateral=1,
        close_left_only=1,
        close_right_only=1,
        close_neither=1,
        close_observed=4,
        lift_passed=5,
        lift_observed=6,
        lift_after_bilateral_passed=1,
        lift_after_bilateral_observed=1,
        disturbance_entered=4,
        disturbance_no_drop=3,
        disturbance_passed=2,
        disturbance_observed=3,
        hold_entered=3,
        hold_passed=2,
        hold_observed=2,
        post_collision_successes=1,
        post_collision_observed=3,
    )
    assert {key: flow[key] for key in expected_counts} == expected_counts
    assert flow["rates"] == dict(
        sampling_yield=0.5,
        collision_case_yield=0.5,
        collision_pass_rate=9 / 16,
        close_bilateral_rate=0.25,
        lift_success_rate=5 / 6,
        lift_after_bilateral_rate=1.0,
        disturbance_no_drop_rate=1.0,
        disturbance_pass_rate=2 / 3,
        hold_pass_rate=1.0,
        post_collision_success_rate=1 / 3,
    )
    external = stats["by_gripper_category"]["B"]["cups"]["algorithms"]["test"]["flow"]
    assert (
        external["generation_applicable_cases"]
        == external["disturbance_enabled_cases"]
        == 0
    )
    for key in (
        "collision_pass_rate",
        "post_collision_success_rate",
        "disturbance_pass_rate",
    ):
        assert external["rates"][key] is None
    assert external["sampled_poses"] is None and external["disturbance_entered"] is None
    empty = summarize(cases[1:2])["overall"]["algorithms"]["test"]["flow"]
    assert (
        empty["close_bilateral"]
        == empty["disturbance_passed"]
        == empty["sampled_poses"]
        == 0
    )
    assert (
        empty["rates"]["sampling_yield"] == 0
        and empty["rates"]["close_bilateral_rate"] is None
    )
    failed = cases[1] | {"finished": False, "error": "worker died"}
    del failed["generation"]
    unknown = summarize([failed])["overall"]["algorithms"]["test"]["flow"]
    assert (
        unknown["selected_poses"]
        is unknown["sampled_poses"]
        is unknown["close_bilateral"]
        is None
    )
    assert (
        unknown["generation_applicable_cases"] == 1 and unknown["generation_cases"] == 0
    )


def test_gripper_and_category_scores_weight_objects_equally():
    records = []
    good = [dict(_result(_trace(), True, False), rank=1)]
    for method in ("first", "second"):
        for object_id, category, seeds in (
            ("easy", "book", 3),
            ("hard", "book", 1),
            ("round", "bowl", 1),
        ):
            for gripper in ("A", "B"):
                for seed in range(seeds):
                    success = object_id == "round" or (object_id, gripper) == (
                        "easy",
                        "A",
                    )
                    rows = good if success else []
                    records.append(
                        dict(
                            object=object_id,
                            category=category,
                            gripper=gripper,
                            algorithm=method,
                            seed=seed,
                            count=int(bool(rows)),
                            trials=rows,
                        )
                    )
    report = summarize(records)

    def precision_at_ten(group: dict, algorithm: str = "first") -> float:
        return group["algorithms"][algorithm]["metrics"]["Precision@10"]

    assert "folds" not in report
    assert precision_at_ten(report["by_gripper"]["A"]) == pytest.approx(2 / 30)
    assert precision_at_ten(report["by_category"]["book"]) == pytest.approx(0.025)
    books = report["by_gripper_category"]["A"]["book"]
    assert precision_at_ten(books) == pytest.approx(0.05)
    assert books["paired_difference_ci95"]["first minus second"]["Precision@10"] == [
        0.0,
        0.0,
    ]
    incomplete = summarize(records[:-1])
    assert not incomplete["complete"]
    assert incomplete["overall"]["algorithms"]["second"]["metrics"] is None
    assert precision_at_ten(
        incomplete["by_category"]["book"], "second"
    ) == pytest.approx(0.025)


def test_comparison_uses_shared_placements_and_keeps_excluded_methods() -> None:
    cases = []
    for obj in ("short", "a", "b"):
        scene = dict(object=obj, category="boxes", gripper="hand", finished=True)
        # The external method succeeds only on the unpaired placement.
        hit = [dict(_result(_trace(), True, False), rank=1)]
        rows = hit if obj == "short" else []
        cases.append(dict(scene, algorithm="external", count=len(rows), trials=rows))
        if obj == "short":
            cases.append(dict(scene, algorithm="generator", exclusion_reason="height"))
        else:
            cases.append(dict(scene, algorithm="generator", count=1, trials=hit))

    report = summarize(cases)
    assert report["complete"] and report["missing_cases"] == 0
    assert report["excluded_cases"] == 1
    overall = report["overall"]
    assert overall["objects"] == overall["shared_cases"] == 2
    methods = overall["algorithms"]
    assert methods["generator"]["eligible_cases"] == 2
    assert methods["generator"]["excluded_cases"] == 1
    assert methods["external"]["eligible_cases"] == 3
    assert methods["external"]["successful_trials"] == 1
    assert methods["external"]["metrics"]["Hit@10"] == 0
    assert methods["generator"]["metrics"]["Hit@10"] == 1
    assert overall["paired_difference_ci95"]["external minus generator"]["Hit@10"] == [
        -1,
        -1,
    ]

    short = summarize(cases[:2])
    assert short["complete"] and short["missing_cases"] == 0
    group = short["by_gripper_category"]["hand"]["boxes"]
    assert group["objects"] == 0 and not group["paired_difference_ci95"]
    generator = group["algorithms"]["generator"]
    assert generator["eligible_cases"] == generator["missing_cases"] == 0
    assert generator["excluded_cases"] == 1
    assert generator["metrics"] is None and generator["ci95"] is None
    assert group["algorithms"]["external"]["metrics"] is None

    incomplete = summarize(cases[:-1])
    assert not incomplete["complete"] and incomplete["missing_cases"] == 1
    assert incomplete["overall"]["algorithms"]["generator"]["metrics"] is None


def test_ordinary_suite_rejects_empty_placements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli,
        "_run_individual",
        Mock(side_effect=AssertionError("scheduled invalid suite")),
    )
    obj = dict(id="block", category="boxes", rigid={})
    suite = dict(
        grippers=["FrankaPandaHand"],
        objects=[obj, dict(obj, id="skipped", placements={})],
    )
    config = tmp_path / "suite.yaml"
    config.write_text(yaml.safe_dump(suite))
    with pytest.raises(
        ValueError, match="At least one placement is required for skipped"
    ):
        cli.main(["run", "--suite", str(config), "--output", str(tmp_path)])


def test_inline_suite_reports_gripper_category_and_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hand = "FrankaPandaHand"
    shift = [25, 0, -45]
    suite = {
        "collision_threshold": 0.007,
        "close_wait_steps": 60,
        "enable_disturbance": False,
        "grippers": [hand],
        "objects": [
            {
                "id": "block",
                "family": "boxes",
                "holdout": True,
                "rigid": {},
                "rotation_shift_deg": shift,
            }
        ],
    }
    config = tmp_path / "suite.yaml"
    config.write_text(yaml.safe_dump(suite))

    def completed_case(spec, method, source, root, out, args):
        assert spec["rotation_shift_deg"] == shift
        if source is None:
            assert spec["close_wait_steps"] == 260
            assert spec["collision_threshold"] == 0.007
            assert spec["enable_disturbance"] is False
        enabled = spec.get("enable_disturbance", True)
        trials = [
            dict(
                _result(
                    _trace(121 if enabled else 41),
                    enabled,
                    False,
                    disturbance_leg_steps=20,
                    hold_steps=40,
                    close_contacts=(True, True),
                ),
                rank=1,
            )
        ]
        return dict(
            spec,
            algorithm=method,
            physics=args.physics,
            candidate_source="antipodal" if source is None else "external",
            generation=(
                dict(sampled_poses=6, collision_tested=4, collision_passed=1)
                if source is None
                else None
            ),
            trial_id_prefix="case1",
            protocol={"enable_disturbance": enabled},
            count=1,
            finished=True,
            trials=trials,
        )

    monkeypatch.setattr(cli, "ProcessPoolExecutor", lambda **_: ThreadPoolExecutor(1))
    monkeypatch.setattr(cli, "_run_case", completed_case)
    cli.main(
        [
            "run",
            "--suite",
            str(config),
            "--close-wait-steps",
            "260",
            "--physics",
            "default",
            "--physx-found-lost-pairs-capacity",
            "262144",
            "--output",
            str(tmp_path),
        ]
    )
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["protocol"]["close_wait_steps"] == 260
    assert report["protocol"]["hold_s"] == 0.4
    assert report["protocol"]["sample_count"] == 10_000
    assert report["protocol"]["physx_found_lost_pairs_capacity"] == 262144
    assert "gripper_overrides" not in report["protocol"]
    stats = report["by_gripper_category"][hand]["boxes"]["algorithms"]["antipodal"]
    assert stats["metrics"] == {"Precision@10": 0.1, "Hit@10": 1.0}
    assert report["protocol"]["enable_disturbance"] is False
    assert stats["diagnostics"]["disturbance"]["conditional_retention"] is None
    assert stats["diagnostics"]["hold_retention"] == {
        "0.4": 1.0,
        "0.5": None,
        "1.0": None,
        "3.0": None,
    }
    trials = pl.read_parquet(tmp_path / "trials" / "v10" / "case1.parquet")
    assert trials.select(
        "retained_0.4s", "retained_0.5s", "retained_1.0s", "retained_3.0s"
    ).row(0) == (True, None, None, None)
    assert trials["enable_disturbance"].to_list() == [False]
    assert trials.select(
        "candidate_source", "close_left_contact", "close_right_contact", "lift_success"
    ).row(0) == ("antipodal", True, True, True)
    assert report["case_inventory"][0]["generation"]["collision_passed"] == 1
    assert "condition" not in trials.columns
    assert trials.select("gripper", "category", "object").unique().rows() == [
        (hand, "boxes", "block")
    ]
    assert "object_holdout" not in trials.columns
    markdown = (tmp_path / "report.md").read_text()
    assert hand in markdown and "boxes" in markdown and "both_new" not in markdown
    assert "Precision@10" in markdown and "Hit@10" in markdown
    assert "Success@1" not in markdown and "Hit@5" not in markdown
    config.write_text(yaml.safe_dump(suite | {"enable_disturbance": "false"}))
    with pytest.raises(ValueError, match="enable_disturbance"):
        cli.main(["run", "--suite", str(config), "--output", str(tmp_path)])

    case = tmp_path / "block.yaml"
    case.write_text(
        yaml.safe_dump(
            {
                "object": "block",
                "gripper": hand,
                "rigid": {},
                "rotation_shift_deg": shift,
            }
        )
    )
    poses = tmp_path / "candidates.jsonl"
    poses.write_text(json.dumps({"T_object_tcp": np.eye(4).tolist()}))
    cli.main(
        [
            "validate",
            "--case",
            str(case),
            "--poses",
            str(poses),
            "--output",
            str(tmp_path),
        ]
    )


def test_visual_preset_dispatches_one_case_per_gripper_category(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixtures = files("embodichain.extensions.benchmarks.grasp_pose_generator")
    visual = yaml.safe_load((fixtures / "visual_check.yaml").read_text())[
        "visual_check"
    ]
    suite = yaml.safe_load((fixtures / visual["suite"]).read_text())
    suite_dir = tmp_path / "config"
    suite_dir.mkdir()
    bundle = tmp_path / "extracted" / "GraspBenchmark"
    directories = {
        "GraspBenchmark/objects_subset": bundle / "objects_subset",
        "GraspBenchmark/grippers": bundle / "grippers",
    }
    resolve_asset = Mock(side_effect=lambda reference: str(directories[reference]))
    monkeypatch.setattr("embodichain.data.get_data_path", resolve_asset)
    suite.update(
        seeds=[17, 23],
        enable_disturbance=False,
        algorithms={"external": "poses.jsonl", "other": None},
    )
    for hand in suite["grippers"]:
        if hand == "SO101Follower":
            continue  # The desktop archive contains only standalone hands.
        hand_dir = bundle / "grippers" / hand
        hand_dir.mkdir(parents=True)
        (hand_dir / f"{hand}.urdf").write_text('<robot name="hand"/>')
    for entry in suite["objects"]:
        category = entry["category"]
        entry["placements"] = {"nominal": {}, "other": {"uid": "unused"}}
        directory = bundle / "objects_subset" / category
        model = visual["objects"][category]
        package = directory / model
        package.mkdir(parents=True)
        (package / "root.usda").write_text("#usda 1.0\n")
    # Original bundles also contain a book that falls flat after placement.
    extra = bundle / "objects_subset" / "book" / "decor_book_cooking_a02"
    extra.mkdir()
    (extra / "root.usda").write_text("#usda 1.0\n")
    full = cli.suite_objects(suite, suite_dir)
    assert len(full) == len(visual["objects"])
    assert {obj["category"]: obj["id"] for obj in full} == visual["objects"]
    for directory in (bundle / "objects_subset").iterdir():
        (directory / "unused-uuid/unselected/simready_usd").mkdir(parents=True)
    candidate = {"T_object_tcp": np.eye(4).tolist()}
    (suite_dir / "poses.jsonl").write_text(json.dumps(candidate))
    (suite_dir / "suite.yaml").write_text(yaml.safe_dump(suite, sort_keys=False))
    config = tmp_path / "visual.yaml"
    config.write_text(
        yaml.safe_dump({"visual_check": visual | {"suite": "config/suite.yaml"}})
    )
    expected = {
        (hand, category, model)
        for hand in suite["grippers"]
        for category, model in visual["objects"].items()
    }
    assert len(expected) == 32
    attempts = []

    def run_case(spec, method, source, root, out, args):
        attempts.append((spec, method, source, args.num_envs, args.headless))
        missing = args.headless and len(attempts) == 1
        return dict(
            spec,
            physics=args.physics,
            algorithm=method,
            case_config=spec,
            trial_id_prefix=str(len(attempts)),
            protocol={"enable_disturbance": spec["enable_disturbance"]},
            count=int(missing),
            trials=(
                [dict(rank=1, status="missing", reason="sensor lost")]
                if missing
                else []
            ),
            finished=not missing,
        )

    monkeypatch.setattr(cli, "ProcessPoolExecutor", lambda **_: ThreadPoolExecutor(1))
    monkeypatch.setattr(cli, "_run_case", run_case)
    command = ["run", "--suite", str(config), "--output", str(tmp_path / "results")]
    with pytest.raises(SystemExit):
        cli.main(command + ["--num-envs", "3"])
    with pytest.raises(SystemExit):
        cli.main(command + ["--workers", "2"])
    with pytest.raises(SystemExit):
        cli.main(command + ["--candidate-limit", "2"])
    assert not attempts
    for headless in (False, True):
        attempts.clear()
        if headless:
            with pytest.raises(SystemExit):
                cli.main(command + ["--headless"])
        else:
            cli.main(command)
            report = json.loads((tmp_path / "results" / "report.json").read_text())
            assert report["workers"] == 1
            assert report["protocol"]["gripper_overrides"] == {
                hand: settings["dexuni"]
                for hand, settings in suite["grippers"].items()
                if "dexuni" in settings
            }
        assert len(attempts) == len(expected)
        assert {
            (s["gripper"], s["category"], s["object"]) for s, *_ in attempts
        } == expected
        for spec, method, source, num_envs, actual_headless in attempts:
            assert num_envs == 1 and actual_headless is headless
            hand = spec["gripper"]
            if hand == "SO101Follower":
                assert "gripper_urdf" not in spec
                assert "root_from_tcp" not in spec
            else:
                assert (
                    Path(spec["gripper_urdf"])
                    == bundle / "grippers" / hand / f"{hand}.urdf"
                )
            assert (spec["seed"], spec["placement"], method) == (
                17,
                "nominal",
                "external",
            )
            assert source == [candidate]
            assert spec.get("dexuni") == suite["grippers"][hand].get("dexuni")
            assert spec["enable_disturbance"] is False
            assert "collision_threshold" not in spec
            assert spec["visual_check"] == {"sample_count": visual["sample_count"]}
            assert spec.get("root_from_tcp") == suite["grippers"][hand].get(
                "root_from_tcp"
            )
            assert Path(spec["rigid"]["source"]["file_path"]).is_file()
    assert {call.args[0] for call in resolve_asset.call_args_list} == set(directories)
    with pytest.raises(ValueError, match="book/absent"):
        cli.suite_objects(suite, suite_dir, representatives={"book": "absent"})


def _mock_worker_case(monkeypatch: pytest.MonkeyPatch) -> tuple[dict, Mock]:
    """Keep the worker's real case handling while replacing simulation and GPU stats."""
    spec = dict(
        object="block",
        category="blocks",
        gripper="FrankaPandaHand",
        seed=0,
        placement="default",
        rigid={"uid": "target"},
    )
    validator = Mock(initial=torch.eye(4))
    monkeypatch.setattr(
        grasp_validation, "GraspValidator", Mock(return_value=validator)
    )
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 0)
    return spec, validator


def test_worker_runs_each_selected_rank_once_and_resumes_matching_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, validator = _mock_worker_case(monkeypatch)
    visual = spec | {"visual_check": {"sample_count": 2000}}
    options = SimpleNamespace(
        physics="default", num_envs=1, resume=True, headless=True, command="run"
    )
    first = np.eye(4)
    second = np.eye(4)
    second[0, 3] = 0.02
    candidates = [{"T_object_tcp": pose.tolist()} for pose in (first, second)]
    validator.validate.return_value = [{"status": "ok", "success": True}]

    def run(case_spec, source):
        return cli._run_case(case_spec, "external", source, tmp_path, tmp_path, options)

    result = run(visual, candidates)
    assert result["finished"] and result["count"] == 1
    assert result["protocol"]["closing_mode"] == "fixed"
    (poses,) = validator.validate.call_args.args
    np.testing.assert_array_equal(poses, first[None])
    assert result["protocol"]["enable_disturbance"] is True
    assert result["protocol"]["leg_s"] == 0.2
    assert result["protocol"]["hold_s"] == 0.4
    assert [row["rank"] for row in result["trials"]] == [1]
    catalog = resolve_gripper_defaults(spec["gripper"])["joint_commands"]
    explicit = visual | {"open_qpos": catalog["open"], "close_qpos": catalog["grasp"]}
    assert run(explicit, candidates)["trial_id_prefix"] == result["trial_id_prefix"]
    empty = run(visual, [])
    assert empty["finished"] and not empty["trials"] and empty["count"] == 0
    validator.validate.assert_called_once()
    narrowed = explicit | {"open_qpos": dict.fromkeys(catalog["open"], 0.028)}
    assert run(narrowed, candidates)["trial_id_prefix"] != result["trial_id_prefix"]
    validator.validate.side_effect = [
        validator.validate.return_value,
        RuntimeError("lost contact data on the second batch"),
    ]
    partial = run(spec, candidates)
    assert not partial["finished"] and "lost contact data" in partial["error"]
    assert partial["trial_id_prefix"] != result["trial_id_prefix"]
    assert [row["rank"] for row in partial["trials"]] == [1]
    validator.validate.side_effect = None
    validator.validate.reset_mock()
    validator.restore_placement.reset_mock()
    full = run(spec, candidates)
    assert full["finished"] and "error" not in full
    assert "sample_count" not in full["protocol"]
    assert [row["rank"] for row in full["trials"]] == [1, 2]
    assert len({row["trial_id"] for row in full["trials"]}) == 2
    assert full["trials"][:1] == partial["trials"]
    (placement,) = validator.restore_placement.call_args.args
    np.testing.assert_array_equal(placement, full["initial"])
    validator.validate.assert_called_once()
    (retried_poses,) = validator.validate.call_args.args
    np.testing.assert_array_equal(retried_poses, second[None])
    quiet = run(spec | {"enable_disturbance": False}, candidates)
    assert quiet["protocol"]["enable_disturbance"] is False
    assert quiet["trial_id_prefix"] != full["trial_id_prefix"]
    urdf = tmp_path / "hand.urdf"
    urdf.write_text(
        '<robot><link><collision><geometry><mesh filename="pad.obj"/>'
        "</geometry></collision></link></robot>"
    )
    pad = tmp_path / "pad.obj"
    packaged = visual | {"gripper_urdf": "hand.urdf"}
    pad.write_text("v 0 0 0\n")
    before = run(packaged, candidates)
    pad.write_text("v 0.001 0 0\n")
    after = run(packaged, candidates)
    assert before["trial_id_prefix"] != after["trial_id_prefix"]


@pytest.mark.parametrize("hinged", [False, True])
def test_generated_widths_keep_their_ranks_across_resume_and_padding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hinged: bool
) -> None:
    from embodichain.compute.geometry.gripper import solve_gripper_opening

    # The linear fixture maps the remaining gap to half its value per joint.
    # Rank 2 cannot fit. For a pivot, encode each pose correction on Y.
    widths = [0.030, 0.090, 0.050, 0.040, 0.020]
    candidates = []
    for rank, width in enumerate(widths, 1):
        pose = np.eye(4)
        pose[0, 3] = rank / 1000
        candidates.append(dict(T_object_tcp=pose.tolist(), opening_m=width))
    diagnostics = dict(sampled_poses=5, collision_tested=5, collision_passed=5)
    monkeypatch.setattr(cli, "_generate", Mock(return_value=(candidates, diagnostics)))
    spec, validator = _mock_worker_case(monkeypatch)
    names = ["gripper"] if hinged else ["left", "right"]
    if hinged:
        spec["gripper"] = "SO101Follower"
    validator.cfg.control_parts = {"eef": names}
    gaps = torch.tensor([0.080, 0.0])

    def offsets(openings):
        correction = torch.eye(4).repeat(len(openings), 1, 1)
        correction[:, 1, 3] = openings
        return correction

    validator.calibration = SimpleNamespace(
        is_hinged=hinged,
        tcp_offsets=offsets,
        fingerprint="linear",
        joint_names=tuple(names),
        gaps=gaps,
        solve=lambda widths, preload_ratio: solve_gripper_opening(
            gaps, gaps[:, None].expand(-1, len(names)) / 2, widths, preload_ratio
        ),
    )
    hit = _result(_trace(), True, False, close_contacts=(True, True))
    expected = {1: 0.011, 3: 0.021, 4: 0.016, 5: 0.006}
    batches = []

    def validate(poses, close_qpos):
        ranks = np.rint(poses[:, 0, 3] * 1000).astype(int).tolist()
        batches.append(ranks)
        np.testing.assert_allclose(
            poses[:, 1, 3], [widths[r - 1] if hinged else 0.0 for r in ranks]
        )
        targets = torch.tensor([[expected[rank]] * len(names) for rank in ranks])
        torch.testing.assert_close(close_qpos, targets.to(close_qpos))
        return [hit] * len(ranks)

    validator.validate.return_value = [hit, hit]
    validator._validate_targets = validate

    def run(**policy):
        args = SimpleNamespace(
            physics="default",
            num_envs=2,
            resume=True,
            headless=True,
            command="run",
            **policy,
        )
        return cli._run_case(spec, "antipodal", None, tmp_path, tmp_path, args)

    fixed = run(closing_mode="fixed")
    assert fixed["finished"] and all(row["success"] for row in fixed["trials"])
    validator.validate.reset_mock()
    full = run()
    assert full["finished"], full.get("error")
    hand = full["provenance"]["gripper_defaults"]
    assert hand["min_opening_width"] == 0.001
    assert hand["max_opening_width"] == (0.032 if hinged else 0.08)
    assert full["trial_id_prefix"] != fixed["trial_id_prefix"]
    assert [row["rank"] for row in full["trials"]] == [1, 2, 3, 4, 5]
    rejected = full["trials"][1]
    assert rejected["status"] == "ok" and rejected["success"] is False
    assert rejected["failure_stage"] == "opening"
    stats = summarize([full])["overall"]["algorithms"]["antipodal"]
    assert stats["trial_success_rate"] == 4 / 5
    assert stats["flow"]["opening_rejected"] == 1
    assert stats["flow"]["close_observed"] == stats["flow"]["lift_observed"] == 4
    assert all(value is None for value in rejected["retention"].values())

    assert batches == [[1, 3], [4, 5]]
    checkpoint = tmp_path / (full["trial_id_prefix"] + ".json")
    # First resume a sparse tail, then leave only the out-of-travel rank.
    for done, pending in (([1], [[3, 4], [5, 5]]), ([1, 3, 4, 5], [])):
        saved = [row for row in full["trials"] if row["rank"] in done]
        checkpoint.write_text(json.dumps(full | {"finished": False, "trials": saved}))
        batches.clear()
        resumed = run()
        assert resumed["finished"], resumed.get("error")
        assert resumed["trials"] == full["trials"]
        assert batches == pending
    expected = {1: 0.015, 3: 0.025, 4: 0.020, 5: 0.010}
    unloaded = run(preload_ratio=0.0)
    assert unloaded["finished"], unloaded.get("error")
    assert unloaded["trial_id_prefix"] != full["trial_id_prefix"]
    assert batches == [[1, 3], [4, 5]]
    validator.validate.assert_not_called()


def test_fresh_retry_ignores_old_success_before_first_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = dict(
        object="block",
        category="blocks",
        gripper="FrankaPandaHand",
        seed=0,
        placement="default",
        rigid={"uid": "target"},
    )
    args = SimpleNamespace(
        output=tmp_path,
        workers=1,
        resume=False,
        command="run",
        headless=True,
        physics="default",
        num_envs=1,
    )
    monkeypatch.setattr(cli, "ProcessPoolExecutor", lambda **_: ThreadPoolExecutor(1))

    def run():
        (case,) = cli._run_individual([(spec, "antipodal", None)], tmp_path, args, None)
        return case

    def complete(case, source, options, defaults, path, args):
        case.update(
            finished=True, count=1, trials=[dict(rank=1, status="ok", success=True)]
        )
        cli._save(path, case)
        return case

    monkeypatch.setattr(cli, "_evaluate_case", complete)
    old = run()
    settle = Mock(side_effect=RuntimeError("failed before first save"))
    monkeypatch.setattr(cli, "_evaluate_case", settle)
    failed = run()
    assert not failed["finished"] and failed["error"] == "failed before first save"
    assert settle.call_count == 2
    args.resume = True
    assert run() == old
    assert settle.call_count == 2

    # Once this invocation publishes a checkpoint, even a worker exit
    # before returning its result must not cause the completed work to rerun.
    def exit_after_save(*values):
        complete(*values)
        raise cli.BrokenProcessPool("lost worker after save")

    args.resume = False
    saved = Mock(side_effect=exit_after_save)
    monkeypatch.setattr(cli, "_evaluate_case", saved)
    recovered = run()
    assert recovered["finished"] and recovered["invocation_id"] != old["invocation_id"]
    saved.assert_called_once()


def test_crashed_retry_retains_reported_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = dict(object="cup", category="cups", gripper="hand")
    rows = [{"rank": 1, "status": "ok"}, {"rank": 2, "status": "missing"}]
    partial = dict(spec, algorithm="antipodal", count=2, trials=rows, finished=False)
    monkeypatch.setattr(cli, "ProcessPoolExecutor", lambda **_: ThreadPoolExecutor(1))
    monkeypatch.setattr(
        cli,
        "_run_case",
        Mock(side_effect=[partial, cli.BrokenProcessPool("worker died on retry")]),
    )
    args = SimpleNamespace(output=tmp_path, resume=False, workers=1)
    (case,) = cli._run_individual([(spec, "antipodal", None)], tmp_path, args, None)
    assert case == partial | {"error": "worker died on retry"}
    log = capsys.readouterr().out
    assert "hand / cup: missing observations for 1/2 ranks" in log
    assert "hand / cup: worker died on retry" in log


@pytest.mark.parametrize("instanceable", [False, True])
def test_downloaded_dextrove_cli_preflights_and_dispatches_visual_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, instanceable: bool
) -> None:
    from pxr import Usd, UsdGeom, UsdPhysics

    downloaded = tmp_path / "subset"
    # A rigid body below two reference boundaries must be visible to the
    # connectivity check even when both references are instances.
    part = Usd.Stage.CreateNew(str(tmp_path / "part.usda"))
    part.SetDefaultPrim(UsdGeom.Xform.Define(part, "/Part").GetPrim())
    body = UsdGeom.Cube.Define(part, "/Part/Body")
    body.CreateSizeAttr(0.04)
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    part.GetRootLayer().Save()
    wrapper = Usd.Stage.CreateNew(str(tmp_path / "wrapper.usda"))
    wrapper.SetDefaultPrim(UsdGeom.Xform.Define(wrapper, "/Wrapper").GetPrim())
    inner = UsdGeom.Xform.Define(wrapper, "/Wrapper/Inner").GetPrim()
    inner.GetReferences().AddReference("./part.usda")
    inner.SetInstanceable(instanceable)
    wrapper.GetRootLayer().Save()
    book, apple, kit, proxy, bottle = [str(UUID(int=i)) for i in (1, 2, 3, 4, 5)]
    for uid, category, body_count in (
        (book, "book", 1),
        (apple, "fruit", 1),
        (kit, "kit", 2),
        (proxy, "proxy", 1),
        (bottle, "bottle", 2),
    ):
        package = downloaded / "objects" / uid
        package.mkdir(parents=True)
        stage = Usd.Stage.CreateNew(str(package / f"{uid}.usda"))
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Prop").GetPrim())
        for i in range(body_count):
            if body_count == 2:
                ref = UsdGeom.Xform.Define(stage, f"/Prop/Part{i}").GetPrim()
                ref.GetReferences().AddReference(str(tmp_path / "wrapper.usda"))
                ref.SetInstanceable(instanceable)
                continue
            cube = UsdGeom.Cube.Define(stage, f"/Prop/Part{i}")
            cube.CreateSizeAttr(0.04)
            # The bundled dynamic overlay must also accept kinematic source assets.
            UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim()).CreateKinematicEnabledAttr(
                uid == book
            )
            if uid != apple:
                UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            if uid == proxy:
                cube.CreateVisibilityAttr("invisible")
        if uid == bottle:
            UsdGeom.SetStageMetersPerUnit(stage, 1)
            UsdGeom.SetStageUpAxis(stage, "Z")
            UsdGeom.Xformable(stage.GetPrimAtPath("/Prop/Part1")).AddTranslateOp().Set(
                (0, 0, 0.04)
            )
            joint = UsdPhysics.FixedJoint.Define(stage, "/Prop/Lid")
            joint.CreateBody0Rel().SetTargets(["/Prop/Part0/Inner/Body"])
            joint.CreateBody1Rel().SetTargets(["/Prop/Part1/Inner/Body"])
            stage.GetRootLayer().customLayerData = {
                "SimReady_Metadata": {
                    "Variants": {
                        "Physics": {
                            "PhysX": {
                                "prim": "/Prop",
                                "variantSetName": "PhysX",
                                "activateOption": "Enabled",
                            }
                        }
                    }
                }
            }
        stage.GetRootLayer().Save()
        link = downloaded / "categories" / category / uid
        link.parent.mkdir(parents=True)
        link.symlink_to(Path("../../objects") / uid, target_is_directory=True)

    args = [
        "run",
        "--dextrove-root",
        str(downloaded),
        "--output",
        str(tmp_path / "results"),
    ]
    with monkeypatch.context() as offline:

        def unavailable(*args, **kwargs):
            pytest.fail("Preflight requires only local objects")

        offline.setattr("embodichain.data.get_data_path", unavailable)
        offline.setattr(cli, "_run_individual", unavailable)
        cli.main([*args, "--preflight-only"])
    output = tmp_path / "results"
    assert not (output / "report.json").exists()
    inventory = json.loads((output / "dextrove_inventory.json").read_text())
    assert inventory["physics"] == "newton"
    counts = dict(discovered=5, eligible=3, excluded=2, grippers=8, planned_cases=24)
    assert {k: inventory[k] for k in counts} == counts
    entries = {o["id"]: (o["category"], o["status"]) for o in inventory["objects"]}
    assert entries == {
        book: ("book", "ready"),
        apple: ("fruit", "ready"),
        kit: ("kit", "excluded"),
        proxy: ("proxy", "excluded"),
        bottle: ("bottle", "ready"),
    }
    rejected = next(o for o in inventory["objects"] if o["id"] == kit)
    assert "found 2" in rejected["reason"]
    from embodichain.lab.sim.spawn.usd import rigid_desc_from_usd
    from embodichain.extensions.benchmarks.grasp_pose_generator._dexuni_collision import (
        dexuni_collision_mesh,
    )

    source = output / "dextrove_visual" / f"{bottle}.usda"
    cfg = RigidObjectCfg.from_dict(
        dict(
            uid="target",
            body_type="dynamic",
            asset_physics_mode="overlay",
            source={"file_path": str(source)},
        )
    )
    desc, _ = rigid_desc_from_usd(cfg, newton_solver_type="dexuni")
    assert not desc.collisions
    verts, _ = dexuni_collision_mesh(desc, cfg)
    assert np.ptp(verts[:, 2]) == pytest.approx(0.08)
    original = Usd.Stage.Open(str(downloaded / "objects" / bottle / f"{bottle}.usda"))
    assert original.GetPrimAtPath("/Prop/Part1").IsInstance() == instanceable
    assert original.GetPrimAtPath("/Prop/Part1/Inner/Body").HasAPI(
        UsdPhysics.CollisionAPI
    )
    assert original.GetPrimAtPath("/Prop/Lid").IsActive()

    bundled = (
        files("embodichain.extensions.benchmarks.grasp_pose_generator") / "suite.yaml"
    )
    defaults = yaml.safe_load(bundled.read_text())
    hand_root = tmp_path / "grippers"
    for hand in defaults["grippers"]:
        (hand_root / hand).mkdir(parents=True)
        (hand_root / hand / f"{hand}.urdf").write_text('<robot name="hand"/>')
    monkeypatch.setattr(
        "embodichain.data.get_data_path",
        {"GraspBenchmark/grippers": str(hand_root)}.__getitem__,
    )

    def run_without_candidates(jobs, root, opts, visual):
        assert opts.num_envs == 256
        results = []
        for spec, method, source in jobs:
            assert method == "antipodal" and source is None
            assert spec["enable_disturbance"] == defaults["enable_disturbance"]
            assert spec["close_wait_steps"] == defaults["close_wait_steps"]
            assert spec["collision_threshold"] == defaults["collision_threshold"]
            assert spec["min_rest_height_m"] == 0.06
            assert spec["rigid"]["attrs"]["mass_props"]["mass"] == 0.015
            dexuni = spec["dexuni"]
            stiffness = dexuni.get("stiffness", spec["stiffness"])
            assert dexuni["damping"] == pytest.approx(0.1 * stiffness)
            assert spec.get("rotation_shift_deg", [0, 0, 0]) == [0, 0, 0]
            assert spec.get("root_from_tcp") == defaults["grippers"][
                spec["gripper"]
            ].get("root_from_tcp")
            results.append(
                dict(
                    spec,
                    physics=opts.physics,
                    algorithm=method,
                    count=0,
                    trials=[],
                    finished=True,
                )
            )
        return results

    monkeypatch.setattr(cli, "_run_individual", run_without_candidates)
    cli.main(args)
    report = json.loads((output / "report.json").read_text())
    assert report["workers"] == 6
    assert report["protocol"]["closing_mode"] == "open_length"
    assert report["protocol"]["preload_ratio"] == 0.1
    assert {k: report["dextrove"][k] for k in counts} == counts
    assert report["dextrove"]["inventory"] == "dextrove_inventory.json"
    assert report["complete"]
    assert {
        (c["object"], c["category"], c["gripper"]) for c in report["case_inventory"]
    } == {
        (uid, category, hand)
        for uid, category in ((book, "book"), (apple, "fruit"), (bottle, "bottle"))
        for hand in defaults["grippers"]
    }


def test_rest_height_excludes_before_sampling_and_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Rotating the long local Z axis onto the table leaves exactly 6 cm along arena Z.
    validator = Mock()
    validator.initial = torch.tensor(
        [[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0.03], [0, 0, 0, 1]],
        dtype=torch.float64,
    )
    vertices = torch.tensor([[[-0.03, 0, 0.2], [0.03, 0, -0.2]]], dtype=torch.float64)
    validator.obj.get_semantic_mesh.return_value = (vertices, None)
    generate = Mock(
        return_value=([], dict(sampled_poses=0, collision_tested=0, collision_passed=0))
    )
    monkeypatch.setattr(cli, "_make_validator", Mock(return_value=validator))
    monkeypatch.setattr(cli, "_generate", generate)
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    spec = dict(
        object="block",
        category="block",
        gripper="FrankaPandaHand",
        seed=0,
        placement="default",
        rigid={"uid": "target"},
        min_rest_height_m=0.06,
    )
    args = SimpleNamespace(
        physics="default",
        num_envs=1,
        resume=True,
        headless=True,
        command="run",
        candidate_limit=2,
    )

    def run():
        return cli._run_case(spec, "antipodal", None, tmp_path, tmp_path, args)

    excluded = run()
    assert excluded["finished"] and excluded["rest_height_m"] == 0.06
    assert run() == excluded
    assert summarize([excluded])["overall"]["objects"] == 0
    generate.assert_not_called()
    spec["object"] = "taller"
    vertices[0, 0, 0] = -0.031
    eligible = run()
    generate.assert_called_once()
    report = summarize([excluded, eligible])
    assert report["excluded_cases"] == 1
    assert report["overall"]["objects"] == 1
    assert report["overall"]["algorithms"]["antipodal"]["metrics"]["Hit@10"] == 0


def test_dataset_categories_expand_extracted_usd_packages(tmp_path: Path) -> None:
    from pxr import Usd, UsdGeom, UsdPhysics

    root = tmp_path / "desk_subset"
    source_paths = {}
    for category, model in (("book", "atlas"), ("book", "novel"), ("cup", "mug")):
        path = (
            root / category / f"{model}-uuid" / model / "simready_usd" / f"{model}.usda"
        )
        if category == "cup":
            path = root / category / model / f"{model}.usda"
        path.parent.mkdir(parents=True)
        stage = Usd.Stage.CreateNew(str(path))
        cube = UsdGeom.Cube.Define(stage, "/Target")
        cube.CreateSizeAttr(0.04)
        body = cube.GetPrim()
        stage.SetDefaultPrim(body)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdPhysics.CollisionAPI.Apply(body)
        if model == "mug":
            profiles = {}
            for backend in ("PhysX", "Newton"):
                variants = body.GetVariantSets().AddVariantSet(backend)
                for choice in ("Enabled", "Disabled"):
                    variants.AddVariant(choice)
                profiles[backend] = {
                    "prim": "/Target",
                    "variantSetName": backend,
                    "activateOption": "Enabled",
                }
            stage.GetRootLayer().customLayerData = {
                "SimReady_Metadata": {"Variants": {"Physics": profiles}}
            }
        stage.GetRootLayer().Save()
        source_paths[model] = (category, path)

    suite = {
        "dataset_root": "desk_subset",
        "objects": [
            {
                "category": category,
                "rotation_shift_deg": [0, 90, 0] if category == "book" else [0, 0, 0],
                "rigid": {
                    "body_type": "dynamic",
                    "asset_physics_mode": "overlay",
                    "attrs": {"mass_props": {"mass": mass}},
                },
            }
            for category, mass in (("book", 0.12), ("cup", 0.08))
        ],
    }
    objects = cli.suite_objects(suite, tmp_path)
    assert (
        cli.suite_objects(
            suite | {"dataset_root": str(root)},
            tmp_path / "elsewhere",
            physics="newton",
        )
        == objects
    )
    assert {obj["id"] for obj in objects} == set(source_paths)
    for obj in objects:
        category, path = source_paths[obj["id"]]
        assert obj["category"] == category
        assert obj["rotation_shift_deg"] == (
            [0, 90, 0] if category == "book" else [0, 0, 0]
        )
        cfg = RigidObjectCfg.from_dict(obj["rigid"])
        assert Path(cfg.source.file_path) == path
        assert cfg.attrs.mass_props.mass == (0.12 if category == "book" else 0.08)
        if obj["id"] == "mug":
            assert cfg.source.variants == {
                "/Target": {"Newton": "Enabled", "PhysX": "Disabled"}
            }


def test_suite_gripper_ids_and_invalid_calibration(tmp_path: Path) -> None:
    hand = "FrankaPandaHand"
    assert cli._suite_grippers([hand]) == {hand: {}}
    with pytest.raises(ValueError, match="use_catalog_urdf"):
        cli._suite_grippers({hand: {"use_catalog_urdf": "false"}})
    reflection = np.diag([-1, 1, 1, 1]).tolist()
    with pytest.raises(ValueError, match="root_from_tcp"):
        cli._suite_grippers({hand: {"root_from_tcp": reflection}})
    with pytest.raises(ValueError):
        cli._suite_grippers({hand: {"root_from_contact_frame": np.eye(4).tolist()}})
    for prop in ("stiffness", "max_effort"):
        for invalid in (-1, float("inf"), True):
            with pytest.raises(ValueError, match=prop):
                cli._suite_grippers({hand: {prop: invalid}})
    names = resolve_gripper_defaults(hand)["control_parts"]["eef"]
    for field in ("open_qpos", "close_qpos"):
        for invalid in (
            {"unknown_joint": 0.0},
            dict.fromkeys(names, True),
            dict.fromkeys(names, float("nan")),
        ):
            with pytest.raises(ValueError, match=field):
                cli._suite_grippers({hand: {field: invalid}})
    suite = tmp_path / "suite.yaml"
    suite.write_text(f"grippers:\n  {hand}: {{}}\n  {hand}: {{}}\n")
    with pytest.raises(ValueError, match=f"Duplicate suite key '{hand}'"):
        cli.main(["run", "--suite", str(suite), "--output", str(tmp_path)])


@pytest.mark.parametrize(
    "config",
    [
        {"solver_substeps": 0},
        {"pad_solref": [-10, 1]},
        {"pad_condim": 2},
        {"pad_condim": True},
        {"pad_mu_torsional": -0.01},
        {"pad_mu_torsional": float("nan")},
        {"finger_mass_props": {"mass_kg": 0}},
        {"finger_mass_props": {"mass_kg": 0.02, "recompute_inertia": "false"}},
        {"collision_link_mass_scale": float("nan")},
        {"link_masses_kg": {"finger": -0.01}},
        {"damping": True},
        {"substeps": 8},
    ],
)
def test_gripper_rejects_invalid_dexuni_settings(config: dict) -> None:
    with pytest.raises(ValueError, match="dexuni"):
        cli._suite_grippers({"FrankaPandaHand": {"dexuni": config}})


def test_validate_case_inherits_and_overrides_dexuni_settings(tmp_path: Path) -> None:
    case = tmp_path / "case.yaml"
    poses = tmp_path / "poses.jsonl"
    poses.write_text("")
    out = tmp_path / "results"
    spec = {
        "object": "block",
        "gripper": "TianjiMarvinGripper",
        "variant": "left",
        "rigid": {"uid": "target"},
    }
    args = [
        "validate",
        "--case",
        str(case),
        "--poses",
        str(poses),
        "--output",
        str(out),
        "--resume",
    ]

    def validate(settings):
        case.write_text(yaml.safe_dump(spec | {"dexuni": settings}))
        cli.main(args)
        return [json.loads(path.read_text()) for path in out.glob("*.json")]

    mass = {"left_hand_finger_1_link": 0.03}
    original = validate({"link_masses_kg": mass})
    assert len(original) == 1
    assert original[0]["protocol"]["link_masses_kg"] == mass
    assert original[0]["protocol"]["solver_substeps"] == 32
    assert original[0]["protocol"]["collision_link_mass_scale"] == 1000
    assert original[0]["protocol"]["pad_condim"] == 4
    assert original[0]["protocol"]["pad_mu_torsional"] == 0.01
    changed = validate(
        {"link_masses_kg": mass, "solver_substeps": 7, "pad_solref": None}
    )
    assert len(changed) == 2
    active = next(item for item in changed if item["protocol"]["solver_substeps"] == 7)
    assert "pad_solref" not in active["protocol"]
    assert active["provenance"]["link_masses_kg"] == mass
    assert (
        len(
            validate({"link_masses_kg": mass, "solver_substeps": 7, "pad_solref": None})
        )
        == 2
    )
    inherited = validate(
        {"link_masses_kg": mass, "pad_condim": None, "pad_mu_torsional": None}
    )
    assert len(inherited) == 3
    source = next(item for item in inherited if "pad_condim" not in item["protocol"])
    assert "pad_mu_torsional" not in source["provenance"]
    legacy = validate({"link_masses_kg": mass, "finger_mass_props": None})
    assert len(legacy) == 4
    assert sum("finger_mass_props" not in item["protocol"] for item in legacy) == 1


def test_suite_close_wait_steps_defaults_to_zero_and_rejects_invalid_counts() -> None:
    assert cli._close_wait_steps({}) == 0
    for invalid in (-1, 2.5, True):
        with pytest.raises(ValueError, match="close_wait_steps"):
            cli._close_wait_steps({"close_wait_steps": invalid})


def test_centered_block_example_keeps_palm_above_block() -> None:
    fixtures = files("embodichain.extensions.benchmarks.grasp_pose_generator")
    case = yaml.safe_load((fixtures / "block.yaml").read_text())
    centered = json.loads((fixtures / "candidates.jsonl").read_text().splitlines()[2])
    hand = resolve_gripper_defaults(case["gripper"])
    geometry = gripper_geometry.build_gripper_closing_geometry(hand, sample_count=2)
    object_from_contact = (
        centered["T_object_tcp"]
        @ np.linalg.inv(hand["default_root_from_tcp"])
        @ hand["root_from_contact_frame"]
    )
    palm_z = (
        geometry.body[0].numpy() @ object_from_contact[2, :3]
        + object_from_contact[2, 3]
    )
    assert palm_z.min() > case["rigid"]["shape"]["size"][2] / 2


def test_case_uses_tcp_for_geometry_and_drive_settings_for_simulation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hand = "TianjiMarvinGripper"
    tcp = np.eye(4)
    tcp[0, 3] = 0.03
    fingers = resolve_gripper_defaults(hand, variant="right")["control_parts"]["eef"]
    calibration = {
        "variant": "right",
        "root_from_tcp": tcp.tolist(),
        "stiffness": 0.0,
        "max_effort": 27.0,
        "open_qpos": dict.fromkeys(fingers, -0.012),
        "close_qpos": dict.fromkeys(fingers, -0.048),
    }
    urdf = tmp_path / "hand.urdf"
    urdf.write_text('<robot name="local"/>')
    spec = dict(
        gripper=hand,
        object="block",
        category="block",
        seed=0,
        placement="default",
        rigid={"uid": "target"},
        gripper_urdf="hand.urdf",
        collision_threshold=0.005,
        close_wait_steps=25,
        enable_disturbance=False,
        rotation_shift_deg=[0, 90, 0],
        **cli._suite_grippers({hand: calibration})[hand],
    )
    options = SimpleNamespace(
        physics="default",
        num_envs=1,
        resume=False,
        headless=True,
        command="run",
        candidate_limit=512,
    )
    validator = Mock()
    validator.return_value.cfg.joint_commands = {
        "open": calibration["open_qpos"],
        "grasp": calibration["close_qpos"],
    }
    geometry = Mock()
    generator = Mock(side_effect=RuntimeError("stop before mesh sampling"))
    monkeypatch.setattr(grasp_validation, "GraspValidator", validator)
    monkeypatch.setattr(gripper_geometry, "build_gripper_collision_geometry", geometry)
    monkeypatch.setattr(
        "embodichain.toolkits.graspkit.pg_grasp.AntipodalGraspPoseGenerator", generator
    )
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    with pytest.raises(RuntimeError, match="stop before mesh sampling"):
        cli._run_case(spec, "antipodal", None, tmp_path, tmp_path, options)
    assert "physics_config" not in validator.call_args.kwargs
    assert "prepare_hand_collision" not in validator.call_args.kwargs
    assert validator.call_args.kwargs["close_wait_steps"] == 25
    assert validator.call_args.kwargs["enable_disturbance"] is False
    assert validator.call_args.kwargs["disturbance_leg_steps"] == 20
    assert validator.call_args.kwargs["hold_steps"] == 40
    assert validator.call_args.kwargs["rotation_shift_deg"] == [0, 90, 0]
    assert validator.call_args.kwargs["stiffness"] == 0.0
    assert validator.call_args.kwargs["max_effort"] == 27.0
    assert validator.call_args.kwargs["open_qpos"] == calibration["open_qpos"]
    assert validator.call_args.kwargs["close_qpos"] == calibration["close_qpos"]
    assert validator.call_args.kwargs["variant"] == "right"
    assert generator.call_args.kwargs["collision_cfg"].collision_threshold == 0.005
    assert generator.call_args.kwargs["algorithm_cfg"].max_candidates == 512
    assert generator.call_args.kwargs["algorithm_cfg"].sample_count == 10_000
    assert validator.call_args.kwargs["gripper_urdf"] == urdf
    np.testing.assert_allclose(validator.call_args.kwargs["root_from_tcp"], tcp)
    assert geometry.call_args.args[0]["root_link"] == "right_hand_base_link"
    assert geometry.call_args.args[0]["fpath"] == str(urdf)
    assert (
        geometry.call_args.args[0]["joint_commands"]["open"] == calibration["open_qpos"]
    )
    assert geometry.call_args.args[0]["mesh_paths"] == {}
    assert geometry.call_args.kwargs.keys() == {"root_from_tcp"}
    np.testing.assert_allclose(geometry.call_args.kwargs["root_from_tcp"], tcp)


@pytest.mark.parametrize(
    ("hand", "physics", "master", "custom_settings"),
    [
        ("FrankaPandaHand", "default", "fr3_finger_joint1", None),
        ("DHPGI14080", "default", "gripper_finger1_joint_1", None),
        ("RobotiqArg2F85", "default", "finger_joint", None),
        ("RobotiqArg2F140", "default", "finger_joint", None),
        ("RobotiqArg2F140", "default", "finger_joint", {}),
        ("RobotiqArg2F140", "newton", None, None),
        ("CobotMagicV100Gripper", "default", "joint7", None),
        ("PikaGripper", "default", "FINGER1_JOINT", None),
        ("TianjiMarvinGripper", "default", "LEFT_HAND_FINGER_1", None),
        ("SO101Follower", "newton", None, None),
        ("RobotiqArg2F85", "newton", None, {"max_effort": 12.5}),
        (
            "FrankaPandaHand",
            "default",
            "fr3_finger_joint1",
            {
                "stiffness": 300.0,
                "open_qpos": {"fr3_finger_joint1": 0.028, "fr3_finger_joint2": 0.028},
            },
        ),
    ],
)
def test_suite_stages_hand_with_backend_coupling_and_separate_drive_gains(
    monkeypatch: pytest.MonkeyPatch,
    hand: str,
    physics: str,
    master: str | None,
    custom_settings: dict | None,
) -> None:
    fixtures = files("embodichain.extensions.benchmarks.grasp_pose_generator")
    suite = yaml.load((fixtures / "suite.yaml").read_text(), Loader=cli._SuiteLoader)
    settings = suite["grippers"][hand] if custom_settings is None else custom_settings
    options = cli._suite_grippers({hand: settings})[hand]
    variant = options.get("variant")
    defaults = resolve_gripper_defaults(hand, variant=variant)
    # Standalone drives can differ from the mounted defaults. Extracted hands
    # use the subtree description because the catalog model may be a whole arm.
    native_drives = (
        defaults["joint_drive_props"]
        if defaults.get("extract_subtree")
        else resolve_robot_cfg(hand, variant=variant).joint_drive_props.to_dict()
    )
    manager = Mock()
    add_robot = manager.return_value.add_robot
    add_robot.side_effect = RuntimeError("stop before spawning robot")
    monkeypatch.setattr(grasp_validation, "SimulationManager", manager)
    with pytest.raises(RuntimeError, match="stop before spawning robot"):
        cli._make_validator(
            dict(
                object_cfg=RigidObjectCfg(uid="target"),
                gripper=hand,
                physics=physics,
                **options,
            ),
            num_envs=1,
            pair_capacity=None,
        )
    (cfg,) = add_robot.call_args.args
    assert (cfg.mimic_compliance or {}) == (
        {master: MimicComplianceCfg(0.0, 0.0)} if master else {}
    )
    fingers = defaults["control_parts"]["eef"]
    if custom_settings is None:
        assert {"open_qpos", "close_qpos"} <= settings.keys()
    for field, command in (("open_qpos", "open"), ("close_qpos", "grasp")):
        assert cfg.joint_commands[command] == settings.get(
            field, defaults["joint_commands"][command]
        )
    if hand == "DHPGI14080":
        assert cfg.joint_commands["grasp"] == dict.fromkeys(fingers, 0.04)
        assert defaults["joint_commands"]["grasp"] == dict.fromkeys(fingers, 0.024)
    stage = ["stage_0", "stage_1", "stage_2"]
    for prop, stage_value in (
        ("stiffness", 30000.0),
        ("damping", 350.0),
        ("max_effort", 2000.0),
    ):
        hand_value = settings.get(prop, native_drives[prop])
        if physics == "newton":
            calibration = suite["grippers"][hand].get("dexuni", {}) | settings.get(
                "dexuni", {}
            )
            hand_value = calibration.get(prop, hand_value)
        _, names, values = resolve_matching_names_values(
            getattr(cfg.joint_drive_props, prop), [*fingers, *stage]
        )
        assert names == [*fingers, *stage]
        assert values == [hand_value] * len(fingers) + [stage_value] * len(stage)


@pytest.mark.gpu
@pytest.mark.subprocess_sim
@pytest.mark.parametrize(
    ("physics", "hand"),
    [
        ("newton", "FrankaPandaHand"),
        pytest.param("newton", "CobotMagicV100Gripper", marks=pytest.mark.slow),
        pytest.param("newton", "TianjiMarvinGripper", marks=pytest.mark.slow),
        ("default", "FrankaPandaHand"),
    ],
)
def test_gpu_cli_isolates_missed_and_held_grasps(
    tmp_path: Path, physics: str, hand: str
) -> None:
    """Two misses and a centred grasp share a native three-arena batch."""
    fixtures = files("embodichain.extensions.benchmarks.grasp_pose_generator")
    case_file = fixtures / "block.yaml"
    if hand != "FrankaPandaHand":
        block = yaml.safe_load(case_file.read_text())
        suite = yaml.safe_load((fixtures / "suite.yaml").read_text())
        block.update(gripper=hand, close_wait_steps=60, **suite["grippers"][hand])
        case_file = tmp_path / f"{hand}-block.yaml"
        case_file.write_text(yaml.safe_dump(block))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "embodichain",
            "benchmark",
            "grasp-pose-generator",
            "validate",
            *([] if physics == "newton" else ["--physics", "default"]),
            "--case",
            str(case_file),
            "--poses",
            str(fixtures / "candidates.jsonl"),
            "--num-envs",
            "3",
            "--output",
            str(tmp_path),
        ],
        check=True,
        timeout=240,
    )
    (checkpoint,) = tmp_path.glob("*.json")
    case = json.loads(checkpoint.read_text())
    assert case["protocol"]["physics"] == physics
    assert case["protocol"].get("mimic_coupling") == (
        "hard" if physics == "default" else None
    )
    assert case["protocol"]["close_wait_steps"] == (
        0 if hand == "FrankaPandaHand" else 60
    )
    assert case["protocol"]["solver"] == (
        "dexuni" if physics == "newton" else "default"
    )
    if physics == "newton":
        assert case["protocol"]["coupling"] == "auto"
        assert case["solver_backends"]["validation"] == "pure_mujoco"
    assert case["finished"]
    assert case["protocol"]["enable_disturbance"] is True
    trials = {r["rank"]: r for r in case["trials"]}
    assert len(case["trials"]) == 3 and set(trials) == {1, 2, 3}
    for rank in (1, 2):
        assert trials[rank]["failure_stage"] == "lift" and not trials[rank]["success"]
        assert trials[rank]["close_left_contact"] is False
        assert trials[rank]["close_right_contact"] is False
    centred = trials[3]
    assert centred["close_left_contact"] is True
    assert centred["close_right_contact"] is True
    assert centred["lift_success"] is True
    assert centred["disturbance"]["entered"]
    assert centred["disturbance"]["duration_s"] == pytest.approx(0.8)
    command_peak = case["protocol"]["command_peak_m_s2"]
    assert (
        0.75 * command_peak
        < centred["peak_axis_acceleration_m_s2"]
        <= centred["peak_acceleration_m_s2"]
    )
    if hand == "FrankaPandaHand":
        assert centred["success"] is True
        assert centred["hold"]["success"] is True
        assert centred["retention"]["0.4"] is True
    if physics == "default":
        assert centred["peak_acceleration_m_s2"] < 1.3 * command_peak


def test_benchmark_rejects_one_way_hand_target_contact_before_scoring() -> None:
    validator = Mock()
    validator.sim.spawn_result.get_solver_diagnostics.return_value = {
        "ownership_reason": "collision_filter",
        "features": {
            "backend": "coupled",
            "mujoco_joint_count": 7,
            "vbd_dynamic_body_count": 1,
            "two_way_coupling_enabled": False,
        },
    }
    case = {"physics": "newton"}
    with pytest.raises(ValueError, match="one-way.*collision_filter"):
        cli._record_solver_backend(case, validator, "validation")
    assert case["solver_backends"] == {"validation": "coupled"}
    assert case["solver_ownership_reasons"] == {"validation": "collision_filter"}


@pytest.mark.parametrize(
    ("available", "limits", "selected", "arenas"),
    [
        (17, [], 17, 17),
        (513, ["--candidate-limit", "512", "--num-envs", "256"], 512, 256),
    ],
)
def test_short_pair_and_partial_resume_use_only_pending_arenas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    available: int,
    limits: list[str],
    selected: int,
    arenas: int,
) -> None:
    fixtures = files("embodichain.extensions.benchmarks.grasp_pose_generator")
    block = yaml.safe_load((fixtures / "block.yaml").read_text())
    custom = {
        "solver_substeps": 8,
        "pad_solref": [0.01, 1.0],
        "pad_condim": 4,
        "pad_mu_torsional": 0.007,
        "finger_mass_props": {"mass_kg": 0.025, "recompute_inertia": True},
        "collision_link_mass_scale": 2.0,
        "link_masses_kg": {"fr3_leftfinger": 0.03},
        "stiffness": 325.0,
        "damping": 0,
        "max_effort": 18.0,
    }
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        yaml.safe_dump(
            {
                "grippers": {
                    block["gripper"]: {
                        "stiffness": 90,
                        "max_effort": 40,
                        "dexuni": custom,
                    }
                },
                "objects": [
                    {"id": name, "rigid": block["rigid"]} for name in ("short", "empty")
                ],
                "algorithms": {"frozen": "{object}.jsonl"},
            }
        )
    )
    (tmp_path / "empty.jsonl").touch()
    candidates = []
    for rank in range(1, available + 1):
        pose = np.eye(4)
        pose[0, 3] = rank / 1000
        candidates.append(json.dumps({"T_object_tcp": pose.tolist()}))
    (tmp_path / "short.jsonl").write_text("\n".join(candidates))
    batches = []
    arena_counts = []
    outcome = _result(_trace(121), True, False, disturbance_leg_steps=20, hold_steps=40)

    def validator(*, num_envs, **kwargs):
        assert kwargs["physics"] == "newton"
        assert kwargs["arena_collision_policy"] == "shared"
        assert kwargs["use_plane_support"] is True
        assert kwargs["physics_config"]["num_substeps"] == 8
        assert (kwargs["stiffness"], kwargs["damping"], kwargs["max_effort"]) == (
            325,
            0,
            18,
        )
        solver = kwargs["physics_config"]["solver_cfg"]
        assert solver["coupling"] == "auto"
        assert solver["mujoco_options"]["separate_worlds"] is True
        assert solver["mujoco_options"]["enable_multiccd"] is True
        assert callable(kwargs["prepare_hand_collision"])
        assert callable(kwargs["prepare_target_collision"])
        arena_counts.append(num_envs)

        def validate(batch):
            assert batch.shape == (num_envs, 4, 4)
            batches.append(np.rint(batch[:, 0, 3] * 1000).astype(int).tolist())
            return [outcome] * len(batch)

        sim = Mock(num_envs=num_envs)
        sim.spawn_result.get_solver_diagnostics.return_value = {
            "features": {"backend": "pure_mujoco"},
            "ownership_reason": "dynamic_rigid",
        }
        return Mock(initial=torch.eye(4), sim=sim, validate=validate)

    monkeypatch.setattr(cli, "ProcessPoolExecutor", lambda **_: ThreadPoolExecutor(1))
    monkeypatch.setattr(grasp_validation, "GraspValidator", validator)
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 0)
    out = tmp_path / "results"
    args = ["run", "--suite", str(suite), "--resume", "--output", str(out), *limits]
    cli.main(args + ["--workers", "1"])
    assert arena_counts == [arenas]
    assert [rank for batch in batches for rank in batch] == list(range(1, selected + 1))
    report = json.loads((out / "report.json").read_text())
    assert report["complete"]
    assert report["protocol"]["solver"] == "dexuni"
    assert report["protocol"]["solver_substeps"] == 32
    assert report["protocol"]["gripper_overrides"] == {block["gripper"]: custom}
    assert report["protocol"]["candidate_limit"] == (512 if limits else 256)
    assert report["protocol"]["arena_limit"] == 256
    inventory = {case["object"]: case for case in report["case_inventory"]}
    assert inventory["empty"]["count"] == 0
    assert inventory["short"]["solver_backends"] == {"validation": "pure_mujoco"}
    checkpoint = out / (inventory["short"]["trial_id_prefix"] + ".json")
    short = json.loads(checkpoint.read_text())
    for field, value in custom.items():
        assert short["protocol"][field] == short["provenance"][field] == value
    pending_ranks = [4, selected]
    done = [row for row in short["trials"] if row["rank"] not in pending_ranks]
    checkpoint.write_text(json.dumps(short | {"finished": False, "trials": done}))
    cli.main(args)
    assert arena_counts == [arenas, 2] and batches[-1] == pending_ranks
    assert json.loads(checkpoint.read_text())["trials"] == short["trials"]
    resumed = json.loads((out / "report.json").read_text())
    assert resumed["workers"] == 2 and report["workers"] == 1
    assert [case["object"] for case in resumed["case_inventory"]] == ["short", "empty"]
    assert resumed["overall"] == report["overall"]


@pytest.mark.gpu
@pytest.mark.subprocess_sim
def test_physx_suite_executes_first_256_ranked_poses_in_one_batch(
    tmp_path: Path,
) -> None:
    fixtures = files("embodichain.extensions.benchmarks.grasp_pose_generator")
    block = yaml.safe_load((fixtures / "block.yaml").read_text())
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        yaml.safe_dump(
            {
                "objects": [{"id": block["object"], "rigid": block["rigid"]}],
                "grippers": [block["gripper"]],
                "algorithms": {"frozen": "poses.jsonl"},
            }
        )
    )
    # The first and the excluded 257th grasps are centered. Each intervening
    # grasp intentionally misses the block by a distinct horizontal offset.
    fixture_rows = (fixtures / "candidates.jsonl").read_text().splitlines()
    centered = fixture_rows[2]
    missed = json.loads(fixture_rows[0])
    rows = [centered]
    for i in range(255):
        missed["T_object_tcp"][0][3] = 0.15 + i * 0.0001
        rows.append(json.dumps(missed))
    (tmp_path / "poses.jsonl").write_text("\n".join([*rows, centered]))
    out = tmp_path / "results"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "embodichain",
            "benchmark",
            "grasp-pose-generator",
            "run",
            "--physics",
            "default",
            "--suite",
            str(suite),
            "--headless",
            "--output",
            str(out),
        ],
        check=True,
        timeout=180,
    )
    (case_file,) = (p for p in out.glob("*.json") if p.name != "report.json")
    case = json.loads(case_file.read_text())
    assert case["finished"] and case["count"] == 256
    assert case["performance"]["validation_arenas"] == 256
    trials = case["trials"]
    assert [r["rank"] for r in trials] == list(range(1, 257))
    assert trials[0]["success"]
    assert all(r["failure_stage"] == "lift" and not r["success"] for r in trials[1:])


def test_visual_report_distinguishes_observed_and_unexecuted_grasps(
    tmp_path: Path,
) -> None:
    from embodichain.extensions.benchmarks.grasp_pose_generator import _reporting

    case = dict(category="book", object="atlas", count=1, finished=True)
    base = dict(rank=1, status="ok")
    cases = [
        dict(case, gripper="A", trials=[dict(base, success=True)]),
        dict(
            case, gripper="B", trials=[dict(base, success=False, failure_stage="lift")]
        ),
        dict(case, gripper="C", count=0, trials=[]),
    ]
    protocol = {"physics": "default", "enable_disturbance": True}
    assert _reporting._visual_report(cases, protocol)["complete"]
    cases.extend(
        [
            dict(
                case,
                gripper="D",
                finished=False,
                trials=[dict(base, status="missing", reason="unavailable contact")],
            ),
            dict(case, gripper="E", count=0, trials=[], error="asset missing"),
        ]
    )
    report = _reporting._visual_report(cases, protocol)
    assert not report["complete"]
    assert report["counts"] == {
        "success": 1,
        "failed": 2,
        "missing": 1,
        "error": 1,
    }
    assert (report["cases"][2]["status"], report["cases"][2]["reason"]) == (
        "failed",
        "no candidate",
    )
    assert report["attempts"] == 3
    assert [row["attempts"] for row in report["cases"]] == [1, 1, 0, 1, 0]
    _reporting._write_visual_report(tmp_path, report)
    markdown = (tmp_path / "report.md").read_text()
    assert "2 failed" in markdown
    for gripper, outcome in (
        ("A", "Success | —"),
        ("B", "Failed | lift"),
        ("C", "Failed | no candidate"),
        ("D", "Missing | unavailable contact"),
        ("E", "Error | asset missing"),
    ):
        assert f"| {gripper} | book | atlas | {outcome} |" in markdown
