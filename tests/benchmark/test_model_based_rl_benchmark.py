# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Unit tests for the standardized Model-Based RL benchmark package and CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from embodichain.extensions.benchmarks.model_based_rl import (
    CriterionSpec,
    RunProvenance,
    RunRecord,
    aggregate_records,
    format_markdown_report,
    list_suites,
    load_suite,
    load_task_registry,
    resolve_task_config_dir,
    validate_suite,
    write_report_bundle,
)
from embodichain.extensions.benchmarks.model_based_rl.cli import main as cli_main
from embodichain.extensions.benchmarks.model_based_rl.contracts import (
    VALID_TASK_FAMILIES,
)
from embodichain.extensions.benchmarks.model_based_rl.evaluators import (
    bootstrap_paired_difference,
    build_mass_friction_perturbation_grid,
    build_unrun_fidelity_record,
    classify_contact_stratum,
    compute_efficiency_summary,
    compute_stability_summary,
    rescore_episode_traces,
    summarize_robustness_regimes,
    trapezoidal_auc,
)
from embodichain.extensions.benchmarks.model_based_rl.runner import (
    compute_run_fingerprint,
)


def test_registry_covers_all_five_families_and_built_in_suites() -> None:
    registry = load_task_registry()
    assert {
        "diff_cartpole",
        "diff_quadruped",
        "diff_openarm_drawer",
        "force_slide",
        "diff_inhand_cube",
        "diff_bimanual_flip",
        "diff_peg_insert",
    } <= set(registry)

    covered_families = {spec.family for spec in registry.values()}
    assert covered_families == set(VALID_TASK_FAMILIES)

    # Benchmark tasks live inside the benchmark package; official demos remain in tasks/.
    assert registry["diff_cartpole"].ownership == "benchmark"
    assert registry["diff_peg_insert"].ownership == "benchmark"
    assert registry["force_slide"].ownership == "official_task"
    assert registry["diff_quadruped"].ownership == "official_task"

    for spec in registry.values():
        cfg_dir = resolve_task_config_dir(spec)
        assert (cfg_dir / "env.yaml").is_file()

    suites = list_suites()
    assert {"dynamics_smoke", "dynamics_standard", "dynamics_full"} <= set(suites)
    standard = load_suite("dynamics_standard")
    assert standard.eval_episodes == 256
    assert standard.eval_seed == 777
    assert standard.val_seed == 2731


def test_validate_suite_passes_for_all_builtin_dynamics_suites() -> None:
    for suite_id in ("dynamics_smoke", "dynamics_standard", "dynamics_full"):
        issues = validate_suite(suite_id)
        assert issues == [], f"Unexpected validation issues in {suite_id}: {issues}"


def test_efficiency_stability_and_bootstrap_metrics() -> None:
    history = [
        {"step": 0, "wall_time_s": 0.0, "success_rate": 0.0},
        {"step": 100, "wall_time_s": 10.0, "success_rate": 0.5},
        {"step": 200, "wall_time_s": 20.0, "success_rate": 0.85},
        {"step": 300, "wall_time_s": 30.0, "success_rate": 0.70},
        {"step": 400, "wall_time_s": 40.0, "success_rate": 0.82},
        {"step": 500, "wall_time_s": 50.0, "success_rate": 0.90},
        {"step": 600, "wall_time_s": 60.0, "success_rate": 0.95},
    ]
    eff = compute_efficiency_summary(history, threshold=0.80, sustain_evals=3)
    assert eff.steps_to_threshold_first_hit == 200
    assert eff.steps_to_threshold_sustained == 400
    assert eff.wall_time_to_threshold_s == pytest.approx(40.0)
    assert eff.sample_auc == pytest.approx(
        trapezoidal_auc(
            [p["step"] for p in history],
            [p["success_rate"] for p in history],
        )
    )

    stab = compute_stability_summary(history, threshold=0.80, nan_count=1, oom_count=0)
    assert stab.nan_count == 1
    assert stab.post_threshold_drops == 1

    ci = bootstrap_paired_difference([0.9, 0.85, 0.95], [0.5, 0.55, 0.6], seed=0)
    assert ci["mean_diff"] is not None and ci["mean_diff"] > 0.3
    assert ci["ci_low"] is not None and ci["ci_high"] is not None
    assert ci["ci_low"] <= ci["mean_diff"] <= ci["ci_high"]


def test_contact_stratum_classification_and_robustness_grid() -> None:
    assert classify_contact_stratum([0, 0, 0]) == "no_contact"
    assert classify_contact_stratum([2, 2, 2]) == "sustained_contact"
    assert classify_contact_stratum([0, 1, 2]) == "contact_switch"

    grid = build_mass_friction_perturbation_grid(0.20)
    assert len(grid) == 7
    assert grid[0]["regime"] == "nominal"
    scored = [
        {**grid[0], "metrics": {"eval/success_rate": 0.90, "eval/avg_reward": 100.0}},
        {**grid[1], "metrics": {"eval/success_rate": 0.80, "eval/avg_reward": 92.0}},
        {**grid[2], "metrics": {"eval/success_rate": 0.60, "eval/avg_reward": 75.0}},
    ]
    summary = summarize_robustness_regimes(scored)
    assert summary.status == "completed"
    assert summary.worst_regime == "mass_+20pct"
    assert summary.worst_perturbed_success_rate == pytest.approx(0.60)
    assert summary.max_success_drop == pytest.approx(0.30)


def test_rescore_episode_traces_separates_primary_and_strict() -> None:
    episodes = [
        [{"opening": 0.10, "jam_rate": 0.0}, {"opening": 0.28, "jam_rate": 0.0}],
        [{"opening": 0.15, "jam_rate": 1.0}, {"opening": 0.29, "jam_rate": 0.0}],
        [{"opening": 0.05, "jam_rate": 0.0}, {"opening": 0.12, "jam_rate": 0.0}],
    ]
    primary = CriterionSpec(
        name="open", kind="final_step", metric_key="opening", threshold=0.225
    )
    strict = CriterionSpec(
        name="no_jam",
        kind="peak_constraint",
        metric_key="jam_rate",
        threshold=0.0,
        comparator="<=",
    )
    p_res = rescore_episode_traces(episodes, primary)
    s_res = rescore_episode_traces(episodes, strict, require_primary=primary)
    assert p_res["passed"] == 2
    assert p_res["success_rate"] == pytest.approx(2.0 / 3.0)
    assert s_res["passed"] == 1
    assert s_res["success_rate"] == pytest.approx(1.0 / 3.0)


def test_aggregation_isolates_not_run_and_gates_speedup_by_provenance(
    tmp_path: Path,
) -> None:
    prov_5090 = RunProvenance(
        gpu_name="RTX 5090", dexsim_version="0.7.1", num_envs=64, deterministic=False
    )
    prov_pro5000 = RunProvenance(
        gpu_name="RTX PRO 5000",
        dexsim_version="0.7.1",
        num_envs=64,
        deterministic=False,
    )
    records = [
        RunRecord(
            task_id="diff_cartpole",
            env_id="DiffCartPole-v1",
            family="balance_flight",
            track="dynamics",
            method_id="shac",
            method_family="analytic",
            runtime_backend="cuda_graph",
            seed=0,
            status="passed",
            provenance=prov_5090,
            total_steps=1000,
            wall_time_s=10.0,
            training_sps=100.0,
            peak_vram_mb=200.0,
            primary_success_rate=0.95,
            avg_return=4.5,
        ).to_dict(),
        RunRecord(
            task_id="diff_cartpole",
            env_id="DiffCartPole-v1",
            family="balance_flight",
            track="dynamics",
            method_id="shac_eager",
            method_family="analytic",
            runtime_backend="eager",
            seed=0,
            status="passed",
            provenance=prov_pro5000,  # Different GPU -> speedup must NOT be computed.
            total_steps=1000,
            wall_time_s=20.0,
            training_sps=50.0,
            peak_vram_mb=180.0,
            primary_success_rate=0.94,
            avg_return=4.4,
        ).to_dict(),
        RunRecord(
            task_id="diff_cartpole",
            env_id="DiffCartPole-v1",
            family="balance_flight",
            track="dynamics",
            method_id="grad_advdr",
            method_family="analytic",
            runtime_backend="eager",
            seed=0,
            status="not_run",
            fidelity=build_unrun_fidelity_record(load_task_registry()["diff_cartpole"]),
        ).to_dict(),
    ]
    aggs = aggregate_records(records)
    by_method = {a["method_id"]: a for a in aggs}
    assert by_method["grad_advdr"]["status"] == "not_run"
    assert by_method["grad_advdr"]["num_seeds"] == 0
    assert by_method["grad_advdr"]["not_run_count"] == 1
    assert math.isnan(by_method["grad_advdr"]["nominal_success_mean"])
    # Cross-GPU provenance mismatch blocks speedup computation.
    assert math.isnan(by_method["shac"]["cg_speedup_vs_eager"])

    md = format_markdown_report(aggs, metadata={"suite_id": "dynamics_standard"})
    assert "`not_run`" in md
    assert "`balance_flight`" in md

    j_path, c_path, m_path = write_report_bundle(
        tmp_path,
        {"schema_version": "1.0", "metadata": {"suite_id": "test"}, "aggregates": aggs},
    )
    assert j_path.is_file() and c_path.is_file() and m_path.is_file()
    assert compute_run_fingerprint({"a": 1, "b": 2}) == compute_run_fingerprint(
        {"b": 2, "a": 1}
    )


def test_cli_list_validate_and_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli_main(["list", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert "dynamics_standard" in listing["suites"]
    assert "diff_openarm_drawer" in listing["tasks"]

    assert cli_main(["validate", "--suite", "dynamics_standard"]) == 0
    assert "validated cleanly" in capsys.readouterr().out

    results_json = tmp_path / "results.json"
    results_json.write_text(
        json.dumps(
            {"schema_version": "1.0", "metadata": {"suite_id": "smoke"}, "runs": []}
        ),
        encoding="utf-8",
    )
    assert cli_main(["report", "--input", str(results_json)]) == 0
    assert (tmp_path / "report.md").is_file()


def test_yaml_specs_follow_configclass_with_missing_validation() -> None:
    from embodichain.extensions.benchmarks.model_based_rl.contracts import (
        MethodSpec,
        SuiteSpec,
        TaskSpec,
    )
    from embodichain.utils.configclass import is_configclass

    for cls in (CriterionSpec, TaskSpec, MethodSpec, SuiteSpec):
        assert is_configclass(cls)
        incomplete = cls()
        with pytest.raises(TypeError):
            incomplete.validate()

    bad_suite = SuiteSpec(
        suite_id="bad",
        tier="smoke",
        track="dynamics",
        tasks=("diff_cartpole",),
        methods=("shac",),
        eval_episodes=10,
    )
    bad_suite.eval_episodes = 0
    with pytest.raises(ValueError):
        bad_suite.validate()


def test_episode_trace_collector_captures_top_level_dynamics_metrics_and_peak_constraints() -> (
    None
):
    import torch

    from embodichain.extensions.benchmarks.model_based_rl.evaluators import (
        EpisodeTraceCollector,
    )

    registry = load_task_registry()

    # 1. Drawer top-level dynamics fields (outside info["metrics"]).
    drawer = registry["diff_openarm_drawer"]
    drawer_collector = EpisodeTraceCollector(
        task=drawer,
        num_envs=2,
        num_episodes=2,
        episode_allocation="balanced",
        save_traces=True,
    )
    drawer_collector.on_step(
        {
            "opening": torch.tensor([0.10, 0.05]),
            "handle_grasp": torch.tensor([1.0, 0.0]),
            "strict_success": torch.tensor([False, False]),
            "success": torch.tensor([False, False]),
            "terminal_observation": torch.zeros((2, 10)),
        }
    )
    drawer_collector.on_step(
        {
            "opening": torch.tensor([0.25, 0.24]),
            "handle_grasp": torch.tensor([1.0, 0.0]),
            "strict_success": torch.tensor([True, False]),
            "success": torch.tensor([True, True]),
        }
    )
    drawer_collector.on_scored_episode(
        {"env_id": 0, "length": 2, "return": 10.0, "success": 1.0, "metrics": {}}
    )
    drawer_collector.on_scored_episode(
        {"env_id": 1, "length": 2, "return": 8.0, "success": 1.0, "metrics": {}}
    )
    spec_summary = drawer_collector.summarize_specialist()
    assert spec_summary["opening"] == pytest.approx(0.245)
    assert spec_summary["handle_grasp"] == pytest.approx(0.5)
    assert drawer_collector.strict_success_rate == pytest.approx(0.5)
    assert len(drawer_collector.episode_traces) == 2
    assert len(drawer_collector.episode_traces[0]) == 2
    assert drawer_collector.episode_traces[0][-1]["success"] == pytest.approx(1.0)

    # 2. Peg mid-episode jam spike must fail peak_constraint even when ending cleanly.
    peg = registry["diff_peg_insert"]
    peg_collector = EpisodeTraceCollector(
        task=peg,
        num_envs=2,
        num_episodes=2,
        episode_allocation="balanced",
        save_traces=True,
    )
    peg_collector.on_step(
        {
            "tip_z": torch.tensor([0.05, 0.05]),
            "d_xy": torch.tensor([0.002, 0.002]),
            "fn_tot": torch.tensor([15.0, 4.0]),
            "jam_rate": torch.tensor([1.0, 0.0]),
            "success": torch.tensor([False, False]),
        }
    )
    peg_collector.on_step(
        {
            "tip_z": torch.tensor([0.01, 0.01]),
            "d_xy": torch.tensor([0.001, 0.001]),
            "fn_tot": torch.tensor([2.0, 2.0]),
            "jam_rate": torch.tensor([0.0, 0.0]),
            "success": torch.tensor([True, True]),
        }
    )
    peg_collector.on_scored_episode(
        {"env_id": 0, "length": 2, "return": 5.0, "success": 1.0, "metrics": {}}
    )
    peg_collector.on_scored_episode(
        {"env_id": 1, "length": 2, "return": 5.0, "success": 1.0, "metrics": {}}
    )
    assert peg_collector.strict_success_rate == pytest.approx(0.5)
    rescored = rescore_episode_traces(
        peg_collector.episode_traces,
        peg.strict_criterion,
        require_primary=peg.primary_criterion,
    )
    assert rescored["passed"] == 1
    assert rescored["success_rate"] == pytest.approx(0.5)


def test_crashed_seeds_do_not_skew_averages_and_gfm_tables_align() -> None:
    prov = RunProvenance(
        gpu_name="RTX 5090", dexsim_version="0.7.1", num_envs=64, deterministic=False
    )
    records = [
        RunRecord(
            task_id="diff_cartpole",
            env_id="DiffCartPole-v1",
            family="balance_flight",
            track="dynamics",
            method_id="shac",
            method_family="analytic",
            runtime_backend="cuda_graph",
            seed=0,
            status="passed",
            provenance=prov,
            total_steps=1000,
            wall_time_s=100.0,
            training_sps=10.0,
            peak_vram_mb=200.0,
            primary_success_rate=0.90,
            avg_return=4.0,
        ).to_dict(),
        RunRecord(
            task_id="diff_cartpole",
            env_id="DiffCartPole-v1",
            family="balance_flight",
            track="dynamics",
            method_id="shac",
            method_family="analytic",
            runtime_backend="cuda_graph",
            seed=1,
            status="crashed",
            error="OOM",
        ).to_dict(),
        RunRecord(
            task_id="diff_cartpole",
            env_id="DiffCartPole-v1",
            family="balance_flight",
            track="dynamics",
            method_id="shac_eager",
            method_family="analytic",
            runtime_backend="eager",
            seed=0,
            status="passed",
            provenance=prov,
            total_steps=1000,
            wall_time_s=200.0,
            training_sps=5.0,
            peak_vram_mb=180.0,
            primary_success_rate=0.90,
            avg_return=4.0,
        ).to_dict(),
    ]
    aggs = aggregate_records(records)
    by_method = {a["method_id"]: a for a in aggs}
    assert by_method["shac"]["num_seeds"] == 1
    assert by_method["shac"]["crash_count"] == 1
    assert by_method["shac"]["wall_time_s_mean"] == pytest.approx(100.0)
    assert by_method["shac"]["cg_speedup_vs_eager"] == pytest.approx(2.0)

    md = format_markdown_report(
        aggs,
        metadata={"suite_id": "dynamics_standard"},
        gradient_audits=[
            {
                "env_id": "DiffCartPole-v1",
                "status": "passed",
                "horizon_steps": 6,
                "overall_rel_err": 1e-4,
                "overall_cosine": 1.0,
                "strata": {},
            }
        ],
        throughput_records=[
            {
                "env_id": "DiffCartPole-v1",
                "num_envs": 16,
                "horizon_h": 8,
                "forward_sps": 1000.0,
                "forward_rtf": 10.0,
                "forward_backward_sps": 800.0,
                "backward_overhead_x": 1.25,
                "peak_vram_mb": 10.0,
            }
        ],
    )
    table_blocks: list[list[str]] = []
    cur: list[str] = []
    for line in md.splitlines():
        if line.startswith("|"):
            cur.append(line)
        elif cur:
            table_blocks.append(cur)
            cur = []
    if cur:
        table_blocks.append(cur)
    assert len(table_blocks) >= 3
    for block in table_blocks:
        expected_pipes = block[0].count("|")
        for row in block[1:]:
            assert row.count("|") == expected_pipes


def test_runner_eval_fingerprint_resume_best_selection_and_efficiency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from embodichain.extensions.benchmarks.model_based_rl import runner as runner_mod
    from embodichain.extensions.benchmarks.model_based_rl.contracts import SuiteSpec

    calls: list[tuple[str, dict]] = []

    def _fake_subprocess(flag: str, spec_path: Path) -> None:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        calls.append((flag, spec))
        if flag == "--_train-worker":
            work_dir = Path(spec["work_dir"])
            run_dir = work_dir / "outputs" / "run_0"
            ckpt_dir = run_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            latest_ckpt = ckpt_dir / "latest.pt"
            best_ckpt = ckpt_dir / "best.pt"
            latest_ckpt.write_bytes(b"latest")
            best_ckpt.write_bytes(b"best")
            payload = {
                "run_dir": str(run_dir),
                "checkpoint_path": str(latest_ckpt),
                "best_checkpoint_path": str(best_ckpt),
                "resolved_yaml": str(work_dir / "resolved_agent.yaml"),
                "total_steps": 1000,
                "num_envs": 16,
                "horizon_h": 8,
                "graph_chunk_size": 8,
                "obs_normalization": True,
                "action_clipping": True,
                "wall_time_s": 5.0,
                "training_sps": 200.0,
                "peak_vram_mb": 64.0,
                "eval_history": [
                    {"step": 250, "wall_time_s": 1.0, "success_rate": 0.4},
                    {"step": 500, "wall_time_s": 2.0, "success_rate": 0.85},
                    {"step": 750, "wall_time_s": 3.0, "success_rate": 0.90},
                    {"step": 1000, "wall_time_s": 4.0, "success_rate": 0.95},
                ],
                "skipped_updates": 1,
                "nan_count": 0,
            }
            Path(spec["result_path"]).write_text(json.dumps(payload), encoding="utf-8")
        elif flag == "--_eval-worker":
            out = {
                "nominal": {
                    "eval/avg_reward": 12.0,
                    "eval/avg_length": 50.0,
                    "eval/success_rate": 0.92,
                },
                "specialist_metrics": {"angle": 0.05},
                "strict_success_rate": None,
                "ood_regimes": None,
                "ood_summary": None,
                "robustness": (
                    {"status": "completed", "mode": "mass_friction_20pct"}
                    if spec.get("eval_mass_friction")
                    else None
                ),
            }
            if spec.get("save_traces"):
                out["traces"] = [[{"success": 1.0, "angle": 0.05}]]
            Path(spec["result_path"]).write_text(json.dumps(out), encoding="utf-8")

    monkeypatch.setattr(runner_mod, "_run_subprocess", _fake_subprocess)

    suite = SuiteSpec(
        suite_id="unit_test_suite",
        tier="smoke",
        track="dynamics",
        tasks=("diff_cartpole",),
        methods=("shac",),
        seeds=(0,),
        eval_episodes=8,
        enable_robustness=False,
    )
    rep1 = runner_mod.run_benchmark_suite(
        suite, output_dir=tmp_path, eval_envs=8, resume=False, save_traces=False
    )
    assert len(calls) == 2  # 1 train + 1 eval
    assert rep1.runs[0]["efficiency"]["sample_auc"] is not None
    assert rep1.runs[0]["efficiency"]["wall_time_auc"] is not None
    assert rep1.runs[0]["efficiency"]["steps_to_threshold_sustained"] == 500
    assert rep1.runs[0]["stability"]["skipped_updates"] == 1
    assert rep1.runs[0]["checkpoint_tag"] == "latest"

    # Identical settings with resume=True hits cache cleanly (0 new calls).
    runner_mod.run_benchmark_suite(
        suite, output_dir=tmp_path, eval_envs=8, resume=True, save_traces=False
    )
    assert len(calls) == 2

    # Changing eval_envs or save_traces with resume=True reuses training but re-runs eval.
    rep2 = runner_mod.run_benchmark_suite(
        suite, output_dir=tmp_path, eval_envs=4, resume=True, save_traces=True
    )
    assert len(calls) == 3
    assert calls[-1][0] == "--_eval-worker"
    assert calls[-1][1]["eval_envs"] == 4
    assert calls[-1][1]["save_traces"] is True
    assert "traces" in rep2.runs[0]["eval"]

    # Enabling robustness with resume=True also invalidates eval cache without retraining.
    suite_rob = suite.replace(enable_robustness=True)
    rep3 = runner_mod.run_benchmark_suite(
        suite_rob, output_dir=tmp_path, eval_envs=4, resume=True, save_traces=False
    )
    assert len(calls) == 4
    assert calls[-1][0] == "--_eval-worker"
    assert calls[-1][1]["eval_mass_friction"] is True
    assert rep3.runs[0]["robustness"]["status"] == "completed"

    # eval_only=True with checkpoint_selection="best" re-evaluates best.pt without training.
    rep4 = runner_mod.run_benchmark_suite(
        suite,
        output_dir=tmp_path,
        eval_envs=8,
        checkpoint_selection="best",
        eval_only=True,
    )
    assert len(calls) == 5
    assert calls[-1][0] == "--_eval-worker"
    assert Path(calls[-1][1]["checkpoint_path"]).name == "best.pt"
    assert rep4.runs[0]["checkpoint_tag"] == "best"


def test_eval_only_exact_seed_matching_and_legacy_pre_shim_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from embodichain.extensions.benchmarks.model_based_rl import runner as runner_mod
    from embodichain.extensions.benchmarks.model_based_rl.contracts import SuiteSpec
    from embodichain.learning.rl.policy_evaluation.manifest import write_run_manifest

    # 1. Seed 1 must NEVER match seed_11_* when seed 1 is missing.
    seed11_dir = tmp_path / "runs" / "diff_cartpole" / "shac" / "seed_11_deadbeef"
    seed11_dir.mkdir(parents=True)
    (seed11_dir / "train_result.json").write_text(
        json.dumps({"seed": 11}), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError):
        runner_mod._locate_existing_train_result(
            tmp_path,
            "diff_cartpole",
            "shac",
            1,
            tmp_path / "runs" / "diff_cartpole" / "shac" / "seed_1_missing",
        )

    # 2. Pre-shim legacy layout (seed_0, manifest_dir, latest_checkpoint, best_checkpoint, sps, no resolved_yaml).
    legacy_root = tmp_path / "runs" / "diff_cartpole" / "shac" / "seed_0"
    manifest_dir = legacy_root / "outputs" / "exp_0"
    ckpt_dir = manifest_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    latest_ckpt = ckpt_dir / "latest.pt"
    best_ckpt = ckpt_dir / "best.pt"
    latest_ckpt.write_bytes(b"latest")
    best_ckpt.write_bytes(b"best")
    src_train = legacy_root / "src_train.yaml"
    src_gym = legacy_root / "src_gym.yaml"
    src_train.write_text("trainer:\n  gym_config: ../env.yaml\n", encoding="utf-8")
    src_gym.write_text("id: DiffCartPole-v1\n", encoding="utf-8")
    write_run_manifest(
        manifest_dir,
        train_config=src_train,
        latest_checkpoint=latest_ckpt,
        best_checkpoint=best_ckpt,
        gym_config=src_gym,
    )
    (legacy_root / "train_result.json").write_text(
        json.dumps(
            {
                "task": "diff_cartpole",
                "env_id": "DiffCartPole-v1",
                "algorithm": "shac",
                "seed": 0,
                "run_dir": str(legacy_root),
                "manifest_dir": str(manifest_dir),
                "latest_checkpoint": str(latest_ckpt),
                "best_checkpoint": str(best_ckpt),
                "total_steps": 4096,
                "wall_time_s": 8.0,
                "sps": 512.0,
                "peak_vram_mb": 128.0,
            }
        ),
        encoding="utf-8",
    )

    seen_eval_specs: list[dict] = []

    def _fake_eval(flag: str, spec_path: Path) -> None:
        assert flag == "--_eval-worker"
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        seen_eval_specs.append(spec)
        Path(spec["result_path"]).write_text(
            json.dumps(
                {
                    "nominal": {
                        "eval/avg_reward": 9.0,
                        "eval/avg_length": 40.0,
                        "eval/success_rate": 0.9,
                    },
                    "specialist_metrics": {"angle": 0.04},
                    "strict_success_rate": None,
                    "ood_regimes": None,
                    "ood_summary": None,
                    "robustness": None,
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(runner_mod, "_run_subprocess", _fake_eval)

    suite = SuiteSpec(
        suite_id="legacy_rescore",
        tier="smoke",
        track="dynamics",
        tasks=("diff_cartpole",),
        methods=("shac",),
        seeds=(0,),
        eval_episodes=8,
    )
    rep = runner_mod.run_benchmark_suite(
        suite,
        output_dir=tmp_path,
        eval_envs=8,
        checkpoint_selection="best",
        eval_only=True,
    )
    assert rep.runs[0]["status"] == "passed"
    assert rep.runs[0]["checkpoint_tag"] == "best"
    assert Path(rep.runs[0]["checkpoint_path"]).resolve() == best_ckpt.resolve()
    assert rep.runs[0]["training_sps"] == pytest.approx(512.0)
    assert seen_eval_specs[0]["gym_config_override"] is not None
    assert Path(seen_eval_specs[0]["gym_config_override"]).is_file()


@pytest.mark.parametrize(
    "stop,expected", [(None, [16, 32, 48]), (True, [16, 32]), (False, [16, 32, 48])]
)
def test_isolated_validation_and_optional_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: bool | None,
    expected: list[int],
) -> None:
    from embodichain.extensions.benchmarks.model_based_rl import runner
    from embodichain.extensions.benchmarks.model_based_rl.contracts import SuiteSpec

    suite = SuiteSpec(
        suite_id="curves",
        tier="smoke",
        track="dynamics",
        tasks=("diff_cartpole",),
        methods=("shac",),
        selection_protocol="val_threshold_stop" if stop is False else "fixed_budget",
        eval_episodes=10,
        val_seed=2731,
        eval_seed=777,
        success_threshold=0.8,
    )
    seeds = []

    def worker(flag: str, path: Path) -> None:
        spec = json.loads(path.read_text())
        dest = Path(spec["result_path"])
        if flag == "--_train-worker":
            assert spec["curve_every_updates"] == 2
            folder = dest.parent / "run" / "checkpoints"
            folder.mkdir(parents=True)
            validate = runner._CheckpointValidation(spec, Path(spec["agent_yaml"]), 0.0)
            for step in (16, 32, 48):
                checkpoint = folder / f"{step}.pt"
                checkpoint.touch()
                if validate(checkpoint, step):
                    break
            assert validate.best and validate.best.stem == "32"
            assert {p.stem for p in folder.iterdir()} == {"32", str(expected[-1])}
            data = dict(
                selection_protocol=spec["selection_protocol"],
                curve_every_updates=2,
                checkpoint_path=str(checkpoint),
                best_checkpoint_path=str(validate.best),
                eval_history=validate.history,
                total_steps=step,
            )
        else:
            assert flag == "--_eval-worker"
            seeds.append(spec["eval_seed"])
            checkpoint = Path(spec["checkpoint_path"])
            assert spec["eval_episodes"] == 10
            score = {16: 0.2, 32: 0.8, 48: 0.4}[int(checkpoint.stem)]
            if seeds[-1] == 777:
                assert int(checkpoint.stem) == expected[-1]
                score = 0.3
            data = {"nominal": {"eval/success_rate": score}}
        dest.write_text(json.dumps(data))

    monkeypatch.setattr(runner, "_run_subprocess", worker)
    report = runner.run_benchmark_suite(
        suite, output_dir=tmp_path, curve_every_updates=2, early_stop=stop
    )
    record = report.runs[0]
    assert record["status"] == "completed", record.get("error")
    assert record["primary_success_rate"] == 0.3
    assert [p["step"] for p in record["eval_history"]] == expected
    assert record["total_steps"] == expected[-1]
    assert seeds == [2731] * len(expected) + [777]
    assert record["efficiency"]["steps_to_threshold_first_hit"] == 32
    assert suite.selection_protocol == (
        "val_threshold_stop" if stop is False else "fixed_budget"
    )


def test_curve_options_validate_inputs_and_keep_validation_independent(
    tmp_path: Path,
) -> None:
    from embodichain.extensions.benchmarks.model_based_rl import run_benchmark_suite
    from embodichain.extensions.benchmarks.model_based_rl.cli import build_parser

    parser = build_parser()
    assert parser.parse_args(["run", "--curve-every-updates", "2"]).early_stop is None
    assert parser.parse_args(["run", "--early-stop"]).early_stop is True
    assert parser.parse_args(["run", "--no-early-stop"]).early_stop is False
    suite = load_suite("dynamics_smoke")
    with pytest.raises(ValueError, match="positive"):
        run_benchmark_suite(suite, output_dir=tmp_path, curve_every_updates=0)
    with pytest.raises(ValueError, match="separate"):
        run_benchmark_suite(
            suite.replace(val_seed=suite.eval_seed),
            output_dir=tmp_path,
            early_stop=True,
        )
