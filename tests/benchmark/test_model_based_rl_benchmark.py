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
