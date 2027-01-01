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

"""Unit tests for the standard differentiable RL benchmark & OOD evaluator."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.benchmark.rl.differentiable_rl import (
    BENCHMARK_TASKS,
    aggregate_records,
    build_physics_corner_grid,
    format_markdown_report,
    resolve_agent_config,
    summarize_ood_regimes,
)


def test_resolve_agent_config_maps_shac_eager(tmp_path: Path) -> None:
    agents = tmp_path / "agents"
    agents.mkdir()
    shac_yaml = agents / "shac.yaml"
    shac_yaml.write_text("trainer:\n  use_cuda_graph: true\n", encoding="utf-8")
    ppo_yaml = agents / "ppo.yaml"
    ppo_yaml.write_text("trainer:\n  iterations: 10\n", encoding="utf-8")

    path, overrides = resolve_agent_config(tmp_path, "shac_eager")
    assert path == shac_yaml
    assert overrides["use_cuda_graph"] is False
    assert overrides["__strip_cg_bptt_options__"] is True

    path_ppo, overrides_ppo = resolve_agent_config(tmp_path, "ppo")
    assert path_ppo == ppo_yaml
    assert overrides_ppo == {}

    with pytest.raises(FileNotFoundError):
        resolve_agent_config(tmp_path, "nonexistent")


def test_physics_corner_grid_and_ood_summary() -> None:
    grid = build_physics_corner_grid(
        nominal={"box_mass": 0.8, "box_friction": 0.05},
        bounds={"box_mass": (0.5, 1.2), "box_friction": (0.02, 0.12)},
    )
    assert len(grid) == 5
    assert grid[0]["regime"] == "nominal"
    assert grid[0]["is_corner"] is False
    assert grid[0]["params"] == {"box_mass": 0.8, "box_friction": 0.05}
    corner_params = [entry["params"] for entry in grid[1:]]
    assert corner_params == [
        {"box_mass": 0.5, "box_friction": 0.02},
        {"box_mass": 0.5, "box_friction": 0.12},
        {"box_mass": 1.2, "box_friction": 0.02},
        {"box_mass": 1.2, "box_friction": 0.12},
    ]

    regimes = [
        {**grid[0], "metrics": {"eval/avg_reward": 100.0, "eval/success_rate": 1.0}},
        {**grid[1], "metrics": {"eval/avg_reward": 92.0, "eval/success_rate": 0.9}},
        {**grid[2], "metrics": {"eval/avg_reward": 88.0, "eval/success_rate": 0.8}},
        {**grid[3], "metrics": {"eval/avg_reward": 70.0, "eval/success_rate": 0.5}},
        {**grid[4], "metrics": {"eval/avg_reward": 82.0, "eval/success_rate": 0.75}},
    ]
    summary = summarize_ood_regimes(regimes)
    assert summary["nominal_return"] == pytest.approx(100.0)
    assert summary["mean_corner_return"] == pytest.approx(83.0)
    assert summary["worst_corner_return"] == pytest.approx(70.0)
    assert summary["worst_corner_success_rate"] == pytest.approx(0.5)
    assert summary["worst_corner_regime"] == "box_mass=1.2,box_friction=0.02"
    assert summary["corner_drop_return"] == pytest.approx(30.0)


def test_aggregate_and_markdown_report_rendering() -> None:
    assert {
        "force_slide",
        "diff_quadruped",
        "diff_peg_insert",
        "diff_inhand_cube",
        "diff_bimanual_flip",
        "diff_cartpole",
        "diff_openarm_drawer",
    } <= set(BENCHMARK_TASKS)

    ood_regimes = [
        {
            "regime": "nominal",
            "is_corner": False,
            "metrics": {"eval/avg_reward": 105.0, "eval/success_rate": 0.95},
        },
        {
            "regime": "box_mass=1.2,box_friction=0.12",
            "is_corner": True,
            "metrics": {"eval/avg_reward": 95.0, "eval/success_rate": 0.85},
        },
    ]
    ood_summary = summarize_ood_regimes(ood_regimes)
    records = [
        {
            "task": "force_slide",
            "env_id": "ForceSlide-v1",
            "algorithm": "shac",
            "seed": 0,
            "total_steps": 249856,
            "wall_time_s": 10.0,
            "sps": 24985.6,
            "peak_vram_mb": 512.0,
            "eval": {
                "nominal": {"eval/avg_reward": 105.0, "eval/success_rate": 0.95},
                "ood_regimes": ood_regimes,
                "ood_summary": ood_summary,
            },
        },
        {
            "task": "force_slide",
            "env_id": "ForceSlide-v1",
            "algorithm": "shac_eager",
            "seed": 0,
            "total_steps": 249856,
            "wall_time_s": 25.0,
            "sps": 9994.24,
            "peak_vram_mb": 480.0,
            "eval": {
                "nominal": {"eval/avg_reward": 104.0, "eval/success_rate": 0.94},
                "ood_regimes": None,
                "ood_summary": None,
            },
        },
    ]

    aggregated = aggregate_records(records)
    assert len(aggregated) == 2
    assert aggregated[0]["cg_speedup_sps"] == pytest.approx(2.5)

    report = format_markdown_report(
        {
            "timestamp_utc": "2026-12-20T00:00:00Z",
            "gpu_name": "TestGPU",
            "python_version": "3.12",
            "torch_version": "2.6",
            "cuda_version": "12.4",
            "embodichain_version": "0.1.0",
            "dexsim_version": "0.7.0",
            "eval_episodes": 32,
            "eval_seed": 777,
            "checkpoint_selection": "latest",
        },
        aggregated,
    )
    assert "Table 1 — Training Throughput & Nominal Evaluation" in report
    assert "Table 2 — Physics-Corner OOD Robustness" in report
    assert "2.50x" in report
    assert "box_mass=1.2,box_friction=0.12" in report


def test_aggregate_multi_seed_worst_corner_matches_cross_seed_mean() -> None:
    """When seeds fail at different corners, worst_corner_* selects the worst cross-seed corner."""
    regimes_seed0 = [
        {
            "regime": "nominal",
            "is_corner": False,
            "metrics": {"eval/avg_reward": 100.0, "eval/success_rate": 1.0},
        },
        {
            "regime": "corner_a",
            "is_corner": True,
            "metrics": {"eval/avg_reward": 50.0, "eval/success_rate": 0.5},
        },
        {
            "regime": "corner_b",
            "is_corner": True,
            "metrics": {"eval/avg_reward": 90.0, "eval/success_rate": 0.9},
        },
    ]
    regimes_seed1 = [
        {
            "regime": "nominal",
            "is_corner": False,
            "metrics": {"eval/avg_reward": 100.0, "eval/success_rate": 1.0},
        },
        {
            "regime": "corner_a",
            "is_corner": True,
            "metrics": {"eval/avg_reward": 90.0, "eval/success_rate": 0.9},
        },
        {
            "regime": "corner_b",
            "is_corner": True,
            "metrics": {"eval/avg_reward": 40.0, "eval/success_rate": 0.3},
        },
    ]
    records = [
        {
            "task": "force_slide",
            "env_id": "ForceSlide-v1",
            "algorithm": "shac",
            "seed": 0,
            "total_steps": 1000,
            "wall_time_s": 1.0,
            "sps": 1000.0,
            "peak_vram_mb": 100.0,
            "eval": {
                "nominal": {"eval/avg_reward": 100.0, "eval/success_rate": 1.0},
                "ood_regimes": regimes_seed0,
                "ood_summary": summarize_ood_regimes(regimes_seed0),
            },
        },
        {
            "task": "force_slide",
            "env_id": "ForceSlide-v1",
            "algorithm": "shac",
            "seed": 1,
            "total_steps": 1000,
            "wall_time_s": 1.0,
            "sps": 1000.0,
            "peak_vram_mb": 100.0,
            "eval": {
                "nominal": {"eval/avg_reward": 100.0, "eval/success_rate": 1.0},
                "ood_regimes": regimes_seed1,
                "ood_summary": summarize_ood_regimes(regimes_seed1),
            },
        },
    ]

    agg = aggregate_records(records)
    ood = agg[0]["ood"]
    # corner_a cross-seed mean = 70.0; corner_b cross-seed mean = 65.0.
    assert ood["worst_corner_regime"] == "corner_b"
    assert ood["worst_corner_return_mean"] == pytest.approx(65.0)
    assert ood["worst_corner_success_mean"] == pytest.approx(0.6)
    assert ood["per_seed_worst_corner_regimes"] == ["corner_a", "corner_b"]


def test_motion_snapshot_waits_for_completed_update(tmp_path, monkeypatch):
    """Crossing a time limit on a collection-only cycle must not export stale weights."""
    from contextlib import ExitStack
    from types import SimpleNamespace

    from scripts.benchmark.learning import motion_tracking as benchmark

    exports = []
    recorded = []
    session = SimpleNamespace(
        log=SimpleNamespace(run_start=10.0),
        save_policy=exports.append,
        output=tmp_path,
    )
    owner = benchmark.TrackingSession
    monkeypatch.setattr(
        owner, "record_step", lambda _, row, **kw: recorded.append(row["update"])
    )
    snapshot = benchmark._TimedPolicy(2.0)
    clock = 11.9
    monkeypatch.setattr(benchmark, "time", SimpleNamespace(perf_counter=lambda: clock))
    with ExitStack() as stack:
        snapshot.attach(stack)
        for clock, update in ((11.9, 1), (12.1, 1), (12.4, 2), (13.0, 3)):
            owner.record_step(
                session,
                dict(
                    update=update,
                    physical_steps=8,
                    imagined_steps=12 * update,
                    wm_updates=4 * update,
                ),
                final=False,
            )
    assert recorded == [1, 1, 2, 3]
    assert exports == [tmp_path / "timed.pt"]
    assert snapshot.result["update"] == 2
    assert snapshot.result["elapsed_s"] == pytest.approx(2.4)
    assert snapshot.result["wm_updates"] == 8


def test_legacy_cli_preserves_flags_force_slide_grad_advdr_and_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from embodichain.extensions.benchmarks.model_based_rl.contracts import (
        BenchmarkReport,
    )
    import scripts.benchmark.rl.differentiable_rl as legacy_mod

    captured: list[dict] = []

    def _fake_run(suite, **kwargs):
        captured.append({"suite": suite, "kwargs": kwargs})
        return BenchmarkReport(
            schema_version="1.0",
            suite_id=suite.suite_id,
            track=suite.track,
            selection_protocol=suite.selection_protocol,
            created_at="2026-12-30T00:00:00+00:00",
            metadata={},
            runs=[{"task_id": suite.tasks[0], "method_id": "shac", "status": "passed"}],
            aggregates=[],
        )

    monkeypatch.setattr(legacy_mod, "run_benchmark_suite", _fake_run)

    # 1. Omitting --algorithms preserves per-task algorithms including grad_advdr on force_slide.
    rc = legacy_mod.main(
        [
            "--tasks",
            "force_slide",
            "diff_cartpole",
            "--output",
            str(tmp_path),
            "--eval-only",
            "--checkpoint-selection",
            "best",
        ]
    )
    assert rc == 0
    call = captured[-1]
    assert call["kwargs"]["eval_only"] is True
    assert call["kwargs"]["checkpoint_selection"] == "best"
    per_task = call["kwargs"]["task_methods_override"]
    assert "grad_advdr" in per_task["force_slide"]
    assert "shac_eager" in per_task["force_slide"]
    assert "grad_advdr" not in per_task["diff_cartpole"]

    # 2. Custom --task-dir synthesizes a validated TaskSpec with shac_eager.
    custom_dir = tmp_path / "custom_task"
    (custom_dir / "agents").mkdir(parents=True)
    (custom_dir / "env.yaml").write_text(
        "id: CustomDiff-v1\nenv:\n  differentiation:\n    mode: dynamics\n",
        encoding="utf-8",
    )
    (custom_dir / "agents" / "shac.yaml").write_text(
        "trainer:\n  gym_config: ../env.yaml\n", encoding="utf-8"
    )
    (custom_dir / "agents" / "ppo.yaml").write_text(
        "trainer:\n  gym_config: ../env.yaml\n", encoding="utf-8"
    )
    rc2 = legacy_mod.main(
        ["--task-dir", str(custom_dir), "--output", str(tmp_path / "out2")]
    )
    assert rc2 == 0
    call2 = captured[-1]
    assert "custom_task" in call2["kwargs"]["extra_tasks"]
    assert call2["kwargs"]["task_methods_override"]["custom_task"] == (
        "ppo",
        "shac",
        "shac_eager",
    )

    # 3. Any crashed run causes a nonzero exit status.
    def _fake_crashed_run(suite, **kwargs):
        return BenchmarkReport(
            schema_version="1.0",
            suite_id=suite.suite_id,
            track=suite.track,
            selection_protocol=suite.selection_protocol,
            created_at="2026-12-30T00:00:00+00:00",
            metadata={},
            runs=[
                {
                    "task_id": "diff_cartpole",
                    "method_id": "shac",
                    "seed": 0,
                    "status": "crashed",
                    "error": "boom",
                }
            ],
            aggregates=[],
        )

    monkeypatch.setattr(legacy_mod, "run_benchmark_suite", _fake_crashed_run)
    assert (
        legacy_mod.main(["--tasks", "diff_cartpole", "--output", str(tmp_path / "o3")])
        == 1
    )
