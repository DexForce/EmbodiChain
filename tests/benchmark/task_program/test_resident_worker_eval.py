# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Resource admission for the resident worker benchmark, without a simulator."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import pytest

from scripts.benchmark.task_program import resident_worker_eval as benchmark
from scripts.benchmark.task_program import multi_seed_eval


def _bundle(root: Path) -> Path:
    """Create the measurement inputs shared by both report writers."""
    (root / "frozen").mkdir(parents=True)
    (root / "editable").mkdir()
    (root / "task.yaml").write_text("env: {events: {move_box: {mode: reset}}}")
    (root / "frozen/embodiment.yaml").write_text("embodiment_id: demo_arm")
    (root / "editable/execution_policy.yaml").write_text(
        "policy_id: demo_policy\neffect_assurance: verified"
    )
    return root


@pytest.mark.parametrize("unavailable", ["bwrap", "namespaces", "RAM", "VRAM", None])
def test_benchmark_admission(
    unavailable: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["bench", "--work-root", str(tmp_path), "--data-root", str(tmp_path)],
    )
    monkeypatch.setattr(
        benchmark.shutil, "which", lambda name: None if unavailable == "bwrap" else name
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, int(unavailable == "namespaces"), stderr="Operation not permitted"
        ),
    )
    monkeypatch.setattr(
        benchmark, "available", lambda: (6 if unavailable == "RAM" else 12) * 1024**2
    )
    monkeypatch.setattr(
        benchmark, "gpu_free_mib", lambda: 1024 if unavailable == "VRAM" else 4096
    )

    def fail_task(**kwargs: object) -> None:
        raise RuntimeError("simulation failed")

    # Entering the task may clear an old work directory. Admission must precede it.
    monkeypatch.setattr(benchmark, "_benchmark_one_task", fail_task)
    if unavailable is None:
        with pytest.raises(RuntimeError, match="simulation failed"):
            benchmark.main()
    else:
        assert benchmark.main() == 0
        message = capsys.readouterr().out
        assert "Skipped" in message and unavailable in message


def test_report_ranks_only_measured_stock_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exclude warmup and diagnostic operations from the full-run denominator."""
    monkeypatch.setattr(benchmark, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        benchmark, "DEFAULT_DEPLOYMENTS", [("case", tmp_path / "example/task.yaml", 1)]
    )
    monkeypatch.setattr(sys, "argv", ["bench", "--repeats", "2"])
    monkeypatch.setattr(benchmark, "_unavailable_reason", lambda root: None)
    job = SimpleNamespace(work_dir=_bundle(tmp_path / "job"))
    monkeypatch.setattr(benchmark, "stage_workspace", lambda *a, **kw: job)
    monkeypatch.setattr(benchmark, "_prepare_worker_cache", lambda *a: None)
    monkeypatch.setattr(benchmark, "gpu_free_mib", lambda: None)
    diagnoses = {False: [], True: []}

    class Bridge:
        def __init__(self, job, *, use_resident_worker, stats, **kwargs):
            self.stats = stats
            self.resident = use_resident_worker
            self.passes = iter(
                [True, True] if use_resident_worker else [True, True, False]
            )

        def __call__(self, args):
            if args[:1] == ["--diagnose"]:
                seed = int(args[-1]) if "--seed" in args else 0
                if seed not in diagnoses[self.resident]:
                    diagnoses[self.resident].append(seed)
                    if self.resident:
                        self.stats["resident_boots"] = 1
                        self.stats["resident_calls"] = len(diagnoses[True])
            if not args:
                self.stats["last_stock_passed"] = next(self.passes)
                self.stats["last_stock_completed"] = True
            return "exit=0 all_passed=True"

        def close(self):
            pass

    monkeypatch.setattr(benchmark, "SimBridge", Bridge)
    assert benchmark.main() == 0
    # The measured diagnosis must run, on the same seed as cold, after boot.
    assert len(diagnoses[True]) == 2
    assert diagnoses[True][-1] == diagnoses[False][-1] == 0
    report = next((tmp_path / "outputs/benchmarks").glob("*.md")).read_text()
    for name in (
        "cost_time_ms",
        "cpu_delta_mb",
        "gpu_delta_mb",
        "peak_gpu_mb",
        "success_rate",
        "demo_arm",
        "demo_policy",
        "completed_episodes",
    ):
        assert name in report
    assert "N/A" in report
    ranking = report.split("## Leaderboard")[1].split("## Notes")[0]
    assert ranking.index("100.0%") < ranking.index("50.0%")
    assert "2/2" in ranking and "1/2" in ranking


def test_multi_seed_report_includes_all_repeats_and_measured_completions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    _bundle(source / "eval_bundle")
    (source / "host_meta").mkdir()
    (source / "eval_cache/dexsim").mkdir(parents=True)
    monkeypatch.setattr(multi_seed_eval, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(multi_seed_eval.shutil, "which", lambda name: name)
    monkeypatch.setattr(multi_seed_eval, "gpu_free_mib", lambda: None)
    monkeypatch.setattr(multi_seed_eval, "_prepare_worker_cache", lambda *a: None)
    samples = iter([(True, True), (False, True), (False, False)])

    def evaluate(*args, **kwargs):
        passed, completed = next(samples)
        return dict(
            passed_count=int(passed),
            total_count=1,
            peak_active_workers=1,
            minimum_ram_gib=None,
            diversity=dict(distinct_initial_states=1, distinct_trajectories=1),
            results=[
                dict(
                    seed=42,
                    wall_s=1,
                    trajectory=dict(
                        completed=passed,
                        execution_completed=completed,
                        initial_state_sha256="a",
                    ),
                )
            ],
        )

    monkeypatch.setattr(multi_seed_eval, "evaluate_independent", evaluate)
    _, (row,), (rank,) = multi_seed_eval.benchmark_multi_seed_eval(
        source_run=source,
        seeds=(42,),
        worker_counts=(1,),
        include_cold=False,
        repeats=3,
        data_root=tmp_path,
        launch_stagger_s=0,
    )
    assert row["embodiment"] == "demo_arm" and row["execution_policy"] == "demo_policy"
    assert row["completed_episodes"] == 2 and row["attempts"] == 3
    assert row["success_rate"] == rank["overall_success_rate"] == "33.3%"
    assert row["seeds"] == "42"
    assert row["reset_events"] == "move_box"
    assert rank["min_host_ram_gib"] == "N/A"
