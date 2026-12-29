# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Resource admission for the resident worker benchmark, without a simulator."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from scripts.benchmark.task_program import resident_worker_eval as benchmark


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
    monkeypatch.setattr(benchmark, "stage_workspace", lambda *a, **kw: None)
    monkeypatch.setattr(benchmark, "_prepare_worker_cache", lambda *a: None)
    monkeypatch.setattr(benchmark, "gpu_free_mib", lambda: None)

    class Bridge:
        def __init__(self, job, *, use_resident_worker, stats, **kwargs):
            self.stats = stats
            self.passes = iter(
                [True, True] if use_resident_worker else [True, True, False]
            )

        def __call__(self, args):
            if not args:
                self.stats["last_stock_passed"] = next(self.passes)
            return "exit=0 all_passed=True"

        def close(self):
            pass

    monkeypatch.setattr(benchmark, "SimBridge", Bridge)
    assert benchmark.main() == 0
    report = next((tmp_path / "outputs/benchmarks").glob("*.md")).read_text()
    for name in (
        "cost_time_ms",
        "cpu_delta_mb",
        "gpu_delta_mb",
        "peak_gpu_mb",
        "success_rate",
    ):
        assert name in report
    assert "N/A" in report
    ranking = report.split("## Leaderboard")[1].split("## Notes")[0]
    assert ranking.index("100.0%") < ranking.index("50.0%")
    assert "2/2" in ranking and "1/2" in ranking
