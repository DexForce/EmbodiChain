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
