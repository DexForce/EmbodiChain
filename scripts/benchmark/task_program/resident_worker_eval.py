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

"""Benchmark P1-Phase2 resident simulation worker, segment checkpoints, and diagnosis CLI.

Compares cold per-call sandboxed subprocesses against the persistent sandboxed
GPU resident worker (hot YAML adapter rebind without repeating ``gym.make()``)
and in-memory ``(SceneState, TaskState)`` segment-checkpoint resume across
multi-segment Task Program deployments.

Run: python -m scripts.benchmark.task_program.resident_worker_eval
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import time
from typing import Any

import psutil

from embodichain.gen_sim.task_program_agent._codex import SKILL
from embodichain.gen_sim.task_program_agent._evaluator import (
    SimBridge,
    _prepare_worker_cache,
)
from embodichain.gen_sim.task_program_agent._isolate import (
    DEFAULT_ADMIT_GIB,
    DEFAULT_STOP_GIB,
    available,
    gpu_free_mib,
)
from embodichain.gen_sim.task_program_agent._workspace import stage_workspace

REPO_ROOT = Path(__file__).resolve().parents[3]
SKILL_DIR = REPO_ROOT / ".agents" / "skills" / SKILL
TASKS_DIR = (
    REPO_ROOT / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation"
)
MIN_GPU_FREE_MIB = 2048
DEFAULT_DEPLOYMENTS = (
    (
        "stack_blocks_two (2-seg)",
        TASKS_DIR / "tableware/stack_blocks_two/task.cobotmagic.yaml",
        1,
    ),
    (
        "blocks_ranking_rgb (4-seg)",
        TASKS_DIR / "tableware/blocks_ranking_rgb/task.cobotmagic.yaml",
        3,
    ),
)


def _write_markdown_report(
    benchmark_name: str,
    perf_rows: list[dict[str, Any]],
    metric_rows: list[dict[str, Any]],
    leaderboard_rows: list[dict[str, Any]],
    notes: list[str],
    raw_json: dict[str, Any],
) -> tuple[Path, Path]:
    output_dir = REPO_ROOT / "outputs/benchmarks"
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = output_dir / f"{benchmark_name}_{ts}.md"
    json_path = output_dir / f"{benchmark_name}_{ts}.json"

    lines: list[str] = [
        f"# {benchmark_name} Benchmark Report",
        "",
        f"Generated at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Time & Memory",
        "",
    ]
    section_titles = (None, "## Success & Other Metrics", "## Leaderboard")
    for title, rows in zip(
        section_titles, (perf_rows, metric_rows, leaderboard_rows), strict=True
    ):
        if title is not None:
            lines.extend(["", title, ""])
        if rows:
            headers = list(rows[0].keys())
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
            for row in rows:
                lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
        else:
            lines.append("_No data._")

    lines.extend(["", "## Notes", ""])
    for note in notes:
        lines.append(f"- {note}")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps(raw_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return md_path, json_path


def _benchmark_one_task(
    *,
    task_label: str,
    deployment: Path,
    resume_seg: int,
    work_root: Path,
    data_root: Path,
    repeats: int,
) -> dict[str, Any]:
    task_root = work_root / deployment.parent.name
    if task_root.exists():
        shutil.rmtree(task_root)
    task_root.mkdir(parents=True, exist_ok=True)
    lock_path = work_root / "bench.lock"
    mib = 1024**2

    # 1. Stage cold workspace and warm its cache once so steady-state compares apples-to-apples.
    cold_out = task_root / "cold"
    cold_job = stage_workspace(
        deployment,
        cold_out,
        repo_root=REPO_ROOT,
        skill_dir=SKILL_DIR,
        dev_seed=0,
        dev_verify_seeds=(101, 202),
        confirm_seeds=(910001, 910002),
    )
    cold_cache = cold_out / "sim_cache"
    cold_stats: dict[str, Any] = {}
    cold_bridge = SimBridge(
        cold_job,
        repo_root=REPO_ROOT,
        data_root=data_root,
        cache_dir=cold_cache,
        dev_seed=0,
        dev_verify_seeds=(101, 202),
        eval_workers=2,
        use_resident_worker=False,
        lock_paths=(lock_path,),
        admit_gib=DEFAULT_ADMIT_GIB,
        stop_gib=DEFAULT_STOP_GIB,
        min_gpu_free_mib=MIN_GPU_FREE_MIB,
        stats=cold_stats,
    )
    # Warmup call (populates assembled URDF / DexSim cache)
    t_warm = time.perf_counter()
    warm_out = cold_bridge([])
    cold_warmup_s = round(time.perf_counter() - t_warm, 3)

    cold_stock_times: list[float] = []
    cold_stock_ok = True
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = cold_bridge([])
        cold_stock_times.append(time.perf_counter() - t0)
        cold_stock_ok = cold_stock_ok and ("exit=0" in out)

    t0 = time.perf_counter()
    cold_diag_out = cold_bridge(["--diagnose"])
    cold_diag_s = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    cold_gate_out = cold_bridge(["--verify-dev-seeds"])
    cold_gate_s = round(time.perf_counter() - t0, 3)
    cold_min_ram = (
        round(cold_stats["minimum_kib"] / mib, 3)
        if "minimum_kib" in cold_stats
        else None
    )

    # 2. Stage resident workspace hydrated from the same warm cache.
    res_out = task_root / "resident"
    res_job = stage_workspace(
        deployment,
        res_out,
        repo_root=REPO_ROOT,
        skill_dir=SKILL_DIR,
        dev_seed=0,
        dev_verify_seeds=(101, 202),
        confirm_seeds=(910001, 910002),
    )
    res_cache = res_out / "sim_cache"
    _prepare_worker_cache(cold_cache, res_cache)
    res_stats: dict[str, Any] = {}
    ram_before = available() / mib
    vram_before = gpu_free_mib()
    res_bridge = SimBridge(
        res_job,
        repo_root=REPO_ROOT,
        data_root=data_root,
        cache_dir=res_cache,
        dev_seed=0,
        dev_verify_seeds=(101, 202),
        eval_workers=2,
        use_resident_worker=True,
        lock_paths=(lock_path,),
        admit_gib=DEFAULT_ADMIT_GIB,
        stop_gib=DEFAULT_STOP_GIB,
        min_gpu_free_mib=MIN_GPU_FREE_MIB,
        stats=res_stats,
    )
    try:
        # First call boots the resident worker + diagnoses + populates segment checkpoints.
        t0 = time.perf_counter()
        res_first_diag_out = res_bridge(["--diagnose"])
        res_boot_plus_diag_s = round(time.perf_counter() - t0, 3)

        # Steady-state warm diagnose
        t0 = time.perf_counter()
        res_warm_diag_out = res_bridge(["--diagnose"])
        res_warm_diag_s = round(time.perf_counter() - t0, 3)

        # Steady-state warm full stock run
        res_stock_times: list[float] = []
        res_stock_ok = True
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = res_bridge([])
            res_stock_times.append(time.perf_counter() - t0)
            res_stock_ok = res_stock_ok and ("exit=0" in out)

        # Steady-state warm segment-checkpoint resume on the final segment
        res_resume_times: list[float] = []
        res_resume_ok = True
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = res_bridge(["--resume-from-segment", str(resume_seg)])
            res_resume_times.append(time.perf_counter() - t0)
            res_resume_ok = res_resume_ok and ("exit=0" in out)

        # Steady-state warm 3-seed dev_gate
        t0 = time.perf_counter()
        res_gate_out = res_bridge(["--verify-dev-seeds"])
        res_gate_s = round(time.perf_counter() - t0, 3)

        ram_during = available() / mib
        vram_during = gpu_free_mib()
    finally:
        res_bridge.close()

    ram_after_close = available() / mib
    vram_after_close = gpu_free_mib()
    res_min_ram = (
        round(res_stats["minimum_kib"] / mib, 3) if "minimum_kib" in res_stats else None
    )

    cold_med = statistics.median(cold_stock_times)
    res_stock_med = statistics.median(res_stock_times)
    res_resume_med = statistics.median(res_resume_times)

    return {
        "task_label": task_label,
        "deployment": str(deployment.relative_to(REPO_ROOT)),
        "resume_seg": resume_seg,
        "repeats": repeats,
        "cold_warmup_s": cold_warmup_s,
        "cold_stock_median_s": round(cold_med, 3),
        "cold_stock_times_s": [round(x, 3) for x in cold_stock_times],
        "cold_diag_s": cold_diag_s,
        "cold_gate_3seeds_s": cold_gate_s,
        "cold_stock_ok": cold_stock_ok and ("exit=0" in warm_out),
        "cold_diag_ok": "exit=0" in cold_diag_out,
        "cold_gate_ok": "all_passed=True" in cold_gate_out,
        "cold_min_ram_gib": cold_min_ram,
        "res_boot_wall_s": res_stats.get("resident_boot_wall_s"),
        "res_boot_plus_diag_s": res_boot_plus_diag_s,
        "res_warm_diag_s": res_warm_diag_s,
        "res_stock_median_s": round(res_stock_med, 3),
        "res_stock_times_s": [round(x, 3) for x in res_stock_times],
        "res_resume_median_s": round(res_resume_med, 3),
        "res_resume_times_s": [round(x, 3) for x in res_resume_times],
        "res_gate_3seeds_s": res_gate_s,
        "res_first_diag_ok": "exit=0" in res_first_diag_out,
        "res_warm_diag_ok": "exit=0" in res_warm_diag_out,
        "res_stock_ok": res_stock_ok,
        "res_resume_ok": res_resume_ok,
        "res_gate_ok": "all_passed=True" in res_gate_out,
        "res_boots": res_stats.get("resident_boots"),
        "res_calls": res_stats.get("resident_calls"),
        "res_fallbacks": res_stats.get("resident_fallbacks", 0),
        "res_min_ram_gib": res_min_ram,
        "ram_before_gib": round(ram_before, 3),
        "ram_during_gib": round(ram_during, 3),
        "ram_after_close_gib": round(ram_after_close, 3),
        "vram_before_mib": vram_before,
        "vram_during_mib": vram_during,
        "vram_after_close_mib": vram_after_close,
        "speedup_resident_stock_x": round(cold_med / max(1e-6, res_stock_med), 2),
        "speedup_resident_diag_x": round(cold_diag_s / max(1e-6, res_warm_diag_s), 2),
        "speedup_segment_resume_x": round(cold_med / max(1e-6, res_resume_med), 2),
        "reduction_segment_resume_pct": round(
            100.0 * (1.0 - res_resume_med / max(1e-6, cold_med)), 1
        ),
        "speedup_dev_gate_x": round(cold_gate_s / max(1e-6, res_gate_s), 2),
    }


def _unavailable_reason(data_root: Path) -> str | None:
    """Check launch prerequisites before replacing a task's work directory."""
    if not data_root.is_dir():
        return f"missing data root: {data_root}"
    for _, deployment, _ in DEFAULT_DEPLOYMENTS:
        if not deployment.is_file():
            return f"missing deployment: {deployment}"
    if shutil.which("bwrap") is None:
        return "bubblewrap (bwrap) is not installed"
    try:
        probe = subprocess.run(
            [
                "bwrap",
                "--unshare-user",
                "--unshare-net",
                "--ro-bind",
                "/",
                "/",
                "--",
                "/bin/true",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"bwrap probe failed: {exc}"
    if probe.returncode:
        return f"bwrap namespaces unavailable: {probe.stderr.strip()}"
    if available() <= DEFAULT_ADMIT_GIB * 1024**2:
        return f"requires more than {DEFAULT_ADMIT_GIB:g} GiB of available RAM"
    free_mib = gpu_free_mib()
    if free_mib is not None and free_mib < MIN_GPU_FREE_MIB:
        return f"requires at least {MIN_GPU_FREE_MIB} MiB of free VRAM"
    return None


def main() -> int:
    """Compare cold and resident execution for the default deployments.

    Returns:
        Zero after writing the report or skipping unavailable prerequisites.
    """
    parser = argparse.ArgumentParser(
        description="Benchmark P1-Phase2 resident worker, segment checkpoint resume, and diagnosis CLI."
    )
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--work-root",
        default=str(REPO_ROOT / "outputs/benchmarks/resident_worker_work"),
    )
    parser.add_argument(
        "--data-root", default=str(Path.home() / ".cache/embodichain_data")
    )
    args = parser.parse_args()

    work_root = Path(args.work_root).resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    reason = _unavailable_reason(data_root)
    if reason:
        print(f"[benchmark] Skipped -- {reason}", flush=True)
        return 0

    results: list[dict[str, Any]] = []
    perf_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    leaderboard_rows: list[dict[str, Any]] = []

    for label, deployment, resume_seg in DEFAULT_DEPLOYMENTS:
        print(f"[benchmark] Running {label} ...", flush=True)
        res = _benchmark_one_task(
            task_label=label,
            deployment=deployment,
            resume_seg=resume_seg,
            work_root=work_root,
            data_root=data_root,
            repeats=args.repeats,
        )
        results.append(res)
        print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)

        perf_rows.extend(
            [
                {
                    "Task": label,
                    "Mode": "Cold Subprocess (stock)",
                    "Cost Time (ms)": round(res["cold_stock_median_s"] * 1000.0, 1),
                    "Speedup vs Cold": "1.00x",
                    "Min Host RAM (GiB)": res["cold_min_ram_gib"],
                    "VRAM Free (MiB)": res["vram_before_mib"],
                },
                {
                    "Task": label,
                    "Mode": "Resident Warm (stock)",
                    "Cost Time (ms)": round(res["res_stock_median_s"] * 1000.0, 1),
                    "Speedup vs Cold": f"{res['speedup_resident_stock_x']:.2f}x",
                    "Min Host RAM (GiB)": res["res_min_ram_gib"],
                    "VRAM Free (MiB)": res["vram_during_mib"],
                },
                {
                    "Task": label,
                    "Mode": "Resident Warm (--diagnose)",
                    "Cost Time (ms)": round(res["res_warm_diag_s"] * 1000.0, 1),
                    "Speedup vs Cold": f"{res['speedup_resident_diag_x']:.2f}x",
                    "Min Host RAM (GiB)": res["res_min_ram_gib"],
                    "VRAM Free (MiB)": res["vram_during_mib"],
                },
                {
                    "Task": label,
                    "Mode": f"Resident Resume (seg {resume_seg})",
                    "Cost Time (ms)": round(res["res_resume_median_s"] * 1000.0, 1),
                    "Speedup vs Cold": f"{res['speedup_segment_resume_x']:.2f}x (-{res['reduction_segment_resume_pct']:.1f}%)",
                    "Min Host RAM (GiB)": res["res_min_ram_gib"],
                    "VRAM Free (MiB)": res["vram_during_mib"],
                },
                {
                    "Task": label,
                    "Mode": "Cold Dev Gate (3 seeds, w=2)",
                    "Cost Time (ms)": round(res["cold_gate_3seeds_s"] * 1000.0, 1),
                    "Speedup vs Cold": "1.00x (gate)",
                    "Min Host RAM (GiB)": res["cold_min_ram_gib"],
                    "VRAM Free (MiB)": res["vram_before_mib"],
                },
                {
                    "Task": label,
                    "Mode": "Resident Dev Gate (3 seeds)",
                    "Cost Time (ms)": round(res["res_gate_3seeds_s"] * 1000.0, 1),
                    "Speedup vs Cold": f"{res['speedup_dev_gate_x']:.2f}x (gate)",
                    "Min Host RAM (GiB)": res["res_min_ram_gib"],
                    "VRAM Free (MiB)": res["vram_during_mib"],
                },
            ]
        )
        metric_rows.append(
            {
                "Task": label,
                "Cold Stock OK": res["cold_stock_ok"],
                "Res Stock OK": res["res_stock_ok"],
                "Res Diag OK": res["res_warm_diag_ok"],
                "Res Resume OK": res["res_resume_ok"],
                "Res Gate 3/3 OK": res["res_gate_ok"],
                "Resident Boots": res["res_boots"],
                "Resident Calls": res["res_calls"],
                "Fallbacks": res["res_fallbacks"],
                "RAM After Close (GiB)": res["ram_after_close_gib"],
            }
        )
        leaderboard_rows.append(
            {
                "Task": label,
                "Cold Stock (s)": res["cold_stock_median_s"],
                "Resident Stock (s)": res["res_stock_median_s"],
                "Resident Resume (s)": res["res_resume_median_s"],
                "Stock Speedup": f"{res['speedup_resident_stock_x']:.2f}x",
                "Resume Speedup": f"{res['speedup_segment_resume_x']:.2f}x (-{res['reduction_segment_resume_pct']:.1f}%)",
                "3-Seed Gate Speedup": f"{res['speedup_dev_gate_x']:.2f}x",
            }
        )

    notes = [
        f"Host: {platform.node()} ({platform.platform()}), CPU count={psutil.cpu_count(logical=True)}, total RAM={psutil.virtual_memory().total / (1024**3):.1f} GiB.",
        f"Repeats per steady-state mode: {args.repeats}; resident worker boot time amortized once per session.",
        "Resident worker isolates JSON-RPC over a duplicated stdout FD so DexSim C++ logs never corrupt RPC framing.",
        "Segment-checkpoint resume is strictly diagnostic-only (is_full_stock_qualification=False); full segment-0 runs and independent cold bwrap evaluation remain mandatory.",
    ]
    md_path, json_path = _write_markdown_report(
        "resident_worker_eval",
        perf_rows,
        metric_rows,
        leaderboard_rows,
        notes,
        {"results": results, "notes": notes},
    )
    print(f"Saved Markdown report: {md_path}")
    print(f"Saved JSON report: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
