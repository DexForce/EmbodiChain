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

"""Benchmark serial versus bounded parallel multi-seed Task Program evaluation.

Measures wall-clock speedup, host memory floor, GPU free VRAM, and bit-for-bit
trajectory hash determinism of ``evaluate_independent(..., max_workers=W)`` on
a live staged deployment bundle under both warm-cache steady-state and cold-cache
first-call regimes.

Run: python -m scripts.benchmark.task_program.multi_seed_eval
"""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import platform
import shutil
import statistics
import time

import psutil
import yaml

from embodichain.gen_sim.task_program_agent._evaluator import (
    _omp_threads_for_workers,
    _prepare_worker_cache,
    evaluate_independent,
)
from embodichain.gen_sim.task_program_agent._isolate import (
    DEFAULT_ADMIT_GIB,
    DEFAULT_STOP_GIB,
    available,
    gpu_free_mib,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE_RUN = (
    REPO_ROOT
    / "outputs/codex_eval/modern_f06027b8b_verify_20261223/stack_blocks_two_run"
)
DEFAULT_SEEDS = (0, 1043571207, 975072591)


def _deployment_context(bundle: Path, seeds: tuple[int, ...]) -> dict[str, str]:
    """Identify the actual staged inputs rather than inferring them from task names."""
    robot = yaml.safe_load((bundle / "frozen/embodiment.yaml").read_bytes())
    policy = yaml.safe_load((bundle / "editable/execution_policy.yaml").read_bytes())
    selector = yaml.safe_load((bundle / "task.yaml").read_bytes())
    env = selector.get("env")
    if env is None and "environment" in selector:
        env = yaml.safe_load((bundle / "frozen/env.yaml").read_bytes()).get("env")
    events = (env or {}).get("events") or {}
    reset = [
        name
        for name, term in events.items()
        if isinstance(term, dict) and term.get("mode") == "reset"
    ]
    return {
        "embodiment": robot["embodiment_id"],
        "execution_policy": policy["policy_id"],
        "effect_assurance": policy.get("effect_assurance", "N/A"),
        "seeds": ", ".join(map(str, seeds)),
        "reset_events": ", ".join(reset) or "none declared",
    }


def _copy_eval_inputs(source_run: Path, trial_dir: Path) -> None:
    """Copy read-only ``eval_bundle`` and ``host_meta`` into a fresh benchmark trial dir."""
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_run / "eval_bundle", trial_dir / "eval_bundle")
    shutil.copytree(source_run / "host_meta", trial_dir / "host_meta")


def _run_one_mode(
    *,
    source_run: Path,
    work_root: Path,
    label: str,
    seeds: tuple[int, ...],
    max_workers: int,
    warm_cache_src: Path | None,
    data_root: Path,
    launch_stagger_s: float,
) -> tuple[dict[str, object], dict[str, str]]:
    """Run one ``evaluate_independent`` trial and collect timing, memory, and hashes."""
    trial_dir = work_root / label
    _copy_eval_inputs(source_run, trial_dir)
    cache_dir = trial_dir / "eval_cache"
    if warm_cache_src is not None and warm_cache_src.is_dir():
        _prepare_worker_cache(warm_cache_src, cache_dir)
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)

    process = psutil.Process()
    mib = 1024**2
    rss_before = process.memory_info().rss
    ram_before_gib = available() / mib
    vram_before = gpu_free_mib()

    t0 = time.perf_counter()
    report = evaluate_independent(
        trial_dir,
        repo_root=REPO_ROOT,
        data_root=data_root,
        cache_dir=cache_dir,
        seeds=seeds,
        lock_paths=(work_root / "bench.lock",),
        admit_gib=DEFAULT_ADMIT_GIB,
        stop_gib=DEFAULT_STOP_GIB,
        max_workers=max_workers,
        launch_stagger_s=launch_stagger_s,
    )
    elapsed_s = time.perf_counter() - t0

    rss_after = process.memory_info().rss
    vram_after = gpu_free_mib()
    min_ram_gib = report.get("minimum_ram_gib")
    host_ram_drop_mb = (
        round((ram_before_gib - float(min_ram_gib)) * 1024.0, 1)
        if min_ram_gib is not None
        else None
    )

    init_hashes = {
        str(row["seed"]): str(row["trajectory"].get("initial_state_sha256", ""))
        for row in report["results"]
    }
    row_data: dict[str, object] = {
        "label": label,
        "workers": max_workers,
        "omp_threads": _omp_threads_for_workers(max_workers),
        "cache_state": "warm" if warm_cache_src is not None else "cold",
        "elapsed_s": elapsed_s,
        "cost_time_ms": round(elapsed_s * 1000.0, 1),
        "per_seed_wall_s": [row["wall_s"] for row in report["results"]],
        "peak_active_workers": report["peak_active_workers"],
        "passed_count": report["passed_count"],
        "completed_episodes": sum(
            row["trajectory"].get("execution_completed") is True
            for row in report["results"]
        ),
        "total_count": report["total_count"],
        "success_rate": round(
            100.0 * report["passed_count"] / max(1, report["total_count"]), 1
        ),
        "distinct_initial_states": report["diversity"]["distinct_initial_states"],
        "distinct_trajectories": report["diversity"]["distinct_trajectories"],
        "eval_replayed_all_passed": all(
            row["trajectory"].get("evaluation_replayed_passed") is True
            for row in report["results"]
        ),
        "cpu_delta_mb": round((rss_after - rss_before) / mib, 1),
        "min_host_ram_gib": min_ram_gib,
        "host_ram_drop_mb": host_ram_drop_mb,
        "gpu_free_before_mib": vram_before,
        "gpu_free_after_mib": vram_after,
    }
    return row_data, init_hashes


def write_markdown_report(
    benchmark_name: str,
    perf_rows: list[dict[str, object]],
    metric_rows: list[dict[str, object]],
    leaderboard_rows: list[dict[str, object]],
    notes: list[str] | None = None,
) -> Path:
    """Write benchmark results into a single markdown report file with three tables.

    Args:
        benchmark_name: Name used for the heading and output filename.
        perf_rows: Timing and memory measurements by implementation.
        metric_rows: Episode outcomes and execution context by implementation.
        leaderboard_rows: Strategies ranked by measured success rate.
        notes: Optional measurement details and limitations.

    Returns:
        Path to the generated Markdown report.
    """
    output_dir = REPO_ROOT / "outputs/benchmarks"
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = output_dir / f"{benchmark_name}_{ts}.md"

    lines: list[str] = [
        f"# {benchmark_name} Benchmark Report",
        "",
        f"Generated at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Time & Memory",
        "",
    ]
    for section_rows in (perf_rows, metric_rows, leaderboard_rows):
        if section_rows:
            headers = list(section_rows[0].keys())
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
            for row in section_rows:
                lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
        else:
            lines.append("No rows were produced.")
        if section_rows is perf_rows:
            lines.extend(["", "## Success & Other Metrics", ""])
        elif section_rows is metric_rows:
            lines.extend(["", "## Leaderboard", ""])

    if notes:
        lines.extend(["", "## Notes", ""])
        lines.extend([f"- {note}" for note in notes])

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def benchmark_multi_seed_eval(
    *,
    source_run: Path,
    seeds: tuple[int, ...],
    worker_counts: tuple[int, ...],
    include_cold: bool,
    repeats: int,
    data_root: Path,
    launch_stagger_s: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Compare serial and parallel ``evaluate_independent`` across worker counts.

    Args:
        source_run: Staged trial with an evaluation bundle and host metadata.
        seeds: Episode seeds in evaluation order.
        worker_counts: Concurrency settings to benchmark.
        include_cold: Measure cold caches in addition to warm caches.
        repeats: Measured batches per cache regime and worker count.
        data_root: Local simulation asset root.
        launch_stagger_s: Delay in seconds between worker launches.

    Returns:
        Timing, outcome and ranked strategy rows, or empty lists if skipped.
    """
    print("\n=== Multi-Seed Independent Evaluation Benchmark ===")
    if shutil.which("bwrap") is None or not (source_run / "eval_bundle").is_dir():
        print(f"  Skipped -- requires bwrap and staged eval_bundle at {source_run}")
        return [], [], []

    if not seeds or repeats < 1 or not worker_counts:
        raise ValueError("Expected seeds, worker counts and positive repeats")
    context = _deployment_context(source_run / "eval_bundle", seeds)
    work_root = REPO_ROOT / "outputs/benchmarks/_multi_seed_eval_work"
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True, exist_ok=True)

    # Warm reference cache from source_run/eval_cache (or warm via one serial pass).
    warm_cache = source_run / "eval_cache"
    if not (warm_cache / "dexsim").is_dir():
        print("  Warming shared cache via single-seed warmup pass...")
        _run_one_mode(
            source_run=source_run,
            work_root=work_root,
            label="warmup",
            seeds=(seeds[0],),
            max_workers=1,
            warm_cache_src=None,
            data_root=data_root,
            launch_stagger_s=launch_stagger_s,
        )
        warm_cache = work_root / "warmup" / "eval_cache"

    perf_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    baseline_hashes: dict[str, str] | None = None
    regimes: list[tuple[str, Path | None]] = [("warm", warm_cache)]
    if include_cold:
        regimes.append(("cold", None))

    for regime_name, cache_src in regimes:
        serial_median_s: float | None = None
        for workers in worker_counts:
            samples: list[dict[str, object]] = []
            exact_matches = True
            for rep_idx in range(repeats):
                label = f"{regime_name}_w{workers}_r{rep_idx}"
                row, hashes = _run_one_mode(
                    source_run=source_run,
                    work_root=work_root,
                    label=label,
                    seeds=seeds,
                    max_workers=workers,
                    warm_cache_src=cache_src,
                    data_root=data_root,
                    launch_stagger_s=launch_stagger_s,
                )
                if (
                    baseline_hashes is None
                    and row["passed_count"] == row["total_count"]
                ):
                    baseline_hashes = hashes
                elif baseline_hashes is None or hashes != baseline_hashes:
                    exact_matches = False
                samples.append(row)

            med_s = statistics.median(float(s["elapsed_s"]) for s in samples)
            if workers == 1:
                serial_median_s = med_s
            speedup = (
                round(serial_median_s / med_s, 2)
                if serial_median_s and med_s > 0
                else 1.0
            )
            min_ram = min(
                (
                    round(float(s["min_host_ram_gib"]), 3)
                    for s in samples
                    if s["min_host_ram_gib"] is not None
                ),
                default="N/A",
            )
            max_drop = max(
                (
                    round(float(s["host_ram_drop_mb"]), 1)
                    for s in samples
                    if s["host_ram_drop_mb"] is not None
                ),
                default="N/A",
            )
            rep0 = samples[0]
            passed = sum(int(s["passed_count"]) for s in samples)
            attempts = sum(int(s["total_count"]) for s in samples)
            completed = sum(int(s["completed_episodes"]) for s in samples)
            peak_workers = max(int(s["peak_active_workers"]) for s in samples)
            impl_name = f"{regime_name}_workers_{workers}"
            print(
                f"=== {impl_name} time: {med_s * 1000:.1f} ms ({med_s:.2f}s, "
                f"speedup={speedup:.2f}x, peak_workers={peak_workers}) ==="
            )
            print(
                f"   pass={passed}/{attempts} completed={completed} "
                f"init_state_hash_exact={exact_matches} min_host_ram={min_ram} GiB "
                f"(drop={max_drop} MB)"
            )
            perf_rows.append(
                {
                    "sample_size": f"{len(seeds)}_seeds_{regime_name}",
                    "impl": impl_name,
                    "cost_time_ms": round(med_s * 1000.0, 1),
                    "speedup_vs_serial": f"{speedup:.2f}x",
                    "cpu_delta_mb": round(
                        statistics.median(float(s["cpu_delta_mb"]) for s in samples), 1
                    ),
                    "host_ram_drop_mb": max_drop,
                    "min_host_ram_gib": min_ram,
                    "gpu_delta_mb": "N/A",
                    "peak_gpu_mb": "N/A",
                }
            )
            metric_rows.append(
                {
                    "sample_size": f"{len(seeds)}_seeds_{regime_name}",
                    "impl": impl_name,
                    **context,
                    "attempts": attempts,
                    "completed_episodes": completed,
                    "passed_count": passed,
                    "success_rate": f"{passed / attempts:.1%}",
                    "init_state_hash_exact": exact_matches,
                    "distinct_initial_states": rep0["distinct_initial_states"],
                    "distinct_trajectories": rep0["distinct_trajectories"],
                    "peak_active_workers": peak_workers,
                    "omp_threads": rep0["omp_threads"],
                    "eval_replayed_all_passed": all(
                        s["eval_replayed_all_passed"] for s in samples
                    ),
                }
            )

    # Clean up heavy scratch work dirs after collecting metrics.
    shutil.rmtree(work_root, ignore_errors=True)

    # Leaderboard ranked by success_rate descending, then median wall latency ascending.
    ranked = sorted(
        zip(perf_rows, metric_rows),
        key=lambda pair: (
            -float(str(pair[1]["success_rate"]).rstrip("%")),
            float(pair[0]["cost_time_ms"]),
        ),
    )
    leaderboard_rows = [
        {
            "rank": idx,
            "algorithm": str(m_row["impl"]),
            "overall_success_rate": m_row["success_rate"],
            "cost_time_ms": p_row["cost_time_ms"],
            "speedup_vs_serial": p_row["speedup_vs_serial"],
            "min_host_ram_gib": p_row["min_host_ram_gib"],
            "init_state_hash_exact": m_row["init_state_hash_exact"],
        }
        for idx, (p_row, m_row) in enumerate(ranked, start=1)
    ]
    return perf_rows, metric_rows, leaderboard_rows


def run_all_benchmarks() -> None:
    """Run all multi-seed evaluation benchmarks and write the Markdown report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE_RUN)
    parser.add_argument("--workers", default="1,2,3")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--include-cold", action="store_true")
    parser.add_argument("--launch-stagger", type=float, default=1.5)
    parser.add_argument(
        "--data-root", type=Path, default=Path.home() / ".cache/embodichain_data"
    )
    args = parser.parse_args()
    worker_counts = tuple(int(x) for x in args.workers.split(",") if x.strip())

    print("=" * 60)
    print("Task Program Agent Multi-Seed Parallel Evaluation Benchmarks")
    print("=" * 60)
    print(
        f"Host: {platform.platform()} | CPUs: {os.cpu_count()} | "
        f"MemAvailable: {available() / 1024**2:.2f} GiB | "
        f"GPU free: {gpu_free_mib()} MiB"
    )
    perf_rows, metric_rows, leaderboard_rows = benchmark_multi_seed_eval(
        source_run=args.source_run.resolve(),
        seeds=DEFAULT_SEEDS,
        worker_counts=worker_counts,
        include_cold=args.include_cold,
        repeats=args.repeats,
        data_root=args.data_root.expanduser().resolve(),
        launch_stagger_s=args.launch_stagger,
    )
    report_path = write_markdown_report(
        benchmark_name="multi_seed_eval",
        perf_rows=perf_rows,
        metric_rows=metric_rows,
        leaderboard_rows=leaderboard_rows,
        notes=[
            f"Source deployment bundle: {args.source_run}",
            "Completion counts finished executions, including final-gate rejections with pre-gate evidence. Only accepted episodes pass. Both counts cover all measured repeats.",
            "Seed IDs do not guarantee distinct layouts; diversity counts describe the first repeat.",
            f"Host: {os.cpu_count()} logical CPUs, repeats={args.repeats}, launch_stagger_s={args.launch_stagger}.",
            "cpu_delta_mb is parent-process retained RSS delta. Host RAM readings describe available headroom, not process peak usage. GPU allocation statistics inside child processes are unavailable.",
            "Warm trials share pre-compiled DexSim/CUDA/Warp/URDF caches via O(1) hardlink hydration; cold trials measure first-call compile+eval.",
        ],
    )
    print(f"Markdown report saved: {report_path}")
    print("=" * 60)
    print("Benchmarks complete.")
    print("=" * 60)


if __name__ == "__main__":
    run_all_benchmarks()
