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
"""Export locomotion benchmark outputs to ``model_based_rl`` contracts JSON.

Maps completed (and pending/failed) locomotion benchmark runs into the
canonical :class:`BenchmarkReport` schema (``SCHEMA_VERSION = "1.0"``) with
orthogonal ``method_family`` vs ``runtime_backend`` metadata, unified sample
standard deviations (``ddof=1``), and explicit explosion detection.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
from typing import Any

from embodichain.extensions.benchmarks.model_based_rl.contracts import (
    SCHEMA_VERSION,
    BenchmarkReport,
    EfficiencySummary,
    MethodFamily,
    RunProvenance,
    RunRecord,
    RunStatus,
    RuntimeBackend,
    StabilitySummary,
)

from ..config import load_suite_config
from ..envs.robots import get_task_spec
from ..experiments import plan
from .scoring import normalized_auc, summarize_learning_curve

__all__ = [
    "EXPLOSION_RETURN_ABS_LIMIT",
    "EXPLOSION_VEL_ERR_LIMIT",
    "classify_method",
    "export_study_to_contracts",
    "is_exploded_run",
    "sample_stats",
    "main",
]

EXPLOSION_RETURN_ABS_LIMIT: float = 1.0e5
EXPLOSION_VEL_ERR_LIMIT: float = 100.0

_METHOD_LABELS: dict[str, str] = {
    "ppo": "PPO (Model-Free)",
    "cg_shac": "CG-SHAC (Muon FO)",
    "shac": "SHAC Eager (FO)",
    "shac_bng": "SHAC-BNG (PR #1492+#1493)",
    "hybrid_apg": "HybridAPG (PR #1493 FO+PPO)",
    "apg": "APG (Critic-Free FO)",
    "ahac": "AHAC (Adaptive FO)",
    "supermimic": "SuperMimic (Surrogate)",
    "cg_nablapo": "CG-NablaPO* (Legacy External)",
}


def classify_method(
    method: str,
    *,
    graph_chunk_steps: int | None = None,
    use_cuda_graph: bool | None = None,
) -> tuple[MethodFamily, RuntimeBackend]:
    """Map a locomotion method to orthogonal ``(method_family, runtime_backend)``."""
    family_map: dict[str, MethodFamily] = {
        "ppo": "model_free",
        "isaac_lab": "model_free",
        "cg_shac": "analytic",
        "shac": "analytic",
        "shac_bng": "analytic",
        "apg": "analytic",
        "ahac": "analytic",
        "cg_nablapo": "analytic",
        "hybrid_apg": "hybrid",
        "supermimic": "surrogate",
    }
    family = family_map.get(method, "analytic")
    if method in ("ppo", "shac", "ahac", "supermimic", "isaac_lab"):
        backend: RuntimeBackend = "eager"
    elif use_cuda_graph is False:
        backend = "eager"
    elif graph_chunk_steps is not None and int(graph_chunk_steps) > 0:
        backend = "split_graph"
    else:
        backend = "cuda_graph"
    return family, backend


def is_exploded_run(
    *,
    status: str,
    avg_return: float | None,
    vel_xy_err: float | None,
) -> bool:
    """Detect numerical/physics blow-up so raw outliers cannot silently skew tables."""
    if status != "completed":
        return True
    if avg_return is not None and (
        not math.isfinite(avg_return) or abs(avg_return) > EXPLOSION_RETURN_ABS_LIMIT
    ):
        return True
    if vel_xy_err is not None and (
        not math.isfinite(vel_xy_err) or abs(vel_xy_err) > EXPLOSION_VEL_ERR_LIMIT
    ):
        return True
    return False


def sample_stats(values: list[float]) -> dict[str, float | int | None]:
    """Compute unified sample mean, sample SD (ddof=1), and median."""
    clean = [float(v) for v in values if v is not None and math.isfinite(v)]
    n = len(clean)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "median": None,
            "min": None,
            "max": None,
        }
    return {
        "n": n,
        "mean": statistics.fmean(clean),
        "std": statistics.stdev(clean) if n >= 2 else 0.0,
        "median": statistics.median(clean),
        "min": min(clean),
        "max": max(clean),
    }


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _status_map(
    raw_status: str | None, success: float | None, threshold: float
) -> RunStatus:
    if raw_status is None:
        return "not_run"
    if raw_status == "completed":
        if success is not None and success >= threshold:
            return "passed"
        return "completed"
    if raw_status in ("oom", "failed", "crashed", "error"):
        return "crashed"
    return "skipped"


def _load_single_run(
    *,
    trial: plan.Trial,
    root: Path,
    threshold: float = 0.80,
) -> tuple[RunRecord, dict[str, Any]]:
    spec = get_task_spec(trial.task)
    folder = trial.folder(root)
    summary = _read_json(folder / "summary.json")
    effective = _read_json(folder / "effective.json")
    curve = _read_jsonl(folder / "curve.jsonl")

    eff_args = (effective or {}).get("args", {})
    method = str(eff_args.get("method") or (summary or {}).get("method") or trial.arm)
    chunk_steps = eff_args.get("graph_chunk_steps")
    family, backend = classify_method(method, graph_chunk_steps=chunk_steps)

    resolved_seeds = (effective or {}).get("resolved_seeds", {})
    provenance = RunProvenance(
        git_sha=(effective or {}).get("embodichain_git"),
        dexsim_version=(effective or {}).get("dexsim_version"),
        torch_version=(effective or {}).get("torch_version"),
        gpu_name=(effective or {}).get("device"),
        num_envs=eff_args.get("num_envs"),
        horizon_h=(
            eff_args.get("horizon") if method != "ppo" else eff_args.get("ppo_horizon")
        ),
        graph_chunk_size=chunk_steps,
        runtime_backend=backend,
        deterministic=eff_args.get("deterministic"),
        model_seed=resolved_seeds.get("model_seed", trial.seed),
        rollout_seed=resolved_seeds.get("rollout_seed", trial.seed),
        eval_seed=int(eff_args.get("eval_seed", 9999)),
        val_seed=int(eff_args.get("eval_seed", 9999)),
        obs_normalization=True,
        action_clipping=True,
        selection_protocol="fixed_budget",
    )

    if summary is None:
        rec = RunRecord(
            task_id=trial.task,
            env_id=spec.isaac_env_id,
            family="locomotion",
            track="dynamics",
            method_id=trial.arm,
            method_family=family,
            runtime_backend=backend,
            seed=trial.seed,
            status="not_run",
            provenance=provenance,
            error="Run output not found (pending execution or missing asset).",
        )
        return rec, {
            "task": trial.task,
            "arm": trial.arm,
            "seed": trial.seed,
            "status": "not_run",
            "exploded": False,
            "points": [],
        }

    raw_status = str(summary.get("status", "unknown"))
    final_eval = curve[-1] if curve else {}
    total_steps = int(summary.get("final_env_steps", final_eval.get("env_steps", 0)))
    budget = int(eff_args.get("total_steps") or spec.default_total_steps)
    wall_s = float(
        summary.get(
            "final_wall_sec", summary.get("wall_sec", final_eval.get("wall_sec", 0.0))
        )
    )
    train_wall_s = float(
        summary.get(
            "train_only_wall_sec",
            summary.get("train_wall_sec", final_eval.get("train_wall_sec", wall_s)),
        )
    )

    curve_summary = (
        summarize_learning_curve(curve, success_threshold=threshold) if curve else {}
    )
    primary_succ = final_eval.get("eval_success", summary.get("final_success"))
    strict_succ = final_eval.get(
        "eval_strict_success", summary.get("final_strict_success")
    )
    avg_ret = final_eval.get("eval_return", summary.get("final_return"))
    vel_xy_err = final_eval.get("eval_error_vel_xy")
    exploded = is_exploded_run(
        status=raw_status,
        avg_return=avg_ret,
        vel_xy_err=vel_xy_err,
    )

    specialist: dict[str, float] = {}
    for dst, src in (
        ("survival_rate", "eval_survival_rate"),
        ("vel_xy_err", "eval_error_vel_xy"),
        ("vel_yaw_err", "eval_error_vel_yaw"),
        ("foot_slip_mps", "eval_foot_slip_mps"),
        ("contact_slip_mps", "eval_contact_slip_mps"),
        ("isaac_raw_return", "eval_isaac_raw_return"),
        ("gait_valid_rate", "eval_gait_valid_rate"),
        ("gait_strict_success", "eval_gait_strict_success"),
        ("mean_tilt_deg", "eval_mean_tilt_deg"),
        ("mean_pelvis_ratio", "eval_mean_pelvis_ratio"),
    ):
        if src in final_eval and final_eval[src] is not None:
            val = float(final_eval[src])
            if math.isfinite(val):
                specialist[dst] = val
    if curve and all("eval_strict_success" in pt for pt in curve):
        specialist["strict_auc"] = float(
            normalized_auc(curve, metric="eval_strict_success")
        )
    if curve and all("eval_gait_strict_success" in pt for pt in curve):
        specialist["gait_strict_auc"] = float(
            normalized_auc(curve, metric="eval_gait_strict_success")
        )
    specialist["exploded"] = 1.0 if exploded else 0.0

    wall_auc = None
    if curve and train_wall_s > 0.0:
        wall_auc = float(
            normalized_auc(curve, metric="eval_success", axis="train_wall_sec")
        )
    first_hit_steps = next(
        (
            int(pt["env_steps"])
            for pt in curve
            if float(pt.get("eval_success", 0.0)) >= threshold
        ),
        None,
    )

    efficiency = EfficiencySummary(
        sample_auc=curve_summary.get("sample_efficiency_auc"),
        wall_time_auc=wall_auc,
        steps_to_threshold_first_hit=first_hit_steps,
        steps_to_threshold_sustained=curve_summary.get("steps_to_80pct_3x"),
        wall_time_to_threshold_s=curve_summary.get("wall_sec_to_80pct_3x"),
        threshold=threshold,
        sustain_evals=3,
    )
    stability = StabilitySummary(
        nan_count=int(summary.get("nan_count", 0)),
        oom_count=1 if raw_status == "oom" else 0,
        crash_count=1 if raw_status not in ("completed", "oom") else 0,
        skipped_updates=int(summary.get("skipped_updates", 0)),
        post_threshold_drops=int(curve_summary.get("post_threshold_drops_below_80", 0)),
    )
    train_sps = (total_steps / train_wall_s) if train_wall_s > 0.0 else None

    rec = RunRecord(
        task_id=trial.task,
        env_id=spec.isaac_env_id,
        family="locomotion",
        track="dynamics",
        method_id=trial.arm,
        method_family=family,
        runtime_backend=backend,
        seed=trial.seed,
        status=_status_map(raw_status, primary_succ, threshold),
        provenance=provenance,
        total_steps=total_steps,
        wall_time_s=wall_s,
        training_sps=train_sps,
        peak_vram_mb=summary.get("peak_vram_mb"),
        primary_success_rate=primary_succ,
        strict_success_rate=strict_succ,
        avg_return=avg_ret,
        avg_episode_length=final_eval.get("eval_mean_ep_len"),
        specialist_metrics=specialist,
        efficiency=efficiency,
        stability=stability,
        checkpoint_tag="latest",
        checkpoint_path=(
            str(folder / "latest.pt") if (folder / "latest.pt").is_file() else None
        ),
        error=summary.get("error"),
    )
    compact_curve = {
        "task": trial.task,
        "arm": trial.arm,
        "method_family": family,
        "runtime_backend": backend,
        "seed": trial.seed,
        "status": rec.status,
        "exploded": exploded,
        "points": [
            {
                "env_steps": int(pt["env_steps"]),
                "train_wall_sec": round(float(pt.get("train_wall_sec", 0.0)), 2),
                "eval_success": round(float(pt.get("eval_success", 0.0)), 5),
                "eval_strict_success": round(
                    float(pt.get("eval_strict_success", 0.0)), 5
                ),
                "eval_survival_rate": round(
                    float(pt.get("eval_survival_rate", 0.0)), 5
                ),
                **(
                    {
                        "eval_gait_valid_rate": round(
                            float(pt["eval_gait_valid_rate"]), 5
                        )
                    }
                    if pt.get("eval_gait_valid_rate") is not None
                    else {}
                ),
                **(
                    {
                        "eval_gait_strict_success": round(
                            float(pt["eval_gait_strict_success"]), 5
                        )
                    }
                    if pt.get("eval_gait_strict_success") is not None
                    else {}
                ),
                "eval_return": (
                    round(float(pt["eval_return"]), 4)
                    if pt.get("eval_return") is not None
                    and math.isfinite(float(pt["eval_return"]))
                    and abs(float(pt["eval_return"])) <= EXPLOSION_RETURN_ABS_LIMIT
                    else None
                ),
            }
            for pt in curve
        ],
    }
    return rec, compact_curve


def _build_aggregates(runs: list[RunRecord]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[RunRecord]] = defaultdict(list)
    for r in runs:
        grouped[(r.task_id, r.method_id)].append(r)

    aggregates: list[dict[str, Any]] = []
    for (task_id, method_id), rows in sorted(grouped.items()):
        completed = [r for r in rows if r.status in ("completed", "passed")]
        exploded = [
            r for r in completed if r.specialist_metrics.get("exploded", 0.0) >= 0.5
        ]
        non_exploded = [
            r for r in completed if r.specialist_metrics.get("exploded", 0.0) < 0.5
        ]

        def _collect(items: list[RunRecord], fn) -> list[float]:
            out = []
            for item in items:
                val = fn(item)
                if val is not None and math.isfinite(float(val)):
                    out.append(float(val))
            return out

        aggregates.append(
            {
                "task_id": task_id,
                "method_id": method_id,
                "method_label": _METHOD_LABELS.get(method_id, method_id),
                "method_family": rows[0].method_family,
                "runtime_backend": rows[0].runtime_backend,
                "n_planned": len(rows),
                "n_completed": len(completed),
                "n_exploded": len(exploded),
                "n_not_run": sum(1 for r in rows if r.status == "not_run"),
                "std_definition": "sample_ddof1",
                "sample_auc": sample_stats(
                    _collect(completed, lambda r: r.efficiency.sample_auc)
                ),
                "strict_auc": sample_stats(
                    _collect(
                        completed, lambda r: r.specialist_metrics.get("strict_auc")
                    )
                ),
                "final_success": sample_stats(
                    _collect(completed, lambda r: r.primary_success_rate)
                ),
                "final_strict_success": sample_stats(
                    _collect(completed, lambda r: r.strict_success_rate)
                ),
                "gait_strict_auc": sample_stats(
                    _collect(
                        completed,
                        lambda r: r.specialist_metrics.get("gait_strict_auc"),
                    )
                ),
                "final_gait_valid": sample_stats(
                    _collect(
                        completed,
                        lambda r: r.specialist_metrics.get("gait_valid_rate"),
                    )
                ),
                "final_gait_strict": sample_stats(
                    _collect(
                        completed,
                        lambda r: r.specialist_metrics.get("gait_strict_success"),
                    )
                ),
                "contact_slip_mps": sample_stats(
                    _collect(
                        non_exploded,
                        lambda r: r.specialist_metrics.get("contact_slip_mps"),
                    )
                ),
                "final_survival": sample_stats(
                    _collect(
                        completed, lambda r: r.specialist_metrics.get("survival_rate")
                    )
                ),
                "final_return_all": sample_stats(
                    _collect(completed, lambda r: r.avg_return)
                ),
                "final_return_clean": sample_stats(
                    _collect(non_exploded, lambda r: r.avg_return)
                ),
                "vel_xy_err_clean": sample_stats(
                    _collect(
                        non_exploded, lambda r: r.specialist_metrics.get("vel_xy_err")
                    )
                ),
                "training_sps": sample_stats(
                    _collect(completed, lambda r: r.training_sps)
                ),
                "peak_vram_mb": sample_stats(
                    _collect(completed, lambda r: r.peak_vram_mb)
                ),
            }
        )
    return aggregates


def export_study_to_contracts(
    *,
    study: str,
    root: Path,
    out_dir: Path,
    tasks: list[str] | None = None,
    arms: list[str] | None = None,
    seeds: list[int] | None = None,
) -> tuple[Path, Path]:
    """Export a locomotion study into ``results.json`` (contracts) and ``curves.json``."""
    row = plan.study_settings(study)
    suite_name = row.get("suite", "spec_v2_0")
    suite_cfg = load_suite_config(suite_name)
    if not (root / suite_name).is_dir() and root.name == suite_name:
        root = root.parent

    cells = plan.comparison(study, arms=arms)
    selected_trials: list[plan.Trial] = []
    for (t, s, _arm), trial in cells.items():
        if tasks and t not in tasks:
            continue
        if seeds and s not in seeds:
            continue
        selected_trials.append(trial)

    run_records: list[RunRecord] = []
    curve_records: list[dict[str, Any]] = []
    for trial in selected_trials:
        rec, curve = _load_single_run(trial=trial, root=root)
        run_records.append(rec)
        curve_records.append(curve)

    aggregates = _build_aggregates(run_records)
    batch1 = set(suite_cfg.get("tasks", {}).get("batch1_implicit_pd", ())) | {
        "g1_29dof_flat",
        "g1_29dof_rough",
    }
    batch2 = set(suite_cfg.get("tasks", {}).get("batch2_explicit_actuators", ()))
    task_batches = {
        t: (
            "batch1_implicit_pd"
            if t in batch1
            else ("batch2_explicit_actuators" if t in batch2 else "other")
        )
        for t in sorted({r.task_id for r in run_records})
    }

    report = BenchmarkReport(
        schema_version=SCHEMA_VERSION,
        suite_id=f"{suite_name}:{study}",
        track="dynamics",
        selection_protocol="fixed_budget",
        created_at=datetime.now(timezone.utc).isoformat(),
        metadata={
            "study": study,
            "suite": suite_name,
            "protocol": suite_cfg.get("protocol", {}),
            "std_definition": "sample (ddof=1)",
            "explosion_thresholds": {
                "abs_return": EXPLOSION_RETURN_ABS_LIMIT,
                "vel_xy_err": EXPLOSION_VEL_ERR_LIMIT,
            },
            "task_batches": task_batches,
            "method_labels": _METHOD_LABELS,
            "arms": list(dict.fromkeys(r.method_id for r in run_records)),
            "tasks": list(dict.fromkeys(r.task_id for r in run_records)),
            "seeds": sorted({r.seed for r in run_records}),
        },
        runs=[r.to_dict() for r in run_records],
        aggregates=aggregates,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    curves_path = out_dir / "curves.json"
    results_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    curves_path.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "suite_id": report.suite_id,
                "curves": curve_records,
            },
            separators=(",", ":"),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return results_path, curves_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", default="v2_native", nargs="?")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--arms", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args()
    res, crv = export_study_to_contracts(
        study=args.study,
        root=args.root,
        out_dir=args.out_dir,
        tasks=args.tasks,
        arms=args.arms,
        seeds=args.seeds,
    )
    print(f"Wrote contracts report: {res}\nWrote curves payload: {crv}")


if __name__ == "__main__":
    main()
