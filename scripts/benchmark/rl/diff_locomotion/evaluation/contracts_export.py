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
from .scoring import (
    fixed_budget_auc,
    normalized_auc,
    performance_profile,
    probability_of_improvement,
    stratified_bootstrap_iqm,
    summarize_learning_curve,
)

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

_TASK_ACTION_DIM: dict[str, int] = {
    "go2_flat_implicit": 12,
    "go2_rough_implicit": 12,
    "go2_flat": 12,
    "go2_rough": 12,
    "go1_flat_actnet": 12,
    "anymal_d_flat": 12,
    "spot_flat": 12,
    "cassie_flat": 10,
    "h1_flat": 19,
    "h1_rough": 19,
    "g1_29dof_flat": 29,
    "g1_29dof_rough": 29,
    "g1_37dof_flat": 37,
    "g1_37dof_rough": 37,
}


def _dof_group_key(action_dim: int | None) -> str:
    if action_dim is None:
        return "other"
    if action_dim <= 12:
        return "dof_10_12"
    if action_dim <= 19:
        return "dof_19_h1"
    return "dof_29_plus_g1"


_DOF_GROUP_LABELS: dict[str, str] = {
    "dof_10_12": "10–12 DoF (Quadruped / Cassie)",
    "dof_19_h1": "19 DoF (Unitree H1)",
    "dof_29_plus_g1": "29+ DoF (Unitree G1)",
}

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
        ("vel_xy_err_p90", "eval_error_vel_xy_p90"),
        ("vel_yaw_err", "eval_error_vel_yaw"),
        ("vel_yaw_err_p90", "eval_error_vel_yaw_p90"),
        ("foot_slip_mps", "eval_foot_slip_mps"),
        ("contact_slip_mps", "eval_contact_slip_mps"),
        ("mech_work_jpm", "eval_mech_work_jpm"),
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
    specialist["train_only_wall_sec"] = float(train_wall_s)
    if trial.task in _TASK_ACTION_DIM:
        specialist["action_dim"] = float(_TASK_ACTION_DIM[trial.task])
    if curve_summary.get("train_wall_sec_to_80pct_3x") is not None:
        specialist["train_wall_sec_to_80pct_3x"] = float(
            curve_summary["train_wall_sec_to_80pct_3x"]
        )
    if curve_summary.get("train_wall_sec_to_80pct_first") is not None:
        specialist["train_wall_sec_to_80pct_first"] = float(
            curve_summary["train_wall_sec_to_80pct_first"]
        )
    if curve_summary.get("steps_to_80pct_3x") is not None:
        specialist["steps_to_80pct_3x"] = float(curve_summary["steps_to_80pct_3x"])
    eff_strict = specialist.get("gait_strict_success", strict_succ)
    if (
        primary_succ is not None
        and eff_strict is not None
        and math.isfinite(float(primary_succ))
        and math.isfinite(float(eff_strict))
    ):
        specialist["hacking_gap"] = float(primary_succ) - float(eff_strict)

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
                "action_dim": _TASK_ACTION_DIM.get(task_id),
                "dof_group": _dof_group_key(_TASK_ACTION_DIM.get(task_id)),
                "hacking_gap": sample_stats(
                    _collect(
                        completed, lambda r: r.specialist_metrics.get("hacking_gap")
                    )
                ),
                "train_only_wall_sec": sample_stats(
                    _collect(
                        completed,
                        lambda r: r.specialist_metrics.get("train_only_wall_sec"),
                    )
                ),
                "train_wall_sec_to_80pct_3x": sample_stats(
                    _collect(
                        completed,
                        lambda r: r.specialist_metrics.get(
                            "train_wall_sec_to_80pct_3x"
                        ),
                    )
                ),
                "steps_to_80pct_3x": sample_stats(
                    _collect(
                        completed,
                        lambda r: r.specialist_metrics.get("steps_to_80pct_3x"),
                    )
                ),
                "fixed_wall_time_auc": sample_stats(
                    _collect(
                        completed,
                        lambda r: r.specialist_metrics.get("fixed_wall_time_auc"),
                    )
                ),
                "fixed_wall_time_gait_strict_auc": sample_stats(
                    _collect(
                        completed,
                        lambda r: r.specialist_metrics.get(
                            "fixed_wall_time_gait_strict_auc"
                        ),
                    )
                ),
                "vel_xy_err_p90_clean": sample_stats(
                    _collect(
                        non_exploded,
                        lambda r: r.specialist_metrics.get("vel_xy_err_p90"),
                    )
                ),
                "mech_work_jpm_clean": sample_stats(
                    _collect(
                        non_exploded,
                        lambda r: r.specialist_metrics.get("mech_work_jpm"),
                    )
                ),
                "isaac_raw_return_clean": sample_stats(
                    _collect(
                        non_exploded,
                        lambda r: r.specialist_metrics.get("isaac_raw_return"),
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

    # Add per-task Sample & Train-Only Wall-Time Speedup vs PPO (with hit-rate tracking).
    ppo_by_task = {a["task_id"]: a for a in aggregates if a["method_id"] == "ppo"}
    for a in aggregates:
        pb = ppo_by_task.get(a["task_id"])
        c_hits = int((a.get("train_wall_sec_to_80pct_3x") or {}).get("n") or 0)
        p_hits = (
            int((pb.get("train_wall_sec_to_80pct_3x") or {}).get("n") or 0) if pb else 0
        )
        p_total = int(pb.get("n_completed") or 0) if pb else 0
        a["threshold_80_hits"] = c_hits
        a["ppo_threshold_80_hits"] = p_hits if pb else None
        a["ppo_n_completed"] = p_total if pb else None
        a["speedup_is_lower_bound"] = bool(
            pb
            and a["method_id"] != "ppo"
            and p_total > 0
            and p_hits < p_total
            and c_hits > p_hits
        )
        p_steps = (pb.get("steps_to_80pct_3x") or {}).get("mean") if pb else None
        c_steps = (a.get("steps_to_80pct_3x") or {}).get("mean")
        a["sample_speedup_vs_ppo"] = (
            float(p_steps) / float(c_steps)
            if p_steps and c_steps and float(c_steps) > 0.0
            else None
        )
        p_wt = (pb.get("train_wall_sec_to_80pct_3x") or {}).get("mean") if pb else None
        c_wt = (a.get("train_wall_sec_to_80pct_3x") or {}).get("mean")
        a["train_wall_speedup_vs_ppo"] = (
            float(p_wt) / float(c_wt) if p_wt and c_wt and float(c_wt) > 0.0 else None
        )
    return aggregates


def _attach_fixed_wall_time_aucs(
    runs: list[RunRecord], curves: list[dict[str, Any]]
) -> dict[str, float]:
    """Compute per-task common train-only wall-time budget and fixed-horizon AUCs."""
    by_task_arm: dict[tuple[str, str], list[float]] = defaultdict(list)
    for rec in runs:
        if rec.status not in ("completed", "passed"):
            continue
        tw = rec.specialist_metrics.get("train_only_wall_sec")
        if tw is not None and float(tw) > 0.0:
            by_task_arm[(rec.task_id, rec.method_id)].append(float(tw))
    common_budget: dict[str, float] = {}
    tasks = sorted({t for (t, _) in by_task_arm})
    for t in tasks:
        arm_means = [
            statistics.fmean(vals)
            for (tk, _), vals in by_task_arm.items()
            if tk == t and vals
        ]
        if arm_means:
            common_budget[t] = float(min(arm_means))
    for rec, crv in zip(runs, curves):
        pts = crv.get("points") or []
        b = common_budget.get(rec.task_id)
        if rec.status not in ("completed", "passed") or not pts or not b:
            continue
        f_auc = fixed_budget_auc(
            pts, metric="eval_success", axis="train_wall_sec", budget=b
        )
        if f_auc is not None:
            rec.specialist_metrics["fixed_wall_time_auc"] = float(f_auc)
            rec.specialist_metrics["fixed_wall_time_budget_s"] = float(b)
        g_key = (
            "eval_gait_strict_success"
            if all("eval_gait_strict_success" in p for p in pts)
            else "eval_strict_success"
        )
        fg_auc = fixed_budget_auc(pts, metric=g_key, axis="train_wall_sec", budget=b)
        if fg_auc is not None:
            rec.specialist_metrics["fixed_wall_time_gait_strict_auc"] = float(fg_auc)
    return common_budget


def _build_rliable_summary(
    runs: list[RunRecord], *, baseline_arm: str = "ppo"
) -> dict[str, Any]:
    """Build rliable IQM, 95% CI, P(> baseline), profile, and DoF scaling."""
    completed = [r for r in runs if r.status in ("completed", "passed")]
    arms = list(dict.fromkeys(r.method_id for r in completed))
    metric_extractors = {
        "gait_strict": lambda r: (
            r.specialist_metrics.get("gait_strict_success")
            if r.specialist_metrics.get("gait_strict_success") is not None
            else (
                r.strict_success_rate
                if r.strict_success_rate is not None
                else r.primary_success_rate
            )
        ),
        "sample_auc": lambda r: r.efficiency.sample_auc,
        "fixed_wall_time_auc": lambda r: r.specialist_metrics.get(
            "fixed_wall_time_auc"
        ),
    }
    metrics_out: dict[str, dict[str, Any]] = {}
    for m_key, fn in metric_extractors.items():
        by_arm: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for r in completed:
            val = fn(r)
            if val is not None and math.isfinite(float(val)):
                by_arm[r.method_id][r.task_id].append(float(val))
        base_map = by_arm.get(baseline_arm, {})
        m_res: dict[str, Any] = {}
        for arm in arms:
            tmap = by_arm.get(arm, {})
            iqm = stratified_bootstrap_iqm(tmap, num_resamples=1000, seed=0)
            poi = (
                probability_of_improvement(tmap, base_map, num_resamples=1000, seed=0)
                if arm != baseline_arm and base_map
                else None
            )
            m_res[arm] = {
                "num_tasks": len(tmap),
                "iqm": iqm["iqm"],
                "iqm_ci_low": iqm["ci_low"],
                "iqm_ci_high": iqm["ci_high"],
                "mean": iqm["mean"],
                "prob_improvement_vs_ppo": poi,
                "performance_profile": performance_profile(tmap),
            }
        metrics_out[m_key] = m_res

    # Action-dimension (DoF) scaling breakdown
    dof_out: dict[str, dict[str, Any]] = {}
    for grp in ("dof_10_12", "dof_19_h1", "dof_29_plus_g1"):
        grp_runs = [
            r
            for r in completed
            if _dof_group_key(_TASK_ACTION_DIM.get(r.task_id)) == grp
        ]
        if not grp_runs:
            continue
        g_by_arm_gs: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        g_by_arm_auc: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        g_by_arm_hack: dict[str, list[float]] = defaultdict(list)
        for r in grp_runs:
            gs = metric_extractors["gait_strict"](r)
            if gs is not None and math.isfinite(float(gs)):
                g_by_arm_gs[r.method_id][r.task_id].append(float(gs))
            auc = r.efficiency.sample_auc
            if auc is not None and math.isfinite(float(auc)):
                g_by_arm_auc[r.method_id][r.task_id].append(float(auc))
            hg = r.specialist_metrics.get("hacking_gap")
            if hg is not None and math.isfinite(float(hg)):
                g_by_arm_hack[r.method_id].append(float(hg))
        base_gs = g_by_arm_gs.get(baseline_arm, {})
        base_auc = g_by_arm_auc.get(baseline_arm, {})
        grp_methods: dict[str, Any] = {}
        for arm in arms:
            t_gs = g_by_arm_gs.get(arm, {})
            t_auc = g_by_arm_auc.get(arm, {})
            if not t_gs and not t_auc:
                continue
            iqm_gs = stratified_bootstrap_iqm(t_gs, num_resamples=500, seed=0)
            iqm_auc = stratified_bootstrap_iqm(t_auc, num_resamples=500, seed=0)
            poi_gs = (
                probability_of_improvement(t_gs, base_gs, num_resamples=500, seed=0)
                if arm != baseline_arm and base_gs
                else None
            )
            poi_auc = (
                probability_of_improvement(t_auc, base_auc, num_resamples=500, seed=0)
                if arm != baseline_arm and base_auc
                else None
            )
            hgs = g_by_arm_hack.get(arm, ())
            grp_methods[arm] = {
                "num_tasks": len(t_gs or t_auc),
                "gait_strict_mean": iqm_gs["mean"],
                "gait_strict_iqm": iqm_gs["iqm"],
                "sample_auc_mean": iqm_auc["mean"],
                "sample_auc_iqm": iqm_auc["iqm"],
                "hacking_gap_mean": (statistics.fmean(hgs) if hgs else None),
                "prob_imp_gait_strict": poi_gs,
                "prob_imp_sample_auc": poi_auc,
            }
        dof_out[grp] = {
            "label": _DOF_GROUP_LABELS.get(grp, grp),
            "tasks": sorted({r.task_id for r in grp_runs}),
            "methods": grp_methods,
        }
    return {
        "baseline_arm": baseline_arm,
        "metrics": metrics_out,
        "by_dof_group": dof_out,
    }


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

    common_wall_budgets = _attach_fixed_wall_time_aucs(run_records, curve_records)
    aggregates = _build_aggregates(run_records)
    rliable_summary = _build_rliable_summary(run_records)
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
            "common_train_wall_budgets_s": common_wall_budgets,
            "rliable_summary": rliable_summary,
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
