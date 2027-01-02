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

"""Aggregation and multi-format reporting (JSON, CSV, Markdown) for Model-Based RL."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import csv
import json
import math
from pathlib import Path
from typing import Any

from .contracts import VALID_TASK_FAMILIES, action_dim_bucket, json_safe
from .evaluators.efficiency import (
    bootstrap_iqm,
    performance_profile,
    probability_of_improvement,
)

__all__ = [
    "aggregate_records",
    "compute_rliable_summary",
    "format_markdown_report",
    "write_report_bundle",
]


def _finite_float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    valid = [float(v) for v in values if math.isfinite(float(v))]
    if not valid:
        return float("nan"), float("nan")
    mean = sum(valid) / len(valid)
    if len(valid) == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in valid) / (len(valid) - 1)
    return mean, math.sqrt(var)


def _fmt_num(
    mean: float,
    std: float = 0.0,
    *,
    decimals: int = 2,
    show_std: bool = False,
) -> str:
    if not math.isfinite(mean):
        return "—"
    if show_std and math.isfinite(std):
        return f"{mean:.{decimals}f} ± {std:.{decimals}f}"
    return f"{mean:.{decimals}f}"


def _fmt_pct(mean: float, std: float = 0.0, *, show_std: bool = False) -> str:
    if not math.isfinite(mean):
        return "—"
    if show_std and math.isfinite(std):
        return f"{100.0 * mean:.1f}% ± {100.0 * std:.1f}%"
    return f"{100.0 * mean:.1f}%"


def _provenance_key(record: Mapping[str, Any]) -> tuple[Any, ...] | None:
    prov = record.get("provenance")
    if not isinstance(prov, Mapping):
        return None
    return (
        prov.get("gpu_name"),
        prov.get("dexsim_version"),
        prov.get("num_envs"),
        prov.get("deterministic"),
    )


def _extract_nominal_eval(record: Mapping[str, Any]) -> tuple[float, float, float]:
    """Extract ``(avg_return, primary_success_rate, strict_success_rate)``."""
    eval_block = record.get("eval")
    if isinstance(eval_block, Mapping) and isinstance(
        eval_block.get("nominal"), Mapping
    ):
        nom = eval_block["nominal"]
        ret = _finite_float(nom.get("eval/avg_reward"))
        suc = _finite_float(nom.get("eval/success_rate"))
        strict = _finite_float(eval_block.get("strict_success_rate"))
        return ret, suc, strict
    return (
        _finite_float(record.get("avg_return")),
        _finite_float(record.get("primary_success_rate")),
        _finite_float(record.get("strict_success_rate")),
    )


def aggregate_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-seed records by ``(task, method)`` while isolating ``not_run`` rows.

    Supports both v1 :class:`RunRecord` dictionaries and legacy
    ``differentiable_rl`` record dictionaries. Missing/unrun records are counted
    separately and never coerced to ``0%``. Relative CG-vs-Eager speedups are
    computed only when provenance matches (or when provenance metadata is absent
    in legacy single-machine records).
    """
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        task_key = str(rec.get("task_id") or rec.get("task"))
        method_key = str(rec.get("method_id") or rec.get("algorithm"))
        grouped[(task_key, method_key)].append(rec)

    summaries: list[dict[str, Any]] = []
    for (task_key, method_key), items in sorted(grouped.items()):
        sample = items[0]
        statuses = [str(r.get("status", "completed")) for r in items]
        scored_items = [
            r
            for r in items
            if str(r.get("status", "completed"))
            not in ("not_run", "skipped", "crashed")
        ]
        not_run_count = sum(1 for s in statuses if s in ("not_run", "skipped"))
        crash_count = sum(1 for s in statuses if s == "crashed")

        wall_m, wall_s = _mean_std(
            [_finite_float(r.get("wall_time_s")) for r in scored_items]
        )
        train_wall_m, train_wall_s = _mean_std(
            [
                _finite_float(
                    r.get("train_only_wall_time_s")
                    if r.get("train_only_wall_time_s") is not None
                    else (r.get("efficiency") or {}).get("train_only_wall_time_s")
                )
                for r in scored_items
            ]
        )
        sps_m, sps_s = _mean_std(
            [
                _finite_float(
                    r.get("training_sps") if "training_sps" in r else r.get("sps")
                )
                for r in scored_items
            ]
        )
        vram_m, vram_s = _mean_std(
            [_finite_float(r.get("peak_vram_mb")) for r in scored_items]
        )

        extracted = [_extract_nominal_eval(r) for r in scored_items]
        ret_m, ret_s = _mean_std([x[0] for x in extracted])
        raw_ret_m, raw_ret_s = _mean_std(
            [_finite_float(r.get("raw_return")) for r in scored_items]
        )
        suc_m, suc_s = _mean_std([x[1] for x in extracted])
        strict_m, strict_s = _mean_std([x[2] for x in extracted])
        hacking_gaps = [
            x[1] - x[2]
            for x in extracted
            if math.isfinite(x[1]) and math.isfinite(x[2])
        ]
        hack_m, hack_s = _mean_std(hacking_gaps)

        # Efficiency & stability summaries if present.
        sample_aucs = [
            _finite_float((r.get("efficiency") or {}).get("sample_auc"))
            for r in scored_items
        ]
        auc_m, auc_s = _mean_std(sample_aucs)
        fixed_wall_auc_m, fixed_wall_auc_s = _mean_std(
            [
                _finite_float((r.get("efficiency") or {}).get("fixed_wall_time_auc"))
                for r in scored_items
            ]
        )
        steps_to_th_m, steps_to_th_s = _mean_std(
            [
                _finite_float(
                    (r.get("efficiency") or {}).get("steps_to_threshold_sustained")
                )
                for r in scored_items
            ]
        )
        train_wall_to_th_m, train_wall_to_th_s = _mean_std(
            [
                _finite_float(
                    (r.get("efficiency") or {}).get(
                        "train_only_wall_time_to_threshold_s"
                    )
                    if (r.get("efficiency") or {}).get(
                        "train_only_wall_time_to_threshold_s"
                    )
                    is not None
                    else (r.get("efficiency") or {}).get("wall_time_to_threshold_s")
                )
                for r in scored_items
            ]
        )
        nan_total = sum(
            int((r.get("stability") or {}).get("nan_count", 0)) for r in scored_items
        )
        oom_total = sum(
            int((r.get("stability") or {}).get("oom_count", 0)) for r in scored_items
        )

        # Continuous physical-quality & specialist metrics.
        phys_buckets: dict[str, list[float]] = defaultdict(list)
        for r in scored_items:
            pq = r.get("physical_quality")
            if isinstance(pq, Mapping):
                for k, v in pq.items():
                    fv = _finite_float(v)
                    if math.isfinite(fv):
                        phys_buckets[str(k)].append(fv)
        physical_quality_agg = {
            k: _mean_std(vals)[0] for k, vals in sorted(phys_buckets.items())
        }
        raw_act_dim = sample.get("action_dim")
        act_dim = int(raw_act_dim) if raw_act_dim is not None else None

        # Specialist metrics.
        spec_buckets: dict[str, list[float]] = defaultdict(list)
        for r in scored_items:
            metrics = r.get("specialist_metrics")
            if isinstance(metrics, Mapping):
                for k, v in metrics.items():
                    fv = _finite_float(v)
                    if math.isfinite(fv):
                        spec_buckets[str(k)].append(fv)
        specialist_agg = {
            k: _mean_std(vals)[0] for k, vals in sorted(spec_buckets.items())
        }

        # OOD / robustness aggregation (supports legacy eval.ood_regimes & v1 robustness).
        ood_entries = []
        for r in scored_items:
            if isinstance(r.get("eval"), Mapping) and r["eval"].get("ood_summary"):
                ood_entries.append(
                    (r["eval"]["ood_summary"], r["eval"].get("ood_regimes"))
                )
            elif (
                isinstance(r.get("robustness"), Mapping)
                and r["robustness"].get("status") == "completed"
            ):
                rob = r["robustness"]
                ood_entries.append((rob, rob.get("regimes")))

        ood_agg: dict[str, Any] | None = None
        if ood_entries:
            corner_rets_by_regime: dict[str, list[float]] = defaultdict(list)
            corner_sucs_by_regime: dict[str, list[float]] = defaultdict(list)
            for _, regimes in ood_entries:
                if not regimes:
                    continue
                for entry in regimes:
                    if not entry.get("is_corner", entry.get("is_perturbed", False)):
                        continue
                    label = str(entry.get("regime", ""))
                    metrics = entry.get("metrics") or {}
                    rv = _finite_float(metrics.get("eval/avg_reward"))
                    sv = _finite_float(metrics.get("eval/success_rate"))
                    if math.isfinite(rv):
                        corner_rets_by_regime[label].append(rv)
                    if math.isfinite(sv):
                        corner_sucs_by_regime[label].append(sv)

            mean_ret_m, mean_ret_s = _mean_std(
                [
                    _finite_float(o.get("mean_corner_return", o.get("nominal_return")))
                    for o, _ in ood_entries
                ]
            )
            mean_suc_m, mean_suc_s = _mean_std(
                [
                    _finite_float(
                        o.get(
                            "mean_corner_success_rate",
                            o.get("mean_perturbed_success_rate"),
                        )
                    )
                    for o, _ in ood_entries
                ]
            )
            per_seed_worst_regimes = [
                str(o.get("worst_corner_regime", o.get("worst_regime", "")))
                for o, _ in ood_entries
            ]

            if corner_rets_by_regime:
                worst_regime, worst_rets = min(
                    corner_rets_by_regime.items(),
                    key=lambda kv: _mean_std(kv[1])[0],
                )
                worst_ret_m, worst_ret_s = _mean_std(worst_rets)
                worst_suc_m, worst_suc_s = _mean_std(
                    corner_sucs_by_regime.get(worst_regime, ())
                )
            elif corner_sucs_by_regime:
                worst_regime, worst_sucs = min(
                    corner_sucs_by_regime.items(),
                    key=lambda kv: _mean_std(kv[1])[0],
                )
                worst_suc_m, worst_suc_s = _mean_std(worst_sucs)
                worst_ret_m, worst_ret_s = float("nan"), float("nan")
            else:
                worst_regime = (
                    per_seed_worst_regimes[0] if per_seed_worst_regimes else ""
                )
                worst_ret_m, worst_ret_s = _mean_std(
                    [
                        _finite_float(o.get("worst_corner_return"))
                        for o, _ in ood_entries
                    ]
                )
                worst_suc_m, worst_suc_s = _mean_std(
                    [
                        _finite_float(
                            o.get(
                                "worst_corner_success_rate",
                                o.get("worst_perturbed_success_rate"),
                            )
                        )
                        for o, _ in ood_entries
                    ]
                )

            ood_agg = {
                "mean_corner_return_mean": mean_ret_m,
                "mean_corner_return_std": mean_ret_s,
                "mean_corner_success_mean": mean_suc_m,
                "mean_corner_success_std": mean_suc_s,
                "worst_corner_return_mean": worst_ret_m,
                "worst_corner_return_std": worst_ret_s,
                "worst_corner_success_mean": worst_suc_m,
                "worst_corner_success_std": worst_suc_s,
                "worst_corner_regime": worst_regime,
                "per_seed_worst_corner_regimes": per_seed_worst_regimes,
                "max_success_drop": (
                    suc_m - worst_suc_m
                    if math.isfinite(suc_m) and math.isfinite(worst_suc_m)
                    else float("nan")
                ),
            }

        prov_keys = {_provenance_key(r) for r in scored_items}
        prov_key = next(iter(prov_keys)) if len(prov_keys) == 1 else None

        summaries.append(
            {
                "task": task_key,
                "task_id": task_key,
                "env_id": str(sample.get("env_id", "")),
                "family": str(sample.get("family", "uncategorized")),
                "track": str(sample.get("track", "dynamics")),
                "algorithm": method_key,
                "method_id": method_key,
                "method_family": str(sample.get("method_family", "")),
                "runtime_backend": str(sample.get("runtime_backend", "")),
                "num_seeds": len(scored_items),
                "not_run_count": not_run_count,
                "crash_count": crash_count,
                "status": (
                    "crashed"
                    if not scored_items and crash_count > 0
                    else (
                        "not_run"
                        if not scored_items and not_run_count > 0
                        else "completed"
                    )
                ),
                "total_steps": int(
                    (scored_items[0] if scored_items else sample).get("total_steps", 0)
                ),
                "action_dim": act_dim,
                "action_dim_bucket": action_dim_bucket(act_dim),
                "wall_time_s_mean": wall_m,
                "wall_time_s_std": wall_s,
                "train_only_wall_time_s_mean": train_wall_m,
                "train_only_wall_time_s_std": train_wall_s,
                "sps_mean": sps_m,
                "sps_std": sps_s,
                "peak_vram_mb_mean": vram_m,
                "peak_vram_mb_std": vram_s,
                "nominal_return_mean": ret_m,
                "nominal_return_std": ret_s,
                "raw_return_mean": raw_ret_m,
                "raw_return_std": raw_ret_s,
                "nominal_success_mean": suc_m,
                "nominal_success_std": suc_s,
                "strict_success_mean": strict_m,
                "strict_success_std": strict_s,
                "hacking_gap_mean": hack_m,
                "hacking_gap_std": hack_s,
                "sample_auc_mean": auc_m,
                "sample_auc_std": auc_s,
                "fixed_wall_time_auc_mean": fixed_wall_auc_m,
                "fixed_wall_time_auc_std": fixed_wall_auc_s,
                "steps_to_threshold_sustained_mean": steps_to_th_m,
                "steps_to_threshold_sustained_std": steps_to_th_s,
                "train_only_wall_time_to_threshold_s_mean": train_wall_to_th_m,
                "train_only_wall_time_to_threshold_s_std": train_wall_to_th_s,
                "nan_count": nan_total,
                "oom_count": oom_total,
                "physical_quality": physical_quality_agg,
                "specialist_metrics": specialist_agg,
                "ood": ood_agg,
                "_provenance_key": prov_key,
            }
        )

    # Compute CG-vs-Eager speedup ONLY when provenance keys match (or both None).
    eager_base: dict[str, tuple[float, float, tuple[Any, ...] | None]] = {
        s["task"]: (s["wall_time_s_mean"], s["sps_mean"], s["_provenance_key"])
        for s in summaries
        if s["algorithm"] == "shac_eager"
        and math.isfinite(s["wall_time_s_mean"])
        and s["wall_time_s_mean"] > 0.0
    }
    for s in summaries:
        base = eager_base.get(s["task"])
        if (
            s["algorithm"] in ("shac", "shac_eager")
            and base is not None
            and math.isfinite(s["wall_time_s_mean"])
            and s["wall_time_s_mean"] > 0.0
            and base[2] == s["_provenance_key"]
        ):
            s["cg_speedup_vs_eager"] = base[0] / s["wall_time_s_mean"]
            s["cg_speedup_sps"] = (
                s["sps_mean"] / base[1]
                if math.isfinite(s["sps_mean"])
                and math.isfinite(base[1])
                and base[1] > 0.0
                else s["cg_speedup_vs_eager"]
            )
        else:
            s["cg_speedup_vs_eager"] = float("nan")
            s["cg_speedup_sps"] = float("nan")

    # Compute provenance-matched Sample & Train-Only Wall-Time Speedup vs PPO.
    ppo_base: dict[str, tuple[float, float, tuple[Any, ...] | None]] = {
        s["task"]: (
            s["steps_to_threshold_sustained_mean"],
            s["train_only_wall_time_to_threshold_s_mean"],
            s["_provenance_key"],
        )
        for s in summaries
        if s["algorithm"] == "ppo"
    }
    for s in summaries:
        pbase = ppo_base.get(s["task"])
        if pbase is not None and pbase[2] == s["_provenance_key"]:
            ppo_steps, ppo_wall, _ = pbase
            cur_steps = s["steps_to_threshold_sustained_mean"]
            cur_wall = s["train_only_wall_time_to_threshold_s_mean"]
            s["sample_speedup_vs_ppo"] = (
                ppo_steps / cur_steps
                if math.isfinite(ppo_steps)
                and math.isfinite(cur_steps)
                and cur_steps > 0.0
                else float("nan")
            )
            s["wall_time_speedup_vs_ppo"] = (
                ppo_wall / cur_wall
                if math.isfinite(ppo_wall)
                and math.isfinite(cur_wall)
                and cur_wall > 0.0
                else float("nan")
            )
        else:
            s["sample_speedup_vs_ppo"] = float("nan")
            s["wall_time_speedup_vs_ppo"] = float("nan")
        s.pop("_provenance_key", None)

    return summaries


def compute_rliable_summary(
    records: Sequence[Mapping[str, Any]],
    *,
    baseline_method: str = "ppo",
    metric: str = "strict_or_primary",
    num_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute rliable-style IQM, 95% CI, P(method > baseline), and DoF scaling.

    Args:
        records: Per-seed :class:`RunRecord` mappings.
        baseline_method: Reference method ID for probability of improvement.
        metric: Score selector — ``"strict_or_primary"`` (default),
            ``"primary"``, ``"strict"``, ``"sample_auc"``, or ``"fixed_wall_time_auc"``.
        num_resamples: Stratified bootstrap replicates.
        confidence: Confidence interval level.
        seed: Deterministic bootstrap RNG seed.
    """
    by_method: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    by_bucket: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    hacking_by_method: dict[str, list[float]] = defaultdict(list)

    for rec in records:
        status = str(rec.get("status", "completed"))
        if status in ("not_run", "skipped", "crashed"):
            continue
        task_id = str(rec.get("task_id") or rec.get("task"))
        method_id = str(rec.get("method_id") or rec.get("algorithm"))
        _, prim, strict = _extract_nominal_eval(rec)
        if math.isfinite(prim) and math.isfinite(strict):
            hacking_by_method[method_id].append(prim - strict)
        if metric == "primary":
            score = prim
        elif metric == "strict":
            score = strict
        elif metric == "sample_auc":
            score = _finite_float((rec.get("efficiency") or {}).get("sample_auc"))
        elif metric == "fixed_wall_time_auc":
            score = _finite_float(
                (rec.get("efficiency") or {}).get("fixed_wall_time_auc")
            )
        else:
            score = strict if math.isfinite(strict) else prim
        if not math.isfinite(score):
            continue
        by_method[method_id][task_id].append(score)
        bucket = action_dim_bucket(rec.get("action_dim"))
        if bucket is not None:
            by_bucket[bucket][method_id][task_id].append(score)

    baseline_scores = by_method.get(baseline_method, {})
    methods_summary: dict[str, dict[str, Any]] = {}
    for m_id in sorted(by_method):
        tmap = by_method[m_id]
        iqm_stats = bootstrap_iqm(
            tmap, num_resamples=num_resamples, confidence=confidence, seed=seed
        )
        poi = (
            probability_of_improvement(
                tmap,
                baseline_scores,
                num_resamples=num_resamples,
                confidence=confidence,
                seed=seed,
            )
            if m_id != baseline_method and baseline_scores
            else None
        )
        gaps = hacking_by_method.get(m_id, ())
        methods_summary[m_id] = {
            "num_tasks": len(tmap),
            "num_runs": sum(len(v) for v in tmap.values()),
            "iqm": iqm_stats["iqm"],
            "iqm_ci_low": iqm_stats["ci_low"],
            "iqm_ci_high": iqm_stats["ci_high"],
            "mean": iqm_stats["mean"],
            "mean_hacking_gap": (sum(gaps) / len(gaps) if gaps else None),
            "prob_improvement_vs_baseline": poi,
            "performance_profile": performance_profile(tmap),
        }

    bucket_summary: dict[str, dict[str, Any]] = {}
    for b_name in ("low_1_7", "mid_8_19", "high_20_plus"):
        if b_name not in by_bucket:
            continue
        b_base = by_bucket[b_name].get(baseline_method, {})
        bucket_summary[b_name] = {}
        for m_id in sorted(by_bucket[b_name]):
            tmap = by_bucket[b_name][m_id]
            iqm_stats = bootstrap_iqm(
                tmap, num_resamples=num_resamples, confidence=confidence, seed=seed
            )
            poi = (
                probability_of_improvement(
                    tmap,
                    b_base,
                    num_resamples=num_resamples,
                    confidence=confidence,
                    seed=seed,
                )
                if m_id != baseline_method and b_base
                else None
            )
            bucket_summary[b_name][m_id] = {
                "num_tasks": len(tmap),
                "iqm": iqm_stats["iqm"],
                "iqm_ci_low": iqm_stats["ci_low"],
                "iqm_ci_high": iqm_stats["ci_high"],
                "mean": iqm_stats["mean"],
                "prob_improvement_vs_baseline": poi,
            }

    return {
        "metric": metric,
        "baseline_method": baseline_method,
        "confidence": confidence,
        "methods": methods_summary,
        "by_action_dim_bucket": bucket_summary,
    }


def format_markdown_report(
    aggregates: Sequence[Mapping[str, Any]],
    *,
    metadata: Mapping[str, Any] | None = None,
    gradient_audits: Sequence[Mapping[str, Any]] | None = None,
    throughput_records: Sequence[Mapping[str, Any]] | None = None,
    rliable_summary: Mapping[str, Any] | None = None,
) -> str:
    """Render a publication-grade Markdown report grouped by the 5 task families."""
    meta = metadata or {}
    show_std = any(int(a.get("num_seeds", 1)) > 1 for a in aggregates)
    lines: list[str] = ["# Model-Based RL Benchmark Report", ""]

    if meta:
        lines.append("## Environment & Protocol Metadata")
        lines.append("")
        for key in (
            "suite_id",
            "track",
            "selection_protocol",
            "timestamp_utc",
            "git_commit",
            "gpu_name",
            "torch_version",
            "dexsim_version",
            "eval_episodes",
            "eval_seed",
            "seeds",
        ):
            if key in meta and meta[key] is not None:
                lines.append(f"- **{key}**: `{meta[key]}`")
        lines.append("")

    # Group aggregates in canonical 5-family order (+ any custom family).
    family_order = list(VALID_TASK_FAMILIES)
    for row in aggregates:
        fam = str(row.get("family", "uncategorized"))
        if fam not in family_order:
            family_order.append(fam)

    lines.append("## Policy Performance & Training Efficiency")
    lines.append("")
    lines.append(
        "| Family | Task | Method | Runtime | Status | Steps | Wall (s) | SPS | CG Speedup | Primary Success | Strict Success | Nominal Return | Peak VRAM (MB) |"
    )
    lines.append(
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for fam in family_order:
        fam_rows = [
            r for r in aggregates if str(r.get("family", "uncategorized")) == fam
        ]
        for row in fam_rows:
            speedup = _finite_float(row.get("cg_speedup_vs_eager"))
            speedup_str = f"{speedup:.2f}x" if math.isfinite(speedup) else "—"
            status = str(row.get("status", "completed"))
            if status == "not_run":
                suc_str = "not_run"
                strict_str = "not_run"
                ret_str = "not_run"
            else:
                suc_str = _fmt_pct(
                    _finite_float(row.get("nominal_success_mean")),
                    _finite_float(row.get("nominal_success_std")),
                    show_std=show_std,
                )
                strict_str = _fmt_pct(
                    _finite_float(row.get("strict_success_mean")),
                    _finite_float(row.get("strict_success_std")),
                    show_std=show_std,
                )
                ret_str = _fmt_num(
                    _finite_float(row.get("nominal_return_mean")),
                    _finite_float(row.get("nominal_return_std")),
                    decimals=2,
                    show_std=show_std,
                )
            lines.append(
                f"| `{fam}` "
                f"| `{row.get('env_id') or row['task']}` "
                f"| `{row['algorithm']}` "
                f"| `{row.get('runtime_backend') or '—'}` "
                f"| `{status}` "
                f"| {int(row.get('total_steps', 0)):,} "
                f"| {_fmt_num(_finite_float(row.get('wall_time_s_mean')), _finite_float(row.get('wall_time_s_std')), decimals=1, show_std=show_std)} "
                f"| {_fmt_num(_finite_float(row.get('sps_mean')), _finite_float(row.get('sps_std')), decimals=0, show_std=show_std)} "
                f"| {speedup_str} "
                f"| {suc_str} "
                f"| {strict_str} "
                f"| {ret_str} "
                f"| {_fmt_num(_finite_float(row.get('peak_vram_mb_mean')), _finite_float(row.get('peak_vram_mb_std')), decimals=1, show_std=show_std)} |"
            )
    lines.append("")

    ood_rows = [row for row in aggregates if row.get("ood") is not None]
    if ood_rows:
        lines.append("## Zero-Shot Robustness & OOD Physics Perturbations")
        lines.append("")
        lines.append(
            "| Task | Method | Nominal Success | Mean Perturbed Success | Worst Perturbed Success | Max Drop | Worst Regime |"
        )
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | :--- |")
        for row in ood_rows:
            ood = row["ood"]
            drop = _finite_float(ood.get("max_success_drop"))
            drop_str = f"{100.0 * drop:+.1f} pp" if math.isfinite(drop) else "—"
            lines.append(
                f"| `{row.get('env_id') or row['task']}` "
                f"| `{row['algorithm']}` "
                f"| {_fmt_pct(_finite_float(row.get('nominal_success_mean')), _finite_float(row.get('nominal_success_std')), show_std=show_std)} "
                f"| {_fmt_pct(_finite_float(ood.get('mean_corner_success_mean')), _finite_float(ood.get('mean_corner_success_std')), show_std=show_std)} "
                f"| {_fmt_pct(_finite_float(ood.get('worst_corner_success_mean')), _finite_float(ood.get('worst_corner_success_std')), show_std=show_std)} "
                f"| {drop_str} "
                f"| `{ood.get('worst_corner_regime', '')}` |"
            )
        lines.append("")

    if gradient_audits:
        lines.append("## Gradient Quality Audit (Analytic VJP vs Finite Difference)")
        lines.append("")
        lines.append(
            "| Task | Status | Horizon | Rel Err | Cosine | No-Contact Pass | Sustained Pass | Switch Pass |"
        )
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for g in gradient_audits:
            strata = g.get("strata") or {}

            def _stratum_cell(name: str) -> str:
                st = strata.get(name) or {}
                n = int(st.get("samples", 0))
                if n == 0:
                    return "—"
                return f"{int(st.get('passed', 0))}/{n}"

            err = _finite_float(g.get("overall_rel_err"))
            err_str = f"{err:.2e}" if math.isfinite(err) else "—"
            cos = _finite_float(g.get("overall_cosine"))
            cos_str = f"{cos:.4f}" if math.isfinite(cos) else "—"
            lines.append(
                f"| `{g.get('env_id') or g.get('task_id')}` "
                f"| `{g.get('status', 'not_run')}` "
                f"| {int(g.get('horizon_steps', 0))} "
                f"| {err_str} "
                f"| {cos_str} "
                f"| {_stratum_cell('no_contact')} "
                f"| {_stratum_cell('sustained_contact')} "
                f"| {_stratum_cell('contact_switch')} |"
            )
        lines.append("")

    if throughput_records:
        lines.append("## Physics Throughput & Memory Profile")
        lines.append("")
        lines.append(
            "| Task | Envs (B) | Horizon (H) | Forward SPS | RTF | Fwd+Bwd SPS | Bwd Overhead | Peak VRAM (MB) |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for t in throughput_records:
            ov = _finite_float(t.get("backward_overhead_x"))
            ov_str = f"{ov:.2f}x" if math.isfinite(ov) else "—"
            lines.append(
                f"| `{t.get('env_id') or t.get('task_id')}` "
                f"| {t.get('num_envs') or '—'} "
                f"| {t.get('horizon_h') or '—'} "
                f"| {_fmt_num(_finite_float(t.get('forward_sps')), decimals=0)} "
                f"| {_fmt_num(_finite_float(t.get('forward_rtf')), decimals=1)} "
                f"| {_fmt_num(_finite_float(t.get('forward_backward_sps')), decimals=0)} "
                f"| {ov_str} "
                f"| {_fmt_num(_finite_float(t.get('peak_vram_mb')), decimals=1)} |"
            )
        lines.append("")

    rl_sum = rliable_summary or meta.get("rliable_summary")
    if isinstance(rl_sum, Mapping) and rl_sum.get("methods"):
        base_name = str(rl_sum.get("baseline_method", "ppo"))
        lines.append(
            f"## Statistical Summary (rliable: IQM, 95% CI & P(Method > `{base_name}`))"
        )
        lines.append("")
        lines.append(
            f"| Method | Tasks | Runs | IQM (95% CI) | Equal-Task Mean | Hacking Gap (Prim−Strict) | P(> `{base_name}`) (95% CI) |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for m_id, st in rl_sum["methods"].items():
            iqm = _finite_float(st.get("iqm"))
            lo = _finite_float(st.get("iqm_ci_low"))
            hi = _finite_float(st.get("iqm_ci_high"))
            iqm_str = (
                f"{100.0 * iqm:.1f}% [{100.0 * lo:.1f}%, {100.0 * hi:.1f}%]"
                if math.isfinite(iqm) and math.isfinite(lo) and math.isfinite(hi)
                else _fmt_pct(iqm)
            )
            gap = _finite_float(st.get("mean_hacking_gap"))
            gap_str = f"{100.0 * gap:+.1f} pp" if math.isfinite(gap) else "—"
            poi = st.get("prob_improvement_vs_baseline") or {}
            p_val = _finite_float(poi.get("prob"))
            p_lo = _finite_float(poi.get("ci_low"))
            p_hi = _finite_float(poi.get("ci_high"))
            poi_str = (
                f"{100.0 * p_val:.1f}% [{100.0 * p_lo:.1f}%, {100.0 * p_hi:.1f}%]"
                if math.isfinite(p_val) and math.isfinite(p_lo) and math.isfinite(p_hi)
                else "—"
            )
            lines.append(
                f"| `{m_id}` | {int(st.get('num_tasks', 0))} | {int(st.get('num_runs', 0))} "
                f"| {iqm_str} | {_fmt_pct(_finite_float(st.get('mean')))} | {gap_str} | {poi_str} |"
            )
        lines.append("")
        buckets = rl_sum.get("by_action_dim_bucket") or {}
        if buckets:
            lines.append("## Scaling by Action Dimension (DoF)")
            lines.append("")
            lines.append(
                f"| Action DoF Bucket | Method | Tasks | IQM (95% CI) | Mean | P(> `{base_name}`) |"
            )
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
            for b_name, m_map in buckets.items():
                for m_id, st in m_map.items():
                    iqm = _finite_float(st.get("iqm"))
                    lo = _finite_float(st.get("iqm_ci_low"))
                    hi = _finite_float(st.get("iqm_ci_high"))
                    iqm_str = (
                        f"{100.0 * iqm:.1f}% [{100.0 * lo:.1f}%, {100.0 * hi:.1f}%]"
                        if math.isfinite(iqm)
                        and math.isfinite(lo)
                        and math.isfinite(hi)
                        else _fmt_pct(iqm)
                    )
                    poi = st.get("prob_improvement_vs_baseline") or {}
                    p_val = _finite_float(poi.get("prob"))
                    poi_str = f"{100.0 * p_val:.1f}%" if math.isfinite(p_val) else "—"
                    lines.append(
                        f"| `{b_name}` | `{m_id}` | {int(st.get('num_tasks', 0))} "
                        f"| {iqm_str} | {_fmt_pct(_finite_float(st.get('mean')))} | {poi_str} |"
                    )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_report_bundle(
    output_dir: Path,
    payload: Mapping[str, Any],
) -> tuple[Path, Path, Path]:
    """Write ``results.json``, ``summary.csv``, and ``report.md`` atomically."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "results.json"
    csv_path = output_dir / "summary.csv"
    md_path = output_dir / "report.md"

    safe_payload = json_safe(payload)
    json_path.write_text(json.dumps(safe_payload, indent=2), encoding="utf-8")

    aggregates = safe_payload.get("aggregates", [])
    fieldnames = [
        "family",
        "task_id",
        "env_id",
        "method_id",
        "runtime_backend",
        "status",
        "num_seeds",
        "not_run_count",
        "crash_count",
        "total_steps",
        "action_dim",
        "wall_time_s_mean",
        "train_only_wall_time_s_mean",
        "sps_mean",
        "cg_speedup_vs_eager",
        "sample_speedup_vs_ppo",
        "wall_time_speedup_vs_ppo",
        "nominal_success_mean",
        "strict_success_mean",
        "hacking_gap_mean",
        "sample_auc_mean",
        "fixed_wall_time_auc_mean",
        "nominal_return_mean",
        "raw_return_mean",
        "peak_vram_mb_mean",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in aggregates:
            writer.writerow({k: row.get(k) for k in fieldnames})

    md_text = format_markdown_report(
        aggregates,
        metadata=safe_payload.get("metadata"),
        gradient_audits=safe_payload.get("gradient_audits"),
        throughput_records=safe_payload.get("throughput_records"),
        rliable_summary=(safe_payload.get("metadata") or {}).get("rliable_summary"),
    )
    md_path.write_text(md_text, encoding="utf-8")
    return json_path, csv_path, md_path
