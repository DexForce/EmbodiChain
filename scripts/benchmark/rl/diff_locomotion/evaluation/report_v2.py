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
"""Generate synchronized Spec v2.0 HTML and Markdown benchmark reports.

Consumes ``results.json`` and ``curves.json`` produced by
:mod:`contracts_export` so web views and downloadable Markdown stay 100%
synchronized. Addresses every audited Spec v1.1 report defect:
- EmbodiChain-native method lineup (zero external NablaPO* leakage in v2.0)
- Orthogonal MethodFamily x RuntimeBackend presentation
- Unified sample standard deviations (ddof=1) across every summary and table
- Explosion-aware formatting (scientific notation + ``exploded (k/n)`` badge)
- Strictly unique DOM IDs, HTML-escaped math/text, external JSON payloads,
  and repository-relative public CLI reproduction commands only
"""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import html
import json
import math
from pathlib import Path
import statistics
from typing import Any

__all__ = ["render_markdown_report", "render_html_report", "build_v2_report", "main"]


def _fmt_pct(stats: dict[str, Any] | None) -> str:
    if not stats or stats.get("n", 0) == 0 or stats.get("mean") is None:
        return "—"
    mean = float(stats["mean"]) * 100.0
    std = float(stats.get("std") or 0.0) * 100.0
    if int(stats["n"]) >= 2:
        return f"{mean:.2f}% ± {std:.2f}%"
    return f"{mean:.2f}%"


def _fmt_num(val: float | None, *, digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    if abs(val) >= 1.0e5 or (0.0 < abs(val) < 1.0e-3):
        return f"{val:.2e}"
    return f"{val:.{digits}f}"


def _fmt_return(agg: dict[str, Any]) -> str:
    n_comp = int(agg.get("n_completed", 0))
    n_exp = int(agg.get("n_exploded", 0))
    if n_comp == 0:
        return "—"
    clean = agg.get("final_return_clean") or {}
    if n_exp > 0:
        med = clean.get("median")
        if med is not None:
            return f"{_fmt_num(med)} (median, exploded {n_exp}/{n_comp})"
        all_med = (agg.get("final_return_all") or {}).get("median")
        return f"{_fmt_num(all_med)} (exploded {n_exp}/{n_comp})"
    mean = clean.get("mean")
    std = clean.get("std") or 0.0
    if clean.get("n", 0) >= 2 and mean is not None:
        return f"{_fmt_num(mean)} ± {_fmt_num(std)}"
    return _fmt_num(mean)


def _fmt_sps(stats: dict[str, Any] | None) -> str:
    if not stats or stats.get("n", 0) == 0 or stats.get("mean") is None:
        return "—"
    return f"{float(stats['mean']) / 1000.0:.1f}k"


def _fmt_pp(val: float | None) -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    return f"{float(val) * 100.0:+.2f} pp"


def _fmt_ci_pct(val: float | None, lo: float | None, hi: float | None) -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    if (
        lo is not None
        and hi is not None
        and math.isfinite(float(lo))
        and math.isfinite(float(hi))
    ):
        return f"{float(val) * 100.0:.1f}% [{float(lo) * 100.0:.1f}%, {float(hi) * 100.0:.1f}%]"
    return f"{float(val) * 100.0:.1f}%"


def _fmt_speedup(val: float | None) -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    return f"{float(val):.2f}x"


def _fmt_sec(stats: dict[str, Any] | None) -> str:
    if not stats or stats.get("n", 0) == 0 or stats.get("mean") is None:
        return "—"
    return f"{float(stats['mean']):.1f}s"


def _compute_method_rollups(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Aggregate equal-task-weight means across completed tasks per method."""
    meta = report.get("metadata", {})
    arms: list[str] = list(meta.get("arms", []))
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for agg in report.get("aggregates", []):
        if int(agg.get("n_completed", 0)) > 0:
            by_arm[agg["method_id"]].append(agg)

    rollups: list[dict[str, Any]] = []
    for arm in arms:
        rows = by_arm.get(arm, [])
        if not rows:
            rollups.append(
                {
                    "method_id": arm,
                    "method_label": meta.get("method_labels", {}).get(arm, arm),
                    "method_family": "—",
                    "runtime_backend": "—",
                    "completed_tasks": 0,
                    "completed_runs": 0,
                    "exploded_runs": 0,
                    "mean_sample_auc": None,
                    "std_sample_auc": None,
                    "mean_strict_auc": None,
                    "mean_final_success": None,
                    "mean_final_strict": None,
                    "mean_sps": None,
                }
            )
            continue

        def _task_means(field_name: str) -> list[float]:
            vals = []
            for r in rows:
                st = r.get(field_name) or {}
                if st.get("mean") is not None:
                    vals.append(float(st["mean"]))
            return vals

        aucs = _task_means("sample_auc")
        strict_aucs = _task_means("strict_auc")
        fw_aucs = _task_means("fixed_wall_time_auc")
        finals = _task_means("final_success")
        strict_finals = _task_means("final_strict_success")
        gait_stricts = _task_means("final_gait_strict")
        hack_gaps = _task_means("hacking_gap")
        sps_vals = _task_means("training_sps")
        rollups.append(
            {
                "method_id": arm,
                "method_label": rows[0]["method_label"],
                "method_family": rows[0]["method_family"],
                "runtime_backend": rows[0]["runtime_backend"],
                "completed_tasks": len(rows),
                "completed_runs": sum(int(r["n_completed"]) for r in rows),
                "exploded_runs": sum(int(r["n_exploded"]) for r in rows),
                "mean_sample_auc": statistics.fmean(aucs) if aucs else None,
                "std_sample_auc": statistics.stdev(aucs) if len(aucs) >= 2 else 0.0,
                "mean_strict_auc": (
                    statistics.fmean(strict_aucs) if strict_aucs else None
                ),
                "mean_fixed_wall_auc": (statistics.fmean(fw_aucs) if fw_aucs else None),
                "mean_final_success": statistics.fmean(finals) if finals else None,
                "mean_final_strict": (
                    statistics.fmean(strict_finals) if strict_finals else None
                ),
                "mean_gait_strict": (
                    statistics.fmean(gait_stricts) if gait_stricts else None
                ),
                "mean_hacking_gap": (
                    statistics.fmean(hack_gaps) if hack_gaps else None
                ),
                "mean_sps": statistics.fmean(sps_vals) if sps_vals else None,
            }
        )
    return rollups


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render synchronized Spec v2.0 Markdown report directly from contracts JSON."""
    meta = report.get("metadata", {})
    proto = meta.get("protocol", {})
    rollups = _compute_method_rollups(report)
    task_batches: dict[str, str] = meta.get("task_batches", {})
    arms: list[str] = list(meta.get("arms", []))

    completed_tasks = sorted(
        {
            a["task_id"]
            for a in report.get("aggregates", [])
            if int(a["n_completed"]) > 0
        }
    )
    pending_tasks = sorted(
        {
            a["task_id"]
            for a in report.get("aggregates", [])
            if int(a["n_completed"]) == 0
        }
    )

    lines: list[str] = [
        "# EmbodiChain Differentiable Locomotion Benchmark Report (Spec v2.0)",
        "",
        f"- **Schema**: `model_based_rl` contracts v`{report.get('schema_version', '1.0')}` (`{report.get('suite_id')}`)",
        f"- **Generated (UTC)**: `{report.get('created_at')}`",
        f"- **Protocol**: `B={proto.get('num_envs', 4096)}`, `budget={proto.get('total_steps', 41287680):,}` steps, "
        f"`reward={proto.get('reward_mode', 'diff_smooth_v2')}`, `eval_seed={proto.get('eval_seed', 9999)}`, "
        f"`selection={report.get('selection_protocol', 'fixed_budget')}`",
        "- **Statistical Convention**: All `±` spreads report **sample standard deviation (`ddof=1`)** consistently across summaries and per-task tables. Runs with `|return| > 1e5` or `vel_xy_err > 100` are flagged `exploded (k/n)` and summarized by clean median.",
        f"- **Coverage**: `{len(completed_tasks)}` completed task(s), `{len(pending_tasks)}` pending task(s).",
        "",
        "## 1. Executive Summary (EmbodiChain-Native Methods)",
        "",
        "| Method | Family | Runtime | Tasks | Runs (Exploded) | Sample AUC | Fixed-Wall AUC | Final Success | Gait-Strict | Hacking Gap | Train SPS |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rollups:
        auc_s = (
            f"{r['mean_sample_auc'] * 100:.2f}%"
            if r["mean_sample_auc"] is not None
            else "—"
        )
        fw_s = (
            f"{r['mean_fixed_wall_auc'] * 100:.2f}%"
            if r.get("mean_fixed_wall_auc") is not None
            else "—"
        )
        fin_s = (
            f"{r['mean_final_success'] * 100:.2f}%"
            if r["mean_final_success"] is not None
            else "—"
        )
        gs_val = r.get("mean_gait_strict")
        if gs_val is None:
            gs_val = r.get("mean_final_strict")
        gs_s = f"{gs_val * 100:.2f}%" if gs_val is not None else "—"
        hg_s = _fmt_pp(r.get("mean_hacking_gap"))
        sps_s = f"{r['mean_sps'] / 1000.0:.1f}k" if r["mean_sps"] is not None else "—"
        lines.append(
            f"| {r['method_label']} | `{r['method_family']}` | `{r['runtime_backend']}` | "
            f"{r['completed_tasks']} | {r['completed_runs']} ({r['exploded_runs']}) | "
            f"{auc_s} | {fw_s} | {fin_s} | {gs_s} | {hg_s} | {sps_s} |"
        )

    rl_sum = meta.get("rliable_summary") or {}
    rl_metrics = rl_sum.get("metrics") or {}
    if rl_metrics:
        lines.extend(
            [
                "",
                "### 1.1 Statistical Rigor (rliable: IQM, 95% Stratified Bootstrap CI & P(Method > PPO))",
                "",
                "| Method | Gait-Strict IQM (95% CI) | P(Gait-Strict > PPO) | Sample AUC IQM (95% CI) | P(Sample AUC > PPO) | Fixed-Wall AUC IQM (95% CI) | P(Fixed-Wall > PPO) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for arm in arms:
            label = meta.get("method_labels", {}).get(arm, arm)
            m_gs = (rl_metrics.get("gait_strict") or {}).get(arm) or {}
            m_sa = (rl_metrics.get("sample_auc") or {}).get(arm) or {}
            m_fw = (rl_metrics.get("fixed_wall_time_auc") or {}).get(arm) or {}
            p_gs = m_gs.get("prob_improvement_vs_ppo") or {}
            p_sa = m_sa.get("prob_improvement_vs_ppo") or {}
            p_fw = m_fw.get("prob_improvement_vs_ppo") or {}
            lines.append(
                f"| {label} "
                f"| {_fmt_ci_pct(m_gs.get('iqm'), m_gs.get('iqm_ci_low'), m_gs.get('iqm_ci_high'))} "
                f"| {_fmt_ci_pct(p_gs.get('prob'), p_gs.get('ci_low'), p_gs.get('ci_high'))} "
                f"| {_fmt_ci_pct(m_sa.get('iqm'), m_sa.get('iqm_ci_low'), m_sa.get('iqm_ci_high'))} "
                f"| {_fmt_ci_pct(p_sa.get('prob'), p_sa.get('ci_low'), p_sa.get('ci_high'))} "
                f"| {_fmt_ci_pct(m_fw.get('iqm'), m_fw.get('iqm_ci_low'), m_fw.get('iqm_ci_high'))} "
                f"| {_fmt_ci_pct(p_fw.get('prob'), p_fw.get('ci_low'), p_fw.get('ci_high'))} |"
            )
        # Performance profile for Gait-Strict
        gs_map = rl_metrics.get("gait_strict") or {}
        sample_prof = next(
            (
                v.get("performance_profile")
                for v in gs_map.values()
                if v.get("performance_profile")
            ),
            [],
        )
        if sample_prof:
            taus = [pt["threshold"] for pt in sample_prof]
            hdr = " | ".join(f"≥{int(round(t * 100))}%" for t in taus)
            sep = " | ".join("---:" for _ in taus)
            lines.extend(
                [
                    "",
                    "### 1.2 Performance Profile (Fraction of Runs Reaching Gait-Strict ≥ τ)",
                    "",
                    f"| Method | {hdr} |",
                    f"| --- | {sep} |",
                ]
            )
            for arm in arms:
                prof = (gs_map.get(arm) or {}).get("performance_profile") or []
                if not prof:
                    continue
                label = meta.get("method_labels", {}).get(arm, arm)
                vals = " | ".join(f"{pt['fraction'] * 100.0:.1f}%" for pt in prof)
                lines.append(f"| {label} | {vals} |")

    dof_groups = rl_sum.get("by_dof_group") or {}
    if dof_groups:
        lines.extend(
            [
                "",
                "### 1.3 Scaling by Action Dimension (DoF)",
                "",
                "| Action DoF Group | Method | Tasks | Sample AUC (Mean) | Gait-Strict (Mean) | Hacking Gap | P(Sample AUC > PPO) | P(Gait-Strict > PPO) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for grp_data in dof_groups.values():
            grp_label = grp_data.get("label", "")
            m_map = grp_data.get("methods") or {}
            for arm in arms:
                st = m_map.get(arm)
                if not st:
                    continue
                label = meta.get("method_labels", {}).get(arm, arm)
                sa = st.get("sample_auc_mean")
                gs = st.get("gait_strict_mean")
                psa = (st.get("prob_imp_sample_auc") or {}).get("prob")
                pgs = (st.get("prob_imp_gait_strict") or {}).get("prob")
                lines.append(
                    f"| {grp_label} | {label} | {int(st.get('num_tasks', 0))} "
                    f"| {f'{sa * 100:.2f}%' if sa is not None else '—'} "
                    f"| {f'{gs * 100:.2f}%' if gs is not None else '—'} "
                    f"| {_fmt_pp(st.get('hacking_gap_mean'))} "
                    f"| {f'{psa * 100:.1f}%' if psa is not None else '—'} "
                    f"| {f'{pgs * 100:.1f}%' if pgs is not None else '—'} |"
                )

    lines.extend(["", "## 2. Per-Task Results (Sample Mean ± Sample SD, ddof=1)", ""])
    agg_index = {
        (a["task_id"], a["method_id"]): a for a in report.get("aggregates", [])
    }
    batch_order = [
        ("batch1_implicit_pd", "Batch 1 — Implicit PD"),
        ("batch2_explicit_actuators", "Batch 2 — Explicit Differentiable Actuators"),
        ("other", "Other Tasks"),
    ]
    for batch_key, batch_title in batch_order:
        batch_tasks = [
            t
            for t in meta.get("tasks", [])
            if task_batches.get(t, "other") == batch_key
        ]
        if not batch_tasks:
            continue
        lines.extend(
            [
                f"### {batch_title}",
                "",
                "| Task | Method | Family / Runtime | Runs | Sample AUC | Final Success | Final Strict | Gait Valid | Gait Strict | Survival | Clean Return | Train SPS |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for task in batch_tasks:
            for arm in arms:
                agg = agg_index.get((task, arm))
                if not agg:
                    continue
                if int(agg["n_completed"]) == 0:
                    lines.append(
                        f"| `{task}` | `{arm}` | `{agg['method_family']}` / `{agg['runtime_backend']}` | "
                        f"0/{agg['n_planned']} (pending) | — | — | — | — | — | — | — | — |"
                    )
                    continue
                lines.append(
                    f"| `{task}` | {agg['method_label']} | `{agg['method_family']}` / `{agg['runtime_backend']}` | "
                    f"{agg['n_completed']}/{agg['n_planned']} | "
                    f"{_fmt_pct(agg['sample_auc'])} | {_fmt_pct(agg['final_success'])} | "
                    f"{_fmt_pct(agg['final_strict_success'])} | "
                    f"{_fmt_pct(agg.get('final_gait_valid'))} | "
                    f"{_fmt_pct(agg.get('final_gait_strict'))} | "
                    f"{_fmt_pct(agg['final_survival'])} | "
                    f"{_fmt_return(agg)} | {_fmt_sps(agg['training_sps'])} |"
                )
        lines.append("")

    # Section 2.2: Continuous Physical Quality & Train-Only Wall-Clock Speedup vs PPO
    completed_aggs = [
        a for a in report.get("aggregates", []) if int(a.get("n_completed", 0)) > 0
    ]
    if completed_aggs:
        lines.extend(
            [
                "### Continuous Physical Quality & Train-Only Wall-Clock Speedup vs PPO",
                "",
                "| Task | DoF | Method | Vel XY Err (P90) | Mech Work (J/m) | Contact Slip | Hacking Gap | Fixed-Wall AUC | Train Wall to 80% (3x) | Sample Speedup | Wall Speedup |",
                "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for task in meta.get("tasks", []):
            for arm in arms:
                agg = agg_index.get((task, arm))
                if not agg or int(agg.get("n_completed", 0)) == 0:
                    continue
                vxy = (agg.get("vel_xy_err_clean") or {}).get("mean")
                vxy_p90 = (agg.get("vel_xy_err_p90_clean") or {}).get("mean")
                vxy_str = (
                    f"{_fmt_num(vxy, digits=3)} ({_fmt_num(vxy_p90, digits=3)})"
                    if vxy is not None and vxy_p90 is not None
                    else _fmt_num(vxy, digits=3)
                )
                jpm = (agg.get("mech_work_jpm_clean") or {}).get("mean")
                cslip = (agg.get("contact_slip_mps") or {}).get("mean")
                hgap = (agg.get("hacking_gap") or {}).get("mean")
                tw_stat = agg.get("train_wall_sec_to_80pct_3x")
                n_comp = int(agg.get("n_completed") or 0)
                n_hits = int((tw_stat or {}).get("n") or 0)
                tw_str = _fmt_sec(tw_stat)
                if n_comp > 0 and n_hits < n_comp:
                    tw_str = f"{tw_str} ({n_hits}/{n_comp})"
                lb = bool(agg.get("speedup_is_lower_bound"))
                s_sp = _fmt_speedup(agg.get("sample_speedup_vs_ppo"))
                w_sp = _fmt_speedup(agg.get("train_wall_speedup_vs_ppo"))
                if lb and s_sp != "—":
                    s_sp = f"≥{s_sp}"
                if lb and w_sp != "—":
                    w_sp = f"≥{w_sp}"
                lines.append(
                    f"| `{task}` | {agg.get('action_dim') or '—'} | {agg['method_label']} "
                    f"| {vxy_str} | {_fmt_num(jpm, digits=1)} | {_fmt_num(cslip, digits=3)} "
                    f"| {_fmt_pp(hgap)} | {_fmt_pct(agg.get('fixed_wall_time_auc'))} "
                    f"| {tw_str} | {s_sp} | {w_sp} |"
                )
        lines.append("")

    if pending_tasks:
        lines.extend(
            [
                "## 3. Pending Tasks & One-Command Resume",
                "",
                "The following tasks were not run in this snapshot (e.g., missing external USD/ActuatorNet assets in `DIFF_LOCO_ASSET_DIR`):",
                "",
                "- " + ", ".join(f"`{t}`" for t in pending_tasks),
                "",
                "Once `DIFF_LOCO_ASSET_DIR` contains the required assets, resume only the missing runs with:",
                "",
                "```bash",
                'export PYTHONPATH="$PWD/extensions/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"',
                "export DIFF_LOCO_ASSET_DIR=/path/to/locomotion_assets",
                "python -m scripts.benchmark.rl.diff_locomotion.experiments.plan "
                "v2_native --root outputs/diff_locomotion/v2 --reuse --execute",
                "python -m scripts.benchmark.rl.diff_locomotion.evaluation.contracts_export "
                "v2_native --root outputs/diff_locomotion/v2 --out-dir outputs/diff_locomotion/v2/report",
                "python -m scripts.benchmark.rl.diff_locomotion.evaluation.report_v2 "
                "--report-dir outputs/diff_locomotion/v2/report",
                "```",
                "",
            ]
        )

    lines.extend(
        [
            "## 4. Reproducibility Commands (PR #1493 + PR #1492 Native)",
            "",
            "```bash",
            'export PYTHONPATH="$PWD/extensions/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"',
            "python -m scripts.benchmark.rl.diff_locomotion.experiments.plan v2_local6 --root outputs/diff_locomotion/v2",
            "python -m scripts.benchmark.rl.diff_locomotion.experiments.compare v2_local6 --root outputs/diff_locomotion/v2 --reference ppo",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _collect_video_entries(
    report_dir: Path, *, inline_videos: bool = False
) -> list[dict[str, Any]]:
    """Discover rendered showcase videos under ``report_dir/{videos,posters,video_meta}``."""
    meta_dir = report_dir / "video_meta"
    vid_dir = report_dir / "videos"
    if not meta_dir.is_dir() or not vid_dir.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for mp in sorted(meta_dir.glob("*.json")):
        try:
            item = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        vfile = str(item.get("video_file", ""))
        vpath = vid_dir / vfile
        if not vfile or not vpath.is_file():
            continue
        pfile = str(item.get("poster_file", ""))
        ppath = report_dir / "posters" / pfile if pfile else None
        poster_ref = ""
        if ppath is not None and ppath.is_file():
            if inline_videos:
                mime = (
                    "image/jpeg"
                    if ppath.suffix.lower() in (".jpg", ".jpeg")
                    else "image/png"
                )
                poster_ref = f"data:{mime};base64," + base64.b64encode(
                    ppath.read_bytes()
                ).decode("ascii")
            else:
                poster_ref = f"posters/{pfile}"
        entries.append(
            {
                "name": str(item.get("name", mp.stem)),
                "task": str(item.get("task", "")),
                "method": str(item.get("method", "")),
                "label": str(item.get("label", mp.stem)),
                "seed": item.get("seed"),
                "video_rel": f"videos/{vfile}",
                "video_b64": (
                    base64.b64encode(vpath.read_bytes()).decode("ascii")
                    if inline_videos
                    else None
                ),
                "poster_rel": poster_ref,
                "falls": item.get("falls"),
                "eval_success": item.get("eval_success"),
                "mean_err_xy": item.get("mean_err_xy"),
                "mean_err_yaw": item.get("mean_err_yaw"),
                "eval_contact_slip_mps": item.get("eval_contact_slip_mps"),
                "eval_mech_work_jpm": item.get("eval_mech_work_jpm"),
                "video_kb": item.get("video_kb"),
            }
        )
    return entries


def render_html_report(
    report: dict[str, Any],
    *,
    inline_curves: dict[str, Any] | None = None,
    video_entries: list[dict[str, Any]] | None = None,
) -> str:
    """Render lightweight Spec v2.0 interactive HTML referencing external JSON payloads."""
    meta = report.get("metadata", {})
    proto = meta.get("protocol", {})
    rollups = _compute_method_rollups(report)
    task_batches: dict[str, str] = meta.get("task_batches", {})
    arms: list[str] = list(meta.get("arms", []))
    agg_index = {
        (a["task_id"], a["method_id"]): a for a in report.get("aggregates", [])
    }

    def esc(val: Any) -> str:
        return html.escape(str(val), quote=True)

    summary_cards = []
    for r in rollups:
        auc_txt = (
            f"{r['mean_sample_auc'] * 100:.2f}%"
            if r["mean_sample_auc"] is not None
            else "Pending"
        )
        fin_txt = (
            f"{r['mean_final_success'] * 100:.2f}%"
            if r["mean_final_success"] is not None
            else "—"
        )
        sps_txt = (
            f"{r['mean_sps'] / 1000.0:.1f}k sps" if r["mean_sps"] is not None else "—"
        )
        badge = (
            f"<span class='badge warn'>exploded {r['exploded_runs']}/{r['completed_runs']}</span>"
            if r["exploded_runs"] > 0
            else f"<span class='badge ok'>{r['completed_runs']} runs clean</span>"
        )
        summary_cards.append(
            f"<div class='card' id='card-method-{esc(r['method_id'])}'>"
            f"<div class='card-kicker'>{esc(r['method_family'])} · {esc(r['runtime_backend'])}</div>"
            f"<div class='card-title'>{esc(r['method_label'])}</div>"
            f"<div class='card-metric'>{esc(auc_txt)}</div>"
            f"<div class='card-sub'>Mean Sample AUC · Final {esc(fin_txt)} · {esc(sps_txt)}</div>"
            f"<div class='card-foot'>{badge}</div>"
            "</div>"
        )

    batch_sections = []
    for batch_key, batch_title in (
        ("batch1_implicit_pd", "Batch 1 — Implicit PD"),
        ("batch2_explicit_actuators", "Batch 2 — Explicit Differentiable Actuators"),
        ("other", "Other Tasks"),
    ):
        batch_tasks = [
            t
            for t in meta.get("tasks", [])
            if task_batches.get(t, "other") == batch_key
        ]
        if not batch_tasks:
            continue
        rows_html = []
        for task in batch_tasks:
            for idx, arm in enumerate(arms):
                agg = agg_index.get((task, arm))
                if not agg:
                    continue
                row_id = f"row-{batch_key}-{task}-{arm}"
                task_cell = (
                    f"<td rowspan='{len(arms)}' class='task-col' id='task-{esc(batch_key)}-{esc(task)}'><code>{esc(task)}</code></td>"
                    if idx == 0
                    else ""
                )
                if int(agg["n_completed"]) == 0:
                    rows_html.append(
                        f"<tr id='{esc(row_id)}' class='pending-row'>{task_cell}"
                        f"<td>{esc(agg['method_label'])}</td>"
                        f"<td><code>{esc(agg['method_family'])}</code> / <code>{esc(agg['runtime_backend'])}</code></td>"
                        f"<td class='num'>0/{esc(agg['n_planned'])}</td>"
                        "<td colspan='8' class='muted'>Pending execution / asset</td></tr>"
                    )
                else:
                    exp_cls = " exploded-row" if int(agg["n_exploded"]) > 0 else ""
                    rows_html.append(
                        f"<tr id='{esc(row_id)}' class='{exp_cls.strip()}'>{task_cell}"
                        f"<td>{esc(agg['method_label'])}</td>"
                        f"<td><code>{esc(agg['method_family'])}</code> / <code>{esc(agg['runtime_backend'])}</code></td>"
                        f"<td class='num'>{esc(agg['n_completed'])}/{esc(agg['n_planned'])}</td>"
                        f"<td class='num'>{esc(_fmt_pct(agg['sample_auc']))}</td>"
                        f"<td class='num'>{esc(_fmt_pct(agg['final_success']))}</td>"
                        f"<td class='num'>{esc(_fmt_pct(agg['final_strict_success']))}</td>"
                        f"<td class='num'>{esc(_fmt_pct(agg.get('final_gait_valid')))}</td>"
                        f"<td class='num'>{esc(_fmt_pct(agg.get('final_gait_strict')))}</td>"
                        f"<td class='num'>{esc(_fmt_pct(agg['final_survival']))}</td>"
                        f"<td class='num'>{esc(_fmt_return(agg))}</td>"
                        f"<td class='num'>{esc(_fmt_sps(agg['training_sps']))}</td></tr>"
                    )
        batch_sections.append(
            f"<section id='section-{esc(batch_key)}' class='panel'>"
            f"<h2>{esc(batch_title)}</h2>"
            "<div class='table-wrap'><table><thead><tr>"
            "<th>Task</th><th>Method</th><th>Family / Runtime</th><th>Runs</th>"
            "<th>Sample AUC</th><th>Final Success</th><th>Final Strict</th>"
            "<th>Gait Valid</th><th>Gait Strict</th>"
            "<th>Survival</th><th>Clean Return</th><th>Train SPS</th>"
            "</tr></thead><tbody>"
            + "".join(rows_html)
            + "</tbody></table></div></section>"
        )

    video_section_html = ""
    if video_entries:
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for v in video_entries:
            by_task[v["task"]].append(v)
        arm_rank = {a: i for i, a in enumerate(arms)}
        task_order = [t for t in meta.get("tasks", []) if t in by_task] + [
            t for t in sorted(by_task) if t not in set(meta.get("tasks", []))
        ]
        task_blocks = []
        for task in task_order:
            items = sorted(
                by_task[task],
                key=lambda x: (arm_rank.get(x["method"], 99), x["name"]),
            )
            cards = []
            for v in items:
                vid_id = f"vid-{v['name']}"
                poster_attr = (
                    f" poster='{esc(v['poster_rel'])}'" if v.get("poster_rel") else ""
                )
                falls = v.get("falls")
                fall_cls = "ok" if falls == 0 else "warn"
                pills = []
                if falls is not None:
                    pills.append(
                        f"<span class='badge {fall_cls}'>falls {esc(falls)}</span>"
                    )
                if v.get("eval_success") is not None:
                    pills.append(
                        f"<span class='vpill'>Eval {float(v['eval_success']) * 100:.1f}%</span>"
                    )
                if v.get("mean_err_xy") is not None:
                    pills.append(
                        f"<span class='vpill'>vXY {float(v['mean_err_xy']):.3f}</span>"
                    )
                if v.get("mean_err_yaw") is not None:
                    pills.append(
                        f"<span class='vpill'>wZ {float(v['mean_err_yaw']):.3f}</span>"
                    )
                if v.get("eval_contact_slip_mps") is not None:
                    pills.append(
                        f"<span class='vpill'>cSlip {float(v['eval_contact_slip_mps']):.3f}</span>"
                    )
                if v.get("eval_mech_work_jpm") is not None:
                    pills.append(
                        f"<span class='vpill'>{float(v['eval_mech_work_jpm']):.0f} J/m</span>"
                    )
                cards.append(
                    f"<div class='vcard' id='vcard-{esc(v['name'])}'>"
                    f"<div class='vcard-head'><strong>{esc(v['label'])}</strong>"
                    f"<span class='muted'><code>{esc(v['method'])}</code> · s{esc(v.get('seed', 11))}</span></div>"
                    f"<video id='{esc(vid_id)}' class='eval-video' data-task='{esc(task)}' "
                    f"controls playsinline muted loop preload='metadata'{poster_attr}>"
                    + (
                        f"<source data-inline-src='{esc(v['video_rel'])}' type='video/mp4' /></video>"
                        if v.get("video_b64")
                        else f"<source src='{esc(v['video_rel'])}' type='video/mp4' /></video>"
                    )
                    + f"<div class='vmeta'>{''.join(pills)}</div>"
                    "</div>"
                )
            task_blocks.append(
                f"<div class='vtask' id='vtask-{esc(task)}'>"
                f"<div class='vtask-bar'><h3><code>{esc(task)}</code></h3>"
                f"<div class='vtask-btns'>"
                f"<button type='button' class='vbtn' data-sync-toggle='{esc(task)}'>Play / Pause Both</button>"
                f"<button type='button' class='vbtn' data-sync-restart='{esc(task)}'>Restart Sync</button>"
                "</div></div>"
                f"<div class='vgrid'>{''.join(cards)}</div></div>"
            )
        video_section_html = (
            "<section class='panel' id='section-videos'>"
            "<h2>Evaluation Videos (20s FastRT 3D Showcase · Matched 4-Phase Velocity Commands)</h2>"
            "<p class='muted' style='margin:0 0 14px;font-size:13px;'>"
            "Blue arrow = commanded velocity, orange arrow = actual velocity. "
            "Use <em>Play / Pause Both</em> to compare policies side-by-side in sync.</p>"
            + "".join(task_blocks)
            + "</section>"
        )

    inline_curves_js = (
        json.dumps(inline_curves, separators=(",", ":"), ensure_ascii=False).replace(
            "</", "<\\/"
        )
        if inline_curves is not None
        else "null"
    )
    inline_videos_js = json.dumps(
        {
            v["video_rel"]: v["video_b64"]
            for v in (video_entries or [])
            if v.get("video_b64")
        },
        separators=(",", ":"),
    )

    rliable_html = ""
    rl_sum = meta.get("rliable_summary") or {}
    dof_groups = rl_sum.get("by_dof_group") or {}
    if dof_groups:
        dof_rows = []
        for grp_key, grp_data in dof_groups.items():
            grp_label = grp_data.get("label", grp_key)
            m_map = grp_data.get("methods") or {}
            for arm in arms:
                st = m_map.get(arm)
                if not st:
                    continue
                label = meta.get("method_labels", {}).get(arm, arm)
                sa = st.get("sample_auc_mean")
                gs = st.get("gait_strict_mean")
                psa = (st.get("prob_imp_sample_auc") or {}).get("prob")
                pgs = (st.get("prob_imp_gait_strict") or {}).get("prob")
                dof_rows.append(
                    f"<tr id='dof-{esc(grp_key)}-{esc(arm)}'>"
                    f"<td>{esc(grp_label)}</td><td>{esc(label)}</td>"
                    f"<td class='num'>{esc(int(st.get('num_tasks', 0)))}</td>"
                    f"<td class='num'>{esc(f'{sa * 100:.2f}%' if sa is not None else '—')}</td>"
                    f"<td class='num'>{esc(f'{gs * 100:.2f}%' if gs is not None else '—')}</td>"
                    f"<td class='num'>{esc(_fmt_pp(st.get('hacking_gap_mean')))}</td>"
                    f"<td class='num'>{esc(f'{psa * 100:.1f}%' if psa is not None else '—')}</td>"
                    f"<td class='num'>{esc(f'{pgs * 100:.1f}%' if pgs is not None else '—')}</td>"
                    "</tr>"
                )
        rliable_html = (
            "<section id='section-dof-scaling' class='panel'>"
            "<h2>Action-Dimension Scaling &amp; rliable Summary (DoF Breakdown)</h2>"
            "<div class='table-wrap'><table><thead><tr>"
            "<th>Action DoF Group</th><th>Method</th><th>Tasks</th>"
            "<th>Sample AUC</th><th>Gait-Strict</th><th>Hacking Gap</th>"
            "<th>P(Sample AUC &gt; PPO)</th><th>P(Gait-Strict &gt; PPO)</th>"
            "</tr></thead><tbody>"
            + "".join(dof_rows)
            + "</tbody></table></div></section>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>EmbodiChain Differentiable Locomotion Benchmark — Spec v2.0</title>
  <style>
    :root {{ --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --ok:#3fb950; --warn:#d29922; }}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
    header {{ padding:28px 32px; border-bottom:1px solid var(--border); background:#11161d; }}
    h1 {{ margin:0 0 8px; font-size:24px; }}
    .meta {{ color:var(--muted); font-size:13px; display:flex; flex-wrap:wrap; gap:14px; }}
    main {{ max-width:1360px; margin:0 auto; padding:24px 32px 64px; }}
    .banner {{ background:#132030; border:1px solid #1f6feb66; border-radius:10px; padding:14px 18px; margin-bottom:20px; font-size:13px; }}
    .cards {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:16px; margin-bottom:24px; }}
    .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px 18px; }}
    .card-kicker {{ color:var(--accent); font-size:11px; text-transform:uppercase; letter-spacing:0.06em; }}
    .card-title {{ font-weight:600; font-size:15px; margin:4px 0 8px; }}
    .card-metric {{ font-size:28px; font-weight:700; }}
    .card-sub {{ color:var(--muted); font-size:12px; margin-top:4px; }}
    .card-foot {{ margin-top:10px; }}
    .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; }}
    .badge.ok {{ background:#23863633; color:var(--ok); border:1px solid #23863688; }}
    .badge.warn {{ background:#9e6a0333; color:var(--warn); border:1px solid #9e6a0388; }}
    .panel {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:18px 20px; margin-bottom:22px; }}
    .panel h2 {{ margin:0 0 12px; font-size:17px; }}
    .table-wrap {{ overflow-x:auto; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    th, td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; vertical-align:top; }}
    th {{ color:var(--muted); font-weight:600; white-space:nowrap; }}
    td.num {{ text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }}
    .task-col {{ font-weight:600; background:#12171f; }}
    .pending-row {{ opacity:0.65; }}
    .exploded-row td {{ background:#3d240022; }}
    .muted {{ color:var(--muted); }}
    .controls {{ display:flex; gap:12px; align-items:center; margin-bottom:12px; flex-wrap:wrap; }}
    select {{ background:#0d1117; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; }}
    svg.chart {{ width:100%; height:320px; background:#0d1117; border:1px solid var(--border); border-radius:8px; }}
    .downloads {{ margin-top:10px; font-size:13px; display:flex; gap:16px; }}
    a {{ color:var(--accent); text-decoration:none; }}
    a:hover {{ text-decoration:underline; }}
    code {{ background:#0d1117; padding:1px 5px; border-radius:4px; font-size:12px; }}
    .vtask {{ border-top:1px solid var(--border); padding-top:16px; margin-top:16px; }}
    .vtask:first-of-type {{ border-top:none; padding-top:0; margin-top:0; }}
    .vtask-bar {{ display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:10px; flex-wrap:wrap; }}
    .vtask-bar h3 {{ margin:0; font-size:15px; }}
    .vtask-btns {{ display:flex; gap:8px; }}
    .vbtn {{ background:#21262d; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:4px 10px; font-size:12px; cursor:pointer; }}
    .vbtn:hover {{ border-color:var(--accent); color:var(--accent); }}
    .vgrid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(360px, 1fr)); gap:14px; }}
    .vcard {{ background:#0d1117; border:1px solid var(--border); border-radius:10px; padding:10px 12px; }}
    .vcard-head {{ display:flex; justify-content:space-between; align-items:center; gap:8px; font-size:13px; margin-bottom:8px; }}
    .eval-video {{ width:100%; border-radius:6px; background:#000; display:block; aspect-ratio:16/9; }}
    .vmeta {{ display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; align-items:center; }}
    .vpill {{ background:#161b22; border:1px solid var(--border); border-radius:999px; padding:1px 8px; font-size:11px; color:var(--muted); font-variant-numeric:tabular-nums; }}
  </style>
</head>
<body>
  <header id="report-header">
    <h1>EmbodiChain Differentiable Locomotion Benchmark — Spec v2.0</h1>
    <div class="meta">
      <span>Suite: <code>{esc(report.get('suite_id'))}</code></span>
      <span>Contracts Schema: <code>v{esc(report.get('schema_version', '1.0'))}</code></span>
      <span>Budget: <code>B={esc(proto.get('num_envs', 4096))}</code> · <code>{esc(proto.get('total_steps', 41287680))}</code> steps</span>
      <span>Reward: <code>{esc(proto.get('reward_mode', 'diff_smooth_v2'))}</code></span>
      <span>Generated: <code>{esc(report.get('created_at'))}</code></span>
    </div>
    <div class="downloads">
      <a href="REPORT-v2.0-differentiable-locomotion-benchmark.md" download>Download Synchronized Markdown Report</a>
      <a href="results.json" download>Download Contracts JSON (results.json)</a>
      <a href="curves.json" download>Download Learning Curves JSON (curves.json)</a>
    </div>
  </header>
  <main>
    <div class="banner" id="methodology-banner">
      <strong>Unified Spec v2.0 Methodology:</strong> EmbodiChain-native algorithms only
      (<code>PPO</code>, PR #1493 <code>CG-SHAC</code>, PR #1492+#1493 <code>SHAC-BNG</code>, PR #1493 <code>HybridAPG</code>),
      separated cleanly by <code>MethodFamily</code> &times; <code>RuntimeBackend</code>.
      All <code>&plusmn;</code> values use <strong>sample standard deviation (ddof=1)</strong>;
      physics blow-ups (<code>|return| &gt; 1e5</code> or <code>vel_xy_err &gt; 100</code>) are tagged
      <code>exploded (k/n)</code> and summarized by clean median.
    </div>
    <div class="cards" id="executive-cards">{"".join(summary_cards)}</div>
    <section class="panel" id="section-curves">
      <h2>Learning Curves (Loaded Externally from <code>curves.json</code>)</h2>
      <div class="controls">
        <label for="curve-task-select">Task:</label>
        <select id="curve-task-select"></select>
        <label for="curve-metric-select">Metric:</label>
        <select id="curve-metric-select">
          <option value="eval_success">Tracking Success</option>
          <option value="eval_strict_success">Strict Tracking Success</option>
          <option value="eval_gait_strict_success">Gait-Strict Success</option>
          <option value="eval_gait_valid_rate">Gait Valid Rate</option>
          <option value="eval_survival_rate">Survival Rate</option>
        </select>
        <label for="curve-x-select">X-Axis:</label>
        <select id="curve-x-select">
          <option value="env_steps">Environment Steps</option>
          <option value="train_wall_sec">Training Wall Time (s)</option>
        </select>
      </div>
      <svg id="learning-curve-svg" class="chart" viewBox="0 0 960 320"></svg>
      <div id="curve-legend" class="meta" style="margin-top:8px;"></div>
    </section>
    {rliable_html}
    {"".join(batch_sections)}
    {video_section_html}
  </main>
  <script>
    const INLINE_CURVES = {inline_curves_js};
    const INLINE_VIDEOS = {inline_videos_js};
    const COLORS = {{ ppo: "#8b949e", cg_shac: "#58a6ff", shac_bng: "#3fb950", hybrid_apg: "#d2a8ff" }};
    async function boot() {{
      const svg = document.getElementById("learning-curve-svg");
      const taskSel = document.getElementById("curve-task-select");
      const metricSel = document.getElementById("curve-metric-select");
      const xSel = document.getElementById("curve-x-select");
      const legend = document.getElementById("curve-legend");
      let payload = INLINE_CURVES;
      if (!payload) {{
        try {{
          const res = await fetch("curves.json");
          payload = await res.json();
        }} catch (err) {{
          legend.textContent = "Serve this directory via HTTP (e.g. python -m http.server) to inspect curves.json.";
          return;
        }}
      }}
      const curves = (payload.curves || []).filter(c => (c.points || []).length > 0);
      const tasks = [...new Set(curves.map(c => c.task))];
      if (!tasks.length) {{
        legend.textContent = "No completed curve points available yet.";
        return;
      }}
      tasks.forEach(t => {{
        const opt = document.createElement("option");
        opt.value = t; opt.textContent = t;
        taskSel.appendChild(opt);
      }});
      function draw() {{
        const task = taskSel.value, yKey = metricSel.value, xKey = xSel.value;
        const rows = curves.filter(c => c.task === task);
        const byArm = new Map();
        rows.forEach(r => {{
          if (!byArm.has(r.arm)) byArm.set(r.arm, []);
          byArm.get(r.arm).push(r.points);
        }});
        const W = 960, H = 320, padL = 56, padR = 20, padT = 18, padB = 34;
        const allPts = rows.flatMap(r => r.points);
        const maxX = Math.max(1, ...allPts.map(p => Number(p[xKey] || 0)));
        const sx = x => padL + (x / maxX) * (W - padL - padR);
        const sy = y => H - padB - Math.max(0, Math.min(1, y)) * (H - padT - padB);
        let out = `<line x1="${{padL}}" y1="${{H-padB}}" x2="${{W-padR}}" y2="${{H-padB}}" stroke="#30363d"/>`;
        out += `<line x1="${{padL}}" y1="${{padT}}" x2="${{padL}}" y2="${{H-padB}}" stroke="#30363d"/>`;
        [0, 0.25, 0.5, 0.75, 1.0].forEach(g => {{
          const y = sy(g);
          out += `<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#21262d" stroke-dasharray="3,3"/>`;
          out += `<text x="${{padL-8}}" y="${{y+4}}" fill="#8b949e" font-size="11" text-anchor="end">${{Math.round(g*100)}}%</text>`;
        }});
        legend.innerHTML = "";
        byArm.forEach((seedLists, arm) => {{
          const validLists = seedLists.map(pts => pts.filter(p => p[yKey] !== undefined && p[yKey] !== null)).filter(pts => pts.length > 0);
          if (!validLists.length) return;
          const color = COLORS[arm] || "#f0883e";
          validLists.forEach(pts => {{
            const d = pts.map((p, i) => `${{i ? "L" : "M"}}${{sx(p[xKey]).toFixed(1)}},${{sy(p[yKey]).toFixed(1)}}`).join(" ");
            out += `<path d="${{d}}" fill="none" stroke="${{color}}" stroke-opacity="0.32" stroke-width="1.3"/>`;
          }});
          const minLen = Math.min(...validLists.map(p => p.length));
          const meanPts = [];
          for (let i = 0; i < minLen; i++) {{
            const xm = validLists.reduce((a, p) => a + p[i][xKey], 0) / validLists.length;
            const ym = validLists.reduce((a, p) => a + p[i][yKey], 0) / validLists.length;
            meanPts.push([xm, ym]);
          }}
          const dm = meanPts.map((p, i) => `${{i ? "L" : "M"}}${{sx(p[0]).toFixed(1)}},${{sy(p[1]).toFixed(1)}}`).join(" ");
          out += `<path d="${{dm}}" fill="none" stroke="${{color}}" stroke-width="2.6"/>`;
          const item = document.createElement("span");
          item.innerHTML = `<span style="display:inline-block;width:10px;height:10px;background:${{color}};border-radius:2px;margin-right:5px;"></span>${{arm}} (${{validLists.length}} seeds)`;
          legend.appendChild(item);
        }});
        svg.innerHTML = out;
      }}
      taskSel.onchange = metricSel.onchange = xSel.onchange = draw;
      draw();
    }}
    document.addEventListener("click", ev => {{
      const tBtn = ev.target.closest("[data-sync-toggle]");
      if (tBtn) {{
        const task = tBtn.getAttribute("data-sync-toggle");
        const vids = [...document.querySelectorAll(`video.eval-video[data-task="${{task}}"]`)];
        const anyPaused = vids.some(v => v.paused);
        vids.forEach(v => {{ if (anyPaused) v.play().catch(() => {{}}); else v.pause(); }});
      }}
      const rBtn = ev.target.closest("[data-sync-restart]");
      if (rBtn) {{
        const task = rBtn.getAttribute("data-sync-restart");
        const vids = [...document.querySelectorAll(`video.eval-video[data-task="${{task}}"]`)];
        vids.forEach(v => {{ v.currentTime = 0; v.play().catch(() => {{}}); }});
      }}
    }});
    function hydrateInlineVideos() {{
      document.querySelectorAll("video.eval-video").forEach(v => {{
        const srcEl = v.querySelector("source[data-inline-src]");
        if (!srcEl) return;
        const key = srcEl.getAttribute("data-inline-src");
        const b64 = INLINE_VIDEOS[key];
        if (!b64) return;
        const bin = atob(b64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        const blob = new Blob([bytes], {{ type: "video/mp4" }});
        const url = URL.createObjectURL(blob);
        srcEl.setAttribute("src", url);
        v.src = url;
        v.load();
      }});
    }}
    hydrateInlineVideos();
    boot();
  </script>
</body>
</html>
"""


def build_v2_report(
    report_dir: Path, *, inline_curves: bool = False, inline_videos: bool = False
) -> tuple[Path, Path]:
    """Read ``results.json`` in ``report_dir`` and emit synchronized HTML and Markdown."""
    results_path = report_dir / "results.json"
    report = json.loads(results_path.read_text(encoding="utf-8"))
    curves_payload = None
    if inline_curves:
        curves_path = report_dir / "curves.json"
        if curves_path.is_file():
            curves_payload = json.loads(curves_path.read_text(encoding="utf-8"))
    video_entries = _collect_video_entries(report_dir, inline_videos=inline_videos)
    md_path = report_dir / "REPORT-v2.0-differentiable-locomotion-benchmark.md"
    html_path = report_dir / "index.html"
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    html_path.write_text(
        render_html_report(
            report, inline_curves=curves_payload, video_entries=video_entries
        ),
        encoding="utf-8",
    )
    return html_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument(
        "--inline-curves",
        action="store_true",
        default=False,
        help="Embed curves.json fallback inline so index.html works directly via file://.",
    )
    parser.add_argument(
        "--inline-videos",
        action="store_true",
        default=False,
        help="Embed showcase MP4 videos and poster frames inline as a single self-contained HTML.",
    )
    args = parser.parse_args()
    html_path, md_path = build_v2_report(
        args.report_dir,
        inline_curves=bool(args.inline_curves),
        inline_videos=bool(args.inline_videos),
    )
    print(f"Wrote HTML report: {html_path}\nWrote Markdown report: {md_path}")


if __name__ == "__main__":
    main()
