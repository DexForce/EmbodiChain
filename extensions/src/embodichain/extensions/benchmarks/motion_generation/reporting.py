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

"""Flat metric aggregation, Markdown/JSON reporting, and baseline regression diffing."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .config import MethodSpec, stable_config_sha256
from .contracts import BenchmarkReport, CaseOutcome, MethodSummary

__all__ = [
    "compare_reports",
    "format_markdown_report",
    "summarize_method_outcomes",
    "write_benchmark_artifacts",
]


def _mean(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(v)]
    return sum(clean) / len(clean) if clean else None


def _min_val(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(v)]
    return min(clean) if clean else None


def _percentile(values: Sequence[float | None], q: float) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(v)]
    return (
        float(np.percentile(np.asarray(clean, dtype=np.float64), q)) if clean else None
    )


def _timed_limits_rate(rows: Sequence[CaseOutcome]) -> float | None:
    timed = [r for r in rows if r.timing_is_solved and r.limits_satisfied is not None]
    return sum(1 for r in timed if r.limits_satisfied) / len(timed) if timed else None


def _env_checked_rows(rows: Sequence[CaseOutcome]) -> list[CaseOutcome]:
    return [
        r
        for r in rows
        if bool(
            getattr(r, "env_collision_checked", False)
            or r.min_env_clearance_mm is not None
        )
    ]


def _tier_reachable_pass(
    r: CaseOutcome,
    *,
    pos_mm: float,
    rot_deg: float,
    joint_rad: float,
    stop_vel_rad_s: float,
) -> bool:
    if not r.reachable_target or r.reported_unreachable:
        return False
    if not r.self_collision_free or not r.env_collision_free:
        return False
    if r.limits_satisfied is False:
        return False
    if r.hold_checked:
        # The hold window includes the terminal sample. Re-score all required
        # modalities and speed instead of reusing the suite's hold verdict.
        if not r.hold_duration_covered:
            return False
        pos = r.hold_max_pos_err_mm
        rot = r.hold_max_rot_err_deg
        joint = r.hold_max_joint_err_rad
        speed = r.hold_max_speed_rad_s
    else:
        pos = r.final_pos_err_mm
        rot = r.final_rot_err_deg
        joint = r.final_joint_err_rad
        speed = r.final_speed_rad_s
    return (
        (pos is not None or rot is not None or joint is not None)
        and (pos is None or pos <= pos_mm)
        and (rot is None or rot <= rot_deg)
        and (joint is None or joint <= joint_rad)
        and (not r.timing_is_solved or (speed is not None and speed <= stop_vel_rad_s))
    )


def _precision_stats(reach_rows: Sequence[CaseOutcome]) -> dict[str, float | None]:
    """Use the same precision thresholds for each slice and the complete method."""

    def tier_rate(
        pos_mm: float, rot_rad: float, joint_rad: float, speed: float
    ) -> float | None:
        if not reach_rows:
            return None
        rot_deg = math.degrees(rot_rad)
        return sum(
            _tier_reachable_pass(
                r,
                pos_mm=pos_mm,
                rot_deg=rot_deg,
                joint_rad=joint_rad,
                stop_vel_rad_s=speed,
            )
            for r in reach_rows
        ) / len(reach_rows)

    pos = [r.final_pos_err_mm for r in reach_rows]
    rot = [r.final_rot_err_deg for r in reach_rows]
    return {
        "median_final_pos_err_mm": _percentile(pos, 50),
        "p95_final_pos_err_mm": _percentile(pos, 95),
        "median_final_rot_err_deg": _percentile(rot, 50),
        "p95_final_rot_err_deg": _percentile(rot, 95),
        "tier_10mm_rate": tier_rate(10.0, 0.10, 0.01, 0.05),
        "tier_5mm_rate": tier_rate(5.0, 0.05, 0.01, 0.025),
        "tier_2mm_rate": tier_rate(2.0, 0.02, 0.005, 0.025),
    }


def _slice_stats(rows: Sequence[CaseOutcome]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"num_rows": 0, "success_rate": 0.0}
    reach_rows = [r for r in rows if r.reachable_target]
    unreach_rows = [r for r in rows if not r.reachable_target]
    hold_rows = [r for r in rows if r.hold_checked and r.hold_stable is not None]
    env_rows = _env_checked_rows(rows)
    return {
        "num_rows": n,
        "success_rate": sum(1 for r in rows if r.success) / n,
        "goals_reached_rate": (
            sum(1 for r in reach_rows if r.goals_reached) / len(reach_rows)
            if reach_rows
            else None
        ),
        "limits_satisfied_rate": _timed_limits_rate(rows),
        "self_collision_free_rate": sum(1 for r in rows if r.self_collision_free) / n,
        "env_checked_rows": len(env_rows),
        "env_collision_free_rate": (
            sum(1 for r in env_rows if r.env_collision_free) / len(env_rows)
            if env_rows
            else None
        ),
        "hold_stable_rate": (
            sum(1 for r in hold_rows if r.hold_stable) / len(hold_rows)
            if hold_rows
            else None
        ),
        "unreachable_rejection_rate": (
            sum(1 for r in unreach_rows if r.success) / len(unreach_rows)
            if unreach_rows
            else None
        ),
        "mean_duration_s": _mean(
            [r.trajectory_duration_s for r in reach_rows if r.goals_reached]
        ),
        "mean_final_pos_err_mm": _mean([r.final_pos_err_mm for r in reach_rows]),
        **_precision_stats(reach_rows),
        "mean_tcp_excursion_mm": _mean([r.tcp_excursion_mm for r in rows]),
    }


def summarize_method_outcomes(
    suite_name: str,
    robot_id: str,
    spec: MethodSpec,
    outcomes: Sequence[CaseOutcome],
    *,
    available: bool = True,
    unavailable_reason: str | None = None,
    corpus_sha256: str | None = None,
    execution_protocol_sha256: str | None = None,
    execution_protocol: dict[str, Any] | None = None,
    all_step_latencies_ms: Sequence[float] | None = None,
) -> MethodSummary:
    """Aggregate flat ``CaseOutcome`` records into a ``MethodSummary``."""
    if not available or not outcomes:
        return MethodSummary(
            suite_name=suite_name,
            robot_id=robot_id,
            method_id=spec.id,
            mode=spec.mode,
            role=spec.role,
            available=available,
            unavailable_reason=unavailable_reason,
            num_rows=0,
            success_rate=0.0,
            reachable_goal_rate=0.0,
            limits_satisfied_rate=None,
            self_collision_free_rate=0.0,
            env_collision_free_rate=None,
            hold_stable_rate=None,
            unreachable_rejection_rate=None,
            mean_final_pos_err_mm=None,
            mean_final_rot_err_deg=None,
            mean_duration_s=None,
            mean_path_length_rad=None,
            min_self_clearance_mm=None,
            min_env_clearance_mm=None,
            mean_plan_latency_ms=None,
            mean_step_p50_ms=None,
            mean_step_p99_ms=None,
            corpus_sha256=corpus_sha256,
            execution_protocol_sha256=execution_protocol_sha256,
            execution_protocol=execution_protocol,
            params=dict(spec.params),
            env_checked_rows=0,
        )

    n = len(outcomes)
    reach_rows = [r for r in outcomes if r.reachable_target]
    succ_reach = [r for r in reach_rows if r.goals_reached]
    unreach_rows = [r for r in outcomes if not r.reachable_target]
    hold_rows = [r for r in outcomes if r.hold_checked and r.hold_stable is not None]
    env_rows = _env_checked_rows(outcomes)

    by_track_groups: dict[str, list[CaseOutcome]] = defaultdict(list)
    by_scale_groups: dict[str, list[CaseOutcome]] = defaultdict(list)
    for r in outcomes:
        by_track_groups[r.track].append(r)
        if r.track == "tight_limits":
            by_scale_groups[r.limit_scale].append(r)

    eval_slice_sha = stable_config_sha256(
        sorted((r.case_id, r.row_index) for r in outcomes)
    )

    if all_step_latencies_ms is not None and len(all_step_latencies_ms) > 0:
        step_p50 = _percentile(all_step_latencies_ms, 50)
        step_p99 = _percentile(all_step_latencies_ms, 99)
    else:
        step_p50 = _mean([r.step_p50_ms for r in outcomes])
        step_p99 = _mean([r.step_p99_ms for r in outcomes])

    return MethodSummary(
        suite_name=suite_name,
        robot_id=robot_id,
        method_id=spec.id,
        mode=spec.mode,
        role=spec.role,
        available=True,
        unavailable_reason=None,
        num_rows=n,
        success_rate=sum(1 for r in outcomes if r.success) / n,
        reachable_goal_rate=(
            sum(1 for r in reach_rows if r.goals_reached and r.terminal_held)
            / len(reach_rows)
            if reach_rows
            else 0.0
        ),
        limits_satisfied_rate=_timed_limits_rate(outcomes),
        self_collision_free_rate=sum(1 for r in outcomes if r.self_collision_free) / n,
        env_collision_free_rate=(
            sum(1 for r in env_rows if r.env_collision_free) / len(env_rows)
            if env_rows
            else None
        ),
        hold_stable_rate=(
            sum(1 for r in hold_rows if r.hold_stable) / len(hold_rows)
            if hold_rows
            else None
        ),
        unreachable_rejection_rate=(
            sum(1 for r in unreach_rows if r.success) / len(unreach_rows)
            if unreach_rows
            else None
        ),
        mean_final_pos_err_mm=_mean([r.final_pos_err_mm for r in reach_rows]),
        mean_final_rot_err_deg=_mean([r.final_rot_err_deg for r in reach_rows]),
        mean_duration_s=_mean([r.trajectory_duration_s for r in succ_reach]),
        mean_path_length_rad=_mean([r.path_length_rad for r in succ_reach]),
        min_self_clearance_mm=_min_val([r.min_self_clearance_mm for r in outcomes]),
        min_env_clearance_mm=(
            _min_val([r.min_env_clearance_mm for r in env_rows]) if env_rows else None
        ),
        mean_plan_latency_ms=_mean([r.plan_latency_ms for r in outcomes]),
        mean_step_p50_ms=step_p50,
        mean_step_p99_ms=step_p99,
        by_track={k: _slice_stats(v) for k, v in sorted(by_track_groups.items())},
        by_limit_scale={k: _slice_stats(v) for k, v in sorted(by_scale_groups.items())},
        evaluated_cases_sha256=eval_slice_sha,
        corpus_sha256=corpus_sha256,
        execution_protocol_sha256=execution_protocol_sha256,
        execution_protocol=execution_protocol,
        params=dict(spec.params),
        env_checked_rows=len(env_rows),
        **_precision_stats(reach_rows),
    )


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100.0:5.1f}%" if val is not None else "  N/A "


def _fmt_num(val: float | None, digits: int = 2) -> str:
    return f"{val:.{digits}f}" if val is not None else "N/A"


def format_markdown_report(report: BenchmarkReport) -> str:
    """Render a concise Markdown summary covering Offline Planning and Online Reactive results."""
    lines = [
        "# Motion Generation Benchmark Report",
        "",
        f"- **Device**: `{report.device}`",
        f"- **Suites**: `{', '.join(report.suite_names)}`",
        f"- **Total Evaluated Rows**: `{len(report.outcomes)}`",
        "",
        "## Overall Method Comparison",
        "",
        "| Suite | Robot | Method | Mode | Rows | Success | Goal+Hold | Limits OK | Self-Free | Env-Free | Hold | Unreach | Duration (s) | Min Clear (mm) | Latency (ms) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report.summaries:
        if not s.available:
            lines.append(
                f"| `{s.suite_name}` | `{s.robot_id}` | `{s.method_id}` | `{s.mode}` | 0 | SKIPPED | - | - | - | - | - | - | - | - | {s.unavailable_reason or 'unavailable'} |"
            )
            continue
        lat = (
            f"{s.mean_plan_latency_ms:.1f} (plan/batch)"
            if s.mode == "offline" and s.mean_plan_latency_ms is not None
            else (
                f"{s.mean_step_p50_ms:.2f} (p50/step)"
                if s.mean_step_p50_ms is not None
                else "N/A"
            )
        )
        env_cell = (
            f"{_fmt_pct(s.env_collision_free_rate)} ({s.env_checked_rows})"
            if s.env_collision_free_rate is not None
            else "N/A"
        )
        lines.append(
            f"| `{s.suite_name}` | `{s.robot_id}` | `{s.method_id}` | `{s.mode}` | {s.num_rows} "
            f"| {_fmt_pct(s.success_rate)} | {_fmt_pct(s.reachable_goal_rate)} "
            f"| {_fmt_pct(s.limits_satisfied_rate)} | {_fmt_pct(s.self_collision_free_rate)} | {env_cell} "
            f"| {_fmt_pct(s.hold_stable_rate)} | {_fmt_pct(s.unreachable_rejection_rate)} "
            f"| {_fmt_num(s.mean_duration_s, 3)} | {_fmt_num(s.min_self_clearance_mm, 1)} | {lat} |"
        )

    active = [s for s in report.summaries if s.available and s.num_rows > 0]
    if active:
        lines.extend(["", "## Track Breakdown (`Success Rate`)", ""])
        all_tracks = sorted({t for s in active for t in s.by_track})
        header = (
            "| Suite | Method | Mode | "
            + " | ".join(f"`{t}`" for t in all_tracks)
            + " |"
        )
        sep = "|---|---|---|" + "|".join("---:" for _ in all_tracks) + "|"
        lines.extend([header, sep])
        for s in active:
            cells = [
                _fmt_pct(s.by_track[t]["success_rate"]) if t in s.by_track else "N/A"
                for t in all_tracks
            ]
            lines.append(
                f"| `{s.suite_name}` | `{s.method_id}` | `{s.mode}` | "
                + " | ".join(cells)
                + " |"
            )

    scale_summaries = [s for s in active if s.by_limit_scale]
    if scale_summaries:
        lines.extend(["", "## Tightened Motion-Limit Generalization (Paired)", ""])
        all_scales = sorted({sc for s in scale_summaries for sc in s.by_limit_scale})
        header = (
            "| Suite | Method | Mode | "
            + " | ".join(f"`{sc}`" for sc in all_scales)
            + " |"
        )
        sep = "|---|---|---|" + "|".join("---:" for _ in all_scales) + "|"
        lines.extend([header, sep])
        for s in scale_summaries:
            cells = [
                (
                    _fmt_pct(s.by_limit_scale[sc]["success_rate"])
                    if sc in s.by_limit_scale
                    else "N/A"
                )
                for sc in all_scales
            ]
            lines.append(
                f"| `{s.suite_name}` | `{s.method_id}` | `{s.mode}` | "
                + " | ".join(cells)
                + " |"
            )
    if active:
        lines.extend(
            [
                "",
                "## Terminal Precision Tiers & Error Percentiles (Reachable Rows)",
                "",
                "| Suite | Method | Mode | Tier 10mm/0.1rad | Tier 5mm/0.05rad | Tier 2mm/0.02rad | Pos P50 / P95 (mm) | Rot P50 / P95 (deg) |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for s in active:
            pos_str = f"{_fmt_num(s.median_final_pos_err_mm, 2)} / {_fmt_num(s.p95_final_pos_err_mm, 2)}"
            rot_str = f"{_fmt_num(s.median_final_rot_err_deg, 2)} / {_fmt_num(s.p95_final_rot_err_deg, 2)}"
            lines.append(
                f"| `{s.suite_name}` | `{s.method_id}` | `{s.mode}` "
                f"| {_fmt_pct(s.tier_10mm_rate)} | {_fmt_pct(s.tier_5mm_rate)} | {_fmt_pct(s.tier_2mm_rate)} "
                f"| {pos_str} | {rot_str} |"
            )

    lines.append("")
    return "\n".join(lines)


def write_benchmark_artifacts(report: BenchmarkReport, output_dir: Path) -> None:
    """Write ``summary.json``, ``outcomes.jsonl``, and ``report.md`` to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(report.to_summary_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "outcomes.jsonl").open("w", encoding="utf-8") as fh:
        for row in report.outcomes:
            fh.write(json.dumps(row.to_dict(), sort_keys=True) + "\n")
    (output_dir / "report.md").write_text(
        format_markdown_report(report), encoding="utf-8"
    )


def compare_reports(
    candidate_summary: dict[str, Any],
    reference_summary: dict[str, Any],
) -> dict[str, Any]:
    """Compute paired metric deltas across matching ``(suite_name, method_id, mode)`` entries."""
    cand_digests = candidate_summary.get("corpus_digests", {})
    ref_digests = reference_summary.get("corpus_digests", {})
    ref_map = {
        (s["suite_name"], s["method_id"], s["mode"]): s
        for s in reference_summary.get("summaries", ())
        if s.get("available")
    }

    deltas: list[dict[str, Any]] = []
    for cand in candidate_summary.get("summaries", ()):
        if not cand.get("available"):
            continue
        key = (cand["suite_name"], cand["method_id"], cand["mode"])
        ref = ref_map.get(key)
        if ref is None:
            continue
        suite_name = cand["suite_name"]
        suite_digest_ok = (
            cand.get("corpus_sha256") == ref.get("corpus_sha256")
            if (
                cand.get("corpus_sha256") is not None
                and ref.get("corpus_sha256") is not None
            )
            else (cand_digests.get(suite_name) == ref_digests.get(suite_name))
        )
        slice_ok = (cand.get("num_rows") == ref.get("num_rows")) and (
            (cand.get("evaluated_cases_sha256") == ref.get("evaluated_cases_sha256"))
            if (
                cand.get("evaluated_cases_sha256") is not None
                and ref.get("evaluated_cases_sha256") is not None
            )
            else (
                sorted(cand.get("by_track", {}).keys())
                == sorted(ref.get("by_track", {}).keys())
            )
        )
        corpus_match = bool(suite_digest_ok and slice_ok)
        cand_proto = cand.get("execution_protocol_sha256")
        ref_proto = ref.get("execution_protocol_sha256")
        protocol_match = (
            (cand_proto == ref_proto)
            if (cand_proto is not None and ref_proto is not None)
            else True
        )
        comparable = bool(corpus_match and protocol_match)
        deltas.append(
            {
                "suite_name": suite_name,
                "method_id": cand["method_id"],
                "mode": cand["mode"],
                "corpus_match": corpus_match,
                "protocol_match": protocol_match,
                "comparable": comparable,
                "success_rate_delta": cand["success_rate"] - ref["success_rate"],
                "reachable_goal_rate_delta": cand["reachable_goal_rate"]
                - ref["reachable_goal_rate"],
                "limits_satisfied_rate_delta": (
                    cand["limits_satisfied_rate"] - ref["limits_satisfied_rate"]
                    if cand.get("limits_satisfied_rate") is not None
                    and ref.get("limits_satisfied_rate") is not None
                    else None
                ),
                "self_collision_free_rate_delta": cand["self_collision_free_rate"]
                - ref["self_collision_free_rate"],
                "mean_duration_s_delta": (
                    cand["mean_duration_s"] - ref["mean_duration_s"]
                    if cand.get("mean_duration_s") is not None
                    and ref.get("mean_duration_s") is not None
                    else None
                ),
            }
        )
    return {
        "matched_methods": len(deltas),
        "all_comparable": all(d["comparable"] for d in deltas) if deltas else False,
        "deltas": deltas,
    }
