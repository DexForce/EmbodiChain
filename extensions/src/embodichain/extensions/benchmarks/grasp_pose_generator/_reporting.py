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

"""Write physical grasp trial artifacts and a compact benchmark report."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
import os
from pathlib import Path
from statistics import median
import tempfile

from .metrics import _FLOW_STAGES, _METRICS, _RETENTION_TIMES

_PROTOCOL_VERSION = 10


def _export_trials(out, cases, inventory):
    """Export arriving trials and fill the preallocated inventory in suite order."""
    import polars as pl

    dest = out / "trials" / f"v{_PROTOCOL_VERSION}"
    dest.mkdir(parents=True, exist_ok=True)
    identity = ("physics", "algorithm", "object", "category", "gripper", "placement")
    schema = {
        k: pl.String
        for k in (
            *identity,
            "candidate_source",
            "trial_id",
            "status",
            "failure_stage",
            "reason",
        )
    }
    schema.update(
        rank=pl.Int64,
        seed=pl.Int64,
        enable_disturbance=pl.Boolean,
        success=pl.Boolean,
        close_left_contact=pl.Boolean,
        close_right_contact=pl.Boolean,
        lift_success=pl.Boolean,
        peak_acceleration_m_s2=pl.Float64,
        peak_axis_acceleration_m_s2=pl.Float64,
    )
    for time_s in _RETENTION_TIMES:
        schema[f"retained_{time_s}s"] = pl.Boolean
    for phase in ("hold", "disturbance"):
        schema[f"{phase}_success"] = pl.Boolean
        schema[f"{phase}_entered"] = pl.Boolean
        schema[f"{phase}_censored"] = pl.Boolean
        for key in (
            "drop_s",
            "slip_mm",
            "rotation_deg",
            "bilateral_fraction",
            "duration_s",
        ):
            schema[f"{phase}_{key}"] = pl.Float64
    for index, case in enumerate(cases):
        entry = {
            key: case[key]
            for key in (
                "object",
                "category",
                "gripper",
                "placement",
                "seed",
                "algorithm",
                "candidate_source",
                "generation",
                "rest_height_m",
                "exclusion_reason",
                "count",
                "trial_id_prefix",
                "finished",
                "performance",
                "solver_backends",
                "solver_ownership_reasons",
                "error",
            )
            if key in case
        }
        entry["attempts"] = len(case["trials"])
        inventory[case.get("_suite_index", index)] = entry
        if not case["trials"]:
            yield case
            continue
        records = []
        for trial in case["trials"]:
            row = {k: case[k] for k in (*identity, "seed")}
            row["candidate_source"] = case.get("candidate_source")
            row["enable_disturbance"] = case["protocol"]["enable_disturbance"]
            row.update(
                {
                    k: trial.get(k)
                    for k in (
                        "trial_id",
                        "status",
                        "failure_stage",
                        "reason",
                        "rank",
                        "success",
                        "close_left_contact",
                        "close_right_contact",
                        "lift_success",
                        "peak_acceleration_m_s2",
                        "peak_axis_acceleration_m_s2",
                    )
                }
            )
            row.update(
                {
                    f"retained_{t}s": value
                    for t, value in trial.get("retention", {}).items()
                }
            )
            for phase in ("hold", "disturbance"):
                for key, value in (trial.get(phase) or {}).items():
                    if f"{phase}_{key}" in schema:
                        row[f"{phase}_{key}"] = value
            records.append(row)
        path = dest / (case["trial_id_prefix"] + ".parquet")
        with tempfile.NamedTemporaryFile(dir=dest, delete=False) as tmp:
            pl.DataFrame(records, schema=schema).write_parquet(tmp)
        os.replace(tmp.name, path)
        yield case


def _metric_groups(report):
    yield "All", "All", report["overall"]
    for hand, group in report["by_gripper"].items():
        yield hand, "All", group
    for category, group in report["by_category"].items():
        yield "All", category, group
    for hand, categories in report["by_gripper_category"].items():
        for category, group in categories.items():
            yield hand, category, group


def _post_lift_motion(protocol: dict) -> str:
    if protocol["enable_disturbance"]:
        motion = (
            "After lift the gripper moved 3 cm along world +X and returned, "
            "then moved 3 cm along world +Y and returned before the hold."
        )
        if "leg_s" in protocol:
            motion += f" Each leg lasted {protocol['leg_s']:g} s."
    else:
        motion = (
            "The hold started immediately after lift with the disturbance disabled."
        )
    if "hold_s" in protocol:
        motion += f" The hold lasted {protocol['hold_s']:g} s."
    return motion


def _stage_cell(flow: dict, key: str) -> str:
    """Format a stage with the same counts and rate published in JSON."""
    if key not in _FLOW_STAGES:
        count = flow[key]
        return "N/A" if count is None else str(count)
    numerator, denominator = _FLOW_STAGES[key]
    passed, observed = flow[numerator], flow[denominator]
    if passed is None or observed is None:
        return "N/A"
    rate = flow["rates"][key]
    percent = "N/A" if rate is None else f"{rate:.1%}"
    return f"{passed} / {observed} ({percent})"


def _category_flow_lines(report: dict) -> list[str]:
    """Show which population entered each stage for the suite and each category."""
    groups = [("All", report["overall"]), *report["by_category"].items()]
    tables = [
        (
            "Sampling and collision checks",
            [
                ("Generator cases", "generation_applicable_cases"),
                ("Cases producing poses", "sampling_yield"),
                ("Sampled poses", "sampled_poses"),
                ("Cases with a collision-free pose", "collision_case_yield"),
                ("Collision-free / checked poses", "collision_pass_rate"),
                ("Selected poses", "selected_poses"),
                ("Rejected openings", "opening_rejected"),
                ("Recorded trials", "attempted_trials"),
            ],
        ),
        (
            "Physical trials",
            [
                ("Bilateral contact at close", "close_bilateral_rate"),
                ("Lift", "lift_success_rate"),
                ("Lift after bilateral contact", "lift_after_bilateral_rate"),
                ("Shake without drop", "disturbance_no_drop_rate"),
                ("Shake protocol pass", "disturbance_pass_rate"),
                ("Hold protocol pass", "hold_pass_rate"),
                ("Final pass after collision check", "post_collision_success_rate"),
            ],
        ),
    ]
    lines = [
        "",
        "## Grasp stages by object category",
        "",
        "Rates pool counts across cases and use valid evidence for the indicated stage. "
        "Each rate is shown as successes / observations (percent). N/A indicates an "
        "unavailable rate or an empty denominator. External poses skip generator checks.",
    ]
    for title, columns in tables:
        labels = ["Object category", "Algorithm", *(label for label, _ in columns)]
        lines.extend(
            [
                "",
                f"### {title}",
                "",
                "| " + " | ".join(labels) + " |",
                "|---|---|" + "---:|" * len(columns),
            ]
        )
        for category, group in groups:
            for method, stats in group["algorithms"].items():
                cells = [category, method]
                cells.extend(_stage_cell(stats["flow"], key) for _, key in columns)
                lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "Close samples both pads on the same frame before lift. "
            "Shake and hold rates use trials observed after entry into that stage. "
            "A shake protocol pass also requires clearance and terminal bilateral contact. "
            "Final pass after collision check includes rejected openings as failed ranks.",
        ]
    )
    return lines


def _write_report(out, report):
    protocol = report["protocol"]
    wait_steps = protocol["close_wait_steps"]
    lines = [
        "# Physical grasp benchmark",
        "",
        f"Physics backend {protocol['physics']} with solver {protocol['solver']}.",
        "",
        f"Each pair tests up to {protocol['candidate_limit']} ranked poses using at most "
        f"{protocol['arena_limit']} independent arenas per batch. "
        f"The concurrent case limit was {report.get('workers', 1)}.",
        "",
        (
            "Generated grasps used each contact width with a preload of "
            f"{protocol['preload_ratio']:.3g} times the measured open gap. "
            "External poses used fixed closing commands."
            if protocol.get("closing_mode") == "open_length"
            else "Grasps used fixed closing commands."
        ),
        f"The closing command stayed at its final target for {wait_steps} extra steps "
        f"({wait_steps * protocol['physics_dt_s']:.2f} s) before lift.",
        _post_lift_motion(protocol),
        "",
    ]
    if (sample_count := protocol.get("sample_count")) is not None:
        lines.extend(
            [
                f"The antipodal generator sampled {sample_count:,} surface rays per case.",
                "",
            ]
        )
    if mesh := protocol.get("target_mesh_collision"):
        lines.extend(
            [
                f"Mesh targets use VisACD on their visual geometry, with up to "
                f"{mesh['max_hulls']} convex hulls per object.",
                "",
            ]
        )
    if (capacity := protocol.get("physx_found_lost_pairs_capacity")) is not None:
        lines.extend(
            [f"The PhysX found/lost pair limit per scene was {capacity:,}.", ""]
        )
    if minimum := protocol.get("min_rest_height_m"):
        lines.extend(
            [
                f"The settled target must rise above {minimum * 100:g} cm. "
                f"Cases excluded before antipodal sampling: {report['excluded_cases']}.",
                "",
            ]
        )
    if dataset := report.get("dextrove"):
        lines.extend(
            [
                f"DexTrove eligibility: {dataset['eligible']} of {dataset['discovered']} "
                f"downloaded objects qualified for {dataset['planned_cases']} benchmark cases. "
                f"The [object inventory]({dataset['inventory']}) lists all objects "
                f"and the reasons for the {dataset['excluded']} exclusions.",
                "",
            ]
        )
    lines.extend(
        [
            "## Ranked and all-candidate success",
            "",
            "Precision@10 is the fraction of ten ranked slots that pass. Empty slots score zero. "
            "Hit@10 records whether any of those slots passes. "
            "Rankings use only placements eligible for every method. "
            "The all-rank pass rate pools each method's completed cases.",
            "",
            "| Gripper | Object category | Algorithm | Shared objects | Shared cases | Eligible | Excluded | Completed cases | Missing cases | Returned top-10 poses | Passed / tested | Grasp pass rate | "
            + " | ".join(_METRICS)
            + " |",
            "|---|---|---|" + "---:|" * (9 + len(_METRICS)),
        ]
    )
    for hand, category, group in _metric_groups(report):
        for method, stats in group["algorithms"].items():
            metrics = stats["metrics"]
            cells = " | ".join(
                f"{metrics[key]:.1%}" if metrics else "—" for key in _METRICS
            )
            rate = stats["trial_success_rate"]
            pass_rate = f"{rate:.1%}" if rate is not None else "—"
            returned = stats["flow"]["top10_returned"]
            lines.append(
                f"| {hand} | {category} | {method} | {group['objects']} | {group['shared_cases']} | "
                f"{stats['eligible_cases']} | {stats['excluded_cases']} | {stats['completed_cases']} | "
                f"{stats['missing_cases']} | {returned if returned is not None else '—'} | "
                f"{stats['successful_trials']} / {stats['trials']} | {pass_rate} | {cells} |"
            )
    lines.extend(_category_flow_lines(report))
    lines += [
        "",
        "## Leaderboard",
        "",
        "| Algorithm | Overall Precision@10 |",
        "|---|---:|",
    ]
    methods = report["overall"]["algorithms"]
    for method, stats in sorted(
        methods.items(),
        key=lambda item: (item[1]["metrics"] or {}).get("Precision@10", -1),
        reverse=True,
    ):
        metrics = stats["metrics"]
        score = f"{metrics['Precision@10']:.1%}" if metrics else "—"
        lines.append(f"| {method} | {score} |")
    lines.append("")
    lines.extend(
        [
            "## Time & Memory",
            "",
            "| Gripper | Object category | Algorithm | Timed cases | Median time (ms) | Median CPU Δ (MiB) | Median GPU Δ (MiB) | Peak GPU (MiB) |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    timing = defaultdict(list)
    for case in report["case_inventory"]:
        if "performance" in case:
            timing[case["gripper"], case["category"], case["algorithm"]].append(
                case["performance"]
            )
    for (hand, category, method), samples in timing.items():
        values = [
            median(p[key] for p in samples)
            for key in ("cost_time_ms", "cpu_delta_mb", "gpu_delta_mb")
        ]
        values.append(max(p["peak_gpu_mb"] for p in samples))
        cells = " | ".join(f"{value:.2f}" for value in values)
        lines.append(f"| {hand} | {category} | {method} | {len(samples)} | {cells} |")
    lines.extend(
        [
            "",
            f"Run wall time {report['wall_s']:.2f} s. Recorded trials {report['attempts']}. "
            "Memory uses worker RSS and the Torch CUDA allocator.",
            "",
        ]
    )
    lines += [
        "",
        f"Missing cases {report['missing_cases']}. The ranking metrics weight object–gripper pairs equally. "
        "Stage diagnostics and object-bootstrap intervals are in report.json.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def _visual_outcome(case: dict) -> tuple[str, str | None]:
    """Describe the observed top-ranked grasp or why it is unavailable."""
    if "error" in case:
        return "error", case["error"]
    if "exclusion_reason" in case:
        return "excluded", case["exclusion_reason"]
    trials = case["trials"]
    if not trials and case["count"] == 0 and case.get("finished"):
        return "failed", "no candidate"
    if len(trials) != 1 or trials[0]["rank"] != 1:
        return "missing", "Expected one rank-1 trial"
    trial = trials[0]
    if trial["status"] != "ok":
        return "missing", trial.get("reason", trial["status"])
    if trial["success"]:
        return "success", None
    return "failed", trial["failure_stage"]


def _visual_report(cases: Iterable[dict], protocol: dict) -> dict:
    """Summarize one visual check per gripper and object category."""
    counts = dict.fromkeys(("success", "failed", "missing", "error"), 0)
    rows = {}
    for index, case in enumerate(cases):
        status, reason = _visual_outcome(case)
        counts[status] = counts.get(status, 0) + 1
        row = dict(
            gripper=case["gripper"],
            category=case["category"],
            object=case["object"],
            status=status,
            reason=reason,
            attempts=len(case["trials"]),
        )
        for key in ("solver_backends", "solver_ownership_reasons"):
            if key in case:
                row[key] = case[key]
        rows[case.get("_suite_index", index)] = row
    return dict(
        protocol=protocol,
        complete=counts["missing"] == counts["error"] == 0,
        attempts=sum(row["attempts"] for row in rows.values()),
        counts=counts,
        cases=[rows[index] for index in sorted(rows)],
    )


def _write_visual_report(out: Path, report: dict) -> None:
    """Write the per-pair outcomes of a single-grasp inspection."""
    counts = report["counts"]
    lines = [
        "# Visual grasp check",
        "",
        f"{len(report['cases'])} gripper/category pairs, {report['attempts']} recorded "
        f"attempts on {report['protocol']['physics']}.",
        _post_lift_motion(report["protocol"]),
        "",
        f"{counts['success']} successful, {counts['failed']} failed, "
        f"{counts['missing']} missing observations, {counts['error']} errors, "
        f"{counts.get('excluded', 0)} excluded.",
        "",
        "| Gripper | Object category | Object | Outcome | Stage or reason |",
        "|---|---|---|---|---|",
    ]
    for row in report["cases"]:
        cells = [
            row["gripper"],
            row["category"],
            row["object"],
            row["status"].capitalize(),
            row["reason"] or "—",
        ]
        cells = [cell.replace("|", "\\|").replace("\n", " ") for cell in cells]
        lines.append("| " + " | ".join(cells) + " |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
