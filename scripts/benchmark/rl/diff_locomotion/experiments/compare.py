# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Recompute success, stability, time and paired differences for a study."""

from __future__ import annotations

import json
import math
from statistics import mean, stdev
from typing import Any

from ..evaluation.scoring import confirmed_index, normalized_auc
from .fit_stats import FitObservation, probe_summary
from .plan import comparison, study_parser, study_settings
from .records import load_run
from .sensitivity import paired_sensitivity
from .window_stats import read_windows, window_summary

__all__ = ["curve_metrics", "summarize", "paired_difference", "main"]

Metrics = dict[str, float | None]
Group = dict[tuple[str, int], Metrics]


def curve_metrics(curve: list[dict[str, Any]], seconds: float = 120.0) -> Metrics:
    """Integrate success over samples and query the last available evaluation.

    Args:
        curve: Ordered records from one run.
        seconds: Common elapsed-time budget for both clocks.

    Returns:
        Percentages, absolute seconds, and sample counts. Missing evaluation
        times and thresholds remain null.
    """
    if seconds < 0 or not math.isfinite(seconds):
        raise ValueError("Expected a nonnegative finite time budget.")
    if len(curve) < 2 or curve[-1]["env_steps"] <= curve[0]["env_steps"]:
        raise ValueError("The sample interval must have positive length.")
    last = curve[-1]

    def auc(key: str) -> float:
        return 100 * normalized_auc(curve, key)

    index = confirmed_index(curve)
    confirmed = curve[index] if index is not None else None
    success = auc("eval_success")
    survival = auc("eval_survival_rate")
    values: Metrics = dict(
        auc=success,
        strict_auc=auc("eval_strict_success"),
        final=100 * last["eval_success"],
        strict=100 * last["eval_strict_success"],
        survival=100 * last["eval_survival_rate"],
        survival_auc=survival,
        early_exit_auc=100 - survival,
        tracking_failure_auc=survival - success,
        samples=last["env_steps"],
        confirmed_steps=confirmed["env_steps"] if confirmed else None,
    )
    for label, key in (("train", "train_wall_sec"), ("wall", "wall_sec")):
        available = next((r for r in reversed(curve) if r[key] <= seconds), None)
        values[label + "_s"] = last[key]
        values[label + "_at_budget"] = (
            100 * available["eval_success"] if available else None
        )
        values[label + "_steps_at_budget"] = (
            available["env_steps"] if available else None
        )
        values[label + "_strict_at_budget"] = (
            100 * available["eval_strict_success"] if available else None
        )
        values[label + "_confirmed_s"] = confirmed[key] if confirmed else None
        # A checkpoint becomes usable only after the corresponding evaluation.
        if seconds > 0:
            values[label + "_budget_auc"] = (
                100
                * sum(
                    max(
                        0,
                        min(
                            seconds,
                            curve[i + 1][key] if i + 1 < len(curve) else seconds,
                        )
                        - r[key],
                    )
                    * r["eval_success"]
                    for i, r in enumerate(curve)
                )
                / seconds
            )
        else:
            values[label + "_budget_auc"] = None
    return values


def _required(row: Metrics, key: str) -> float:
    value = row[key]
    if value is None:
        raise ValueError(f"Expected {key} for every selected pair.")
    return value


def summarize(group: Group) -> Metrics:
    """Aggregate a balanced selection of physical trials for one label.

    Args:
        group: Metrics indexed by logical task and training seed.

    Returns:
        Equal-task means, mean within-task sample standard deviation in
        percentage points, throughput from total samples divided by total time,
        and counts. Partial means are omitted.
    """
    if not group:
        raise ValueError("No evaluations selected.")
    seeds = {seed for _, seed in group}
    tasks = {task for task, _ in group}
    if len(group) != len(tasks) * len(seeds):
        raise ValueError("Incomplete task and seed matrix.")
    result: Metrics = {
        "runs": len(group),
        "hits": sum(r["confirmed_steps"] is not None for r in group.values()),
    }
    for key in next(iter(group.values())):
        if key.startswith("confirmed_") or key.endswith("_confirmed_s"):
            continue
        values = [r[key] for r in group.values() if r[key] is not None]
        result[key] = mean(values) if len(values) == len(group) else None
    if len(seeds) > 1:
        for metric in ("final", "auc"):
            result[metric + "_sd"] = mean(
                stdev(_required(group[t, s], metric) for s in seeds) for t in tasks
            )
    else:
        result["final_sd"] = result["auc_sd"] = None
    if "fit_sec" in result:
        training = _required(result, "train_s")
        for stage in ("graph", "fit"):
            result[stage + "_share_pct"] = (
                100 * _required(result, stage + "_sec") / training if training else None
            )
    for label in ("train", "wall"):
        elapsed = result[label + "_s"]
        result[label + "_sps"] = (
            _required(result, "samples") / elapsed if elapsed else None
        )
    return result


def paired_difference(candidate: Group, reference: Group) -> Metrics:
    """Compare matched tasks and seeds, pairing elapsed time only on joint hits.

    Args:
        candidate: Metrics for the selected method.
        reference: Baseline on exactly the same task and seed pairs.

    Returns:
        Mean candidate minus reference, AUC win count and denominators.
    """
    if not candidate or candidate.keys() != reference.keys():
        raise ValueError("Pair both arms by task and seed.")
    pairs = [(c, reference[key]) for key, c in candidate.items()]
    if any(c["samples"] != r["samples"] for c, r in pairs):
        raise ValueError("Different training budgets.")
    result: Metrics = {
        "pairs": len(pairs),
        "auc_wins": sum(_required(c, "auc") > _required(r, "auc") for c, r in pairs),
    }
    for key in (
        "auc",
        "strict_auc",
        "final",
        "strict",
        "train_s",
        "wall_s",
        "early_exit_auc",
        "tracking_failure_auc",
    ):
        result[key] = mean(_required(c, key) - _required(r, key) for c, r in pairs)
    for label in ("train", "wall"):
        key = label + "_at_budget"
        observed = [
            (c, r) for c, r in pairs if c[key] is not None and r[key] is not None
        ]
        result[key + "_pairs"] = len(observed)
        result[key] = (
            mean(_required(c, key) - _required(r, key) for c, r in observed)
            if observed
            else None
        )
    for key in ("train_s", "wall_s", "fit_sec"):
        if key in pairs[0][0] and key in pairs[0][1]:
            total = sum(_required(r, key) for _, r in pairs)
            result[key + "_pct"] = (
                100 * (sum(_required(c, key) for c, _ in pairs) / total - 1)
                if total
                else None
            )
    matched = [
        (c, r)
        for c, r in pairs
        if c["confirmed_steps"] is not None and r["confirmed_steps"] is not None
    ]
    result["joint_hits"] = len(matched)
    for key in ("confirmed_steps", "train_confirmed_s", "wall_confirmed_s"):
        result[key] = (
            mean(_required(c, key) - _required(r, key) for c, r in matched)
            if matched
            else None
        )
    return result


def main() -> None:
    """Print the comparison as JSON without modifying the runs."""
    parser = study_parser(__doc__)
    parser.add_argument(
        "--reference", help="Arm to subtract. Defaults to the first selected arm."
    )
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument(
        "--resamples",
        type=int,
        default=0,
        help="Number of paired draws per comparison. Use 20000 for the fitting study.",
    )
    parser.add_argument(
        "--runs",
        action="store_true",
        help="Include per-task and per-seed observations.",
    )
    parser.add_argument(
        "--windows",
        action="store_true",
        help="Summarize recorded policy updates and actor-fit probes by arm.",
    )
    args = parser.parse_args()
    cells = comparison(args.study, task=args.task, seed=args.seed, arms=args.arms)
    groups: dict[str, Group] = {}
    settings = study_settings(args.study)
    details = []
    windows = {}
    probes: dict[str, list[FitObservation]] = {}
    for (task, seed, label), trial in cells.items():
        sampled: list[FitObservation] = []
        curve, fit = load_run(
            trial, args.root, observations=sampled if args.windows else None
        )
        if sampled:
            probes.setdefault(label, []).extend(sampled)
        if label in settings.get("reuse_full", ()):
            curve = [p for p in curve if p["update"] <= settings["max_updates"]]
            if curve[-1]["update"] != settings["max_updates"]:
                raise ValueError("No matching evaluation at the end of the prefix.")
        if args.windows and curve[-1].get("variant") and not fit:
            windows.setdefault(label, []).append(
                read_windows(trial, args.root, curve[-1]["update"])
            )
        scores = curve_metrics(curve, args.seconds)
        scores.update(fit)
        groups.setdefault(label, {})[task, seed] = scores
        if args.runs:
            details.append(
                dict(
                    task=task,
                    seed=seed,
                    arm=label,
                    source=str(trial.folder(args.root)),
                    **scores,
                )
            )
    ref = args.reference or next(label for label in settings["arms"] if label in groups)
    if ref not in groups:
        parser.error(f"Select a reference from {list(groups)}.")
    output: dict[str, Any] = dict(
        study=args.study,
        seconds=args.seconds,
        reference=ref,
        scores={a: summarize(g) for a, g in groups.items()},
        differences={
            a: paired_difference(g, groups[ref]) for a, g in groups.items() if a != ref
        },
    )
    if args.windows:
        if not windows and not probes:
            parser.error(
                "No per-window diagnostics. Use a study such as cap, stock or minibatch."
            )
        output["windows"] = {
            label: window_summary(batches, shrink_only=label == "cap")
            for label, batches in windows.items()
        }
        output["windows"].update(
            {label: probe_summary(samples) for label, samples in probes.items()}
        )
    if args.resamples:
        if len(groups) < 2:
            parser.error("Resampling requires a reference and at least one other arm.")
        try:
            output["resamples"] = args.resamples
            output["sensitivity"] = {
                a: paired_sensitivity(g, groups[ref], args.resamples)
                for a, g in groups.items()
                if a != ref
            }
        except ValueError as error:
            parser.error(str(error))
    if args.runs:
        output["runs"] = details
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
