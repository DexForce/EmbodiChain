# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Audit action updates on the same inputs used by each training window."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from statistics import median

from ..config import load_variant
from .plan import Trial

__all__ = ["window_summary", "read_windows"]

Row = dict[str, float | int | None]


def read_windows(trial: Trial, root: Path, updates: int) -> Iterator[Row]:
    """Read the expected window prefix of a validated training run.

    Args:
        trial: Physical run including the task, arm and seed.
        root: Parent directory of the study outputs.
        updates: Number of updates covered by the selected curve.

    Yields:
        One diagnostics record per consecutive rollout.
    """
    path = trial.folder(root) / "windows.jsonl"
    args = json.loads(path.with_name("effective.json").read_text(encoding="utf-8"))[
        "args"
    ]
    rows = args["num_envs"] * args["horizon"]
    variant = load_variant(trial.arm)
    bounded = bool(variant.get("shac", {}).get("limit"))
    fitted = variant["method"] == "cg_nablapo"
    total = trial.prefix or math.ceil(args["total_steps"] / rows)
    if not 1 <= updates <= total:
        raise ValueError(f"{path}: invalid selected prefix.")
    with path.open(encoding="utf-8") as f:
        for i in range(1, total + 1):
            line = next(f, None)
            if not line:
                raise ValueError(f"{path}: missing update {i}.")
            v = json.loads(line)
            if (
                v.get("update") != i
                or v.get("rows") != rows
                or v.get("skipped_update") not in (0, 1)
            ):
                raise ValueError(f"{path}: invalid update {i}.")
            if variant.get("clip_during_bptt"):
                _check_step_limit(v, rows, args["action_adjoint_max_norm"])
            elif "step_clipped_rows" in v:
                raise ValueError(f"{path}: unexpected step limit at update {i}.")
            if i == 2 and "target_identity" not in v:
                raise ValueError(f"{path}: missing second-window diagnostic.")
            if not v["skipped_update"]:
                if bounded and "shac_limit" not in v:
                    raise ValueError(f"{path}: missing SHAC bound at update {i}.")
                if fitted:
                    if "target_error_first" not in v:
                        raise ValueError(
                            f"{path}: missing first-fit probe at update {i}."
                        )
                    completed = _number(v, "actual_fit_steps")
                    if (
                        not 1 <= completed <= args["nabla_steps"]
                        or not completed.is_integer()
                    ):
                        raise ValueError(f"{path}: invalid fit count at update {i}.")
                    v["partial_fit"] = int(completed < args["nabla_steps"])
            if i <= updates:
                yield v
        if next(f, None) is not None:
            raise ValueError(f"{path}: unexpected extra updates.")


def _number(row: Row, key: str) -> float:
    value = row.get(key)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Missing or nonfinite {key} at update {row.get('update')}.")
    return float(value)


def _check_step_limit(row: Row, rows: int, limit: float) -> None:
    clipped = _number(row, "step_clipped_rows")
    invalid = _number(row, "step_invalid_rows")
    incoming = _number(row, "step_incoming_max")
    outgoing = _number(row, "step_outgoing_max")
    if not (
        all(v >= 0 and v.is_integer() for v in (clipped, invalid))
        and clipped + invalid <= rows
        and math.isfinite(limit)
        and limit > 0
        and 0 <= outgoing <= limit * 1.000002
        and incoming >= 0
        and (incoming <= limit * 1.000002 or clipped > 0)
        and (
            not clipped
            or (incoming >= limit * 0.999998 and outgoing >= limit * 0.999998)
        )
    ):
        raise ValueError(f"Invalid action gradient clipping at update {row['update']}.")


def _direction(
    row: Row, counts: Counter[str], samples: dict[str, list[float]], adam: bool
) -> None:
    # The best nonnegative rescaling of the Adam displacement can use the
    # entire action budget. Its projection is zero for an opposing direction.
    radius = _number(row, "shac_limit")
    actual = _number(row, "shac_actual_rms")
    if radius <= 0 or actual < 0 or actual > radius + 1.1e-7:
        raise ValueError("Measured policy displacement exceeds the action bound.")
    counts["bounded_updates"] += 1
    counts["over_bound_with_new_normalizer"] += (
        _number(row, "joint_rms") > radius + 1.1e-7
    )
    if _number(row, "update") <= 150:
        samples["early_action_rms"].append(actual)
    for label, candidate, proposal in (
        ("raw", "raw_cos", "adam_cos"),
        ("filtered", "filtered_cos", "adam_filtered_cos"),
    ):
        projection = actual / radius * _number(row, "shac_" + candidate)
        ray = max(0.0, _number(row, "shac_" + proposal))
        samples[label + "_projection"].append(projection)
        samples[label + "_adam_best"].append(ray)
        counts[label + "_beats_adam"] += projection > ray + 1.0e-6
    if adam:
        factor = _number(row, "shac_scaled")
        if not 0 < factor <= 1:
            raise ValueError("A shrink-only step cannot amplify Adam.")
        # Undo the recorded scaling including any nonlinear backtracking.
        counts["shrink_only_binding"] += (
            _number(row, "shac_step_norm") < factor
            and _number(row, "shac_approx_rms") < radius * factor
        )


def _regression(row: Row, counts: Counter[str]) -> None:
    initial = _number(row, "target_error_initial")
    if (
        row.get("partial_fit")
        or _number(row, "target_live_fraction") != 1
        or initial <= 1.0e-9
    ):
        counts["excluded_fit_windows"] += 1
        return
    first = _number(row, "target_error_first")
    final = _number(row, "target_error_final")
    cosine = _number(row, "first_fit_cos")
    if min(first, final) < 0 or abs(cosine) > 1.00001:
        raise ValueError("Invalid target errors or first-fit cosine.")
    counts["fit_windows"] += 1
    counts["first_closer"] += first < initial
    counts["final_closer"] += final < initial
    counts["recovered_after_first"] += first >= initial > final
    counts["first_overshot"] += first >= initial and cosine > 0
    counts["first_opposed"] += first >= initial and cosine <= 0
    # Minimize squared error over all nonnegative multiples of the first move.
    best = 1.0 - max(0.0, min(1.0, cosine)) ** 2
    counts["beats_first_direction"] += best - (final / initial) ** 2 > 1.0e-6


def window_summary(runs: Iterable[Iterable[Row]], *, shrink_only: bool = False) -> Row:
    """Pool diagnostic counts and medians across runs of the same treatment.

    Args:
        runs: One ordered sequence of measurements per training run.
        shrink_only: Also count the steps limited by the ban on amplifying Adam.

    Returns:
        Update counts, replay matches and medians over eligible windows.
    """
    counts: Counter[str] = Counter()
    samples: dict[str, list[float]] = defaultdict(list)
    for rows in runs:
        counts["runs"] += 1
        prior = counts["shrink_only_binding"]
        before = counts["bounded_updates"]
        for row in rows:
            update = _number(row, "update")
            counts["windows"] += 1
            if "step_clipped_rows" in row:
                counts["step_rows"] += int(row["rows"])
                counts["step_clipped_rows"] += int(row["step_clipped_rows"])
                counts["step_invalid_rows"] += int(row["step_invalid_rows"])
            if update >= 3:
                size = _number(row, "rows")
                matches = [
                    _number(row, key)
                    for key in ("reset_velocity_matches", "exploration_close")
                ]
                if (
                    size <= 0
                    or not size.is_integer()
                    or not all(0 <= v <= size and v.is_integer() for v in matches)
                ):
                    raise ValueError(f"Invalid replay counts at update {update:g}.")
                counts["draw_pairs"] += int(size)
                counts["repeated_velocities"] += int(matches[0])
                counts["repeated_exploration"] += int(matches[1])
            if update == 2 and "target_identity" in row:
                for k in ("target_identity", "target_normalized", "target_gap_rms"):
                    samples[k].append(_number(row, k))
            if update == 10 and "action_rms" in row:
                samples["action_rms_10"].append(_number(row, "action_rms"))
            if _number(row, "skipped_update"):
                counts["skipped"] += 1
                continue
            for key in ("raw_top_percent_mass", "top_percent_mass"):
                if row.get(key) is not None:
                    share = _number(row, key)
                    if not 0 <= share <= 1.000001:
                        raise ValueError(f"Invalid {key} at update {update:g}.")
                    counts[key + "_above_999"] += share > 0.999
                else:
                    counts[key + "_unavailable"] += 1
            if "shac_limit" in row:
                _direction(row, counts, samples, shrink_only)
            if "target_error_first" in row:
                _regression(row, counts)
        if shrink_only and counts["bounded_updates"] > before:
            counts["runs_without_shrink_only_binding"] += (
                prior == counts["shrink_only_binding"]
            )
    if not counts["windows"]:
        raise ValueError("No diagnostic windows selected.")
    return {
        **counts,
        "skipped": counts["skipped"],
        **{key + "_median": median(values) for key, values in samples.items()},
    }
