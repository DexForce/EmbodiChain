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

"""Audit a world-model screen against complete training-library physics."""

from __future__ import annotations

import math
import random
import statistics

__all__ = ["compare_screen"]


def _outcomes(report: dict, screen: dict) -> tuple[dict[str, int], set[str]]:
    """Validate physical coverage and recover the first failed local frame."""
    motion = screen.get("motion_digest")
    if (
        "generalization" in report
        or report.get("full_horizon") is not True
        or not motion
        or report.get("training_motion_digest") != motion
        or report["identity"]["motion"] != motion
        or report["corpus_digest"] != screen["corpus_digest"]
        or report["protocol"]["start_gap"] != screen["start_gap"]
        or report["reset"]["start_gap"] != screen["start_gap"]
    ):
        raise ValueError(
            "Expected full training-split physics with the same corpus and start gap"
        )
    dataset = report["evaluation_dataset"]
    failures, invalid = {}, set()
    start = 0
    for row, name, length, assigned in zip(
        report["clips"],
        dataset["clips"],
        dataset["frames"],
        report["reset"]["assigned_start_frames"],
        strict=True,
    ):
        if (
            row["clip"] != name
            or row["reference_steps"] != length - 1
            or start != assigned
            or not 0 <= row["measured_steps"] < length
        ):
            raise ValueError("Expected each physical clip from its first frame")
        start += length
        if "invalid_transition" in row["end_reasons"]:
            invalid.add(name)
        elif row["failed"]:
            if row["complete"] or not row["measured_steps"]:
                raise ValueError("Expected a failure on a measured successor")
            failures[name] = row["measured_steps"]
        elif not row["complete"] or row["measured_steps"] != length - 1:
            raise ValueError("An incomplete physical clip needs a measured failure")
    return failures, invalid


def compare_screen(
    screen: dict,
    physical: dict,
    *,
    fraction: float = 0.15,
    seed: int = 0,
    historical: dict | None = None,
) -> dict:
    """Compare equal-budget rankings on the same training clips and recording groups.

    Rank by risk then peak body error. Localize practice at the first predicted
    threshold crossing, or the peak if none crossed. Frames are clip-local.
    The highest-ranked member represents each group. A failure of any member
    counts once. Unknown outcomes (solver errors) use budget but are never
    counted as successes or failures. History must predate the scored policy.
    """
    if (
        not 0 < fraction <= 1
        or not math.isfinite(screen["seconds"])
        or screen["seconds"] < 0
        or not math.isfinite(physical["seconds"])
        or physical["seconds"] <= 0
    ):
        raise ValueError("Expected a positive budget up to one and finite timings")
    if (
        not screen.get("checkpoint_sha256")
        or screen["checkpoint_sha256"] != physical["checkpoint_sha256"]
        or screen.get("full_horizon") is not True
        or "generalization" in screen
    ):
        raise ValueError("Expected a full screen of the same checkpoint")
    failures, invalid = _outcomes(physical, screen)
    previous = None
    if historical is not None:
        if (
            historical["training"] != physical["training"]
            or not historical["training"]["run_id"]
            or historical["iteration"] >= physical["iteration"]
            or historical["checkpoint_sha256"] == physical["checkpoint_sha256"]
            or historical["protocol"] != physical["protocol"]
            or historical["identity"] != physical["identity"]
            or any(
                historical["evaluation_dataset"][key]
                != physical["evaluation_dataset"][key]
                for key in ("clips", "frames")
            )
        ):
            raise ValueError(
                "History must be an earlier physics report from the same run"
            )
        previous, _ = _outcomes(historical, screen)

    predicted = {r["clip"]: r for r in screen["clips"]}
    if (
        not predicted
        or len(predicted) != len(screen["clips"])
        or len(predicted) != len(physical["clips"])
    ):
        raise ValueError("Expected one prediction per physical clip")
    groups = {}
    for row in physical["clips"]:
        name = row["clip"]
        p = predicted.get(name)
        if (
            not p
            or name in groups
            or not isinstance(p["group"], str)
            or not p["group"]
            or p["reference_steps"] != row["reference_steps"]
            or type(p.get("peak_frame")) is not int
            or type(p.get("practice_frame")) is not int
            or not 1 <= p["practice_frame"] <= p["peak_frame"] <= row["reference_steps"]
            or (p["risk"] <= 1 and p["practice_frame"] != p["peak_frame"])
            or not all(
                math.isfinite(p[k]) and p[k] >= 0 for k in ("risk", "body_error_m")
            )
        ):
            raise ValueError(
                "Expected unique aligned clips with finite scores and local frames"
            )
        groups[name] = p["group"]

    def summarize(unit: dict[str, str], *, localize: bool = False) -> dict:
        failed = {unit[k] for k in failures}
        unknown = {unit[k] for k in invalid} - failed
        ordered = list(dict.fromkeys(unit.values()))
        # Use the same seeded tie break for all three methods, independent of labels.
        random.Random(seed).shuffle(ordered)
        budget = max(1, math.floor(len(ordered) * fraction))
        scores = {}
        for name, group in unit.items():
            p = predicted[name]
            scores[group] = max(
                scores.get(group, (0.0, 0.0)), (p["risk"], p["body_error_m"])
            )

        def measure(ranking: list[str]) -> dict:
            candidates = set(ranking[:budget])
            hits = len(candidates & failed)
            alarms = len(candidates - failed - unknown)
            return dict(
                hits=hits,
                false_alarms=alarms,
                invalid=len(candidates & unknown),
                precision=hits / (hits + alarms) if hits + alarms else None,
                recall=hits / len(failed) if failed else None,
            )

        ranked = sorted(ordered, key=scores.__getitem__, reverse=True)
        selected = measure(ranked)
        if localize:
            # Never match the frame of a mirror or a different take.
            hits = [k for k in ranked[:budget] if k in failures]
            errors = [abs(predicted[k]["practice_frame"] - failures[k]) for k in hits]
            selected.update(
                peak_mae_frames=(
                    statistics.mean(
                        abs(predicted[k]["peak_frame"] - failures[k]) for k in hits
                    )
                    if hits
                    else None
                ),
                localization_mae_frames=statistics.mean(errors) if errors else None,
                localization_median_frames=(
                    statistics.median(errors) if errors else None
                ),
            )
        baseline = None
        if previous is not None:
            past = {unit[k] for k in previous}
            baseline = measure(sorted(ordered, key=past.__contains__, reverse=True))
        return dict(
            count=len(ordered),
            failures=len(failed),
            invalid=len(unknown),
            budget=budget,
            recall_ceiling=min(1.0, budget / len(failed)) if failed else None,
            screen=selected,
            uniform=measure(ordered),
            historical=baseline,
        )

    return dict(
        fraction=fraction,
        seed=seed,
        screen_seconds=screen["seconds"],
        physical_seconds=physical["seconds"],
        time_ratio=screen["seconds"] / physical["seconds"],
        clips=summarize({k: k for k in groups}, localize=True),
        groups=summarize(groups),
    )
