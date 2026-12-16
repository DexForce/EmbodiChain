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

"""Fixed-budget physical grasp statistics by gripper and object category."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import combinations

import numpy as np

__all__ = ["summarize"]

_METRICS = ("Precision@10", "Hit@10")
_RETENTION_TIMES = ("0.4", "0.5", "1.0", "3.0")


# Stage rates are ratios of pooled measured counts within the reporting group.
_FLOW_STAGES = {
    "sampling_yield": ("sampled_cases", "generation_cases"),
    "collision_case_yield": ("collision_nonempty_cases", "generation_cases"),
    "collision_pass_rate": ("collision_passed", "collision_tested"),
    "close_bilateral_rate": ("close_bilateral", "close_observed"),
    "lift_success_rate": ("lift_passed", "lift_observed"),
    "lift_after_bilateral_rate": (
        "lift_after_bilateral_passed",
        "lift_after_bilateral_observed",
    ),
    "disturbance_no_drop_rate": ("disturbance_no_drop", "disturbance_observed"),
    "disturbance_pass_rate": ("disturbance_passed", "disturbance_observed"),
    "hold_pass_rate": ("hold_passed", "hold_observed"),
    "post_collision_success_rate": (
        "post_collision_successes",
        "post_collision_observed",
    ),
}
_FLOW_FIELDS = {
    "total_cases",
    "generation_applicable_cases",
    "sampled_poses",
    "selected_cases",
    "selected_poses",
    "top10_returned",
    "attempted_trials",
    "observed_trials",
    "opening_rejected",
    "close_left_only",
    "close_right_only",
    "close_neither",
    "disturbance_enabled_cases",
    "disturbance_enabled_trials",
    "disturbance_entered",
    "hold_entered",
}.union(*_FLOW_STAGES.values())


def _case_flow(case: dict) -> Counter:
    """Count available evidence once per frozen rank, including partial cases."""
    counts = Counter()
    generated = case.get("candidate_source") == "antipodal"
    generation = case.get("generation")
    if case.get("candidate_source") is not None:
        counts["generation_applicable_cases"] = int(generated)
    counts["generation_cases"] = int(generated and generation is not None)
    if counts["generation_cases"]:
        for key in ("sampled_poses", "collision_tested", "collision_passed"):
            counts[key] = generation[key]
        counts["sampled_cases"] = int(generation["sampled_poses"] > 0)
        counts["collision_nonempty_cases"] = int(generation["collision_passed"] > 0)

    # A pre-generation worker error also carries count=0. Only frozen inputs
    # or completed empty cases establish that the generator actually abstained.
    rows = case["trials"]
    selected = case["count"]
    frozen = (
        "poses" in case
        or selected > 0
        or (case.get("finished") is not False and not case.get("error"))
    )
    counts["selected_cases"] = int(frozen)
    if frozen:
        counts["selected_poses"] = selected
        counts["top10_returned"] = min(10, selected)

    enabled = case.get("protocol", {}).get(
        "enable_disturbance", case.get("enable_disturbance", True)
    )
    counts["disturbance_enabled_cases"] = int(enabled)
    counts["attempted_trials"] = counts["observed_trials"] = 0
    counts["opening_rejected"] = 0
    counts["close_observed"] = counts["lift_observed"] = 0
    counts["disturbance_enabled_trials"] = 0
    if generated:
        counts["post_collision_observed"] = 0

    frequencies = Counter(r["rank"] for r in rows)
    for row in rows:
        rank = row["rank"]
        if frequencies[rank] != 1 or not 1 <= rank <= selected:
            continue
        counts["attempted_trials"] += 1
        outcome_observed = row["status"] == "ok" and row.get("success") is not None
        counts["observed_trials"] += int(outcome_observed)
        if counts["generation_cases"] and outcome_observed:
            counts["post_collision_observed"] += 1
            counts["post_collision_successes"] += int(row["success"])

        if row.get("failure_stage") == "opening":
            counts["opening_rejected"] += 1
        else:
            _count_physical_stages(counts, row, enabled, outcome_observed)
    return counts


def _count_physical_stages(
    counts: Counter, row: dict, enabled: bool, outcome_observed: bool
) -> None:
    """Pool only measured endpoints; a skipped window has no conditional trial."""
    left, right = row.get("close_left_contact"), row.get("close_right_contact")
    lifted = row.get("lift_success")
    if "lift_success" not in row and outcome_observed:
        # Protocol v8 encoded this gate in the final failure stage.
        if row["success"] or row.get("failure_stage") in {"disturbance", "hold"}:
            lifted = True
        elif row.get("failure_stage") == "lift":
            lifted = False
    if left is not None and right is not None:
        counts["close_observed"] += 1
        counts["close_left_only"] += int(left and not right)
        counts["close_right_only"] += int(right and not left)
        counts["close_bilateral"] += int(left and right)
        counts["close_neither"] += int(not left and not right)
        counts["lift_after_bilateral_observed"] += int(
            left and right and lifted is not None
        )
        if lifted is not None:
            counts["lift_after_bilateral_passed"] += int(left and right and lifted)
    if lifted is not None:
        counts["lift_observed"] += 1
        counts["lift_passed"] += int(lifted)

    counts["disturbance_enabled_trials"] += int(enabled)
    hold_entry = lifted
    if enabled:
        disturbance = row.get("disturbance")
        _count_window(counts, "disturbance", disturbance, lifted)
        # A successful disturbance ends on the first airborne hold frame.
        # A failed disturbance or lift disqualifies the hold.
        if disturbance is not None:
            hold_entry = disturbance["success"]
        elif lifted is not False:
            hold_entry = None
    _count_window(counts, "hold", row.get("hold"), hold_entry)


def _count_window(
    counts: Counter, phase: str, window: dict | None, entry: bool | None
) -> None:
    """Count an observed entry even when later samples in the window are missing."""
    entered = window["entered"] if window is not None else entry
    if entered is None:
        return
    counts[phase + "_entered"] += int(entered)
    observed = entered and window is not None
    counts[phase + "_observed"] += int(observed)
    if observed or not entered:
        counts[phase + "_passed"] += int(observed and window["success"])
        if phase == "disturbance":
            counts["disturbance_no_drop"] += int(
                observed and window["drop_s"] is None and window["censored"]
            )


def _case_metrics(case):
    rows = case["trials"]
    if (
        case.get("error")
        or case.get("finished") is False
        or any(r["status"] != "ok" or r.get("success") is None for r in rows)
    ):
        return None
    outcomes = {r["rank"]: r["success"] for r in rows}
    expected = set(range(1, case["count"] + 1))
    if outcomes.keys() != expected or len(outcomes) != len(rows):
        return None
    ranked = [outcomes.get(i, False) for i in range(1, 11)]
    return np.array([sum(ranked) / 10, any(ranked)], dtype=float)


def _case_observations(rows):
    """Keep counts and exact percentile inputs while releasing raw trial records."""
    observations = {
        "trials": len(rows),
        "successful_trials": sum(r["success"] for r in rows),
        "retained": Counter(
            (time_s, retained)
            for row in rows
            for time_s, retained in row["retention"].items()
            if retained is not None
        ),
    }
    for phase in ("hold", "disturbance"):
        windows = [
            r[phase] for r in rows if r.get(phase) is not None and r[phase]["entered"]
        ]
        observations[phase] = {
            "passed": sum(w["success"] for w in windows),
            "drops": sum(w["drop_s"] is not None for w in windows),
            "motion": np.array(
                [(w["slip_mm"], w["rotation_deg"]) for w in windows], dtype=float
            ).reshape(-1, 2),
        }
    return observations


def _diagnostics(observations):
    retention = Counter()
    for case in observations:
        retention.update(case["retained"])
    rates = {}
    for time_s in _RETENTION_TIMES:
        passed = retention[time_s, True]
        measured = passed + retention[time_s, False]
        rates[time_s] = passed / measured if measured else None
    info = {"hold_retention": rates}
    for phase in ("hold", "disturbance"):
        windows = [c[phase] for c in observations if len(c[phase]["motion"])]
        entered = sum(len(w["motion"]) for w in windows)
        passed = sum(w["passed"] for w in windows)
        quantiles = [None, None]
        if entered:
            motion = np.concatenate([w["motion"] for w in windows])
            quantiles = np.percentile(
                motion, [50, 95], axis=0, overwrite_input=True
            ).T.tolist()
        info[phase] = {
            "entered": entered,
            "passed": passed,
            "conditional_retention": passed / entered if entered else None,
            "drops": sum(w["drops"] for w in windows),
            "slip_mm_p50_p95": quantiles[0],
            "rotation_deg_p50_p95": quantiles[1],
        }
    return info


def _ci95(draws):
    bounds = np.percentile(draws, [2.5, 97.5], axis=0).T.tolist()
    return dict(zip(_METRICS, bounds))


def _group_summary(scenes, methods, repeats):
    pairs = sorted({pair for pair, _, shared in scenes if shared})
    objects = sorted({obj for obj, _ in pairs})
    group = {
        "objects": len(objects),
        "object_gripper_pairs": len(pairs),
        "shared_cases": sum(shared for _, _, shared in scenes),
        "algorithms": {},
        "paired_difference_ci95": {},
    }
    complete_scores = {}
    for method in methods:
        scores = defaultdict(list)
        observed = []
        missing = excluded = 0
        flow_counts = Counter()
        for pair, observations, shared in scenes:
            if method not in observations:
                missing += 1
                continue
            result = observations[method]
            if result is None:
                excluded += 1
                continue
            case_scores, case_observations, case_flow = result
            flow_counts.update(case_flow)
            if case_scores is None:
                missing += 1
            else:
                if shared:
                    scores[pair].append(case_scores)
                observed.append(case_observations)

        eligible = len(scenes) - excluded
        flow_counts["total_cases"] = eligible
        trials = sum(c["trials"] for c in observed)
        successes = sum(c["successful_trials"] for c in observed)
        flow = {key: flow_counts.get(key) for key in sorted(_FLOW_FIELDS)}
        if flow["selected_cases"] == eligible and flow["selected_poses"] == 0:
            # Empty candidate sets have known physical counts, including when
            # every case abstained. An unexecuted phase still has no rate.
            for key in flow:
                if key.startswith(("close_", "lift_", "hold_")):
                    flow[key] = 0
                if key.startswith("disturbance_") and flow["disturbance_enabled_cases"]:
                    if key != "disturbance_enabled_cases":
                        flow[key] = 0
            if flow["generation_cases"]:
                flow["post_collision_observed"] = flow["post_collision_successes"] = 0
        flow["rates"] = {
            rate: (
                flow[numerator] / flow[denominator]
                if flow[denominator] and flow[numerator] is not None
                else None
            )
            for rate, (numerator, denominator) in _FLOW_STAGES.items()
        }
        stats = {
            "flow": flow,
            "eligible_cases": eligible,
            "excluded_cases": excluded,
            "completed_cases": eligible - missing,
            "missing_cases": missing,
            "trials": trials,
            "successful_trials": successes,
            "trial_success_rate": successes / trials if trials else None,
            "metrics": None,
            "ci95": None,
            "diagnostics": _diagnostics(observed),
        }
        if not missing and pairs:
            values = np.array([np.mean(scores[pair], axis=0) for pair in pairs])
            complete_scores[method] = values
            stats["metrics"] = dict(zip(_METRICS, values.mean(axis=0).tolist()))
        group["algorithms"][method] = stats

    if len(objects) >= 2 and complete_scores:
        # Keep every hand and method paired when resampling an object instance.
        object_indices = {obj: i for i, obj in enumerate(objects)}
        indices = [object_indices[obj] for obj, _ in pairs]
        probabilities = np.full(len(objects), 1 / len(objects))
        values = np.stack(list(complete_scores.values()))
        rng = np.random.default_rng(0)
        batches = []
        for start in range(0, repeats, 32):
            counts = rng.multinomial(
                len(objects), probabilities, size=min(32, repeats - start)
            )
            weights = counts[:, indices]
            batches.append((weights / weights.sum(1, keepdims=True)) @ values)
        draws = dict(zip(complete_scores, np.concatenate(batches, axis=1)))
        for method, sample in draws.items():
            group["algorithms"][method]["ci95"] = _ci95(sample)
        for first, second in combinations(draws, 2):
            group["paired_difference_ci95"][f"{first} minus {second}"] = _ci95(
                draws[first] - draws[second]
            )
    return group


def summarize(cases: Iterable[dict], *, repeats: int = 2000) -> dict:
    """Score algorithms overall, by gripper, by object category, and by both.

    Each object-instance/gripper pair has equal weight within its group after
    averaging its placements and seeds. Missing observations suppress the
    affected method's ranking scores in that group. Rankings and intervals
    use placements eligible for all methods. Each method retains its own
    eligibility counts. Eligible cases with empty candidate sets score zero.
    Trial counts, success rates and diagnostics use every measured rank
    from complete cases. Flow counts pool measured evidence at each stage from
    every case, including partially observed trials. Missing counts and rates
    with an empty measured denominator are reported as null.
    """
    if repeats < 1:
        raise ValueError("Cases and positive bootstrap repetitions are required")
    methods = set()
    population = defaultdict(dict)
    scene_order = {}
    excluded = 0
    for index, case in enumerate(cases):
        obj = (case["category"], case["object"])
        pair = (obj, case["gripper"])
        scene = (pair, case.get("placement", "default"), case.get("seed", 0))
        method = case["algorithm"]
        methods.add(method)
        # Concurrent cases arrive as they finish. Reduce their trials now, then
        # aggregate the compact observations in the original suite order.
        position = case.get("_suite_index", index)
        scene_order[scene] = min(scene_order.get(scene, position), position)
        if method in population[scene]:
            raise ValueError(f"Duplicate benchmark case {scene} for {method}")
        if "exclusion_reason" in case:
            # A present null entry is an explicit exclusion. An absent method
            # still represents missing work, as does an incomplete score.
            population[scene][method] = None
            excluded += 1
            continue
        scores = _case_metrics(case)
        population[scene][method] = (
            scores,
            _case_observations(case["trials"]) if scores is not None else None,
            _case_flow(case),
        )

    if not population:
        raise ValueError("Cases and positive bootstrap repetitions are required")
    methods = sorted(methods)
    groups = defaultdict(list)
    for scene in sorted(population, key=scene_order.__getitem__):
        pair, _, _ = scene
        observations = population[scene]
        shared = all(result is not None for result in observations.values())
        (category, _), hand = pair
        for key in ((None, None), (hand, None), (None, category), (hand, category)):
            groups[key].append((pair, observations, shared))

    overall = _group_summary(groups.pop((None, None), []), methods, repeats)
    missing = sum(stats["missing_cases"] for stats in overall["algorithms"].values())
    report = {
        "complete": missing == 0,
        "missing_cases": missing,
        "excluded_cases": excluded,
        "overall": overall,
        "by_gripper": {},
        "by_category": {},
        "by_gripper_category": {},
    }
    for (hand, category), scenes in groups.items():
        result = _group_summary(scenes, methods, repeats)
        if category is None:
            report["by_gripper"][hand] = result
        elif hand is None:
            report["by_category"][category] = result
        else:
            report["by_gripper_category"].setdefault(hand, {})[category] = result
    return report
