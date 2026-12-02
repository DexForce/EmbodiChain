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
"""Audit fixed-budget data provenance and report all five matched methods."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ._study_protocol import digest, read, schedule, snapshot_step, write

__all__ = ["report", "audit_training", "audit_evaluations", "resource_audit"]


def audit_training(
    root: Path, seed: int, arm: str, *, expected_updates: int | None = None
) -> dict[str, Any]:
    """Recount every update, original frame and H1/H20 phase-target boundary."""
    protocol = read(root / "protocol.json")
    directory = root / str(seed) / arm
    records = [
        json.loads(line)
        for line in (directory / "updates.jsonl").read_text().splitlines()
    ]
    total = protocol["updates"] if expected_updates is None else expected_updates
    assert [row["step"] for row in records] == list(range(1, total + 1))
    assert all(
        math.isfinite(row["loss"]) and len(row["ids"]) == len(row["frames"]) == 32
        for row in records
    )
    source_arm = "N" if arm == "F" else "D" if arm == "FD" else arm
    source = root / str(seed) / source_arm
    groups = len(schedule(protocol, source_arm))
    meta = {
        row["episode_id"]: row
        for generation in range(1, groups + 1)
        for row in read(source / f"group_{generation}.json")
    }
    expected = groups * 10
    assert set(meta) == set(range(expected))
    prefix = np.zeros((expected, 301, 3), dtype=np.int64)
    begin = np.zeros(expected, dtype=np.int64)
    end = np.zeros(expected, dtype=np.int64)
    horizons = np.zeros(expected, dtype=np.int64)
    allowed = {}
    for kind, name in [("nominal", "nominal"), ("student_labels", "corrective")]:
        allowed[kind] = {
            row["request_id"]
            for row in read(root / "manifests" / f"{seed}_{name}.json")["requests"]
        }
    published = {read(path)["sha256"] for path in source.glob("ck*/checkpoint.json")}
    archives = []
    for generation in range(1, groups + 1):
        phases = torch.load(
            source / f"phases_{generation}.pt", map_location="cpu", weights_only=True
        ).numpy()
        receipt = read(source / f"archive_receipt_{generation}.json")
        assert digest(Path(receipt["path"])) == receipt["file_sha256"]
        archives.append(
            {
                key: receipt[key]
                for key in [
                    "generation",
                    "file_sha256",
                    "tensor_bytes",
                    "compressed_bytes",
                    "archive_seconds",
                ]
            }
        )
        for slot in range(10):
            episode = (generation - 1) * 10 + slot
            row = meta[episode]
            assert row["request_id"] in allowed[row["source"]]
            begin[episode], end[episode], horizons[episode] = (
                row["begin"],
                row["end"],
                row["supervision_horizon"],
            )
            assert horizons[episode] == (20 if row["source"] == "nominal" else 1)
            if row["policy"] is not None:
                assert row["policy"] in published
                assert row["policy_snapshot_step"] == snapshot_step(
                    protocol, source_arm, generation
                )
            assert np.all(
                (phases[slot, row["begin"] : row["end"]] >= 0)
                & (phases[slot, row["begin"] : row["end"]] < 3)
            )
            for stage in range(3):
                prefix[episode, 1:, stage] = np.cumsum(phases[slot] == stage)
    ids = np.asarray([row["ids"] for row in records])
    frames = np.asarray([row["frames"] for row in records])
    assert np.all((frames >= begin[ids]) & (frames < end[ids]))
    ends = np.minimum(frames + horizons[ids], end[ids])
    expected_counts = (prefix[ids, ends] - prefix[ids, frames]).sum(1)
    observed_counts = np.asarray([row["valid_actions"] for row in records])
    assert np.array_equal(expected_counts, observed_counts)
    initial = root / str(seed) / "initial"
    weights = directory / f"ck{total}/weights.pt"
    start, done = read(directory / "start.json"), read(directory / "done.json")
    checkpoint = read(weights.parent / "checkpoint.json")
    assert digest(weights) == done["weights_sha256"] == checkpoint["sha256"]
    assert (
        digest(initial / "ck0/weights.pt")
        == start["initial_sha256"]
        == read(initial / "bootstrap.json")["weights_sha256"]
    )
    assert (
        digest(initial / "norm_stats.json")
        == start["norm_sha256"]
        == checkpoint["stats_sha256"]
    )
    model = torch.load(weights, weights_only=True, map_location="cpu", mmap=True)
    assert all(
        bool(torch.isfinite(value).all())
        for value in model.values()
        if isinstance(value, torch.Tensor) and value.is_floating_point()
    )
    receipt = read(root / f"jobs/train-{seed}-{arm}/worker_exit.json")
    assert (
        receipt["worker_exit_code"] == 0 and not receipt["display_exited_before_worker"]
    )
    assert set(ids.flatten().tolist()) == set(meta)
    live = sum(row["live_count"] for row in records)
    assert live == (total * 8 if arm in ("N", "D") else 0)
    credits = []
    if arm in ("N", "D"):
        credits = [
            value
            for line in (directory / "releases.jsonl").read_text().splitlines()
            for value in json.loads(line)["committed_draws"]
        ]
        assert (groups <= 2 or credits) and (not credits or min(credits) >= 192)
    attempts = [
        json.loads(line)
        for path in [initial / "attempts.jsonl", source / "attempts.jsonl"]
        for line in path.read_text().splitlines()
    ]
    initial_attempts = sum(
        len(json.loads(line)["requests"])
        for line in (initial / "attempts.jsonl").read_text().splitlines()
    )
    all_attempts = sum(len(row["requests"]) for row in attempts)
    retained_frames = int((end - begin).sum())
    unique_phase_frames = (
        prefix[np.arange(expected), end] - prefix[np.arange(expected), begin]
    ).sum(0)
    assert int(unique_phase_frames.sum()) == retained_frames
    return {
        "passed": True,
        "updates": total,
        "anchors": total * 32,
        "actual_worker_exit": 0,
        "initial_sha256": start["initial_sha256"],
        "normalizer_sha256": start["norm_sha256"],
        "weights_sha256": done["weights_sha256"],
        "used_episodes": expected,
        "valid_actions_GTS": observed_counts.sum(0).tolist(),
        "live_draws": live,
        "minimum_live_release_credit": min(credits) if credits else None,
        "archive_bytes": sum(row["compressed_bytes"] for row in archives),
        "archive_tensor_bytes": sum(row["tensor_bytes"] for row in archives),
        "archive_write_seconds": sum(row["archive_seconds"] for row in archives),
        "archives": archives,
        "collection": {
            "new_rollout_attempts": (
                0 if arm in ("F", "FD") else all_attempts - initial_attempts
            ),
            "reused_rollout_attempts": (
                all_attempts if arm in ("F", "FD") else initial_attempts
            ),
            "source_nominal_attempts": sum(
                len(row["requests"]) for row in attempts if row["kind"] == "nominal"
            ),
            "source_corrective_attempts": sum(
                len(row["requests"])
                for row in attempts
                if row["kind"] == "student_labels"
            ),
            "source_attempted_control_states": all_attempts * 300,
            "retained_label_frames": retained_frames,
            "retained_label_frames_GTS": unique_phase_frames.tolist(),
        },
    }


def audit_evaluations(root: Path) -> dict[str, Any]:
    """Recompute the final20 physical condition independently of score summaries."""
    protocol = read(root / "protocol.json")
    batches = 0
    hovering = defaultdict(
        lambda: {"ever_aligned_hover12": 0, "final_aligned_hover12": 0}
    )
    for seed in protocol["seeds"]:
        for arm in protocol["arms"]:
            for offset in range(0, 500, 50):
                directory = root / f"{seed}/{arm}/confirmation_24000/batch_{offset}"
                score = read(directory / "score.json")
                trace = torch.load(
                    directory / "trace_0.pt", weights_only=True, map_location="cpu"
                )
                actions = torch.load(
                    directory / "actions_0.pt", weights_only=True, map_location="cpu"
                )
                assert trace.shape == (300, 50, 19) and actions.shape == (300, 50, 87)
                assert bool(torch.isfinite(trace).all()) and bool(
                    torch.isfinite(actions).all()
                )
                stable = (trace[-20:, :, 17] > 0.5).all(0)
                assert stable.tolist() == [
                    row["final_stable"] for row in score["records"]
                ]
                assert int(stable.sum()) == score["counts"]["final_stable"]
                red, blue, tcp = trace[..., 3:6], trace[..., :3], trace[..., 6:9]
                hold = (
                    ((red[..., :2] - blue[..., :2]).norm(dim=-1) < 0.04)
                    & (red[..., 2] - blue[..., 2] > 0.0468 + 0.04)
                    & ((tcp - red).norm(dim=-1) < 0.08)
                    & (trace[..., 12:14].abs().amax(-1) < 0.035)
                )
                hovering[f"{seed}/{arm}"]["ever_aligned_hover12"] += int(
                    hold.unfold(0, 12, 1).all(-1).any(0).sum()
                )
                hovering[f"{seed}/{arm}"]["final_aligned_hover12"] += int(
                    hold[-12:].all(0).sum()
                )
                assert (
                    float(
                        (
                            actions[..., [26, 30, 34]]
                            - actions[..., [10, 14, 18]]
                            - 0.5 * actions[..., :3]
                        )
                        .abs()
                        .max()
                    )
                    < 2e-6
                )
                assert (
                    float((actions[..., [58, 62, 66]] - trace[..., 3:6]).abs().max())
                    < 1e-6
                )
                assert (
                    read(root / f"jobs/eval-{seed}-{arm}-{offset}/worker_exit.json")[
                        "worker_exit_code"
                    ]
                    == 0
                )
                batches += 1
    for offset in range(0, 500, 50):
        paired = read(root / f"paired_checks/confirmation_{offset}.json")
        assert (
            paired["seeds"] == protocol["seeds"] and paired["arms"] == protocol["arms"]
        )
    return {
        "passed": True,
        "batches": batches,
        "policy_episodes": batches * 50,
        "shared_scene_ids": 500,
        "all_paired_initials_matched": True,
        "hover_diagnostics": dict(hovering),
        "hover_definition": "Observable proxy: red-blue XY <4cm, red center >8.68cm above blue, TCP-red <8cm, both finger-position magnitudes <3.5cm; held for12controls. Final hover uses the last12controls. This does not replace the expert's qualified-grasp predicate.",
    }


def resource_audit(root: Path) -> dict[str, Any]:
    """Merge per-device job reservations and enforce the actual GPU exclusions."""
    protocol = read(root / "protocol.json")
    rows = [read(path) for path in (root / "jobs").glob("*/complete.json")]
    spans = defaultdict(list)
    for row in rows:
        assert row["worker_exit_code"] == 0
        assert row["index"] not in protocol["excluded_gpu_indices"]
        assert row["uuid"] not in protocol["excluded_gpu_uuids"]
        spans[row["uuid"]].append((row["start"], row["end"]))
    events = []
    seconds = 0.0
    for uuid, intervals in spans.items():
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        seconds += sum(end - start for start, end in merged)
        for start, end in merged:
            events.extend([(start, 1, uuid), (end, -1, uuid)])
    active = set()
    maximum = 0
    for _, change, uuid in sorted(events, key=lambda row: (row[0], row[1])):
        active.discard(uuid) if change < 0 else active.add(uuid)
        maximum = max(maximum, len(active))
    assert maximum <= 2
    development = []
    for directory in sorted((root / "preflight").glob("attempt_*")):
        retired = list(directory.glob("retired*.json"))
        for job in (directory / "jobs").glob("*"):
            actual = job / "worker_exit.json"
            start = job / "safe_start.json"
            if actual.exists():
                receipt = read(actual)
                seconds_used = receipt["end"] - receipt["start"]
                inferred = False
            elif start.exists() and retired:
                receipt = read(start)
                seconds_used = max(0, read(retired[0])["unix"] - receipt["unix"])
                inferred = True
            else:
                continue
            assert receipt["index"] not in protocol["excluded_gpu_indices"]
            assert receipt["uuid"] not in protocol["excluded_gpu_uuids"]
            development.append(
                {
                    "job": str(job),
                    "gpu_hours": seconds_used / 3600,
                    "retirement_endpoint_inferred": inferred,
                }
            )
    return {
        "passed": True,
        "completed_jobs": len(rows),
        "union_GPU_hours": seconds / 3600,
        "maximum_distinct_devices": maximum,
        "excluded_indices_never_used": True,
        "job_receipts": rows,
        "shared_bootstrap_GPU_hours": sum(
            read(path)["gpu_hours"]
            for path in (root / "jobs").glob("bootstrap-*/complete.json")
        ),
        "preflight_development_GPU_hours": sum(row["gpu_hours"] for row in development),
        "preflight_development_jobs": development,
        "scope": "Child-job wall reservations; queue excluded. Device memory is global telemetry, not isolated process GPU allocation.",
    }


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def report(root: Path) -> None:
    """Write actual results, audits and exactly three complete comparison tables."""
    protocol = read(root / "protocol.json")
    results = {"protocol": protocol, "training_audits": {}, "panels": {}, "paired": {}}
    results["evaluation_audit"] = audit_evaluations(root)
    costs, stages, ranking = [], [], []
    for seed in protocol["seeds"]:
        initial_hashes = set()
        normalizer_hashes = set()
        for arm in protocol["arms"]:
            key = f"{seed}/{arm}"
            audit = audit_training(root, seed, arm)
            results["training_audits"][key] = audit
            initial_hashes.add(audit["initial_sha256"])
            normalizer_hashes.add(audit["normalizer_sha256"])
            score = read(root / f"{seed}/{arm}/confirmation_24000/score.json")
            results["panels"][key] = score
            jobs = [
                read(root / f"jobs/train-{seed}-{arm}/complete.json"),
                *[
                    read(root / f"jobs/eval-{seed}-{arm}-{offset}/complete.json")
                    for offset in range(0, 500, 50)
                ],
            ]
            replay = read(root / f"{seed}/{arm}/replay_progress.json")
            costs.append(
                [
                    seed,
                    arm,
                    f"{sum(row['gpu_hours'] for row in jobs):.3f}",
                    max(row["peak_device_memory_mib"] for row in jobs),
                    f"{max(row['peak_process_tree_rss_bytes'] for row in jobs) / 2**30:.2f}",
                    audit["used_episodes"],
                    audit["collection"]["new_rollout_attempts"],
                    audit["collection"]["reused_rollout_attempts"],
                    audit["collection"]["retained_label_frames"],
                    sum(audit["valid_actions_GTS"]),
                    f"{audit['archive_bytes']/2**30:.2f}",
                    f"{replay['pacing_wait_seconds']:.1f}",
                ]
            )
            count = score["counts"]
            stages.append(
                [
                    seed,
                    arm,
                    count["lift_red"],
                    count["place_red"],
                    count["release_red"],
                    count["final_stable"],
                    results["evaluation_audit"]["hover_diagnostics"][key][
                        "final_aligned_hover12"
                    ],
                    (
                        f"{100*count['place_red']/count['lift_red']:.1f}%"
                        if count["lift_red"]
                        else "n/a"
                    ),
                    (
                        f"{100*count['final_stable']/count['place_red']:.1f}%"
                        if count["place_red"]
                        else "n/a"
                    ),
                ]
            )
        assert len(initial_hashes) == len(normalizer_hashes) == 1
    assert (
        len(
            {
                read(root / f"{seed}/initial/bootstrap.json")["weights_sha256"]
                for seed in protocol["seeds"]
            }
        )
        == 3
    )
    for arm in protocol["arms"]:
        rates = [
            results["panels"][f"{seed}/{arm}"]["counts"]["final_stable"] / 5
            for seed in protocol["seeds"]
        ]
        ranking.append(
            [arm, *[f"{value:.1f}%" for value in rates], f"{np.mean(rates):.2f}%"]
        )
    for first, second in [
        ("D", "B"),
        ("D", "N"),
        ("F", "N"),
        ("FD", "D"),
        ("FD", "F"),
        ("B", "F"),
    ]:
        gaps = []
        for seed in protocol["seeds"]:
            a, b = [results["panels"][f"{seed}/{arm}"] for arm in [first, second]]
            assert [row["request_id"] for row in a["records"]] == [
                row["request_id"] for row in b["records"]
            ]
            gaps.append(
                [
                    int(x["final_stable"]) - int(y["final_stable"])
                    for x, y in zip(a["records"], b["records"], strict=True)
                ]
            )
        array = np.asarray(gaps)
        delta = array.mean(0)
        rng = np.random.default_rng(614001)
        boot = [delta[rng.integers(0, 500, 500)].mean() * 100 for _ in range(10000)]
        results["paired"][f"{first}-{second}"] = {
            "mean_gain_pp": float(array.mean() * 100),
            "seed_gains_pp": (array.mean(1) * 100).tolist(),
            "scene_bootstrap_CI95_pp": np.quantile(boot, [0.025, 0.975]).tolist(),
            "scope": "shared-scene sampling conditional on these3trained policies; not training-seed uncertainty",
        }
    results["resources"] = resource_audit(root)
    write(root / "results.json", results)
    text = [
        "# Matched StackCube offline / batch DAgger / ODS comparison",
        "",
        "All five methods use the same reactive expert, q1, model, normalization, phase/anchor loss and fixed24k updates. N/D/B retain all valid RGB and labels losslessly. N acquires300nominal episodes; B/D acquire300nominal+240corrective. Collection and effective supervision costs are not equal across the DAgger factor.",
        "",
        "## Time & Memory",
        "",
        _table(
            [
                "Seed",
                "Arm",
                "Train+eval GPUh",
                "Global device MiB",
                "Tree RSS GiB",
                "Used episodes",
                "New attempts",
                "Reused attempts",
                "Unique label frames",
                "Valid actions",
                "Source archive GiB",
                "Wait seconds",
            ],
            costs,
        ),
        "",
        "GPUh measures job wall reservations, not utilization-integrated or exclusive GPU use. Device memory is global sampled telemetry. F/FD reuse the source archives and acquisition attempts. N/D/B reuse their seed's shared first-ten bootstrap. Unique label frames count retained states; valid actions count their actual training reuse. Shared bootstrap and preflight costs are separate.",
        "",
        "## Success & Other Metrics",
        "",
        _table(
            [
                "Seed",
                "Arm",
                "Lift/500",
                "Place/500",
                "Release/500",
                "Stable/500",
                "Final hover/500",
                "Place/lift",
                "Stable/place",
            ],
            stages,
        ),
        "",
        "Every50-scene panel is a fresh process, paired on the same allowed GPU across all15models, with exact initial RGB/state bytes. Success requires the last20of300native control steps to remain physically stable. Privileged expert poses/phases never enter policy inputs.",
        results["evaluation_audit"]["hover_definition"],
        "",
        "## Leaderboard",
        "",
        _table(
            ["Arm", *map(str, protocol["seeds"]), "Mean stable"],
            sorted(ranking, key=lambda row: -float(row[-1][:-1])),
        ),
        "",
        "N: nominal ODS; D: ODS+denseDAgger; B: synchronous disk-backed roundwise DAgger without OnlineDataEngine; F: offline BC on exact N-used corpus; FD: offline BC on exact D-used corpus. F/FD have all source data from their first update and are availability/replay references, not interactive DAgger algorithms.",
        "",
        "Paired scene intervals do not quantify training-seed uncertainty. D−B compares the complete streaming versus roundwise supply schedule; it is not a single engine-kernel attribution. FD−D and F−N hold each respective source corpus fixed while changing availability/replay. FD−F also includes additional correction data and its collection cost.",
        "",
        "## Paired results",
        "",
        json.dumps(results["paired"], indent=2),
        "",
        f"Formal union device reservations: {results['resources']['union_GPU_hours']:.3f}GPUh. Maximum study GPUs: {results['resources']['maximum_distinct_devices']}. GPUs6and7 were excluded at selection and worker admission.",
        f"Shared bootstrap: {results['resources']['shared_bootstrap_GPU_hours']:.3f} GPUh; preflight/development, including failed and retired attempts: {results['resources']['preflight_development_GPU_hours']:.3f} GPUh. Retired jobs without an exit receipt use the recorded administrative retirement time as an approximate endpoint.",
    ]
    (root / "report.md").write_text("\n".join(text) + "\n")
