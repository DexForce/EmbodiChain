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

"""Audit node ownership and terminal pytest results before accepting a CI run."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys
from typing import Any

__all__ = ["audit_lane", "merge_reports", "partition", "write_report"]


def partition(
    plan: dict[str, Any], markers: dict[str, list[str]], distributed_test: str
) -> dict[str, list[str]]:
    """Use the post-conftest markers, including per-parameter overrides."""

    def selectors(field: str) -> set[str]:
        return {
            path.rstrip("/")
            for lane, paths in plan.get(field, {}).items()
            if lane not in {"docs", "slow-docs"}
            for path in paths
        }

    regular = selectors("lanes")
    slow = selectors("slow_lanes")
    full = plan["mode"] == "full"
    deferred = set(plan.get("deferred_gpu", []))
    if full and deferred:
        raise ValueError("full coverage cannot defer GPU files")
    groups: dict[str, list[str]] = defaultdict(list)
    for node, tags in markers.items():
        file = node.split("::", 1)[0]
        is_slow = "slow" in tags and not full
        paths = slow if is_slow else regular
        if file not in paths and not any(str(p) in paths for p in Path(file).parents):
            continue
        if "gpu" in tags:
            lane = "distributed" if file == distributed_test else "gpu"
            if lane == "gpu" and not is_slow and file in deferred:
                continue
        elif "requires_sim" in tags:
            lane = "sim"
        else:
            lane = "fast"
        groups[("slow-" if is_slow else "") + lane].append(node)
    if not groups or (plan["mode"] in {"full", "full-pr"} and not groups.get("gpu")):
        raise RuntimeError("Unexpected empty test inventory")
    return dict(groups)


def _require_exact(expected: list[str], actual: list[str], scope: str) -> None:
    """Count each node exactly once, including skips and setup errors."""
    counts = Counter(actual)
    missing = set(expected) - counts.keys()
    extra = counts.keys() - set(expected)
    duplicates = [node for node, count in counts.items() if count != 1]
    if missing or extra or duplicates:
        raise RuntimeError(
            f"{scope} coverage mismatch: missing={len(missing)}, "
            f"unexpected={len(extra)}, duplicate={len(duplicates)}. "
            f"Examples: {sorted(missing)[:3]} {sorted(extra)[:3]} {duplicates[:3]}"
        )


def audit_lane(directory: Path, nodes: list[str]) -> dict[str, float]:
    """Require successful setup, call (unless skipped) and teardown for each node."""
    phases: dict[str, list[str]] = defaultdict(list)
    skipped: set[str] = set()
    durations: dict[str, float] = defaultdict(float)
    for path in directory.glob("*.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["exitstatus"] != 0:
            raise RuntimeError(f"Unsuccessful pytest process: {path}")
        resources = report.get("native_final_resources")
        if resources is not None and any(resources.values()):
            raise RuntimeError(f"Unclean native teardown in {path}: {resources}")
        for row in report["phases"]:
            node = row["nodeid"]
            if row["outcome"] not in {"passed", "skipped"}:
                raise RuntimeError(f"Failed test phase: {node}")
            if row["phase"] == "setup" and row["outcome"] == "skipped":
                skipped.add(node)
            phases[row["phase"]].append(node)
            durations[node] += row["seconds"]
    for phase in ("setup", "call", "teardown"):
        required = nodes if phase != "call" else [n for n in nodes if n not in skipped]
        _require_exact(required, phases[phase], f"{directory.name}/{phase}")
    return dict(durations)


def write_report(
    output: Path,
    plan: dict[str, Any],
    groups: dict[str, list[str]],
    completed: dict[str, float],
    revision: str,
    markers: dict[str, list[str]],
) -> None:
    """Bind the per-job evidence to the same checkout, selection and frozen weights."""
    environment = {"python": sys.version.split()[0]}
    for package in ("pytest", "pytest-xdist", "torch", "dexsim-engine"):
        try:
            environment[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    signature = json.dumps(
        [plan, groups, markers, environment], sort_keys=True
    ).encode()
    payload = {
        "revision": revision,
        "environment": environment,
        "signature": hashlib.sha256(signature).hexdigest(),
        "expected": [node for nodes in groups.values() for node in nodes],
        "completed": list(completed),
        "gpu_times": {n: completed[n] for n in groups.get("gpu", []) if n in completed},
    }
    output.write_text(json.dumps(payload), encoding="utf-8")


def merge_reports(
    directory: Path, gpu_shards: int, history: Path | None = None
) -> None:
    """Check joint coverage before publishing one history for the next full run."""
    if gpu_shards < 0 or (gpu_shards and history is None):
        raise ValueError("Split runs require a positive shard count and history output")
    names = {"test-coverage-main"} | {
        f"test-coverage-gpu-{i}" for i in range(1, gpu_shards + 1)
    }
    if {p.name for p in directory.iterdir()} != names:
        raise RuntimeError(f"Expected coverage reports from {sorted(names)}")
    completed: list[str] = []
    weights: dict[str, float] = defaultdict(float)
    first = None
    for name in sorted(names):
        report = json.loads(
            (directory / name / "coverage.json").read_text(encoding="utf-8")
        )
        if report["revision"] != os.environ.get("GITHUB_SHA", "local"):
            raise RuntimeError("Coverage does not match the current commit")
        if first is None:
            first = report
        elif (
            report["signature"] != first["signature"]
            or report["expected"] != first["expected"]
        ):
            raise RuntimeError("Test jobs used different plans or inventories")
        completed.extend(report["completed"])
        for node, seconds in report["gpu_times"].items():
            weights[node.split("::", 1)[0]] += seconds
    if (
        not first
        or not first["expected"]
        or len(set(first["expected"])) != len(first["expected"])
    ):
        raise RuntimeError("Invalid coverage inventory")
    _require_exact(first["expected"], completed, "test gate")
    print(f"[CI] Verified {len(completed)} unique tests.")
    if gpu_shards and history is not None:
        history.parent.mkdir(parents=True, exist_ok=True)
        history.write_text(json.dumps(dict(weights), sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--gpu-shards", type=int, required=True)
    parser.add_argument("--history", type=Path)
    args = parser.parse_args()
    merge_reports(args.reports, args.gpu_shards, args.history)
