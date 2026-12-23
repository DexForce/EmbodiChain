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

"""Replay a complete motion run and write the convergence and timing tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

__all__: list[str] = []

_STEPS = (
    *range(500, 15001, 500),
    *range(16000, 30001, 1000),
    *range(32500, 60001, 2500),
)


def _timing(run: Path, stamps: Path) -> tuple[dict[int, float], dict[str, float]]:
    start, end = (
        datetime.fromisoformat(t).timestamp() for t in stamps.read_text().splitlines()
    )
    times = {
        step: (run / f"policy-{step:06d}.pt").stat().st_mtime - start for step in _STEPS
    }
    elapsed = end - start
    if not (
        0 < times[500]
        and times[60000] <= elapsed + 1
        and all(times[a] < times[b] for a, b in zip(_STEPS, _STEPS[1:]))
    ):
        raise ValueError(
            "Use the original checkpoint timestamps and process start/end times"
        )
    num_envs = json.loads((run / "configs" / "train.json").read_text())["trainer"][
        "num_envs"
    ]
    per_step = (times[60000] - times[500]) / 59500
    return times, dict(
        wall_s=elapsed, steady_ms=1000 * per_step, transitions_per_s=num_envs / per_step
    )


def _comparison_key(report: dict[str, Any], step: int) -> tuple:
    """Bind every repetition and step to one physical task and scoring convention."""
    if report.get("iteration") != step:
        raise ValueError(f"Expected collection {step}, got {report.get('iteration')}")
    return (
        report["training"],
        report["identity"],
        report["protocol"],
        [(c["clip"], c["reference_steps"]) for c in report["clips"]],
        [(a["clip"], a["frame"], a["trials"]) for a in report.get("anchors", ())],
    )


def _replay(policy: Path, root: Path, repeat: int) -> list[dict[str, Any]]:
    # Isolate native scene lifetimes. Cache only completed runs under the policy digest.
    with policy.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    reports = []
    for i in range(repeat):
        folder = root / policy.stem / digest / f"run-{i+1}"
        report = folder / "evaluation.json"
        if not report.exists():
            folder.parent.mkdir(parents=True, exist_ok=True)
            # Publish only complete reports, even if a worker is interrupted.
            with tempfile.TemporaryDirectory(dir=folder.parent) as scratch:
                staging = Path(scratch) / folder.name
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).with_name("evaluate.py")),
                        str(policy),
                        "--output",
                        str(staging / report.name),
                    ],
                    check=True,
                )
                staging.rename(folder)
        result = json.loads(report.read_text())
        names = [clip["clip"] for clip in result["clips"]]
        frames = sum(clip["reference_steps"] + 1 for clip in result["clips"])
        if (
            not result["full_horizon"]
            or result["checkpoint_sha256"] != digest
            or frames != 441_140
            or (
                "qualified" in result["metrics"]
                and result["metrics"]["turns"] != result["protocol"]["turns"]
            )
            or len(names) != 40
            or len(set(names)) != 40
            or result["metrics"]["invalid"]
        ):
            raise ValueError(f"Incomplete or invalid evaluation: {report}")
        reports.append(result)
    return reports


def _pool(batch: list[dict[str, Any]]) -> dict[str, Any]:
    clips = [row for run in batch for row in run["clips"]]
    metrics = [run["metrics"] for run in batch]
    row = dict(
        score=mean(m["reward"] for m in metrics),
        complete=sum(m["complete"] for m in metrics),
        tests=len(clips),
    )
    if "root" in metrics[0]:
        row.update(
            root_cm=100 * mean(m["root"] for m in metrics),
            joint_rad=mean(m["joint"] for m in metrics),
            rot_deg=mean(m["rotation"] for m in metrics),
            turns=sum(m["turns"] for m in metrics),
            passed=sum(m["passed"] for m in metrics),
        )
        if "qualified" in metrics[0]:
            row.update(
                slip_mps=mean(m["slip"] for m in metrics),
                qualified=sum(m["qualified"] for m in metrics),
                head_frames=sum(m["head"] for m in metrics),
            )
    else:
        # A clip with no usable successor has no position measurement.
        def error(key: str) -> float:
            values = [x["tracking_rmse"][key] for x in clips]
            if any(x is None for x in values):
                raise ValueError(f"Missing {key} measurement")
            return mean(values)

        row.update(
            root_cm=100 * error("root_pos"),
            body_cm=100 * error("body_pos"),
            body_deg=math.degrees(error("body_ori")),
        )
    return row


def main() -> None:
    """Evaluate the published 57-step grid or just the final policy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "robot",
        nargs="?",
        default="tracking",
        help="Optional output label for the published comparison",
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--timing",
        type=Path,
        help="Two ISO 8601 timestamps bracketing the training process",
    )
    parser.add_argument("--final-only", action="store_true")
    args = parser.parse_args()
    if not args.robot.isidentifier():
        parser.error("Expected a single robot label")
    times, summary = _timing(args.run, args.timing) if args.timing else ({}, {})
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    expected = None
    for step in ((60000,) if args.final_only else _STEPS):
        batch = _replay(
            args.run / f"policy-{step:06d}.pt",
            args.output / args.robot,
            8 if step <= 9500 else 4,
        )
        for report in batch:
            key = _comparison_key(report, step)
            if expected is None:
                expected = key
            elif key != expected:
                raise ValueError(
                    f"Training run, physical model, motion or scoring protocol changed at collection {step}"
                )
        rows.append(dict(step=step, elapsed_s=times.get(step), **_pool(batch)))
    if not args.final_only:
        hit = next((r for r in rows if r["score"] >= 0.82), {})
        summary.update(first_step=hit.get("step"), first_s=hit.get("elapsed_s"))
    summary.update(robot=args.robot, final=rows[-1])
    stem = "final" if args.final_only else "curve"
    with (args.output / f"{stem}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = json.dumps(summary, allow_nan=False, indent=2)
    (args.output / f"{stem}.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
