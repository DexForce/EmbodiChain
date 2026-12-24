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
from dataclasses import MISSING
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

from embodichain.utils import configclass
from embodichain.utils.utility import load_config

__all__: list[str] = []


@configclass
class Comparison:
    """Collection ranges and dataset checks for a single comparison."""

    ranges: list[list[int]] = MISSING
    clips: int = MISSING
    frames: int = MISSING
    threshold: float = MISSING

    def checkpoints(self) -> dict[int, int]:
        """Map collection number to repetitions, rejecting ambiguous intervals."""
        self.validate()
        if any(
            type(n) is not int or n < 1 for n in (self.clips, self.frames)
        ) or not math.isfinite(self.threshold):
            raise ValueError("Invalid comparison size or threshold")
        grid = {}
        last = 0
        for start, end, stride, repeat in self.ranges:
            if (
                any(type(n) is not int or n < 1 for n in (start, end, stride, repeat))
                or not last < start <= end
                or (end - start) % stride
            ):
                raise ValueError(
                    "Expected ordered inclusive checkpoint ranges and positive repeats"
                )
            grid.update(dict.fromkeys(range(start, end + 1, stride), repeat))
            last = end
        if not grid:
            raise ValueError("A comparison requires at least one checkpoint")
        return grid


def _timing(
    run: Path, stamps: Path, steps: tuple[int, ...]
) -> tuple[dict[int, float], dict[str, float]]:
    start, end = (
        datetime.fromisoformat(t).timestamp() for t in stamps.read_text().splitlines()
    )
    times = {
        step: (run / f"policy-{step:06d}.pt").stat().st_mtime - start for step in steps
    }
    elapsed = end - start
    if not (
        0 < times[steps[0]]
        and times[steps[-1]] <= elapsed + 1
        and all(times[a] < times[b] for a, b in zip(steps, steps[1:]))
    ):
        raise ValueError(
            "Use the original checkpoint timestamps and process start/end times"
        )
    if len(steps) == 1:
        return times, dict(wall_s=elapsed)
    num_envs = json.loads((run / "configs" / "train.json").read_text())["trainer"][
        "num_envs"
    ]
    per_step = (times[steps[-1]] - times[steps[0]]) / (steps[-1] - steps[0])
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


def _replay(
    policy: Path, root: Path, repeat: int, comparison: Comparison
) -> list[dict[str, Any]]:
    # Isolate native scene lifetimes. Cache only completed runs under the policy digest.
    with policy.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    reports = []
    for i in range(repeat):
        folder = root / policy.stem / "task-reward" / digest / f"run-{i+1}"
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
            or frames != comparison.frames
            or (
                "qualified" in result["metrics"]
                and result["metrics"]["turns"] != result["protocol"]["contact"]["turns"]
            )
            or len(names) != comparison.clips
            or len(set(names)) != comparison.clips
            or any("tracking_rmse" not in row for row in result["clips"])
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

    def error(key: str) -> float:
        values = [x["tracking_rmse"][key] for x in clips]
        if any(x is None for x in values):
            raise ValueError(f"Missing {key} measurement")
        return mean(values)

    row.update(
        root_cm=100 * error("root_pos"),
        body_cm=100 * error("body_pos"),
        body_deg=math.degrees(error("body_ori")),
        rot_deg=math.degrees(error("root_ori")),
    )
    if "joint" in metrics[0]:
        row.update(
            joint_rad=mean(m["joint"] for m in metrics),
            turns=sum(m["turns"] for m in metrics),
            passed=sum(m["passed"] for m in metrics),
        )
    if "qualified" in metrics[0]:
        row.update(
            contact_return=mean(m["contact_return"] for m in metrics),
            slip_mps=mean(m["slip"] for m in metrics),
            qualified=sum(m["qualified"] for m in metrics),
            head_frames=sum(m["head"] for m in metrics),
        )
    return row


def main() -> None:
    """Evaluate the selected comparison grid or just the final policy."""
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
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path(__file__).with_name("score_lafan1.yaml"),
        help="YAML comparison grid, repeats, target and dataset size",
    )
    parser.add_argument("--final-only", action="store_true")
    args = parser.parse_args()
    if not args.robot.isidentifier():
        parser.error("Expected a single robot label")
    comparison = Comparison(**load_config(args.protocol))
    grid = comparison.checkpoints()
    steps = tuple(grid)
    if args.final_only:
        steps = steps[-1:]
    times, summary = _timing(args.run, args.timing, steps) if args.timing else ({}, {})
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    expected = None
    for step in steps:
        batch = _replay(
            args.run / f"policy-{step:06d}.pt",
            args.output / args.robot,
            grid[step],
            comparison,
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
        hit = next((r for r in rows if r["score"] >= comparison.threshold), {})
        summary.update(first_step=hit.get("step"), first_s=hit.get("elapsed_s"))
    summary.update(robot=args.robot, comparison=comparison.to_dict(), final=rows[-1])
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
