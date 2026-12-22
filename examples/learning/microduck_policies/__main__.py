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

"""Evaluate a public MicroDuck policy in EmbodiChain DexUni."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from embodichain.extensions.playground.scenarios.microduck._catalog import REPLAYS
from embodichain.extensions.playground.scenarios.microduck._runtime import (
    DEFAULT_CACHE,
    resolve_inputs,
    run_scene,
)

ROOT = Path(__file__).resolve().parents[3]


def _run_case(args: argparse.Namespace, name: str) -> None:
    replay = REPLAYS[name]
    if replay.group == "318" and args.checkpoint is None:
        raise ValueError(
            "The 318 Lab jump requires an explicitly supplied --checkpoint."
        )
    seed = replay.seed if args.seed is None else args.seed
    paths = resolve_inputs(
        name, args.cache, seed=seed, prepare=args.prepare, checkpoint=args.checkpoint
    )
    if args.prepare:
        print(f"Prepared {name} in {args.cache}")
        return

    from embodichain.learning.rl.policy_evaluation.report import write_evaluation_report
    from embodichain.extensions.playground.scenarios.microduck._replay import CONTROL_HZ

    args.output.mkdir(parents=True, exist_ok=True)
    trace_factory = None
    if args.trace:
        from ._scene_trace import SceneTrace

        trace_factory = SceneTrace
    report = run_scene(
        name,
        paths,
        seed=seed,
        steps=round((args.duration or replay.seconds) * CONTROL_HZ),
        video=None if args.no_video else args.output / f"{name}.mp4",
        trace_factory=trace_factory,
        trace_path=args.output / "traces" / f"{name}.npz",
    )
    report["report"] = str(
        write_evaluation_report(args.output / "reports" / name, report)
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)


def _batch(args: argparse.Namespace) -> None:
    logs = args.output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    rows = []
    failed = False
    for name, replay in REPLAYS.items():
        if replay.group == "318":
            continue
        command = [
            sys.executable,
            "-m",
            "examples.learning.microduck_policies",
            "--policy",
            name,
            "--cache",
            str(args.cache),
            "--output",
            str(args.output),
        ]
        if args.no_video:
            command.append("--no-video")
        if args.trace:
            command.append("--trace")
        if args.seed is not None:
            command.extend(("--seed", str(args.seed)))
        if args.duration is not None:
            command.extend(("--duration", str(args.duration)))
        log_path = logs / f"{name}.log"
        with log_path.open("w") as stream:
            status = subprocess.run(
                command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False
            )
        marker = '{"policy":'
        values = [
            line[line.index(marker) :]
            for line in log_path.read_text(errors="replace").splitlines()
            if marker in line
        ]
        if status.returncode == 0 and values:
            rows.append(json.loads(values[-1]))
            print(f"{name}: completed", flush=True)
        else:
            failed = True
            rows.append({"policy": name, "status": "error", "log": str(log_path)})
            print(f"{name}: see {log_path}", flush=True)
    (args.output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    if failed:
        raise SystemExit(1)


def main() -> None:
    """Prepare or replay a versioned MicroDuck actor."""
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--policy", choices=REPLAYS)
    choice.add_argument("--all", action="store_true")
    choice.add_argument("--list", action="store_true")
    parser.add_argument(
        "--prepare", action="store_true", help="Fetch pinned assets and exit"
    )
    parser.add_argument(
        "--native", action="store_true", help="Use the native DexUni World (default)"
    )
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/microduck_policy_replays")
    )
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument(
        "--trace", action="store_true", help="Record poses and a local geometry sidecar"
    )
    parser.add_argument("--duration", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--checkpoint", type=Path, help="Supply a local ONNX with the catalog digest"
    )
    args = parser.parse_args()
    if args.duration is not None and not 0.02 <= args.duration < float("inf"):
        parser.error("--duration must be finite and contain a 20 ms control step")
    if args.checkpoint is not None and args.policy is None:
        parser.error("--checkpoint requires one --policy")
    if args.list:
        for name, replay in REPLAYS.items():
            local = " (local ONNX)" if replay.group == "318" else ""
            print(f"{name:24s} {replay.group:10s} {replay.motion}{local}")
        return
    args.cache, args.output = (
        args.cache.expanduser().resolve(),
        args.output.expanduser().resolve(),
    )
    if args.policy:
        _run_case(args, args.policy)
    elif args.prepare:
        for name, replay in REPLAYS.items():
            if replay.group != "318":
                _run_case(args, name)
    else:
        _batch(args)


if __name__ == "__main__":
    main()
