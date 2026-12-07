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
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

from ._catalog import (
    SOURCE_BRANCHES,
    REPLAYS,
    actor_path,
    fallback_for,
    fixture_path,
    require_download,
    source_path,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE = Path.home() / ".cache/embodichain/examples/microduck_policies"


def _run_case(args: argparse.Namespace, name: str) -> None:
    replay = REPLAYS[name]
    source_name = {"community": "playground", "hd": "hd"}.get(replay.group, "pollen")
    default_seed = {"basketball": 101, "long-jump": 43}.get(name, 28)
    seed = default_seed if args.seed is None else args.seed
    duration = replay.seconds if args.duration is None else args.duration
    if replay.group == "318" and args.checkpoint is None:
        raise ValueError(
            "The 318 Lab jump requires an explicitly supplied --checkpoint."
        )
    source = source_path(args.cache, source_name, prepare=args.prepare)
    bam = source_path(args.cache, "bam", prepare=args.prepare)
    checkpoint = (
        require_download(args.checkpoint.expanduser(), replay.sha256)
        if args.checkpoint is not None
        else actor_path(args.cache, replay, prepare=args.prepare)
    )
    fallback = fallback_for(replay)
    standby = (
        None
        if fallback is None
        else actor_path(args.cache, fallback, prepare=args.prepare)
    )
    fixture = (
        fixture_path(
            name, source, args.cache, replay.seconds, seed, prepare=args.prepare
        )
        if replay.group == "community"
        else None
    )
    if args.prepare:
        print(f"Prepared {name} in {args.cache}")
        return

    import torch  # noqa: F401  (load the SDK's CUDA dependencies before DexSim)
    import dexsim
    from dexsim.kit.motion_policy import RunOptions, create_motion_policy_evaluator
    from embodichain.learning.rl.policy_evaluation.report import write_evaluation_report

    from ._replay import CONTROL_HZ, OnnxActor, Rehearsal

    args.output.mkdir(parents=True, exist_ok=True)
    video = None if args.no_video else args.output / f"{name}.mp4"
    if video is not None:
        os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path[:0] = [str(source / "src"), str(bam)]

    actor = OnnxActor(checkpoint, standby)
    if fixture is not None:
        from ._fixture import NativeFixtureReplay

        host = NativeFixtureReplay(name, replay, fixture, video, seed=seed)
    else:
        host = Rehearsal(
            replay,
            source,
            video,
            seed,
            position_drives=replay.group == "official" and replay.motion == "sit",
        )
    with create_motion_policy_evaluator(
        options=RunOptions(headless=True),
        adapter=actor,
        environment=host,
    ) as evaluator:
        try:
            recorder = None
            if args.trace:
                from ._scene_trace import SceneTrace

                recorder = SceneTrace(host)
            result = evaluator.run(
                round(duration * CONTROL_HZ),
                input_provider=recorder.observe if recorder is not None else None,
            )
            sim = host.native.sim
            if not math.isclose(
                sim.simulation_time, result.simulation_time, abs_tol=1e-7
            ):
                raise RuntimeError(
                    "The DexUni World clock did not match the policy rollout"
                )
            if not math.isclose(
                host.native.data.time, sim.simulation_time, abs_tol=1e-7
            ):
                raise RuntimeError("The DexUni rigid solver reset during the rollout")
            report = {
                "policy": name,
                "backend": result.physics_backend,
                "provenance": {
                    "actor_url": replay.url,
                    "actor_sha256": replay.sha256,
                    "source_revision": SOURCE_BRANCHES[source_name][1],
                    "seed": seed,
                    "solver": "dexuni",
                    "dispatch": host.native.dispatch,
                    "native_physics_steps": sim.physics_step_index,
                    "dexsim_version": dexsim.__version__,
                },
                "control_steps": result.control_steps,
                "reason": result.reason,
                "seconds": result.simulation_time,
                "metrics": dict(result.metrics),
                "video": None if video is None else str(video),
            }
            if fixture is not None:
                report["provenance"]["scene_fixture"] = str(fixture)
            if recorder is not None:
                recorder.observe(evaluator.current_frame)
                trace_path = args.output / "traces" / f"{name}.npz"
                recorder.write(trace_path, name)
                report["scene_trace"] = str(trace_path)
            report["report"] = str(
                write_evaluation_report(args.output / "reports" / name, report)
            )
            print(json.dumps(report, ensure_ascii=False), flush=True)
        except Exception:
            traceback.print_exc()
            raise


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
