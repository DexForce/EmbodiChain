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
"""Run each native evaluation scene in one fresh sequential Python process.

The enclosing GPU job owns the lease, display and process group. This wrapper
never allocates another GPU and never runs concurrent children. Cold-start and
cleanup time belong to its reported wall time. Forkserver is not qualified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

__all__ = ["run", "main"]

_INIT_SEED = 615601
_COUNTERS = (
    "attempted_queries",
    "valid_labels",
    "query_purity_checks",
    "actual_substitutions",
)


def _read(path: Path) -> Any:
    def invalid(value: str) -> Any:
        raise ValueError(f"Nonfinite JSON constant {value}")

    return json.loads(path.read_bytes(), parse_constant=invalid)


def _write(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _admission(root: Path) -> dict[str, Any]:
    """Verify the inherited single device without acquiring or changing a lease."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise ValueError("Exactly one GPU must be inherited from the enclosing job")
    last_err: Exception | None = None
    result = None
    for attempt in range(3):
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "-i",
                    visible,
                    "--query-gpu=index,uuid",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                text=True,
                capture_output=True,
                timeout=60,
            )
            break
        except subprocess.TimeoutExpired as exc:
            last_err = exc
            if attempt == 2:
                raise
            time.sleep(2.0)
    assert result is not None
    rows = list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
    if len(rows) != 1:
        raise ValueError("Inherited visibility does not identify one physical GPU")
    index, uuid = int(rows[0][0]), rows[0][1]
    protocol = _read(root / "protocol.json")
    excluded = set(protocol["excluded_gpu_indices"])
    if any(type(value) is not int or value < 0 for value in excluded):
        raise ValueError("Protocol GPU exclusions must be nonnegative integers")
    if index in excluded or uuid in protocol["excluded_gpu_uuids"]:
        raise ValueError("Inherited GPU violates this study's exclusion contract")
    return {"index": index, "uuid": uuid}


def _stop_tree(process: subprocess.Popen) -> None:
    """Stop this child and descendants while preserving the outer process group."""
    import psutil

    try:
        parent = psutil.Process(process.pid)
        targets = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        targets = []
    for target in reversed(targets):
        try:
            target.terminate()
        except psutil.NoSuchProcess:
            pass
    if process.poll() is None:
        process.terminate()
    _, alive = psutil.wait_procs(targets, timeout=5)
    for target in alive:
        try:
            target.kill()
        except psutil.NoSuchProcess:
            pass
    if alive:
        psutil.wait_procs(alive, timeout=5)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def _launch(
    command: list[str], *, source: Path, log: Path, timeout: float
) -> dict[str, Any]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = (
        str(source) + os.pathsep + environment.get("PYTHONPATH", "")
    )
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["EMBODICHAIN_SIM_EXIT_PROCESS"] = "0"
    started = time.monotonic()
    with log.open("xb") as stream:
        # No setsid/start_new_session: the enclosing _gpu.job owns this group.
        process = subprocess.Popen(
            command,
            cwd=source,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        info: dict[str, Any] = {
            "pid": process.pid,
            "pgid": os.getpgid(process.pid),
            "outer_pgid": os.getpgrp(),
            "timed_out": False,
        }
        try:
            if info["pgid"] != info["outer_pgid"]:
                raise RuntimeError("Native child escaped the enclosing process group")
            info["exit_code"] = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            info["timed_out"] = True
            _stop_tree(process)
            info["exit_code"] = process.returncode
        except BaseException:
            _stop_tree(process)
            raise
    info.update(wall_seconds=time.monotonic() - started, log_sha256=_digest(log))
    return info


def _check_child(
    receipt: dict[str, Any],
    request: dict[str, Any],
    args: argparse.Namespace,
    expected: dict[str, str | None],
    gpu: Mapping[str, Any],
    case: Path,
) -> dict[str, Any]:
    """Require an actual complete native run and exact provenance before aggregation."""
    if (
        receipt["status"] != "complete"
        or receipt["scenes"] != 1
        or len(receipt["results"]) != 1
    ):
        raise ValueError("Native child did not complete exactly one scene")
    for key, value in {
        "task": args.task,
        "mode": args.mode,
        "seed": _INIT_SEED,
        "horizon": 300,
        "stable_window": 20,
        "disturbance": args.disturbance,
        **expected,
    }.items():
        if receipt.get(key) != value:
            raise ValueError(f"Child provenance/contract mismatch: {key}")
    if (
        receipt["gpu"].get("uuid") != gpu["uuid"]
        or receipt["gpu"].get("index") != gpu["index"]
    ):
        raise ValueError("Native child used a different physical GPU")
    result = receipt["results"][0]
    if (
        result["request_id"] != request["request_id"]
        or result["scene_seed"] != request["seed"]
    ):
        raise ValueError("Native child changed the frozen scene identity or seed")
    if (
        result["controls"] != 300
        or result.get("error")
        or result.get("finite_motion") is not True
    ):
        raise ValueError(
            "Native scene has an error or lacks the full 300-control horizon"
        )
    scene = case / "native/scene_000"
    initial = _read(scene / "initial.json")
    if initial["request"] != request:
        raise ValueError("Child initial declaration differs from the frozen request")
    trace = scene / "trace.npz"
    if _digest(trace) != result["trace_sha256"]:
        raise ValueError("Native trace SHA differs from the scene result")
    with np.load(trace, allow_pickle=False) as data:
        if (
            data["qpos"].ndim != 2
            or len(data["qpos"]) != 301
            or data["actions"].shape != (300, data["qpos"].shape[1])
        ):
            raise ValueError(
                "Native trace does not contain 301 states and 300 full-joint actions"
            )
        if (
            not np.array_equal(data["elapsed"], np.arange(301))
            or not data["controller_step_committed"].all()
        ):
            raise ValueError(
                "Native control commitments or elapsed sequence are invalid"
            )
        if (
            not np.isfinite(data["qpos"]).all()
            or not np.isfinite(data["actions"]).all()
        ):
            raise ValueError("Native child contains nonfinite joints/actions")
        if args.mode == "evaluate":
            if any(receipt.get(key) != 0 for key in _COUNTERS):
                raise ValueError(
                    "Autonomous native child queried/substituted an expert"
                )
            if (
                data["expert_labels"].size
                or data["control_source"].shape != (300,)
                or not np.all(data["control_source"] == "student")
            ):
                raise ValueError(
                    "Autonomous native trace contains expert supervision/control"
                )
    if not (scene / "initial.npz").is_file():
        raise ValueError("Native child lacks the original initial RGB/state archive")
    return result


def run(
    args: argparse.Namespace,
    *,
    native_command: Sequence[str] | None = None,
    admission: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one scene at a time; injected command/admission support CPU fixtures only.

    Formal CLI execution always invokes the frozen native entry point and checks
    the inherited physical GPU. Independent verify_eval remains responsible for
    recomputing physical scores and releasing exact paired-input conclusions.
    """
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    receipt: dict[str, Any] = {
        "status": "running",
        "task": args.task,
        "mode": args.mode,
        "seed": args.seed,
        "scenes": 0,
        "results": [],
        "child_receipts": [],
        "horizon": 300,
        "stable_window": 20,
        "disturbance": args.disturbance,
        "backend": args.backend,
        "execution_isolation": "fresh_python_subprocess_per_scene",
        "unix_started": started,
        "attempted_scenes": 0,
        "completed_scenes": 0,
        "source_receipt_sha256": None,
        "checkpoint_sha256": None,
        "normalizer_sha256": None,
        "manifest_sha256": None,
        "query_purity_checks": 0,
        "attempted_queries": 0,
        "valid_labels": 0,
        "actual_substitutions": 0,
        "success": 0,
        "baseline_success": 0,
        "max_concurrent_children": 1,
        "lease_owner": "enclosing_gpu_job",
        "wall_time_scope": "validation, process cold-start, native control, artifact IO and child cleanup; outer GPU queue excluded",
        "paired_inputs_verified": False,
        "fixture_command_injected": native_command is not None,
        "fixture_admission_injected": admission is not None,
    }
    _write(output / "receipt.json", receipt)
    try:
        if args.backend != "spawn":
            raise NotImplementedError(
                "forkserver is not implemented/native-byte-qualified; use --backend spawn"
            )
        if args.seed != _INIT_SEED:
            raise ValueError(
                f"This study requires the fixed evaluation initialization seed {_INIT_SEED}"
            )
        if not math.isfinite(args.child_timeout) or args.child_timeout <= 0:
            raise ValueError("Child timeout must be finite and positive")
        if not 0 <= args.videos <= 3:
            raise ValueError("Retain at most the first three preselected scene videos")
        if args.mode == "evaluate":
            if (
                args.checkpoint is None
                or args.normalizer is None
                or args.student_probe
                or args.disturbance != "none"
            ):
                raise ValueError(
                    "Autonomous evaluation requires checkpoint/normalizer, with no expert probe or disturbance"
                )
        elif args.student_probe:
            if (
                args.checkpoint is None
                or args.normalizer is None
                or args.disturbance != "none"
            ):
                raise ValueError(
                    "Student-state shadow qualification requires checkpoint/normalizer and no imposed disturbance"
                )
        elif args.checkpoint is not None or args.normalizer is not None:
            raise ValueError(
                "Expert mode with a model requires explicit --student-probe"
            )
        root = args.root.resolve(strict=True)
        source = (root / "src").resolve(strict=True)
        source_receipt = root / "source_receipt.json"
        source_sha = _digest(source_receipt)
        for relative, expected_sha in _read(source_receipt).items():
            path = (source / relative).resolve(strict=True)
            if not path.is_relative_to(source) or _digest(path) != expected_sha:
                raise ValueError("Frozen source differs: " + relative)
        manifest = args.manifest.resolve(strict=True)
        payload = _read(manifest)
        requests = (
            payload
            if isinstance(payload, list)
            else payload.get("requests", payload.get("scenes"))
        )
        count = len(requests) if args.scenes is None else args.scenes
        if type(count) is not int or not 1 <= count <= len(requests):
            raise ValueError("Scene budget must be within the complete frozen manifest")
        requests = requests[:count]
        ids = [request["request_id"] for request in requests]
        if len(ids) != len(set(ids)) or any(
            not isinstance(identity, str) or not identity for identity in ids
        ):
            raise ValueError("Frozen scene identities must be unique nonempty strings")
        if any(
            type(request["seed"]) is not int or request["seed"] < 0
            for request in requests
        ):
            raise ValueError("Scene reset seeds must be explicit nonnegative integers")
        checkpoint = args.checkpoint.resolve(strict=True) if args.checkpoint else None
        normalizer = args.normalizer.resolve(strict=True) if args.normalizer else None
        frozen = {
            "checkpoint_sha256": _digest(checkpoint) if checkpoint else None,
            "normalizer_sha256": _digest(normalizer) if normalizer else None,
        }
        gpu = dict(admission) if admission is not None else _admission(root)
        receipt.update(
            gpu=gpu,
            scenes=count,
            source_receipt_sha256=source_sha,
            manifest_sha256=_digest(manifest),
            **frozen,
            isolated_evaluator_sha256=_digest(Path(__file__)),
            native_evaluator_sha256=_digest(
                source / "scripts/benchmark/learning/ods_dagger/_native.py"
            ),
            original_manifest_path=str(manifest),
            student_probe=args.student_probe,
            video_selection="first up to three frozen request IDs, selected before viewing",
        )
        shutil.copyfile(manifest, output / "manifest.json")
        command_prefix = (
            list(native_command)
            if native_command is not None
            else [sys.executable, "-m", "scripts.benchmark.learning.ods_dagger._native"]
        )
        for index, request in enumerate(requests):
            if (
                _digest(source_receipt) != source_sha
                or _digest(manifest) != receipt["manifest_sha256"]
            ):
                raise ValueError(
                    "Frozen source receipt or original manifest changed during evaluation"
                )
            for key, path in (
                ("checkpoint_sha256", checkpoint),
                ("normalizer_sha256", normalizer),
            ):
                if path is not None and _digest(path) != frozen[key]:
                    raise ValueError(
                        "Frozen model/normalization changed during evaluation"
                    )
            case = output / "children" / f"case_{index:03d}"
            case.mkdir(parents=True)
            one = case / "request.json"
            _write(one, {"requests": [request]})
            expected = {**frozen, "manifest_sha256": _digest(one)}
            command = command_prefix + [
                "--root",
                str(root),
                "--task",
                args.task,
                "--mode",
                args.mode,
                "--seed",
                str(_INIT_SEED),
                "--scenes",
                "1",
                "--manifest",
                str(one),
                "--output",
                str(case / "native"),
                "--disturbance",
                args.disturbance,
                "--videos",
                "1" if index < args.videos else "0",
            ]
            if checkpoint is not None:
                command += [
                    "--checkpoint",
                    str(checkpoint),
                    "--normalizer",
                    str(normalizer),
                ]
            child: dict[str, Any] = {
                "request_id": request["request_id"],
                "status": "running",
                "receipt_path": str((case / "native/receipt.json").relative_to(output)),
                "manifest_sha256": expected["manifest_sha256"],
                "log_path": str((case / "worker.log").relative_to(output)),
            }
            receipt["attempted_scenes"] += 1
            receipt["child_receipts"].append(child)
            _write(output / "receipt.json", receipt)
            child.update(
                _launch(
                    command,
                    source=source,
                    log=case / "worker.log",
                    timeout=args.child_timeout,
                )
            )
            child_path = case / "native/receipt.json"
            if child_path.exists():
                child["receipt_sha256"] = _digest(child_path)
                actual = _read(child_path)
                child["native_status"] = actual.get("status")
                # Preserve all actual result evidence even if the worker failed
                # during a later cleanup step. No replacement success is invented.
                if len(actual.get("results", [])) == 1:
                    result = actual["results"][0]
                    receipt["results"].append(result)
                    scene = case / "native/scene_000"
                    if scene.is_dir():
                        (output / f"scene_{index:03d}").symlink_to(
                            scene.relative_to(output), target_is_directory=True
                        )
                for key in _COUNTERS:
                    receipt[key] += actual.get(key, 0)
                receipt["success"] = sum(
                    bool(row.get("success")) for row in receipt["results"]
                )
                receipt["baseline_success"] = sum(
                    bool(row.get("baseline_success")) for row in receipt["results"]
                )
            else:
                actual = None
            if child["timed_out"] or child["exit_code"] != 0 or actual is None:
                child["status"] = "failed"
                raise RuntimeError(
                    f"Scene {request['request_id']} failed: timeout={child['timed_out']}, exit={child['exit_code']}"
                )
            if (
                _digest(source_receipt) != source_sha
                or _digest(manifest) != receipt["manifest_sha256"]
            ):
                raise ValueError(
                    "Frozen source receipt or original manifest changed during the child"
                )
            for key, path in (
                ("checkpoint_sha256", checkpoint),
                ("normalizer_sha256", normalizer),
            ):
                if path is not None and _digest(path) != frozen[key]:
                    raise ValueError(
                        "Frozen model/normalization changed during the child"
                    )
            _check_child(actual, request, args, expected, gpu, case)
            child["status"] = "complete"
            receipt["completed_scenes"] += 1
            _write(output / "receipt.json", receipt)
            print(
                json.dumps(
                    {
                        "completed": receipt["completed_scenes"],
                        "scenes": count,
                        "request_id": request["request_id"],
                        "child_pid": child["pid"],
                    }
                ),
                flush=True,
            )
        if len({child["pid"] for child in receipt["child_receipts"]}) != count:
            raise RuntimeError(
                "A child PID was unexpectedly reused during this bounded evaluation"
            )
        if len(receipt["results"]) != count:
            raise RuntimeError(
                "Aggregate result denominator differs from the frozen requests"
            )
        receipt["status"] = "complete"
    except BaseException as problem:
        receipt.update(status="failed", failure=f"{type(problem).__name__}: {problem}")
        if (
            receipt["child_receipts"]
            and receipt["child_receipts"][-1]["status"] == "running"
        ):
            receipt["child_receipts"][-1]["status"] = "failed"
    finally:
        receipt["unix_finished"] = time.time()
        receipt["wall_seconds"] = receipt["unix_finished"] - started
        _write(output / "receipt.json", receipt)
    return receipt


def main() -> None:
    """Select strict autonomous evaluation or an explicitly separate oracle probe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=("push", "stack"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--normalizer", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=_INIT_SEED)
    parser.add_argument("--scenes", type=int)
    parser.add_argument("--mode", choices=("evaluate", "expert"), default="evaluate")
    parser.add_argument("--student-probe", action="store_true")
    parser.add_argument(
        "--disturbance",
        choices=("none", "hold17", "hold_burst", "gripper_burst", "joint_offset"),
        default="none",
    )
    parser.add_argument("--backend", choices=("spawn", "forkserver"), default="spawn")
    parser.add_argument("--child-timeout", type=float, default=180.0)
    parser.add_argument("--videos", type=int, default=3)
    args = parser.parse_args()

    def interrupted(number: int, frame: Any) -> None:
        raise InterruptedError(
            f"Enclosing job interrupted evaluation with signal {number}"
        )

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        result = run(args)
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(
        json.dumps(
            {
                "status": result["status"],
                "output": str(args.output.resolve()),
                "completed_scenes": result["completed_scenes"],
                "scenes": result["scenes"],
            }
        ),
        flush=True,
    )
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
