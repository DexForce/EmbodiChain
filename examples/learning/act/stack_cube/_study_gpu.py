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
"""Bounded single-GPU admission and owned displays for the GPU10 study."""

from __future__ import annotations

from contextlib import contextmanager
import csv
import fcntl
import os
from pathlib import Path
import select
import subprocess
import sys
import threading
import time
from typing import Any, Iterator

import psutil

from ._study_protocol import digest, read, write

__all__ = ["reserve", "job", "validate_visible_device", "eligible_devices"]
_held = threading.local()


def _smi(*args: str) -> str:
    return subprocess.check_output(
        ["nvidia-smi", *args, "--format=csv,noheader,nounits"], text=True, timeout=15
    )


def _exclusions(protocol: dict[str, Any]) -> tuple[set[int], set[str]]:
    indices = set(protocol["excluded_gpu_indices"])
    if not {6, 7}.issubset(indices):
        raise ValueError("This study must exclude physical GPUs 6 and 7")
    return indices, set(protocol["excluded_gpu_uuids"])


def eligible_devices(
    rows: list[list[str]], occupied: set[str], protocol: dict[str, Any]
) -> list[dict[str, Any]]:
    """Reject excluded cards before considering utilization or process visibility."""
    indices, uuids = _exclusions(protocol)
    result = []
    for index, uuid, memory, utilization in rows:
        if int(index) in indices or uuid in uuids:
            continue
        if uuid in occupied or int(memory) >= 500 or int(utilization) >= 5:
            continue
        result.append(
            {
                "index": int(index),
                "uuid": uuid,
                "memory_used_mib": int(memory),
                "utilization_percent": int(utilization),
            }
        )
    return result


def validate_visible_device(
    protocol: dict[str, Any], uuid: str | None = None
) -> dict[str, Any]:
    """Enforce the exclusion even for direct CLI execution or a pinned UUID."""
    visible = uuid or os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise ValueError("A study worker requires exactly one visible GPU")
    index, resolved = next(
        csv.reader(
            _smi("-i", visible, "--query-gpu=index,uuid").splitlines(),
            skipinitialspace=True,
        )
    )
    indices, uuids = _exclusions(protocol)
    if int(index) in indices or resolved in uuids:
        raise RuntimeError(
            f"Forbidden study GPU: physical index {index}, UUID {resolved}"
        )
    return {"index": int(index), "uuid": resolved}


@contextmanager
def reserve(root: Path, label: str) -> Iterator[str]:
    """Hold one of two experiment slots and an idle allowed device lease."""
    protocol = read(root / "protocol.json")
    _exclusions(protocol)
    slots = root / "leases"
    slots.mkdir(exist_ok=True)
    write(root / "queues" / f"{label}.json", {"status": "waiting", "unix": time.time()})
    while True:
        occupied = {
            line.strip()
            for line in _smi("--query-compute-apps=gpu_uuid").splitlines()
            if line.strip()
        }
        rows = list(
            csv.reader(
                _smi("--query-gpu=index,uuid,memory.used,utilization.gpu").splitlines(),
                skipinitialspace=True,
            )
        )
        choices = eligible_devices(rows, occupied, protocol)
        for slot in range(2):
            with (slots / f"slot_{slot}.lease").open("a") as study_lock:
                try:
                    fcntl.flock(study_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                for choice in choices:
                    index, uuid = choice["index"], choice["uuid"]
                    lease = Path(protocol["gpu_lease_directory"]) / f"gpu{index}.lease"
                    with lease.open("a") as lock:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        if _smi("-i", uuid, "--query-compute-apps=pid").strip():
                            continue
                        memory, utilization = next(
                            csv.reader(
                                _smi(
                                    "-i",
                                    uuid,
                                    "--query-gpu=memory.used,utilization.gpu",
                                ).splitlines(),
                                skipinitialspace=True,
                            )
                        )
                        if int(memory) >= 500 or int(utilization) >= 5:
                            continue
                        validate_visible_device(protocol, uuid)
                        admission = {
                            **choice,
                            "slot": slot,
                            "unix": time.time(),
                            "compute_pids_at_admission": [],
                            "rechecked_memory_mib": int(memory),
                            "rechecked_utilization_percent": int(utilization),
                        }
                        write(root / "allocations" / f"{label}.json", admission)
                        write(
                            root / "queues" / f"{label}.json",
                            {"status": "running", **admission},
                        )
                        _held.uuid, _held.admission = uuid, admission
                        try:
                            yield uuid
                        finally:
                            _held.uuid = None
                            write(
                                root / "queues" / f"{label}.json",
                                {
                                    "status": "released",
                                    "uuid": uuid,
                                    "unix": time.time(),
                                },
                            )
                        return
        time.sleep(15)


def job(root: Path, label: str, args: list[str], uuid: str | None = None) -> None:
    """Run one worker with its actual exit status and an owned Xvfb display."""
    directory = root / "jobs" / label
    directory.mkdir(parents=True, exist_ok=False)
    if uuid is None:
        with reserve(root, label) as assigned:
            _run(root, directory, args, assigned)
    else:
        if getattr(_held, "uuid", None) != uuid:
            raise RuntimeError(
                "Pinned jobs require the caller's active reserve context"
            )
        _run(root, directory, args, uuid)


def _run(root: Path, directory: Path, args: list[str], uuid: str) -> None:
    protocol = read(root / "protocol.json")
    identity = validate_visible_device(protocol, uuid)
    environment = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=uuid,
        PYTHONPATH=f"{root / 'src'}:{protocol['runtime_python_path']}",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
    )
    command = [sys.executable, "-Bu", *args]
    start, monotonic = time.time(), time.perf_counter()
    write(
        directory / "safe_start.json",
        {
            "command": command,
            **identity,
            "unix": start,
            "admission": _held.admission,
            "source_receipt_sha256": digest(root / "source_receipt.json"),
        },
    )
    display = None
    peak_rss = peak_gpu = 0
    early_display_exit = False
    with (directory / "display.log").open("ab") as display_log:
        try:
            display = subprocess.Popen(
                [
                    "Xvfb",
                    "-displayfd",
                    "1",
                    "-screen",
                    "0",
                    "1280x1024x24",
                    "-nolisten",
                    "tcp",
                    "-ac",
                ],
                stdout=subprocess.PIPE,
                stderr=display_log,
                env=environment,
            )
            if not select.select([display.stdout], [], [], 20)[0]:
                raise RuntimeError("Owned Xvfb did not publish its display")
            number = display.stdout.readline().decode().strip()
            if not number.isdigit():
                raise RuntimeError("Owned Xvfb returned an invalid display")
            environment["DISPLAY"] = ":" + number
            environment.pop("XAUTHORITY", None)
            write(
                directory / "display.json",
                {"pid": display.pid, "display": environment["DISPLAY"]},
            )
            with (directory / "run.log").open("ab") as log:
                worker = subprocess.Popen(
                    command,
                    cwd=root / "src",
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                while worker.poll() is None:
                    try:
                        process = psutil.Process(worker.pid)
                        peak_rss = max(
                            peak_rss,
                            sum(
                                p.memory_info().rss
                                for p in [process, *process.children(recursive=True)]
                                if p.is_running()
                            ),
                        )
                        peak_gpu = max(
                            peak_gpu,
                            int(_smi("-i", uuid, "--query-gpu=memory.used").strip()),
                        )
                    except (psutil.Error, ValueError):
                        pass
                    early_display_exit |= display.poll() is not None
                    time.sleep(2)
                result = {
                    "exit_code": worker.returncode,
                    "worker_exit_code": worker.returncode,
                    **identity,
                    "start": start,
                    "end": time.time(),
                    "gpu_hours": (time.perf_counter() - monotonic) / 3600,
                    "peak_process_tree_rss_bytes": peak_rss,
                    "peak_device_memory_mib": peak_gpu,
                    "display_exited_before_worker": early_display_exit,
                }
                write(directory / "worker_exit.json", result)
                write(
                    directory
                    / ("complete.json" if worker.returncode == 0 else "failure.json"),
                    result,
                )
                if worker.returncode:
                    raise RuntimeError(f"Worker failed; see {directory / 'run.log'}")
        finally:
            if display is not None:
                if display.poll() is None:
                    display.terminate()
                    try:
                        display.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        display.kill()
                        display.wait(timeout=5)
                write(
                    directory / "display_exit.json", {"exit_code": display.returncode}
                )
