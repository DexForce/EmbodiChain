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
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Iterator

import psutil

from ._protocol import digest, read, write, journal

__all__ = ["reserve", "job", "validate_visible_device", "eligible_devices"]
_held = threading.local()
_quarantined_leases: list[int] = []


def _smi(*args: str) -> str:
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            return subprocess.check_output(
                ["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                text=True,
                timeout=60,
            )
        except subprocess.TimeoutExpired as exc:
            last_err = exc
            time.sleep(2 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _exclusions(protocol: dict[str, Any]) -> tuple[set[int], set[str]]:
    indices = set(protocol["excluded_gpu_indices"])
    if any(type(index) is not int or index < 0 for index in indices):
        raise ValueError("Excluded GPU indices must be nonnegative integers")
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
def reserve(
    root: Path, label: str, *, preferred_uuid: str | None = None
) -> Iterator[str]:
    """Hold one of two experiment slots and an idle allowed device lease."""
    protocol = read(root / "protocol.json")
    _exclusions(protocol)
    if preferred_uuid is not None:
        validate_visible_device(protocol, preferred_uuid)
    slots = Path(protocol.get("experiment_slot_directory", root / "leases"))
    slots.mkdir(exist_ok=True)
    write(root / "queues" / f"{label}.json", {"status": "waiting", "unix": time.time()})
    while True:
        try:
            occupied = {
                line.strip()
                for line in _smi("--query-compute-apps=gpu_uuid").splitlines()
                if line.strip()
            }
            rows = list(
                csv.reader(
                    _smi(
                        "--query-gpu=index,uuid,memory.used,utilization.gpu"
                    ).splitlines(),
                    skipinitialspace=True,
                )
            )
        except subprocess.TimeoutExpired:
            time.sleep(15)
            continue
        choices = eligible_devices(rows, occupied, protocol)
        if preferred_uuid is not None:
            choices = [choice for choice in choices if choice["uuid"] == preferred_uuid]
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
                        try:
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
                        except subprocess.TimeoutExpired:
                            memory, utilization = str(peak_gpu), "0"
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
                        _held.cleanup_failed = False
                        try:
                            yield uuid
                        finally:
                            _held.uuid = None
                            quarantined = getattr(_held, "cleanup_failed", False)
                            if quarantined:
                                # Keep both locks alive in this coordinator if
                                # an owned process could not be stopped.
                                _quarantined_leases.extend(
                                    (os.dup(study_lock.fileno()), os.dup(lock.fileno()))
                                )
                            write(
                                root / "queues" / f"{label}.json",
                                {
                                    "status": (
                                        "quarantined" if quarantined else "released"
                                    ),
                                    "uuid": uuid,
                                    "unix": time.time(),
                                    "cleanup_survivors": (
                                        getattr(_held, "cleanup_survivors", [])
                                        if quarantined
                                        else []
                                    ),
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


def _cleanup_worker(
    worker: subprocess.Popen,
    descendants: dict[int, psutil.Process],
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Stop the owned session and observed descendants before releasing its lease."""
    errors: list[str] = []
    observed = dict(descendants)

    def live() -> list[psutil.Process]:
        try:
            parent = psutil.Process(worker.pid)
            observed[parent.pid] = parent
            observed.update(
                (child.pid, child) for child in parent.children(recursive=True)
            )
        except psutil.NoSuchProcess:
            pass
        for process in psutil.process_iter(("pid", "status")):
            try:
                if os.getpgid(process.pid) == worker.pid:
                    observed[process.pid] = process
            except (OSError, psutil.Error):
                continue
        result = []
        for process in observed.values():
            try:
                if process.is_running() and process.status() not in (
                    psutil.STATUS_ZOMBIE,
                    psutil.STATUS_DEAD,
                ):
                    result.append(process)
            except psutil.NoSuchProcess:
                continue
        return result

    def stop(signum: int, processes: list[psutil.Process]) -> None:
        try:
            os.killpg(worker.pid, signum)
        except ProcessLookupError:
            pass
        except OSError as error:
            errors.append(f"group signal {signum}: {error}")
        for process in processes:
            try:
                process.send_signal(signum)
            except psutil.NoSuchProcess:
                pass
            except psutil.Error as error:
                errors.append(f"pid {process.pid} signal {signum}: {error}")

    def wait() -> list[psutil.Process]:
        deadline = time.monotonic() + timeout
        while True:
            worker.poll()  # Reap the direct child, including its zombie state.
            remaining = live()
            if not remaining or time.monotonic() >= deadline:
                return remaining
            time.sleep(0.05)

    remaining = live()
    terminated = [process.pid for process in remaining]
    killed: list[int] = []
    if remaining:
        stop(signal.SIGTERM, remaining)
        remaining = wait()
    if remaining:
        killed = [process.pid for process in remaining]
        stop(signal.SIGKILL, remaining)
        remaining = wait()
    if worker.poll() is not None:
        worker.wait(timeout=0)
    return dict(
        complete=not remaining,
        term_pids=terminated,
        kill_pids=killed,
        remaining_pids=[process.pid for process in remaining],
        errors=errors,
    )


def _run(root: Path, directory: Path, args: list[str], uuid: str) -> None:
    protocol = read(root / "protocol.json")
    identity = validate_visible_device(protocol, uuid)
    environment = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=uuid,
        PYTHONPATH=":".join(
            str(value)
            for value in (
                protocol.get("package_metadata"),
                root / "src",
                protocol["runtime_python_path"],
            )
            if value
        ),
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        EMBODICHAIN_SIM_EXIT_PROCESS="0",
        HF_HUB_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        STACKCUBE_PANDA_URDF=protocol["panda_urdf"],
    )
    command = [sys.executable, "-Bu", *args]
    start, monotonic = time.time(), time.perf_counter()
    write(
        directory / "safe_start.json",
        dict(
            command=command,
            **identity,
            unix=start,
            admission=_held.admission,
            source_receipt_sha256=digest(root / "source_receipt.json"),
        ),
    )
    display = worker = None
    observed_children: dict[int, psutil.Process] = {}
    peak_rss = peak_gpu = 0
    early_display_exit = False
    primary_error: str | None = None
    cleanup_error: str | None = None
    cleanup: dict[str, Any] = {"complete": True, "worker_started": False}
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
                    start_new_session=True,
                )
                while worker.poll() is None:
                    try:
                        process = psutil.Process(worker.pid)
                        children = process.children(recursive=True)
                        observed_children.update(
                            (child.pid, child) for child in children
                        )
                        rss = sum(
                            p.memory_info().rss
                            for p in [process, *children]
                            if p.is_running()
                        )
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
                        peak_rss, peak_gpu = max(peak_rss, rss), max(
                            peak_gpu, int(memory)
                        )
                        journal(
                            directory / "resources.jsonl",
                            dict(
                                unix=time.time(),
                                monotonic_ns=time.monotonic_ns(),
                                process_tree_rss_bytes=rss,
                                device_memory_mib=int(memory),
                                device_utilization_percent=int(utilization),
                            ),
                        )
                    except (psutil.Error, ValueError):
                        pass
                    early_display_exit |= display.poll() is not None
                    time.sleep(2)
                if worker.returncode:
                    raise RuntimeError(
                        f"Worker exited {worker.returncode}; see {directory / 'run.log'}"
                    )
        except BaseException as error:
            primary_error = f"{type(error).__name__}: {error}"
            raise
        finally:
            # The worker and its producer own the GPU. Stop them while the lease
            # and display still exist, including on telemetry failure or cancellation.
            try:
                if worker is not None:
                    cleanup = _cleanup_worker(worker, observed_children)
                    if not cleanup["complete"]:
                        cleanup_error = f"Owned worker processes survived cleanup: {cleanup['remaining_pids']}"
            except BaseException as error:
                cleanup_error = f"{type(error).__name__}: {error}"
                cleanup = dict(complete=False, error=cleanup_error)
            if cleanup_error:
                _held.cleanup_failed = True
                _held.cleanup_survivors = cleanup.get("remaining_pids", [])
            if display is not None:
                try:
                    if display.poll() is None:
                        display.terminate()
                        try:
                            display.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            display.kill()
                            display.wait(timeout=5)
                    write(
                        directory / "display_exit.json",
                        {"exit_code": display.returncode},
                    )
                except BaseException as error:
                    cleanup_error = (
                        cleanup_error
                        or f"Display cleanup {type(error).__name__}: {error}"
                    )
            code = None if worker is None else worker.poll()
            result = dict(
                exit_code=code,
                worker_exit_code=code,
                **identity,
                start=start,
                end=time.time(),
                gpu_hours=(time.perf_counter() - monotonic) / 3600,
                peak_process_tree_rss_bytes=peak_rss,
                peak_device_memory_mib=peak_gpu,
                display_exited_before_worker=early_display_exit,
                worker_cleanup=cleanup,
                error=primary_error,
                cleanup_error=cleanup_error,
            )
            write(directory / "worker_exit.json", result)
            failed = primary_error is not None or cleanup_error is not None or code != 0
            write(directory / ("failure.json" if failed else "complete.json"), result)
            if cleanup_error is not None and primary_error is None:
                raise RuntimeError(cleanup_error)
