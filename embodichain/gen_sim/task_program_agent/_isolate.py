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

"""Linux bubblewrap isolation, memory guard, and GPU serialization helpers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any

__all__: list[str] = []

DEFAULT_ADMIT_GIB = 6.0
DEFAULT_STOP_GIB = 3.5
HARD_MIN_STOP_GIB = 2.5
DEFAULT_GPU_PYTHONPATH = "/src:/src/extensions/src:/job"
EVAL_GPU_PYTHONPATH = "/src:/src/extensions/src"


def sandbox(
    work: Path,
    *,
    gpu: bool,
    python: Path | None = None,
    pythonpath: str | None = None,
    ro_binds: Sequence[tuple[Path, str]] = (),
    rw_binds: Sequence[tuple[Path, str]] = (),
    masked_paths: Sequence[str] = (),
    omp_threads: int = 2,
) -> list[str]:
    """Build an explicit bubblewrap mount namespace.

    The model client gets network access without GPU/assets; the simulator gets
    offline GPU access (`--unshare-net`) without credentials or home mounts.
    Optional ``masked_paths`` hide task directories and resolved component
    files inside ``/src`` without masking unrelated SDK files.

    Args:
        work: Working directory exposed at ``/job``.
        gpu: Select the offline simulator rather than the model client.
        python: Simulator Python environment prefix, defaulting to the current one.
        pythonpath: Module search path inside the sandbox.
        ro_binds: Read-only host paths and their sandbox destinations.
        rw_binds: Writable host paths and their sandbox destinations.
        masked_paths: Source paths to hide after binding the checkout.
        omp_threads: OpenMP thread limit for the simulator.

    Returns:
        Bubblewrap argument prefix to prepend to the sandboxed command.
    """
    argv = [
        "bwrap",
        "--die-with-parent",
        "--unshare-user",
        "--unshare-pid",
        "--unshare-uts",
        "--unshare-ipc",
        "--clearenv",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--symlink",
        "usr/sbin",
        "/sbin",
        "--bind",
        str(work),
        "/job",
        "--chdir",
        "/job",
    ]
    etc_paths = [
        "ld.so.cache",
        "alternatives",
        "localtime",
        "fonts",
        "passwd",
        "group",
    ]
    env = {
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "HOME": "/tmp",
        "SHELL": "/bin/bash",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": "0",
    }
    if gpu:
        argv += [
            "--unshare-net",
            "--ro-bind",
            "/sys",
            "/sys",
            "--ro-bind",
            str(python or Path(sys.prefix)),
            "/opt/py",
        ]
        for node in (
            "nvidia0",
            "nvidiactl",
            "nvidia-modeset",
            "nvidia-uvm",
            "nvidia-uvm-tools",
            "nvidia-caps",
            "dri",
        ):
            if Path("/dev", node).exists():
                argv += ["--dev-bind", "/dev/" + node, "/dev/" + node]
        etc_paths += ["vulkan", "glvnd"]
        threads = str(max(1, int(omp_threads)))
        env.update(
            PATH="/opt/py/bin:/usr/bin:/bin",
            PYTHONPATH=(DEFAULT_GPU_PYTHONPATH if pythonpath is None else pythonpath),
            CUDA_VISIBLE_DEVICES="0",
            SDL_VIDEODRIVER="dummy",
            OMP_NUM_THREADS=threads,
            MKL_NUM_THREADS=threads,
            OPENBLAS_NUM_THREADS=threads,
            WARP_CACHE_PATH="/cache/warp",
            XDG_CACHE_HOME="/cache",
            TORCHINDUCTOR_CACHE_DIR="/cache/torch",
            CUDA_CACHE_PATH="/cache/cuda",
            TORCHINDUCTOR_COMPILE_THREADS="1",
            EMBODICHAIN_DATA_ROOT="/data",
            HF_HUB_OFFLINE="1",
        )
    else:
        etc_paths += ["ssl/certs", "hosts", "resolv.conf", "nsswitch.conf"]
        if pythonpath is not None:
            env["PYTHONPATH"] = pythonpath
    for name in etc_paths:
        path = "/etc/" + name
        if Path(path).exists():
            argv += ["--ro-bind", path, path]
    for src, dst in ro_binds:
        argv += ["--ro-bind", str(src), dst]
    for src, dst in rw_binds:
        argv += ["--bind", str(src), dst]
    source = next((src for src, dst in ro_binds if dst == "/src"), None)
    for masked in masked_paths:
        if not masked.startswith("/"):
            raise ValueError(f"Masked sandbox path must be absolute: {masked!r}")
        if (
            source is not None
            and masked.startswith("/src/")
            and (source / masked.removeprefix("/src/")).is_file()
        ):
            argv += ["--ro-bind", "/dev/null", masked]
        else:
            argv += ["--tmpfs", masked, "--remount-ro", masked]
    for key, value in env.items():
        argv += ["--setenv", key, value]
    return argv


def available() -> int:
    """Return host ``MemAvailable`` in KiB.

    Returns:
        Available system memory in KiB.
    """
    with open("/proc/meminfo", encoding="utf-8") as stream:
        return int(
            next(row.split()[1] for row in stream if row.startswith("MemAvailable:"))
        )


def gpu_free_mib() -> int | None:
    """Return free VRAM in MiB on GPU 0, or ``None`` if unavailable.

    Returns:
        Free device memory in MiB, or None if it cannot be queried.
    """
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return int(lines[0]) if lines else None


@contextmanager
def serial_lock(
    lock_paths: Sequence[Path], *, timeout_seconds: float = 3600.0
) -> Iterator[float]:
    """Acquire exclusive file locks in stable order and yield wait duration.

    Args:
        lock_paths: Host resource locks, acquired in stable path order.
        timeout_seconds: Maximum wait in seconds to acquire the locks.

    Yields:
        Elapsed lock acquisition time in seconds.
    """
    start = time.monotonic()
    handles = []
    try:
        for path in sorted({p.resolve() for p in lock_paths}):
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.open("a+b")
            handles.append(handle)
            while True:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() - start > timeout_seconds:
                        raise TimeoutError(f"Timed out waiting for lock {path}")
                    time.sleep(0.5)
        yield time.monotonic() - start
    finally:
        for handle in reversed(handles):
            try:
                fcntl.flock(handle, fcntl.LOCK_UN)
            finally:
                handle.close()


@contextmanager
def child(
    command: list[str],
    log: Path,
    *,
    admit_gib: float = DEFAULT_ADMIT_GIB,
    **kwargs: Any,
) -> Iterator[subprocess.Popen]:
    """Spawn an owned process group and guarantee full group teardown.

    Args:
        command: Argument vector for the child process.
        log: Fresh log file for stderr and, by default, stdout.
        admit_gib: Minimum available host RAM for admission, in GiB.
        **kwargs: Additional subprocess.Popen options, including a stdout override.

    Yields:
        The running process, owned until the context exits.
    """
    if admit_gib < HARD_MIN_STOP_GIB:
        raise ValueError(f"admit_gib must be >= {HARD_MIN_STOP_GIB}")
    free_kib = available()
    if free_kib <= int(admit_gib * 1024**2):
        raise MemoryError(
            f"Host MemAvailable {free_kib / 1024**2:.2f} GiB <= "
            f"{admit_gib:.2f} GiB admission floor"
        )
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("xb") as stream:
        proc = subprocess.Popen(
            command,
            start_new_session=True,
            stderr=stream,
            stdout=kwargs.pop("stdout", stream),
            **kwargs,
        )
        try:
            yield proc
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(3)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            proc.wait()


def check(
    start: float,
    seconds: float,
    stats: dict,
    *,
    stop_gib: float = DEFAULT_STOP_GIB,
    stats_lock: threading.Lock | None = None,
) -> None:
    """Enforce wall-clock deadline and host memory floor strictly above 2 GiB.

    Args:
        start: Monotonic start time in seconds.
        seconds: Wall-clock budget in seconds.
        stats: Mutable execution counters and resource telemetry.
        stop_gib: Available host RAM floor during execution, in GiB.
        stats_lock: Optional lock guarding shared memory samples.
    """
    if stop_gib < HARD_MIN_STOP_GIB:
        raise ValueError(f"stop_gib must be >= {HARD_MIN_STOP_GIB}")
    free = available()
    if stats_lock is not None:
        with stats_lock:
            stats["minimum_kib"] = min(stats.get("minimum_kib", free), free)
    else:
        stats["minimum_kib"] = min(stats.get("minimum_kib", free), free)
    if free <= int(stop_gib * 1024**2):
        raise MemoryError(
            f"Host MemAvailable {free / 1024**2:.2f} GiB <= "
            f"{stop_gib:.2f} GiB safety floor (protecting 2 GiB hard limit)"
        )
    if time.monotonic() - start > seconds:
        raise TimeoutError(f"Wall deadline exceeded ({seconds:.1f}s)")
