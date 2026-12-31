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

"""Offline GPU simulator bridge (`sim_python`) and independent multi-seed evaluator."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import threading
import time
from typing import Any

from embodichain.utils._yaml import safe_load_yaml

from ._diagnose import (
    SCHEMA_VERSION,
    aggregate_multi_seed_diagnosis,
    classify_first_failure,
    extract_terminal_events,
    format_diagnosis_summary,
    format_multi_seed_diagnosis_summary,
    run_diagnosis_sandboxed,
)
from ._isolate import (
    DEFAULT_ADMIT_GIB,
    DEFAULT_STOP_GIB,
    EVAL_GPU_PYTHONPATH,
    available,
    check,
    child,
    gpu_free_mib,
    sandbox,
    serial_lock,
)
from ._resident import DEFAULT_BOOT_TIMEOUT_S, ResidentSimWorker
from ._workspace import StagedJob, review_candidate

__all__: list[str] = []

DEFAULT_LOCK_PATH = Path("/tmp/embodichain_task_program_sim.lock")
MAX_EVAL_WORKERS = 4
DEFAULT_PER_WORKER_RAM_GIB = 2.5
DEFAULT_PER_WORKER_GPU_MIB = 1024
DEFAULT_LAUNCH_STAGGER_S = 1.5
_LABEL_DIR = Path("embodichain/grasp_annotator_cache/validated")
_COACD_DIR = Path("dexsim/convex_decomposition")
_HARDLINK_MIN_BYTES = 256 * 1024
_COPY_ONLY_NAMES = frozenset({"index", ".lock"})
_CONCISE_LOG_TAIL_BYTES = 1600
_MAX_INLINE_PROBE_CHARS = 1000
_NOISY_LOG_SUBSTRINGS = (
    "Generated conventional CPU tangent frames",
    "has degenerate or zero-area triangles",
)


def _format_concise_log_tail(
    log_path: Path,
    *,
    max_chars: int = _CONCISE_LOG_TAIL_BYTES,
    strip_demo_trace: bool = False,
) -> str:
    """Return a high-signal tail of a sim log without redundant JSON dumps or warning spam.

    The full unmodified log always remains on disk at ``/runs/<call>/sim.log``.
    """
    if not log_path.is_file():
        return ""
    # Read a generous window so stripping a ~30KB Failed demo trace line still reveals prior context.
    read_window = 96 * 1024 if strip_demo_trace else 16 * 1024
    raw = log_path.read_bytes()
    chunk = raw[-read_window:].decode("utf-8", errors="replace")
    kept: list[str] = []
    suppressed_noise = 0
    suppressed_traces = 0
    for line in chunk.splitlines():
        if "\r" in line:
            line = line.rsplit("\r", 1)[-1]
        stripped = line.strip()
        if not stripped:
            continue
        if strip_demo_trace and "Failed demo trace:" in line:
            suppressed_traces += 1
            continue
        if any(tok in line for tok in _NOISY_LOG_SUBSTRINGS):
            suppressed_noise += 1
            continue
        kept.append(line)
    notes: list[str] = []
    if suppressed_noise:
        notes.append(f"[{suppressed_noise} repetitive mesh/DexSim warnings omitted]")
    if suppressed_traces:
        notes.append(
            "[Failed demo trace JSON omitted from tail; already parsed in trajectory_summary]"
        )
    if notes:
        kept.append(" ".join(notes))
    joined = "\n".join(kept)
    if len(joined) > max_chars:
        joined = "...\n" + joined[-(max_chars - 4) :]
    return joined


def _resolve_worker_count(max_workers: int, num_tasks: int) -> int:
    """Validate and bound concurrent multi-seed worker count."""
    if max_workers < 1 or max_workers > MAX_EVAL_WORKERS:
        raise ValueError(
            f"max_workers must be in [1, {MAX_EVAL_WORKERS}], got {max_workers}"
        )
    return min(max_workers, max(1, num_tasks))


def _omp_threads_for_workers(workers: int) -> int:
    """Scale per-process native CPU threads to avoid oversubscription."""
    if workers <= 1:
        return 2
    cpus = os.cpu_count() or 4
    return min(2, max(1, cpus // (workers * 2)))


def _prepare_worker_cache(base_cache: Path, worker_cache: Path) -> None:
    """Hydrate an isolated per-worker cache from ``base_cache`` without shared mutable inodes.

    Large read-only artifacts (e.g. ``libdexsim-physics-gpu.so``, assembled meshes,
    content-addressed CUDA blobs, validated grasp ``.pt`` files) are hardlinked in
    O(1) space; small metadata, lock files, and mutable indices (e.g. ``cuda/index``)
    are copied so concurrent workers never race on shared inodes.
    """
    base_cache = base_cache.resolve()
    worker_cache = worker_cache.resolve()
    if worker_cache.exists():
        shutil.rmtree(worker_cache)
    worker_cache.mkdir(parents=True, exist_ok=True)
    if not base_cache.is_dir():
        return

    for root, dirs, files in os.walk(base_cache):
        rel_root = Path(root).relative_to(base_cache)
        # Skip transient worker dirs and lock dirs (each worker gets fresh locks).
        if rel_root == Path("."):
            dirs[:] = [d for d in dirs if d not in ("_workers", "data_locks")]
        dst_root = worker_cache / rel_root
        dst_root.mkdir(parents=True, exist_ok=True)
        if rel_root != Path("."):
            os.chmod(dst_root, stat.S_IMODE(Path(root).stat().st_mode))
        for fname in files:
            src_file = Path(root) / fname
            dst_file = dst_root / fname
            if fname in _COPY_ONLY_NAMES or fname.endswith(".lock"):
                shutil.copy2(src_file, dst_file)
                continue
            try:
                size = src_file.stat().st_size
            except OSError:
                continue
            if size >= _HARDLINK_MIN_BYTES:
                try:
                    os.link(src_file, dst_file)
                    continue
                except OSError as err:
                    if err.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES):
                        raise
            shutil.copy2(src_file, dst_file)


def _promote_worker_cache(worker_cache: Path, base_cache: Path) -> None:
    """Promote newly compiled cache entries from one worker back into a cold ``base_cache``."""
    if not worker_cache.is_dir():
        return
    base_cache.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(worker_cache):
        rel_root = Path(root).relative_to(worker_cache)
        if rel_root == Path("."):
            dirs[:] = [d for d in dirs if d not in ("_workers", "data_locks")]
        dst_root = base_cache / rel_root
        dst_root.mkdir(parents=True, exist_ok=True)
        if rel_root != Path("."):
            os.chmod(dst_root, stat.S_IMODE(Path(root).stat().st_mode))
        for fname in files:
            if fname == ".lock" or fname.endswith(".lock"):
                continue
            src_file = Path(root) / fname
            dst_file = dst_root / fname
            if dst_file.exists():
                continue
            if fname in _COPY_ONLY_NAMES:
                try:
                    shutil.copy2(src_file, dst_file)
                except OSError:
                    pass
                continue
            try:
                os.link(src_file, dst_file)
            except OSError:
                try:
                    shutil.copy2(src_file, dst_file)
                except OSError:
                    pass


def _run_seeds_bounded(
    seeds: Sequence[int],
    *,
    build_cmd: Callable[[int, Path, int], tuple[list[str], Path]],
    cache_dir: Path,
    max_workers: int,
    timeout_s: float,
    lock_paths: Sequence[Path],
    admit_gib: float,
    stop_gib: float,
    min_gpu_free_mib: int,
    per_worker_ram_gib: float = DEFAULT_PER_WORKER_RAM_GIB,
    per_worker_gpu_mib: int = DEFAULT_PER_WORKER_GPU_MIB,
    gpu_heavy: bool = False,
    launch_stagger_s: float = DEFAULT_LAUNCH_STAGGER_S,
    stats: dict[str, Any] | None = None,
    deadline: float | None = None,
) -> tuple[list[tuple[int, float]], float, int]:
    """Execute per-seed sandboxed commands with bounded RAM/VRAM-gated concurrency.

    Acquires ``serial_lock(lock_paths)`` once for the batch so independent host
    processes remain mutually exclusive while sibling seeds inside this batch
    run concurrently up to ``max_workers``. If available RAM or VRAM drops below
    the multi-worker headroom threshold while at least one worker is active,
    additional sibling launches wait cleanly instead of failing.

    Returns ``([(returncode, wall_s), ...], batch_wall_s, peak_active_workers)``
    preserving the exact input ``seeds`` order.
    """
    seed_list = list(seeds)
    if not seed_list:
        return [], 0.0, 0
    effective_workers = _resolve_worker_count(max_workers, len(seed_list))
    omp_threads = _omp_threads_for_workers(effective_workers)
    cache_dir = cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    shared_stats = stats if stats is not None else {}

    lock_timeout = 3600.0 if deadline is None else max(0.0, deadline - time.monotonic())
    batch_started = time.monotonic()

    if effective_workers == 1:
        outcomes: list[tuple[int, float]] = []
        with serial_lock(lock_paths, timeout_seconds=lock_timeout):
            for seed in seed_list:
                free_vram = gpu_free_mib()
                if free_vram is not None and free_vram < min_gpu_free_mib:
                    raise MemoryError(
                        f"GPU free VRAM {free_vram} MiB < {min_gpu_free_mib} MiB admission floor"
                    )
                cmd, log_path = build_cmd(seed, cache_dir, omp_threads)
                started = time.monotonic()
                eff_timeout = timeout_s
                if deadline is not None:
                    eff_timeout = min(eff_timeout, deadline - started)
                    if eff_timeout <= 0:
                        raise TimeoutError("Agent wall budget exhausted")
                with child(cmd, log_path, admit_gib=admit_gib) as proc:
                    while proc.poll() is None:
                        check(started, eff_timeout, shared_stats, stop_gib=stop_gib)
                        time.sleep(0.1)
                    rc = proc.returncode
                outcomes.append((rc, time.monotonic() - started))
        return outcomes, time.monotonic() - batch_started, 1

    # Parallel path: isolate per-worker caches while hydrating from any warm cache_dir.
    workers_root = cache_dir / "_workers"
    workers_root.mkdir(parents=True, exist_ok=True)
    base_was_warm = (cache_dir / "dexsim").is_dir() or (
        cache_dir / "data_assembled"
    ).is_dir()
    promoted_once = False
    promote_lock = threading.Lock()
    stats_lock = threading.Lock()
    gate = threading.Condition()
    abort_event = threading.Event()
    active = 0
    peak_active = 0
    last_launch_ts = 0.0
    first_error: list[BaseException] = []
    outcomes_by_idx: list[tuple[int, float] | None] = [None] * len(seed_list)

    def _has_additional_headroom(current_active: int) -> bool:
        req_gib = admit_gib + current_active * per_worker_ram_gib
        if available() <= int(req_gib * 1024**2):
            return False
        if gpu_heavy:
            free_vram = gpu_free_mib()
            req_vram = min_gpu_free_mib + current_active * per_worker_gpu_mib
            if free_vram is not None and free_vram < req_vram:
                return False
        return True

    def _run_one(idx: int, seed: int) -> None:
        nonlocal active, peak_active, last_launch_ts, promoted_once
        worker_cache = workers_root / f"w{idx}-seed-{seed}"
        admitted = False
        try:
            with gate:
                while True:
                    if abort_event.is_set():
                        return
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("Agent wall budget exhausted")
                    if active == 0:
                        free_vram = gpu_free_mib()
                        if free_vram is not None and free_vram < min_gpu_free_mib:
                            raise MemoryError(
                                f"GPU free VRAM {free_vram} MiB < {min_gpu_free_mib} MiB admission floor"
                            )
                        break
                    if active < effective_workers:
                        since_launch = time.monotonic() - last_launch_ts
                        if launch_stagger_s > 0.0 and since_launch < launch_stagger_s:
                            gate.wait(timeout=launch_stagger_s - since_launch)
                            continue
                        if _has_additional_headroom(active):
                            break
                    gate.wait(timeout=0.5)
                active += 1
                peak_active = max(peak_active, active)
                last_launch_ts = time.monotonic()
                admitted = True

            _prepare_worker_cache(cache_dir, worker_cache)
            cmd, log_path = build_cmd(seed, worker_cache, omp_threads)
            started = time.monotonic()
            eff_timeout = timeout_s
            if deadline is not None:
                eff_timeout = min(eff_timeout, deadline - started)
                if eff_timeout <= 0:
                    raise TimeoutError("Agent wall budget exhausted")

            with child(cmd, log_path, admit_gib=admit_gib) as proc:
                while proc.poll() is None:
                    if abort_event.is_set():
                        return
                    check(
                        started,
                        eff_timeout,
                        shared_stats,
                        stop_gib=stop_gib,
                        stats_lock=stats_lock,
                    )
                    time.sleep(0.1)
                rc = proc.returncode
            wall = time.monotonic() - started
            outcomes_by_idx[idx] = (rc, wall)

            if not base_was_warm and rc == 0:
                with promote_lock:
                    if not promoted_once:
                        _promote_worker_cache(worker_cache, cache_dir)
                        promoted_once = True
        except BaseException as err:
            with stats_lock:
                if not first_error:
                    first_error.append(err)
            abort_event.set()
            with gate:
                gate.notify_all()
        finally:
            if worker_cache.exists():
                shutil.rmtree(worker_cache, ignore_errors=True)
            if admitted:
                with gate:
                    active -= 1
                    gate.notify_all()

    with serial_lock(lock_paths, timeout_seconds=lock_timeout):
        try:
            with ThreadPoolExecutor(max_workers=effective_workers) as pool:
                futures = [
                    pool.submit(_run_one, idx, seed)
                    for idx, seed in enumerate(seed_list)
                ]
                for fut in futures:
                    fut.result()
        finally:
            if workers_root.exists():
                shutil.rmtree(workers_root, ignore_errors=True)

    if first_error:
        raise first_error[0]

    final_outcomes = [item for item in outcomes_by_idx if item is not None]
    return final_outcomes, time.monotonic() - batch_started, peak_active


def _default_device(physics: str) -> str:
    return "cuda:0" if physics == "newton" else "cpu"


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            try:
                total += (Path(root) / fname).lstat().st_size
            except OSError:
                pass
    return total


def prune_scratch_caches(*cache_dirs: Path) -> dict[str, Any]:
    """Remove ephemeral sandbox scratch caches and report reclaimed space.

    Args:
        *cache_dirs: Scratch paths owned by this run, never shared source caches.

    Returns:
        Removed paths, estimated freed bytes and any removal errors.
    """
    removed: list[str] = []
    errors: list[str] = []
    freed_bytes = 0
    seen: set[Path] = set()
    for raw in cache_dirs:
        path = Path(raw).resolve()
        if path in seen or not path.exists():
            continue
        seen.add(path)
        size = _dir_size_bytes(path) if path.is_dir() else path.lstat().st_size
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            freed_bytes += size
            removed.append(str(path))
        except OSError as err:
            errors.append(f"{path}: {err}")
    return {
        "removed": removed,
        "freed_bytes": freed_bytes,
        "freed_mib": round(freed_bytes / (1024**2), 2),
        "errors": errors,
    }


def seed_dexsim_mesh_cache(
    cache_dir: Path, *, host_cache_root: Path | None = None
) -> int:
    """Hydrate precomputed CoACD convex-decomposition meshes into a sandbox cache via hardlinks.

    Args:
        cache_dir: Writable sandbox cache root.
        host_cache_root: Precomputed mesh directory, defaulting to the user cache.

    Returns:
        Number of mesh files added to the cache.
    """
    src_root = (
        host_cache_root.expanduser().resolve()
        if host_cache_root is not None
        else (Path.home() / ".cache" / _COACD_DIR)
    )
    if not src_root.is_dir():
        return 0
    dst = cache_dir.resolve() / _COACD_DIR
    dst.mkdir(parents=True, exist_ok=True)
    seeded = 0
    for item in sorted(src_root.glob("*.obj")):
        target = dst / item.name
        if target.exists():
            continue
        try:
            os.link(item, target)
        except OSError:
            try:
                shutil.copy2(item, target)
            except OSError:
                continue
        seeded += 1
    return seeded


def seed_validated_grasp_cache(seed_dir: Path | None, cache_dir: Path) -> int:
    """Copy precomputed validated grasp ``*.pt`` files into an isolated sandbox cache.

    Args:
        seed_dir: Directory of validated labels or their cache root; None skips seeding.
        cache_dir: Writable sandbox cache root.

    Returns:
        Number of new grasp files copied.
    """
    if seed_dir is None:
        return 0
    src_root = seed_dir.resolve()
    nested = src_root / _LABEL_DIR
    src = nested if nested.is_dir() else src_root
    if not src.is_dir():
        return 0
    dst = cache_dir.resolve() / _LABEL_DIR
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in sorted(src.glob("*.pt")):
        target = dst / item.name
        if not target.exists():
            shutil.copy2(item, target)
            copied += 1
    return copied


def _sim_rw_binds(
    cache_dir: Path,
    data_root: Path,
    *,
    extra: Sequence[tuple[Path, str]] = (),
) -> tuple[tuple[Path, str], ...]:
    """Return writable sandbox cache binds while keeping ``/data`` mounted via ``_sim_data_overlay_args``."""
    del data_root
    cache_dir = cache_dir.resolve()
    return (
        (cache_dir, "/cache"),
        (cache_dir, "/tmp/.cache"),
        *extra,
    )


def _sim_data_overlay_args(
    data_root: Path,
    cache_dir: Path,
    *,
    assets_dir: Path | None = None,
) -> list[str]:
    """Mount ``data_root`` read-only at ``/data`` with writable cache overlays.

    Mounts each existing top-level entry of ``data_root`` read-only under a
    read-only ``/data`` tmpfs, while providing isolated writable overlays for
    ``/data/download/.locks``, ``/data/assembled``, and ``/data/derived`` (used
    by ``embodichain.data.urdf.materialize_urdf_subtree`` for single-URDF robots
    such as Tianji Marvin) without ever mutating the host data root. When a
    staged deployment ships a local ``assets/`` tree, binds it read-only at
    ``/data/assets`` so ``get_data_path("./assets/...")`` resolves natively.
    """
    data_root = data_root.resolve()
    cache_dir = cache_dir.resolve()
    args = ["--tmpfs", "/data"]
    if data_root.is_dir():
        for entry in sorted(data_root.iterdir(), key=lambda p: p.name):
            args += ["--ro-bind", str(entry), f"/data/{entry.name}"]
    if assets_dir is not None and assets_dir.is_dir():
        args += ["--ro-bind", str(assets_dir.resolve()), "/data/assets"]
    if (data_root / "download" / ".locks").is_dir():
        locks_dir = cache_dir / "data_locks"
        locks_dir.mkdir(parents=True, exist_ok=True)
        args += ["--bind", str(locks_dir), "/data/download/.locks"]
    for sub, cache_sub in (
        ("assembled", "data_assembled"),
        ("derived", "data_derived"),
    ):
        overlay = cache_dir / cache_sub
        overlay.mkdir(parents=True, exist_ok=True)
        args += ["--bind", str(overlay), f"/data/{sub}"]
    args += ["--remount-ro", "/data"]
    return args


def _stock_cli_args(
    selector_in_sandbox: str,
    *,
    seed: int,
    device: str,
    trajectory_dir: str,
    renderer: str = "no-render",
    disable_sensor: bool = True,
) -> list[str]:
    argv = [
        "/opt/py/bin/python",
        "-B",
        "-m",
        "embodichain",
        "run-task",
        "--gym-config",
        selector_in_sandbox,
        "--seed",
        str(seed),
        "--device",
        device,
        "--headless",
        "--renderer",
        renderer,
        "--max_episodes",
        "1",
        "--filter-dataset-saving",
        "--record-trajectory",
        "--trajectory-save-dir",
        trajectory_dir,
        "--debug-mode",
    ]
    if disable_sensor:
        argv.append("--disable-sensor")
    return argv


_SANITY_PROBE_SCRIPT = """
import argparse, json, math, sys
from pathlib import Path
import gymnasium as gym
from embodichain.lab.gym.utils.gym_utils import (
    add_env_launcher_args_to_parser,
    build_env_cfg_from_args,
)
from embodichain.lab.gym.utils.registration import (
    discover_task_packages,
    execute_init_hooks,
)

selector, seed_s, device, renderer, settle_s, max_drop_s, floor_z_s, out_path = sys.argv[1:9]
seed = int(seed_s)
settle_steps = int(settle_s)
max_z_drop = float(max_drop_s)
floor_z = float(floor_z_s)

result = {
    "passed": False,
    "objects": [],
    "anomalies": [],
    "error": None,
}
env = None
try:
    discover_task_packages()
    execute_init_hooks()
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser, require_gym_config=True)
    args = parser.parse_args([
        "--gym-config", selector,
        "--seed", str(seed),
        "--device", device,
        "--headless",
        "--renderer", renderer,
        "--disable-sensor",
        "--filter-dataset-saving",
    ])
    cfg, merged, kwargs = build_env_cfg_from_args(args)
    env = gym.make(merged["id"], cfg=cfg, **kwargs)
    env.reset(seed=seed, options={"save_data": False})
    sim = env.unwrapped.sim
    uids = list(sim.get_rigid_object_uid_list())
    dyn_objs = []
    for uid in uids:
        obj = sim.get_rigid_object(uid)
        if getattr(obj, "is_non_dynamic", False):
            continue
        init_pos = getattr(getattr(obj, "cfg", None), "init_pos", None)
        z_init = float(init_pos[2]) if init_pos is not None and len(init_pos) >= 3 else None
        p_reset = obj.get_local_pose()[0, :3].detach().cpu().tolist()
        dyn_objs.append((uid, obj, z_init, p_reset))

    substeps = max(1, int(getattr(env.unwrapped.cfg, "sim_steps_per_control", 4)))
    for _ in range(settle_steps):
        sim.update(step=substeps)

    for uid, obj, z_init, p_reset in dyn_objs:
        p_set = obj.get_local_pose()[0, :3].detach().cpu().tolist()
        finite = all(math.isfinite(float(v)) for v in p_set)
        z_reset = float(p_reset[2])
        z_settled = float(p_set[2])
        dz_init = (z_settled - z_init) if z_init is not None else None
        dz_reset = z_settled - z_reset
        row = {
            "uid": uid,
            "z_init": round(z_init, 4) if z_init is not None else None,
            "z_reset": round(z_reset, 4),
            "z_settled": round(z_settled, 4),
            "dz_from_init": round(dz_init, 4) if dz_init is not None else None,
            "dz_from_reset": round(dz_reset, 4),
            "finite": finite,
        }
        result["objects"].append(row)
        if not finite:
            result["anomalies"].append(f"{uid}: non-finite settled pose {p_set}")
        else:
            if dz_init is not None and dz_init < -max_z_drop:
                result["anomalies"].append(
                    f"{uid}: dropped {abs(dz_init):.3f}m below init_pos.z "
                    f"({z_init:.3f}m -> {z_settled:.3f}m, limit {max_z_drop:.3f}m)"
                )
            if z_settled < floor_z:
                result["anomalies"].append(
                    f"{uid}: fell below floor threshold ({z_settled:.3f}m < {floor_z:.3f}m)"
                )
    result["passed"] = len(result["anomalies"]) == 0
except Exception as err:
    result["error"] = f"{type(err).__name__}: {err}"
    result["anomalies"].append(f"reset_exception: {result['error']}")
finally:
    Path(out_path).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
    if env is not None:
        target = getattr(env, "unwrapped", env)
        try:
            target.close(exit_process=False)
        except TypeError:
            env.close()
sys.exit(0 if result["passed"] else 1)
"""


def run_reset_sanity_probe(
    job: StagedJob,
    *,
    repo_root: Path,
    data_root: Path,
    cache_dir: Path,
    python_prefix: Path | None = None,
    device: str | None = None,
    renderer: str | None = None,
    settle_steps: int = 25,
    max_z_drop_m: float = 0.25,
    floor_z_m: float = -0.10,
    timeout_s: float = 240.0,
    lock_paths: Sequence[Path] = (DEFAULT_LOCK_PATH,),
    admit_gib: float = DEFAULT_ADMIT_GIB,
    stop_gib: float = DEFAULT_STOP_GIB,
    min_gpu_free_mib: int = 2048,
) -> dict[str, Any]:
    """Verify staged scene physics stay intact after ``env.reset()`` and settling.

    Catches catastrophic scene collapses (such as GLB Y-up/Z-up axis mismatches,
    missing assets, or settling timeouts) before spending Codex tokens.

    Args:
        job: Staged deployment and workspace paths.
        repo_root: SDK checkout to expose read-only inside the sandbox.
        data_root: Local simulation asset root.
        cache_dir: Writable sandbox cache root.
        python_prefix: Python environment prefix mounted for the simulator.
        device: Simulation device, such as cpu or cuda:0.
        renderer: Rendering mode for the simulated scene.
        settle_steps: Physics steps to observe after reset.
        max_z_drop_m: Largest allowed downward displacement in meters.
        floor_z_m: Minimum allowed object height in meters.
        timeout_s: Time limit in seconds.
        lock_paths: Host resource locks, acquired in stable path order.
        admit_gib: Minimum available host RAM for admission, in GiB.
        stop_gib: Available host RAM floor during execution, in GiB.
        min_gpu_free_mib: Required free device memory in MiB.

    Returns:
        Reset and settling checks, including any detected anomalies.
    """
    repo_root = repo_root.resolve()
    data_root = data_root.resolve()
    cache_dir = cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    python_env = (python_prefix or Path(sys.prefix)).resolve()
    effective_device = device or _default_device(job.physics)
    effective_renderer = renderer or job.renderer

    probe_dir = job.host_meta_dir / "sanity_probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    result_file = probe_dir / "result.json"
    log_path = probe_dir / "probe.log"
    for stale in (result_file, log_path):
        if stale.exists():
            stale.unlink()

    cmd = sandbox(
        job.work_dir,
        gpu=True,
        python=python_env,
        pythonpath=EVAL_GPU_PYTHONPATH,
        ro_binds=((repo_root, "/src"),),
        rw_binds=_sim_rw_binds(
            cache_dir,
            data_root,
            extra=((probe_dir, "/sanity_out"),),
        ),
        masked_paths=job.masked_paths,
    )
    cmd += _sim_data_overlay_args(
        data_root, cache_dir, assets_dir=job.work_dir / "assets"
    )
    for name in ("task.yaml", "frozen", "editable"):
        cmd += ["--ro-bind", str(job.work_dir / name), f"/job/{name}"]
    if (job.work_dir / "assets").is_dir():
        cmd += ["--ro-bind", str(job.work_dir / "assets"), "/job/assets"]
    cmd += [
        "--",
        "/opt/py/bin/python",
        "-B",
        "-c",
        _SANITY_PROBE_SCRIPT,
        "/job/task.yaml",
        str(job.dev_seed),
        effective_device,
        effective_renderer,
        str(settle_steps),
        str(max_z_drop_m),
        str(floor_z_m),
        "/sanity_out/result.json",
    ]

    stats: dict[str, Any] = {}
    with serial_lock(lock_paths):
        free_vram = gpu_free_mib()
        if free_vram is not None and free_vram < min_gpu_free_mib:
            raise MemoryError(
                f"GPU free VRAM {free_vram} MiB < {min_gpu_free_mib} MiB admission floor"
            )
        started = time.monotonic()
        with child(cmd, log_path, admit_gib=admit_gib) as proc:
            while proc.poll() is None:
                check(started, timeout_s, stats, stop_gib=stop_gib)
                time.sleep(0.1)
            rc = proc.returncode
        wall = time.monotonic() - started

    if result_file.is_file():
        payload = json.loads(result_file.read_text(encoding="utf-8"))
    else:
        tail = (
            log_path.read_bytes()[-1200:].decode(errors="replace")
            if log_path.is_file()
            else ""
        )
        payload = {
            "passed": False,
            "objects": [],
            "anomalies": [f"probe_no_output (rc={rc})"],
            "error": tail.strip() or f"Sanity probe exited with rc={rc}",
        }

    report = {
        "passed": bool(rc == 0 and payload.get("passed")),
        "returncode": rc,
        "wall_s": round(wall, 3),
        "seed": job.dev_seed,
        "device": effective_device,
        "renderer": effective_renderer,
        "renderer_reason": job.renderer_reason,
        "max_z_drop_m": max_z_drop_m,
        "objects": payload.get("objects", []),
        "anomalies": payload.get("anomalies", []),
        "error": payload.get("error"),
        "log": str(log_path),
    }
    (job.host_meta_dir / "sanity_probe.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def _execution_completed(episode: Mapping[str, Any]) -> bool:
    """Count a finished execution before the final gate, never as acceptance."""
    if episode.get("completed") is True:
        return True
    eligible = episode.get("execution_eligible")
    return (
        episode.get("terminal_reason") == "task_incomplete"
        and isinstance(eligible, (list, tuple))
        and bool(eligible)
        and all(flag is True for flag in eligible)
    )


def _extract_failed_trace_summary(log_path: Path | None) -> dict[str, Any] | None:
    """Parse structured failure metadata from ``Failed demo trace:`` lines in a CLI log."""
    if log_path is None or not log_path.is_file():
        return None
    marker = "Failed demo trace:"
    acc_marker = "Failed final acceptance:"
    raw_trace: str | None = None
    raw_acc: str | None = None
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if marker in line:
            raw_trace = line.split(marker, 1)[1].strip()
        elif acc_marker in line:
            raw_acc = line.split(acc_marker, 1)[1].strip()
    if not raw_trace:
        return None
    try:
        trace = json.loads(raw_trace)
    except json.JSONDecodeError:
        return None
    if not isinstance(trace, dict):
        return None

    segments: list[dict[str, Any]] = []
    for seg in trace.get("segments") or []:
        if not isinstance(seg, dict):
            continue
        meta = seg.get("metadata") or {}
        rt = meta.get("runtime") or {}
        rt_failures = [
            {
                "code": item.get("code"),
                "semantic_id": item.get("semantic_id"),
                "message": str(item.get("message", ""))[:320],
            }
            for item in (rt.get("failures") or [])
            if isinstance(item, dict)
        ]
        term_events = (
            extract_terminal_events(rt) if not bool(seg.get("success", False)) else []
        )
        plan_failures: list[dict[str, Any]] = []
        for call in rt.get("calls") or []:
            if not isinstance(call, dict):
                continue
            attempts = call.get("plan_attempts") or []
            if attempts and isinstance(attempts[-1], dict):
                diag = attempts[-1].get("planner_diagnostics") or {}
                if diag.get("failure") or diag.get("messages"):
                    plan_failures.append(
                        {
                            "semantic_id": call.get("semantic_id"),
                            "backend": diag.get("backend"),
                            "failure": diag.get("failure"),
                            "messages": diag.get("messages", [])[:3],
                        }
                    )
        seg_row: dict[str, Any] = {
            "name": seg.get("name"),
            "success": bool(seg.get("success", False)),
            "outcome_kind": seg.get("outcome_kind"),
            "failure_reason": seg.get("failure_reason"),
            "start_step": seg.get("start_step"),
            "end_step": seg.get("end_step"),
            "runtime_failures": rt_failures,
            "plan_failures": plan_failures,
        }
        if term_events:
            seg_row["terminal_events"] = term_events
        segments.append(seg_row)

    out: dict[str, Any] = {
        "has_trajectory": False,
        "completed": bool(trace.get("completed", False)),
        "execution_completed": _execution_completed(trace),
        "success": False,
        "terminal_reason": trace.get("terminal_reason") or trace.get("failure_reason"),
        "segments_total": len(segments),
        "segments_passed": sum(1 for seg in segments if seg["success"]),
        "segments": segments,
    }
    if raw_acc:
        try:
            out["failed_final_acceptance"] = json.loads(raw_acc)
        except json.JSONDecodeError:
            pass
    return out


def _physical_hashes(data: dict[str, Any]) -> dict[str, str]:
    """Hash recorded tensors, not seed-dependent IDs, paths or serialized metadata."""
    if not all(key in data for key in ("states", "actions", "terminal_states")):
        return {}
    initial = hashlib.sha256()
    trajectory = hashlib.sha256()
    for name in ("states", "actions", "terminal_states"):
        group = data[name]
        items = group.items(True, True) if name != "actions" else [(name, group)]
        for key, tensor in sorted(items, key=lambda pair: str(pair[0])):
            array = tensor.contiguous().numpy()
            tag = f"{name}/{key}/{array.dtype}".encode()
            trajectory.update(tag + str(array.shape).encode())
            trajectory.update(array)
            if name == "states":
                initial.update(tag + str(array[:, 0].shape).encode())
                initial.update(array[:, 0].tobytes())
    return {
        "initial_state_sha256": initial.hexdigest(),
        "trajectory_sha256": trajectory.hexdigest(),
    }


def inspect_trajectory(
    trajectory_dir: Path,
    *,
    original_selector: Path | None = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Read a stock CLI ``traj_env*.pt`` receipt and optionally replay frozen evaluation rules.

    Args:
        trajectory_dir: Directory containing the recorded episode tensors.
        original_selector: Frozen deployment used for hashing and terminal rule replay.
        log_path: Simulation log path.

    Returns:
        Episode evidence or a failure summary when no trajectory exists.
    """
    traces = sorted(trajectory_dir.glob("traj_env*.pt"))
    if not traces:
        failed = _extract_failed_trace_summary(log_path)
        if failed is not None:
            return failed
        return {"has_trajectory": False, "completed": False, "success": False}
    trace = traces[-1]

    import torch
    from tensordict import TensorDict
    from tensordict._reductions import _make_td

    with torch.serialization.safe_globals([TensorDict, _make_td]):
        data = torch.load(trace, map_location="cpu", weights_only=True)
    meta = data.get("meta") or {}
    episodes = meta.get("demo_episodes") or []
    if not episodes:
        return {
            "has_trajectory": True,
            "trajectory_file": str(trace),
            "completed": False,
            "success": False,
            "error": "No demo_episodes metadata in trajectory",
        }
    row = episodes[0]
    if meta.get("program_hash") and row.get("program_hash") != meta.get("program_hash"):
        raise ValueError("Trajectory and episode program hashes differ")

    segments = [
        {
            "name": seg.get("name"),
            "success": bool(seg.get("success", False)),
            "outcome_kind": seg.get("outcome_kind"),
            "start_step": seg.get("start_step"),
            "end_step": seg.get("end_step"),
        }
        for seg in row.get("segments", [])
        if isinstance(seg, dict)
    ]
    summary: dict[str, Any] = {
        "has_trajectory": True,
        "trajectory_file": str(trace),
        "episode_uuid": row.get("episode_uuid"),
        "program_hash": row.get("program_hash"),
        "completed": bool(row.get("completed", False)),
        "execution_completed": _execution_completed(row),
        "success": bool(row.get("success", False)),
        "terminal_reason": row.get("terminal_reason"),
        "segments_total": len(segments),
        "segments_passed": sum(1 for seg in segments if seg["success"]),
        "segments": segments,
    }

    if original_selector is not None:
        summary.update(_physical_hashes(data))
        summary["recorded_seed"] = row.get("seed")
        recheck = _replay_frozen_evaluation(original_selector, data)
        if recheck is not None:
            summary["has_final_acceptance_rules"] = True
            summary["replayed_evaluation"] = recheck
            all_rules_ok = bool(
                recheck.get("status") == "recomputed"
                and recheck.get("accepted") is True
                and recheck.get("physical_satisfied") is True
            )
            summary["evaluation_replayed_passed"] = all_rules_ok
            summary["success"] = bool(summary["success"] and all_rules_ok)
        else:
            summary["has_final_acceptance_rules"] = False

    return summary


def _replay_frozen_evaluation(
    original_selector: Path, trajectory: dict[str, Any]
) -> dict[str, Any] | None:
    """Replay frozen ``evaluation.final_acceptance`` rules directly on recorded trajectory state."""
    payload = safe_load_yaml(original_selector.read_bytes())
    if not isinstance(payload, dict) or "evaluation" not in payload:
        return None

    from embodichain.lab.gym.envs.task_program._final_acceptance import (
        _replay_final_acceptance,
    )
    from embodichain.lab.gym.utils._component_composition import _resolve_gym_components
    from embodichain.lab.gym.utils.gym_utils import _robot_cfg_from_dict
    from embodichain.lab.task_program.integrations.composition import (
        load_configured_task_program_deployment,
    )

    physical = _resolve_gym_components(payload, base_dir=original_selector.parent)
    deployment = load_configured_task_program_deployment(
        task_program=physical.config["task_program"],
        skill_profile=physical.embodiment_skill_profile,
        base_dir=original_selector.parent,
        evaluation=physical.evaluation,
    )
    reg = deployment.integration.registration
    if not reg.evaluation_final_refs:
        return None
    deployment.load_program()
    robot_cfg = _robot_cfg_from_dict(deepcopy(physical.config["robot"]))
    layout = dict(getattr(robot_cfg, "control_parts", None) or {})
    rules = []
    for ref in reg.evaluation_final_refs:
        spec = reg.evaluation_conditions[ref]
        fields = {
            key: names if names is not None else tuple(layout[key.split("/")[1]])
            for key, names in spec._preset_joint_names().items()
        }
        rules.append((ref, spec._bind_joint_names(fields)))
    rows = _replay_final_acceptance(tuple(rules), trajectory)
    if not rows:
        return {
            "status": "unavailable",
            "reason": "no_final_acceptance_rows",
            "accepted": False,
            "physical_satisfied": False,
        }
    return rows[0]


def _seed_passed(
    *,
    returncode: int,
    seed: int,
    traj: dict[str, Any],
) -> bool:
    """Determine whether one independent evaluation seed passes all required gates."""
    return bool(
        returncode == 0
        and traj.get("completed")
        and traj.get("success")
        and traj.get("recorded_seed") == seed
        and (
            not traj.get("has_final_acceptance_rules")
            or traj.get("evaluation_replayed_passed") is True
        )
    )


class SimBridge:
    """Callable handler backing Codex's ``sim_python`` dynamic tool."""

    def __init__(
        self,
        job: StagedJob,
        *,
        repo_root: Path,
        data_root: Path,
        cache_dir: Path,
        python_prefix: Path | None = None,
        dev_seed: int | None = None,
        dev_verify_seeds: Sequence[int] | None = None,
        device: str | None = None,
        renderer: str | None = None,
        disable_sensor: bool = True,
        per_call_timeout_s: float = 360.0,
        lock_paths: Sequence[Path] = (DEFAULT_LOCK_PATH,),
        admit_gib: float = DEFAULT_ADMIT_GIB,
        stop_gib: float = DEFAULT_STOP_GIB,
        min_gpu_free_mib: int = 2048,
        eval_workers: int = 1,
        per_worker_ram_gib: float = DEFAULT_PER_WORKER_RAM_GIB,
        launch_stagger_s: float = DEFAULT_LAUNCH_STAGGER_S,
        use_resident_worker: bool = False,
        resident_boot_timeout_s: float = DEFAULT_BOOT_TIMEOUT_S,
        resident_cmd_builder: Callable[[], list[str]] | None = None,
        cold_parity_check: bool | None = None,
        stats: dict[str, Any] | None = None,
        deadline: float | None = None,
    ) -> None:
        """Configure the staged job, simulation workers and budget guards.

        Args:
            job: Staged deployment and workspace paths.
            repo_root: SDK checkout to expose read-only inside the sandbox.
            data_root: Local simulation asset root.
            cache_dir: Writable sandbox cache root.
            python_prefix: Python environment prefix mounted for the simulator.
            dev_seed: Primary seed available during development.
            dev_verify_seeds: Extra public seeds required by the development gate.
            device: Simulation device, such as cpu or cuda:0.
            renderer: Rendering mode for the simulated scene.
            disable_sensor: Whether to disable simulation sensors.
            per_call_timeout_s: Wall-clock limit in seconds for one simulator invocation.
            lock_paths: Host resource locks, acquired in stable path order.
            admit_gib: Minimum available host RAM for admission, in GiB.
            stop_gib: Available host RAM floor during execution, in GiB.
            min_gpu_free_mib: Required free device memory in MiB.
            eval_workers: Maximum worker count for development verification.
            per_worker_ram_gib: Host RAM reservation per additional worker in GiB.
            launch_stagger_s: Delay in seconds between worker launches.
            use_resident_worker: Reuse a simulator process across development calls.
            resident_boot_timeout_s: Time allowed for the worker handshake in seconds.
            resident_cmd_builder: Optional factory for a custom worker command.
            cold_parity_check: Recheck warm passes in a fresh process when enabled.
            stats: Mutable execution counters and resource telemetry.
            deadline: Absolute monotonic deadline in seconds, if set.
        """
        _resolve_worker_count(eval_workers, 1)
        self.job = job
        self.repo_root = repo_root.resolve()
        self.data_root = data_root.resolve()
        self.cache_dir = cache_dir.resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.python_prefix = (python_prefix or Path(sys.prefix)).resolve()
        self.dev_seed = job.dev_seed if dev_seed is None else dev_seed
        self.dev_verify_seeds = tuple(
            job.dev_verify_seeds if dev_verify_seeds is None else dev_verify_seeds
        )
        self.dev_gate_seeds: tuple[int, ...] = (self.dev_seed, *self.dev_verify_seeds)
        self.device = device or _default_device(job.physics)
        self.renderer = renderer or job.renderer
        self.disable_sensor = disable_sensor
        self.per_call_timeout_s = per_call_timeout_s
        self.lock_paths = tuple(lock_paths)
        self.admit_gib = admit_gib
        self.stop_gib = stop_gib
        self.min_gpu_free_mib = min_gpu_free_mib
        self.eval_workers = eval_workers
        self.per_worker_ram_gib = per_worker_ram_gib
        self.launch_stagger_s = launch_stagger_s
        self.use_resident_worker = bool(use_resident_worker)
        self.resident_boot_timeout_s = resident_boot_timeout_s
        self._resident_cmd_builder = resident_cmd_builder
        self.cold_parity_check = (
            bool(use_resident_worker and resident_cmd_builder is None)
            if cold_parity_check is None
            else bool(cold_parity_check)
        )
        self._resident: ResidentSimWorker | None = None
        self._resident_disabled_reason: str | None = None
        self._scene_geometry_emitted = False
        self.stats = stats if stats is not None else {}
        self.deadline = deadline
        self._counter = 0
        self._diag_cache: dict[
            tuple[int, tuple[tuple[str, str], ...]], dict[str, Any]
        ] = {}
        self._passed_stock_cache: dict[
            tuple[int, tuple[tuple[str, str], ...]], dict[str, Any]
        ] = {}
        self._cold_verified_hashes: set[tuple[tuple[str, str], ...]] = set()

    @staticmethod
    def _hashes_key(
        submitted_hashes: dict[str, str] | None,
    ) -> tuple[tuple[str, str], ...]:
        if not submitted_hashes:
            return ()
        return tuple(sorted((str(k), str(v)) for k, v in submitted_hashes.items()))

    @staticmethod
    def _is_resident_candidate_error(
        reply: dict[str, Any], worker: ResidentSimWorker
    ) -> bool:
        """Return True when the resident worker rejected a bad candidate YAML cleanly and stayed alive."""
        if reply.get("ok") or not worker.is_alive:
            return False
        if reply.get("phase") == "rebind":
            return True
        return reply.get("error_type") in ("ValueError", "KeyError", "TypeError")

    @staticmethod
    def _static_decode_diag_report(
        *, seed: int, renderer: str, err_type: str, err_msg: str, wall_s: float
    ) -> dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION,
            "deployment": "/job/task.yaml",
            "seed": int(seed),
            "renderer": renderer,
            "wall_s": round(wall_s, 3),
            "completed": False,
            "success": False,
            "terminal_reason": "static_decode_failed",
            "segments_passed": 0,
            "segments_total": 0,
            "first_failure": classify_first_failure(
                static_error=f"{err_type}: {err_msg}"
            ),
            "grasp_coverage": [],
            "segments": [],
        }

    def _get_resident(self) -> ResidentSimWorker:
        if self._resident is None:
            self._resident = ResidentSimWorker(
                self.job,
                repo_root=self.repo_root,
                data_root=self.data_root,
                cache_dir=self.cache_dir,
                python_prefix=self.python_prefix,
                dev_seed=self.dev_seed,
                device=self.device,
                renderer=self.renderer,
                disable_sensor=self.disable_sensor,
                lock_paths=self.lock_paths,
                admit_gib=self.admit_gib,
                stop_gib=self.stop_gib,
                min_gpu_free_mib=self.min_gpu_free_mib,
                boot_timeout_s=self.resident_boot_timeout_s,
                stats=self.stats,
                deadline=self.deadline,
                cmd_builder=self._resident_cmd_builder,
            )
        return self._resident

    def _resident_enabled(self) -> bool:
        return self.use_resident_worker and self._resident_disabled_reason is None

    def _retire_resident_on_parity_mismatch(self, reason: str) -> None:
        """Disable the warm resident worker after cold-parity divergence so later calls run cold."""
        self._resident_disabled_reason = reason
        self.close()
        self._diag_cache.clear()
        self._passed_stock_cache.clear()
        self.stats["resident_retired_on_parity_mismatch"] = True
        self.stats["resident_disabled_reason"] = reason

    def close(self) -> None:
        """Tear down any resident simulation worker and release host/GPU memory."""
        if self._resident is not None:
            self._resident.close()
            self._resident = None

    def run_preflight_sanity(
        self,
        *,
        settle_steps: int = 25,
        max_z_drop_m: float = 0.25,
        floor_z_m: float = -0.10,
    ) -> dict[str, Any]:
        """Run reset physics sanity check on the warm resident worker (eliminates extra cold boot).

        Args:
            settle_steps: Physics steps to observe after reset.
            max_z_drop_m: Largest allowed downward displacement in meters.
            floor_z_m: Minimum allowed object height in meters.

        Returns:
            The reset verdict and detected anomalies.
        """
        if not self.use_resident_worker:
            return run_reset_sanity_probe(
                self.job,
                repo_root=self.repo_root,
                data_root=self.data_root,
                cache_dir=self.cache_dir,
                python_prefix=self.python_prefix,
                device=self.device,
                renderer=self.renderer,
                settle_steps=settle_steps,
                max_z_drop_m=max_z_drop_m,
                floor_z_m=floor_z_m,
                timeout_s=self.per_call_timeout_s,
                lock_paths=self.lock_paths,
                admit_gib=self.admit_gib,
                stop_gib=self.stop_gib,
                min_gpu_free_mib=self.min_gpu_free_mib,
            )

        runs_preflight = self.job.output_dir / "runs" / "_preflight"
        runs_preflight.mkdir(parents=True, exist_ok=True)
        out_json = runs_preflight / "sanity_result.json"
        log_path = runs_preflight / "sanity.log"
        started = time.monotonic()
        try:
            worker = self._get_resident()
            reply = worker.request(
                {
                    "op": "sanity_probe",
                    "seed": self.dev_seed,
                    "settle_steps": settle_steps,
                    "max_z_drop_m": max_z_drop_m,
                    "floor_z_m": floor_z_m,
                    "out_json_path": "/runs/_preflight/sanity_result.json",
                    "log_path": "/runs/_preflight/sanity.log",
                },
                timeout_s=self.per_call_timeout_s,
            )
            wall = time.monotonic() - started
            rc = int(reply.get("returncode", 1)) if reply.get("ok") else 1
            if out_json.is_file():
                payload = json.loads(out_json.read_text(encoding="utf-8"))
            else:
                payload = {
                    "passed": False,
                    "objects": [],
                    "anomalies": [
                        f"resident_sanity_error: {reply.get('error') or 'no output'}"
                    ],
                    "error": reply.get("error"),
                }
        except (MemoryError, TimeoutError):
            raise
        except Exception as err:
            self.close()
            wall = time.monotonic() - started
            payload = {
                "passed": False,
                "objects": [],
                "anomalies": [f"resident_boot_exception: {type(err).__name__}: {err}"],
                "error": f"{type(err).__name__}: {err}",
            }
            rc = 1

        report = {
            "passed": bool(rc == 0 and payload.get("passed")),
            "returncode": rc,
            "wall_s": round(wall, 3),
            "mode": "resident",
            "seed": self.dev_seed,
            "device": self.device,
            "renderer": self.renderer,
            "renderer_reason": self.job.renderer_reason,
            "max_z_drop_m": max_z_drop_m,
            "objects": payload.get("objects", []),
            "anomalies": payload.get("anomalies", []),
            "error": payload.get("error"),
            "log": str(log_path),
        }
        (self.job.host_meta_dir / "sanity_probe.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return report

    def run_preflight_diagnose(self) -> tuple[dict[str, Any], str] | None:
        """Run one baseline ``dev_seed`` diagnosis on the already-warm resident worker.

        If the warm resident baseline passes while ``cold_parity_check`` is enabled,
        cross-checks once in a fresh cold sandbox so solver warm-start false positives
        are caught before Turn 1 and the diverged resident worker is retired immediately.

        Returns:
            The full report and its digest, or None if not available.
        """
        if not self._resident_enabled():
            return None
        runs_preflight = self.job.output_dir / "runs" / "_preflight"
        runs_preflight.mkdir(parents=True, exist_ok=True)
        diag_path = runs_preflight / "baseline_diagnosis.json"
        log_path = runs_preflight / "baseline_diagnosis.log"
        started = time.monotonic()
        try:
            worker = self._get_resident()
            reply = worker.request(
                {
                    "op": "diagnose",
                    "seed": self.dev_seed,
                    "candidate_id": "preflight_baseline",
                    "out_json_path": "/runs/_preflight/baseline_diagnosis.json",
                    "log_path": "/runs/_preflight/baseline_diagnosis.log",
                    "renderer_reason": self.job.renderer_reason,
                },
                timeout_s=self.per_call_timeout_s,
            )
            if not reply.get("ok") or not diag_path.is_file():
                return None
            report = json.loads(diag_path.read_text(encoding="utf-8"))
            if report.get("success") and self.cold_parity_check:
                cold_diag_path = runs_preflight / "cold_preflight_diagnosis.json"
                cold_log_path = runs_preflight / "cold_preflight_diagnosis.log"
                labels = self.cache_dir / _LABEL_DIR
                labels.mkdir(parents=True, exist_ok=True)
                extra_ro: list[tuple[Path, str]] = [
                    (self.job.output_dir / "runs", "/runs"),
                    (self.job.work_dir / "task.yaml", "/job/task.yaml"),
                    (self.job.work_dir / "frozen", "/job/frozen"),
                    (self.job.work_dir / ".agents", "/job/.agents"),
                    (self.job.work_dir / "editable", "/job/editable"),
                    (labels, f"/cache/{_LABEL_DIR}"),
                    (labels, f"/tmp/.cache/{_LABEL_DIR}"),
                ]
                if (self.job.work_dir / "assets").is_dir():
                    extra_ro.append((self.job.work_dir / "assets", "/job/assets"))
                cold_report, _cold_rc, _cold_wall = run_diagnosis_sandboxed(
                    "/job/task.yaml",
                    work_dir=self.job.work_dir,
                    repo_root=self.repo_root,
                    data_root=self.data_root,
                    cache_dir=self.cache_dir,
                    out_json_host=cold_diag_path,
                    log_path=cold_log_path,
                    seed=self.dev_seed,
                    device=self.device,
                    renderer=self.renderer,
                    disable_sensor=self.disable_sensor,
                    python_prefix=self.python_prefix,
                    extra_ro_binds=extra_ro,
                    masked_paths=self.job.masked_paths,
                    timeout_s=self.per_call_timeout_s,
                    lock_paths=self.lock_paths,
                    admit_gib=self.admit_gib,
                    stop_gib=self.stop_gib,
                    min_gpu_free_mib=self.min_gpu_free_mib,
                    stats=self.stats,
                )
                self.stats["preflight_cold_parity_checked"] = True
                if not cold_report.get("success"):
                    self.stats["preflight_cold_parity_mismatch"] = True
                    self._retire_resident_on_parity_mismatch(
                        f"preflight_cold_parity_mismatch(seed={self.dev_seed})"
                    )
                    report = cold_report
                    diag_path.write_text(
                        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
            self.stats["preflight_diag_wall_s"] = round(time.monotonic() - started, 3)
            try:
                manifest = json.loads(
                    self.job.manifest_path.read_text(encoding="utf-8")
                )
                base_hashes = manifest.get("baseline_hashes") or {}
                if base_hashes:
                    self._diag_cache[(self.dev_seed, self._hashes_key(base_hashes))] = (
                        report
                    )
            except Exception:
                pass
            self._scene_geometry_emitted = True
            return report, format_diagnosis_summary(report, include_scene_geometry=True)
        except (MemoryError, TimeoutError):
            raise
        except Exception as err:
            self._handle_resident_fallback(err, log_path)
            return None

    def __enter__(self) -> SimBridge:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _original_frozen_selector(self) -> Path:
        if self.job.selector_source.is_file():
            return self.job.selector_source
        return self.job.work_dir / "task.yaml"

    def _parse_allowed_seed(self, raw: str, *, flag: str) -> int:
        try:
            seed = int(raw)
        except ValueError as err:
            raise ValueError(f"Invalid {flag} value {raw!r}: expected integer") from err
        if seed not in self.dev_gate_seeds:
            raise ValueError(
                f"Seed {seed} is not in allowed development seeds {list(self.dev_gate_seeds)}"
            )
        return seed

    def _parse_call_mode(
        self, args: list[str]
    ) -> tuple[str, int | None, dict[str, Any]]:
        if len(args) == 0:
            return "stock_single", self.dev_seed, {}
        if args == ["--verify-dev-seeds"]:
            return "dev_gate", None, {}
        if args[0] == "--verify-dev-seeds":
            raise ValueError(
                "Invalid --verify-dev-seeds usage; pass args=['--verify-dev-seeds'] with no extra arguments"
            )
        if args[0] == "--stock-seed":
            if len(args) != 2:
                raise ValueError(
                    "Invalid --stock-seed usage; pass args=['--stock-seed', '<allowed_dev_seed>']"
                )
            seed = self._parse_allowed_seed(args[1], flag="--stock-seed")
            return "stock_single", seed, {}
        if args[0] == "--diagnose":
            if len(args) == 1:
                return "diagnose", self.dev_seed, {}
            if len(args) == 2 and args[1] == "--all-dev-seeds":
                return "diagnose_multi", None, {"seeds": self.dev_gate_seeds}
            if len(args) == 3 and args[1] == "--seed":
                seed = self._parse_allowed_seed(args[2], flag="--seed")
                return "diagnose", seed, {}
            if len(args) == 3 and args[1] == "--seeds":
                raw_seeds = [
                    item.strip() for item in args[2].split(",") if item.strip()
                ]
                if not raw_seeds:
                    raise ValueError(
                        "Invalid --diagnose --seeds usage; pass comma-separated allowed dev seeds"
                    )
                parsed = tuple(
                    self._parse_allowed_seed(item, flag="--seeds") for item in raw_seeds
                )
                if len(set(parsed)) != len(parsed):
                    raise ValueError(
                        f"Duplicate seeds in --diagnose --seeds: {list(parsed)}"
                    )
                if len(parsed) == 1:
                    return "diagnose", parsed[0], {}
                return "diagnose_multi", None, {"seeds": parsed}
            raise ValueError(
                "Invalid --diagnose usage; pass args=['--diagnose'], "
                "['--diagnose', '--seed', '<allowed_dev_seed>'], "
                "['--diagnose', '--seeds', '<s1,s2,...>'], or "
                "['--diagnose', '--all-dev-seeds']"
            )
        if args[0] == "--resume-from-segment":
            if len(args) not in (2, 4):
                raise ValueError(
                    "Invalid --resume-from-segment usage; pass "
                    "args=['--resume-from-segment', 'auto|<seg_idx>'] "
                    "(optionally followed by ['--seed', '<allowed_dev_seed>'])"
                )
            raw_seg = args[1].strip().lower()
            seg_spec: str | int
            if raw_seg == "auto":
                seg_spec = "auto"
            else:
                try:
                    seg_spec = int(raw_seg)
                except ValueError as err:
                    raise ValueError(
                        f"Invalid --resume-from-segment target {args[1]!r}: expected 'auto' or integer >= 1"
                    ) from err
                if seg_spec < 1:
                    raise ValueError(
                        f"Resume segment index must be >= 1 (or 'auto'), got {seg_spec}"
                    )
            seed = self.dev_seed
            if len(args) == 4:
                if args[2] != "--seed":
                    raise ValueError(
                        "Invalid --resume-from-segment option; expected '--seed <allowed_dev_seed>'"
                    )
                seed = self._parse_allowed_seed(args[3], flag="--seed")
            return "resume_segment", seed, {"segment": seg_spec}
        if any(arg.startswith(("/private", "/home")) for arg in args):
            raise ValueError("Probe arguments may not reference host-private paths")
        if (
            len(args) >= 2
            and args[0] == "-c"
            and len(args[1]) > _MAX_INLINE_PROBE_CHARS
        ):
            raise ValueError(
                f"Inline '-c' probe exceeds {_MAX_INLINE_PROBE_CHARS} chars "
                "(bloats multi-turn context). Write your script to /job/scratch/probe.py "
                "and call sim_python(args=['scratch/probe.py']) instead."
            )
        return "probe", None, {}

    def _build_sandbox_cmd(
        self,
        *,
        snapshot: Path,
        cache_dir: Path,
        inner_cmd: list[str],
        extra_rw_binds: Sequence[tuple[Path, str]] = (),
        omp_threads: int = 2,
    ) -> list[str]:
        labels = self.cache_dir / _LABEL_DIR
        labels.mkdir(parents=True, exist_ok=True)
        cmd = sandbox(
            self.job.work_dir,
            gpu=True,
            python=self.python_prefix,
            ro_binds=(
                (self.repo_root, "/src"),
                (self.job.output_dir / "runs", "/runs"),
            ),
            rw_binds=_sim_rw_binds(
                cache_dir,
                self.data_root,
                extra=extra_rw_binds,
            ),
            masked_paths=self.job.masked_paths,
            omp_threads=omp_threads,
        )
        cmd += _sim_data_overlay_args(
            self.data_root, cache_dir, assets_dir=self.job.work_dir / "assets"
        )
        for base in ("/cache", "/tmp/.cache"):
            cmd += ["--ro-bind", str(labels), f"{base}/{_LABEL_DIR}"]
        for name in ("task.yaml", "frozen", ".agents"):
            cmd += ["--ro-bind", str(self.job.work_dir / name), f"/job/{name}"]
        if (self.job.work_dir / "assets").is_dir():
            cmd += ["--ro-bind", str(self.job.work_dir / "assets"), "/job/assets"]
        cmd += ["--ro-bind", str(snapshot), "/job/editable", "--", *inner_cmd]
        return cmd

    def _exec_sandboxed(
        self,
        *,
        snapshot: Path,
        log_path: Path,
        inner_cmd: list[str],
        extra_rw_binds: Sequence[tuple[Path, str]] = (),
    ) -> tuple[int, float]:
        cmd = self._build_sandbox_cmd(
            snapshot=snapshot,
            cache_dir=self.cache_dir,
            inner_cmd=inner_cmd,
            extra_rw_binds=extra_rw_binds,
        )

        lock_timeout = (
            3600 if self.deadline is None else self.deadline - time.monotonic()
        )
        with serial_lock(self.lock_paths, timeout_seconds=lock_timeout):
            free_vram = gpu_free_mib()
            if free_vram is not None and free_vram < self.min_gpu_free_mib:
                raise MemoryError(
                    f"GPU free VRAM {free_vram} MiB < {self.min_gpu_free_mib} MiB admission floor"
                )
            started = time.monotonic()
            timeout = self.per_call_timeout_s
            if self.deadline is not None:
                timeout = min(timeout, self.deadline - started)
                if timeout <= 0:
                    raise TimeoutError("Agent wall budget exhausted")
            with child(cmd, log_path, admit_gib=self.admit_gib) as proc:
                while proc.poll() is None:
                    check(
                        started,
                        timeout,
                        self.stats,
                        stop_gib=self.stop_gib,
                    )
                    time.sleep(0.1)
                rc = proc.returncode
            wall = time.monotonic() - started
        self.stats["sim_wall_s"] = round(self.stats.get("sim_wall_s", 0) + wall, 3)
        return rc, wall

    def _summarize_stock(
        self,
        *,
        run_dir: Path,
        log_path: Path,
        rc: int,
        seed: int,
    ) -> tuple[dict[str, Any], bool]:
        summary = inspect_trajectory(
            run_dir,
            original_selector=self._original_frozen_selector(),
            log_path=log_path,
        )
        passed = _seed_passed(returncode=rc, seed=seed, traj=summary)
        return summary, passed

    def _record_best_primary(
        self,
        *,
        call_name: str,
        passed: bool,
        summary: dict[str, Any],
        submitted_hashes: dict[str, str],
    ) -> None:
        score = (passed, int(summary.get("segments_passed", 0)))
        if score >= tuple(self.stats.get("best_stock_score", (False, 0))):
            self.stats["best_stock_score"] = score
            self.stats["best_stock_run"] = f"/runs/{call_name}/candidate"
            self.stats["best_stock_hashes"] = submitted_hashes

    def _handle_resident_fallback(self, err: Exception, log_path: Path) -> None:
        self.stats["resident_fallbacks"] = self.stats.get("resident_fallbacks", 0) + 1
        self.stats["last_resident_fallback_error"] = f"{type(err).__name__}: {err}"[
            :300
        ]
        self.close()
        if log_path.exists():
            log_path.replace(log_path.with_suffix(".resident_failed.log"))

    def _run_stock_via_resident(
        self,
        *,
        call_name: str,
        seed: int,
        run_rel_dir: str,
        log_rel_path: str,
    ) -> tuple[int, float, dict[str, Any]]:
        worker = self._get_resident()
        started = time.monotonic()
        reply = worker.request(
            {
                "op": "stock_run",
                "seed": seed,
                "candidate_id": call_name,
                "candidate_dir": f"/runs/{call_name}/candidate",
                "trajectory_dir": f"/runs/{run_rel_dir}",
                "log_path": f"/runs/{log_rel_path}",
            },
            timeout_s=self.per_call_timeout_s,
        )
        wall = time.monotonic() - started
        self.stats["sim_wall_s"] = round(self.stats.get("sim_wall_s", 0.0) + wall, 3)
        if not reply.get("ok"):
            if self._is_resident_candidate_error(reply, worker):
                err_type = str(reply.get("error_type") or "ValueError")
                err_msg = str(reply.get("error") or "candidate config error")
                self.stats["resident_candidate_errors"] = (
                    self.stats.get("resident_candidate_errors", 0) + 1
                )
                reply = dict(reply)
                reply["candidate_error"] = f"{err_type}: {err_msg}"
                return 1, wall, reply
            raise RuntimeError(
                f"Resident stock_run error ({reply.get('error_type')}): {reply.get('error')}"
            )
        return int(reply.get("returncode", 1)), wall, reply

    def _run_diagnose(
        self,
        *,
        call_name: str,
        run_dir: Path,
        snapshot: Path,
        seed: int,
        submitted_hashes: dict[str, str] | None = None,
    ) -> str:
        self.stats["diagnose_calls"] = self.stats.get("diagnose_calls", 0) + 1
        log_path = run_dir / "sim.log"
        diag_path = run_dir / "diagnosis.json"
        cache_key = (seed, self._hashes_key(submitted_hashes))
        if submitted_hashes and cache_key in self._diag_cache:
            report = self._diag_cache[cache_key]
            diag_path.write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            log_path.write_text(
                f"Reused cached diagnosis for seed={seed} (identical candidate YAML hashes).\n",
                encoding="utf-8",
            )
            self.stats["diagnose_cache_hits"] = (
                self.stats.get("diagnose_cache_hits", 0) + 1
            )
            rc = 0 if report.get("success") else 2
            header = (
                f"sim_python {call_name} (diagnose seed={seed} cached) "
                f"exit={rc} wall=0.00s report=/runs/{call_name}/diagnosis.json "
                f"log=/runs/{call_name}/sim.log"
            )
            include_geom = not self._scene_geometry_emitted
            self._scene_geometry_emitted = True
            return "\n".join(
                [
                    header,
                    "diagnosis_summary:\n"
                    + format_diagnosis_summary(
                        report, include_scene_geometry=include_geom
                    ),
                ]
            )

        used_resident = False
        reply: dict[str, Any] = {}

        if self._resident_enabled():
            try:
                worker = self._get_resident()
                started = time.monotonic()
                reply = worker.request(
                    {
                        "op": "diagnose",
                        "seed": seed,
                        "candidate_id": call_name,
                        "candidate_dir": f"/runs/{call_name}/candidate",
                        "out_json_path": f"/runs/{call_name}/diagnosis.json",
                        "log_path": f"/runs/{call_name}/sim.log",
                        "renderer_reason": self.job.renderer_reason,
                    },
                    timeout_s=self.per_call_timeout_s,
                )
                wall = time.monotonic() - started
                self.stats["sim_wall_s"] = round(
                    self.stats.get("sim_wall_s", 0.0) + wall, 3
                )
                if not reply.get("ok"):
                    if self._is_resident_candidate_error(reply, worker):
                        err_type = str(reply.get("error_type") or "ValueError")
                        err_msg = str(reply.get("error") or "candidate config error")
                        self.stats["resident_candidate_errors"] = (
                            self.stats.get("resident_candidate_errors", 0) + 1
                        )
                        report = self._static_decode_diag_report(
                            seed=seed,
                            renderer=self.renderer,
                            err_type=err_type,
                            err_msg=err_msg,
                            wall_s=wall,
                        )
                        diag_path.write_text(
                            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8",
                        )
                        rc = 2
                        used_resident = True
                    else:
                        raise RuntimeError(
                            f"Resident diagnose error ({reply.get('error_type')}): {reply.get('error')}"
                        )
                else:
                    rc = int(reply.get("returncode", 2))
                    report = json.loads(diag_path.read_text(encoding="utf-8"))
                    used_resident = True
            except (MemoryError, TimeoutError):
                raise
            except Exception as err:
                self._handle_resident_fallback(err, log_path)

        if not used_resident:
            labels = self.cache_dir / _LABEL_DIR
            labels.mkdir(parents=True, exist_ok=True)
            extra_ro: list[tuple[Path, str]] = [
                (self.job.output_dir / "runs", "/runs"),
                (self.job.work_dir / "task.yaml", "/job/task.yaml"),
                (self.job.work_dir / "frozen", "/job/frozen"),
                (self.job.work_dir / ".agents", "/job/.agents"),
                (snapshot, "/job/editable"),
                (labels, f"/cache/{_LABEL_DIR}"),
                (labels, f"/tmp/.cache/{_LABEL_DIR}"),
            ]
            if (self.job.work_dir / "assets").is_dir():
                extra_ro.append((self.job.work_dir / "assets", "/job/assets"))
            timeout = self.per_call_timeout_s
            if self.deadline is not None:
                timeout = min(timeout, self.deadline - time.monotonic())
                if timeout <= 0:
                    raise TimeoutError("Agent wall budget exhausted")
            report, rc, wall = run_diagnosis_sandboxed(
                "/job/task.yaml",
                work_dir=self.job.work_dir,
                repo_root=self.repo_root,
                data_root=self.data_root,
                cache_dir=self.cache_dir,
                out_json_host=diag_path,
                log_path=log_path,
                seed=seed,
                device=self.device,
                renderer=self.renderer,
                disable_sensor=self.disable_sensor,
                python_prefix=self.python_prefix,
                extra_ro_binds=extra_ro,
                masked_paths=self.job.masked_paths,
                timeout_s=timeout,
                lock_paths=self.lock_paths,
                admit_gib=self.admit_gib,
                stop_gib=self.stop_gib,
                min_gpu_free_mib=self.min_gpu_free_mib,
                stats=self.stats,
            )
            self.stats["sim_wall_s"] = round(
                self.stats.get("sim_wall_s", 0.0) + wall, 3
            )

        if submitted_hashes and not str(report.get("terminal_reason") or "").startswith(
            "diagnosis_no_output"
        ):
            self._diag_cache[cache_key] = report

        mode_tag = "resident" if used_resident else "cold"
        header = (
            f"sim_python {call_name} (diagnose seed={seed} {mode_tag}) "
            f"exit={rc} wall={wall:.2f}s report=/runs/{call_name}/diagnosis.json "
            f"log=/runs/{call_name}/sim.log"
        )
        sections = [header]
        if used_resident and reply.get("resumable_segments"):
            ff_seg = (report.get("first_failure") or {}).get("segment_index")
            if ff_seg is None and not report.get("success"):
                sections.append(
                    f"resumable_segments: {reply['resumable_segments']} "
                    "(all segments completed; use sim_python(args=['--resume-from-segment', '<k>']) "
                    "for the segment manipulating the failing object to skip unchanged prefix segments)"
                )
            else:
                sections.append(
                    f"resumable_segments: {reply['resumable_segments']} "
                    "(use sim_python(args=['--resume-from-segment', 'auto']) for fast late-segment diagnosis)"
                )
        include_geom = not self._scene_geometry_emitted
        self._scene_geometry_emitted = True
        sections.append(
            "diagnosis_summary:\n"
            + format_diagnosis_summary(report, include_scene_geometry=include_geom)
        )
        return "\n".join(sections)

    def _run_diagnose_multi(
        self,
        *,
        call_name: str,
        run_dir: Path,
        snapshot: Path,
        seeds: Sequence[int],
    ) -> str:
        """Aggregate read-only physical diagnosis across multiple allowed dev seeds."""
        self.stats["diagnose_calls"] = self.stats.get("diagnose_calls", 0) + 1
        seed_list = [int(s) for s in seeds]
        multi_path = run_dir / "diagnosis_multi.json"
        used_resident = False
        total_wall = 0.0
        reports: list[dict[str, Any]] = []

        if self._resident_enabled():
            try:
                worker = self._get_resident()
                for seed in seed_list:
                    s_dir = run_dir / f"seed-{seed}"
                    s_dir.mkdir(parents=True, exist_ok=True)
                    diag_path = s_dir / "diagnosis.json"
                    started = time.monotonic()
                    reply = worker.request(
                        {
                            "op": "diagnose",
                            "seed": seed,
                            "candidate_id": call_name,
                            "candidate_dir": f"/runs/{call_name}/candidate",
                            "out_json_path": f"/runs/{call_name}/seed-{seed}/diagnosis.json",
                            "log_path": f"/runs/{call_name}/seed-{seed}/sim.log",
                            "renderer_reason": self.job.renderer_reason,
                        },
                        timeout_s=self.per_call_timeout_s,
                    )
                    wall = time.monotonic() - started
                    total_wall += wall
                    self.stats["sim_wall_s"] = round(
                        self.stats.get("sim_wall_s", 0.0) + wall, 3
                    )
                    if not reply.get("ok"):
                        if self._is_resident_candidate_error(reply, worker):
                            err_type = str(reply.get("error_type") or "ValueError")
                            err_msg = str(
                                reply.get("error") or "candidate config error"
                            )
                            self.stats["resident_candidate_errors"] = (
                                self.stats.get("resident_candidate_errors", 0) + 1
                            )
                            reports = [
                                self._static_decode_diag_report(
                                    seed=s,
                                    renderer=self.renderer,
                                    err_type=err_type,
                                    err_msg=err_msg,
                                    wall_s=wall if s == seed else 0.0,
                                )
                                for s in seed_list
                            ]
                            break
                        raise RuntimeError(
                            f"Resident diagnose error ({reply.get('error_type')}): {reply.get('error')}"
                        )
                    reports.append(json.loads(diag_path.read_text(encoding="utf-8")))
                agg = aggregate_multi_seed_diagnosis(reports)
                multi_path.write_text(
                    json.dumps(agg, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                rc = 0 if agg.get("all_passed") else 2
                used_resident = True
            except (MemoryError, TimeoutError):
                raise
            except Exception as err:
                self._handle_resident_fallback(err, run_dir / "sim.log")

        if not used_resident:
            labels = self.cache_dir / _LABEL_DIR
            labels.mkdir(parents=True, exist_ok=True)
            extra_ro: list[tuple[Path, str]] = [
                (self.job.output_dir / "runs", "/runs"),
                (self.job.work_dir / "task.yaml", "/job/task.yaml"),
                (self.job.work_dir / "frozen", "/job/frozen"),
                (self.job.work_dir / ".agents", "/job/.agents"),
                (snapshot, "/job/editable"),
                (labels, f"/cache/{_LABEL_DIR}"),
                (labels, f"/tmp/.cache/{_LABEL_DIR}"),
            ]
            if (self.job.work_dir / "assets").is_dir():
                extra_ro.append((self.job.work_dir / "assets", "/job/assets"))
            timeout = self.per_call_timeout_s * max(1, len(seed_list))
            if self.deadline is not None:
                timeout = min(timeout, self.deadline - time.monotonic())
                if timeout <= 0:
                    raise TimeoutError("Agent wall budget exhausted")
            agg, rc, total_wall = run_diagnosis_sandboxed(
                "/job/task.yaml",
                work_dir=self.job.work_dir,
                repo_root=self.repo_root,
                data_root=self.data_root,
                cache_dir=self.cache_dir,
                out_json_host=multi_path,
                log_path=run_dir / "sim.log",
                seeds=seed_list,
                device=self.device,
                renderer=self.renderer,
                disable_sensor=self.disable_sensor,
                python_prefix=self.python_prefix,
                extra_ro_binds=extra_ro,
                masked_paths=self.job.masked_paths,
                timeout_s=timeout,
                lock_paths=self.lock_paths,
                admit_gib=self.admit_gib,
                stop_gib=self.stop_gib,
                min_gpu_free_mib=self.min_gpu_free_mib,
                stats=self.stats,
            )
            self.stats["sim_wall_s"] = round(
                self.stats.get("sim_wall_s", 0.0) + total_wall, 3
            )

        mode_tag = "resident" if used_resident else "cold"
        header = (
            f"sim_python {call_name} (diagnose_multi {agg.get('passed_count')}/{agg.get('total_count')} "
            f"seeds={seed_list} {mode_tag}) exit={rc} wall={total_wall:.2f}s "
            f"report=/runs/{call_name}/diagnosis_multi.json"
        )
        return "\n".join(
            [
                header,
                "multi_seed_diagnosis_summary:\n"
                + format_multi_seed_diagnosis_summary(agg),
            ]
        )

    def _run_resume_segment(
        self,
        *,
        call_name: str,
        run_dir: Path,
        seed: int,
        segment: str | int,
    ) -> str:
        if self._resident_disabled_reason is not None:
            raise ValueError(
                f"Segment checkpoint resume is disabled ({self._resident_disabled_reason}); "
                "all calls now run in fresh cold processes. Use sim_python(args=['--diagnose']) directly."
            )
        if not self.use_resident_worker:
            raise ValueError(
                "Segment checkpoint resume requires the resident worker "
                "(enabled by default; do not pass --no-resident-worker)."
            )
        self.stats["resume_calls"] = self.stats.get("resume_calls", 0) + 1
        diag_path = run_dir / "diagnosis.json"
        worker = self._get_resident()
        started = time.monotonic()
        reply = worker.request(
            {
                "op": "resume_segment",
                "seed": seed,
                "segment": segment,
                "candidate_id": call_name,
                "candidate_dir": f"/runs/{call_name}/candidate",
                "out_json_path": f"/runs/{call_name}/diagnosis.json",
                "log_path": f"/runs/{call_name}/sim.log",
                "renderer_reason": self.job.renderer_reason,
            },
            timeout_s=self.per_call_timeout_s,
        )
        wall = time.monotonic() - started
        self.stats["sim_wall_s"] = round(self.stats.get("sim_wall_s", 0.0) + wall, 3)
        if not reply.get("ok"):
            err_type = reply.get("error_type") or "RuntimeError"
            err_msg = reply.get("error") or "resume_segment failed"
            if err_type == "ValueError":
                raise ValueError(str(err_msg))
            log_path = run_dir / "sim.log"
            raw_tail = _format_concise_log_tail(
                log_path, max_chars=1600, strip_demo_trace=True
            )
            return "\n".join(
                [
                    f"sim_python {call_name} (resume_segment seed={seed} ERROR) "
                    f"exit=2 wall={wall:.2f}s log=/runs/{call_name}/sim.log",
                    f"resume_error: {err_type}: {err_msg}",
                    "hint: The candidate YAML raised an execution error during resumed "
                    "segment execution. Inspect the log tail or run sim_python(args=['--diagnose']) "
                    "from segment 0.",
                    "--- log tail ---\n" + raw_tail,
                ]
            )
        rc = int(reply.get("returncode", 2))
        report = json.loads(diag_path.read_text(encoding="utf-8"))
        resumed_seg = report.get("resumed_from_segment")
        ckpt_src = report.get("checkpoint_candidate")
        header = (
            f"sim_python {call_name} (resume_segment seed={seed} from_seg={resumed_seg} "
            f"ckpt={ckpt_src}) exit={rc} wall={wall:.2f}s "
            f"report=/runs/{call_name}/diagnosis.json log=/runs/{call_name}/sim.log"
        )
        include_geom = not self._scene_geometry_emitted
        self._scene_geometry_emitted = True
        sections = [
            header,
            "qualification_notice: Resumed segment-checkpoint run is diagnostic only "
            "(is_full_stock_qualification=False). Run sim_python(args=[]) and/or "
            "sim_python(args=['--verify-dev-seeds']) from segment 0 to verify end-to-end.",
            "diagnosis_summary:\n"
            + format_diagnosis_summary(report, include_scene_geometry=include_geom),
        ]
        return "\n".join(sections)

    def __call__(self, args: list[str]) -> str:
        """Validate the current candidate and dispatch one simulator request.

        Args:
            args: Arguments of a single sim_python request.

        Returns:
            A compact tool response with paths to the detailed receipts.
        """
        mode, target_seed, mode_opts = self._parse_call_mode(args)
        review, files = review_candidate(self.job.output_dir)
        if not review["passed"]:
            raise ValueError("; ".join(review["violations"]))

        self._counter += 1
        call_name = f"sim-{self._counter:02d}"
        run_dir = self.job.output_dir / "runs" / call_name
        run_dir.mkdir(parents=True, exist_ok=True)
        snapshot = run_dir / "candidate"
        snapshot.mkdir()
        for name, content in files.items():
            (snapshot / name).write_bytes(content)
        (run_dir / "candidate.json").write_text(json.dumps(review, indent=2))

        if mode == "dev_gate":
            return self._run_dev_gate(
                call_name=call_name,
                run_dir=run_dir,
                snapshot=snapshot,
                submitted_hashes=review["submitted_hashes"],
            )
        if mode == "diagnose":
            assert target_seed is not None
            return self._run_diagnose(
                call_name=call_name,
                run_dir=run_dir,
                snapshot=snapshot,
                seed=target_seed,
                submitted_hashes=review["submitted_hashes"],
            )
        if mode == "diagnose_multi":
            return self._run_diagnose_multi(
                call_name=call_name,
                run_dir=run_dir,
                snapshot=snapshot,
                seeds=mode_opts["seeds"],
            )
        if mode == "resume_segment":
            assert target_seed is not None
            return self._run_resume_segment(
                call_name=call_name,
                run_dir=run_dir,
                seed=target_seed,
                segment=mode_opts["segment"],
            )

        log_path = run_dir / "sim.log"
        is_stock_run = mode == "stock_single"
        used_resident = False
        resident_reply: dict[str, Any] = {}
        if is_stock_run and self._resident_enabled():
            assert target_seed is not None
            try:
                rc, wall, resident_reply = self._run_stock_via_resident(
                    call_name=call_name,
                    seed=target_seed,
                    run_rel_dir=call_name,
                    log_rel_path=f"{call_name}/sim.log",
                )
                used_resident = True
            except (MemoryError, TimeoutError):
                raise
            except Exception as err:
                self._handle_resident_fallback(err, log_path)

        if not used_resident:
            if is_stock_run:
                assert target_seed is not None
                inner_cmd = _stock_cli_args(
                    "/job/task.yaml",
                    seed=target_seed,
                    device=self.device,
                    trajectory_dir=f"/runs/{call_name}",
                    renderer=self.renderer,
                    disable_sensor=self.disable_sensor,
                )
                extra_rw = ((run_dir, f"/runs/{call_name}"),)
            else:
                inner_cmd = ["/opt/py/bin/python", "-B", *args]
                extra_rw = ()

            rc, wall = self._exec_sandboxed(
                snapshot=snapshot,
                log_path=log_path,
                inner_cmd=inner_cmd,
                extra_rw_binds=extra_rw,
            )

        mode_suffix = " resident" if used_resident else ""
        label = (
            f"stock_cli seed={target_seed}{mode_suffix}" if is_stock_run else "probe"
        )
        header = (
            f"sim_python {call_name} ({label}) "
            f"exit={rc} wall={wall:.2f}s log=/runs/{call_name}/sim.log"
        )
        sections = [header]
        if used_resident and resident_reply.get("resumable_segments"):
            sections.append(
                f"resumable_segments: {resident_reply['resumable_segments']}"
            )
        if is_stock_run:
            assert target_seed is not None
            # A process can exit cleanly without a valid trajectory or rule replay.
            self.stats["last_stock_completed"] = False
            self.stats["last_stock_passed"] = False
            if resident_reply.get("candidate_error"):
                sections.append(
                    "trajectory_summary: "
                    + json.dumps(
                        {
                            "has_trajectory": False,
                            "completed": False,
                            "success": False,
                            "terminal_reason": "static_decode_failed",
                            "error": resident_reply["candidate_error"],
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
            else:
                try:
                    summary, passed = self._summarize_stock(
                        run_dir=run_dir, log_path=log_path, rc=rc, seed=target_seed
                    )
                    self.stats["last_stock_completed"] = bool(
                        summary.get("execution_completed")
                    )
                    self.stats["last_stock_passed"] = passed
                    if passed and summary.get("trajectory_file"):
                        self._passed_stock_cache[
                            (target_seed, self._hashes_key(review["submitted_hashes"]))
                        ] = {
                            "call_name": call_name,
                            "traj_file": Path(summary["trajectory_file"]),
                            "log_path": log_path,
                        }
                    if target_seed == self.dev_seed:
                        self._record_best_primary(
                            call_name=call_name,
                            passed=passed,
                            summary=summary,
                            submitted_hashes=review["submitted_hashes"],
                        )
                        if not self.dev_verify_seeds:
                            gate_score = (
                                passed,
                                int(passed),
                                int(summary.get("segments_passed", 0)),
                            )
                            if gate_score >= tuple(
                                self.stats.get("best_dev_gate_score", (False, 0, 0))
                            ):
                                self.stats["best_dev_gate_score"] = gate_score
                                self.stats["best_dev_gate_run"] = (
                                    f"/runs/{call_name}/candidate"
                                )
                                self.stats["best_dev_gate_hashes"] = review[
                                    "submitted_hashes"
                                ]
                    compact_segs = []
                    for seg in summary.get("segments") or ():
                        if not isinstance(seg, dict):
                            continue
                        s_row: dict[str, Any] = {
                            "name": seg.get("name"),
                            "ok": bool(seg.get("success", False)),
                        }
                        if isinstance(seg.get("start_step"), int) and isinstance(
                            seg.get("end_step"), int
                        ):
                            s_row["steps"] = seg["end_step"] - seg["start_step"]
                        if not s_row["ok"]:
                            for fk in (
                                "outcome_kind",
                                "failure_reason",
                                "terminal_events",
                                "plan_failures",
                            ):
                                if seg.get(fk):
                                    s_row[fk] = seg[fk]
                            if not seg.get("terminal_events") and seg.get(
                                "runtime_failures"
                            ):
                                s_row["runtime_failures"] = seg["runtime_failures"]
                        compact_segs.append(s_row)
                    traj_payload: dict[str, Any] = {
                        k: summary.get(k)
                        for k in (
                            "has_trajectory",
                            "completed",
                            "success",
                            "terminal_reason",
                            "segments_passed",
                            "segments_total",
                            "has_final_acceptance_rules",
                            "evaluation_replayed_passed",
                            "failed_final_acceptance",
                        )
                        if summary.get(k) is not None
                    }
                    traj_payload["segments"] = compact_segs
                    sections.append(
                        "trajectory_summary: "
                        + json.dumps(
                            traj_payload,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                    )
                    if (
                        target_seed == self.dev_seed
                        and passed
                        and self.dev_verify_seeds
                    ):
                        sections.append(
                            "dev_gate_hint: primary seed passed; run "
                            "sim_python(args=['--verify-dev-seeds']) to verify all "
                            f"development seeds {list(self.dev_gate_seeds)} before concluding."
                        )
                except Exception as err:
                    sections.append(
                        f"trajectory_parse_error: {type(err).__name__}: {err}"
                    )

        raw_tail = _format_concise_log_tail(
            log_path,
            max_chars=_CONCISE_LOG_TAIL_BYTES,
            strip_demo_trace=is_stock_run,
        )
        if raw_tail:
            sections.append("--- log tail ---\n" + raw_tail)
        return "\n".join(sections)

    def _run_dev_gate(
        self,
        *,
        call_name: str,
        run_dir: Path,
        snapshot: Path,
        submitted_hashes: dict[str, str],
    ) -> str:
        """Run unmodified stock CLI across all declared dev seeds on one candidate snapshot.

        Runs the primary ``dev_seed`` first for fast fail-fast short-circuit and
        cache warming; if primary passes and ``eval_workers > 1``, executes the
        remaining ``dev_verify_seeds`` concurrently under RAM/VRAM admission control.
        """
        per_seed: list[dict[str, Any]] = []
        first_fail_log: Path | None = None
        last_log: Path | None = None
        peak_workers = 1

        def _collect_row(
            seed: int,
            seed_dir: Path,
            log_path: Path,
            rc: int,
            wall: float,
            *,
            reused_from: str | None = None,
            candidate_error: str | None = None,
        ) -> tuple[dict[str, Any], dict[str, Any], bool]:
            if candidate_error:
                summary: dict[str, Any] = {
                    "has_trajectory": False,
                    "completed": False,
                    "success": False,
                    "terminal_reason": "static_decode_failed",
                    "error": candidate_error,
                }
                passed = False
            else:
                try:
                    summary, passed = self._summarize_stock(
                        run_dir=seed_dir, log_path=log_path, rc=rc, seed=seed
                    )
                except Exception as err:
                    summary = {
                        "has_trajectory": False,
                        "completed": False,
                        "success": False,
                        "error": f"{type(err).__name__}: {err}",
                    }
                    passed = False
            row: dict[str, Any] = {
                "seed": seed,
                "returncode": rc,
                "wall_s": round(wall, 3),
                "passed": passed,
                "segments_passed": summary.get("segments_passed", 0),
                "segments_total": summary.get("segments_total", 0),
                "terminal_reason": summary.get("terminal_reason"),
                "evaluation_replayed_passed": summary.get("evaluation_replayed_passed"),
                "initial_state_sha256": summary.get("initial_state_sha256"),
                "trajectory_sha256": summary.get("trajectory_sha256"),
                "log": f"/runs/{call_name}/seed-{seed}/sim.log",
            }
            if reused_from:
                row["reused_from"] = reused_from
            if candidate_error:
                row["error"] = candidate_error
            elif not passed:
                for seg in summary.get("segments") or ():
                    if isinstance(seg, dict) and not seg.get("success", False):
                        failed_seg = {
                            k: seg.get(k)
                            for k in (
                                "name",
                                "outcome_kind",
                                "failure_reason",
                                "terminal_events",
                                "plan_failures",
                            )
                            if seg.get(k)
                        }
                        if not failed_seg.get("terminal_events") and seg.get(
                            "runtime_failures"
                        ):
                            failed_seg["runtime_failures"] = seg["runtime_failures"]
                        if failed_seg:
                            row["first_failed_segment"] = failed_seg
                        break
                if summary.get("failed_final_acceptance"):
                    row["failed_final_acceptance"] = summary["failed_final_acceptance"]
            return row, summary, passed

        hashes_key = self._hashes_key(submitted_hashes)

        def _try_reuse_cached_seed(
            seed: int, seed_dir: Path, seed_log: Path
        ) -> str | None:
            cached = self._passed_stock_cache.get((seed, hashes_key))
            if not cached:
                return None
            traj_src = Path(cached["traj_file"])
            if not traj_src.is_file():
                return None
            shutil.copy2(traj_src, seed_dir / traj_src.name)
            src_log = Path(cached["log_path"])
            if src_log.is_file():
                shutil.copy2(src_log, seed_log)
            else:
                seed_log.write_text(
                    f"Reused verified trajectory from {cached['call_name']} (seed={seed}).\n",
                    encoding="utf-8",
                )
            self.stats["dev_gate_seed_reuses"] = (
                self.stats.get("dev_gate_seed_reuses", 0) + 1
            )
            return str(cached["call_name"])

        # Step 1: Primary dev_seed serially (reuse verified receipt if exact hashes just passed).
        primary_seed = self.dev_gate_seeds[0]
        primary_dir = run_dir / f"seed-{primary_seed}"
        primary_dir.mkdir(parents=True, exist_ok=True)
        primary_log = primary_dir / "sim.log"
        last_log = primary_log
        used_resident_primary = False
        reused_primary = _try_reuse_cached_seed(primary_seed, primary_dir, primary_log)
        primary_cand_err: str | None = None
        if reused_primary is not None:
            rc0, wall0 = 0, 0.0
            used_resident_primary = self._resident_enabled()
        elif self._resident_enabled():
            try:
                rc0, wall0, reply0 = self._run_stock_via_resident(
                    call_name=call_name,
                    seed=primary_seed,
                    run_rel_dir=f"{call_name}/seed-{primary_seed}",
                    log_rel_path=f"{call_name}/seed-{primary_seed}/sim.log",
                )
                primary_cand_err = reply0.get("candidate_error")
                used_resident_primary = True
            except (MemoryError, TimeoutError):
                raise
            except Exception as err:
                self._handle_resident_fallback(err, primary_log)
        if reused_primary is None and not used_resident_primary:
            primary_cmd = _stock_cli_args(
                "/job/task.yaml",
                seed=primary_seed,
                device=self.device,
                trajectory_dir=f"/runs/{call_name}/seed-{primary_seed}",
                renderer=self.renderer,
                disable_sensor=self.disable_sensor,
            )
            rc0, wall0 = self._exec_sandboxed(
                snapshot=snapshot,
                log_path=primary_log,
                inner_cmd=primary_cmd,
                extra_rw_binds=(
                    (primary_dir, f"/runs/{call_name}/seed-{primary_seed}"),
                ),
            )
        total_wall = wall0
        row0, summary0, passed0 = _collect_row(
            primary_seed,
            primary_dir,
            primary_log,
            rc0,
            wall0,
            reused_from=reused_primary,
            candidate_error=primary_cand_err,
        )
        if passed0 and reused_primary is None and summary0.get("trajectory_file"):
            self._passed_stock_cache[(primary_seed, hashes_key)] = {
                "call_name": call_name,
                "traj_file": Path(summary0["trajectory_file"]),
                "log_path": primary_log,
            }
        self._record_best_primary(
            call_name=call_name,
            passed=passed0,
            summary=summary0,
            submitted_hashes=submitted_hashes,
        )
        if not passed0:
            first_fail_log = primary_log
        per_seed.append(row0)

        # Step 2: If primary passed, run remaining dev_verify_seeds.
        # Reuse any already-verified dev seed on identical submitted_hashes; for the rest,
        # when the resident worker is already warm, run in-process to skip cold startup.
        remaining_all = list(self.dev_gate_seeds[1:])
        remaining: list[int] = []
        if passed0 and remaining_all:
            for seed in remaining_all:
                s_dir = run_dir / f"seed-{seed}"
                s_dir.mkdir(parents=True, exist_ok=True)
                s_log = s_dir / "sim.log"
                reused_s = _try_reuse_cached_seed(seed, s_dir, s_log)
                if reused_s is not None:
                    row, _, passed = _collect_row(
                        seed, s_dir, s_log, 0, 0.0, reused_from=reused_s
                    )
                    if passed:
                        per_seed.append(row)
                        continue
                remaining.append(seed)

        if passed0 and remaining:
            if used_resident_primary and self._resident_enabled():
                resident_remaining_ok = True
                for idx_rem, seed in enumerate(remaining):
                    s_dir = run_dir / f"seed-{seed}"
                    s_dir.mkdir(parents=True, exist_ok=True)
                    s_log = s_dir / "sim.log"
                    last_log = s_log
                    try:
                        rc, wall, reply_s = self._run_stock_via_resident(
                            call_name=call_name,
                            seed=seed,
                            run_rel_dir=f"{call_name}/seed-{seed}",
                            log_rel_path=f"{call_name}/seed-{seed}/sim.log",
                        )
                    except (MemoryError, TimeoutError):
                        raise
                    except Exception as err:
                        self._handle_resident_fallback(err, s_log)
                        remaining = remaining[idx_rem:]
                        resident_remaining_ok = False
                        break
                    total_wall += wall
                    row, summary_s, passed = _collect_row(
                        seed,
                        s_dir,
                        s_log,
                        rc,
                        wall,
                        candidate_error=reply_s.get("candidate_error"),
                    )
                    if passed and summary_s.get("trajectory_file"):
                        self._passed_stock_cache[(seed, hashes_key)] = {
                            "call_name": call_name,
                            "traj_file": Path(summary_s["trajectory_file"]),
                            "log_path": s_log,
                        }
                    if not passed and first_fail_log is None:
                        first_fail_log = s_log
                    per_seed.append(row)
                if resident_remaining_ok:
                    remaining = []

        if passed0 and remaining:
            seed_dirs: dict[int, tuple[Path, Path]] = {}
            for seed in remaining:
                s_dir = run_dir / f"seed-{seed}"
                s_dir.mkdir(parents=True, exist_ok=True)
                seed_dirs[seed] = (s_dir, s_dir / "sim.log")

            def _build_verify_cmd(
                seed: int, worker_cache: Path, omp_threads: int
            ) -> tuple[list[str], Path]:
                s_dir, s_log = seed_dirs[seed]
                inner_cmd = _stock_cli_args(
                    "/job/task.yaml",
                    seed=seed,
                    device=self.device,
                    trajectory_dir=f"/runs/{call_name}/seed-{seed}",
                    renderer=self.renderer,
                    disable_sensor=self.disable_sensor,
                )
                cmd = self._build_sandbox_cmd(
                    snapshot=snapshot,
                    cache_dir=worker_cache,
                    inner_cmd=inner_cmd,
                    extra_rw_binds=((s_dir, f"/runs/{call_name}/seed-{seed}"),),
                    omp_threads=omp_threads,
                )
                return cmd, s_log

            gpu_heavy = self.renderer != "no-render" or self.device.startswith("cuda")
            outcomes, batch_wall, peak_workers = _run_seeds_bounded(
                remaining,
                build_cmd=_build_verify_cmd,
                cache_dir=self.cache_dir,
                max_workers=self.eval_workers,
                timeout_s=self.per_call_timeout_s,
                lock_paths=self.lock_paths,
                admit_gib=self.admit_gib,
                stop_gib=self.stop_gib,
                min_gpu_free_mib=self.min_gpu_free_mib,
                per_worker_ram_gib=self.per_worker_ram_gib,
                gpu_heavy=gpu_heavy,
                launch_stagger_s=self.launch_stagger_s,
                stats=self.stats,
                deadline=self.deadline,
            )
            self.stats["sim_wall_s"] = round(
                self.stats.get("sim_wall_s", 0.0) + batch_wall, 3
            )
            total_wall += batch_wall

            for seed, (rc, wall) in zip(remaining, outcomes):
                s_dir, s_log = seed_dirs[seed]
                last_log = s_log
                row, _, passed = _collect_row(seed, s_dir, s_log, rc, wall)
                if not passed and first_fail_log is None:
                    first_fail_log = s_log
                per_seed.append(row)

        passed_count = sum(1 for row in per_seed if row["passed"])
        all_passed = len(per_seed) == len(self.dev_gate_seeds) and passed_count == len(
            self.dev_gate_seeds
        )
        cold_parity_info: dict[str, Any] | None = None
        if (
            all_passed
            and self.cold_parity_check
            and used_resident_primary
            and hashes_key not in self._cold_verified_hashes
        ):
            cold_dir = run_dir / f"cold-parity-seed-{primary_seed}"
            cold_dir.mkdir(parents=True, exist_ok=True)
            cold_log = cold_dir / "sim.log"
            cold_cmd = _stock_cli_args(
                "/job/task.yaml",
                seed=primary_seed,
                device=self.device,
                trajectory_dir=f"/runs/{call_name}/cold-parity-seed-{primary_seed}",
                renderer=self.renderer,
                disable_sensor=self.disable_sensor,
            )
            rc_cold, wall_cold = self._exec_sandboxed(
                snapshot=snapshot,
                log_path=cold_log,
                inner_cmd=cold_cmd,
                extra_rw_binds=(
                    (cold_dir, f"/runs/{call_name}/cold-parity-seed-{primary_seed}"),
                ),
            )
            total_wall += wall_cold
            cold_row, cold_sum, cold_ok = _collect_row(
                primary_seed, cold_dir, cold_log, rc_cold, wall_cold
            )
            self.stats["cold_parity_checks"] = (
                self.stats.get("cold_parity_checks", 0) + 1
            )
            cold_parity_info = {
                "seed": primary_seed,
                "passed": cold_ok,
                "returncode": rc_cold,
                "wall_s": round(wall_cold, 3),
                "terminal_reason": cold_sum.get("terminal_reason"),
                "segments_passed": cold_sum.get("segments_passed", 0),
                "segments_total": cold_sum.get("segments_total", 0),
                "log": f"/runs/{call_name}/cold-parity-seed-{primary_seed}/sim.log",
            }
            if cold_row.get("first_failed_segment"):
                cold_parity_info["first_failed_segment"] = cold_row[
                    "first_failed_segment"
                ]
            if cold_sum.get("failed_final_acceptance"):
                cold_parity_info["failed_final_acceptance"] = cold_sum[
                    "failed_final_acceptance"
                ]
            if cold_ok:
                self._cold_verified_hashes.add(hashes_key)
            else:
                self.stats["cold_parity_failures"] = (
                    self.stats.get("cold_parity_failures", 0) + 1
                )
                self._retire_resident_on_parity_mismatch(
                    f"dev_gate_cold_parity_mismatch(seed={primary_seed})"
                )
                all_passed = False
                first_fail_log = cold_log

        total_segments = sum(int(row.get("segments_passed", 0)) for row in per_seed)
        recorded = [row for row in per_seed if row.get("trajectory_sha256")]
        diversity = {
            "recorded": len(recorded),
            "distinct_initial_states": len(
                {
                    r["initial_state_sha256"]
                    for r in recorded
                    if r.get("initial_state_sha256")
                }
            ),
            "distinct_trajectories": len({r["trajectory_sha256"] for r in recorded}),
        }
        gate_score = (all_passed, passed_count, total_segments)
        if gate_score >= tuple(self.stats.get("best_dev_gate_score", (False, 0, 0))):
            self.stats["best_dev_gate_score"] = gate_score
            self.stats["best_dev_gate_run"] = f"/runs/{call_name}/candidate"
            self.stats["best_dev_gate_hashes"] = submitted_hashes

        gate_receipt: dict[str, Any] = {
            "all_passed": all_passed,
            "passed_count": passed_count,
            "total_seeds": len(self.dev_gate_seeds),
            "seeds_run": [r["seed"] for r in per_seed],
            "wall_s": round(total_wall, 3),
            "eval_workers": self.eval_workers,
            "peak_active_workers": peak_workers,
            "diversity": diversity,
            "results": per_seed,
        }
        if cold_parity_info is not None:
            gate_receipt["cold_parity_check"] = cold_parity_info
        (run_dir / "dev_gate.json").write_text(
            json.dumps(gate_receipt, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # Keep prompt reply concise (short hashes; full 64-char hashes are in dev_gate.json).
        compact_results = []
        for r in per_seed:
            cr = {k: v for k, v in r.items() if v is not None}
            for hkey in ("initial_state_sha256", "trajectory_sha256"):
                if isinstance(cr.get(hkey), str) and len(cr[hkey]) > 12:
                    cr[hkey] = cr[hkey][:12]
            compact_results.append(cr)
        compact_receipt = {**gate_receipt, "results": compact_results}

        header = (
            f"sim_python {call_name} (dev_gate {passed_count}/{len(self.dev_gate_seeds)}) "
            f"all_passed={all_passed} wall={total_wall:.2f}s "
            f"receipt=/runs/{call_name}/dev_gate.json"
        )
        sections = [
            header,
            "dev_gate_summary: "
            + json.dumps(compact_receipt, ensure_ascii=False, separators=(",", ":")),
        ]
        if cold_parity_info is not None and not cold_parity_info["passed"]:
            sections.append(
                f"cold_parity_notice: Resident worker passed dev seeds, but a fresh cold stock CLI "
                f"run on seed={primary_seed} FAILED (reason={cold_parity_info.get('terminal_reason')}). "
                "The diverged resident worker has been automatically retired; all subsequent sim_python "
                "calls (including --diagnose and --verify-dev-seeds) now execute in fresh cold processes "
                "matching final evaluation. Run sim_python(args=['--diagnose']) to inspect the exact cold "
                "failure trace, widen physical clearance/margin, and re-verify with --verify-dev-seeds."
            )
        tail_source = first_fail_log or last_log
        if tail_source is not None and tail_source.is_file():
            raw_tail = _format_concise_log_tail(
                tail_source,
                max_chars=_CONCISE_LOG_TAIL_BYTES,
                strip_demo_trace=True,
            )
            if raw_tail:
                sections.append(
                    f"--- log tail ({tail_source.parent.name}) ---\n" + raw_tail
                )
        return "\n".join(sections)


_SINGLE_BOOT_EVAL_SCRIPT = """
import argparse, gc, json, os, random, signal, sys, time
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from embodichain.lab.gym.envs.demo import execute_demo_episode
from embodichain.lab.gym.utils.gym_utils import (
    add_env_launcher_args_to_parser,
    build_env_cfg_from_args,
)
from embodichain.lab.gym.utils.registration import (
    discover_task_packages,
    execute_init_hooks,
)

selector, seeds_csv, device, renderer, disable_sensor_s, out_root_s, per_seed_timeout_s_str = sys.argv[1:8]
seeds = [int(s) for s in seeds_csv.split(",") if s.strip()]
disable_sensor = disable_sensor_s == "1"
out_root = Path(out_root_s)
per_seed_timeout_s = max(1.0, float(per_seed_timeout_s_str))


class _SeedTimeoutError(TimeoutError):
    pass


def _on_seed_alarm(_signum, _frame):
    raise _SeedTimeoutError(f"Seed execution exceeded per_seed_timeout_s={per_seed_timeout_s:g}s")


class _FdRedirect:
    def __init__(self, path: Path):
        self.path = path
        self._s1 = self._s2 = self._fd = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout.flush()
        sys.stderr.flush()
        self._s1 = os.dup(1)
        self._s2 = os.dup(2)
        self._fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.dup2(self._fd, 1)
        os.dup2(self._fd, 2)
        return self

    def __exit__(self, *_exc):
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            if self._s1 is not None:
                os.dup2(self._s1, 1)
                os.close(self._s1)
            if self._s2 is not None:
                os.dup2(self._s2, 2)
                os.close(self._s2)
            if self._fd is not None:
                os.close(self._fd)


results = []
env = None
boot_started = time.monotonic()
try:
    discover_task_packages()
    execute_init_hooks()
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser, require_gym_config=True)
    init_traj_dir = "/tmp/eval_single_boot_init_traj"
    os.makedirs(init_traj_dir, exist_ok=True)
    argv = [
        "--gym-config", selector,
        "--seed", str(seeds[0]),
        "--device", device,
        "--headless",
        "--renderer", renderer,
        "--filter-dataset-saving",
        "--record-trajectory",
        "--trajectory-save-dir", init_traj_dir,
    ]
    if disable_sensor:
        argv.append("--disable-sensor")
    args = parser.parse_args(argv)
    cfg, merged, kwargs = build_env_cfg_from_args(args)
    adapter_factory = getattr(cfg, "task_program_adapter_factory", None)
    env = gym.make(merged["id"], cfg=cfg, **kwargs)
    target = env.unwrapped
    boot_wall_s = round(time.monotonic() - boot_started, 3)

    prev_alarm = signal.signal(signal.SIGALRM, _on_seed_alarm)
    try:
        for seed in seeds:
            s_dir = out_root / f"seed-{seed}"
            s_dir.mkdir(parents=True, exist_ok=True)
            s_log = s_dir / "stock.log"
            t0 = time.monotonic()
            rc = 1
            err_text = None
            try:
                signal.setitimer(signal.ITIMER_REAL, per_seed_timeout_s)
                with _FdRedirect(s_log):
                    # Recreate task-program adapter so contact observers, monitor state,
                    # and planner caches never leak across seeds.
                    if adapter_factory is not None:
                        old_adapter = getattr(target, "_task_program_adapter", None)
                        if old_adapter is not None:
                            close_fn = getattr(old_adapter, "close", None)
                            if callable(close_fn):
                                close_fn()
                            target._task_program_adapter = None
                        target._active_task_program_bridge = None
                        target._task_program_adapter = adapter_factory.create_adapter(target)
                    else:
                        target._active_task_program_bridge = None

                    # Match stock `embodichain run-task --seed S` two-reset RNG progression:
                    # 1) gym.make(seed=S) initializes event_manager seed + runs reset invocation 0;
                    # 2) run_task.main() calls env.reset() (seed=None) advancing to invocation 1.
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed)
                    target.cfg.seed = seed
                    env.reset(seed=seed, options={"save_data": False})
                    env.reset(options={"save_data": False})

                    ep_res = execute_demo_episode(env)
                    ok = bool(ep_res.completed and ep_res.all_success)
                    if ok:
                        target.cfg.trajectory_save_dir = str(s_dir)
                        env.reset(options={"save_data": True})
                        rc = 0
                    else:
                        env.reset(options={"save_data": False})
                        print(
                            "Failed demo trace: "
                            + json.dumps(
                                ep_res.to_metadata(),
                                allow_nan=False,
                                sort_keys=True,
                                separators=(",", ":"),
                            ),
                            flush=True,
                        )
                        rc = 1
            except _SeedTimeoutError as err:
                err_text = f"TimeoutError: {err}"
                try:
                    with s_log.open("a", encoding="utf-8") as fp:
                        fp.write(f"\\nSingle-boot per-seed timeout: {err_text}\\n")
                except Exception:
                    pass
                try:
                    env.reset(options={"save_data": False})
                except Exception:
                    pass
                rc = 124
            except Exception as err:
                err_text = f"{type(err).__name__}: {err}"
                try:
                    with s_log.open("a", encoding="utf-8") as fp:
                        fp.write(f"\\nSingle-boot eval exception: {err_text}\\n")
                except Exception:
                    pass
                try:
                    env.reset(options={"save_data": False})
                except Exception:
                    pass
                rc = 1
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            results.append({
                "seed": seed,
                "returncode": rc,
                "wall_s": round(time.monotonic() - t0, 3),
                "error": err_text,
            })
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev_alarm)
except Exception as boot_err:
    boot_wall_s = round(time.monotonic() - boot_started, 3)
    for seed in seeds[len(results):]:
        results.append({
            "seed": seed,
            "returncode": 1,
            "wall_s": 0.0,
            "error": f"boot_error: {type(boot_err).__name__}: {boot_err}",
        })
finally:
    (out_root / "single_boot_results.json").write_text(
        json.dumps({"boot_wall_s": boot_wall_s, "results": results}, indent=2, ensure_ascii=False) + "\\n",
        encoding="utf-8",
    )
    if env is not None:
        try:
            target = getattr(env, "unwrapped", env)
            try:
                target.close(exit_process=False)
            except TypeError:
                env.close()
        except Exception:
            pass
sys.exit(0 if results and all(r["returncode"] == 0 for r in results) else 1)
"""


def evaluate_independent(
    output_dir: Path,
    *,
    repo_root: Path,
    data_root: Path,
    cache_dir: Path,
    seeds: Sequence[int],
    python_prefix: Path | None = None,
    device: str | None = None,
    renderer: str | None = None,
    disable_sensor: bool = True,
    per_seed_timeout_s: float = 360.0,
    lock_paths: Sequence[Path] = (DEFAULT_LOCK_PATH,),
    admit_gib: float = DEFAULT_ADMIT_GIB,
    stop_gib: float = DEFAULT_STOP_GIB,
    min_gpu_free_mib: int = 2048,
    max_workers: int = 1,
    per_worker_ram_gib: float = DEFAULT_PER_WORKER_RAM_GIB,
    launch_stagger_s: float = DEFAULT_LAUNCH_STAGGER_S,
    single_boot: bool = False,
) -> dict[str, Any]:
    """Evaluate a clean submission independently of the development worker.

    Args:
        output_dir: Trial directory containing the manifest and audited bundle.
        repo_root: SDK checkout mounted read-only in the sandbox.
        data_root: Local asset cache for the simulator.
        cache_dir: Writable evaluation cache separate from development.
        seeds: Ordered evaluation seeds, including any primary seed repeat.
        python_prefix: Python environment to mount, defaulting to the current one.
        device: Simulator device override, otherwise derived from the backend.
        renderer: Renderer override, otherwise taken from the staged manifest.
        disable_sensor: Disable sensors for headless runs.
        per_seed_timeout_s: Execution timeout for each seed in seconds.
        lock_paths: Host resource locks for admission.
        admit_gib: Available host RAM required at admission, in GiB.
        stop_gib: Available host RAM floor during execution, in GiB.
        min_gpu_free_mib: Required free GPU memory in MiB.
        max_workers: Concurrency bound for separate seed processes.
        per_worker_ram_gib: Host memory allowance per additional worker.
        launch_stagger_s: Minimum delay between worker starts.
        single_boot: Reuse one process instead of cold-starting each seed.

    Returns:
        Per-seed verdicts, aggregate pass counts, timing and diversity evidence.
    """
    output_dir = output_dir.resolve()
    repo_root = repo_root.resolve()
    data_root = data_root.resolve()
    cache_dir = cache_dir.resolve()
    eval_bundle = output_dir / "eval_bundle"
    host_meta = output_dir / "host_meta"
    manifest = json.loads((host_meta / "manifest.json").read_text(encoding="utf-8"))
    eval_root = output_dir / "independent_eval"
    eval_root.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    effective_device = device or _default_device(manifest["physics"])
    effective_renderer = renderer or manifest.get("renderer") or "no-render"
    python_env = (python_prefix or Path(sys.prefix)).resolve()
    selector_source = Path(manifest["selector_source"])
    original_frozen_selector = (
        selector_source if selector_source.is_file() else (eval_bundle / "task.yaml")
    )
    seed_list = list(seeds)
    effective_workers = _resolve_worker_count(max_workers, len(seed_list))
    stats: dict[str, Any] = {}

    seed_dirs: dict[int, tuple[Path, Path]] = {}
    for seed in seed_list:
        s_dir = eval_root / f"seed-{seed}"
        s_dir.mkdir(parents=True, exist_ok=True)
        seed_dirs[seed] = (s_dir, s_dir / "stock.log")

    eval_boot_wall_s: float | None = None
    if single_boot and len(seed_list) > 0:
        results_file = eval_root / "single_boot_results.json"
        if results_file.exists():
            results_file.unlink()
        boot_log = eval_root / "single_boot.log"
        # Independent single-boot sandbox mounts ONLY read-only eval_bundle and isolated eval_cache;
        # never mounts /job workspace and never adds /job to PYTHONPATH.
        cmd = (
            sandbox(
                eval_root,
                gpu=True,
                python=python_env,
                pythonpath=EVAL_GPU_PYTHONPATH,
                ro_binds=(
                    (repo_root, "/src"),
                    (eval_bundle, "/bundle"),
                ),
                rw_binds=_sim_rw_binds(
                    cache_dir,
                    data_root,
                    extra=((eval_root, "/eval_out"),),
                ),
                omp_threads=_omp_threads_for_workers(1),
            )
            + _sim_data_overlay_args(
                data_root, cache_dir, assets_dir=eval_bundle / "assets"
            )
            + [
                "--",
                "/opt/py/bin/python",
                "-B",
                "-c",
                _SINGLE_BOOT_EVAL_SCRIPT,
                "/bundle/task.yaml",
                ",".join(str(s) for s in seed_list),
                effective_device,
                effective_renderer,
                "1" if disable_sensor else "0",
                "/eval_out",
                str(per_seed_timeout_s),
            ]
        )
        # Allow one startup window plus one per-seed timeout window per seed.
        total_timeout = per_seed_timeout_s * max(1, len(seed_list)) + min(
            180.0, per_seed_timeout_s
        )
        with serial_lock(lock_paths):
            free_vram = gpu_free_mib()
            if free_vram is not None and free_vram < min_gpu_free_mib:
                raise MemoryError(
                    f"GPU free VRAM {free_vram} MiB < {min_gpu_free_mib} MiB admission floor"
                )
            started = time.monotonic()
            with child(cmd, boot_log, admit_gib=admit_gib) as proc:
                while proc.poll() is None:
                    check(started, total_timeout, stats, stop_gib=stop_gib)
                    time.sleep(0.1)
                proc_rc = proc.returncode
            eval_wall_s = time.monotonic() - started
        peak_active = 1
        effective_workers = 1
        by_seed: dict[int, tuple[int, float]] = {}
        if results_file.is_file():
            sb_payload = json.loads(results_file.read_text(encoding="utf-8"))
            eval_boot_wall_s = sb_payload.get("boot_wall_s")
            for row in sb_payload.get("results") or ():
                by_seed[int(row["seed"])] = (
                    int(row.get("returncode", 1)),
                    float(row.get("wall_s", 0.0)),
                )
        outcomes = [
            by_seed.get(seed, (proc_rc if proc_rc != 0 else 1, 0.0))
            for seed in seed_list
        ]
        eval_mode_label = "single-boot"
    else:

        def _build_eval_cmd(
            seed: int, worker_cache: Path, omp_threads: int
        ) -> tuple[list[str], Path]:
            s_dir, s_log = seed_dirs[seed]
            # Independent evaluation mounts ONLY eval_bundle as read-only and never adds /job to PYTHONPATH.
            cmd = (
                sandbox(
                    s_dir,
                    gpu=True,
                    python=python_env,
                    pythonpath=EVAL_GPU_PYTHONPATH,
                    ro_binds=(
                        (repo_root, "/src"),
                        (eval_bundle, "/bundle"),
                    ),
                    rw_binds=_sim_rw_binds(worker_cache, data_root),
                    omp_threads=omp_threads,
                )
                + _sim_data_overlay_args(
                    data_root, worker_cache, assets_dir=eval_bundle / "assets"
                )
                + [
                    "--",
                    *_stock_cli_args(
                        "/bundle/task.yaml",
                        seed=seed,
                        device=effective_device,
                        trajectory_dir="/job",
                        renderer=effective_renderer,
                        disable_sensor=disable_sensor,
                    ),
                ]
            )
            return cmd, s_log

        gpu_heavy = effective_renderer != "no-render" or effective_device.startswith(
            "cuda"
        )
        outcomes, eval_wall_s, peak_active = _run_seeds_bounded(
            seed_list,
            build_cmd=_build_eval_cmd,
            cache_dir=cache_dir,
            max_workers=effective_workers,
            timeout_s=per_seed_timeout_s,
            lock_paths=lock_paths,
            admit_gib=admit_gib,
            stop_gib=stop_gib,
            min_gpu_free_mib=min_gpu_free_mib,
            per_worker_ram_gib=per_worker_ram_gib,
            gpu_heavy=gpu_heavy,
            launch_stagger_s=launch_stagger_s,
            stats=stats,
        )
        eval_mode_label = "per-seed"

    per_seed: list[dict[str, Any]] = []
    for seed, (rc, wall) in zip(seed_list, outcomes):
        s_dir, s_log = seed_dirs[seed]
        traj = inspect_trajectory(
            s_dir,
            original_selector=original_frozen_selector,
            log_path=s_log,
        )
        passed = _seed_passed(returncode=rc, seed=seed, traj=traj)
        per_seed.append(
            {
                "seed": seed,
                "returncode": rc,
                "wall_s": round(wall, 3),
                "passed": passed,
                "trajectory": traj,
                "log": str(s_log),
            }
        )

    passed_count = sum(1 for item in per_seed if item["passed"])
    recorded = [
        row["trajectory"]
        for row in per_seed
        if "trajectory_sha256" in row["trajectory"]
    ]
    report = {
        "diversity": {
            "recorded": len(recorded),
            "distinct_initial_states": len(
                {t["initial_state_sha256"] for t in recorded}
            ),
            "distinct_trajectories": len({t["trajectory_sha256"] for t in recorded}),
        },
        "eval_mode": eval_mode_label,
        "boot_wall_s": eval_boot_wall_s,
        "seeds": seed_list,
        "passed_count": passed_count,
        "total_count": len(per_seed),
        "all_passed": len(per_seed) > 0 and passed_count == len(per_seed),
        "eval_wall_s": round(eval_wall_s, 3),
        "max_workers": effective_workers,
        "peak_active_workers": peak_active,
        "minimum_ram_gib": (
            round(stats["minimum_kib"] / 1024**2, 3) if "minimum_kib" in stats else None
        ),
        "results": per_seed,
    }
    (eval_root / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
