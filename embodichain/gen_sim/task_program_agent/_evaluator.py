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

from collections.abc import Sequence
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import yaml

from ._isolate import (
    DEFAULT_ADMIT_GIB,
    DEFAULT_STOP_GIB,
    EVAL_GPU_PYTHONPATH,
    check,
    child,
    gpu_free_mib,
    sandbox,
    serial_lock,
)
from ._workspace import StagedJob, review_candidate

__all__: list[str] = []

DEFAULT_LOCK_PATH = Path("/tmp/embodichain_task_program_sim.lock")
_LABEL_DIR = Path("embodichain/grasp_annotator_cache/validated")


def _default_device(physics: str) -> str:
    return "cuda:0" if physics == "newton" else "cpu"


def seed_validated_grasp_cache(seed_dir: Path | None, cache_dir: Path) -> int:
    """Copy precomputed validated grasp ``*.pt`` files into an isolated sandbox cache."""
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
    """Return writable sandbox binds while keeping ``/data`` assets read-only."""
    cache_dir = cache_dir.resolve()
    data_root = data_root.resolve()
    binds: list[tuple[Path, str]] = [
        (cache_dir, "/cache"),
        (cache_dir, "/tmp/.cache"),
        *extra,
    ]
    if (data_root / "download" / ".locks").is_dir():
        locks_dir = cache_dir / "data_locks"
        locks_dir.mkdir(parents=True, exist_ok=True)
        binds.append((locks_dir, "/data/download/.locks"))
    if (data_root / "assembled").is_dir():
        assembled_dir = cache_dir / "data_assembled"
        assembled_dir.mkdir(parents=True, exist_ok=True)
        binds.append((assembled_dir, "/data/assembled"))
    return tuple(binds)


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
    if env is not None:
        env.close()
    Path(out_path).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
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
        ro_binds=(
            (repo_root, "/src"),
            (data_root, "/data"),
        ),
        rw_binds=_sim_rw_binds(
            cache_dir,
            data_root,
            extra=((probe_dir, "/sanity_out"),),
        ),
        masked_paths=job.masked_paths,
    )
    for name in ("task.yaml", "frozen", "editable"):
        cmd += ["--ro-bind", str(job.work_dir / name), f"/job/{name}"]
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


def _extract_failed_trace_summary(log_path: Path | None) -> dict[str, Any] | None:
    """Parse structured failure metadata from ``Failed demo trace:`` lines in a CLI log."""
    if log_path is None or not log_path.is_file():
        return None
    marker = "Failed demo trace:"
    raw_trace: str | None = None
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if marker in line:
            raw_trace = line.split(marker, 1)[1].strip()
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
        segments.append(
            {
                "name": seg.get("name"),
                "success": bool(seg.get("success", False)),
                "outcome_kind": seg.get("outcome_kind"),
                "failure_reason": seg.get("failure_reason"),
                "start_step": seg.get("start_step"),
                "end_step": seg.get("end_step"),
                "runtime_failures": rt_failures,
                "plan_failures": plan_failures,
            }
        )

    return {
        "has_trajectory": False,
        "completed": bool(trace.get("completed", False)),
        "success": False,
        "terminal_reason": trace.get("terminal_reason") or trace.get("failure_reason"),
        "segments_total": len(segments),
        "segments_passed": sum(1 for seg in segments if seg["success"]),
        "segments": segments,
    }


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
    """Read a stock CLI ``traj_env*.pt`` receipt and optionally replay frozen evaluation rules."""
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
    payload = yaml.safe_load(original_selector.read_bytes())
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
        stats: dict[str, Any] | None = None,
        deadline: float | None = None,
    ) -> None:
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
        self.stats = stats if stats is not None else {}
        self.deadline = deadline
        self._counter = 0

    def _original_frozen_selector(self) -> Path:
        if self.job.selector_source.is_file():
            return self.job.selector_source
        return self.job.work_dir / "task.yaml"

    def _parse_call_mode(self, args: list[str]) -> tuple[str, int | None]:
        if len(args) == 0:
            return "stock_single", self.dev_seed
        if args == ["--verify-dev-seeds"]:
            return "dev_gate", None
        if args[0] == "--verify-dev-seeds":
            raise ValueError(
                "Invalid --verify-dev-seeds usage; pass args=['--verify-dev-seeds'] with no extra arguments"
            )
        if args[0] == "--stock-seed":
            if len(args) != 2:
                raise ValueError(
                    "Invalid --stock-seed usage; pass args=['--stock-seed', '<allowed_dev_seed>']"
                )
            try:
                seed = int(args[1])
            except ValueError as err:
                raise ValueError(
                    f"Invalid --stock-seed value {args[1]!r}: expected integer"
                ) from err
            if seed not in self.dev_gate_seeds:
                raise ValueError(
                    f"Seed {seed} is not in allowed development seeds {list(self.dev_gate_seeds)}"
                )
            return "stock_single", seed
        if any(arg.startswith(("/private", "/home")) for arg in args):
            raise ValueError("Probe arguments may not reference host-private paths")
        return "probe", None

    def _exec_sandboxed(
        self,
        *,
        snapshot: Path,
        log_path: Path,
        inner_cmd: list[str],
        extra_rw_binds: Sequence[tuple[Path, str]] = (),
    ) -> tuple[int, float]:
        labels = self.cache_dir / _LABEL_DIR
        labels.mkdir(parents=True, exist_ok=True)
        cmd = sandbox(
            self.job.work_dir,
            gpu=True,
            python=self.python_prefix,
            ro_binds=(
                (self.repo_root, "/src"),
                (self.data_root, "/data"),
                (self.job.output_dir / "runs", "/runs"),
            ),
            rw_binds=_sim_rw_binds(
                self.cache_dir,
                self.data_root,
                extra=extra_rw_binds,
            ),
            masked_paths=self.job.masked_paths,
        )
        for base in ("/cache", "/tmp/.cache"):
            cmd += ["--ro-bind", str(labels), f"{base}/{_LABEL_DIR}"]
        for name in ("task.yaml", "frozen", ".agents"):
            cmd += ["--ro-bind", str(self.job.work_dir / name), f"/job/{name}"]
        cmd += ["--ro-bind", str(snapshot), "/job/editable", "--", *inner_cmd]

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

    def __call__(self, args: list[str]) -> str:
        mode, target_seed = self._parse_call_mode(args)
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

        log_path = run_dir / "sim.log"
        is_stock_run = mode == "stock_single"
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

        label = f"stock_cli seed={target_seed}" if is_stock_run else "probe"
        header = (
            f"sim_python {call_name} ({label}) "
            f"exit={rc} wall={wall:.2f}s log=/runs/{call_name}/sim.log"
        )
        sections = [header]
        if is_stock_run:
            assert target_seed is not None
            try:
                summary, passed = self._summarize_stock(
                    run_dir=run_dir, log_path=log_path, rc=rc, seed=target_seed
                )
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
                sections.append(
                    "trajectory_summary: "
                    + json.dumps(
                        {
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
                                "segments",
                            )
                        },
                        ensure_ascii=False,
                    )
                )
                if target_seed == self.dev_seed and passed and self.dev_verify_seeds:
                    sections.append(
                        "dev_gate_hint: primary seed passed; run "
                        "sim_python(args=['--verify-dev-seeds']) to verify all "
                        f"development seeds {list(self.dev_gate_seeds)} before concluding."
                    )
            except Exception as err:
                sections.append(f"trajectory_parse_error: {type(err).__name__}: {err}")

        raw_tail = log_path.read_bytes()[-3200:].decode(errors="replace")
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
        """Run unmodified stock CLI across all declared dev seeds on one candidate snapshot."""
        per_seed: list[dict[str, Any]] = []
        total_wall = 0.0
        first_fail_log: Path | None = None
        last_log: Path | None = None

        for idx, seed in enumerate(self.dev_gate_seeds):
            seed_dir = run_dir / f"seed-{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            log_path = seed_dir / "sim.log"
            last_log = log_path
            inner_cmd = _stock_cli_args(
                "/job/task.yaml",
                seed=seed,
                device=self.device,
                trajectory_dir=f"/runs/{call_name}/seed-{seed}",
                renderer=self.renderer,
                disable_sensor=self.disable_sensor,
            )
            rc, wall = self._exec_sandboxed(
                snapshot=snapshot,
                log_path=log_path,
                inner_cmd=inner_cmd,
                extra_rw_binds=((seed_dir, f"/runs/{call_name}/seed-{seed}"),),
            )
            total_wall += wall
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
            if idx == 0:
                self._record_best_primary(
                    call_name=call_name,
                    passed=passed,
                    summary=summary,
                    submitted_hashes=submitted_hashes,
                )
            if not passed and first_fail_log is None:
                first_fail_log = log_path
            per_seed.append(
                {
                    "seed": seed,
                    "returncode": rc,
                    "wall_s": round(wall, 3),
                    "passed": passed,
                    "segments_passed": summary.get("segments_passed", 0),
                    "segments_total": summary.get("segments_total", 0),
                    "terminal_reason": summary.get("terminal_reason"),
                    "evaluation_replayed_passed": summary.get(
                        "evaluation_replayed_passed"
                    ),
                    "initial_state_sha256": summary.get("initial_state_sha256"),
                    "trajectory_sha256": summary.get("trajectory_sha256"),
                    "log": f"/runs/{call_name}/seed-{seed}/sim.log",
                }
            )
            # Short-circuit if primary dev_seed itself failed so budget isn't wasted.
            if idx == 0 and not passed:
                break

        passed_count = sum(1 for row in per_seed if row["passed"])
        all_passed = len(per_seed) == len(self.dev_gate_seeds) and passed_count == len(
            self.dev_gate_seeds
        )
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

        gate_receipt = {
            "all_passed": all_passed,
            "passed_count": passed_count,
            "total_seeds": len(self.dev_gate_seeds),
            "seeds_run": [r["seed"] for r in per_seed],
            "diversity": diversity,
            "results": per_seed,
        }
        (run_dir / "dev_gate.json").write_text(
            json.dumps(gate_receipt, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        header = (
            f"sim_python {call_name} (dev_gate {passed_count}/{len(self.dev_gate_seeds)}) "
            f"all_passed={all_passed} wall={total_wall:.2f}s "
            f"receipt=/runs/{call_name}/dev_gate.json"
        )
        sections = [
            header,
            "dev_gate_summary: " + json.dumps(gate_receipt, ensure_ascii=False),
        ]
        tail_source = first_fail_log or last_log
        if tail_source is not None and tail_source.is_file():
            raw_tail = tail_source.read_bytes()[-3200:].decode(errors="replace")
            sections.append(
                f"--- log tail ({tail_source.parent.name}) ---\n" + raw_tail
            )
        return "\n".join(sections)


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
) -> dict[str, Any]:
    """Verify the reconstructed clean ``eval_bundle`` across fresh independent CLI runs."""
    output_dir = output_dir.resolve()
    repo_root = repo_root.resolve()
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
    per_seed: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}

    for seed in seeds:
        seed_dir = eval_root / f"seed-{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        log_path = seed_dir / "stock.log"
        # Independent evaluation mounts ONLY eval_bundle as read-only and never adds /job to PYTHONPATH.
        cmd = sandbox(
            seed_dir,
            gpu=True,
            python=python_env,
            pythonpath=EVAL_GPU_PYTHONPATH,
            ro_binds=(
                (repo_root, "/src"),
                (data_root.resolve(), "/data"),
                (eval_bundle, "/bundle"),
            ),
            rw_binds=_sim_rw_binds(cache_dir, data_root),
        ) + [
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

        with serial_lock(lock_paths):
            free_vram = gpu_free_mib()
            if free_vram is not None and free_vram < min_gpu_free_mib:
                raise MemoryError(
                    f"GPU free VRAM {free_vram} MiB < {min_gpu_free_mib} MiB admission floor"
                )
            started = time.monotonic()
            with child(cmd, log_path, admit_gib=admit_gib) as proc:
                while proc.poll() is None:
                    check(started, per_seed_timeout_s, stats, stop_gib=stop_gib)
                    time.sleep(0.1)
                rc = proc.returncode
            wall = time.monotonic() - started

        traj = inspect_trajectory(
            seed_dir,
            original_selector=original_frozen_selector,
            log_path=log_path,
        )
        passed = _seed_passed(returncode=rc, seed=seed, traj=traj)
        per_seed.append(
            {
                "seed": seed,
                "returncode": rc,
                "wall_s": round(wall, 3),
                "passed": passed,
                "trajectory": traj,
                "log": str(log_path),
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
        "seeds": list(seeds),
        "passed_count": passed_count,
        "total_count": len(per_seed),
        "all_passed": len(per_seed) > 0 and passed_count == len(per_seed),
        "minimum_ram_gib": (
            round(stats["minimum_kib"] / 1024**2, 3) if "minimum_kib" in stats else None
        ),
        "results": per_seed,
    }
    (eval_root / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
