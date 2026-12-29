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

"""Resident sandboxed simulation worker with segment-level checkpoint reuse.

Eliminates repeated Python/DexSim/URDF cold-start overhead across inner-loop
``sim_python`` calls by keeping one warm offline GPU ``EmbodiedEnv`` alive
inside a single bubblewrap sandbox and hot-rebinding only the audited
``integration.yaml`` / ``execution_policy.yaml`` snapshots per request.

After each passing segment, the worker also captures an in-memory pair of
``(SceneState, TaskState)`` in a bounded LRU ``SegmentCheckpointCache`` so
late-segment tuning can resume directly from segment ``k`` via
``--resume-from-segment <k|auto>``. Resumed runs are explicitly diagnostic-only
and never count toward stock or dev-gate qualification.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import random
import selectors
import signal
import subprocess
import sys
import time
from typing import Any

from embodichain.utils._yaml import safe_load_yaml

from ._isolate import (
    DEFAULT_ADMIT_GIB,
    DEFAULT_STOP_GIB,
    EVAL_GPU_PYTHONPATH,
    available,
    check,
    gpu_free_mib,
    sandbox,
    serial_lock,
)
from ._workspace import StagedJob

__all__: list[str] = []

DEFAULT_MAX_CHECKPOINTS = 64
DEFAULT_BOOT_TIMEOUT_S = 240.0


@dataclass(frozen=True)
class SegmentCheckpoint:
    """In-memory physical + symbolic checkpoint captured after a passing segment."""

    seed: int
    segment_index: int
    segment_name: str
    scene_state: Any
    task_state: Any
    reset_rigid_poses: dict[str, list[float]]
    exit_rigid_poses: dict[str, list[float]]
    candidate_id: str
    captured_at: float


class SegmentCheckpointCache:
    """Bounded LRU store of post-segment ``(SceneState, TaskState)`` checkpoints."""

    def __init__(self, max_entries: int = DEFAULT_MAX_CHECKPOINTS) -> None:
        """Create a bounded cache of segment boundary states.

        Args:
            max_entries: Maximum number of cached snapshots.
        """
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self.max_entries = int(max_entries)
        self._entries: OrderedDict[tuple[int, int], SegmentCheckpoint] = OrderedDict()
        self.last_failure_by_seed: dict[int, int] = {}

    def put(self, ckpt: SegmentCheckpoint) -> None:
        """Store a checkpoint, evicting the least recently used entry if full.

        Args:
            ckpt: State captured after a successful segment for a specific seed.
        """
        key = (int(ckpt.seed), int(ckpt.segment_index))
        if key in self._entries:
            self._entries.move_to_end(key)
        self._entries[key] = ckpt
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def get(self, seed: int, after_segment_index: int) -> SegmentCheckpoint | None:
        """Look up a checkpoint and mark a hit as recently used.

        Args:
            seed: Episode seed used to capture the state.
            after_segment_index: Index of the completed segment, not the resume target.

        Returns:
            The matching checkpoint, or None if it is not cached.
        """
        key = (int(seed), int(after_segment_index))
        ckpt = self._entries.get(key)
        if ckpt is not None:
            self._entries.move_to_end(key)
        return ckpt

    def record_failure(self, seed: int, failed_segment_index: int | None) -> None:
        """Update the automatic resume target for a seed.

        Args:
            seed: Episode seed for the attempted run.
            failed_segment_index: Failed segment index, or None to clear the target.
        """
        if failed_segment_index is None:
            self.last_failure_by_seed.pop(int(seed), None)
        else:
            self.last_failure_by_seed[int(seed)] = int(failed_segment_index)

    def resolve_resume_target(
        self, seed: int, requested: str | int
    ) -> tuple[int | None, SegmentCheckpoint | None]:
        """Resolve requested segment index (or ``'auto'``) to ``(target_k, prev_ckpt)``.

        Args:
            seed: Episode seed.
            requested: Positive segment index or 'auto' for the last failed segment.

        Returns:
            Target index and preceding checkpoint. Either may be unavailable.
        """
        seed_i = int(seed)
        if isinstance(requested, str) and requested.strip().lower() == "auto":
            target = self.last_failure_by_seed.get(seed_i)
            if target is None or target <= 0:
                return None, None
            return target, self.get(seed_i, target - 1)
        target_i = int(requested)
        if target_i <= 0:
            raise ValueError(
                f"Resume segment index must be >= 1 (or 'auto'), got {requested!r}"
            )
        return target_i, self.get(seed_i, target_i - 1)

    def clear(self) -> None:
        """Discard all checkpoints and per-seed automatic resume targets."""
        self._entries.clear()
        self.last_failure_by_seed.clear()

    def available_segments(self, seed: int) -> list[int]:
        """Return sorted target segment indices ``k`` resumable from cached ``k-1``.

        Args:
            seed: Episode seed.

        Returns:
            Sorted target indices with an available preceding checkpoint.
        """
        return sorted(
            seg_idx + 1 for (s, seg_idx) in self._entries.keys() if s == int(seed)
        )

    def __len__(self) -> int:
        return len(self._entries)


def _seed_all_rngs(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sliced_bridge_segments(bridge: Any, start_index: int) -> Iterator[Any]:
    """Yield ``DemoSegment`` objects from ``bridge`` starting at ``start_index``."""
    from embodichain.lab.gym.envs.demo import DemoSegment
    from embodichain.lab.gym.envs.task_program.bridge import _SegmentLifecycle

    yielded = 0
    for segment in bridge._program.iter_segments():
        if segment.segment_index < start_index:
            continue
        metadata = bridge._segment_metadata(segment)
        lifecycle = _SegmentLifecycle(metadata=metadata)
        bridge._last_segment_lifecycle = lifecycle
        validator = bridge._segment_validator(segment, lifecycle)
        yield DemoSegment(
            actions=bridge._segment_actions(segment, lifecycle),
            name=segment.name,
            instruction=segment.instruction
            or getattr(bridge._program, "instruction", None),
            instruction_source="segment" if segment.instruction else "task_fallback",
            metadata=metadata,
            validator=validator,
            abort_actions=bridge._segment_abort_actions(segment, lifecycle),
            failure_policy="row_independent",
            progress_total_steps=bridge._segment_progress_total_steps(segment),
        )
        bridge._require_consumed_segment_lifecycle(segment, lifecycle)
        yielded += 1
    if yielded == 0:
        raise ValueError(
            f"Resume start_index={start_index} exceeds program segment count."
        )
    bridge._program_completed = True


class _CallLogRedirector:
    """Temporarily redirect OS fd 1 and fd 2 to one per-call log file."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self._saved_fd1: int | None = None
        self._saved_fd2: int | None = None
        self._file_fd: int | None = None

    def __enter__(self) -> _CallLogRedirector:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout.flush()
        sys.stderr.flush()
        self._saved_fd1 = os.dup(1)
        self._saved_fd2 = os.dup(2)
        self._file_fd = os.open(
            str(self.log_path),
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            0o644,
        )
        os.dup2(self._file_fd, 1)
        os.dup2(self._file_fd, 2)
        return self

    def __exit__(self, *_exc: object) -> None:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            if self._saved_fd1 is not None:
                os.dup2(self._saved_fd1, 1)
                os.close(self._saved_fd1)
                self._saved_fd1 = None
            if self._saved_fd2 is not None:
                os.dup2(self._saved_fd2, 2)
                os.close(self._saved_fd2)
                self._saved_fd2 = None
            if self._file_fd is not None:
                os.close(self._file_fd)
                self._file_fd = None


def _rebind_env_task_program(
    env: Any,
    *,
    base_task_program: Mapping[str, Any],
    comp_resolution: Any,
    base_dir: Path,
    candidate_dir: Path,
) -> float:
    """Hot-rebind ``integration.yaml`` and ``execution_policy.yaml`` on a live env."""
    from embodichain.lab.task_program.integrations._configured_composition import (
        _load_configured_task_program_deployment,
    )

    started = time.monotonic()
    tp_sel = deepcopy(dict(base_task_program))
    tp_sel["integration"] = str((candidate_dir / "integration.yaml").resolve())
    ep_cand = str((candidate_dir / "execution_policy.yaml").resolve())
    if isinstance(tp_sel.get("execution_policy"), Mapping):
        ep_rebuilt = dict(tp_sel["execution_policy"])
        ep_rebuilt["component"] = ep_cand
        tp_sel["execution_policy"] = ep_rebuilt
    else:
        tp_sel["execution_policy"] = ep_cand
    deployment = _load_configured_task_program_deployment(
        task_program=tp_sel,
        skill_profile=comp_resolution.embodiment_skill_profile,
        evaluation=comp_resolution.evaluation,
        base_dir=base_dir,
    )
    target = env.unwrapped
    # Release any sampling observers (e.g. native_support contact observers)
    # owned by the prior adapter before registering the new candidate adapter.
    old_adapter = getattr(target, "_task_program_adapter", None)
    if old_adapter is not None:
        close_fn = getattr(old_adapter, "close", None)
        if callable(close_fn):
            close_fn()
        target._task_program_adapter = None
    target._active_task_program_bridge = None
    target._task_program_adapter = (
        deployment.integration.adapter_factory.create_adapter(target)
    )
    target.cfg.task_program = deployment.load_program()
    return time.monotonic() - started


def _worker_main(argv: list[str] | None = None) -> int:
    """In-sandbox persistent worker process speaking line-delimited JSON-RPC."""
    # Isolate the RPC channel BEFORE importing DexSim/PyTorch so C++ writes to
    # fd 1/2 can never corrupt the JSON-RPC stream.
    rpc_fd = os.dup(1)
    os.dup2(2, 1)
    rpc_out = os.fdopen(rpc_fd, "w", buffering=1, encoding="utf-8")

    def emit(payload: Mapping[str, Any]) -> None:
        rpc_out.write(json.dumps(dict(payload), ensure_ascii=False) + "\n")
        rpc_out.flush()

    parser = argparse.ArgumentParser(description="Resident Task Program sim worker")
    parser.add_argument("--selector", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--renderer", default="no-render")
    parser.add_argument("--disable-sensor", action="store_true")
    parser.add_argument("--max-checkpoints", type=int, default=DEFAULT_MAX_CHECKPOINTS)
    args = parser.parse_args(argv)

    boot_started = time.monotonic()
    selector_path = Path(args.selector).resolve()
    env = None
    try:
        import gymnasium as gym
        import torch
        from embodichain.lab.gym.envs.demo import execute_demo_episode
        from embodichain.lab.gym.utils._component_composition import (
            _resolve_gym_components,
        )
        from embodichain.lab.gym.utils.gym_utils import (
            add_env_launcher_args_to_parser,
            build_env_cfg_from_args,
        )
        from embodichain.lab.gym.utils.registration import (
            discover_task_packages,
            execute_init_hooks,
        )
        from embodichain.lab.sim.scene.query import SceneView
        from embodichain.lab.sim.scene.state import capture_state, restore_state
        from ._diagnose import (
            _snapshot_rigid_poses,
            diagnose_live_env,
        )

        discover_task_packages()
        execute_init_hooks()

        raw_selector = safe_load_yaml(selector_path.read_text(encoding="utf-8")) or {}
        comp_resolution = _resolve_gym_components(
            raw_selector, base_dir=selector_path.parent
        )
        base_task_program = deepcopy(comp_resolution.config["task_program"])

        launcher_parser = argparse.ArgumentParser()
        add_env_launcher_args_to_parser(launcher_parser, require_gym_config=True)
        init_traj_dir = "/tmp/resident_init_traj"
        os.makedirs(init_traj_dir, exist_ok=True)
        env_argv = [
            "--gym-config",
            str(selector_path),
            "--seed",
            str(args.seed),
            "--device",
            args.device,
            "--headless",
            "--renderer",
            args.renderer,
            "--filter-dataset-saving",
            "--record-trajectory",
            "--trajectory-save-dir",
            init_traj_dir,
        ]
        if args.disable_sensor:
            env_argv.append("--disable-sensor")
        env_args = launcher_parser.parse_args(env_argv)
        env_cfg, merged, env_kwargs = build_env_cfg_from_args(env_args)
        env = gym.make(merged["id"], cfg=env_cfg, **env_kwargs)
        target = env.unwrapped
        sim = target.sim

        scene_view: Any = None
        checkpoints_supported = False
        try:
            scene_view = SceneView(sim, env_ids=(0,))
            checkpoints_supported = True
        except Exception:
            scene_view = None
            checkpoints_supported = False

        cache = SegmentCheckpointCache(max_entries=args.max_checkpoints)
        boot_wall_s = round(time.monotonic() - boot_started, 3)
        emit(
            {
                "event": "ready",
                "boot_wall_s": boot_wall_s,
                "checkpoints_supported": checkpoints_supported,
                "robot_uid": getattr(target.robot, "uid", None),
            }
        )

        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            req = json.loads(line)
            req_id = req.get("id")
            op = req.get("op")
            if op == "shutdown":
                emit({"id": req_id, "ok": True, "op": "shutdown"})
                break
            if op == "ping":
                emit(
                    {
                        "id": req_id,
                        "ok": True,
                        "op": "ping",
                        "checkpoints": len(cache),
                        "checkpoints_supported": checkpoints_supported,
                    }
                )
                continue

            call_started = time.monotonic()
            log_path = Path(req["log_path"])
            raw_cand_dir = req.get("candidate_dir")
            candidate_dir = Path(raw_cand_dir) if raw_cand_dir else None
            seed = int(req.get("seed", args.seed))
            candidate_id = str(
                req.get("candidate_id")
                or (candidate_dir.parent.name if candidate_dir is not None else op)
            )

            phase = "rebind"
            try:
                with _CallLogRedirector(log_path):
                    rebind_s = (
                        _rebind_env_task_program(
                            env,
                            base_task_program=base_task_program,
                            comp_resolution=comp_resolution,
                            base_dir=selector_path.parent,
                            candidate_dir=candidate_dir,
                        )
                        if candidate_dir is not None
                        else 0.0
                    )
                    phase = "exec"
                    captured_indices: list[int] = []

                    def _capture_ckpt(
                        seg_res: Any,
                        *,
                        program_segment_index: int,
                        reset_rigid: dict[str, list[float]],
                        after_poses: dict[str, list[float]],
                    ) -> None:
                        if not checkpoints_supported or scene_view is None:
                            return
                        if not bool(seg_res.success):
                            return
                        bridge = getattr(target, "_active_task_program_bridge", None)
                        runtime = getattr(bridge, "_runtime", None)
                        task_state = getattr(runtime, "task_state", None)
                        if task_state is None:
                            return
                        try:
                            st = capture_state(scene_view)
                        except Exception:
                            return
                        cache.put(
                            SegmentCheckpoint(
                                seed=seed,
                                segment_index=int(program_segment_index),
                                segment_name=str(seg_res.name),
                                scene_state=st,
                                task_state=task_state,
                                reset_rigid_poses=dict(reset_rigid),
                                exit_rigid_poses=dict(after_poses),
                                candidate_id=candidate_id,
                                captured_at=time.time(),
                            )
                        )
                        captured_indices.append(int(program_segment_index))

                    if op == "sanity_probe":
                        import math

                        out_json = Path(req["out_json_path"])
                        settle_steps = int(req.get("settle_steps", 25))
                        max_z_drop = float(req.get("max_z_drop_m", 0.25))
                        floor_z = float(req.get("floor_z_m", -0.10))
                        _seed_all_rngs(seed)
                        target.cfg.seed = seed
                        env.reset(seed=seed, options={"save_data": False})
                        uids = list(sim.get_rigid_object_uid_list())
                        dyn_objs = []
                        for uid in uids:
                            obj = sim.get_rigid_object(uid)
                            if getattr(obj, "is_non_dynamic", False):
                                continue
                            init_pos = getattr(
                                getattr(obj, "cfg", None), "init_pos", None
                            )
                            z_init = (
                                float(init_pos[2])
                                if init_pos is not None and len(init_pos) >= 3
                                else None
                            )
                            p_reset = (
                                obj.get_local_pose()[0, :3].detach().cpu().tolist()
                            )
                            dyn_objs.append((uid, obj, z_init, p_reset))
                        substeps = max(
                            1, int(getattr(target.cfg, "sim_steps_per_control", 4))
                        )
                        for _ in range(settle_steps):
                            sim.update(step=substeps)
                        objects: list[dict[str, Any]] = []
                        anomalies: list[str] = []
                        for uid, obj, z_init, p_reset in dyn_objs:
                            p_set = obj.get_local_pose()[0, :3].detach().cpu().tolist()
                            finite = all(math.isfinite(float(v)) for v in p_set)
                            z_reset = float(p_reset[2])
                            z_settled = float(p_set[2])
                            dz_init = (
                                (z_settled - z_init) if z_init is not None else None
                            )
                            dz_reset = z_settled - z_reset
                            objects.append(
                                {
                                    "uid": uid,
                                    "z_init": (
                                        round(z_init, 4) if z_init is not None else None
                                    ),
                                    "z_reset": round(z_reset, 4),
                                    "z_settled": round(z_settled, 4),
                                    "dz_from_init": (
                                        round(dz_init, 4)
                                        if dz_init is not None
                                        else None
                                    ),
                                    "dz_from_reset": round(dz_reset, 4),
                                    "finite": finite,
                                }
                            )
                            if not finite:
                                anomalies.append(
                                    f"{uid}: non-finite settled pose {p_set}"
                                )
                            else:
                                if dz_init is not None and dz_init < -max_z_drop:
                                    anomalies.append(
                                        f"{uid}: dropped {abs(dz_init):.3f}m below init_pos.z "
                                        f"({z_init:.3f}m -> {z_settled:.3f}m, limit {max_z_drop:.3f}m)"
                                    )
                                if z_settled < floor_z:
                                    anomalies.append(
                                        f"{uid}: fell below floor threshold "
                                        f"({z_settled:.3f}m < {floor_z:.3f}m)"
                                    )
                        env.reset(options={"save_data": False})
                        passed_sanity = len(anomalies) == 0
                        payload_out = {
                            "passed": passed_sanity,
                            "objects": objects,
                            "anomalies": anomalies,
                            "error": None,
                        }
                        out_json.parent.mkdir(parents=True, exist_ok=True)
                        out_json.write_text(
                            json.dumps(payload_out, indent=2, ensure_ascii=False)
                            + "\n",
                            encoding="utf-8",
                        )
                        resp = {
                            "id": req_id,
                            "ok": True,
                            "op": "sanity_probe",
                            "returncode": 0 if passed_sanity else 1,
                            "passed": passed_sanity,
                            "anomalies": anomalies,
                            "wall_s": round(time.monotonic() - call_started, 3),
                        }

                    elif op == "stock_run":
                        traj_dir = str(req["trajectory_dir"])
                        os.makedirs(traj_dir, exist_ok=True)
                        _seed_all_rngs(seed)
                        target.cfg.seed = seed
                        env.reset(seed=seed, options={"save_data": False})
                        reset_rigid = _snapshot_rigid_poses(sim)
                        first_failed_idx: list[int] = []

                        def _on_stock_seg(seg_res: Any) -> None:
                            prog_idx = (seg_res.metadata or {}).get(
                                "program_segment_index"
                            )
                            seg_idx = (
                                int(prog_idx)
                                if isinstance(prog_idx, int)
                                else int(seg_res.segment_id)
                            )
                            if seg_res.success:
                                _capture_ckpt(
                                    seg_res,
                                    program_segment_index=seg_idx,
                                    reset_rigid=reset_rigid,
                                    after_poses=_snapshot_rigid_poses(sim),
                                )
                            elif not first_failed_idx:
                                first_failed_idx.append(seg_idx)

                        ep_res = execute_demo_episode(
                            env, on_segment_completed=_on_stock_seg
                        )
                        successful = bool(ep_res.completed and ep_res.all_success)
                        cache.record_failure(
                            seed, first_failed_idx[0] if first_failed_idx else None
                        )
                        if successful:
                            target.cfg.trajectory_save_dir = traj_dir
                            env.reset(options={"save_data": True})
                        else:
                            failed_final_acc: dict[str, Any] | None = None
                            final_rules = getattr(target, "_final_acceptance_rules", ())
                            if final_rules and not first_failed_idx:
                                try:
                                    from embodichain.lab.gym.envs.task_program._final_acceptance import (
                                        _rule_report,
                                    )

                                    acc_m, comp_m, meas = (
                                        target._evaluate_final_task_acceptance()
                                    )
                                    bad_conds: dict[str, Any] = {}
                                    if meas is not None:
                                        raw_c = getattr(meas, "conditions", None)
                                        if isinstance(raw_c, Mapping):
                                            for cn, cr in raw_c.items():
                                                st = getattr(cr, "status", None)
                                                if st != "satisfied":
                                                    bad_conds[str(cn)] = {
                                                        "status": st,
                                                        "reason": getattr(
                                                            cr, "reason", None
                                                        ),
                                                    }
                                        elif isinstance(raw_c, Sequence):
                                            for idx_r, cr in enumerate(raw_c):
                                                ref = (
                                                    str(final_rules[idx_r][0])
                                                    if idx_r < len(final_rules)
                                                    else f"rule_{idx_r}"
                                                )
                                                try:
                                                    rep_r = _rule_report(cr)
                                                    st = rep_r.get("status")
                                                    if isinstance(st, (list, tuple)):
                                                        st = st[0] if st else None
                                                    if st != "satisfied":
                                                        bad_conds[ref] = rep_r
                                                except Exception:
                                                    pass
                                    failed_final_acc = {
                                        "accepted": bool(acc_m[0].item()),
                                        "program_completed": bool(comp_m[0].item()),
                                        "failed_conditions": bad_conds,
                                    }
                                except Exception:
                                    pass
                            env.reset(options={"save_data": False})
                            if failed_final_acc is not None:
                                print(
                                    "Failed final acceptance: "
                                    + json.dumps(
                                        failed_final_acc,
                                        sort_keys=True,
                                        separators=(",", ":"),
                                    ),
                                    flush=True,
                                )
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
                        rc = 0 if successful else 1
                        resp: dict[str, Any] = {
                            "id": req_id,
                            "ok": True,
                            "op": "stock_run",
                            "returncode": rc,
                            "wall_s": round(time.monotonic() - call_started, 3),
                            "rebind_wall_s": round(rebind_s, 3),
                            "checkpoints_captured": captured_indices,
                            "checkpoints_supported": checkpoints_supported,
                            "resumable_segments": cache.available_segments(seed),
                        }

                    elif op == "diagnose":
                        out_json = Path(req["out_json_path"])
                        _seed_all_rngs(seed)
                        target.cfg.seed = seed
                        report = diagnose_live_env(
                            env,
                            seed=seed,
                            selector_path=selector_path,
                            renderer=args.renderer,
                            renderer_reason=str(req.get("renderer_reason") or ""),
                            on_segment_state=_capture_ckpt,
                        )
                        env.reset(options={"save_data": False})
                        ff = report.get("first_failure") or {}
                        cache.record_failure(
                            seed,
                            (
                                ff.get("segment_index")
                                if isinstance(ff.get("segment_index"), int)
                                else None
                            ),
                        )
                        report["resident_rebind_wall_s"] = round(rebind_s, 3)
                        report["resumable_segments"] = cache.available_segments(seed)
                        out_json.parent.mkdir(parents=True, exist_ok=True)
                        out_json.write_text(
                            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8",
                        )
                        resp = {
                            "id": req_id,
                            "ok": True,
                            "op": "diagnose",
                            "returncode": 0 if report.get("success") else 2,
                            "wall_s": round(time.monotonic() - call_started, 3),
                            "rebind_wall_s": round(rebind_s, 3),
                            "out_json_path": str(out_json),
                            "checkpoints_captured": captured_indices,
                            "checkpoints_supported": checkpoints_supported,
                            "resumable_segments": cache.available_segments(seed),
                        }

                    elif op == "resume_segment":
                        out_json = Path(req["out_json_path"])
                        requested_seg = req.get("segment", "auto")
                        if not checkpoints_supported or scene_view is None:
                            raise ValueError(
                                "Segment checkpoint resume is unavailable for this scene "
                                "(SceneView snapshot not supported by scene entities)."
                            )
                        target_k, ckpt = cache.resolve_resume_target(
                            seed, requested_seg
                        )
                        if target_k is None or ckpt is None:
                            if str(requested_seg).strip().lower() == "auto":
                                # Fall back cleanly to full segment-0 diagnosis so checkpoints get populated.
                                _seed_all_rngs(seed)
                                report = diagnose_live_env(
                                    env,
                                    seed=seed,
                                    selector_path=selector_path,
                                    renderer=args.renderer,
                                    renderer_reason=str(
                                        req.get("renderer_reason") or ""
                                    ),
                                    on_segment_state=_capture_ckpt,
                                )
                                env.reset(options={"save_data": False})
                                ff = report.get("first_failure") or {}
                                cache.record_failure(
                                    seed,
                                    (
                                        ff.get("segment_index")
                                        if isinstance(ff.get("segment_index"), int)
                                        else None
                                    ),
                                )
                                report["resumed_from_segment"] = 0
                                report["resume_fallback_reason"] = (
                                    "no_prior_failing_segment_or_prefix_checkpoint"
                                )
                                report["is_full_stock_qualification"] = False
                                report["resident_rebind_wall_s"] = round(rebind_s, 3)
                                report["resumable_segments"] = cache.available_segments(
                                    seed
                                )
                            else:
                                avail = cache.available_segments(seed)
                                raise ValueError(
                                    f"No cached checkpoint before segment {requested_seg} "
                                    f"for seed={seed} (resumable segments: {avail}). "
                                    "Run sim_python(args=[]) or ['--diagnose'] first."
                                )
                        else:
                            _seed_all_rngs(seed)
                            env.reset(seed=seed, options={"save_data": False})
                            restore_state(scene_view, ckpt.scene_state)
                            compiled = target.compile_task_program(
                                target.cfg.task_program
                            )
                            bridge = target.create_task_program_bridge(compiled)
                            bridge._runtime.adopt_verified_task_state(ckpt.task_state)
                            target._active_task_program_bridge = bridge
                            if getattr(target, "_final_acceptance_rules", ()):
                                target._final_bridge_episodes = (
                                    target.episode_context.episode_ids
                                )

                            report = diagnose_live_env(
                                env,
                                seed=seed,
                                selector_path=selector_path,
                                renderer=args.renderer,
                                renderer_reason=str(req.get("renderer_reason") or ""),
                                skip_reset=True,
                                custom_segments=_sliced_bridge_segments(
                                    bridge, target_k
                                ),
                                start_segment_index=target_k,
                                initial_reset_rigid=ckpt.reset_rigid_poses,
                                initial_seg_poses=ckpt.exit_rigid_poses,
                                on_segment_state=_capture_ckpt,
                            )
                            env.reset(options={"save_data": False})
                            ff = report.get("first_failure") or {}
                            if isinstance(ff.get("segment_index"), int):
                                cache.record_failure(seed, int(ff["segment_index"]))
                            elif report.get("success"):
                                cache.record_failure(seed, None)
                            report["resumed_from_segment"] = target_k
                            report["checkpoint_after_segment"] = ckpt.segment_index
                            report["checkpoint_segment_name"] = ckpt.segment_name
                            report["checkpoint_candidate"] = ckpt.candidate_id
                            report["is_full_stock_qualification"] = False
                            report["resident_rebind_wall_s"] = round(rebind_s, 3)
                            report["resumable_segments"] = cache.available_segments(
                                seed
                            )

                        out_json.parent.mkdir(parents=True, exist_ok=True)
                        out_json.write_text(
                            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8",
                        )
                        resp = {
                            "id": req_id,
                            "ok": True,
                            "op": "resume_segment",
                            "returncode": 0 if report.get("success") else 2,
                            "wall_s": round(time.monotonic() - call_started, 3),
                            "rebind_wall_s": round(rebind_s, 3),
                            "resumed_from_segment": report.get("resumed_from_segment"),
                            "checkpoint_candidate": report.get("checkpoint_candidate"),
                            "out_json_path": str(out_json),
                            "checkpoints_captured": captured_indices,
                            "checkpoints_supported": checkpoints_supported,
                            "resumable_segments": cache.available_segments(seed),
                        }
                    else:
                        raise ValueError(f"Unknown resident worker op: {op!r}")

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                emit(resp)
            except Exception as err:
                try:
                    with log_path.open("a", encoding="utf-8") as fp:
                        fp.write(
                            f"\nResident {op} error ({phase}, {type(err).__name__}): {err}\n"
                        )
                except Exception:
                    pass
                if phase != "rebind":
                    try:
                        env.reset(options={"save_data": False})
                    except Exception:
                        pass
                emit(
                    {
                        "id": req_id,
                        "ok": False,
                        "op": op,
                        "phase": phase,
                        "error_type": type(err).__name__,
                        "error": str(err)[:600],
                        "wall_s": round(time.monotonic() - call_started, 3),
                    }
                )
        return 0
    except Exception as boot_err:
        emit(
            {
                "event": "boot_error",
                "error_type": type(boot_err).__name__,
                "error": str(boot_err)[:800],
                "boot_wall_s": round(time.monotonic() - boot_started, 3),
            }
        )
        return 1
    finally:
        rpc_out.flush()
        if env is not None:
            try:
                target = getattr(env, "unwrapped", env)
                try:
                    target.close(exit_process=False)
                except TypeError:
                    env.close()
            except Exception:
                pass


class ResidentSimWorker:
    """Host-side lifecycle manager for one persistent sandboxed GPU sim worker."""

    def __init__(
        self,
        job: StagedJob,
        *,
        repo_root: Path,
        data_root: Path,
        cache_dir: Path,
        python_prefix: Path,
        dev_seed: int,
        device: str,
        renderer: str,
        disable_sensor: bool = True,
        lock_paths: Sequence[Path] = (),
        admit_gib: float = DEFAULT_ADMIT_GIB,
        stop_gib: float = DEFAULT_STOP_GIB,
        min_gpu_free_mib: int = 2048,
        boot_timeout_s: float = DEFAULT_BOOT_TIMEOUT_S,
        max_checkpoints: int = DEFAULT_MAX_CHECKPOINTS,
        stats: dict[str, Any] | None = None,
        deadline: float | None = None,
        cmd_builder: Callable[[], list[str]] | None = None,
    ) -> None:
        """Configure a persistent worker without starting it.

        Args:
            job: Staged deployment and workspace paths.
            repo_root: SDK checkout to expose read-only inside the sandbox.
            data_root: Local simulation asset root.
            cache_dir: Writable sandbox cache root.
            python_prefix: Python environment prefix mounted for the simulator.
            dev_seed: Primary seed available during development.
            device: Simulation device, such as cpu or cuda:0.
            renderer: Rendering mode for the simulated scene.
            disable_sensor: Whether to disable simulation sensors.
            lock_paths: Host resource locks, acquired in stable path order.
            admit_gib: Minimum available host RAM for admission, in GiB.
            stop_gib: Available host RAM floor during execution, in GiB.
            min_gpu_free_mib: Required free device memory in MiB.
            boot_timeout_s: Worker startup timeout in seconds.
            max_checkpoints: Maximum number of retained segment snapshots.
            stats: Mutable execution counters and resource telemetry.
            deadline: Absolute monotonic deadline in seconds, if set.
            cmd_builder: Optional factory replacing the default sandbox command.
        """
        self.job = job
        self.repo_root = repo_root.resolve()
        self.data_root = data_root.resolve()
        self.cache_dir = cache_dir.resolve()
        self.python_prefix = python_prefix.resolve()
        self.dev_seed = int(dev_seed)
        self.device = device
        self.renderer = renderer
        self.disable_sensor = disable_sensor
        self.lock_paths = tuple(lock_paths)
        self.admit_gib = admit_gib
        self.stop_gib = stop_gib
        self.min_gpu_free_mib = min_gpu_free_mib
        self.boot_timeout_s = boot_timeout_s
        self.max_checkpoints = max_checkpoints
        self.stats = stats if stats is not None else {}
        self.deadline = deadline
        self._cmd_builder = cmd_builder
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_fp: Any = None
        self._req_seq = 0
        self._read_buf = bytearray()
        self.ready_info: dict[str, Any] = {}

    @property
    def is_alive(self) -> bool:
        """Check the worker process without waiting for it to exit.

        Returns:
            True if the worker has started and has not exited.
        """
        return self._proc is not None and self._proc.poll() is None

    def _build_worker_cmd(self) -> list[str]:
        if self._cmd_builder is not None:
            return self._cmd_builder()
        from ._evaluator import _LABEL_DIR, _sim_data_overlay_args, _sim_rw_binds
        from ._workspace import HARNESS_REPO_RELPATH

        runs_dir = self.job.output_dir / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        labels = self.cache_dir / _LABEL_DIR
        labels.mkdir(parents=True, exist_ok=True)
        # Keep blind-masked target task dirs hidden while keeping our own worker module importable.
        effective_masked = tuple(
            p
            for p in self.job.masked_paths
            if not p.rstrip("/").endswith(HARNESS_REPO_RELPATH)
        )
        baseline_editable = self.job.host_meta_dir / "baseline"
        boot_editable = (
            baseline_editable
            if baseline_editable.is_dir()
            else (self.job.work_dir / "editable")
        )

        cmd = sandbox(
            self.job.work_dir,
            gpu=True,
            python=self.python_prefix,
            pythonpath=EVAL_GPU_PYTHONPATH,
            ro_binds=((self.repo_root, "/src"),),
            rw_binds=_sim_rw_binds(
                self.cache_dir,
                self.data_root,
                extra=((runs_dir, "/runs"),),
            ),
            masked_paths=effective_masked,
        )
        cmd += _sim_data_overlay_args(
            self.data_root,
            self.cache_dir,
            assets_dir=self.job.work_dir / "assets",
        )
        for base in ("/cache", "/tmp/.cache"):
            cmd += ["--ro-bind", str(labels), f"{base}/{_LABEL_DIR}"]
        for name in ("task.yaml", "frozen", ".agents"):
            cmd += ["--ro-bind", str(self.job.work_dir / name), f"/job/{name}"]
        if (self.job.work_dir / "assets").is_dir():
            cmd += ["--ro-bind", str(self.job.work_dir / "assets"), "/job/assets"]
        cmd += ["--ro-bind", str(boot_editable), "/job/editable"]
        worker_argv = [
            "/opt/py/bin/python",
            "-B",
            "-m",
            "embodichain.gen_sim.task_program_agent._resident",
            "--selector",
            "/job/task.yaml",
            "--seed",
            str(self.dev_seed),
            "--device",
            self.device,
            "--renderer",
            self.renderer,
            "--max-checkpoints",
            str(self.max_checkpoints),
        ]
        if self.disable_sensor:
            worker_argv.append("--disable-sensor")
        cmd += ["--", *worker_argv]
        return cmd

    def _read_reply(self, timeout_s: float) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        started = time.monotonic()
        eff_timeout = timeout_s
        if self.deadline is not None:
            eff_timeout = min(eff_timeout, self.deadline - started)
            if eff_timeout <= 0:
                raise TimeoutError("Agent wall budget exhausted")

        fd = self._proc.stdout.fileno()
        with selectors.DefaultSelector() as sel:
            sel.register(fd, selectors.EVENT_READ)
            while True:
                if b"\n" in self._read_buf:
                    line, rest = bytes(self._read_buf).split(b"\n", 1)
                    self._read_buf = bytearray(rest)
                    return json.loads(line.decode("utf-8"))
                check(started, eff_timeout, self.stats, stop_gib=self.stop_gib)
                if not sel.select(0.1):
                    if self._proc.poll() is not None:
                        raise RuntimeError(
                            f"Resident worker exited unexpectedly (rc={self._proc.returncode})"
                        )
                    continue
                chunk = os.read(fd, 65536)
                if not chunk:
                    raise RuntimeError(
                        f"Resident worker closed RPC stream (rc={self._proc.poll()})"
                    )
                self._read_buf.extend(chunk)

    def ensure_started(self) -> dict[str, Any]:
        """Start the persistent sandboxed worker if not already running.

        Returns:
            Readiness information for the active worker.
        """
        if self.is_alive:
            return self.ready_info

        self.close()
        if available() <= int(self.admit_gib * 1024**2):
            raise MemoryError(
                f"Available RAM below {self.admit_gib:g} GiB resident admission floor"
            )
        free_vram = gpu_free_mib()
        if free_vram is not None and free_vram < self.min_gpu_free_mib:
            raise MemoryError(
                f"GPU free VRAM {free_vram} MiB < {self.min_gpu_free_mib} MiB admission floor"
            )

        worker_log = self.job.output_dir / "runs" / "resident_worker.log"
        worker_log.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_fp = worker_log.open("ab")
        cmd = self._build_worker_cmd()
        started = time.monotonic()
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_fp,
                start_new_session=True,
                text=False,
            )
            ready = self._read_reply(self.boot_timeout_s)
            if ready.get("event") != "ready":
                raise RuntimeError(
                    f"Resident worker failed to boot: {ready.get('error') or ready}"
                )
            self.ready_info = ready
            boot_s = round(time.monotonic() - started, 3)
            self.stats["resident_boot_wall_s"] = round(
                self.stats.get("resident_boot_wall_s", 0.0) + boot_s, 3
            )
            self.stats["resident_boots"] = self.stats.get("resident_boots", 0) + 1
            return ready
        except BaseException:
            self.close()
            raise

    def request(
        self, payload: Mapping[str, Any], *, timeout_s: float = 360.0
    ) -> dict[str, Any]:
        """Send one serialized RPC request to the resident worker.

        Args:
            payload: Request fields for the worker.
            timeout_s: Time limit in seconds.

        Returns:
            Decoded response corresponding to this request.
        """
        lock_timeout = (
            3600.0
            if self.deadline is None
            else max(0.0, self.deadline - time.monotonic())
        )
        with serial_lock(self.lock_paths, timeout_seconds=lock_timeout):
            self.ensure_started()
            assert self._proc is not None and self._proc.stdin is not None
            self._req_seq += 1
            req = {"id": self._req_seq, **dict(payload)}
            raw = (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")
            try:
                self._proc.stdin.write(raw)
                self._proc.stdin.flush()
                reply = self._read_reply(timeout_s)
            except BaseException:
                self.close()
                raise
            if reply.get("id") != self._req_seq:
                self.close()
                raise RuntimeError(
                    f"Resident worker RPC sequence mismatch: expected {self._req_seq}, got {reply.get('id')}"
                )
            self.stats["resident_calls"] = self.stats.get("resident_calls", 0) + 1
            return reply

    def close(self) -> None:
        """Gracefully shut down the resident worker and reap its process group."""
        self._read_buf.clear()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None and proc.stdin is not None:
                    try:
                        proc.stdin.write(b'{"id":0,"op":"shutdown"}\n')
                        proc.stdin.flush()
                        proc.wait(timeout=5.0)
                    except Exception:
                        pass
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=3.0)
                    except Exception:
                        pass
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
            finally:
                for stream in (proc.stdin, proc.stdout):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
        if self._stderr_fp is not None:
            try:
                self._stderr_fp.close()
            except Exception:
                pass
            self._stderr_fp = None

    def __enter__(self) -> ResidentSimWorker:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


if __name__ == "__main__":
    raise SystemExit(_worker_main(sys.argv[1:]))
