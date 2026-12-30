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

"""Unified Offline Planning and Online Reactive execution engine."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import time

import torch

from .config import (
    MethodSpec,
    SuiteSpec,
    method_execution_protocol_sha256,
    method_execution_protocol_signature,
)
from .contracts import (
    BenchmarkReport,
    CaseOutcome,
    ExecutionMode,
    MethodSummary,
    MotionCase,
    OnlineRolloutTrace,
    OnlineTarget,
)
from .dataset import ensure_suite_corpus
from .evaluator import evaluate_offline_output, evaluate_online_trace
from .planners import (
    OfflinePlanner,
    OnlineController,
    PlannerContext,
    create_offline_planner,
    create_online_controller,
)
from .reporting import summarize_method_outcomes, write_benchmark_artifacts
from .robots import BenchmarkRobot, orientation_distance_rad, resolve_benchmark_robot

__all__ = [
    "DEFAULT_CORPUS_ROOT",
    "run_benchmark",
    "run_online_case",
]

DEFAULT_CORPUS_ROOT = (
    Path.home() / ".cache" / "embodichain" / "benchmarks" / "motion_generation"
)


@dataclass(frozen=True)
class _CaseGoalTables:
    """Device-resident goal-slot modality lookup tables for zero-sync batched indexing."""

    row_arange: torch.Tensor  # (B,) int64
    pos_req: torch.Tensor  # (K,) bool
    ori_req: torch.Tensor  # (K,) bool
    jnt_req: torch.Tensor  # (K,) bool
    stop_req: torch.Tensor  # (K,) bool
    any_pos: bool
    any_ori: bool
    any_jnt: bool
    any_stop: bool


def _build_goal_tables(case_dev: MotionCase) -> _CaseGoalTables:
    dev = case_dev.start_qpos.device
    mods = case_dev.goal_modalities
    pos_flags = [m in ("position", "pose") for m in mods]
    ori_flags = [m in ("orientation", "pose") for m in mods]
    jnt_flags = [m == "joint" for m in mods]
    stop_flags = [bool(s) for s in case_dev.goal_stop_required]
    return _CaseGoalTables(
        row_arange=torch.arange(case_dev.batch_size, dtype=torch.int64, device=dev),
        pos_req=torch.tensor(pos_flags, dtype=torch.bool, device=dev),
        ori_req=torch.tensor(ori_flags, dtype=torch.bool, device=dev),
        jnt_req=torch.tensor(jnt_flags, dtype=torch.bool, device=dev),
        stop_req=torch.tensor(stop_flags, dtype=torch.bool, device=dev),
        any_pos=any(pos_flags),
        any_ori=any(ori_flags),
        any_jnt=any(jnt_flags),
        any_stop=any(stop_flags),
    )


def _goal_satisfied_mask(
    case_dev: MotionCase,
    goal_idx: torch.Tensor,  # (B,) int64
    q: torch.Tensor,  # (B, D)
    dq: torch.Tensor,  # (B, D)
    tcp_pos: torch.Tensor,  # (B, 3)
    tcp_quat: torch.Tensor,  # (B, 4)
    *,
    tables: _CaseGoalTables | None = None,
) -> torch.Tensor:
    """Evaluate per-row satisfaction of each row's current active goal slot."""
    tbl = tables if tables is not None else _build_goal_tables(case_dev)
    tol = case_dev.tolerances
    rows = tbl.row_arange
    ok = torch.ones((q.shape[0],), dtype=torch.bool, device=q.device)

    stop_here = tbl.stop_req[goal_idx]
    if tbl.any_pos:
        tgt_p = case_dev.goal_position[rows, goal_idx]
        p_err = torch.linalg.vector_norm(tcp_pos - tgt_p, dim=-1)
        p_lim = torch.where(
            stop_here,
            p_err.new_full((), tol.position_m),
            p_err.new_full((), tol.pass_through_position_m),
        )
        ok &= (~tbl.pos_req[goal_idx]) | (p_err <= p_lim)
    if tbl.any_ori:
        tgt_quat = case_dev.goal_quaternion[rows, goal_idx]
        r_err = orientation_distance_rad(tcp_quat, tgt_quat)
        r_lim = torch.where(
            stop_here,
            r_err.new_full((), tol.orientation_rad),
            r_err.new_full((), tol.pass_through_orientation_rad),
        )
        ok &= (~tbl.ori_req[goal_idx]) | (r_err <= r_lim)
    if tbl.any_jnt:
        tgt_q = case_dev.goal_qpos[rows, goal_idx]
        j_err = (q - tgt_q).abs().amax(dim=-1)
        j_lim = torch.where(
            stop_here,
            j_err.new_full((), tol.joint_rad),
            j_err.new_full((), tol.pass_through_joint_rad),
        )
        ok &= (~tbl.jnt_req[goal_idx]) | (j_err <= j_lim)
    if tbl.any_stop:
        speed = dq.abs().amax(dim=-1)
        ok &= (~stop_here) | (speed <= tol.stop_velocity_rad_s)
    return ok


def _build_online_target(
    case_dev: MotionCase,
    goal_idx: torch.Tensor,  # (B,) int64
    valid: torch.Tensor,  # (B,) bool
    *,
    tables: _CaseGoalTables | None = None,
    allow_lookahead: bool = True,
) -> OnlineTarget:
    tbl = tables if tables is not None else _build_goal_tables(case_dev)
    rows = tbl.row_arange
    lookahead: dict[str, torch.Tensor] = {}
    if allow_lookahead and case_dev.num_goals > 1:
        has_next = valid & ((goal_idx + 1) < case_dev.num_goals)
        next_idx = (goal_idx + 1).clamp_max(case_dev.num_goals - 1)
        lookahead = {
            "next_valid": has_next,
            "next_modality_position_required": tbl.pos_req[next_idx] & has_next,
            "next_modality_orientation_required": tbl.ori_req[next_idx] & has_next,
            "next_modality_joint_required": tbl.jnt_req[next_idx] & has_next,
            "next_stop_required": tbl.stop_req[next_idx] & has_next,
            "next_target_qpos": case_dev.goal_qpos[rows, next_idx],
            "next_target_position": case_dev.goal_position[rows, next_idx],
            "next_target_quaternion": case_dev.goal_quaternion[rows, next_idx],
        }
    return OnlineTarget(
        modality_position_required=tbl.pos_req[goal_idx],
        modality_orientation_required=tbl.ori_req[goal_idx],
        modality_joint_required=tbl.jnt_req[goal_idx],
        stop_required=tbl.stop_req[goal_idx],
        valid=valid,
        target_qpos=case_dev.goal_qpos[rows, goal_idx],
        target_position=case_dev.goal_position[rows, goal_idx],
        target_quaternion=case_dev.goal_quaternion[rows, goal_idx],
        **lookahead,
    )


def run_online_case(
    controller: OnlineController,
    case: MotionCase,
    context: PlannerContext,
    *,
    max_steps_per_goal: int = 80,
) -> OnlineRolloutTrace:
    """Execute a closed-loop ``OnlineController`` rollout with hold and switch semantics."""
    dev = context.device
    kin = context.kinematics
    c = case.to(device=dev, dtype=torch.float32)
    b = c.batch_size
    ctrl_dt = float(context.control_dt_s)
    check_crossings = c.switch_step is None and not all(c.goal_stop_required[:-1])

    # Scale horizon proportionally when reachable velocity limits are tightened
    if bool(case.reachable.any().item()):
        nom_v = context.robot.velocity_limit_rad_s
        min_scale = min(
            cv / nv for cv, nv in zip(c.limits.velocity_rad_s, nom_v, strict=True)
        )
        limit_mult = min(4.0, max(1.0, 1.0 / max(min_scale, 0.1)))
    else:
        limit_mult = 1.0

    hold_ticks = (
        int(math.ceil(c.hold_duration_s / ctrl_dt)) if c.hold_duration_s > 0.0 else 0
    )
    max_ticks = (
        int(math.ceil(max_steps_per_goal * c.num_goals * limit_mult)) + hold_ticks
    )

    tables = _build_goal_tables(c)
    q = c.start_qpos.clone()
    dq = c.start_qvel.clone()
    state = controller.reset(c)

    pos_hist: list[torch.Tensor] = [q.clone()]
    vel_hist: list[torch.Tensor] = [dq.clone()]
    dt_hist: list[float] = [0.0]
    latencies_ms: list[float] = []

    goal_idx = torch.zeros((b,), dtype=torch.int64, device=dev)
    one_idx = torch.ones((b,), dtype=torch.int64, device=dev)
    completed = torch.zeros((b,), dtype=torch.bool, device=dev)
    rejected = torch.zeros((b,), dtype=torch.bool, device=dev)
    first_comp_sample = torch.full((b,), -1, dtype=torch.int64, device=dev)
    first_comp_tick = torch.full((b,), -1, dtype=torch.int64, device=dev)
    finished_sample = torch.full((b,), -1, dtype=torch.int64, device=dev)
    final_goal_slot = c.num_goals - 1

    sample_cursor = 0
    switch_sample_index: int | None = None
    for tick in range(max_ticks):
        if c.switch_step is not None and tick == c.switch_step:
            goal_idx = torch.maximum(goal_idx, one_idx)
            switch_sample_index = sample_cursor

        fk = kin.forward(q)
        sat = _goal_satisfied_mask(
            c,
            goal_idx,
            q,
            dq,
            fk.tcp_position,
            fk.tcp_quaternion,
            tables=tables,
        )

        # Vectorized waypoint progression & completion/hold latching
        live = ~rejected
        hit = live & sat
        can_check_final = (c.switch_step is None) or (tick >= c.switch_step)
        advance_wp = (
            hit & (goal_idx < final_goal_slot) if c.switch_step is None else None
        )
        if can_check_final:
            newly_completed = hit & (goal_idx == final_goal_slot) & (~completed)
            completed |= newly_completed
            first_comp_sample.masked_fill_(newly_completed, sample_cursor)
            first_comp_tick.masked_fill_(newly_completed, tick)
            if hold_ticks == 0:
                finished_sample.masked_fill_(newly_completed, sample_cursor)
        if advance_wp is not None:
            goal_idx = torch.where(advance_wp, goal_idx + 1, goal_idx)

        if hold_ticks > 0:
            hold_done = (
                live
                & completed
                & (finished_sample < 0)
                & ((tick - first_comp_tick) >= hold_ticks)
            )
            finished_sample.masked_fill_(hold_done, sample_cursor)

        if bool((finished_sample >= 0).all().item()):
            break

        # On hold_stability track, keep target valid=True after arrival to measure active hold!
        if hold_ticks > 0:
            active_valid = live & (finished_sample < 0)
        else:
            active_valid = (~completed) & live

        target = _build_online_target(
            c,
            goal_idx,
            active_valid,
            tables=tables,
            allow_lookahead=(c.switch_step is None),
        )

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        cmd, state = controller.step(
            q,
            dq,
            fk.tcp_position,
            fk.tcp_quaternion,
            target,
            c.limits,
            state,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        latencies_ms.append((time.perf_counter() - t0) * 1e3)

        if cmd.unreachable is not None:
            rejected |= cmd.unreachable.to(device=dev, dtype=torch.bool)

        done_col = (finished_sample >= 0).unsqueeze(-1)
        if cmd.position.ndim == 3:
            sub_count = cmd.position.shape[1]
            step_dt = ctrl_dt / float(sub_count)
            # The benchmark FK accepts (..., D). Batch the interior samples,
            # then advance in order without synchronizing the GPU per sample.
            interior_fk = (
                kin.forward(cmd.position[:, :-1])
                if check_crossings
                and sub_count > 1
                and (tables.any_pos or tables.any_ori)
                else None
            )
            for s_i in range(sub_count):
                q_s = cmd.position[:, s_i]
                v_s = cmd.velocity[:, s_i]
                q = torch.where(done_col, q, q_s)
                dq = torch.where(done_col, torch.zeros_like(dq), v_s)
                pos_hist.append(q.clone())
                vel_hist.append(dq.clone())
                dt_hist.append(step_dt)
                sample_cursor += 1
                if check_crossings and s_i < sub_count - 1:
                    can_fly = (
                        (~rejected)
                        & (finished_sample < 0)
                        & (goal_idx < final_goal_slot)
                        & (~tables.stop_req[goal_idx])
                    )
                    hit_sub = _goal_satisfied_mask(
                        c,
                        goal_idx,
                        q,
                        dq,
                        (
                            fk.tcp_position
                            if interior_fk is None
                            else interior_fk.tcp_position[:, s_i]
                        ),
                        (
                            fk.tcp_quaternion
                            if interior_fk is None
                            else interior_fk.tcp_quaternion[:, s_i]
                        ),
                        tables=tables,
                    )
                    goal_idx = goal_idx + (can_fly & hit_sub)
        else:
            q = torch.where(done_col, q, cmd.position)
            dq = torch.where(done_col, torch.zeros_like(dq), cmd.velocity)
            pos_hist.append(q.clone())
            vel_hist.append(dq.clone())
            dt_hist.append(ctrl_dt)
            sample_cursor += 1

        # Finalize early-stopped unreachable rows once braked to rest
        stopped = dq.abs().amax(dim=-1) <= 1e-3
        finished_sample.masked_fill_(
            rejected & stopped & (finished_sample < 0), sample_cursor
        )

    # Final arrival/hold check at end of horizon
    fk_end = kin.forward(q)
    sat_end = _goal_satisfied_mask(
        c,
        goal_idx,
        q,
        dq,
        fk_end.tcp_position,
        fk_end.tcp_quaternion,
        tables=tables,
    )
    end_hit = (~rejected) & (~completed) & (goal_idx == final_goal_slot) & sat_end
    completed |= end_hit
    first_comp_sample.masked_fill_(end_hit, sample_cursor)
    finished_sample.masked_fill_(finished_sample < 0, sample_cursor)

    positions = torch.stack(pos_hist, dim=1)  # (B, T, D)
    velocities = torch.stack(vel_hist, dim=1)  # (B, T, D)
    time_deltas = (
        torch.tensor(dt_hist, dtype=torch.float32, device=dev)
        .unsqueeze(0)
        .expand(b, -1)
        .clone()
    )
    valid_steps = (finished_sample + 1).clamp(1, positions.shape[1])
    step_cols = torch.arange(
        time_deltas.shape[1], dtype=torch.int64, device=dev
    ).unsqueeze(0)
    time_deltas.masked_fill_(step_cols >= valid_steps.unsqueeze(1), 0.0)

    if c.switch_step is not None and switch_sample_index is None:
        switch_sample_index = sample_cursor + 1

    return OnlineRolloutTrace(
        positions=positions,
        velocities=velocities,
        time_deltas=time_deltas,
        valid_steps=valid_steps,
        reported_success=completed & (~rejected),
        reported_unreachable=rejected,
        first_completion_step=first_comp_sample,
        step_latencies_ms=tuple(latencies_ms),
        switch_sample_index=switch_sample_index,
    )


def _apply_nmg_overrides(
    spec: MethodSpec,
    *,
    nmg_bundle_path: str | Path | None,
    nmg_pretrained: str | None = None,
    nmg_format: str | None,
    compile: bool = False,
) -> MethodSpec:
    if spec.adapter not in ("nmg_offline", "nmg_nominal", "nmg_online"):
        return spec
    params = dict(spec.params)
    if nmg_bundle_path is not None:
        params.pop("pretrained", None)
        params["bundle_path"] = str(Path(nmg_bundle_path).resolve(strict=True))
    elif nmg_pretrained is not None:
        params.pop("bundle_path", None)
        params["pretrained"] = str(nmg_pretrained)
    if nmg_format is not None:
        params["format"] = nmg_format
    if compile:
        params["compile"] = True
    return spec.replace(params=params)


def run_benchmark(
    suites: Sequence[SuiteSpec],
    *,
    device: str | torch.device = "cpu",
    corpus_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    methods: Sequence[str] | None = None,
    modes: Sequence[ExecutionMode] | None = None,
    tracks: Sequence[str] | None = None,
    nmg_bundle_path: str | Path | None = None,
    nmg_pretrained: str | None = None,
    nmg_format: str | None = None,
    compile: bool = False,
    prepare_only: bool = False,
) -> BenchmarkReport:
    """Execute one or more ``SuiteSpec`` configurations and optionally write artifacts."""
    dev = torch.device(device)
    c_root = Path(corpus_root) if corpus_root is not None else DEFAULT_CORPUS_ROOT
    selected_methods = set(methods) if methods else None
    selected_modes = set(modes) if modes else {"offline", "online"}
    selected_tracks = set(tracks) if tracks else None

    corpus_digests: dict[str, str] = {}
    summaries: list[MethodSummary] = []
    all_outcomes: list[CaseOutcome] = []

    for suite in suites:
        cases, manifest, _ = ensure_suite_corpus(suite, c_root)
        corpus_digests[suite.name] = str(manifest["corpus_sha256"])
        if prepare_only:
            continue

        robot: BenchmarkRobot = resolve_benchmark_robot(suite.robot_id)
        track_modes: Mapping[str, tuple[ExecutionMode, ...]] = {
            t.id: t.modes for t in suite.tracks
        }
        filtered_cases = [
            c for c in cases if (selected_tracks is None or c.track in selected_tracks)
        ]

        context = PlannerContext(
            robot=robot,
            device=dev,
            control_dt_s=robot.control_dt_s,
            online_sample_dt_s=suite.online_sample_dt_s,
            compile=compile,
            tolerances=suite.tolerances,
        )
        if compile and filtered_cases:
            context.kinematics.enable_compile(
                warmup_batch_size=filtered_cases[0].batch_size
            )
        else:
            context.kinematics.set_use_compiled(False)

        for raw_spec in suite.methods:
            if not raw_spec.enabled:
                continue
            if selected_methods is not None and raw_spec.id not in selected_methods:
                continue
            if raw_spec.mode not in selected_modes:
                continue

            spec = _apply_nmg_overrides(
                raw_spec,
                nmg_bundle_path=nmg_bundle_path,
                nmg_pretrained=nmg_pretrained,
                nmg_format=nmg_format,
                compile=compile,
            )
            mode_cases = [
                c
                for c in filtered_cases
                if spec.mode in track_modes.get(c.track, ("offline", "online"))
            ]
            if not mode_cases:
                continue

            suite_c_sha = corpus_digests[suite.name]
            exec_proto = method_execution_protocol_signature(suite, spec)
            exec_p_sha = method_execution_protocol_sha256(suite, spec)
            summary_spec = spec
            collected_step_lats: list[float] | None = None

            if spec.mode == "offline":
                planner: OfflinePlanner = create_offline_planner(spec, context)
                avail, reason = planner.availability()
                if not avail:
                    summaries.append(
                        summarize_method_outcomes(
                            suite.name,
                            robot.robot_id,
                            spec,
                            (),
                            available=False,
                            unavailable_reason=reason,
                            corpus_sha256=suite_c_sha,
                            execution_protocol_sha256=exec_p_sha,
                            execution_protocol=exec_proto,
                        )
                    )
                    continue
                try:
                    planner.build()
                    rt_info = getattr(planner, "runtime_info", None)
                    if rt_info:
                        summary_spec = spec.replace(params={**spec.params, **rt_info})
                    for w_idx in range(min(suite.warmup_cases, len(mode_cases))):
                        _ = planner.plan(mode_cases[w_idx])
                    method_outcomes: list[CaseOutcome] = []
                    for case in mode_cases:
                        plan_out = planner.plan(case)
                        method_outcomes.extend(
                            evaluate_offline_output(
                                case, plan_out, robot, method_id=spec.id
                            )
                        )
                    rt_info = getattr(planner, "runtime_info", None)
                    if rt_info:
                        summary_spec = spec.replace(params={**spec.params, **rt_info})
                        exec_proto = method_execution_protocol_signature(
                            suite, summary_spec
                        )
                        exec_p_sha = method_execution_protocol_sha256(
                            suite, summary_spec
                        )
                finally:
                    planner.close()
            else:
                controller: OnlineController = create_online_controller(spec, context)
                avail, reason = controller.availability()
                if not avail:
                    summaries.append(
                        summarize_method_outcomes(
                            suite.name,
                            robot.robot_id,
                            spec,
                            (),
                            available=False,
                            unavailable_reason=reason,
                            corpus_sha256=suite_c_sha,
                            execution_protocol_sha256=exec_p_sha,
                            execution_protocol=exec_proto,
                        )
                    )
                    continue
                try:
                    controller.build()
                    rt_info = getattr(controller, "runtime_info", None)
                    if rt_info:
                        summary_spec = spec.replace(params={**spec.params, **rt_info})
                    for w_idx in range(min(suite.warmup_cases, len(mode_cases))):
                        _ = run_online_case(
                            controller,
                            mode_cases[w_idx],
                            context,
                            max_steps_per_goal=min(10, suite.online_max_steps_per_goal),
                        )
                    method_outcomes = []
                    collected_step_lats = []
                    for case in mode_cases:
                        trace = run_online_case(
                            controller,
                            case,
                            context,
                            max_steps_per_goal=suite.online_max_steps_per_goal,
                        )
                        collected_step_lats.extend(trace.step_latencies_ms)
                        method_outcomes.extend(
                            evaluate_online_trace(case, trace, robot, method_id=spec.id)
                        )
                finally:
                    controller.close()

            summaries.append(
                summarize_method_outcomes(
                    suite.name,
                    robot.robot_id,
                    summary_spec,
                    method_outcomes,
                    corpus_sha256=suite_c_sha,
                    execution_protocol_sha256=exec_p_sha,
                    execution_protocol=exec_proto,
                    all_step_latencies_ms=collected_step_lats,
                )
            )
            all_outcomes.extend(method_outcomes)

    report = BenchmarkReport(
        schema_version=1,
        suite_names=tuple(s.name for s in suites),
        device=str(dev),
        corpus_digests=corpus_digests,
        summaries=tuple(summaries),
        outcomes=tuple(all_outcomes),
    )
    if output_dir is not None:
        write_benchmark_artifacts(report, Path(output_dir))
    return report
