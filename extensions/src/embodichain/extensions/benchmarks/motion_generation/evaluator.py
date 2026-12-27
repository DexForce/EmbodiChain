# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Unified trajectory and closed-loop online evaluator for Motion Generation Benchmark."""

from __future__ import annotations

import math

import numpy as np
import torch

from .collision import evaluate_trajectory_collisions
from .contracts import (
    CaseOutcome,
    ExecutionMode,
    GoalModality,
    MotionCase,
    OfflinePlanOutput,
    OnlineRolloutTrace,
)
from .robots import BenchmarkRobot, orientation_distance_rad

__all__ = [
    "evaluate_offline_output",
    "evaluate_online_trace",
]

_RAD_TO_DEG = 180.0 / math.pi


def _goal_errors(
    modality: GoalModality,
    q_row: torch.Tensor,  # (L, D)
    tcp_pos: torch.Tensor,  # (L, 3)
    tcp_quat: torch.Tensor,  # (L, 4)
    goal_q: torch.Tensor,  # (D,)
    goal_p: torch.Tensor,  # (3,)
    goal_quat: torch.Tensor,  # (4,)
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return ``(pos_err_m, rot_err_rad, joint_err_rad)`` along ``L`` samples."""
    pos_err = (
        torch.linalg.vector_norm(tcp_pos - goal_p.unsqueeze(0), dim=-1)
        if modality in ("position", "pose")
        else None
    )
    rot_err = (
        orientation_distance_rad(tcp_quat, goal_quat.unsqueeze(0).expand_as(tcp_quat))
        if modality in ("orientation", "pose")
        else None
    )
    joint_err = (
        (q_row - goal_q.unsqueeze(0)).abs().amax(dim=-1)
        if modality == "joint"
        else None
    )
    return pos_err, rot_err, joint_err


def _compact_divided_differences(
    q_row: torch.Tensor,  # (L, D) float64
    dt_row: torch.Tensor,  # (L,) float64, dt_row[0] == 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Planner-agnostic compact divided differences in float64.

    Returns ``(vel, acc, jerk, zero_time_jump)`` after collapsing zero-dt holds.
    """
    if q_row.shape[0] <= 1:
        empty = q_row.new_empty((0, q_row.shape[1]))
        return empty, empty, empty, False

    steps_raw = dt_row[1:]
    moved = (q_row.diff(dim=0).abs().amax(dim=-1)) > 1e-6
    if bool(((steps_raw <= 0.0) & moved).any().item()):
        empty = q_row.new_empty((0, q_row.shape[1]))
        return empty, empty, empty, True

    keep = torch.ones(q_row.shape[0], dtype=torch.bool, device=q_row.device)
    keep[1:] = steps_raw > 0.0
    q_clean = q_row[keep]
    steps = dt_row[keep][1:]
    if steps.numel() == 0:
        empty = q_row.new_empty((0, q_row.shape[1]))
        return empty, empty, empty, False

    vel = q_clean.diff(dim=0) / steps.unsqueeze(-1)
    if vel.shape[0] <= 1:
        empty = q_row.new_empty((0, q_row.shape[1]))
        return vel, empty, empty, False

    mid_gaps = 0.5 * (steps[1:] + steps[:-1])
    acc = vel.diff(dim=0) / mid_gaps.unsqueeze(-1)
    if acc.shape[0] <= 1:
        empty = q_row.new_empty((0, q_row.shape[1]))
        return vel, acc, empty, False

    centre_gaps = (steps[:-2] + steps[1:-1] + steps[2:]) / 3.0
    jerk = acc.diff(dim=0) / centre_gaps.unsqueeze(-1)
    return vel, acc, jerk, False


def _sample_speeds(
    q_row: torch.Tensor,  # (L, D) float64
    dt_row: torch.Tensor,  # (L,) float64
    reported_vel: torch.Tensor | None,  # (L, D) or None
) -> torch.Tensor:
    """Per-sample joint speed infinity-norm ``(L,)`` for rest-gate checks."""
    l_cnt = q_row.shape[0]
    if reported_vel is not None:
        return reported_vel.to(torch.float64).abs().amax(dim=-1)
    speeds = q_row.new_zeros((l_cnt,))
    if l_cnt > 1:
        dt_pos = dt_row[1:].clamp_min(1e-9).unsqueeze(-1)
        seg_v = (q_row.diff(dim=0).abs() / dt_pos).amax(dim=-1)
        speeds[1:-1] = torch.minimum(seg_v[:-1], seg_v[1:]) if l_cnt > 2 else seg_v[:0]
        speeds[0] = seg_v[0]
        speeds[-1] = seg_v[-1]
    return speeds


def _evaluate_common(
    case: MotionCase,
    robot: BenchmarkRobot,
    *,
    mode: ExecutionMode,
    method_id: str,
    positions: torch.Tensor,
    velocities: torch.Tensor | None,
    time_deltas: torch.Tensor,
    valid_steps: torch.Tensor,
    reported_success: torch.Tensor,
    timing_is_solved: bool,
    reported_unreachable: torch.Tensor | None = None,
    plan_latency_ms: float | None = None,
    step_latencies_ms: tuple[float, ...] | None = None,
    first_completion_step: torch.Tensor | None = None,
    switch_sample_index: int | None = None,
) -> list[CaseOutcome]:
    dev = positions.device
    kin = robot.kinematics(device=dev, dtype=torch.float32)
    tol = case.tolerances
    b, max_t, _ = positions.shape

    # 1. Batched device-side swept collision audit & single batched (B, T, D) FK pass
    collisions = evaluate_trajectory_collisions(
        kin, positions, valid_steps, scene=case.scene
    )
    safe_pos32 = torch.nan_to_num(
        positions.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    fk_all = kin.forward(safe_pos32)

    # 2. Single bulk transfer to CPU to eliminate per-row CUDA stream syncs
    pos_cpu = positions.detach().cpu()
    vel_cpu = velocities.detach().cpu() if velocities is not None else None
    dt_cpu = time_deltas.detach().cpu()
    tcp_pos_cpu = fk_all.tcp_position.detach().cpu()
    tcp_quat_cpu = fk_all.tcp_quaternion.detach().cpu()
    valid_steps_list = [int(v) for v in valid_steps.detach().cpu().tolist()]
    rep_ok_list = [bool(v) for v in reported_success.detach().cpu().tolist()]
    rep_unreach_list = (
        [bool(v) for v in reported_unreachable.detach().cpu().tolist()]
        if reported_unreachable is not None
        else [False] * b
    )
    reachable_list = [bool(v) for v in case.reachable.detach().cpu().tolist()]
    min_self_list = [
        float(v) for v in collisions.min_self_clearance_m.detach().cpu().tolist()
    ]
    min_env_list = (
        [float(v) for v in collisions.min_env_clearance_m.detach().cpu().tolist()]
        if collisions.min_env_clearance_m is not None
        else None
    )
    first_comp_list = (
        [int(v) for v in first_completion_step.detach().cpu().tolist()]
        if first_completion_step is not None
        else None
    )

    goal_q_cpu = case.goal_qpos.detach().to(device="cpu", dtype=torch.float32)
    goal_p_cpu = case.goal_position.detach().to(device="cpu", dtype=torch.float32)
    goal_quat_cpu = case.goal_quaternion.detach().to(device="cpu", dtype=torch.float32)

    v_lim = torch.tensor(case.limits.velocity_rad_s, dtype=torch.float64)
    a_lim = torch.tensor(case.limits.acceleration_rad_s2, dtype=torch.float64)
    lower = torch.tensor(robot.lower, dtype=torch.float64)
    upper = torch.tensor(robot.upper, dtype=torch.float64)

    step_p50: float | None = None
    step_p99: float | None = None
    if step_latencies_ms:
        arr = np.asarray(step_latencies_ms, dtype=np.float64)
        step_p50 = float(np.percentile(arr, 50))
        step_p99 = float(np.percentile(arr, 99))

    outcomes: list[CaseOutcome] = []
    for row in range(b):
        l_cnt = max(1, min(valid_steps_list[row], max_t))
        q_row32 = pos_cpu[row, :l_cnt].to(torch.float32)
        q_row64 = pos_cpu[row, :l_cnt].to(torch.float64)
        dt_row64 = dt_cpu[row, :l_cnt].to(torch.float64)
        if dt_row64.numel() > 0:
            dt_row64 = dt_row64.clone()
            dt_row64[0] = 0.0
        vel_row = vel_cpu[row, :l_cnt] if vel_cpu is not None else None
        rep_ok = rep_ok_list[row]
        rep_unreach = rep_unreach_list[row]
        is_reachable = reachable_list[row]

        finite = bool(
            torch.isfinite(q_row64).all()
            and torch.isfinite(dt_row64).all()
            and (dt_row64 >= 0.0).all()
            and (True if vel_row is None else torch.isfinite(vel_row).all())
        )
        if not finite:
            outcomes.append(
                CaseOutcome(
                    case_id=case.case_id,
                    row_index=row,
                    robot_id=case.robot_id,
                    track=case.track,
                    stratum=case.stratum,
                    mode=mode,
                    method_id=method_id,
                    num_goals=case.num_goals,
                    limit_scale=case.limits.scale_tag,
                    reachable_target=is_reachable,
                    success=False,
                    failure_reason="nonfinite",
                    reported_success=rep_ok,
                    goals_reached=False,
                    completed_goal_ratio=0.0,
                    terminal_held=False,
                    final_pos_err_mm=None,
                    final_rot_err_deg=None,
                    final_joint_err_rad=None,
                    max_waypoint_pos_err_mm=None,
                    max_waypoint_rot_err_deg=None,
                    final_speed_rad_s=0.0,
                    hold_checked=case.hold_duration_s > 0.0,
                    hold_stable=False if case.hold_duration_s > 0.0 else None,
                    hold_max_speed_rad_s=None,
                    hold_max_pos_drift_mm=None,
                    tcp_excursion_mm=0.0,
                    joint_bounds_satisfied=False,
                    velocity_satisfied=False if timing_is_solved else None,
                    acceleration_satisfied=False if timing_is_solved else None,
                    limits_satisfied=False,
                    max_vel_ratio=float("inf") if timing_is_solved else None,
                    max_acc_ratio=float("inf") if timing_is_solved else None,
                    jerk_rms_rad_s3=None,
                    self_collision_free=False,
                    min_self_clearance_mm=float("-inf"),
                    env_collision_free=False,
                    min_env_clearance_mm=None,
                    trajectory_duration_s=None,
                    path_length_rad=0.0,
                    num_steps=l_cnt,
                    plan_latency_ms=plan_latency_ms,
                    step_p50_ms=step_p50,
                    step_p99_ms=step_p99,
                    timing_is_solved=timing_is_solved,
                    reported_unreachable=rep_unreach,
                )
            )
            continue

        tcp_pos = tcp_pos_cpu[row, :l_cnt]
        tcp_quat = tcp_quat_cpu[row, :l_cnt]

        # Spatial bounding diameter of TCP trajectory (mm)
        tcp_min = tcp_pos.amin(dim=0)
        tcp_max = tcp_pos.amax(dim=0)
        tcp_excursion_mm = float(
            torch.linalg.vector_norm(tcp_max - tcp_min).item() * 1e3
        )

        # Kinodynamic bounds & derivatives
        joint_bounds_ok = bool(
            ((q_row64 >= lower - 1e-4) & (q_row64 <= upper + 1e-4)).all().item()
        )
        if not timing_is_solved:
            max_vel_ratio: float | None = None
            max_acc_ratio: float | None = None
            vel_ok: bool | None = None
            acc_ok: bool | None = None
            jerk_rms: float | None = None
            limits_ok: bool | None = None if joint_bounds_ok else False
        else:
            vel_fd, acc_fd, jerk_fd, zero_jump = _compact_divided_differences(
                q_row64, dt_row64
            )
            if zero_jump:
                max_vel_ratio = float("inf")
                max_acc_ratio = float("inf")
                vel_ok = False
                acc_ok = False
                jerk_rms = None
            else:
                max_vel_ratio = (
                    float((vel_fd.abs() / v_lim.unsqueeze(0)).amax().item())
                    if vel_fd.numel() > 0
                    else 0.0
                )
                if vel_row is not None and vel_row.numel() > 0:
                    rep_v_ratio = float(
                        (vel_row.to(torch.float64).abs() / v_lim.unsqueeze(0))
                        .amax()
                        .item()
                    )
                    max_vel_ratio = max(max_vel_ratio, rep_v_ratio)
                max_acc_ratio = (
                    float((acc_fd.abs() / a_lim.unsqueeze(0)).amax().item())
                    if acc_fd.numel() > 0
                    else 0.0
                )
                vel_ok = max_vel_ratio <= 1.0 + tol.limit_rel_tol
                acc_ok = max_acc_ratio <= 1.0 + tol.limit_rel_tol
                jerk_rms = (
                    float(torch.sqrt((jerk_fd * jerk_fd).mean()).item())
                    if jerk_fd.numel() > 0
                    else None
                )
            limits_ok = bool(joint_bounds_ok and vel_ok and acc_ok)

        # Collision verdicts
        min_self_m = min_self_list[row]
        self_ok = min_self_m >= tol.min_self_clearance_m - 1e-5
        if min_env_list is not None:
            min_env_m = min_env_list[row]
            env_ok = min_env_m >= tol.min_env_clearance_m - 1e-5
            min_env_mm: float | None = min_env_m * 1e3
        else:
            env_ok = True
            min_env_mm = None

        # Ordered multi-waypoint / dynamic-switch goal evaluation
        speeds = _sample_speeds(q_row64, dt_row64, vel_row)
        final_speed = float(speeds[-1].item())

        # On dynamic_switch track, goal 0 is preempted mid-flight at switch_step;
        # only goals from the post-switch active target onward must be reached!
        start_goal_k = (
            1 if (case.switch_step is not None and case.num_goals >= 2) else 0
        )
        active_goal_indices = list(range(start_goal_k, case.num_goals))

        if switch_sample_index is not None:
            cursor = max(0, int(switch_sample_index))
        elif case.switch_step is not None:
            cursor = max(0, int(case.switch_step))
        else:
            cursor = 0
        completed_count = 0
        arrival_indices: list[int] = []
        wp_pos_errs_mm: list[float] = []
        wp_rot_errs_deg: list[float] = []

        for ord_idx, k in enumerate(active_goal_indices):
            mod = case.goal_modalities[k]
            stop_req = case.goal_stop_required[k]
            p_err, r_err, j_err = _goal_errors(
                mod,
                q_row32,
                tcp_pos,
                tcp_quat,
                goal_q_cpu[row, k],
                goal_p_cpu[row, k],
                goal_quat_cpu[row, k],
            )
            sat = torch.ones((l_cnt,), dtype=torch.bool)
            if p_err is not None:
                sat &= p_err <= tol.position_m
            if r_err is not None:
                sat &= r_err <= tol.orientation_rad
            if j_err is not None:
                sat &= j_err <= tol.joint_rad
            if stop_req and timing_is_solved:
                sat &= speeds <= tol.stop_velocity_rad_s

            search_from = cursor if ord_idx == 0 else min(cursor + 1, l_cnt)
            if search_from < l_cnt and bool(sat[search_from:].any().item()):
                rel = int(sat[search_from:].nonzero(as_tuple=False)[0, 0].item())
                hit = search_from + rel
                arrival_indices.append(hit)
                completed_count += 1
                cursor = hit
                if p_err is not None:
                    wp_pos_errs_mm.append(float(p_err[hit].item() * 1e3))
                if r_err is not None:
                    wp_rot_errs_deg.append(float(r_err[hit].item() * _RAD_TO_DEG))
            else:
                break

        goals_reached = is_reachable and (completed_count == len(active_goal_indices))
        completed_ratio = (
            completed_count / float(len(active_goal_indices))
            if is_reachable and active_goal_indices
            else 0.0
        )

        # Final goal terminal accuracy at t = L - 1
        k_last = case.num_goals - 1
        last_mod = case.goal_modalities[k_last]
        p_last, r_last, j_last = _goal_errors(
            last_mod,
            q_row32[-1:],
            tcp_pos[-1:],
            tcp_quat[-1:],
            goal_q_cpu[row, k_last],
            goal_p_cpu[row, k_last],
            goal_quat_cpu[row, k_last],
        )
        final_pos_mm = (
            float(p_last[0].item() * 1e3)
            if (is_reachable and p_last is not None)
            else None
        )
        final_rot_deg = (
            float(r_last[0].item() * _RAD_TO_DEG)
            if (is_reachable and r_last is not None)
            else None
        )
        final_joint_rad = (
            float(j_last[0].item()) if (is_reachable and j_last is not None) else None
        )

        terminal_geom_ok = True
        if p_last is not None:
            terminal_geom_ok = terminal_geom_ok and bool(
                (p_last[0] <= tol.position_m).item()
            )
        if r_last is not None:
            terminal_geom_ok = terminal_geom_ok and bool(
                (r_last[0] <= tol.orientation_rad).item()
            )
        if j_last is not None:
            terminal_geom_ok = terminal_geom_ok and bool(
                (j_last[0] <= tol.joint_rad).item()
            )
        terminal_speed_ok = (
            (not timing_is_solved)
            or (not case.goal_stop_required[k_last])
            or (final_speed <= tol.stop_velocity_rad_s)
        )
        terminal_held = is_reachable and terminal_geom_ok and terminal_speed_ok

        # Active post-arrival hold audit (Issue #72)
        hold_checked = (
            (mode == "online") and (case.hold_duration_s > 0.0) and is_reachable
        )
        hold_stable: bool | None = None
        hold_max_speed: float | None = None
        hold_max_drift_mm: float | None = None
        if hold_checked:
            comp_idx = (
                first_comp_list[row]
                if first_comp_list is not None and first_comp_list[row] >= 0
                else (arrival_indices[-1] if goals_reached and arrival_indices else -1)
            )
            if comp_idx < 0 or comp_idx >= l_cnt:
                hold_stable = False
            else:
                p_win, r_win, j_win = _goal_errors(
                    last_mod,
                    q_row32[comp_idx:],
                    tcp_pos[comp_idx:],
                    tcp_quat[comp_idx:],
                    goal_q_cpu[row, k_last],
                    goal_p_cpu[row, k_last],
                    goal_quat_cpu[row, k_last],
                )
                win_speeds = speeds[comp_idx:]
                hold_max_speed = float(win_speeds.amax().item())
                anchor_tcp = tcp_pos[comp_idx : comp_idx + 1]
                hold_max_drift_mm = float(
                    torch.linalg.vector_norm(tcp_pos[comp_idx:] - anchor_tcp, dim=-1)
                    .amax()
                    .item()
                    * 1e3
                )
                geom_all = True
                if p_win is not None:
                    geom_all = geom_all and bool((p_win <= tol.position_m).all().item())
                if r_win is not None:
                    geom_all = geom_all and bool(
                        (r_win <= tol.orientation_rad).all().item()
                    )
                if j_win is not None:
                    geom_all = geom_all and bool((j_win <= tol.joint_rad).all().item())
                held_duration_s = float(dt_row64[comp_idx + 1 :].sum().item())
                duration_covered = (held_duration_s + 1e-5) >= float(
                    case.hold_duration_s
                )
                hold_stable = (
                    duration_covered
                    and geom_all
                    and (hold_max_speed <= tol.stop_velocity_rad_s)
                )

        # Overall primary verdict & transparent single root-cause failure code
        failure_reason: str | None = None
        if is_reachable:
            if not self_ok:
                failure_reason = "self_collision"
            elif not env_ok:
                failure_reason = "env_collision"
            elif not joint_bounds_ok:
                failure_reason = "joint_limit"
            elif timing_is_solved and not vel_ok:
                failure_reason = "velocity_limit"
            elif timing_is_solved and not acc_ok:
                failure_reason = "acceleration_limit"
            elif rep_unreach:
                failure_reason = "false_unreachable_rejection"
            elif not goals_reached:
                failure_reason = "planner_failed" if not rep_ok else "goal_unreached"
            elif not terminal_held:
                failure_reason = "terminal_drift"
            elif hold_checked and not hold_stable:
                failure_reason = "hold_unstable"
            success = failure_reason is None
        else:
            if rep_ok:
                failure_reason = "false_positive_unreachable"
            elif mode == "online" and not rep_unreach:
                failure_reason = "unreachable_timeout"
            elif (
                mode == "offline"
                and reported_unreachable is not None
                and not rep_unreach
            ):
                failure_reason = "unreachable_not_rejected"
            elif not self_ok:
                failure_reason = "self_collision"
            elif not env_ok:
                failure_reason = "env_collision"
            elif not joint_bounds_ok:
                failure_reason = "joint_limit"
            elif timing_is_solved and not vel_ok:
                failure_reason = "velocity_limit"
            elif timing_is_solved and not acc_ok:
                failure_reason = "acceleration_limit"
            elif timing_is_solved and (final_speed > tol.stop_velocity_rad_s):
                failure_reason = "terminal_drift"
            success = failure_reason is None

        duration_s = float(dt_row64.sum().item()) if timing_is_solved else None
        path_len = (
            float(torch.linalg.vector_norm(q_row64.diff(dim=0), dim=-1).sum().item())
            if l_cnt > 1
            else 0.0
        )

        outcomes.append(
            CaseOutcome(
                case_id=case.case_id,
                row_index=row,
                robot_id=case.robot_id,
                track=case.track,
                stratum=case.stratum,
                mode=mode,
                method_id=method_id,
                num_goals=case.num_goals,
                limit_scale=case.limits.scale_tag,
                reachable_target=is_reachable,
                success=success,
                failure_reason=failure_reason,
                reported_success=rep_ok,
                goals_reached=goals_reached,
                completed_goal_ratio=completed_ratio,
                terminal_held=terminal_held,
                final_pos_err_mm=final_pos_mm,
                final_rot_err_deg=final_rot_deg,
                final_joint_err_rad=final_joint_rad,
                max_waypoint_pos_err_mm=(
                    max(wp_pos_errs_mm) if wp_pos_errs_mm else final_pos_mm
                ),
                max_waypoint_rot_err_deg=(
                    max(wp_rot_errs_deg) if wp_rot_errs_deg else final_rot_deg
                ),
                final_speed_rad_s=final_speed,
                hold_checked=hold_checked,
                hold_stable=hold_stable,
                hold_max_speed_rad_s=hold_max_speed,
                hold_max_pos_drift_mm=hold_max_drift_mm,
                tcp_excursion_mm=tcp_excursion_mm,
                joint_bounds_satisfied=joint_bounds_ok,
                velocity_satisfied=vel_ok,
                acceleration_satisfied=acc_ok,
                limits_satisfied=limits_ok,
                max_vel_ratio=max_vel_ratio,
                max_acc_ratio=max_acc_ratio,
                jerk_rms_rad_s3=jerk_rms,
                self_collision_free=self_ok,
                min_self_clearance_mm=min_self_m * 1e3,
                env_collision_free=env_ok,
                min_env_clearance_mm=min_env_mm,
                trajectory_duration_s=duration_s,
                path_length_rad=path_len,
                num_steps=l_cnt,
                plan_latency_ms=plan_latency_ms,
                step_p50_ms=step_p50,
                step_p99_ms=step_p99,
                timing_is_solved=timing_is_solved,
                reported_unreachable=rep_unreach,
            )
        )
    return outcomes


def evaluate_offline_output(
    case: MotionCase,
    output: OfflinePlanOutput,
    robot: BenchmarkRobot,
    *,
    method_id: str,
) -> list[CaseOutcome]:
    """Evaluate a batched ``OfflinePlanOutput`` against ``case``."""
    return _evaluate_common(
        case,
        robot,
        mode="offline",
        method_id=method_id,
        positions=output.positions,
        velocities=output.velocities,
        time_deltas=output.time_deltas,
        valid_steps=output.valid_steps,
        reported_success=output.reported_success,
        timing_is_solved=output.timing_is_solved,
        reported_unreachable=output.reported_unreachable,
        plan_latency_ms=output.plan_wall_time_ms,
    )


def evaluate_online_trace(
    case: MotionCase,
    trace: OnlineRolloutTrace,
    robot: BenchmarkRobot,
    *,
    method_id: str,
) -> list[CaseOutcome]:
    """Evaluate a closed-loop ``OnlineRolloutTrace`` against ``case``."""
    return _evaluate_common(
        case,
        robot,
        mode="online",
        method_id=method_id,
        positions=trace.positions,
        velocities=trace.velocities,
        time_deltas=trace.time_deltas,
        valid_steps=trace.valid_steps,
        reported_success=trace.reported_success,
        timing_is_solved=True,
        reported_unreachable=trace.reported_unreachable,
        step_latencies_ms=trace.step_latencies_ms,
        first_completion_step=trace.first_completion_step,
        switch_sample_index=trace.switch_sample_index,
    )
