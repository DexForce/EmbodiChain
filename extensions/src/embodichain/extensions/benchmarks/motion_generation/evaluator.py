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
_START_QPOS_TOL_RAD = 1e-4
_START_QVEL_TOL_RAD_S = 1e-3
_FLOAT32_POS_QUANT_SLACK_RAD = 2e-6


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


def _collapse_zero_dt_frames(
    q_row: torch.Tensor,  # (L, D) float64
    dt_row: torch.Tensor,  # (L,) float64, dt_row[0] == 0
    vel_row: torch.Tensor | None,  # (L, D) float64 or None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, bool]:
    """Collapse zero-dt duplicate hold frames synchronously across ``(q, dt, vel)``.

    Returns ``(q_clean, steps_clean, vel_clean, orig_to_clean_idx, zero_time_jump)``.
    Any state jump (``|dq| > 1e-6`` or ``|dv| > 1e-5``) over ``dt <= 0`` flags ``zero_time_jump``.
    """
    l_cnt = q_row.shape[0]
    if l_cnt <= 1:
        empty_steps = q_row.new_empty((0,))
        idx0 = torch.zeros((l_cnt,), dtype=torch.int64, device=q_row.device)
        return q_row, empty_steps, vel_row, idx0, False

    steps_raw = dt_row[1:]
    zero_dt = steps_raw <= 0.0
    q_moved = (q_row.diff(dim=0).abs().amax(dim=-1)) > 1e-6
    v_moved = (
        (vel_row.diff(dim=0).abs().amax(dim=-1)) > 1e-5
        if vel_row is not None
        else torch.zeros_like(q_moved)
    )
    if bool((zero_dt & (q_moved | v_moved)).any().item()):
        empty_steps = q_row.new_empty((0,))
        idx0 = torch.zeros((l_cnt,), dtype=torch.int64, device=q_row.device)
        return (
            q_row[:1],
            empty_steps,
            (vel_row[:1] if vel_row is not None else None),
            idx0,
            True,
        )

    keep = torch.ones((l_cnt,), dtype=torch.bool, device=q_row.device)
    keep[1:] = ~zero_dt
    # Map each original frame t in [0..L-1] to its collapsed frame index in [0..L_clean-1]
    orig_to_clean = torch.cumsum(keep.to(torch.int64), dim=0) - 1
    q_clean = q_row[keep]
    steps = dt_row[keep][1:]
    vel_clean = vel_row[keep] if vel_row is not None else None
    return q_clean, steps, vel_clean, orig_to_clean, False


def _segment_min_required_acceleration(
    dq: torch.Tensor,  # (M, D) float64
    steps: torch.Tensor,  # (M,) float64, > 0
    vel_clean: torch.Tensor | None,  # (M + 1, D) float64 or None
    start_qvel: torch.Tensor,  # (D,) float64
    v_cap: torch.Tensor,  # (D,) float64
) -> torch.Tensor:
    """Exact per-segment lower bound on peak acceleration [rad/s^2] required by (dq, v0, v1, dt)."""
    if steps.numel() == 0:
        return dq.new_empty((0, dq.shape[1]))
    dt = steps.unsqueeze(-1)
    dt2 = dt * dt

    if vel_clean is None:
        dq0_excess = (
            (dq[0] - start_qvel * steps[0]).abs() - _FLOAT32_POS_QUANT_SLACK_RAD
        ).clamp_min(0.0)
        return ((2.0 * dq0_excess) / (steps[0] * steps[0])).unsqueeze(0)

    v0 = vel_clean[:-1]
    v1 = vel_clean[1:]
    dv = v1 - v0
    trap_disp = 0.5 * (v0 + v1) * dt
    delta = ((dq - trap_disp).abs() - _FLOAT32_POS_QUANT_SLACK_RAD).clamp_min(0.0)
    a_req = (
        2.0 * delta + torch.sqrt(4.0 * delta * delta + (dv * dt) * (dv * dt))
    ) / dt2

    v_max = v_cap.unsqueeze(0)
    endpoint_v_ok = (v0.abs() <= v_max) & (v1.abs() <= v_max)
    need_hi = (
        endpoint_v_ok
        & (dq > trap_disp + _FLOAT32_POS_QUANT_SLACK_RAD)
        & (0.5 * (v0 + v1 + a_req * dt) > v_max)
    )
    if bool(need_hi.any().item()):
        denom_hi = 2.0 * (v_max * dt - (dq - _FLOAT32_POS_QUANT_SLACK_RAD))
        num_hi = (v_max - v0).square() + (v_max - v1).square()
        a_hi = torch.where(
            denom_hi > 1e-12,
            num_hi / denom_hi.clamp_min(1e-12),
            torch.full_like(a_req, float("inf")),
        )
        a_req = torch.where(need_hi, torch.maximum(a_req, a_hi), a_req)

    need_lo = (
        endpoint_v_ok
        & (dq < trap_disp - _FLOAT32_POS_QUANT_SLACK_RAD)
        & (0.5 * (v0 + v1 - a_req * dt) < -v_max)
    )
    if bool(need_lo.any().item()):
        denom_lo = 2.0 * (v_max * dt + (dq + _FLOAT32_POS_QUANT_SLACK_RAD))
        num_lo = (v_max + v0).square() + (v_max + v1).square()
        a_lo = torch.where(
            denom_lo > 1e-12,
            num_lo / denom_lo.clamp_min(1e-12),
            torch.full_like(a_req, float("inf")),
        )
        a_req = torch.where(need_lo, torch.maximum(a_req, a_lo), a_req)

    return a_req


def _kinodynamic_derivatives_and_speeds(
    q_row: torch.Tensor,  # (L, D) float64
    dt_row: torch.Tensor,  # (L,) float64
    reported_vel: torch.Tensor | None,  # (L, D) or None
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    bool,
]:
    """Unified zero-dt-collapsed derivatives and per-frame rest speeds.

    Returns ``(dq_clean, steps_clean, vel_fd, vel_clean, acc_fd, acc_from_vel, jerk, speeds_per_orig_frame, zero_time_jump)``.
    """
    vel64 = reported_vel.to(torch.float64) if reported_vel is not None else None
    q_clean, steps, vel_clean, orig_to_clean, zero_jump = _collapse_zero_dt_frames(
        q_row, dt_row, vel64
    )
    dof = q_row.shape[1]
    empty = q_row.new_empty((0, dof))

    empty_steps = q_row.new_empty((0,))
    if zero_jump:
        inf_speeds = torch.full(
            (q_row.shape[0],), float("inf"), dtype=torch.float64, device=q_row.device
        )
        return (
            empty,
            empty_steps,
            empty,
            vel_clean,
            empty,
            None,
            empty,
            inf_speeds,
            True,
        )

    if steps.numel() == 0:
        if vel_clean is not None and vel_clean.numel() > 0:
            clean_speeds = vel_clean.abs().amax(dim=-1)
        else:
            clean_speeds = q_row.new_zeros((q_clean.shape[0],))
        return (
            empty,
            empty_steps,
            empty,
            vel_clean,
            empty,
            None,
            empty,
            clean_speeds[orig_to_clean],
            False,
        )

    dq_clean = q_clean.diff(dim=0)
    vel_fd = dq_clean / steps.unsqueeze(-1)
    if vel_fd.shape[0] > 1:
        mid_gaps = 0.5 * (steps[1:] + steps[:-1])
        acc_fd = vel_fd.diff(dim=0) / mid_gaps.unsqueeze(-1)
    else:
        acc_fd = empty

    acc_from_vel: torch.Tensor | None = None
    if vel_clean is not None and vel_clean.shape[0] >= 2:
        acc_from_vel = vel_clean.diff(dim=0) / steps.unsqueeze(-1)

    if acc_fd.shape[0] > 1:
        centre_gaps = (steps[:-2] + steps[1:-1] + steps[2:]) / 3.0
        jerk = acc_fd.diff(dim=0) / centre_gaps.unsqueeze(-1)
    elif acc_from_vel is not None and acc_from_vel.shape[0] > 1:
        mid_gaps = 0.5 * (steps[1:] + steps[:-1])
        jerk = acc_from_vel.diff(dim=0) / mid_gaps.unsqueeze(-1)
    else:
        jerk = empty

    # Per-sample speed on collapsed timeline (prevents trailing dt=0 duplicate from faking speed=0)
    l_clean = q_clean.shape[0]
    seg_v = vel_fd.abs().amax(dim=-1)
    fd_speeds = q_clean.new_zeros((l_clean,))
    fd_speeds[0] = seg_v[0]
    fd_speeds[-1] = seg_v[-1]
    if l_clean > 2:
        fd_speeds[1:-1] = torch.minimum(seg_v[:-1], seg_v[1:])

    if vel_clean is not None:
        clean_speeds = vel_clean.abs().amax(dim=-1)
    else:
        clean_speeds = fd_speeds

    return (
        dq_clean,
        steps,
        vel_fd,
        vel_clean,
        acc_fd,
        acc_from_vel,
        jerk,
        clean_speeds[orig_to_clean],
        False,
    )


def _failed_outcome(
    case: MotionCase,
    *,
    row: int,
    mode: ExecutionMode,
    method_id: str,
    is_reachable: bool,
    failure_reason: str,
    rep_ok: bool,
    rep_unreach: bool,
    num_steps: int,
    timing_is_solved: bool,
    env_checked: bool,
    plan_latency_ms: float | None,
    step_p50: float | None,
    step_p99: float | None,
) -> CaseOutcome:
    return CaseOutcome(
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
        failure_reason=failure_reason,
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
        hold_checked=(mode == "online")
        and (case.hold_duration_s > 0.0)
        and is_reachable,
        hold_stable=(
            False
            if ((mode == "online") and (case.hold_duration_s > 0.0) and is_reachable)
            else None
        ),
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
        env_collision_free=not env_checked,
        min_env_clearance_mm=float("-inf") if env_checked else None,
        trajectory_duration_s=None,
        path_length_rad=0.0,
        num_steps=num_steps,
        plan_latency_ms=plan_latency_ms,
        step_p50_ms=step_p50,
        step_p99_ms=step_p99,
        timing_is_solved=timing_is_solved,
        reported_unreachable=rep_unreach,
        env_collision_checked=env_checked,
    )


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
    expected_b = int(case.batch_size)
    expected_d = int(robot.dof)
    if (
        positions.ndim != 3
        or positions.shape[0] != expected_b
        or positions.shape[2] != expected_d
    ):
        raise ValueError(
            f"positions must have shape ({expected_b}, T, {expected_d}), got {tuple(positions.shape)}"
        )
    b, max_t, _ = positions.shape
    if time_deltas.ndim != 2 or time_deltas.shape != (expected_b, max_t):
        raise ValueError(
            f"time_deltas must have shape ({expected_b}, {max_t}), got {tuple(time_deltas.shape)}"
        )
    if velocities is not None and (
        velocities.ndim != 3 or velocities.shape != (expected_b, max_t, expected_d)
    ):
        raise ValueError(
            f"velocities must have shape ({expected_b}, {max_t}, {expected_d}), got {tuple(velocities.shape)}"
        )
    if valid_steps.ndim != 1 or valid_steps.shape[0] != expected_b:
        raise ValueError(
            f"valid_steps must have shape ({expected_b},), got {tuple(valid_steps.shape)}"
        )
    if reported_success.ndim != 1 or reported_success.shape[0] != expected_b:
        raise ValueError(
            f"reported_success must have shape ({expected_b},), got {tuple(reported_success.shape)}"
        )
    if reported_unreachable is not None and (
        reported_unreachable.ndim != 1 or reported_unreachable.shape[0] != expected_b
    ):
        raise ValueError(
            f"reported_unreachable must have shape ({expected_b},), got {tuple(reported_unreachable.shape)}"
        )
    if first_completion_step is not None and (
        first_completion_step.ndim != 1 or first_completion_step.shape[0] != expected_b
    ):
        raise ValueError(
            f"first_completion_step must have shape ({expected_b},), got {tuple(first_completion_step.shape)}"
        )

    dev = positions.device
    kin = robot.kinematics(device=dev, dtype=torch.float32)
    tol = case.tolerances
    env_checked = case.scene is not None and bool(
        case.scene.primitives or case.scene.meshes
    )

    step_p50 = (
        float(np.percentile(np.asarray(step_latencies_ms, dtype=np.float64), 50))
        if step_latencies_ms
        else None
    )
    step_p99 = (
        float(np.percentile(np.asarray(step_latencies_ms, dtype=np.float64), 99))
        if step_latencies_ms
        else None
    )

    if max_t == 0:
        reach_empty = [bool(v) for v in case.reachable.detach().cpu().tolist()]
        rep_ok_empty = [bool(v) for v in reported_success.detach().cpu().tolist()]
        rep_un_empty = (
            [bool(v) for v in reported_unreachable.detach().cpu().tolist()]
            if reported_unreachable is not None
            else [False] * b
        )
        return [
            _failed_outcome(
                case,
                row=r,
                mode=mode,
                method_id=method_id,
                is_reachable=reach_empty[r],
                failure_reason="invalid_trajectory_length",
                rep_ok=rep_ok_empty[r],
                rep_unreach=rep_un_empty[r],
                num_steps=0,
                timing_is_solved=timing_is_solved,
                env_checked=env_checked,
                plan_latency_ms=plan_latency_ms,
                step_p50=step_p50,
                step_p99=step_p99,
            )
            for r in range(b)
        ]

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
    raw_valid_steps_list = [int(v) for v in valid_steps.detach().cpu().tolist()]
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

    start_q_cpu64 = case.start_qpos.detach().to(device="cpu", dtype=torch.float64)
    start_v_cpu64 = case.start_qvel.detach().to(device="cpu", dtype=torch.float64)
    goal_q_cpu = case.goal_qpos.detach().to(device="cpu", dtype=torch.float32)
    goal_p_cpu = case.goal_position.detach().to(device="cpu", dtype=torch.float32)
    goal_quat_cpu = case.goal_quaternion.detach().to(device="cpu", dtype=torch.float32)

    v_lim = torch.tensor(case.limits.velocity_rad_s, dtype=torch.float64)
    a_lim = torch.tensor(case.limits.acceleration_rad_s2, dtype=torch.float64)
    lower = torch.tensor(robot.lower, dtype=torch.float64)
    upper = torch.tensor(robot.upper, dtype=torch.float64)

    outcomes: list[CaseOutcome] = []
    for row in range(b):
        raw_len = raw_valid_steps_list[row]
        rep_ok = rep_ok_list[row]
        rep_unreach = rep_unreach_list[row]
        is_reachable = reachable_list[row]

        if raw_len < 1 or raw_len > max_t:
            outcomes.append(
                _failed_outcome(
                    case,
                    row=row,
                    mode=mode,
                    method_id=method_id,
                    is_reachable=is_reachable,
                    failure_reason="invalid_trajectory_length",
                    rep_ok=rep_ok,
                    rep_unreach=rep_unreach,
                    num_steps=max(0, raw_len),
                    timing_is_solved=timing_is_solved,
                    env_checked=env_checked,
                    plan_latency_ms=plan_latency_ms,
                    step_p50=step_p50,
                    step_p99=step_p99,
                )
            )
            continue

        l_cnt = raw_len
        q_row32 = pos_cpu[row, :l_cnt].to(torch.float32)
        q_row64 = pos_cpu[row, :l_cnt].to(torch.float64)
        dt_row64 = dt_cpu[row, :l_cnt].to(torch.float64)
        if dt_row64.numel() > 0:
            dt_row64 = dt_row64.clone()
            dt_row64[0] = 0.0
        vel_row = vel_cpu[row, :l_cnt] if vel_cpu is not None else None

        finite = bool(
            torch.isfinite(q_row64).all()
            and torch.isfinite(dt_row64).all()
            and (dt_row64 >= 0.0).all()
            and (True if vel_row is None else torch.isfinite(vel_row).all())
        )
        if not finite:
            outcomes.append(
                _failed_outcome(
                    case,
                    row=row,
                    mode=mode,
                    method_id=method_id,
                    is_reachable=is_reachable,
                    failure_reason="nonfinite",
                    rep_ok=rep_ok,
                    rep_unreach=rep_unreach,
                    num_steps=l_cnt,
                    timing_is_solved=timing_is_solved,
                    env_checked=env_checked,
                    plan_latency_ms=plan_latency_ms,
                    step_p50=step_p50,
                    step_p99=step_p99,
                )
            )
            continue

        # Initial boundary condition check: trajectories must start at case.start_qpos (and start_qvel when timed)
        start_q_err = float((q_row64[0] - start_q_cpu64[row]).abs().amax().item())
        start_v_mismatch = (
            timing_is_solved
            and vel_row is not None
            and float(
                (vel_row[0].to(torch.float64) - start_v_cpu64[row]).abs().amax().item()
            )
            > _START_QVEL_TOL_RAD_S
        )
        if start_q_err > _START_QPOS_TOL_RAD or start_v_mismatch:
            outcomes.append(
                _failed_outcome(
                    case,
                    row=row,
                    mode=mode,
                    method_id=method_id,
                    is_reachable=is_reachable,
                    failure_reason="start_state_mismatch",
                    rep_ok=rep_ok,
                    rep_unreach=rep_unreach,
                    num_steps=l_cnt,
                    timing_is_solved=timing_is_solved,
                    env_checked=env_checked,
                    plan_latency_ms=plan_latency_ms,
                    step_p50=step_p50,
                    step_p99=step_p99,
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

        # Unified zero-dt-collapsed kinodynamic derivatives & rest speeds
        (
            dq_clean,
            steps_clean,
            vel_fd,
            vel_clean,
            acc_fd,
            acc_from_vel,
            jerk_fd,
            speeds,
            zero_jump,
        ) = _kinodynamic_derivatives_and_speeds(q_row64, dt_row64, vel_row)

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
                if vel_clean is not None and vel_clean.numel() > 0:
                    rep_v_ratio = float(
                        (vel_clean.abs() / v_lim.unsqueeze(0)).amax().item()
                    )
                    max_vel_ratio = max(max_vel_ratio, rep_v_ratio)

                max_acc_ratio = (
                    float((acc_fd.abs() / a_lim.unsqueeze(0)).amax().item())
                    if acc_fd.numel() > 0
                    else 0.0
                )
                if acc_from_vel is not None and acc_from_vel.numel() > 0:
                    rep_a_ratio = float(
                        (acc_from_vel.abs() / a_lim.unsqueeze(0)).amax().item()
                    )
                    max_acc_ratio = max(max_acc_ratio, rep_a_ratio)
                seg_a_req = _segment_min_required_acceleration(
                    dq_clean,
                    steps_clean,
                    vel_clean,
                    start_v_cpu64[row],
                    v_lim * (1.0 + tol.limit_rel_tol),
                )
                if seg_a_req.numel() > 0:
                    seg_a_ratio = float((seg_a_req / a_lim.unsqueeze(0)).amax().item())
                    max_acc_ratio = max(max_acc_ratio, seg_a_ratio)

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
        final_speed = float(speeds[-1].item())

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
            p_lim = tol.position_m if stop_req else tol.pass_through_position_m
            r_lim = (
                tol.orientation_rad if stop_req else tol.pass_through_orientation_rad
            )
            j_lim = tol.joint_rad if stop_req else tol.pass_through_joint_rad
            sat = torch.ones((l_cnt,), dtype=torch.bool)
            if p_err is not None:
                sat &= p_err <= p_lim
            if r_err is not None:
                sat &= r_err <= r_lim
            if j_err is not None:
                sat &= j_err <= j_lim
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

        last_stop = case.goal_stop_required[k_last]
        last_p_lim = tol.position_m if last_stop else tol.pass_through_position_m
        last_r_lim = (
            tol.orientation_rad if last_stop else tol.pass_through_orientation_rad
        )
        last_j_lim = tol.joint_rad if last_stop else tol.pass_through_joint_rad
        terminal_geom_ok = True
        if p_last is not None:
            terminal_geom_ok = terminal_geom_ok and bool(
                (p_last[0] <= last_p_lim).item()
            )
        if r_last is not None:
            terminal_geom_ok = terminal_geom_ok and bool(
                (r_last[0] <= last_r_lim).item()
            )
        if j_last is not None:
            terminal_geom_ok = terminal_geom_ok and bool(
                (j_last[0] <= last_j_lim).item()
            )
        terminal_speed_ok = (
            (not timing_is_solved)
            or (not case.goal_stop_required[k_last])
            or (final_speed <= tol.stop_velocity_rad_s)
        )
        terminal_held = is_reachable and terminal_geom_ok and terminal_speed_ok

        # Active post-arrival hold audit
        hold_checked = (
            (mode == "online") and (case.hold_duration_s > 0.0) and is_reachable
        )
        hold_stable: bool | None = None
        hold_max_speed: float | None = None
        hold_max_drift_mm: float | None = None
        hold_max_pos_mm = hold_max_rot_deg = hold_max_joint_rad = None
        duration_covered = False
        if hold_checked:
            comp_idx = (
                first_comp_list[row]
                if first_comp_list is not None and first_comp_list[row] >= 0
                else (arrival_indices[-1] if goals_reached and arrival_indices else -1)
            )
            has_completion = comp_idx >= 0
            if not has_completion and completed_count == len(active_goal_indices) - 1:
                # A looser tier can hold without ever reaching the suite tolerance.
                # Require a full terminal window after all preceding waypoints.
                elapsed = dt_row64.cumsum(0)
                latest_start = elapsed[-1] - case.hold_duration_s + 1e-5
                comp_idx = (
                    int(torch.searchsorted(elapsed, latest_start, right=True)) - 1
                )
                if comp_idx < search_from:
                    comp_idx = -1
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
                    peak_pos = p_win.amax()
                    hold_max_pos_mm = float(peak_pos) * 1e3
                    geom_all = geom_all and bool(peak_pos <= tol.position_m)
                if r_win is not None:
                    peak_rot = r_win.amax()
                    hold_max_rot_deg = float(peak_rot) * _RAD_TO_DEG
                    geom_all = geom_all and bool(peak_rot <= tol.orientation_rad)
                if j_win is not None:
                    peak_joint = j_win.amax()
                    hold_max_joint_rad = float(peak_joint)
                    geom_all = geom_all and bool(peak_joint <= tol.joint_rad)
                held_duration_s = float(dt_row64[comp_idx + 1 :].sum().item())
                duration_covered = (held_duration_s + 1e-5) >= float(
                    case.hold_duration_s
                )
                hold_stable = (
                    has_completion
                    and duration_covered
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
                hold_duration_covered=duration_covered,
                hold_max_pos_err_mm=hold_max_pos_mm,
                hold_max_rot_err_deg=hold_max_rot_deg,
                hold_max_joint_err_rad=hold_max_joint_rad,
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
                env_collision_checked=env_checked,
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
