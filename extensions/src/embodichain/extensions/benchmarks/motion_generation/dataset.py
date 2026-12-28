# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Deterministic static dataset generator and SHA-verified .safetensors corpus I/O."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any

from safetensors.torch import load_file, save_file
import torch

from .collision import (
    evaluate_config_clearances,
    sweep_segments_collision_free,
)
from .config import (
    SuiteSpec,
    TrackSpec,
    default_steps_per_goal_for_robot,
    parse_scene_spec,
    stable_config_sha256,
)
from .contracts import (
    GoalModality,
    MotionCase,
    MotionLimitSpec,
    SceneSpec,
    ToleranceSpec,
)
from .robots import BenchmarkRobot, BenchmarkRobotKinematics, resolve_benchmark_robot

__all__ = [
    "ensure_suite_corpus",
    "generate_suite_cases",
    "load_corpus",
    "save_corpus",
]

_CORPUS_SCHEMA_VERSION = 2
_CLEARANCE_MARGIN_M = 0.01  # 10 mm clearance margin for sampled starts and witnesses
_MIN_PATH_CLEARANCE_M = 0.005  # 5 mm swept segment clearance margin
_MIN_GOAL_DISPLACEMENT_RAD = (
    0.05  # minimum non-trivial joint displacement (> 5x joint_rad)
)
_MIXED_MODALITY_CYCLE: tuple[GoalModality, ...] = (
    "position",
    "pose",
    "joint",
    "orientation",
)


def _derived_seed(base_seed: int, *parts: object) -> int:
    tag = ":".join([str(base_seed), *(str(p) for p in parts)]).encode("utf-8")
    digest = hashlib.sha256(tag).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


def _resolve_goal_modalities(
    modality: str,
    num_goals: int,
    *,
    batch_index: int = 0,
) -> tuple[GoalModality, ...]:
    """Expand a single modality or ``'mixed'`` token into a length-``K`` modality tuple."""
    if modality == "mixed":
        return tuple(
            _MIXED_MODALITY_CYCLE[(batch_index + idx) % len(_MIXED_MODALITY_CYCLE)]
            for idx in range(num_goals)
        )
    return (modality,) * num_goals  # type: ignore[return-value]


def _trapezoidal_min_time_s(
    q_from: torch.Tensor,  # (N, D)
    q_to: torch.Tensor,  # (N, D)
    v_max: torch.Tensor,  # (D,)
    a_max: torch.Tensor,  # (D,)
) -> torch.Tensor:
    """Exact per-row 1D rest-to-rest trapezoidal minimum duration [s] across all joints."""
    dq = (q_to - q_from).abs()
    v = v_max.unsqueeze(0)
    a = a_max.unsqueeze(0)
    d_switch = (v * v) / a
    tri_t = 2.0 * torch.sqrt((dq / a).clamp_min(0.0))
    trap_t = (dq / v) + (v / a)
    t_joint = torch.where(dq <= d_switch, tri_t, trap_t)
    return t_joint.amax(dim=-1)


def _nominal_segment_time_budget_s(robot: BenchmarkRobot) -> float:
    """Robot-intrinsic feasible segment time cap (<= 75% of nominal per-goal step horizon)."""
    nom_steps = default_steps_per_goal_for_robot(robot)
    return 0.75 * float(nom_steps) * float(robot.control_dt_s)


def _sampling_clearances(
    tolerances: ToleranceSpec,
) -> tuple[float, float, float, float]:
    """Return ``(end_self_m, end_env_m, path_self_m, path_env_m)`` honoring suite tolerances."""
    req_self = float(tolerances.min_self_clearance_m)
    req_env = float(tolerances.min_env_clearance_m)
    end_self = max(_CLEARANCE_MARGIN_M, req_self + 0.002)
    end_env = max(_CLEARANCE_MARGIN_M, req_env + 0.002)
    path_self = max(_MIN_PATH_CLEARANCE_M, req_self + 0.001)
    path_env = max(_MIN_PATH_CLEARANCE_M, req_env + 0.001)
    return end_self, end_env, path_self, path_env


def _sample_collision_free_qpos(
    kin: BenchmarkRobotKinematics,
    count: int,
    gen: torch.Generator,
    *,
    stratum: str = "interior",
    scene: SceneSpec | None = None,
    min_self_clearance_m: float = _CLEARANCE_MARGIN_M,
    min_env_clearance_m: float = _CLEARANCE_MARGIN_M,
) -> torch.Tensor:
    """Sample ``(count, D)`` joint configurations certified free of self & scene collision."""
    dof = kin.robot.dof
    low = kin.lower.cpu()
    high = kin.upper.cpu()
    span = high - low

    accepted: list[torch.Tensor] = []
    collected = 0
    chunk = max(16, count * 4)

    for _ in range(64):
        u = torch.rand((chunk, dof), generator=gen, dtype=torch.float32)
        if stratum == "near_limit":
            # middle 80% on peer joints, 1%..4% from either limit on one chosen joint
            q = low + (0.10 + 0.80 * u) * span
            j_choice = torch.randint(0, dof, (chunk,), generator=gen)
            side = torch.randint(0, 2, (chunk,), generator=gen)
            margin_frac = 0.01 + 0.03 * torch.rand((chunk,), generator=gen)
            low_sel = low.index_select(0, j_choice)
            high_sel = high.index_select(0, j_choice)
            span_sel = span.index_select(0, j_choice)
            edge_val = torch.where(
                side == 0,
                low_sel + margin_frac * span_sel,
                high_sel - margin_frac * span_sel,
            )
            q.scatter_(1, j_choice.unsqueeze(1), edge_val.unsqueeze(1))
        else:
            # interior middle 84% (8% margin on each side)
            q = low + (0.08 + 0.84 * u) * span

        self_c, env_c = evaluate_config_clearances(kin, q, scene=scene)
        ok = self_c >= min_self_clearance_m
        if env_c is not None:
            ok &= env_c >= min_env_clearance_m
        if bool(ok.any().item()):
            good = q[ok]
            accepted.append(good)
            collected += good.shape[0]
            if collected >= count:
                return torch.cat(accepted, dim=0)[:count].contiguous()

    raise RuntimeError(
        f"Could not sample {count} collision-free configurations for {kin.robot.robot_id} "
        f"(stratum={stratum!r}, collected={collected})"
    )


def _segment_valid(
    kin: BenchmarkRobotKinematics,
    q_from: torch.Tensor,
    q_to: torch.Tensor,
    *,
    v_nom: torch.Tensor,
    a_nom: torch.Tensor,
    max_segment_time_s: float,
    min_displacement_rad: float,
    scene: SceneSpec | None,
    end_self_clearance_m: float = _CLEARANCE_MARGIN_M,
    end_env_clearance_m: float = _CLEARANCE_MARGIN_M,
    path_self_clearance_m: float = _MIN_PATH_CLEARANCE_M,
    path_env_clearance_m: float = _MIN_PATH_CLEARANCE_M,
    check_endpoint: bool = True,
) -> torch.Tensor:
    """Verify non-degeneracy, kinodynamic time budget, endpoint margin, and adaptive swept clearance."""
    disp_ok = (q_to - q_from).abs().amax(dim=-1) >= min_displacement_rad
    time_ok = _trapezoidal_min_time_s(q_from, q_to, v_nom, a_nom) <= max_segment_time_s
    pre_ok = disp_ok & time_ok
    if not bool(pre_ok.any().item()):
        return pre_ok

    sub_idx = pre_ok.nonzero(as_tuple=False).squeeze(-1)
    a_sub = q_from.index_select(0, sub_idx)
    b_sub = q_to.index_select(0, sub_idx)
    if check_endpoint:
        sc_end, ec_end = evaluate_config_clearances(kin, b_sub, scene=scene)
        end_ok = sc_end >= end_self_clearance_m
        if ec_end is not None:
            end_ok &= ec_end >= end_env_clearance_m
    else:
        end_ok = torch.ones((sub_idx.numel(),), dtype=torch.bool, device=kin.device)
    sweep_ok = sweep_segments_collision_free(
        kin,
        a_sub,
        b_sub,
        scene=scene,
        min_clearance_m=path_self_clearance_m,
        min_env_clearance_m=path_env_clearance_m,
    )
    out = torch.zeros_like(pre_ok)
    out.index_copy_(0, sub_idx, end_ok & sweep_ok)
    return out


def _try_sample_connected_next_qpos(
    kin: BenchmarkRobotKinematics,
    prev_q: torch.Tensor,  # (N, D)
    gen: torch.Generator,
    *,
    v_nom: torch.Tensor,
    a_nom: torch.Tensor,
    max_segment_time_s: float,
    min_displacement_rad: float,
    max_step_rad: float | None = None,
    scene: SceneSpec | None = None,
    end_self_clearance_m: float = _CLEARANCE_MARGIN_M,
    end_env_clearance_m: float = _CLEARANCE_MARGIN_M,
    path_self_clearance_m: float = _MIN_PATH_CLEARANCE_M,
    path_env_clearance_m: float = _MIN_PATH_CLEARANCE_M,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attempt to sample non-degenerate, time-feasible, swept-collision-free targets from ``prev_q``."""
    n, dof = prev_q.shape
    low = kin.lower.cpu()
    high = kin.upper.cpu()
    span = high - low
    chosen = prev_q.clone()
    found = torch.zeros((n,), dtype=torch.bool)
    wide = span > (2.0 * 3.14159265 + 0.1)

    for _ in range(24):
        need_idx = (~found).nonzero(as_tuple=False).squeeze(-1)
        if need_idx.numel() == 0:
            return chosen, found
        m = int(need_idx.numel())
        anchor = prev_q.index_select(0, need_idx)
        if max_step_rad is not None:
            delta = (torch.rand((m, dof), generator=gen) - 0.5) * (2.0 * max_step_rad)
            cand = (anchor + delta).clamp(low + 0.04 * span, high - 0.04 * span)
        else:
            cand = _sample_collision_free_qpos(
                kin,
                m,
                gen,
                stratum="interior",
                scene=scene,
                min_self_clearance_m=end_self_clearance_m,
                min_env_clearance_m=end_env_clearance_m,
            )
            if bool(wide.any().item()):
                diff = (cand - anchor).clamp(-2.6, 2.6)
                cand_bounded = (anchor + diff).clamp(
                    low + 0.05 * span, high - 0.05 * span
                )
                cand = torch.where(wide.unsqueeze(0), cand_bounded, cand)

        ok = _segment_valid(
            kin,
            anchor,
            cand,
            v_nom=v_nom,
            a_nom=a_nom,
            max_segment_time_s=max_segment_time_s,
            min_displacement_rad=min_displacement_rad,
            scene=scene,
            end_self_clearance_m=end_self_clearance_m,
            end_env_clearance_m=end_env_clearance_m,
            path_self_clearance_m=path_self_clearance_m,
            path_env_clearance_m=path_env_clearance_m,
            check_endpoint=(max_step_rad is not None or bool(wide.any().item())),
        )
        if bool(ok.any().item()):
            good_rows = need_idx[ok]
            chosen.index_copy_(0, good_rows, cand[ok])
            found.index_fill_(0, good_rows, True)

    # Local fallback with moderate displacement (>= min_displacement_rad)
    for radius in (1.0, 0.45):
        need_idx = (~found).nonzero(as_tuple=False).squeeze(-1)
        if need_idx.numel() == 0:
            return chosen, found
        for _ in range(10):
            need_idx = (~found).nonzero(as_tuple=False).squeeze(-1)
            if need_idx.numel() == 0:
                break
            m = int(need_idx.numel())
            anchor = prev_q.index_select(0, need_idx)
            delta = (torch.rand((m, dof), generator=gen) - 0.5) * (2.0 * radius)
            cand = (anchor + delta).clamp(low + 0.03 * span, high - 0.03 * span)
            ok = _segment_valid(
                kin,
                anchor,
                cand,
                v_nom=v_nom,
                a_nom=a_nom,
                max_segment_time_s=max_segment_time_s,
                min_displacement_rad=min_displacement_rad,
                scene=scene,
                end_self_clearance_m=end_self_clearance_m,
                end_env_clearance_m=end_env_clearance_m,
                path_self_clearance_m=path_self_clearance_m,
                path_env_clearance_m=path_env_clearance_m,
            )
            if bool(ok.any().item()):
                good_rows = need_idx[ok]
                chosen.index_copy_(0, good_rows, cand[ok])
                found.index_fill_(0, good_rows, True)

    return chosen, found


def _sample_verified_start_and_goals(
    kin: BenchmarkRobotKinematics,
    batch_size: int,
    num_goals: int,
    gen: torch.Generator,
    *,
    start_stratum: str,
    goal_stratum: str,
    tolerances: ToleranceSpec,
    scene: SceneSpec | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample ``(start_q, goal_q, goal_p, goal_quat)`` with 100% verified witness chains (no silent fallback)."""
    robot = kin.robot
    dof = robot.dof
    v_nom = torch.tensor(robot.velocity_limit_rad_s, dtype=torch.float32)
    a_nom = torch.tensor(robot.acceleration_limit_rad_s2, dtype=torch.float32)
    max_seg_s = _nominal_segment_time_budget_s(robot)
    min_disp = max(_MIN_GOAL_DISPLACEMENT_RAD, 5.0 * float(tolerances.joint_rad))
    step_cap = 0.22 if (goal_stratum == "short_approach" and num_goals >= 2) else None
    if step_cap is not None:
        min_disp = min(min_disp, 0.5 * step_cap)
    end_self_m, end_env_m, path_self_m, path_env_m = _sampling_clearances(tolerances)

    final_start = torch.empty((batch_size, dof), dtype=torch.float32)
    final_goals = torch.empty((batch_size, num_goals, dof), dtype=torch.float32)
    solved = torch.zeros((batch_size,), dtype=torch.bool)

    for _ in range(16):
        need_rows = (~solved).nonzero(as_tuple=False).squeeze(-1)
        if need_rows.numel() == 0:
            break
        m = int(need_rows.numel())
        cand_start = _sample_collision_free_qpos(
            kin,
            m,
            gen,
            stratum=start_stratum,
            scene=scene,
            min_self_clearance_m=end_self_m,
            min_env_clearance_m=end_env_m,
        )
        cur = cand_start
        chain_waypoints: list[torch.Tensor] = []
        chain_ok = torch.ones((m,), dtype=torch.bool)
        for _ in range(num_goals):
            nxt, step_ok = _try_sample_connected_next_qpos(
                kin,
                cur,
                gen,
                v_nom=v_nom,
                a_nom=a_nom,
                max_segment_time_s=max_seg_s,
                min_displacement_rad=min_disp,
                max_step_rad=step_cap,
                scene=scene,
                end_self_clearance_m=end_self_m,
                end_env_clearance_m=end_env_m,
                path_self_clearance_m=path_self_m,
                path_env_clearance_m=path_env_m,
            )
            chain_waypoints.append(nxt)
            chain_ok &= step_ok
            cur = nxt

        if bool(chain_ok.any().item()):
            good_local = chain_ok.nonzero(as_tuple=False).squeeze(-1)
            good_dest = need_rows.index_select(0, good_local)
            stacked = torch.stack(chain_waypoints, dim=1).index_select(0, good_local)
            final_start.index_copy_(
                0, good_dest, cand_start.index_select(0, good_local)
            )
            final_goals.index_copy_(0, good_dest, stacked)
            solved.index_fill_(0, good_dest, True)

    if not bool(solved.all().item()):
        failed = int((~solved).sum().item())
        raise RuntimeError(
            f"Failed to synthesize non-degenerate collision-free goal chain for {robot.robot_id} "
            f"(start_stratum={start_stratum!r}, goal_stratum={goal_stratum!r}, "
            f"num_goals={num_goals}, unsolved_rows={failed}/{batch_size})"
        )

    # Post-condition invariant: no stage may collapse onto its predecessor
    prev_ref = final_start
    for k_i in range(num_goals):
        seg_disp = (final_goals[:, k_i] - prev_ref).abs().amax(dim=-1)
        if bool((seg_disp < min_disp - 1e-6).any().item()):
            raise RuntimeError(
                "Degenerate zero-displacement goal detected after synthesis"
            )
        prev_ref = final_goals[:, k_i]

    fk = kin.forward(final_goals)
    return (
        final_start.contiguous(),
        final_goals.contiguous(),
        fk.tcp_position.contiguous(),
        fk.tcp_quaternion.contiguous(),
    )


def _generate_track_cases(
    suite: SuiteSpec,
    track: TrackSpec,
    robot: BenchmarkRobot,
    kin: BenchmarkRobotKinematics,
    nominal_limits: MotionLimitSpec,
) -> list[MotionCase]:
    cases: list[MotionCase] = []
    b = track.batch_size
    dof = robot.dof
    end_self_m, end_env_m, _, _ = _sampling_clearances(suite.tolerances)

    if track.kind in ("reaching", "multi_waypoint"):
        for k in track.goal_counts:
            for modality in track.modalities:
                for stratum in track.strata:
                    for b_idx in range(track.batches_per_stratum):
                        seed = _derived_seed(
                            suite.seed, track.id, k, modality, stratum, b_idx
                        )
                        gen = torch.Generator(device="cpu").manual_seed(seed)
                        start_stratum = (
                            "near_limit" if stratum == "near_limit" else "interior"
                        )
                        start_q, goal_q, goal_p, goal_quat = (
                            _sample_verified_start_and_goals(
                                kin,
                                b,
                                k,
                                gen,
                                start_stratum=start_stratum,
                                goal_stratum=stratum,
                                tolerances=suite.tolerances,
                                scene=track.scene,
                            )
                        )
                        # Fine short_approach sequences test intermediate keyframe stops alongside
                        # interior continuous fly-by sequences.
                        stop_all = (
                            track.stop_at_waypoints
                            or k == 1
                            or stratum == "short_approach"
                        )
                        stop_flags = (
                            (True,) * k if stop_all else (*((False,) * (k - 1)), True)
                        )
                        goal_mods = _resolve_goal_modalities(
                            modality, k, batch_index=b_idx
                        )
                        cid = f"{track.id}:{modality}:k{k}:{stratum}:b{b_idx}"
                        cases.append(
                            MotionCase(
                                case_id=cid,
                                robot_id=robot.robot_id,
                                track=track.id,
                                stratum=stratum,
                                seed=seed,
                                batch_size=b,
                                num_goals=k,
                                start_qpos=start_q,
                                start_qvel=torch.zeros_like(start_q),
                                goal_modalities=goal_mods,
                                goal_qpos=goal_q,
                                goal_position=goal_p,
                                goal_quaternion=goal_quat,
                                goal_stop_required=stop_flags,
                                reachable=torch.ones((b,), dtype=torch.bool),
                                limits=nominal_limits,
                                tolerances=suite.tolerances,
                                scene=track.scene,
                            )
                        )
        return cases

    if track.kind == "tight_limits":
        # Paired evaluation: reuse identical (start_q, goals) across every limit budget!
        for k in track.goal_counts:
            for modality in track.modalities:
                for b_idx in range(track.batches_per_stratum):
                    seed = _derived_seed(suite.seed, track.id, k, modality, b_idx)
                    gen = torch.Generator(device="cpu").manual_seed(seed)
                    start_q, goal_q, goal_p, goal_quat = (
                        _sample_verified_start_and_goals(
                            kin,
                            b,
                            k,
                            gen,
                            start_stratum="interior",
                            goal_stratum="interior",
                            tolerances=suite.tolerances,
                            scene=track.scene,
                        )
                    )
                    stop_flags = (*((False,) * (k - 1)), True)
                    goal_mods = _resolve_goal_modalities(modality, k, batch_index=b_idx)
                    limit_variants: list[MotionLimitSpec] = [
                        nominal_limits.scaled(
                            scale,
                            tag=(
                                "nominal"
                                if abs(scale - 1.0) < 1e-9
                                else f"tight_{scale:g}x"
                            ),
                        )
                        for scale in track.limit_scales
                    ]
                    if track.include_single_joint_tight:
                        bottleneck_j = b_idx % dof
                        limit_variants.append(
                            nominal_limits.scaled(
                                min(track.limit_scales),
                                tag=f"single_joint_j{bottleneck_j}_{min(track.limit_scales):g}x",
                                joint_index=bottleneck_j,
                            )
                        )
                    for lim in limit_variants:
                        cid = f"{track.id}:{modality}:k{k}:{lim.scale_tag}:b{b_idx}"
                        cases.append(
                            MotionCase(
                                case_id=cid,
                                robot_id=robot.robot_id,
                                track=track.id,
                                stratum=lim.scale_tag,
                                seed=seed,
                                batch_size=b,
                                num_goals=k,
                                start_qpos=start_q.clone(),
                                start_qvel=torch.zeros_like(start_q),
                                goal_modalities=goal_mods,
                                goal_qpos=goal_q.clone(),
                                goal_position=goal_p.clone(),
                                goal_quaternion=goal_quat.clone(),
                                goal_stop_required=stop_flags,
                                reachable=torch.ones((b,), dtype=torch.bool),
                                limits=lim,
                                tolerances=suite.tolerances,
                                scene=track.scene,
                            )
                        )
        return cases

    if track.kind == "hold_stability":
        hold_s = track.hold_duration_s if track.hold_duration_s > 0.0 else 2.0
        for modality in track.modalities:
            goal_mods = _resolve_goal_modalities(modality, 1)
            for stratum in track.strata:
                for b_idx in range(track.batches_per_stratum):
                    seed = _derived_seed(suite.seed, track.id, modality, stratum, b_idx)
                    gen = torch.Generator(device="cpu").manual_seed(seed)
                    if stratum == "start_at_goal":
                        start_q = _sample_collision_free_qpos(
                            kin,
                            b,
                            gen,
                            stratum="interior",
                            scene=track.scene,
                            min_self_clearance_m=end_self_m,
                            min_env_clearance_m=end_env_m,
                        )
                        goal_q = start_q.unsqueeze(1).clone()
                        fk = kin.forward(goal_q)
                        goal_p = fk.tcp_position.contiguous()
                        goal_quat = fk.tcp_quaternion.contiguous()
                    else:
                        start_q, goal_q, goal_p, goal_quat = (
                            _sample_verified_start_and_goals(
                                kin,
                                b,
                                1,
                                gen,
                                start_stratum="interior",
                                goal_stratum="interior",
                                tolerances=suite.tolerances,
                                scene=track.scene,
                            )
                        )
                    cid = f"{track.id}:{modality}:{stratum}:b{b_idx}"
                    cases.append(
                        MotionCase(
                            case_id=cid,
                            robot_id=robot.robot_id,
                            track=track.id,
                            stratum=stratum,
                            seed=seed,
                            batch_size=b,
                            num_goals=1,
                            start_qpos=start_q,
                            start_qvel=torch.zeros_like(start_q),
                            goal_modalities=goal_mods,
                            goal_qpos=goal_q,
                            goal_position=goal_p,
                            goal_quaternion=goal_quat,
                            goal_stop_required=(True,),
                            reachable=torch.ones((b,), dtype=torch.bool),
                            limits=nominal_limits,
                            tolerances=suite.tolerances,
                            hold_duration_s=hold_s,
                            scene=track.scene,
                        )
                    )
        return cases

    if track.kind == "dynamic_switch":
        sw_step = track.switch_step if track.switch_step is not None else 8
        for modality in track.modalities:
            for b_idx in range(track.batches_per_stratum):
                seed = _derived_seed(suite.seed, track.id, modality, b_idx)
                gen = torch.Generator(device="cpu").manual_seed(seed)
                start_q, goal_q, goal_p, goal_quat = _sample_verified_start_and_goals(
                    kin,
                    b,
                    2,
                    gen,
                    start_stratum="interior",
                    goal_stratum="interior",
                    tolerances=suite.tolerances,
                    scene=track.scene,
                )
                goal_mods = _resolve_goal_modalities(modality, 2, batch_index=b_idx)
                cid = f"{track.id}:{modality}:sw{sw_step}:b{b_idx}"
                cases.append(
                    MotionCase(
                        case_id=cid,
                        robot_id=robot.robot_id,
                        track=track.id,
                        stratum=f"switch_step_{sw_step}",
                        seed=seed,
                        batch_size=b,
                        num_goals=2,
                        start_qpos=start_q,
                        start_qvel=torch.zeros_like(start_q),
                        goal_modalities=goal_mods,
                        goal_qpos=goal_q,
                        goal_position=goal_p,
                        goal_quaternion=goal_quat,
                        goal_stop_required=(False, True),
                        reachable=torch.ones((b,), dtype=torch.bool),
                        limits=nominal_limits,
                        tolerances=suite.tolerances,
                        switch_step=sw_step,
                        scene=track.scene,
                    )
                )
        return cases

    if track.kind == "unreachable":
        # Geometrically certified out-of-envelope Cartesian positions
        for modality in track.modalities:
            if modality == "joint":
                continue
            for b_idx in range(track.batches_per_stratum):
                seed = _derived_seed(suite.seed, track.id, modality, b_idx)
                gen = torch.Generator(device="cpu").manual_seed(seed)
                start_q = _sample_collision_free_qpos(
                    kin,
                    b,
                    gen,
                    stratum="interior",
                    scene=track.scene,
                    min_self_clearance_m=end_self_m,
                    min_env_clearance_m=end_env_m,
                )
                fk_start = kin.forward(start_q)
                dirs = torch.randn((b, 3), generator=gen, dtype=torch.float32)
                dirs[:, 2] = dirs[:, 2].abs() + 0.25
                dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                out_radius = robot.reach_radius_bound_m + 0.30
                goal_p = (dirs * out_radius).unsqueeze(1)
                goal_quat = fk_start.tcp_quaternion.unsqueeze(1).clone()
                goal_q = torch.full((b, 1, dof), float("nan"), dtype=torch.float32)
                use_mod: GoalModality = (
                    "pose" if modality in ("orientation", "mixed") else modality  # type: ignore[assignment]
                )
                cid = f"{track.id}:{modality}:out_of_reach:b{b_idx}"
                cases.append(
                    MotionCase(
                        case_id=cid,
                        robot_id=robot.robot_id,
                        track=track.id,
                        stratum="out_of_reach",
                        seed=seed,
                        batch_size=b,
                        num_goals=1,
                        start_qpos=start_q,
                        start_qvel=torch.zeros_like(start_q),
                        goal_modalities=(use_mod,),
                        goal_qpos=goal_q,
                        goal_position=goal_p,
                        goal_quaternion=goal_quat,
                        goal_stop_required=(True,),
                        reachable=torch.zeros((b,), dtype=torch.bool),
                        limits=nominal_limits,
                        tolerances=suite.tolerances,
                        scene=track.scene,
                    )
                )
        return cases

    raise ValueError(f"Unsupported track kind: {track.kind!r}")


def generate_suite_cases(suite: SuiteSpec) -> list[MotionCase]:
    """Deterministically generate all static ``MotionCase`` batches for ``suite``."""
    robot = resolve_benchmark_robot(suite.robot_id)
    kin = robot.kinematics(device="cpu", dtype=torch.float32)
    nominal_limits = MotionLimitSpec(
        velocity_rad_s=robot.velocity_limit_rad_s,
        acceleration_rad_s2=robot.acceleration_limit_rad_s2,
        scale_tag="nominal",
    )
    all_cases: list[MotionCase] = []
    for track in suite.tracks:
        all_cases.extend(
            _generate_track_cases(suite, track, robot, kin, nominal_limits)
        )
    return all_cases


def _sha256_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _compute_corpus_sha256(
    *,
    schema_version: int,
    suite_corpus_sha256: str,
    safetensors_sha256: str,
    records: Sequence[Any],
) -> str:
    return stable_config_sha256(
        {
            "schema_version": schema_version,
            "suite_corpus_sha256": suite_corpus_sha256,
            "safetensors_sha256": safetensors_sha256,
            "records": list(records),
        }
    )


def save_corpus(
    cases: Sequence[MotionCase],
    directory: Path,
    *,
    suite: SuiteSpec | None = None,
) -> dict[str, Any]:
    """Persist ``cases`` as ``cases.safetensors`` + ``manifest.json``."""
    directory.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    records: list[dict[str, Any]] = []

    for idx, case in enumerate(cases):
        prefix = f"c{idx:04d}"
        tensors[f"{prefix}.start_qpos"] = case.start_qpos.detach().cpu().contiguous()
        tensors[f"{prefix}.start_qvel"] = case.start_qvel.detach().cpu().contiguous()
        tensors[f"{prefix}.goal_qpos"] = case.goal_qpos.detach().cpu().contiguous()
        tensors[f"{prefix}.goal_position"] = (
            case.goal_position.detach().cpu().contiguous()
        )
        tensors[f"{prefix}.goal_quaternion"] = (
            case.goal_quaternion.detach().cpu().contiguous()
        )
        tensors[f"{prefix}.reachable"] = case.reachable.detach().cpu().contiguous()
        records.append(
            {
                "prefix": prefix,
                "case_id": case.case_id,
                "robot_id": case.robot_id,
                "track": case.track,
                "stratum": case.stratum,
                "seed": case.seed,
                "batch_size": case.batch_size,
                "num_goals": case.num_goals,
                "goal_modalities": list(case.goal_modalities),
                "goal_stop_required": list(case.goal_stop_required),
                "limits": asdict(case.limits),
                "tolerances": asdict(case.tolerances),
                "hold_duration_s": case.hold_duration_s,
                "switch_step": case.switch_step,
                "scene": asdict(case.scene) if case.scene is not None else None,
            }
        )

    tensor_path = directory / "cases.safetensors"
    save_file(tensors, str(tensor_path))
    safetensors_sha = _sha256_bytes(tensor_path)
    suite_sha = suite.corpus_sha256 if suite is not None else ""

    manifest: dict[str, Any] = {
        "schema_version": _CORPUS_SCHEMA_VERSION,
        "suite_name": suite.name if suite is not None else "custom",
        "robot_id": (
            suite.robot_id
            if suite is not None
            else (cases[0].robot_id if cases else "unknown")
        ),
        "suite_corpus_sha256": suite_sha,
        "safetensors_sha256": safetensors_sha,
        "num_cases": len(cases),
        "total_rows": sum(c.batch_size for c in cases),
        "cases": records,
    }
    manifest["corpus_sha256"] = _compute_corpus_sha256(
        schema_version=_CORPUS_SCHEMA_VERSION,
        suite_corpus_sha256=suite_sha,
        safetensors_sha256=safetensors_sha,
        records=records,
    )
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def load_corpus(directory: Path) -> tuple[list[MotionCase], dict[str, Any]]:
    """Read and verify a persisted ``cases.safetensors`` + ``manifest.json`` corpus."""
    manifest_path = directory / "manifest.json"
    tensor_path = directory / "cases.safetensors"
    if not manifest_path.is_file() or not tensor_path.is_file():
        raise FileNotFoundError(
            f"Corpus missing manifest.json or cases.safetensors in {directory}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema_ver = manifest.get("schema_version")
    if schema_ver != _CORPUS_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported corpus schema_version: {schema_ver!r} (expected {_CORPUS_SCHEMA_VERSION})"
        )
    actual_sha = _sha256_bytes(tensor_path)
    if actual_sha != manifest.get("safetensors_sha256"):
        raise ValueError(f"Corpus cases.safetensors SHA-256 mismatch in {directory}")

    records = manifest.get("cases")
    if not isinstance(records, list):
        raise ValueError(f"Corpus manifest in {directory} has invalid 'cases' list")
    expected_corpus_sha = _compute_corpus_sha256(
        schema_version=schema_ver,
        suite_corpus_sha256=str(manifest.get("suite_corpus_sha256", "")),
        safetensors_sha256=actual_sha,
        records=records,
    )
    if expected_corpus_sha != manifest.get("corpus_sha256"):
        raise ValueError(f"Corpus manifest metadata SHA-256 mismatch in {directory}")

    tensors = load_file(str(tensor_path), device="cpu")
    cases: list[MotionCase] = []
    for rec in records:
        p = rec["prefix"]
        cases.append(
            MotionCase(
                case_id=str(rec["case_id"]),
                robot_id=str(rec["robot_id"]),
                track=str(rec["track"]),
                stratum=str(rec["stratum"]),
                seed=int(rec["seed"]),
                batch_size=int(rec["batch_size"]),
                num_goals=int(rec["num_goals"]),
                start_qpos=tensors[f"{p}.start_qpos"],
                start_qvel=tensors[f"{p}.start_qvel"],
                goal_modalities=tuple(rec["goal_modalities"]),
                goal_qpos=tensors[f"{p}.goal_qpos"],
                goal_position=tensors[f"{p}.goal_position"],
                goal_quaternion=tensors[f"{p}.goal_quaternion"],
                goal_stop_required=tuple(bool(v) for v in rec["goal_stop_required"]),
                reachable=tensors[f"{p}.reachable"],
                limits=MotionLimitSpec(
                    velocity_rad_s=tuple(rec["limits"]["velocity_rad_s"]),
                    acceleration_rad_s2=tuple(rec["limits"]["acceleration_rad_s2"]),
                    jerk_rad_s3=(
                        tuple(rec["limits"]["jerk_rad_s3"])
                        if rec["limits"].get("jerk_rad_s3") is not None
                        else None
                    ),
                    scale_tag=str(rec["limits"]["scale_tag"]),
                ),
                tolerances=ToleranceSpec(**rec["tolerances"]),
                hold_duration_s=float(rec["hold_duration_s"]),
                switch_step=rec["switch_step"],
                scene=parse_scene_spec(rec.get("scene")),
            )
        )
    if manifest.get("num_cases") != len(cases) or manifest.get("total_rows") != sum(
        c.batch_size for c in cases
    ):
        raise ValueError(f"Corpus manifest row count mismatch in {directory}")
    return cases, manifest


def ensure_suite_corpus(
    suite: SuiteSpec,
    corpus_root: Path,
) -> tuple[list[MotionCase], dict[str, Any], Path]:
    """Load cached static corpus if valid, otherwise generate and freeze once."""
    suite_dir = (
        corpus_root
        / suite.name
        / f"v{_CORPUS_SCHEMA_VERSION}_{suite.corpus_sha256[:16]}"
    )
    if (suite_dir / "manifest.json").is_file() and (
        suite_dir / "cases.safetensors"
    ).is_file():
        cases, manifest = load_corpus(suite_dir)
        if manifest.get("suite_corpus_sha256") != suite.corpus_sha256:
            raise ValueError(
                f"Cached corpus suite_corpus_sha256 mismatch in {suite_dir}"
            )
        return cases, manifest, suite_dir
    cases = generate_suite_cases(suite)
    manifest = save_corpus(cases, suite_dir, suite=suite)
    return cases, manifest, suite_dir
