# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Closed-loop GPU MPC ballistic basketball throw benchmark (Open-Loop vs MPC).

Validates EmbodiChain's Phase-1 ``embodichain.lab.sim.mpc`` planners on the
exact same 8-spot NBA-scale regulation basketball throw task as
``optimize_ballistic_throw.py`` (``2.1 m .. 3.4 m``, ``z = 3.05 m``, descending
entry angle ``>= 46 deg``) under BOTH:

1. **Nominal launch**: confirming closed-loop MPC matches offline trajectory
   optimization accuracy.
2. **Mid-launch impulse disturbance**: injecting an unexpected unmodeled
   velocity impulse (``dv = (0.0, +0.55, -0.45) m/s``) at step ``t = 4`` of the
   12-step launch push, comparing:

   - **Open-Loop TrajOpt** (pre-computed offline controls — misses wildly)
   - **GradientMPCPlanner** (shrinking-horizon analytic DexUni adjoint MPC)
   - **SamplingMPCPlanner (DIAL-MPC)** (diffusion-style dual-annealed sampling)
   - **SamplingMPCPlanner (MPPI)** (constant-variance path-integral sampling)

Run::

    embodichain run-example learning/differentiable_traj_opt/mpc_ballistic_throw \
      --output outputs/mpc_ballistic_demo
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from embodichain.compute.trajectory import (
    BSplineTrajectoryParam,
    BSplineTrajectorySpec,
    knot_hold_penalty,
    knot_smoothness_penalty,
)
from embodichain.lab.differentiation import DifferentiationCfg
from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.diff import (
    BatchedOptGuardCfg,
    DifferentiableDynamicsSession,
    DifferentiableRollout,
    DifferentiableTrajOptCfg,
    DifferentiableTrajectoryOptimizer,
    TrajOptProblem,
)
from embodichain.lab.sim.mpc import (
    GradientMPCCfg,
    GradientMPCPlanner,
    MPCProblem,
    SamplingMPCCfg,
    SamplingMPCPlanner,
    state_from_mujoco_repeated,
)

from .optimize_ballistic_throw import (
    BALL_MASS_KG,
    DEFAULT_TARGETS,
    GRAVITY_M_S2,
    NUM_KNOTS,
    PHYSICS_DT_S,
    PUSH_STEPS,
    ThrowTarget,
    _add_ball,
    _build_ball_sim_cfg,
)

__all__ = [
    "DEFAULT_DISTURBANCE_DV_M_S",
    "DEFAULT_DISTURBANCE_STEP",
    "run_ballistic_mpc_benchmark",
]

DEFAULT_DISTURBANCE_STEP = 4
DEFAULT_DISTURBANCE_DV_M_S: tuple[float, float, float] = (0.0, 0.55, -0.45)
SWISH_RADIUS_CM = 10.7


def _warm_start_knots_and_tf(
    targets: tuple[ThrowTarget, ...],
    start_local: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    target_local = torch.tensor(
        [t.local_xyz() for t in targets], dtype=torch.float32, device=device
    )
    e_z = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
    init_tf = torch.tensor(
        [0.65 + 0.14 * ((t.distance_m - 2.0) / 1.5) for t in targets],
        dtype=torch.float32,
        device=device,
    )
    req_vel = (
        target_local
        - start_local
        + 0.5 * GRAVITY_M_S2 * (init_tf.unsqueeze(-1) ** 2) * e_z
    ) / init_tf.unsqueeze(-1)
    warm_force = BALL_MASS_KG * (
        req_vel / (PUSH_STEPS * PHYSICS_DT_S) + GRAVITY_M_S2 * e_z
    )
    return warm_force.unsqueeze(1).repeat(1, NUM_KNOTS, 1), init_tf


def _measure_crossing_metrics(
    traj_local: np.ndarray,
    targets: tuple[ThrowTarget, ...],
) -> list[dict[str, Any]]:
    target_local = np.array([t.local_xyz() for t in targets], dtype=np.float64)
    total_steps = traj_local.shape[0] - 1
    rows: list[dict[str, Any]] = []
    for i, tgt in enumerate(targets):
        p_seq = traj_local[:, i, :]
        best_dr = float("inf")
        entry_deg: float | None = None
        apex_z = float(p_seq[:, 2].max())
        for t in range(PUSH_STEPS, total_steps):
            z0, z1 = p_seq[t, 2], p_seq[t + 1, 2]
            if z0 >= tgt.target_z_m >= z1 and z0 > z1:
                alpha = (z0 - tgt.target_z_m) / (z0 - z1)
                p_cross = (1.0 - alpha) * p_seq[t] + alpha * p_seq[t + 1]
                best_dr = float(np.linalg.norm(p_cross[:2] - target_local[i, :2]))
                v_seg = (p_seq[t + 1] - p_seq[t]) / PHYSICS_DT_S
                vxy = float(np.linalg.norm(v_seg[:2]))
                entry_deg = round(
                    math.degrees(math.atan2(-v_seg[2], max(1e-6, vxy))), 1
                )
                break
        dr_cm = round(best_dr * 100.0, 2) if math.isfinite(best_dr) else None
        rows.append(
            {
                "env": i,
                "label": tgt.label,
                "crossing_radial_error_cm": dr_cm,
                "swish": bool(dr_cm is not None and dr_cm <= SWISH_RADIUS_CM),
                "entry_angle_deg": entry_deg,
                "apex_z_m": round(apex_z, 3),
            }
        )
    return rows


def _solve_open_loop_forces(
    targets: tuple[ThrowTarget, ...],
    *,
    num_iters: int = 80,
    lr: float = 0.85,
) -> np.ndarray:
    num_envs = len(targets)
    with SimulationManager(_build_ball_sim_cfg(num_envs, requires_grad=True)) as sim:
        _add_ball(sim)
        sim.prepare()
        session = DifferentiableDynamicsSession(
            sim, DifferentiationCfg(mode="dynamics"), intervals=1
        )
        view = session.dynamics_view
        dev = view.device
        qball, _, _ = view.free_joint_addresses("ball")
        init_state = session.initial_state()
        p0_world = view.qpos(init_state)[:, qball : qball + 3].detach()
        arena_origin = torch.zeros_like(p0_world)
        arena_origin[:, :2] = p0_world[:, :2]

        target_local = torch.tensor(
            [t.local_xyz() for t in targets], dtype=torch.float32, device=dev
        )
        min_entry = torch.tensor(
            [t.min_entry_angle_deg for t in targets], dtype=torch.float32, device=dev
        )
        e_z = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=dev)
        zero_trq = torch.zeros((num_envs, 3), dtype=torch.float32, device=dev)
        low = torch.tensor([[[-60.0, -60.0, -20.0]]], device=dev)
        high = torch.tensor([[[60.0, 60.0, 80.0]]], device=dev)
        spline = BSplineTrajectoryParam(
            BSplineTrajectorySpec(
                num_steps=PUSH_STEPS,
                num_knots=NUM_KNOTS,
                start_repeat=1,
                end_repeat=2,
            ),
            device=dev,
        )
        init_knots, init_tf = _warm_start_knots_and_tf(
            targets, p0_world - arena_origin, dev
        )

        def _decode(
            knots: torch.Tensor,
        ) -> tuple[list[dict[str, torch.Tensor]], tuple[torch.Tensor, torch.Tensor]]:
            forces, eff = spline.evaluate(knots, low=low, high=high)
            seq = [
                {
                    "wrench": view.body_wrench_tensor(
                        "ball", torch.cat([forces[:, t, :], zero_trq], dim=-1)
                    )
                }
                for t in range(PUSH_STEPS)
            ]
            return seq, (forces, eff)

        def _evaluate(
            rollout: DifferentiableRollout,
            aux: tuple[torch.Tensor, torch.Tensor],
            aux_vars: dict[str, torch.Tensor],
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            forces, eff = aux
            st = rollout.final_state
            bp = view.qpos(st)[:, qball : qball + 3] - arena_origin
            bv, _ = view.body_velocities(st, "ball")
            tf = torch.exp(aux_vars["log_tf"]).clamp(0.45, 1.35)
            p_hit = (
                bp
                + bv * tf.unsqueeze(-1)
                - 0.5 * GRAVITY_M_S2 * (tf.unsqueeze(-1) ** 2) * e_z
            )
            err_sq = ((p_hit - target_local) ** 2).sum(dim=-1)
            vz_hit = bv[:, 2] - GRAVITY_M_S2 * tf
            vxy = torch.sqrt((bv[:, :2] ** 2).sum(dim=-1) + 1e-6)
            entry_pen = (
                torch.relu(
                    vz_hit + torch.tan(torch.deg2rad(min_entry)) * vxy.clamp(min=1.0)
                )
                ** 2
            )
            loss = (
                40.0 * err_sq
                + 4.0 * entry_pen
                + 1e-4 * knot_smoothness_penalty(eff)
                + 5e-4 * knot_hold_penalty(eff, tail_knots=3)
                + 1e-4 * forces.square().mean(dim=(1, 2))
            )
            return loss, {}

        res = DifferentiableTrajectoryOptimizer(
            session,
            DifferentiableTrajOptCfg(
                num_iters=num_iters,
                lr=lr,
                aux_lr_scale=0.15,
                guard=BatchedOptGuardCfg(max_grad_norm=30.0, aux_grad_clip=1.0),
            ),
        ).optimize(
            TrajOptProblem(
                initial_state=init_state,
                initial_params=init_knots,
                decode_controls=_decode,
                evaluate_rollout=_evaluate,
                param_low=low,
                param_high=high,
                aux_params={"log_tf": torch.log(init_tf)},
                aux_bounds={"log_tf": (math.log(0.45), math.log(1.35))},
                extract_control_tensor=lambda _c, a: a[0],
            )
        )
        if res.best_controls is None or not bool(res.valid_mask.all()):
            failed = [
                targets[i].label
                for i, ok in enumerate(res.valid_mask.detach().cpu().tolist())
                if not ok
            ]
            raise RuntimeError(
                "Open-loop trajectory optimization failed to find valid "
                f"solutions for: {failed}"
            )
        return res.best_controls.detach().cpu().numpy()


def _replay_open_loop_on_live_plant(
    targets: tuple[ThrowTarget, ...],
    open_loop_forces: np.ndarray,
    *,
    disturb_step: int | None,
    disturb_dv: tuple[float, float, float],
    total_steps: int = 80,
) -> dict[str, Any]:
    num_envs = len(targets)
    with SimulationManager(_build_ball_sim_cfg(num_envs, requires_grad=False)) as sim:
        ball = _add_ball(sim)
        sim.prepare()
        dev = torch.device(sim.device)
        forces_t = torch.as_tensor(open_loop_forces, dtype=torch.float32, device=dev)
        zero_trq = torch.zeros((num_envs, 3), dtype=torch.float32, device=dev)
        dv_t = torch.tensor([disturb_dv], dtype=torch.float32, device=dev).expand(
            num_envs, -1
        )
        init_pos_w = (
            ball.get_local_pose()[:, :3].detach().cpu().numpy().astype(np.float64)
        )
        arena_origin = np.zeros((num_envs, 3), dtype=np.float64)
        arena_origin[:, :2] = init_pos_w[:, :2]

        traj_local = np.zeros((total_steps + 1, num_envs, 3), dtype=np.float64)
        traj_local[0] = init_pos_w - arena_origin
        for step in range(total_steps):
            if step < PUSH_STEPS:
                cmd_f = forces_t[:, step, :]
                if disturb_step is not None and step == disturb_step:
                    cmd_f = cmd_f + BALL_MASS_KG * dv_t / PHYSICS_DT_S
                ball.add_force_torque(force=cmd_f, torque=zero_trq)
            sim.update(step=1, render_final_step=False)
            pos_w = (
                ball.get_local_pose()[:, :3].detach().cpu().numpy().astype(np.float64)
            )
            traj_local[step + 1] = pos_w - arena_origin

    rows = _measure_crossing_metrics(traj_local, targets)
    drs = [
        r["crossing_radial_error_cm"]
        for r in rows
        if r["crossing_radial_error_cm"] is not None
    ]
    return {
        "method": "open_loop",
        "disturbed": disturb_step is not None,
        "mean_dr_cm": round(float(np.mean(drs)), 2) if drs else None,
        "max_dr_cm": round(float(np.max(drs)), 2) if drs else None,
        "swish_count": sum(1 for r in rows if r["swish"]),
        "mean_tick_ms": 0.0,
        "targets": rows,
        "traj_local": traj_local,
    }


def _run_closed_loop_mpc(
    targets: tuple[ThrowTarget, ...],
    method: Literal["gradient", "dial", "mppi"],
    *,
    disturb_step: int | None,
    disturb_dv: tuple[float, float, float],
    num_samples: int = 32,
    grad_iters: int = 12,
    grad_warm_iters: int = 45,
    total_steps: int = 80,
) -> dict[str, Any]:
    n_ctrl = len(targets)
    n_samp = 1 if method == "gradient" else int(num_samples)
    total_plan_envs = n_ctrl * n_samp
    executed_forces = np.zeros((n_ctrl, PUSH_STEPS, 3), dtype=np.float32)
    tick_ms_list: list[float] = []

    with SimulationManager(
        _build_ball_sim_cfg(total_plan_envs, requires_grad=True)
    ) as plan_sim:
        _add_ball(plan_sim)
        plan_sim.prepare()

        session = DifferentiableDynamicsSession(
            plan_sim, DifferentiationCfg(mode="dynamics"), intervals=1
        )
        view = session.dynamics_view
        dev = view.device
        qball, dball, _ = view.free_joint_addresses("ball")

        plan_init = session.initial_state()
        plan_origins = view.qpos(plan_init)[:, qball : qball + 3].detach().clone()
        plan_origins[:, 2] = 0.0
        ctrl_idx = torch.arange(
            0, total_plan_envs, n_samp, device=dev, dtype=torch.long
        )
        start_local = (
            view.qpos(plan_init)[ctrl_idx, qball : qball + 3].detach()
            - plan_origins[ctrl_idx]
        )

        target_local = torch.tensor(
            [t.local_xyz() for t in targets], dtype=torch.float32, device=dev
        )
        target_exp = target_local.repeat_interleave(n_samp, dim=0)
        min_entry = torch.tensor(
            [t.min_entry_angle_deg for t in targets], dtype=torch.float32, device=dev
        ).repeat_interleave(n_samp, dim=0)
        e_z = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=dev)
        zero_trq_plan = torch.zeros(
            (total_plan_envs, 3), dtype=torch.float32, device=dev
        )
        dv_t = torch.tensor([disturb_dv], dtype=torch.float32, device=dev).expand(
            n_ctrl, -1
        )

        low = torch.tensor([[[-60.0, -60.0, -20.0]]], device=dev)
        high = torch.tensor([[[60.0, 60.0, 80.0]]], device=dev)
        spline = BSplineTrajectoryParam(
            BSplineTrajectorySpec(
                num_steps=PUSH_STEPS,
                num_knots=NUM_KNOTS,
                start_repeat=1,
                end_repeat=2,
            ),
            device=dev,
        )
        init_knots, init_tf = _warm_start_knots_and_tf(targets, start_local, dev)

        if method == "gradient":
            planner: GradientMPCPlanner | SamplingMPCPlanner = GradientMPCPlanner(
                session,
                GradientMPCCfg(
                    num_iters=grad_iters,
                    warm_start_iters=grad_warm_iters,
                    lr=0.90,
                    aux_lr_scale=0.15,
                    momentum_decay=0.0,
                    guard=BatchedOptGuardCfg(max_grad_norm=30.0, aux_grad_clip=1.0),
                ),
            )
        elif method == "dial":
            planner = SamplingMPCPlanner(
                session,
                SamplingMPCCfg(
                    algorithm="dial",
                    update_rule="weighted",
                    num_samples=n_samp,
                    num_diffuse_steps=5,
                    warm_start_diffuse_steps=12,
                    temperature=0.18,
                    noise_std=9.0,
                    traj_anneal=0.65,
                    horizon_anneal=0.90,
                    aux_noise_std=0.07,
                    keep_nominal_candidate=True,
                    elite_fallback=True,
                    seed=42,
                ),
            )
        else:
            planner = SamplingMPCPlanner(
                session,
                SamplingMPCCfg(
                    algorithm="mppi",
                    update_rule="weighted",
                    num_samples=n_samp,
                    num_diffuse_steps=2,
                    warm_start_diffuse_steps=8,
                    temperature=0.20,
                    noise_std=6.5,
                    aux_noise_std=0.05,
                    keep_nominal_candidate=True,
                    elite_fallback=True,
                    seed=42,
                ),
            )

        planner.reset(init_knots, aux_params={"log_tf": torch.log(init_tf)})

        plant_state = plan_init
        for step in range(PUSH_STEPS):
            rem = PUSH_STEPS - step
            p_local = (
                view.qpos(plant_state)[ctrl_idx, qball : qball + 3].detach()
                - plan_origins[ctrl_idx]
            )
            v_world = view.body_velocities(plant_state, "ball")[0][ctrl_idx].detach()
            mj_local = view.empty_mujoco_state(batch_size=n_ctrl, use_qpos0=True)
            mj_local[:, qball : qball + 3] = p_local
            mj_local[:, view.nq + dball : view.nq + dball + 3] = v_world
            plan_state = state_from_mujoco_repeated(
                session,
                mj_local,
                n_samp,
                free_pos_indices=(qball,),
                origin_offsets=plan_origins,
            )

            def _decode(
                knots: torch.Tensor, *, _s: int = step, _rem: int = rem
            ) -> tuple[
                list[dict[str, torch.Tensor]], tuple[torch.Tensor, torch.Tensor]
            ]:
                forces, eff = spline.evaluate(
                    knots, low=low, high=high, start_step=_s, horizon_steps=_rem
                )
                seq = [
                    {
                        "wrench": view.body_wrench_tensor(
                            "ball",
                            torch.cat([forces[:, k, :], zero_trq_plan], dim=-1),
                        )
                    }
                    for k in range(_rem)
                ]
                return seq, (forces, eff)

            def _evaluate(
                rollout: DifferentiableRollout,
                aux: tuple[torch.Tensor, torch.Tensor],
                aux_vars: dict[str, torch.Tensor],
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                forces, eff = aux
                st = rollout.final_state
                bp = view.qpos(st)[:, qball : qball + 3] - plan_origins
                bv, _ = view.body_velocities(st, "ball")
                tf = torch.exp(aux_vars["log_tf"]).clamp(0.40, 1.35)
                p_hit = (
                    bp
                    + bv * tf.unsqueeze(-1)
                    - 0.5 * GRAVITY_M_S2 * (tf.unsqueeze(-1) ** 2) * e_z
                )
                err_sq = ((p_hit - target_exp) ** 2).sum(dim=-1)
                vz_hit = bv[:, 2] - GRAVITY_M_S2 * tf
                vxy = torch.sqrt((bv[:, :2] ** 2).sum(dim=-1) + 1e-6)
                entry_pen = (
                    torch.relu(
                        vz_hit
                        + torch.tan(torch.deg2rad(min_entry)) * vxy.clamp(min=1.0)
                    )
                    ** 2
                )
                loss = (
                    40.0 * err_sq
                    + 4.0 * entry_pen
                    + 1e-4 * knot_smoothness_penalty(eff)
                    + 5e-4 * knot_hold_penalty(eff, tail_knots=3)
                    + 1e-4 * forces.square().mean(dim=(1, 2))
                )
                return loss, {}

            prob = MPCProblem(
                decode_controls=_decode,
                evaluate_rollout=_evaluate,
                param_low=low,
                param_high=high,
                aux_bounds={"log_tf": (math.log(0.40), math.log(1.35))},
                horizon_steps=rem,
                extract_control_tensor=lambda _c, a: a[0],
            )
            step_res = planner.plan(plan_state, prob, horizon_steps=rem)
            if step > 0:
                tick_ms_list.append(step_res.elapsed_ms)
            if step_res.action is None or not bool(step_res.valid_mask.all()):
                failed = [
                    targets[i].label
                    for i, ok in enumerate(step_res.valid_mask.detach().cpu().tolist())
                    if not ok
                ]
                raise RuntimeError(
                    f"Closed-loop {method.upper()} MPC failed at step {step} "
                    f"for targets: {failed}"
                )
            cmd_f = step_res.action
            executed_forces[:, step, :] = cmd_f.detach().cpu().numpy()
            applied_f = (
                cmd_f + BALL_MASS_KG * dv_t / PHYSICS_DT_S
                if (disturb_step is not None and step == disturb_step)
                else cmd_f
            )
            with torch.no_grad():
                plant_state, _ = session.advance(
                    plan_state,
                    {
                        "wrench": view.body_wrench_tensor(
                            "ball",
                            torch.cat(
                                [
                                    applied_f.repeat_interleave(n_samp, dim=0),
                                    zero_trq_plan,
                                ],
                                dim=-1,
                            ),
                        )
                    },
                )

    # Verify full-flight trajectories in a fresh independent non-differentiable DexUni sim.
    replayed = _replay_open_loop_on_live_plant(
        targets,
        executed_forces,
        disturb_step=disturb_step,
        disturb_dv=disturb_dv,
        total_steps=total_steps,
    )
    replayed["method"] = method
    replayed["mean_tick_ms"] = (
        round(float(np.mean(tick_ms_list)), 1) if tick_ms_list else 0.0
    )
    return replayed


def _maybe_save_comparison_plot(
    output_dir: Path,
    nominal_results: dict[str, dict[str, Any]],
    disturbed_results: dict[str, dict[str, Any]],
    targets: tuple[ThrowTarget, ...],
) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    methods = ("open_loop", "gradient", "dial", "mppi")
    labels = (
        "Open-Loop\nTrajOpt",
        "Gradient\nMPC",
        "DIAL-MPC\n(Sampling)",
        "MPPI\n(Sampling)",
    )
    colors = ("tab:gray", "tab:blue", "tab:orange", "tab:green")

    fig = plt.figure(figsize=(13.5, 4.8), dpi=140)

    # Panel 1: Grouped bar chart of mean crossing radial error (Nominal vs Disturbed).
    ax1 = fig.add_subplot(1, 2, 1)
    x = np.arange(len(methods))
    width = 0.34
    raw_nom = [nominal_results[m]["mean_dr_cm"] for m in methods]
    raw_dis = [disturbed_results[m]["mean_dr_cm"] for m in methods]
    finite_vals = [float(v) for v in (*raw_nom, *raw_dis) if v is not None]
    y_ref = max(finite_vals, default=SWISH_RADIUS_CM * 2.0)
    miss_y = max(SWISH_RADIUS_CM * 0.35, y_ref * 0.06)

    nom_heights = [float(v) if v is not None else np.nan for v in raw_nom]
    dis_heights = [float(v) if v is not None else np.nan for v in raw_dis]
    b1 = ax1.bar(x - width / 2, nom_heights, width, label="Nominal", color="#4c78a8")
    b2 = ax1.bar(
        x + width / 2, dis_heights, width, label="Mid-Launch Impulse", color="#e45756"
    )
    ax1.axhline(
        SWISH_RADIUS_CM,
        color="tab:green",
        ls="--",
        lw=1.3,
        label=f"{SWISH_RADIUS_CM} cm swish radius",
    )
    for bars, raw_vals in ((b1, raw_nom), (b2, raw_dis)):
        for bar, raw_v in zip(bars, raw_vals):
            cx = bar.get_x() + bar.get_width() / 2
            if raw_v is None:
                ax1.scatter([cx], [miss_y], color="tab:red", marker="x", s=45, zorder=5)
                ax1.text(
                    cx,
                    miss_y + y_ref * 0.03,
                    "missed",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="tab:red",
                    fontweight="bold",
                )
            else:
                h = float(raw_v)
                ax1.text(
                    cx,
                    h + max(0.8, y_ref * 0.015),
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
    ax1.set_ylim(bottom=0.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Mean target crossing error [cm]")
    ax1.set_title(f"{len(targets)}-Spot Basketball Throw: Open-Loop vs Closed-Loop MPC")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8)

    # Panel 2: 3D disturbed trajectories for representative available targets.
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    if len(targets) >= 8:
        spot_indices: tuple[int, ...] = (3, 7)
    elif len(targets) >= 2:
        spot_indices = (0, len(targets) - 1)
    elif len(targets) == 1:
        spot_indices = (0,)
    else:
        spot_indices = ()

    for m, lbl, col in zip(
        methods, ("Open-Loop", "Gradient MPC", "DIAL-MPC", "MPPI"), colors
    ):
        traj = disturbed_results[m]["traj_local"]
        ls = "--" if m == "open_loop" else "-"
        lw = 1.6 if m == "open_loop" else 2.0
        for idx_pos, si in enumerate(spot_indices):
            p = traj[:, si, :]
            mask = p[:, 2] >= 0.5
            ax2.plot(
                p[mask, 0],
                p[mask, 1],
                p[mask, 2],
                color=col,
                ls=ls,
                lw=lw,
                label=lbl if idx_pos == 0 else None,
            )
    for si in spot_indices:
        tx, ty, tz = targets[si].local_xyz()
        ax2.scatter([tx], [ty], [tz], color="black", s=50, marker="o")
    ax2.set_xlabel("X [m]")
    ax2.set_ylabel("Y [m]")
    ax2.set_zlabel("Z [m]")
    spot_names = " & ".join(targets[si].label.split(" ")[0] for si in spot_indices)
    ax2.set_title(
        f"Disturbed Replay ({spot_names})" if spot_names else "Disturbed Replay"
    )
    ax2.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    out_png = output_dir / "mpc_comparison.png"
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def run_ballistic_mpc_benchmark(
    targets: tuple[ThrowTarget, ...] = DEFAULT_TARGETS,
    *,
    num_samples: int = 32,
    disturb_step: int = DEFAULT_DISTURBANCE_STEP,
    disturb_dv: tuple[float, float, float] = DEFAULT_DISTURBANCE_DV_M_S,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare Open-Loop TrajOpt, GradientMPC, DIAL-MPC, and MPPI on 8 spots.

    Args:
        targets: Tuple of 3D ballistic targets evaluated in parallel.
        num_samples: Monte-Carlo particles per target for DIAL-MPC and MPPI.
        disturb_step: Launch control step index where the impulse is injected.
        disturb_dv: Unmodeled velocity disturbance ``(vx, vy, vz)`` in m/s.
        output_dir: Optional directory for ``summary.json`` and
            ``mpc_comparison.png``.

    Returns:
        Summary dictionary comparing nominal and disturbed accuracy and timing.
    """
    print(
        f"[1/4] Solving offline Open-Loop TrajOpt baseline ({len(targets)} spots)...",
        flush=True,
    )
    open_forces = _solve_open_loop_forces(targets)

    nominal: dict[str, dict[str, Any]] = {}
    disturbed: dict[str, dict[str, Any]] = {}

    nominal["open_loop"] = _replay_open_loop_on_live_plant(
        targets, open_forces, disturb_step=None, disturb_dv=disturb_dv
    )
    disturbed["open_loop"] = _replay_open_loop_on_live_plant(
        targets, open_forces, disturb_step=disturb_step, disturb_dv=disturb_dv
    )

    for idx, method in enumerate(("gradient", "dial", "mppi"), start=2):
        print(
            f"[{idx}/4] Running closed-loop {method.upper()} MPC "
            f"(nominal + disturbed at step {disturb_step})...",
            flush=True,
        )
        nominal[method] = _run_closed_loop_mpc(
            targets,
            method,  # type: ignore[arg-type]
            disturb_step=None,
            disturb_dv=disturb_dv,
            num_samples=num_samples,
        )
        disturbed[method] = _run_closed_loop_mpc(
            targets,
            method,  # type: ignore[arg-type]
            disturb_step=disturb_step,
            disturb_dv=disturb_dv,
            num_samples=num_samples,
        )

    print("\n=== 8-Spot Basketball Throw Benchmark (Nominal vs Mid-Launch Impulse) ===")
    print(
        f"  {'Method':12s} | {'Nominal dr':12s} | {'Disturbed dr':14s} | "
        f"{'Swish (Dis)':11s} | {'Online ms/tick':14s}"
    )
    for m in ("open_loop", "gradient", "dial", "mppi"):
        rn, rd = nominal[m], disturbed[m]
        nom_str = (
            f"{rn['mean_dr_cm']:6.2f} cm"
            if rn["mean_dr_cm"] is not None
            else "   missed"
        )
        dis_str = (
            f"{rd['mean_dr_cm']:6.2f} cm"
            if rd["mean_dr_cm"] is not None
            else "   missed"
        )
        print(
            f"  {m:12s} | {nom_str:12s} | {dis_str:14s} | "
            f"{rd['swish_count']:2d}/{len(targets):<8d} | {rd['mean_tick_ms']:6.1f} ms",
            flush=True,
        )

    summary = {
        "num_targets": len(targets),
        "num_samples": num_samples,
        "disturb_step": disturb_step,
        "disturb_dv_m_s": list(disturb_dv),
        "swish_radius_cm": SWISH_RADIUS_CM,
        "nominal": {
            m: {k: v for k, v in r.items() if k != "traj_local"}
            for m, r in nominal.items()
        },
        "disturbed": {
            m: {k: v for k, v in r.items() if k != "traj_local"}
            for m, r in disturbed.items()
        },
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        plot_path = _maybe_save_comparison_plot(output_dir, nominal, disturbed, targets)
        print(
            f"[DONE] Saved summary.json"
            f"{f' & {plot_path.name}' if plot_path else ''} -> {output_dir}",
            flush=True,
        )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare Open-Loop TrajOpt vs GradientMPC, DIAL-MPC, and MPPI on 8 basketball spots."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=32,
        help="Monte-Carlo rollout particles per target for DIAL-MPC and MPPI.",
    )
    parser.add_argument(
        "--disturb-step",
        type=int,
        default=DEFAULT_DISTURBANCE_STEP,
        help="Control step index at which to inject the unexpected velocity impulse.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional directory to write summary.json and mpc_comparison.png.",
    )
    args = parser.parse_args(argv)
    run_ballistic_mpc_benchmark(
        num_samples=args.samples,
        disturb_step=args.disturb_step,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
