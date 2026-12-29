# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Optimize 8 batched 3D ballistic throw trajectories with Gym-free DexUni adjoint.

Demonstrates EmbodiChain's Gym-free differentiable trajectory optimization stack
end-to-end on stock CUDA DexUni without requiring any external assets or Gym
environment:

1. ``BSplineTrajectoryParam`` + ``knot_smoothness_penalty`` / ``knot_hold_penalty``
   (``embodichain.compute.trajectory``) parameterize smooth 3D launch force
   profiles with clamped start/end slopes.
2. ``DifferentiableDynamicsSession`` + ``DifferentiableDynamicsView``
   (``embodichain.lab.sim.diff``) execute batched multi-step differentiable
   DexUni rollouts directly on a prepared ``SimulationManager``.
3. ``DifferentiableTrajectoryOptimizer`` + ``BatchedOptGuardCfg`` jointly
   optimize the B-spline force knots and per-target flight times (``log_tf``)
   across 8 targets in parallel while recording optimization snapshots.
4. ``verify_trajectory_parity`` validates the optimized launch states against an
   independent non-differentiable full-flight DexUni replay under gravity.

Run::

    embodichain run-example learning/differentiable_traj_opt/optimize_ballistic_throw \
      --output outputs/diff_traj_opt_demo
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from embodichain.compute.trajectory import (
    BSplineTrajectoryParam,
    BSplineTrajectorySpec,
    knot_hold_penalty,
    knot_smoothness_penalty,
)
from embodichain.lab.differentiation import DifferentiationCfg
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    MassPropertiesCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.diff import (
    BatchedOptGuardCfg,
    DifferentiableDynamicsSession,
    DifferentiableRollout,
    DifferentiableTrajOptCfg,
    DifferentiableTrajectoryOptimizer,
    TrajOptProblem,
    verify_trajectory_parity,
)
from embodichain.lab.sim.shapes import SphereCfg
from embodichain.lab.visualization import VisualizationCfg

__all__ = [
    "ThrowTarget",
    "DEFAULT_TARGETS",
    "run_ballistic_throw_example",
]

BALL_RADIUS_M = 0.1213
BALL_MASS_KG = 0.62
BALL_START_Z_M = 1.40
TARGET_Z_M = 3.05
GRAVITY_M_S2 = 9.81
PHYSICS_DT_S = 0.02
PUSH_STEPS = 12
NUM_KNOTS = 6


@dataclass(frozen=True)
class ThrowTarget:
    """One 3D ballistic target defined in polar coordinates around launch origin."""

    label: str
    distance_m: float
    azimuth_deg: float
    target_z_m: float = TARGET_Z_M
    min_entry_angle_deg: float = 46.0

    def local_xyz(self) -> tuple[float, float, float]:
        """Target position relative to the arena's launch ``(x, y, 0)`` origin."""
        az = math.radians(self.azimuth_deg)
        return (
            self.distance_m * math.cos(az),
            self.distance_m * math.sin(az),
            self.target_z_m,
        )


DEFAULT_TARGETS: tuple[ThrowTarget, ...] = (
    ThrowTarget("Left-Corner (2.2m, +45 deg)", 2.20, 45.0, TARGET_Z_M, 48.0),
    ThrowTarget("Left-Wing (2.6m, +28 deg)", 2.60, 28.0, TARGET_Z_M, 47.0),
    ThrowTarget("Left-Elbow (2.1m, +12 deg)", 2.10, 12.0, TARGET_Z_M, 49.0),
    ThrowTarget("Free-Throw (2.4m, 0 deg)", 2.40, 0.0, TARGET_Z_M, 48.0),
    ThrowTarget("Right-Elbow (2.1m, -12 deg)", 2.10, -12.0, TARGET_Z_M, 49.0),
    ThrowTarget("Right-Wing (2.6m, -28 deg)", 2.60, -28.0, TARGET_Z_M, 47.0),
    ThrowTarget("Right-Corner (2.2m, -45 deg)", 2.20, -45.0, TARGET_Z_M, 48.0),
    ThrowTarget("Deep-Key (3.4m, +6 deg)", 3.40, 6.0, TARGET_Z_M, 46.0),
)


def _build_ball_sim_cfg(
    num_envs: int,
    *,
    requires_grad: bool,
) -> SimulationManagerCfg:
    solver_cfg: dict[str, Any] = {
        "solver_type": "dexuni",
        "joint_mode": "dynamic",
        "request_body_acceleration": False,
    }
    if requires_grad:
        solver_cfg["adjoint"] = {
            "enabled": True,
            "precision": "fp32",
            "refinement_steps": 0,
            "check_residual": False,
        }
    return SimulationManagerCfg(
        headless=True,
        device="cuda:0",
        num_envs=num_envs,
        arena_space=6.0,
        enable_ground_plane=False,
        render_cfg=RenderCfg(renderer="no-render"),
        visualization=VisualizationCfg(backend="none"),
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=PHYSICS_DT_S,
            num_substeps=4,
            requires_grad=requires_grad,
            use_cuda_graph=False,
            sync_to_renderer=False,
            collision_cfg=None,
            solver_cfg=solver_cfg,
        ),
    )


def _add_ball(sim: SimulationManager) -> Any:
    return sim.add_rigid_object(
        RigidObjectCfg(
            uid="ball",
            body_type="dynamic",
            init_pos=(0.0, 0.0, BALL_START_Z_M),
            shape=SphereCfg(radius=BALL_RADIUS_M),
            attrs=RigidBodyPhysicsCfg(mass_props=MassPropertiesCfg(mass=BALL_MASS_KG)),
        )
    )


def _replay_full_flight_parity(
    targets: tuple[ThrowTarget, ...],
    best_forces: np.ndarray,
    opt_pos_local: np.ndarray,
    opt_vel: np.ndarray,
    *,
    total_steps: int = 80,
) -> dict[str, Any]:
    """Replay optimized forces in a fresh non-differentiable DexUni scene."""
    num_envs = len(targets)
    push_steps = best_forces.shape[1]
    target_local = np.array([t.local_xyz() for t in targets], dtype=np.float64)

    sim_cfg = _build_ball_sim_cfg(num_envs, requires_grad=False)
    with SimulationManager(sim_cfg) as sim:
        ball = _add_ball(sim)
        sim.prepare()
        dev = torch.device(sim.device)
        forces_t = torch.as_tensor(best_forces, dtype=torch.float32, device=dev)
        zero_torque = torch.zeros((num_envs, 3), dtype=torch.float32, device=dev)

        # Record per-arena XY origin so world positions map cleanly to local frame.
        init_pos_w = (
            ball.get_local_pose()[:, :3].detach().cpu().numpy().astype(np.float64)
        )
        arena_origin = np.zeros((num_envs, 3), dtype=np.float64)
        arena_origin[:, :2] = init_pos_w[:, :2]

        traj_local = np.zeros((total_steps + 1, num_envs, 3), dtype=np.float64)
        traj_local[0] = init_pos_w - arena_origin
        release_pos_w = np.zeros((num_envs, 3), dtype=np.float64)
        release_vel_w = np.zeros((num_envs, 3), dtype=np.float64)

        for step in range(total_steps):
            if step < push_steps:
                wrench = torch.cat([forces_t[:, step, :], zero_torque], dim=-1)
                ball.add_force_torque(force=wrench[:, :3], torque=wrench[:, 3:])
            sim.update(step=1, render_final_step=False)
            pos_w = (
                ball.get_local_pose()[:, :3].detach().cpu().numpy().astype(np.float64)
            )
            vel_w = ball.body_data.lin_vel.detach().cpu().numpy().astype(np.float64)
            traj_local[step + 1] = pos_w - arena_origin
            if step == push_steps - 1:
                release_pos_w = pos_w
                release_vel_w = vel_w

    parity = verify_trajectory_parity(
        opt_pos_local,
        opt_vel,
        release_pos_w,
        release_vel_w,
        replay_origin=arena_origin,
        pos_tol_m=1e-3,
        vel_tol_m_s=1e-2,
    )

    # Compute interpolated descending target-plane (z = target_z) crossing errors.
    rows: list[dict[str, Any]] = []
    for i, tgt in enumerate(targets):
        p_seq = traj_local[:, i, :]
        best_dr = float("inf")
        entry_deg = None
        apex_z = float(p_seq[:, 2].max())
        for t in range(push_steps, total_steps):
            z0, z1 = p_seq[t, 2], p_seq[t + 1, 2]
            if z0 >= tgt.target_z_m >= z1 and z0 > z1:
                alpha = (z0 - tgt.target_z_m) / (z0 - z1)
                p_cross = (1.0 - alpha) * p_seq[t] + alpha * p_seq[t + 1]
                dr = float(np.linalg.norm(p_cross[:2] - target_local[i, :2]))
                v_seg = (p_seq[t + 1] - p_seq[t]) / PHYSICS_DT_S
                vxy = float(np.linalg.norm(v_seg[:2]))
                best_dr = dr
                entry_deg = round(
                    math.degrees(math.atan2(-v_seg[2], max(1e-6, vxy))), 1
                )
                break
        rows.append(
            {
                "env": i,
                "label": tgt.label,
                "crossing_radial_error_cm": (
                    round(best_dr * 100.0, 2) if math.isfinite(best_dr) else None
                ),
                "entry_angle_deg": entry_deg,
                "apex_z_m": round(apex_z, 3),
                "parity_pos_err_mm": round(float(parity.pos_err_m[i]) * 1000.0, 3),
                "parity_vel_err_m_s": round(float(parity.vel_err_m_s[i]), 5),
                "parity_passed": bool(parity.passed[i]),
            }
        )

    return {
        "parity_all_passed": parity.all_passed,
        "max_pos_err_m": parity.max_pos_err_m,
        "max_vel_err_m_s": parity.max_vel_err_m_s,
        "targets": rows,
        "traj_local": traj_local,
    }


def _maybe_save_summary_plot(
    output_dir: Path,
    history: list[dict[str, Any]],
    traj_local: np.ndarray | None,
    targets: tuple[ThrowTarget, ...],
    valid_indices: Sequence[int] | None = None,
) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    fig = plt.figure(figsize=(12, 4.6), dpi=140)
    ax1 = fig.add_subplot(1, 2, 1)
    iters = [r["iter"] for r in history]
    for i, tgt in enumerate(targets):
        errs = [r["target_err"][i] * 100.0 for r in history if "target_err" in r]
        if errs:
            ax1.plot(iters[: len(errs)], errs, lw=1.6, label=tgt.label.split(" ")[0])
    ax1.axhline(10.7, color="tab:green", ls="--", lw=1.2, label="10.7 cm swish radius")
    ax1.set_yscale("log")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Predicted target error [cm]")
    ax1.set_title(f"Batched DexUni Adjoint Convergence ({len(targets)} targets)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7, ncol=2)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    if traj_local is not None:
        replayed_ids = (
            list(range(len(targets))) if valid_indices is None else list(valid_indices)
        )
        for col, env_idx in enumerate(replayed_ids):
            tgt = targets[env_idx]
            p = traj_local[:, col, :]
            mask = p[:, 2] >= 0.4
            ax2.plot(p[mask, 0], p[mask, 1], p[mask, 2], lw=1.8)
            tx, ty, tz = tgt.local_xyz()
            ax2.scatter([tx], [ty], [tz], s=36, marker="o")
    ax2.set_xlabel("X [m]")
    ax2.set_ylabel("Y [m]")
    ax2.set_zlabel("Z [m]")
    ax2.set_title("Independent Full-Flight DexUni Replay")
    fig.tight_layout()
    out_png = output_dir / "summary.png"
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def run_ballistic_throw_example(
    targets: tuple[ThrowTarget, ...] = DEFAULT_TARGETS,
    *,
    num_iters: int = 100,
    lr: float = 0.85,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run batched B-spline ballistic throw optimization and parity replay.

    Args:
        targets: Tuple of 3D ballistic targets optimized simultaneously.
        num_iters: Number of Adam optimization iterations.
        lr: Initial Adam learning rate for B-spline force knots.
        output_dir: Optional directory where ``results.npz``, ``summary.json``,
            and ``summary.png`` (if Matplotlib is installed) are written.

    Returns:
        Summary dictionary containing optimization metrics and independent
        replay parity results.
    """
    num_envs = len(targets)
    sim_cfg = _build_ball_sim_cfg(num_envs, requires_grad=True)

    with SimulationManager(sim_cfg) as sim:
        _add_ball(sim)
        sim.prepare()
        session = DifferentiableDynamicsSession(
            sim, DifferentiationCfg(mode="dynamics"), intervals=1
        )
        view = session.dynamics_view
        device = view.device
        qball, dball, _ = view.free_joint_addresses("ball")

        init_state = session.initial_state()
        p0_world = view.qpos(init_state)[:, qball : qball + 3].detach()
        arena_origin = torch.zeros_like(p0_world)
        arena_origin[:, :2] = p0_world[:, :2]

        target_local = torch.tensor(
            [t.local_xyz() for t in targets], dtype=torch.float32, device=device
        )
        min_entry = torch.tensor(
            [t.min_entry_angle_deg for t in targets], dtype=torch.float32, device=device
        )
        e_z = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
        zero_torque = torch.zeros((num_envs, 3), dtype=torch.float32, device=device)

        spline = BSplineTrajectoryParam(
            BSplineTrajectorySpec(
                num_steps=PUSH_STEPS,
                num_knots=NUM_KNOTS,
                start_repeat=1,
                end_repeat=2,
            ),
            device=device,
        )

        # Analytic ballistic warm-start force estimate (constant acceleration over push window).
        push_dur = PUSH_STEPS * PHYSICS_DT_S
        init_tf = torch.tensor(
            [0.65 + 0.14 * ((t.distance_m - 2.0) / 1.5) for t in targets],
            dtype=torch.float32,
            device=device,
        )
        req_vel = (
            target_local
            - (p0_world - arena_origin)
            + 0.5 * GRAVITY_M_S2 * (init_tf.unsqueeze(-1) ** 2) * e_z
        ) / init_tf.unsqueeze(-1)
        warm_force = BALL_MASS_KG * (req_vel / push_dur + GRAVITY_M_S2 * e_z)
        init_knots = warm_force.unsqueeze(1).repeat(1, NUM_KNOTS, 1)

        force_low = torch.tensor([[[-60.0, -60.0, -20.0]]], device=device)
        force_high = torch.tensor([[[60.0, 60.0, 80.0]]], device=device)

        def _decode(
            knots: torch.Tensor,
        ) -> tuple[list[dict[str, torch.Tensor]], tuple[torch.Tensor, torch.Tensor]]:
            forces, eff_knots = spline.evaluate(knots, low=force_low, high=force_high)
            ctrl_seq = [
                {
                    "wrench": view.body_wrench_tensor(
                        "ball", torch.cat([forces[:, t, :], zero_torque], dim=-1)
                    )
                }
                for t in range(PUSH_STEPS)
            ]
            return ctrl_seq, (forces, eff_knots)

        def _evaluate(
            rollout: DifferentiableRollout,
            decoded_aux: tuple[torch.Tensor, torch.Tensor],
            aux_vars: dict[str, torch.Tensor],
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            forces, eff_knots = decoded_aux
            st = rollout.final_state
            bp_local = view.qpos(st)[:, qball : qball + 3] - arena_origin
            bv_last, _ = view.body_velocities(st, "ball")
            t_flight = torch.exp(aux_vars["log_tf"]).clamp(0.45, 1.35)

            p_hit = (
                bp_local
                + bv_last * t_flight.unsqueeze(-1)
                - 0.5 * GRAVITY_M_S2 * (t_flight.unsqueeze(-1) ** 2) * e_z
            )
            err_sq = ((p_hit - target_local) ** 2).sum(dim=-1)
            target_err = torch.sqrt(err_sq + 1e-8)

            # Enforce a steep downward entry angle at the target height.
            vz_hit = bv_last[:, 2] - GRAVITY_M_S2 * t_flight
            vxy = torch.sqrt((bv_last[:, :2] ** 2).sum(dim=-1) + 1e-6)
            desired_neg_vz = torch.tan(torch.deg2rad(min_entry)) * vxy.clamp(min=1.0)
            entry_pen = torch.relu(vz_hit + desired_neg_vz) ** 2

            smooth_pen = 1e-4 * knot_smoothness_penalty(eff_knots)
            hold_pen = 5e-4 * knot_hold_penalty(eff_knots, tail_knots=3)
            effort_pen = 1e-4 * forces.square().mean(dim=(1, 2))
            loss = 40.0 * err_sq + 4.0 * entry_pen + smooth_pen + hold_pen + effort_pen
            return loss, {
                "target_err": target_err,
                "opt_pos": bp_local.detach(),
                "opt_vel": bv_last.detach(),
                "entry_deg": torch.rad2deg(torch.atan2(-vz_hit, vxy)).detach(),
            }

        snap_iters = (
            0,
            max(1, num_iters // 3),
            max(2, 2 * num_iters // 3),
            num_iters - 1,
        )
        opt_cfg = DifferentiableTrajOptCfg(
            num_iters=num_iters,
            lr=lr,
            aux_lr_scale=0.15,
            lr_schedule="cosine",
            eta_min_scale=0.05,
            snapshot_iters=snap_iters,
            log_interval=max(1, num_iters // 4),
            guard=BatchedOptGuardCfg(
                max_grad_norm=30.0,
                aux_grad_clip=1.0,
                rollback_on_invalid=True,
                rollback_after_iter=10,
                rollback_metric_key="target_err",
                rollback_abs_threshold=2.5,
                rollback_delta_threshold=0.8,
            ),
        )
        problem = TrajOptProblem(
            initial_state=init_state,
            initial_params=init_knots,
            decode_controls=_decode,
            evaluate_rollout=_evaluate,
            param_low=force_low,
            param_high=force_high,
            aux_params={"log_tf": torch.log(init_tf)},
            aux_bounds={"log_tf": (math.log(0.45), math.log(1.35))},
            extract_control_tensor=lambda _ctrl, aux: aux[0],
            history_metric_keys=("target_err",),
        )
        res = DifferentiableTrajectoryOptimizer(session, opt_cfg).optimize(problem)

    valid_mask_np = res.valid_mask.detach().cpu().numpy().astype(bool)
    valid_indices = [i for i, ok in enumerate(valid_mask_np) if ok]
    has_replay_inputs = (
        bool(valid_indices)
        and res.best_controls is not None
        and "opt_pos" in res.best_metrics
        and "opt_vel" in res.best_metrics
    )

    replay_traj: np.ndarray | None = None
    target_rows: list[dict[str, Any]] = []
    if has_replay_inputs:
        assert res.best_controls is not None
        best_forces = res.best_controls.detach().cpu().numpy()
        opt_pos_local = res.best_metrics["opt_pos"].detach().cpu().numpy()
        opt_vel = res.best_metrics["opt_vel"].detach().cpu().numpy()
        valid_targets = tuple(targets[i] for i in valid_indices)
        replay = _replay_full_flight_parity(
            valid_targets,
            best_forces[valid_indices],
            opt_pos_local[valid_indices],
            opt_vel[valid_indices],
        )
        replay_traj = replay["traj_local"]
        replayed_by_env = {
            valid_indices[pos]: {**row, "env": valid_indices[pos], "optimized": True}
            for pos, row in enumerate(replay["targets"])
        }
        for i, tgt in enumerate(targets):
            if i in replayed_by_env:
                target_rows.append(replayed_by_env[i])
            else:
                target_rows.append(
                    {
                        "env": i,
                        "label": tgt.label,
                        "optimized": False,
                        "crossing_radial_error_cm": None,
                        "entry_angle_deg": None,
                        "apex_z_m": None,
                        "parity_pos_err_mm": None,
                        "parity_vel_err_m_s": None,
                        "parity_passed": False,
                    }
                )
        parity_all_passed = bool(valid_mask_np.all()) and replay["parity_all_passed"]
        max_pos_err_m: float | None = round(replay["max_pos_err_m"], 6)
        max_vel_err_m_s: float | None = round(replay["max_vel_err_m_s"], 6)
    else:
        for i, tgt in enumerate(targets):
            target_rows.append(
                {
                    "env": i,
                    "label": tgt.label,
                    "optimized": False,
                    "crossing_radial_error_cm": None,
                    "entry_angle_deg": None,
                    "apex_z_m": None,
                    "parity_pos_err_mm": None,
                    "parity_vel_err_m_s": None,
                    "parity_passed": False,
                }
            )
        parity_all_passed = False
        max_pos_err_m = None
        max_vel_err_m_s = None

    summary = {
        "num_targets": num_envs,
        "valid_targets": len(valid_indices),
        "num_iters": num_iters,
        "optimization_time_s": round(res.elapsed_s, 2),
        "parity_all_passed": parity_all_passed,
        "max_parity_pos_err_m": max_pos_err_m,
        "max_parity_vel_err_m_s": max_vel_err_m_s,
        "targets": target_rows,
    }

    print("\n=== Independent Full-Flight DexUni Replay & Parity ===")
    for row in target_rows:
        if not row["optimized"]:
            print(
                f"  [{row['env']}] {row['label']:28s} | FAILED (no valid optimization rollout)",
                flush=True,
            )
            continue
        dr_str = (
            f"{row['crossing_radial_error_cm']:5.2f} cm"
            if row["crossing_radial_error_cm"] is not None
            else "  missed"
        )
        entry_str = (
            f"{row['entry_angle_deg']:4.1f} deg"
            if row["entry_angle_deg"] is not None
            else "     N/A"
        )
        print(
            f"  [{row['env']}] {row['label']:28s} | dr={dr_str} "
            f"| entry={entry_str} | apex={row['apex_z_m']:.2f} m "
            f"| parity_v={row['parity_vel_err_m_s']:.5f} m/s",
            flush=True,
        )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_dir / "results.npz", **res.to_npz_dict())
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        plot_path = _maybe_save_summary_plot(
            output_dir,
            res.history,
            replay_traj,
            targets,
            valid_indices=valid_indices,
        )
        print(
            f"[DONE] Saved results.npz & summary.json"
            f"{f' & {plot_path.name}' if plot_path else ''} -> {output_dir}",
            flush=True,
        )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Batched 3D ballistic throw optimization using Gym-free DexUni adjoint."
    )
    parser.add_argument("--iters", type=int, default=100, help="Adam iterations.")
    parser.add_argument("--lr", type=float, default=0.85, help="Initial learning rate.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional directory to write results.npz, summary.json, and summary.png.",
    )
    args = parser.parse_args(argv)
    run_ballistic_throw_example(
        num_iters=args.iters,
        lr=args.lr,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
