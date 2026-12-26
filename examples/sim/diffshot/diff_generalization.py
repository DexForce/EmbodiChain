# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers.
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

"""16-spot parallel differentiable trajectory optimization & continuous shooting policy.

Implements both generalization tiers on top of DexSim MR !1815's ``pure_mujoco``
GPU analytic adjoint:

- **Level 1 (16-Spot Simultaneous Optimization)**: Optimizes 16 diverse shooting
  spots across the entire basketball half-court (baseline corners, wings, elbows,
  free-throw line, top of key, and extended deep arc; ``1.95 m .. 3.60 m``,
  ``-62 deg .. +62 deg``) in a single batched GPU adjoint pass, recording real
  optimization snapshots for director-cut evolution visualization.
- **Level 2 (Continuous Differentiable Policy + Zero-Shot Unseen Spots)**: Trains
  a compact residual MLP ``ShootingPolicyNet(distance_m, entry_angle_deg)``
  end-to-end through MR !1815 contact dynamics on continuously resampled court
  distances across ``[1.90 m, 3.60 m]``, then evaluates the frozen policy
  zero-shot (``< 0.3 ms`` inference, zero test-time optimization) on 8 held-out
  unseen court spots in the physical 16-segment hollow-rim DexUni court.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from embodichain.lab.differentiation import DifferentiationCfg
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    NewtonCollisionPropertiesCfg,
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    RobotCfg,
)
from embodichain.lab.sim.diff import DifferentiableDynamicsSession
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.sensors import ContactSensorCfg
from embodichain.lab.sim.shapes import CubeCfg, PlaneCfg, SphereCfg
from embodichain.utils.math import matrix_from_quat

from .diff_traj_opt import (
    DiffShotSpot,
    PELVIS_HEIGHT_M,
    SYM_CHANNEL_COUNT,
    UPPER_START_IDX,
    _ball_contact_attrs,
    _build_warmstart_sym_knots,
    _compute_smooth_parabolic_loss,
    _expand_sym_to_full,
    _extract_sym_limits,
    _make_spline_basis,
    _robot_contact_attrs,
    _shared_mujoco_options,
    _shooting_drive_maps,
    build_cradle_qpos,
)
from .scene import (
    DiffShotSceneCfg,
    build_backboard_cfg,
    build_hoop_rim_cfg,
    resolve_unitree_g1_source,
)
from .scoring import (
    HoopGeometryCfg,
    SHOT_TYPE_BANK,
    SHOT_TYPE_NONE,
    SHOT_TYPE_RIM_IN,
    SHOT_TYPE_SWISH,
    ShotScoreTracker,
)

__all__ = [
    "LEVEL1_16_SPOTS",
    "LEVEL2_UNSEEN_8_SPOTS",
    "ShootingPolicyNet",
    "replay_and_record_physical_rollouts",
    "run_level1_16spot_optimization",
    "run_level2_policy_training",
]

_SHOT_LABELS = {
    SHOT_TYPE_NONE: "MISS",
    SHOT_TYPE_SWISH: "SWISH",
    SHOT_TYPE_RIM_IN: "RIM-IN",
    SHOT_TYPE_BANK: "BANK SHOT",
}

# 16 spots spanning the full half-court from left baseline corner (+62 deg) to
# right baseline corner (-62 deg), across inner mid-range and deep perimeter arcs.
LEVEL1_16_SPOTS: tuple[DiffShotSpot, ...] = (
    # Inner mid-range tier (8 spots, ordered left -> right for wave/ripple shots)
    DiffShotSpot("L-Baseline (2.35m, +62 deg)", 2.35, 62.0, 0.0, 50.0),
    DiffShotSpot("L-ShortWing (2.05m, +46 deg)", 2.05, 46.0, 0.0, 51.0),
    DiffShotSpot("L-MidWing (2.45m, +32 deg)", 2.45, 32.0, 0.0, 49.5),
    DiffShotSpot("L-Elbow (2.15m, +16 deg)", 2.15, 16.0, 0.0, 50.5),
    DiffShotSpot("Free-Throw (2.00m, 0 deg)", 2.00, 0.0, 0.0, 51.0),
    DiffShotSpot("R-Elbow (2.25m, -16 deg)", 2.25, -16.0, 0.0, 50.0),
    DiffShotSpot("R-MidWing (2.55m, -34 deg)", 2.55, -34.0, 0.0, 49.0),
    DiffShotSpot("R-Baseline (2.35m, -62 deg)", 2.35, -62.0, 0.0, 50.0),
    # Outer perimeter tier (8 spots, ordered left -> right)
    DiffShotSpot("L-DeepCorner (3.05m, +56 deg)", 3.05, 56.0, 0.0, 48.0),
    DiffShotSpot("L-DeepWing (3.25m, +40 deg)", 3.25, 40.0, 0.0, 47.5),
    DiffShotSpot("L-Slot (3.40m, +22 deg)", 3.40, 22.0, 0.0, 47.0),
    DiffShotSpot("Top-Key L (3.55m, +6 deg)", 3.55, 6.0, 0.0, 46.5),
    DiffShotSpot("Top-Key R (3.50m, -8 deg)", 3.50, -8.0, 0.0, 46.5),
    DiffShotSpot("R-Slot (3.35m, -24 deg)", 3.35, -24.0, 0.0, 47.0),
    DiffShotSpot("R-DeepWing (3.20m, -40 deg)", 3.20, -40.0, 0.0, 47.5),
    DiffShotSpot("R-DeepCorner (3.00m, -56 deg)", 3.00, -56.0, 0.0, 48.0),
)

# 8 held-out unseen test spots for Level-2 Zero-Shot policy generalization.
# Distances & azimuths are intentionally distinct from the 16 spots above.
LEVEL2_UNSEEN_8_SPOTS: tuple[DiffShotSpot, ...] = (
    DiffShotSpot("Unseen-1 (2.12m, +54 deg)", 2.12, 54.0, 0.0, 50.5),
    DiffShotSpot("Unseen-2 (2.68m, +38 deg)", 2.68, 38.0, 0.0, 49.0),
    DiffShotSpot("Unseen-3 (3.12m, +26 deg)", 3.12, 26.0, 0.0, 47.8),
    DiffShotSpot("Unseen-4 (3.46m, +11 deg)", 3.46, 11.0, 0.0, 46.8),
    DiffShotSpot("Unseen-5 (2.30m, -9 deg)", 2.30, -9.0, 0.0, 50.0),
    DiffShotSpot("Unseen-6 (2.86m, -22 deg)", 2.86, -22.0, 0.0, 48.5),
    DiffShotSpot("Unseen-7 (3.28m, -36 deg)", 3.28, -36.0, 0.0, 47.3),
    DiffShotSpot("Unseen-8 (3.58m, -50 deg)", 3.58, -50.0, 0.0, 46.4),
)


class ShootingPolicyNet(nn.Module):
    """Compact residual MLP mapping continuous court target ``(d, entry_deg)`` to spline knots.

    Outputs residual knot offsets ``delta_knots (B, K, 8)`` and ``delta_log_tf (B,)``
    added smoothly on top of the analytical dip-to-push warmstart prior.
    """

    def __init__(self, num_knots: int = 8, hidden_dim: int = 64) -> None:
        super().__init__()
        self.num_knots = num_knots
        # Inputs: [d_norm, d_norm^2, entry_norm, sin_scale]
        self.trunk = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.head_knots = nn.Linear(hidden_dim, num_knots * SYM_CHANNEL_COUNT)
        self.head_tf = nn.Linear(hidden_dim, 1)
        # Near-zero residual initialization preserves initial hand-ball contact manifold.
        nn.init.zeros_(self.head_knots.weight)
        nn.init.zeros_(self.head_knots.bias)
        nn.init.zeros_(self.head_tf.weight)
        nn.init.zeros_(self.head_tf.bias)

    def forward(
        self,
        distances_m: torch.Tensor,
        entry_angles_deg: torch.Tensor,
        base_knots: torch.Tensor,
        base_log_tf: torch.Tensor,
        sym_low: torch.Tensor,
        sym_high: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_norm = (distances_m - 2.75) / 0.90
        e_norm = (entry_angles_deg - 48.5) / 4.0
        feats = torch.stack(
            (d_norm, d_norm * d_norm, e_norm, torch.tanh(d_norm)), dim=-1
        )
        h = self.trunk(feats)
        delta_k = 0.85 * torch.tanh(
            self.head_knots(h).view(-1, self.num_knots, SYM_CHANNEL_COUNT)
        )
        delta_tf = 0.45 * torch.tanh(self.head_tf(h).squeeze(-1))
        knots = torch.clamp(base_knots + delta_k, sym_low, sym_high)
        log_tf = (base_log_tf + delta_tf).clamp(math.log(0.45), math.log(1.45))
        return knots, log_tf


def _build_base_knots_from_distances(
    q0_tensor: torch.Tensor,
    distances_m: torch.Tensor,
    num_knots: int,
    sym_low: torch.Tensor,
    sym_high: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized warmstart knots ``(B, K, 8)`` and ``base_log_tf (B,)`` for arbitrary distances."""
    device = q0_tensor.device
    b_size = distances_m.shape[0]
    tau = torch.linspace(0.0, 1.0, num_knots, device=device)  # (K,)
    ramp = torch.sin((tau / 0.55).clamp(max=1.0) * (0.5 * math.pi)) ** 1.05  # (K,)
    open_ramp = ((tau - 0.35) / 0.35).clamp(0.0, 1.0)  # (K,)
    dist_scale = (0.90 + 0.14 * ((distances_m - 2.2) / 1.3)).view(b_size, 1)  # (B, 1)
    r = ramp.view(1, num_knots)
    o = open_ramp.view(1, num_knots)

    c0 = 0.42 - 0.72 * dist_scale * r
    c1 = 0.15 - 1.72 * dist_scale * r
    c2 = 0.05 + 0.24 * o.expand(b_size, -1)
    c3 = (-0.04 + 0.04 * r).expand(b_size, -1)
    c4 = (0.55 + 0.95 * r).expand(b_size, -1)
    c5 = (0.25 - 0.15 * r).expand(b_size, -1)
    c6 = (-0.20 + 0.65 * r).expand(b_size, -1)
    c7 = (0.12 - 0.10 * o).expand(b_size, -1)
    knots = torch.stack((c0, c1, c2, c3, c4, c5, c6, c7), dim=-1)
    knots = torch.clamp(knots, sym_low, sym_high)
    init_tf = (0.80 + 0.12 * ((distances_m - 2.2) / 1.3)).clamp(0.55, 1.25)
    return knots, torch.log(init_tf)


def _create_opt_sim_cfg(num_envs: int, precision: str = "fp32") -> SimulationManagerCfg:
    return SimulationManagerCfg(
        headless=True,
        device="cuda:0",
        num_envs=num_envs,
        arena_space=6.0,
        enable_ground_plane=False,
        render_cfg=RenderCfg(renderer="no-render"),
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=0.02,
            num_substeps=4,
            requires_grad=True,
            sync_to_renderer=False,
            collision_cfg=None,
            solver_cfg={
                "solver_type": "dexuni",
                "joint_mode": "dynamic",
                "request_body_acceleration": False,
                "mujoco_options": _shared_mujoco_options(),
                "adjoint": {
                    "enabled": True,
                    "precision": precision,
                    "refinement_steps": 1 if precision == "fp32_refined" else 0,
                    "check_residual": False,
                    "use_forward_cuda_graph": True,
                    "deterministic": True,
                    "unsupported_pair_policy": "warn",
                },
            },
        ),
    )


def _setup_opt_scene(
    sim: SimulationManager,
    g1_path: str,
    joint_names: tuple[str, ...],
    drives: dict[str, dict[str, float]],
    hoop_cfg: HoopGeometryCfg,
) -> None:
    sim.add_rigid_object(
        RigidObjectCfg(
            uid="ccd_sync_box",
            body_type="static",
            init_pos=(0.0, 0.0, -10.0),
            shape=CubeCfg(size=[0.1, 0.1, 0.1]),
        )
    )
    sim.add_robot(
        RobotCfg(
            uid="robot",
            fpath=g1_path,
            build_pk_chain=False,
            init_pos=(0.0, 0.0, PELVIS_HEIGHT_M),
            control_parts={"locomotion": list(joint_names)},
            asset_physics_mode="overlay",
            root_props=ArticulationRootPropertiesCfg(
                fixed_base=True, self_collision_enabled=False
            ),
            joint_drive_props=JointDrivePropertiesCfg(
                drive_type="force",
                target_mode="position",
                friction=0.0,
                limit_stiffness=0.0,
                limit_damping=0.0,
                **drives,
            ),
            attrs=_robot_contact_attrs(),
        )
    )
    sim.add_rigid_object(
        RigidObjectCfg(
            uid="basketball",
            body_type="dynamic",
            init_pos=(0.30, 0.0, 1.00),
            shape=SphereCfg(radius=hoop_cfg.ball_radius),
            attrs=_ball_contact_attrs(hoop_cfg),
        )
    )
    sim.prepare()


def run_level1_16spot_optimization(
    spots: tuple[DiffShotSpot, ...] = LEVEL1_16_SPOTS,
    *,
    num_iters: int = 135,
    horizon_steps: int = 18,
    num_knots: int = 8,
    lr: float = 0.028,
    snapshot_iters: tuple[int, ...] = (0, 12, 30, 55, 85, 134),
    output_dir: Path = Path("outputs/diffshot_director_data"),
    hoop: HoopGeometryCfg | None = None,
) -> dict[str, Any]:
    """Optimize 16 diverse half-court spots simultaneously and save iteration snapshots."""
    hoop_cfg = hoop or HoopGeometryCfg()
    num_envs = len(spots)
    g1_path, profile = resolve_unitree_g1_source()
    desc = profile["robot"]
    joint_names = tuple(desc["joint_names"])
    q0_all = build_cradle_qpos(joint_names, profile)
    drives = _shooting_drive_maps(joint_names, desc)

    snap_set = set(min(num_iters - 1, s) for s in snapshot_iters)
    snap_set.add(0)
    snap_set.add(num_iters - 1)

    t0 = time.perf_counter()
    with SimulationManager(_create_opt_sim_cfg(num_envs)) as sim:
        _setup_opt_scene(sim, g1_path, joint_names, drives, hoop_cfg)
        trans = DifferentiableDynamicsSession(
            sim,
            DifferentiationCfg(mode="dynamics", controlled_joints=joint_names),
            intervals=1,
        )
        view = trans.dynamics_view
        device = view.device
        origins = view.world_origins(0)
        qidx_all = view.joint_qpos_indices(joint_names)
        qball, dball, _ = view.free_joint_addresses("basketball")
        j_low, j_high = view.joint_limits(joint_names)
        sym_low, sym_high = _extract_sym_limits(j_low, j_high)

        q0_tensor = torch.tensor(q0_all, dtype=torch.float32, device=device)
        q0_legs = (
            q0_tensor[:UPPER_START_IDX]
            .view(1, 1, -1)
            .expand(num_envs, horizon_steps, -1)
        )

        mj_init = view.empty_mujoco_state(use_qpos0=True)
        mj_init[:, qidx_all] = q0_tensor.unsqueeze(0)
        st_probe = trans.functional_state_from_mujoco(mj_init)
        lh0, _ = view.body_poses(st_probe, "left_wrist_yaw_link", origin=origins)
        rh0, _ = view.body_poses(st_probe, "right_wrist_yaw_link", origin=origins)
        mid0 = 0.5 * (lh0 + rh0)
        ball_init_pelvis = mid0 + torch.tensor(
            [[0.095, 0.0, 0.115]], dtype=torch.float32, device=device
        )
        mj_init[:, qball : qball + 3] = ball_init_pelvis + origins
        mj_init[:, qball + 3 : qball + 7] = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device
        )

        hoop_target_pelvis = torch.tensor(
            [
                [
                    s.distance_m,
                    s.lateral_aim_offset_m,
                    hoop_cfg.rim_center[2] - PELVIS_HEIGHT_M,
                ]
                for s in spots
            ],
            dtype=torch.float32,
            device=device,
        )
        entry_angles = torch.tensor(
            [s.entry_angle_deg for s in spots], dtype=torch.float32, device=device
        )
        basis = _make_spline_basis(horizon_steps, num_knots, device)

        u_knots_init = _build_warmstart_sym_knots(q0_tensor, spots, num_knots, device)
        u_knots_init = torch.clamp(u_knots_init, sym_low, sym_high).detach()
        u_knots = u_knots_init.clone().requires_grad_(True)
        init_tf = torch.tensor(
            [0.80 + 0.12 * ((s.distance_m - 2.2) / 1.3) for s in spots],
            dtype=torch.float32,
            device=device,
        )
        log_tf = torch.log(init_tf).detach().clone().requires_grad_(True)

        optimizer = torch.optim.Adam(
            [
                {"params": [u_knots], "lr": lr},
                {"params": [log_tf], "lr": lr * 0.5},
            ]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_iters, eta_min=lr * 0.04
        )

        best_score = torch.full((num_envs,), float("inf"), device=device)
        best_knots = u_knots_init.clone()
        best_log_tf = log_tf.detach().clone()
        best_traj = torch.zeros(
            (num_envs, horizon_steps, len(joint_names)), device=device
        )
        best_opt_ball_vel = torch.zeros((num_envs, 3), device=device)
        best_rim_err = torch.full((num_envs,), float("inf"), device=device)

        history: list[dict[str, Any]] = []
        saved_snap_iters: list[int] = []
        saved_snap_trajs: list[np.ndarray] = []
        saved_snap_rim_err: list[np.ndarray] = []

        for it in range(num_iters):
            optimizer.zero_grad()
            knots_clamped = torch.clamp(u_knots, sym_low, sym_high)
            sym_traj = torch.einsum("tk,bkd->btd", basis, knots_clamped)
            u_full = _expand_sym_to_full(sym_traj, q0_legs)

            st = trans.functional_state_from_mujoco(mj_init)
            valid = torch.ones(num_envs, dtype=torch.bool, device=device)
            bv_hist: list[torch.Tensor] = []
            for step in range(horizon_steps):
                st, _ = trans.advance(st, {"target": u_full[:, step, :]})
                valid = valid & st.history["adjoint_valid"].to(dtype=torch.bool)
                if step >= horizon_steps - 3:
                    bv_hist.append(view.qvel(st)[:, dball : dball + 3])

            bp_last = view.qpos(st)[:, qball : qball + 3] - origins
            bv_prev2, bv_prev, bv_last = bv_hist[0], bv_hist[1], bv_hist[2]
            lh_last, _ = view.body_poses(st, "left_wrist_yaw_link", origin=origins)
            rh_last, _ = view.body_poses(st, "right_wrist_yaw_link", origin=origins)
            t_flight = torch.exp(log_tf).clamp(0.45, 1.45)

            shot_loss, metrics = _compute_smooth_parabolic_loss(
                bp_last,
                bv_last,
                bv_prev,
                bv_prev2,
                lh_last,
                rh_last,
                hoop_target_pelvis,
                entry_angles,
                t_flight,
            )
            d2 = u_knots[:, 2:, :] - 2.0 * u_knots[:, 1:-1, :] + u_knots[:, :-2, :]
            smooth_loss = 0.025 * (d2**2).sum(dim=(1, 2))
            start_anchor = 0.25 * ((u_knots[:, 0, :] - u_knots_init[:, 0, :]) ** 2).sum(
                dim=-1
            )

            per_env_loss = shot_loss + smooth_loss + start_anchor
            loss = torch.where(
                valid, per_env_loss, torch.zeros_like(per_env_loss)
            ).sum()
            loss.backward()

            with torch.no_grad():
                if u_knots.grad is not None:
                    g_norms = (
                        u_knots.grad.flatten(1)
                        .norm(dim=1, keepdim=True)
                        .clamp(min=1e-6)
                    )
                    u_knots.grad.mul_((2.5 / g_norms).clamp(max=1.0).view(-1, 1, 1))
                if log_tf.grad is not None:
                    log_tf.grad.clamp_(-1.5, 1.5)

            improved = valid & (shot_loss.detach() < best_score)
            if bool(improved.any()):
                best_score = torch.where(improved, shot_loss.detach(), best_score)
                best_rim_err = torch.where(
                    improved, metrics["rim_err"].detach(), best_rim_err
                )
                best_knots = torch.where(
                    improved.view(-1, 1, 1), knots_clamped.detach(), best_knots
                )
                best_log_tf = torch.where(improved, log_tf.detach(), best_log_tf)
                best_traj = torch.where(
                    improved.view(-1, 1, 1), u_full.detach(), best_traj
                )
                best_opt_ball_vel = torch.where(
                    improved.view(-1, 1), bv_last.detach(), best_opt_ball_vel
                )

            if it in snap_set:
                saved_snap_iters.append(it)
                # Use current iter trajectory for early/mid snapshots, and best per-spot
                # trajectory for the final snapshot so the finale shows the converged optima.
                if it == num_iters - 1:
                    saved_snap_trajs.append(best_traj.detach().cpu().numpy().copy())
                    saved_snap_rim_err.append(
                        best_rim_err.detach().cpu().numpy().copy()
                    )
                else:
                    saved_snap_trajs.append(u_full.detach().cpu().numpy().copy())
                    saved_snap_rim_err.append(
                        metrics["rim_err"].detach().cpu().numpy().copy()
                    )

            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                if it >= 12:
                    derailed = (metrics["rim_err"].detach() > 2.5) & (
                        metrics["rim_err"].detach() > best_rim_err + 0.8
                    )
                    if bool(derailed.any()):
                        u_knots.copy_(
                            torch.where(derailed.view(-1, 1, 1), best_knots, u_knots)
                        )
                        log_tf.copy_(torch.where(derailed, best_log_tf, log_tf))
                u_knots.clamp_(sym_low, sym_high)
                log_tf.clamp_(math.log(0.45), math.log(1.45))

            if it % 5 == 0 or it == num_iters - 1:
                errs = metrics["rim_err"].detach().cpu().numpy()
                sub10 = int((errs < 0.1073).sum())
                rec = {
                    "iter": it,
                    "loss_total": round(float(loss.item()), 3),
                    "mean_rim_err_m": round(float(errs.mean()), 4),
                    "max_rim_err_m": round(float(errs.max()), 4),
                    "below_swish_tol": sub10,
                    "rim_err_m": [round(float(x), 4) for x in errs],
                }
                history.append(rec)
                if it % 15 == 0 or it == num_iters - 1:
                    print(
                        f"[L1 16-spot iter {it:3d}/{num_iters}] mean_err={rec['mean_rim_err_m']:.4f}m "
                        f"max_err={rec['max_rim_err_m']:.4f}m | <=10.7cm: {sub10}/{num_envs} | "
                        f"best_max={float(best_rim_err.max()):.4f}m",
                        flush=True,
                    )

    elapsed = time.perf_counter() - t0
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "level1_16spots.npz",
        trajectories=best_traj.detach().cpu().numpy(),
        best_opt_ball_vel=best_opt_ball_vel.detach().cpu().numpy(),
        best_rim_err_m=best_rim_err.detach().cpu().numpy(),
        snapshot_iters=np.asarray(saved_snap_iters, dtype=np.int32),
        snapshot_trajectories=np.stack(saved_snap_trajs, axis=0),  # (S, 16, 18, 29)
        snapshot_rim_err_m=np.stack(saved_snap_rim_err, axis=0),  # (S, 16)
        q0_all=np.asarray(q0_all, dtype=np.float32),
        ball_init_pelvis=ball_init_pelvis[0].detach().cpu().numpy(),
        joint_names=np.asarray(joint_names),
    )
    meta = {
        "task": "level1_16spot_parallel_diff_opt",
        "num_spots": num_envs,
        "optimization_time_s": round(elapsed, 2),
        "best_rim_err_m": [round(float(x), 4) for x in best_rim_err.cpu()],
        "snapshot_iters": saved_snap_iters,
        "spots": [s.__dict__ for s in spots],
        "history": history,
    }
    (output_dir / "level1_16spots_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[L1 DONE] 16 spots optimized in {elapsed:.1f}s | "
        f"best_rim_err min={float(best_rim_err.min()):.4f}m, max={float(best_rim_err.max()):.4f}m",
        flush=True,
    )
    return meta


def run_level2_policy_training(
    unseen_spots: tuple[DiffShotSpot, ...] = LEVEL2_UNSEEN_8_SPOTS,
    *,
    batch_size: int = 12,
    num_iters: int = 160,
    horizon_steps: int = 18,
    num_knots: int = 8,
    lr: float = 2.5e-3,
    output_dir: Path = Path("outputs/diffshot_director_data"),
    hoop: HoopGeometryCfg | None = None,
) -> dict[str, Any]:
    """Train continuous ShootingPolicyNet through MR !1815 adjoint & infer zero-shot on unseen spots."""
    hoop_cfg = hoop or HoopGeometryCfg()
    g1_path, profile = resolve_unitree_g1_source()
    desc = profile["robot"]
    joint_names = tuple(desc["joint_names"])
    q0_all = build_cradle_qpos(joint_names, profile)
    drives = _shooting_drive_maps(joint_names, desc)

    d_min, d_max = 1.95, 3.60
    t0 = time.perf_counter()
    with SimulationManager(_create_opt_sim_cfg(batch_size)) as sim:
        _setup_opt_scene(sim, g1_path, joint_names, drives, hoop_cfg)
        trans = DifferentiableDynamicsSession(
            sim,
            DifferentiationCfg(mode="dynamics", controlled_joints=joint_names),
            intervals=1,
        )
        view = trans.dynamics_view
        device = view.device
        origins = view.world_origins(0)
        qidx_all = view.joint_qpos_indices(joint_names)
        qball, dball, _ = view.free_joint_addresses("basketball")
        j_low, j_high = view.joint_limits(joint_names)
        sym_low, sym_high = _extract_sym_limits(j_low, j_high)

        q0_tensor = torch.tensor(q0_all, dtype=torch.float32, device=device)
        q0_legs = (
            q0_tensor[:UPPER_START_IDX]
            .view(1, 1, -1)
            .expand(batch_size, horizon_steps, -1)
        )

        mj_init = view.empty_mujoco_state(use_qpos0=True)
        mj_init[:, qidx_all] = q0_tensor.unsqueeze(0)
        st_probe = trans.functional_state_from_mujoco(mj_init)
        lh0, _ = view.body_poses(st_probe, "left_wrist_yaw_link", origin=origins)
        rh0, _ = view.body_poses(st_probe, "right_wrist_yaw_link", origin=origins)
        mid0 = 0.5 * (lh0 + rh0)
        ball_init_pelvis = mid0 + torch.tensor(
            [[0.095, 0.0, 0.115]], dtype=torch.float32, device=device
        )
        mj_init[:, qball : qball + 3] = ball_init_pelvis + origins
        mj_init[:, qball + 3 : qball + 7] = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device
        )

        basis = _make_spline_basis(horizon_steps, num_knots, device)
        torch.manual_seed(42)
        policy = ShootingPolicyNet(num_knots=num_knots, hidden_dim=64).to(device)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_iters, eta_min=lr * 0.04
        )

        # Stratified bin edges for continuous distance resampling every iteration.
        bin_edges = torch.linspace(d_min, d_max, batch_size + 1, device=device)
        best_eval_mean = float("inf")
        best_state_dict: dict[str, torch.Tensor] | None = None
        history: list[dict[str, Any]] = []

        for it in range(num_iters):
            optimizer.zero_grad()
            # Stratified uniform continuous distances across [1.95 m, 3.60 m] every iter!
            if it == num_iters - 1:
                # Deterministic grid check on last iter.
                dists = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            else:
                u_rand = torch.rand(batch_size, device=device)
                dists = bin_edges[:-1] + u_rand * (bin_edges[1:] - bin_edges[:-1])
            # Smooth target entry angle schedule: 51 deg near -> 46.3 deg far.
            entries = 51.0 - 4.7 * ((dists - d_min) / (d_max - d_min))

            base_knots, base_log_tf = _build_base_knots_from_distances(
                q0_tensor, dists, num_knots, sym_low, sym_high
            )
            knots, log_tf = policy(
                dists, entries, base_knots, base_log_tf, sym_low, sym_high
            )
            sym_traj = torch.einsum("tk,bkd->btd", basis, knots)
            u_full = _expand_sym_to_full(sym_traj, q0_legs)

            hoop_target_pelvis = torch.stack(
                (
                    dists,
                    torch.zeros_like(dists),
                    torch.full_like(dists, hoop_cfg.rim_center[2] - PELVIS_HEIGHT_M),
                ),
                dim=-1,
            )

            st = trans.functional_state_from_mujoco(mj_init)
            valid = torch.ones(batch_size, dtype=torch.bool, device=device)
            bv_hist: list[torch.Tensor] = []
            for step in range(horizon_steps):
                st, _ = trans.advance(st, {"target": u_full[:, step, :]})
                valid = valid & st.history["adjoint_valid"].to(dtype=torch.bool)
                if step >= horizon_steps - 3:
                    bv_hist.append(view.qvel(st)[:, dball : dball + 3])

            bp_last = view.qpos(st)[:, qball : qball + 3] - origins
            bv_prev2, bv_prev, bv_last = bv_hist[0], bv_hist[1], bv_hist[2]
            lh_last, _ = view.body_poses(st, "left_wrist_yaw_link", origin=origins)
            rh_last, _ = view.body_poses(st, "right_wrist_yaw_link", origin=origins)
            t_flight = torch.exp(log_tf).clamp(0.45, 1.45)

            shot_loss, metrics = _compute_smooth_parabolic_loss(
                bp_last,
                bv_last,
                bv_prev,
                bv_prev2,
                lh_last,
                rh_last,
                hoop_target_pelvis,
                entries,
                t_flight,
            )
            d2 = knots[:, 2:, :] - 2.0 * knots[:, 1:-1, :] + knots[:, :-2, :]
            smooth_loss = 0.025 * (d2**2).sum(dim=(1, 2))
            start_anchor = 0.25 * ((knots[:, 0, :] - base_knots[:, 0, :]) ** 2).sum(
                dim=-1
            )
            per_env_loss = shot_loss + smooth_loss + start_anchor
            loss = torch.where(
                valid, per_env_loss, torch.zeros_like(per_env_loss)
            ).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=4.0)

            mean_err = float(metrics["rim_err"].detach().mean().item())
            max_err = float(metrics["rim_err"].detach().max().item())
            if bool(valid.all()) and mean_err < best_eval_mean:
                best_eval_mean = mean_err
                best_state_dict = {
                    k: v.detach().cpu().clone() for k, v in policy.state_dict().items()
                }

            optimizer.step()
            scheduler.step()

            if it % 5 == 0 or it == num_iters - 1:
                rec = {
                    "iter": it,
                    "loss_mean": round(float(loss.item()), 4),
                    "mean_rim_err_m": round(mean_err, 4),
                    "max_rim_err_m": round(max_err, 4),
                    "below_swish_tol": int(
                        (metrics["rim_err"].detach() < 0.1073).sum().item()
                    ),
                }
                history.append(rec)
                if it % 15 == 0 or it == num_iters - 1:
                    print(
                        f"[L2 Policy iter {it:3d}/{num_iters}] mean_err={mean_err:.4f}m "
                        f"max_err={max_err:.4f}m | <=10.7cm: {rec['below_swish_tol']}/{batch_size} | "
                        f"best_mean={best_eval_mean:.4f}m",
                        flush=True,
                    )

        # Load best policy weights and perform zero-shot inference on the 8 UNSEEN spots!
        if best_state_dict is not None:
            policy.load_state_dict(best_state_dict)
        policy.eval()
        with torch.no_grad():
            t_inf0 = time.perf_counter()
            u_dists = torch.tensor(
                [s.distance_m for s in unseen_spots], dtype=torch.float32, device=device
            )
            u_entries = torch.tensor(
                [s.entry_angle_deg for s in unseen_spots],
                dtype=torch.float32,
                device=device,
            )
            u_base_k, u_base_tf = _build_base_knots_from_distances(
                q0_tensor, u_dists, num_knots, sym_low, sym_high
            )
            u_k, _ = policy(u_dists, u_entries, u_base_k, u_base_tf, sym_low, sym_high)
            u_sym = torch.einsum("tk,bkd->btd", basis, u_k)
            u_legs = (
                q0_tensor[:UPPER_START_IDX]
                .view(1, 1, -1)
                .expand(len(unseen_spots), horizon_steps, -1)
            )
            unseen_trajs = _expand_sym_to_full(u_sym, u_legs).cpu().numpy()
            torch.cuda.synchronize()
            inf_ms = (time.perf_counter() - t_inf0) * 1000.0

    elapsed = time.perf_counter() - t0
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": policy.state_dict(),
            "num_knots": num_knots,
            "hidden_dim": 64,
            "d_min": d_min,
            "d_max": d_max,
        },
        output_dir / "level2_shooting_policy.pt",
    )
    np.savez_compressed(
        output_dir / "level2_unseen_8spots.npz",
        trajectories=unseen_trajs,
        q0_all=np.asarray(q0_all, dtype=np.float32),
        ball_init_pelvis=ball_init_pelvis[0].detach().cpu().numpy(),
        joint_names=np.asarray(joint_names),
    )
    meta = {
        "task": "level2_continuous_policy_zeroshot",
        "training_time_s": round(elapsed, 2),
        "best_train_mean_rim_err_m": round(best_eval_mean, 4),
        "zero_shot_inference_ms_for_8_spots": round(inf_ms, 3),
        "unseen_spots": [s.__dict__ for s in unseen_spots],
        "history": history,
    }
    (output_dir / "level2_policy_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[L2 DONE] Policy trained in {elapsed:.1f}s | best_mean={best_eval_mean:.4f}m | "
        f"zero-shot inference (8 unseen spots) = {inf_ms:.2f} ms",
        flush=True,
    )
    return meta


def replay_and_record_physical_rollouts(
    spots: tuple[DiffShotSpot, ...],
    trajectories: np.ndarray,
    q0_all: np.ndarray,
    ball_init_pelvis: np.ndarray,
    joint_names: tuple[str, ...],
    *,
    total_steps: int = 90,
    hoop: HoopGeometryCfg | None = None,
) -> dict[str, Any]:
    """Run headless physical DexUni validation and record full per-step poses for RT rendering.

    Records exact physical trajectories ``robot_qpos (T, N, 29)``, ``ball_pose (T, N, 7)``,
    ``robot_root_pose (N, 7)`` and scoring telemetry for all ``N`` spots in isolated
    physical arenas (zero ball-to-ball interference, zero scripted ball velocity).
    """
    hoop_cfg = hoop or HoopGeometryCfg()
    num_envs, t_opt, _ = trajectories.shape
    g1_path, profile = resolve_unitree_g1_source()
    drives = _shooting_drive_maps(joint_names, profile["robot"])
    scene_cfg = DiffShotSceneCfg(
        num_envs=num_envs, renderer="no-render", headless=True, hoop=hoop_cfg
    )

    sim_cfg = SimulationManagerCfg(
        headless=True,
        device="cuda:0",
        num_envs=num_envs,
        arena_space=12.0,
        enable_ground_plane=False,
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=0.02,
            num_substeps=4,
            use_cuda_graph=False,
            sync_to_renderer=False,
            solver_cfg={
                "solver_type": "dexuni",
                "joint_mode": "dynamic",
                "mujoco_options": _shared_mujoco_options(),
            },
        ),
        render_cfg=RenderCfg(renderer="no-render"),
    )

    with SimulationManager(sim_cfg) as sim:
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="court_floor",
                body_type="static",
                init_pos=(0.0, 0.0, 0.0),
                shape=PlaneCfg(size=[24.0, 24.0]),
                attrs=RigidBodyPhysicsCfg(
                    collision_props=NewtonCollisionPropertiesCfg(condim=4, priority=0),
                    material_props=NewtonRigidBodyMaterialCfg(
                        dynamic_friction=0.95,
                        solref=(0.015, 1.0),
                        solimp=(0.95, 0.99, 0.001, 0.5, 2.0),
                        solmix=0.0,
                    ),
                ),
            )
        )
        sim.add_rigid_object(build_hoop_rim_cfg(scene_cfg))
        sim.add_rigid_object(build_backboard_cfg(scene_cfg))
        basketball = sim.add_rigid_object(
            RigidObjectCfg(
                uid="basketball",
                body_type="dynamic",
                init_pos=(-2.5, 0.0, 1.05),
                shape=SphereCfg(radius=hoop_cfg.ball_radius),
                attrs=_ball_contact_attrs(hoop_cfg),
            )
        )
        robot = sim.add_robot(
            RobotCfg(
                uid="robot",
                fpath=g1_path,
                build_pk_chain=False,
                init_pos=(-2.8, 0.0, PELVIS_HEIGHT_M),
                init_qpos=q0_all.tolist(),
                init_qpos_joint_names=list(joint_names),
                control_parts={"locomotion": list(joint_names)},
                asset_physics_mode="overlay",
                root_props=ArticulationRootPropertiesCfg(
                    fixed_base=True, self_collision_enabled=False
                ),
                joint_drive_props=JointDrivePropertiesCfg(
                    drive_type="force",
                    target_mode="position",
                    friction=0.0,
                    limit_stiffness=0.0,
                    limit_damping=0.0,
                    **drives,
                ),
                attrs=_robot_contact_attrs(),
            )
        )
        rim_sensor = sim.add_sensor(
            ContactSensorCfg(
                uid="ball_rim_contact",
                rigid_uid_list=["basketball", "hoop_rim"],
                filter_need_both_actor=True,
                max_contacts_per_env=32,
            )
        )
        bb_sensor = sim.add_sensor(
            ContactSensorCfg(
                uid="ball_backboard_contact",
                rigid_uid_list=["basketball", "backboard"],
                filter_need_both_actor=True,
                max_contacts_per_env=32,
            )
        )
        sim.prepare()
        device = torch.device(sim.device)
        tracker = ShotScoreTracker(num_envs, hoop_cfg, device=device)

        robot_poses = torch.zeros((num_envs, 7), dtype=torch.float32, device=device)
        ball_poses = torch.zeros((num_envs, 7), dtype=torch.float32, device=device)
        rel_ball = torch.tensor(ball_init_pelvis, dtype=torch.float32, device=device)
        for i, spot in enumerate(spots):
            az = math.radians(spot.azimuth_deg)
            rx = hoop_cfg.rim_center[0] - spot.distance_m * math.cos(az)
            ry = hoop_cfg.rim_center[1] + spot.distance_m * math.sin(az)
            yaw = math.atan2(hoop_cfg.rim_center[1] - ry, hoop_cfg.rim_center[0] - rx)
            robot_poses[i, 0] = rx
            robot_poses[i, 1] = ry
            robot_poses[i, 2] = PELVIS_HEIGHT_M
            robot_poses[i, 5] = math.sin(0.5 * yaw)
            robot_poses[i, 6] = math.cos(0.5 * yaw)
            rot_i = matrix_from_quat(robot_poses[i : i + 1, 3:7])[0]
            ball_poses[i, :3] = robot_poses[i, :3] + rot_i @ rel_ball
            ball_poses[i, 6] = 1.0

        j_map = torch.tensor(
            [joint_names.index(n) for n in robot.joint_names], device=device
        )
        q0_robot = torch.tensor(q0_all, dtype=torch.float32, device=device)[j_map]
        trajs_t = torch.tensor(trajectories, dtype=torch.float32, device=device)[
            ..., j_map
        ]

        robot.set_state(
            env_ids=list(range(num_envs)),
            root_pose=robot_poses,
            qpos=q0_robot.unsqueeze(0).repeat(num_envs, 1),
            target_qpos=q0_robot.unsqueeze(0).repeat(num_envs, 1),
            clear_dynamics=True,
        )
        basketball.set_local_pose(ball_poses)
        basketball.set_velocity(
            lin_vel=torch.zeros((num_envs, 3), device=device),
            ang_vel=torch.zeros((num_envs, 3), device=device),
        )
        tracker.reset()

        rec_qpos = np.zeros(
            (total_steps + 1, num_envs, len(robot.joint_names)), dtype=np.float32
        )
        rec_ball = np.zeros((total_steps + 1, num_envs, 7), dtype=np.float32)
        rec_qpos[0] = q0_robot.unsqueeze(0).repeat(num_envs, 1).cpu().numpy()
        rec_ball[0] = ball_poses.cpu().numpy()
        score_step = np.full((num_envs,), -1, dtype=np.int32)

        for step in range(total_steps):
            tgt = trajs_t[:, min(step, t_opt - 1), :]
            robot.set_qpos(tgt, target=True)
            sim.update(step=1)

            bpose = basketball.get_local_pose()
            bv = basketball.body_data.lin_vel
            rec_qpos[step + 1] = robot.get_qpos().detach().cpu().numpy()
            rec_ball[step + 1] = bpose.detach().cpu().numpy()

            rim_sensor.update()
            bb_sensor.update()
            r_hit = rim_sensor.get_data()["is_valid"].to(device=device).any(dim=-1)
            b_hit = bb_sensor.get_data()["is_valid"].to(device=device).any(dim=-1)
            prev_sc = tracker.scored.clone()
            tracker.update(bpose[:, :3], bv, rim_contact=r_hit, backboard_contact=b_hit)
            newly = tracker.scored & (~prev_sc)
            for i in range(num_envs):
                if bool(newly[i].item()) and score_step[i] < 0:
                    score_step[i] = step + 1

        results: list[dict[str, Any]] = []
        for i, spot in enumerate(spots):
            rad_e = float(tracker.crossing_radial_error[i].item())
            ang_e = float(tracker.entry_angle_deg[i].item())
            results.append(
                {
                    "env": i,
                    "label": spot.label,
                    "distance_m": spot.distance_m,
                    "azimuth_deg": spot.azimuth_deg,
                    "scored": bool(tracker.scored[i].item()),
                    "shot_type": _SHOT_LABELS[int(tracker.shot_type[i].item())],
                    "score_step": int(score_step[i]),
                    "apex_z_m": round(float(tracker.apex_z[i].item()), 3),
                    "min_rim_dist_m": round(float(tracker.min_rim_dist[i].item()), 4),
                    "crossing_radial_error_m": (
                        None if math.isnan(rad_e) else round(rad_e, 4)
                    ),
                    "entry_angle_deg": None if math.isnan(ang_e) else round(ang_e, 1),
                }
            )

    makes = sum(1 for r in results if r["scored"])
    swishes = sum(1 for r in results if r["shot_type"] == "SWISH")
    return {
        "num_spots": num_envs,
        "makes": makes,
        "swishes": swishes,
        "accuracy": round(makes / max(1, num_envs), 3),
        "spots": results,
        "robot_joint_names": tuple(robot.joint_names),
        "robot_root_pose": robot_poses.cpu().numpy(),
        "rec_qpos": rec_qpos,
        "rec_ball": rec_ball,
        "score_step": score_step,
    }


def validate_all_saved(
    output_dir: Path = Path("outputs/diffshot_director_data"),
) -> dict[str, Any]:
    """Validate Level-1 16-spot snapshots & finale + Level-2 8 unseen spots and save recordings."""
    summary: dict[str, Any] = {}

    l1_path = output_dir / "level1_16spots.npz"
    if l1_path.exists():
        d1 = np.load(l1_path, allow_pickle=False)
        jnames = tuple(str(x) for x in d1["joint_names"].tolist())
        q0_all = d1["q0_all"]
        ball_p = d1["ball_init_pelvis"]
        snap_iters = d1["snapshot_iters"]
        snap_trajs = d1["snapshot_trajectories"]  # (S, 16, 18, 29)

        snap_balls = []
        snap_qpos = []
        snap_makes = []
        snap_scores = []
        snap_reports = []
        robot_root_pose = None
        robot_jnames = None
        for s_idx, it in enumerate(snap_iters):
            rec = replay_and_record_physical_rollouts(
                LEVEL1_16_SPOTS,
                snap_trajs[s_idx],
                q0_all,
                ball_p,
                jnames,
                total_steps=90,
            )
            snap_balls.append(rec["rec_ball"])
            snap_qpos.append(rec["rec_qpos"])
            snap_makes.append(rec["makes"])
            snap_scores.append(rec["score_step"])
            robot_root_pose = rec["robot_root_pose"]
            robot_jnames = rec["robot_joint_names"]
            snap_reports.append(
                {
                    "iter": int(it),
                    "makes": rec["makes"],
                    "swishes": rec["swishes"],
                    "accuracy": rec["accuracy"],
                    "spots": rec["spots"],
                }
            )
            print(
                f"[VALIDATE L1 iter {int(it):3d}] makes={rec['makes']}/16 "
                f"(swish={rec['swishes']}/16)",
                flush=True,
            )

        np.savez_compressed(
            output_dir / "level1_16spots_recordings.npz",
            snapshot_iters=snap_iters,
            snapshot_rec_ball=np.stack(snap_balls, axis=0),  # (S, T+1, 16, 7)
            snapshot_rec_qpos=np.stack(snap_qpos, axis=0),  # (S, T+1, 16, 29)
            snapshot_score_step=np.stack(snap_scores, axis=0),  # (S, 16)
            robot_root_pose=robot_root_pose,
            robot_joint_names=np.asarray(robot_jnames),
        )
        summary["level1"] = snap_reports

    l2_path = output_dir / "level2_unseen_8spots.npz"
    if l2_path.exists():
        d2 = np.load(l2_path, allow_pickle=False)
        jnames = tuple(str(x) for x in d2["joint_names"].tolist())
        rec2 = replay_and_record_physical_rollouts(
            LEVEL2_UNSEEN_8_SPOTS,
            d2["trajectories"],
            d2["q0_all"],
            d2["ball_init_pelvis"],
            jnames,
            total_steps=90,
        )
        print(
            f"[VALIDATE L2 ZERO-SHOT UNSEEN] makes={rec2['makes']}/8 "
            f"(swish={rec2['swishes']}/8)",
            flush=True,
        )
        np.savez_compressed(
            output_dir / "level2_unseen_8spots_recordings.npz",
            rec_ball=rec2["rec_ball"],
            rec_qpos=rec2["rec_qpos"],
            score_step=rec2["score_step"],
            robot_root_pose=rec2["robot_root_pose"],
            robot_joint_names=np.asarray(rec2["robot_joint_names"]),
        )
        summary["level2_unseen"] = {
            "makes": rec2["makes"],
            "swishes": rec2["swishes"],
            "accuracy": rec2["accuracy"],
            "spots": rec2["spots"],
        }

    (output_dir / "generalization_validation_report.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== GENERALIZATION VALIDATION SUMMARY ===", flush=True)
    if "level1" in summary:
        print(
            f"Level 1 (16 spots): final makes = {summary['level1'][-1]['makes']}/16 "
            f"(swish = {summary['level1'][-1]['swishes']}/16)",
            flush=True,
        )
    if "level2_unseen" in summary:
        print(
            f"Level 2 (8 UNSEEN zero-shot spots): makes = {summary['level2_unseen']['makes']}/8 "
            f"(swish = {summary['level2_unseen']['swishes']}/8)",
            flush=True,
        )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Level-1 16-spot differentiable optimization and Level-2 continuous policy training."
    )
    parser.add_argument(
        "--task",
        choices=("both", "level1", "level2", "validate"),
        default="both",
    )
    parser.add_argument("--l1-iters", type=int, default=135)
    parser.add_argument("--l2-iters", type=int, default=160)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/diffshot_director_data"),
    )
    args = parser.parse_args(argv)

    if args.task in ("both", "level1"):
        run_level1_16spot_optimization(num_iters=args.l1_iters, output_dir=args.output)
    if args.task in ("both", "level2"):
        run_level2_policy_training(num_iters=args.l2_iters, output_dir=args.output)
    if args.task in ("both", "validate"):
        validate_all_saved(output_dir=args.output)


if __name__ == "__main__":
    main()
