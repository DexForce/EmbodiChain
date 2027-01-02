# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Closed-loop Unitree G1 humanoid basketball shooting via Phase-1 GradientMPC.

Verifies that :class:`embodichain.lab.sim.mpc.GradientMPCPlanner` completes the
contact-rich 17-DOF Unitree G1 overhead jump-shot task across multiple half-court
spots and recovers online from an unmodeled mid-shot shooting-arm actuator
perturbation into physical 16-segment hollow-rim **SWISH** shots in independent
non-differentiable DexUni court replay.

Run::

    python -m examples.sim.diffshot.diff_mpc_shoot --output outputs/diffshot_mpc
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

from embodichain.compute.trajectory import (
    BSplineTrajectoryParam,
    BSplineTrajectorySpec,
)
from embodichain.lab.differentiation import DifferentiationCfg
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    RigidObjectCfg,
    RobotCfg,
)
from embodichain.lab.sim.diff import (
    BatchedOptGuardCfg,
    DifferentiableDynamicsSession,
    DifferentiableRollout,
    verify_trajectory_parity,
)
from embodichain.lab.sim.mpc import (
    GradientMPCCfg,
    GradientMPCPlanner,
    MPCProblem,
)
from embodichain.lab.sim.sensors import ContactSensorCfg
from embodichain.lab.sim.shapes import CubeCfg, PlaneCfg, SphereCfg

from .diff_overhead_16spot import (
    DiffShotSpot,
    NUM_KNOTS,
    OVERHEAD_16_SPOTS,
    PELVIS_HEIGHT_M,
    UPPER_DOF_COUNT,
    UPPER_START_IDX,
    _ball_contact_attrs,
    _build_stable_warmstart_knots,
    _compute_ball_init_pelvis,
    _compute_stable_overhead_loss,
    _robot_contact_attrs,
    _shared_mujoco_options,
    _shooting_drive_maps_stable,
    _stable_upper_bounds,
    build_stable_shot_pocket_qpos,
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
    compute_min_rim_clearance_m,
)

__all__ = [
    "DEFAULT_MPC_G1_SPOTS",
    "run_g1_shooting_mpc_verification",
]

# Diverse half-court spots (Free-Throw + L-MidWing + R-MidWing + L-DeepWing).
DEFAULT_MPC_G1_SPOTS: tuple[DiffShotSpot, ...] = (
    OVERHEAD_16_SPOTS[4],  # Free-Throw (2.00m, 0 deg)
    OVERHEAD_16_SPOTS[2],  # L-MidWing (2.35m, +32 deg)
    OVERHEAD_16_SPOTS[6],  # R-MidWing (2.40m, -34 deg)
    OVERHEAD_16_SPOTS[9],  # L-DeepWing (2.95m, +40 deg)
)

_SHOT_LABELS = {
    SHOT_TYPE_NONE: "MISS",
    SHOT_TYPE_SWISH: "SWISH",
    SHOT_TYPE_RIM_IN: "RIM-IN",
    SHOT_TYPE_BANK: "BANK SHOT",
}

# Unmodeled shooting-arm target offset injected briefly during early lift (keeps
# the ball cradled in-hand while knocking an open-loop shot off the rim).
DEFAULT_ARM_DISTURB_STEPS: tuple[int, ...] = (2,)
DEFAULT_ARM_DISTURB_MAP: dict[str, float] = {
    "right_shoulder_pitch_joint": 0.065,
    "right_shoulder_yaw_joint": 0.055,
    "right_elbow_joint": -0.065,
}


def _build_arm_disturb_vector(
    joint_names: tuple[str, ...], device: torch.device
) -> torch.Tensor:
    vec = torch.zeros((1, len(joint_names)), dtype=torch.float32, device=device)
    for jname, delta in DEFAULT_ARM_DISTURB_MAP.items():
        if jname in joint_names:
            vec[0, joint_names.index(jname)] = float(delta)
    return vec


def _run_g1_mpc_rollout(
    spots: tuple[DiffShotSpot, ...],
    *,
    horizon_steps: int = 22,
    active_mpc_steps: int = 7,
    warm_start_iters: int = 70,
    online_iters: int = 14,
    lr: float = 0.028,
    disturb_steps: tuple[int, ...] = DEFAULT_ARM_DISTURB_STEPS,
) -> dict[str, Any]:
    """Run shrinking-horizon GradientMPC on Unitree G1 shooting (+ open-loop baseline)."""
    hoop = HoopGeometryCfg()
    num_envs = len(spots)
    g1_path, profile = resolve_unitree_g1_source()
    desc = profile["robot"]
    joint_names = tuple(desc["joint_names"])
    q0_all = build_stable_shot_pocket_qpos(joint_names, profile)
    drives = _shooting_drive_maps_stable(joint_names, desc)

    hoop_targets = [
        [
            spot.distance_m,
            spot.lateral_aim_offset_m,
            hoop.rim_center[2] - PELVIS_HEIGHT_M,
        ]
        for spot in spots
    ]
    entry_angles_list = [spot.entry_angle_deg for spot in spots]

    sim_cfg = SimulationManagerCfg(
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
                    "precision": "fp32",
                    "refinement_steps": 0,
                    "check_residual": False,
                    "use_forward_cuda_graph": True,
                    "deterministic": True,
                    "unsupported_pair_policy": "warn",
                },
            },
        ),
    )

    t0 = time.perf_counter()
    with SimulationManager(sim_cfg) as sim:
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
                init_pos=(0.30, 0.0, 1.25),
                shape=SphereCfg(radius=hoop.ball_radius),
                attrs=_ball_contact_attrs(hoop),
            )
        )
        sim.prepare()
        session = DifferentiableDynamicsSession(
            sim,
            DifferentiationCfg(mode="dynamics", controlled_joints=joint_names),
            intervals=1,
        )
        view = session.dynamics_view
        device = view.device
        origins = view.world_origins(0)
        qidx_all = view.joint_qpos_indices(joint_names)
        qball, dball, _ = view.free_joint_addresses("basketball")
        j_low, j_high = view.joint_limits(joint_names)
        up_low, up_high = _stable_upper_bounds(j_low, j_high, device)

        q0_tensor = torch.tensor(q0_all, dtype=torch.float32, device=device)
        u0_q = (
            q0_tensor[UPPER_START_IDX:]
            .view(1, 1, UPPER_DOF_COUNT)
            .repeat(num_envs, 1, 1)
        )
        arm_disturb_vec = _build_arm_disturb_vector(joint_names, device)

        q_legs_seq = (
            q0_tensor[:UPPER_START_IDX]
            .view(1, 1, -1)
            .repeat(num_envs, horizon_steps, 1)
        )
        for stp in range(horizon_steps):
            ext = math.sin(min(1.0, stp / max(1, horizon_steps * 0.60)) * 0.5 * math.pi)
            q_legs_seq[:, stp, 0] = -0.22 + 0.12 * ext
            q_legs_seq[:, stp, 3] = 0.44 - 0.24 * ext
            q_legs_seq[:, stp, 4] = -0.22 + 0.12 * ext
            q_legs_seq[:, stp, 6] = -0.22 + 0.12 * ext
            q_legs_seq[:, stp, 9] = 0.44 - 0.24 * ext
            q_legs_seq[:, stp, 10] = -0.22 + 0.12 * ext

        mj_init = view.empty_mujoco_state(use_qpos0=True)
        mj_init[:, qidx_all] = q0_tensor.unsqueeze(0)
        st_probe = session.state_from_mujoco(mj_init)
        lh0, _ = view.body_poses(st_probe, "left_wrist_yaw_link", origin=origins)
        rh0, _ = view.body_poses(st_probe, "right_wrist_yaw_link", origin=origins)
        ball_init_pelvis = _compute_ball_init_pelvis(lh0, rh0)
        mj_init[:, qball : qball + 3] = ball_init_pelvis + origins
        mj_init[:, qball + 3 : qball + 7] = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]], device=device
        )
        initial_state = session.state_from_mujoco(mj_init)

        hoop_target_pelvis = torch.tensor(
            hoop_targets, dtype=torch.float32, device=device
        )
        entry_angles = torch.tensor(
            entry_angles_list, dtype=torch.float32, device=device
        )
        spline_param = BSplineTrajectoryParam(
            BSplineTrajectorySpec(
                num_steps=horizon_steps,
                num_knots=NUM_KNOTS,
                start_repeat=2,
                end_repeat=2,
                pin_start_indices=(0, 1, 2),
            ),
            device=device,
        )
        uk_ref = torch.clamp(
            _build_stable_warmstart_knots(q0_tensor, spots, NUM_KNOTS, device),
            up_low,
            up_high,
        ).detach()
        with torch.no_grad():
            warm_up_all, _ = spline_param.evaluate(
                uk_ref, start_values=u0_q, low=up_low, high=up_high
            )
            warm_controls_all = torch.cat([q_legs_seq, warm_up_all], dim=-1)
        init_tf = torch.tensor(
            [0.74 + 0.14 * ((s.distance_m - 2.05) / 1.10) for s in spots],
            dtype=torch.float32,
            device=device,
        )

        planner = GradientMPCPlanner(
            session,
            GradientMPCCfg(
                num_iters=online_iters,
                warm_start_iters=warm_start_iters,
                lr=lr,
                aux_lr_scale=0.55,
                momentum_decay=0.35,
                tail_states=3,
                guard=BatchedOptGuardCfg(
                    max_grad_norm=2.2,
                    aux_grad_clip=1.5,
                    rollback_on_invalid=True,
                    rollback_after_iter=4,
                    rollback_metric_key="rim_err",
                    rollback_abs_threshold=2.2,
                    rollback_delta_threshold=0.7,
                ),
            ),
        )
        planner.reset(uk_ref.clone(), aux_params={"log_tf": torch.log(init_tf)})

        executed_controls = torch.zeros(
            (num_envs, horizon_steps, len(joint_names)),
            dtype=torch.float32,
            device=device,
        )
        open_loop_controls: torch.Tensor | None = None
        tick_ms_list: list[float] = []
        tick_rim_cm: list[list[float]] = []

        plant_state = initial_state
        last_planned_suffix: torch.Tensor | None = None
        open_loop_valid_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
        mpc_ever_valid_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
        max_disturb_step = max(disturb_steps) if disturb_steps else -1

        for step in range(horizon_steps):
            if step < active_mpc_steps:
                rem = horizon_steps - step
                obs_state = session.state_from_mujoco(
                    view.mujoco_state(plant_state).detach()
                )

                def _decode(
                    u_knots: torch.Tensor, *, _s: int = step, _rem: int = rem
                ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
                    up_traj, uk_eff = spline_param.evaluate(
                        u_knots,
                        start_values=u0_q,
                        low=up_low,
                        high=up_high,
                        start_step=_s,
                        horizon_steps=_rem,
                    )
                    legs_slice = q_legs_seq[:, _s : _s + _rem, :]
                    return torch.cat([legs_slice, up_traj], dim=-1), (up_traj, uk_eff)

                def _evaluate(
                    rollout: DifferentiableRollout,
                    decoded_aux: tuple[torch.Tensor, torch.Tensor],
                    aux_vars: dict[str, torch.Tensor],
                ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                    up_traj, uk_eff = decoded_aux
                    st_prev2, st_prev, st_last = rollout.states
                    bp_last = view.qpos(st_last)[:, qball : qball + 3] - origins
                    bv_prev2 = view.qvel(st_prev2)[:, dball : dball + 3]
                    bv_prev = view.qvel(st_prev)[:, dball : dball + 3]
                    bv_last = view.qvel(st_last)[:, dball : dball + 3]
                    _, bw_last = view.body_velocities(st_last, "basketball")
                    lh_last, _ = view.body_poses(
                        st_last, "left_wrist_yaw_link", origin=origins
                    )
                    rh_last, _ = view.body_poses(
                        st_last, "right_wrist_yaw_link", origin=origins
                    )
                    t_flight = torch.exp(aux_vars["log_tf"]).clamp(0.48, 1.42)
                    return _compute_stable_overhead_loss(
                        bp_last,
                        bv_last,
                        bw_last,
                        bv_prev,
                        bv_prev2,
                        lh_last,
                        rh_last,
                        hoop_target_pelvis,
                        entry_angles,
                        t_flight,
                        up_traj,
                        uk_eff,
                        uk_ref,
                        u0_q,
                    )

                prob = MPCProblem(
                    decode_controls=_decode,
                    evaluate_rollout=_evaluate,
                    param_low=up_low,
                    param_high=up_high,
                    aux_bounds={"log_tf": (math.log(0.48), math.log(1.42))},
                    horizon_steps=rem,
                )
                if step == 0:
                    step_iters = warm_start_iters
                elif step <= max_disturb_step:
                    step_iters = 2
                else:
                    step_iters = online_iters
                res = planner.plan(
                    obs_state, prob, num_iters=step_iters, horizon_steps=rem
                )
                assert res.action is not None and res.planned_controls is not None
                tick_valid = res.valid_mask.to(device=device, dtype=torch.bool)
                mpc_ever_valid_mask |= tick_valid
                fallback_suffix = (
                    last_planned_suffix[:, 1:, :]
                    if (
                        last_planned_suffix is not None
                        and last_planned_suffix.shape[1] == rem + 1
                    )
                    else warm_controls_all[:, step : step + rem, :]
                )
                planned_suffix = torch.where(
                    tick_valid.view(num_envs, 1, 1),
                    res.planned_controls.detach(),
                    fallback_suffix,
                )
                finite_rows = torch.isfinite(planned_suffix).all(dim=(1, 2))
                if not bool(finite_rows.all()):
                    planned_suffix = torch.where(
                        finite_rows.view(num_envs, 1, 1),
                        planned_suffix,
                        warm_controls_all[:, step : step + rem, :],
                    )
                if step == 0:
                    open_loop_controls = planned_suffix.clone()
                    open_loop_valid_mask = tick_valid & finite_rows
                elif step > max_disturb_step:
                    tick_ms_list.append(res.elapsed_ms)
                last_planned_suffix = planned_suffix
                cmd = planned_suffix[:, 0, :]
                rim_cm = [
                    round(100.0 * float(x), 2) if math.isfinite(float(x)) else None
                    for x in res.metrics["rim_err"].detach().cpu()
                ]
                valid_cnt = int(tick_valid.sum().item())
                tick_rim_cm.append(rim_cm)
                print(
                    f"[G1 GradientMPC tick {step:2d}/{active_mpc_steps - 1} | rem={rem:2d} | iters={step_iters:3d}] "
                    f"pred_rim_cm={rim_cm} | valid={valid_cnt}/{num_envs} ({res.elapsed_ms:.0f} ms)",
                    flush=True,
                )
            else:
                assert last_planned_suffix is not None
                offset = step - (active_mpc_steps - 1)
                cmd = last_planned_suffix[:, offset, :]

            applied_cmd = cmd.detach()
            if not bool(torch.isfinite(applied_cmd).all()):
                applied_cmd = torch.where(
                    torch.isfinite(applied_cmd),
                    applied_cmd,
                    warm_controls_all[:, step, :],
                )
            if step in disturb_steps:
                applied_cmd = torch.clamp(applied_cmd + arm_disturb_vec, j_low, j_high)
            executed_controls[:, step, :] = applied_cmd
            with torch.no_grad():
                plant_state, _ = session.advance(plant_state, {"target": applied_cmd})

        opt_release_pos = (
            (view.qpos(plant_state)[:, qball : qball + 3] - origins)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        opt_release_vel = (
            view.qvel(plant_state)[:, dball : dball + 3]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    assert open_loop_controls is not None
    open_loop_disturbed = open_loop_controls.clone()
    for ds in disturb_steps:
        if 0 <= ds < horizon_steps:
            open_loop_disturbed[:, ds, :] = torch.clamp(
                open_loop_disturbed[:, ds, :] + arm_disturb_vec, j_low, j_high
            )

    return {
        "q0_all": np.asarray(q0_all, dtype=np.float32),
        "joint_names": list(joint_names),
        "ball_init_pelvis": ball_init_pelvis[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32),
        "mpc_controls": executed_controls.detach().cpu().numpy().astype(np.float32),
        "open_loop_nominal_controls": open_loop_controls.detach()
        .cpu()
        .numpy()
        .astype(np.float32),
        "open_loop_disturbed_controls": open_loop_disturbed.detach()
        .cpu()
        .numpy()
        .astype(np.float32),
        "opt_release_pos": opt_release_pos,
        "opt_release_vel": opt_release_vel,
        "open_loop_valid_mask": open_loop_valid_mask.detach().cpu().numpy().tolist(),
        "mpc_valid_mask": mpc_ever_valid_mask.detach().cpu().numpy().tolist(),
        "mean_online_tick_ms": (
            round(float(np.mean(tick_ms_list)), 1) if tick_ms_list else 0.0
        ),
        "tick_rim_cm": tick_rim_cm,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _replay_g1_hollow_rim(
    spots: tuple[DiffShotSpot, ...],
    q0_all: np.ndarray,
    joint_names: tuple[str, ...],
    ball_init_pelvis: np.ndarray,
    controls_by_tag: dict[str, np.ndarray],
    *,
    valid_mask_by_tag: dict[str, np.ndarray] | None = None,
    opt_release_tag: str | None = None,
    opt_release_pos: np.ndarray | None = None,
    opt_release_vel: np.ndarray | None = None,
    total_steps: int = 92,
) -> dict[str, dict[str, Any]]:
    """Validate control rollouts in one independent 16-segment hollow-rim DexUni court."""
    num_envs = len(spots)
    hoop = HoopGeometryCfg()
    scene_cfg = DiffShotSceneCfg(hoop=hoop)
    g1_path, profile = resolve_unitree_g1_source()
    drives = _shooting_drive_maps_stable(joint_names, profile["robot"])
    dt = 0.02

    sim_cfg = SimulationManagerCfg(
        headless=True,
        device="cuda:0",
        num_envs=num_envs,
        arena_space=16.0,
        enable_ground_plane=False,
        render_cfg=RenderCfg(renderer="no-render"),
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=dt,
            num_substeps=4,
            use_cuda_graph=False,
            sync_to_renderer=False,
            collision_cfg=None,
            solver_cfg={
                "solver_type": "dexuni",
                "joint_mode": "dynamic",
                "request_body_acceleration": False,
                "mujoco_options": _shared_mujoco_options(),
            },
        ),
    )

    reports: dict[str, dict[str, Any]] = {}
    with SimulationManager(sim_cfg) as sim:
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="court_floor",
                body_type="static",
                init_pos=(0.0, 0.0, 0.0),
                shape=PlaneCfg(size=[14.0, 14.0]),
            )
        )
        sim.add_rigid_object(build_backboard_cfg(scene_cfg))
        sim.add_rigid_object(build_hoop_rim_cfg(scene_cfg))
        robot = sim.add_robot(
            RobotCfg(
                uid="robot",
                fpath=g1_path,
                build_pk_chain=False,
                init_pos=(-2.2, 0.0, PELVIS_HEIGHT_M),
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
        ball = sim.add_rigid_object(
            RigidObjectCfg(
                uid="basketball",
                body_type="dynamic",
                init_pos=(-1.9, 0.0, 1.25),
                shape=SphereCfg(radius=hoop.ball_radius),
                attrs=_ball_contact_attrs(hoop),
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
        dev = torch.device(sim.device)
        tracker = ShotScoreTracker(num_envs=num_envs, device=dev, hoop=hoop)
        robot_joint_names = tuple(robot.joint_names)
        j_map = torch.tensor(
            [joint_names.index(n) for n in robot_joint_names], device=dev
        )

        hoop_xy = np.array(hoop.rim_center[:2], dtype=np.float64)
        rim_z = float(hoop.rim_center[2])

        root_poses = np.zeros((num_envs, 7), dtype=np.float32)
        ball_poses = np.zeros((num_envs, 7), dtype=np.float32)
        yaws: list[float] = []
        robot_origins = np.zeros((num_envs, 3), dtype=np.float64)

        for i, spot in enumerate(spots):
            az = math.radians(spot.azimuth_deg)
            rx = float(hoop.rim_center[0] - spot.distance_m * math.cos(az))
            ry = float(hoop.rim_center[1] + spot.distance_m * math.sin(az))
            yaw = math.atan2(hoop.rim_center[1] - ry, hoop.rim_center[0] - rx)
            yaws.append(yaw)
            robot_origins[i] = [rx, ry, PELVIS_HEIGHT_M]
            root_poses[i] = [
                rx,
                ry,
                PELVIS_HEIGHT_M,
                0.0,
                0.0,
                math.sin(0.5 * yaw),
                math.cos(0.5 * yaw),
            ]
            cy, sy = math.cos(yaw), math.sin(yaw)
            bx = rx + cy * ball_init_pelvis[0] - sy * ball_init_pelvis[1]
            by = ry + sy * ball_init_pelvis[0] + cy * ball_init_pelvis[1]
            bz = PELVIS_HEIGHT_M + ball_init_pelvis[2]
            ball_poses[i] = [bx, by, bz, 0.0, 0.0, 0.0, 1.0]

        env_ids = list(range(num_envs))
        root_t = torch.as_tensor(root_poses, dtype=torch.float32, device=dev)
        ball_t = torch.as_tensor(ball_poses, dtype=torch.float32, device=dev)
        q0_robot = torch.as_tensor(q0_all, dtype=torch.float32, device=dev)[j_map]
        q0_t = q0_robot.unsqueeze(0).repeat(num_envs, 1)
        zero_v = torch.zeros((num_envs, 3), dtype=torch.float32, device=dev)

        for tag, controls in controls_by_tag.items():
            horizon_steps = controls.shape[1]
            ctrl_finite = np.isfinite(controls).all(axis=(-2, -1))
            tag_valid = (
                np.asarray(valid_mask_by_tag[tag], dtype=bool)
                if (valid_mask_by_tag is not None and tag in valid_mask_by_tag)
                else np.ones(num_envs, dtype=bool)
            ) & ctrl_finite
            controls_safe = np.array(controls, dtype=np.float32, copy=True)
            if not bool(ctrl_finite.all()):
                controls_safe[~ctrl_finite] = q0_all[None, None, :]
            traj_t = torch.as_tensor(controls_safe, dtype=torch.float32, device=dev)[
                ..., j_map
            ]
            robot.set_state(
                env_ids=env_ids,
                root_pose=root_t,
                qpos=q0_t,
                target_qpos=q0_t,
                clear_dynamics=True,
            )
            ball.set_local_pose(ball_t)
            ball.set_velocity(zero_v, zero_v)
            tracker.reset()

            rel_pos_w = np.zeros((num_envs, 3), dtype=np.float64)
            rel_vel_w = np.zeros((num_envs, 3), dtype=np.float64)
            ball_traj = np.zeros((total_steps + 1, num_envs, 3), dtype=np.float64)
            ball_traj[0] = ball_poses[:, :3].astype(np.float64)

            for step in range(total_steps):
                tgt_q = traj_t[:, min(step, horizon_steps - 1), :]
                robot.set_qpos(tgt_q, target=True)
                sim.update(step=1, render_final_step=False)

                bp = ball.get_local_pose()[:, :3].detach()
                bv = ball.body_data.lin_vel.detach()
                rim_sensor.update()
                bb_sensor.update()
                r_hit = rim_sensor.get_data()["is_valid"].to(device=dev).any(dim=-1)
                b_hit = bb_sensor.get_data()["is_valid"].to(device=dev).any(dim=-1)
                tracker.update(bp, bv, rim_contact=r_hit, backboard_contact=b_hit)

                ball_traj[step + 1] = bp.cpu().numpy().astype(np.float64)
                if step == horizon_steps - 1:
                    rel_pos_w = bp.cpu().numpy().astype(np.float64)
                    rel_vel_w = bv.cpu().numpy().astype(np.float64)

            parity_max_vel: float | None = None
            if (
                tag == opt_release_tag
                and opt_release_pos is not None
                and opt_release_vel is not None
            ):
                parity = verify_trajectory_parity(
                    opt_release_pos,
                    opt_release_vel,
                    rel_pos_w,
                    rel_vel_w,
                    yaw_rad=yaws,
                    replay_origin=robot_origins,
                    pos_tol_m=0.015,
                    vel_tol_m_s=0.03,
                )
                parity_max_vel = round(parity.max_vel_err_m_s, 5)

            scored = (tracker.scored.detach().cpu().numpy() & tag_valid).tolist()
            shot_types = np.where(
                tag_valid,
                tracker.shot_type.detach().cpu().numpy(),
                SHOT_TYPE_NONE,
            ).tolist()
            spot_rows: list[dict[str, Any]] = []
            for i, spot in enumerate(spots):
                p_seq = ball_traj[:, i, :]
                dr_cm: float | None = None
                if tag_valid[i]:
                    for t in range(horizon_steps - 2, total_steps):
                        z0, z1 = p_seq[t, 2], p_seq[t + 1, 2]
                        if z0 >= rim_z >= z1 and z0 > z1:
                            alpha = (z0 - rim_z) / (z0 - z1)
                            pc = (1.0 - alpha) * p_seq[t] + alpha * p_seq[t + 1]
                            dr_cm = round(
                                float(np.linalg.norm(pc[:2] - hoop_xy)) * 100.0, 2
                            )
                            break
                spot_rows.append(
                    {
                        "env": i,
                        "label": spot.label,
                        "opt_valid": bool(tag_valid[i]),
                        "scored": bool(scored[i]),
                        "shot_type": (
                            _SHOT_LABELS.get(int(shot_types[i]), "UNKNOWN")
                            if tag_valid[i]
                            else "FAILED"
                        ),
                        "rim_crossing_dr_cm": dr_cm,
                        "min_rim_clearance_mm": round(
                            compute_min_rim_clearance_m(p_seq, hoop) * 1000.0, 2
                        ),
                    }
                )

            drs = [
                r["rim_crossing_dr_cm"]
                for r in spot_rows
                if r["rim_crossing_dr_cm"] is not None
            ]
            reports[tag] = {
                "scored_count": sum(1 for r in spot_rows if r["scored"]),
                "swish_count": sum(1 for r in spot_rows if r["shot_type"] == "SWISH"),
                "mean_dr_cm": round(float(np.mean(drs)), 2) if drs else None,
                "parity_max_vel_err_m_s": parity_max_vel,
                "spots": spot_rows,
            }
    return reports


def run_g1_shooting_mpc_verification(
    spots: tuple[DiffShotSpot, ...] = DEFAULT_MPC_G1_SPOTS[:2],
    *,
    warm_start_iters: int = 70,
    online_iters: int = 14,
    disturb_steps: tuple[int, ...] = DEFAULT_ARM_DISTURB_STEPS,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Unitree G1 closed-loop GradientMPC vs open-loop under mid-shot arm disturbance."""
    print(
        f"[1/2] Running Unitree G1 closed-loop GradientMPC on {len(spots)} spots "
        f"(arm actuator disturbance at steps {disturb_steps})...",
        flush=True,
    )
    run = _run_g1_mpc_rollout(
        spots,
        warm_start_iters=warm_start_iters,
        online_iters=online_iters,
        disturb_steps=disturb_steps,
    )

    print(
        "[2/2] Validating all rollouts in independent 16-segment hollow-rim DexUni court...",
        flush=True,
    )
    reports = _replay_g1_hollow_rim(
        spots,
        run["q0_all"],
        tuple(run["joint_names"]),
        run["ball_init_pelvis"],
        {
            "open_loop_nominal": run["open_loop_nominal_controls"],
            "open_loop_disturbed": run["open_loop_disturbed_controls"],
            "gradient_mpc_disturbed": run["mpc_controls"],
        },
        valid_mask_by_tag={
            "open_loop_nominal": np.asarray(run["open_loop_valid_mask"], dtype=bool),
            "open_loop_disturbed": np.asarray(run["open_loop_valid_mask"], dtype=bool),
            "gradient_mpc_disturbed": np.asarray(run["mpc_valid_mask"], dtype=bool),
        },
        opt_release_tag="gradient_mpc_disturbed",
        opt_release_pos=run["opt_release_pos"],
        opt_release_vel=run["opt_release_vel"],
    )

    print("\n=== Unitree G1 Humanoid Basketball Shooting: Open-Loop vs GradientMPC ===")
    for label, key in (
        ("Open-Loop (Nominal)  ", "open_loop_nominal"),
        ("Open-Loop (Disturbed)", "open_loop_disturbed"),
        ("GradientMPC (Disturb)", "gradient_mpc_disturbed"),
    ):
        rep = reports[key]
        parity_val = rep["parity_max_vel_err_m_s"]
        parity_txt = f" | parity_v={parity_val} m/s" if parity_val is not None else ""
        print(
            f"  {label} | scored={rep['scored_count']}/{len(spots)} "
            f"(SWISH={rep['swish_count']}/{len(spots)}) | mean_dr={rep['mean_dr_cm']} cm"
            f"{parity_txt}",
            flush=True,
        )
    for row in reports["gradient_mpc_disturbed"]["spots"]:
        print(
            f"    [{row['env']}] {row['label']:28s} -> {row['shot_type']:9s} (dr={row['rim_crossing_dr_cm']} cm)",
            flush=True,
        )

    summary = {
        "num_spots": len(spots),
        "disturb_steps": list(disturb_steps),
        "disturb_arm_offsets_rad": dict(DEFAULT_ARM_DISTURB_MAP),
        "mean_online_tick_ms": run["mean_online_tick_ms"],
        "mpc_total_elapsed_s": run["elapsed_s"],
        "tick_rim_cm": run["tick_rim_cm"],
        **reports,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "g1_mpc_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(f"[DONE] Saved g1_mpc_summary.json -> {output_dir}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Verify Phase-1 GradientMPC on Unitree G1 humanoid basketball shooting."
    )
    parser.add_argument(
        "--num-spots",
        type=int,
        default=2,
        help="Number of half-court spots to evaluate (1..16).",
    )
    parser.add_argument(
        "--warm-iters", type=int, default=70, help="Warm-start iterations on tick 0."
    )
    parser.add_argument(
        "--online-iters", type=int, default=14, help="Online iterations per MPC tick."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output directory for g1_mpc_summary.json.",
    )
    args = parser.parse_args(argv)
    n = max(1, min(len(OVERHEAD_16_SPOTS), int(args.num_spots)))
    spots = (
        DEFAULT_MPC_G1_SPOTS[:n]
        if n <= len(DEFAULT_MPC_G1_SPOTS)
        else OVERHEAD_16_SPOTS[:n]
    )
    run_g1_shooting_mpc_verification(
        spots=spots,
        warm_start_iters=args.warm_iters,
        online_iters=args.online_iters,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
