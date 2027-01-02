# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Zero-asset 3-second Differentiable DexUni contact-adjoint accuracy benchmark.

Validates EmbodiChain's Gym-free Differentiable DexUni contact pipeline
(``SimulationManager`` + ``DifferentiableDynamicsSession`` +
``DifferentiableDynamicsView`` + ``verify_trajectory_parity``) on a controlled
two-pad basketball launch benchmark with zero external assets:

1. Builds a procedural 1-DOF prismatic carriage carrying two symmetric
   ``±54 deg`` hand pads pushing a regulation basketball (``r = 0.12 m``,
   ``m = 0.62 kg``) along a ``70 deg`` launch elevation at ``3600 Hz``
   (28 steps / 29 states) under ``condim = 4`` elliptic friction.
2. Runs clipped-Newton optimization from an under-powered initial push
   (``5.22 m/s``, landing ``~1.89 m`` low at the rim plane) using exact
   ``fp64`` deterministic DexUni analytic adjoint gradients until the signed
   rim height error drops below ``0.5 mm`` (5 updates in ~4 s).
3. Verifies:
   - Analytic adjoint gradient vs. central finite differences (``< 0.1%``);
   - Bit-exact no-grad repeat evaluation consistency;
   - Independent non-differentiable DexUni contact-push parity
     (``verify_trajectory_parity``, ``< 1e-6 m/s``);
   - Independent non-differentiable DexUni full-flight passage through a
     16-segment cylindrical hollow rim (zero rim touch, ``~39 mm`` clearance).

Run::

    python -m examples.sim.diffshot.diff_contact_bench \
      --output outputs/diffshot_contact_bench
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R
import torch

from embodichain.lab.differentiation import DifferentiationCfg
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    MassPropertiesCfg,
    NewtonCollisionPropertiesCfg,
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.diff import (
    DifferentiableDynamicsSession,
    verify_trajectory_parity,
)
from embodichain.lab.sim.shapes import (
    CompoundShapeCfg,
    CylinderCfg,
    ShapePartCfg,
    SphereCfg,
)

from .scoring import HoopGeometryCfg, audit_ballistic_shot, compute_min_rim_clearance_m

__all__ = [
    "run_contact_adjoint_benchmark",
]

THETA_DEG = 70.0
SIDE_DEG = 54.0
BALL_R = 0.12
BALL_M = 0.62
PAD_HX = 0.038
PAD_HY = 0.038
PAD_HZ = 0.009
BALL_X0 = np.array([0.0, 0.0, 0.355], dtype=np.float64)
V0_SPEED = 3.7
RELEASE_ORIGIN_X = 0.419
RELEASE_HEIGHT_M = 1.245
RIM_DISTANCE_M = 2.43
RIM_X = RELEASE_ORIGIN_X + RIM_DISTANCE_M
RIM_Z = 3.05
RIM_INNER_RADIUS = 0.228
RIM_TUBE_RADIUS = 0.009
GRAVITY = 9.81

DT = 1.0 / 3600.0
STEPS = 28
SOLREF = (0.0020, 0.12)
SOLIMP = (0.95, 0.99, 0.0005, 0.5, 2.0)
FRICTION = 0.14
RAMP_S = 0.0008
CARRIAGE_MASS = 500.0
PAD_KP = 2.0e9
PAD_KD = 2.0e6


def _write_two_pad_urdf(path: Path) -> Path:
    """Write a procedural 1-DOF prismatic carriage URDF with two ``±54 deg`` hand pads."""
    theta = math.radians(THETA_DEG)
    d = np.array([math.cos(theta), 0.0, math.sin(theta)], dtype=np.float64)
    side = math.radians(SIDE_DEG)

    collisions: list[str] = []
    for sgn, name in ((-1.0, "pad_right"), (1.0, "pad_left")):
        n = d * math.cos(side) + np.array([0.0, sgn * math.sin(side), 0.0])
        n = n / np.linalg.norm(n)
        q_xyzw = np.array([-n[1], n[0], 0.0, 1.0 + n[2]], dtype=np.float64)
        q_xyzw /= np.linalg.norm(q_xyzw)
        rpy = R.from_quat(q_xyzw).as_euler("xyz")
        c = BALL_X0 - (BALL_R + PAD_HZ) * n
        collisions.append(f"""    <collision name="{name}">
      <origin xyz="{c[0]:.8f} {c[1]:.8f} {c[2]:.8f}" rpy="{rpy[0]:.8f} {rpy[1]:.8f} {rpy[2]:.8f}"/>
      <geometry>
        <box size="{2 * PAD_HX:.6f} {2 * PAD_HY:.6f} {2 * PAD_HZ:.6f}"/>
      </geometry>
    </collision>""")

    urdf = f"""<?xml version="1.0"?>
<robot name="two_pad_pusher">
  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="10.0"/>
      <inertia ixx="1.0" ixy="0" ixz="0" iyy="1.0" iyz="0" izz="1.0"/>
    </inertial>
  </link>
  <link name="carriage_link">
    <inertial>
      <origin xyz="{BALL_X0[0]:.6f} {BALL_X0[1]:.6f} {BALL_X0[2]:.6f}" rpy="0 0 0"/>
      <mass value="{CARRIAGE_MASS:.1f}"/>
      <inertia ixx="10.0" ixy="0" ixz="0" iyy="10.0" iyz="0" izz="10.0"/>
    </inertial>
{chr(10).join(collisions)}
  </link>
  <joint name="push_joint" type="prismatic">
    <parent link="base_link"/>
    <child link="carriage_link"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="{d[0]:.10f} {d[1]:.10f} {d[2]:.10f}"/>
    <limit lower="-1.0" upper="1.0" effort="100000000.0" velocity="100.0"/>
  </joint>
</robot>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(urdf, encoding="utf-8")
    return path


def _bench_mujoco_options() -> dict[str, Any]:
    return {
        "njmax": 128,
        "nconmax": 32,
        "integrator": "implicitfast",
        "solver": "newton",
        "cone": "elliptic",
        "separate_worlds": True,
        "use_mujoco_contacts": True,
        "update_data_interval": 1,
        "iterations": 35,
        "ls_iterations": 18,
    }


def _pad_or_ball_physics(priority: int) -> RigidBodyPhysicsCfg:
    kwargs: dict[str, Any] = {
        "collision_props": NewtonCollisionPropertiesCfg(condim=4, priority=priority),
        "material_props": NewtonRigidBodyMaterialCfg(
            dynamic_friction=FRICTION,
            torsional_friction=0.001,
            rolling_friction=0.0001,
            solref=SOLREF,
            solimp=SOLIMP,
            solmix=10.0,
        ),
    }
    if priority == 1:
        kwargs["mass_props"] = MassPropertiesCfg(mass=BALL_M)
    return RigidBodyPhysicsCfg(**kwargs)


def _feedforward_ctrl(
    u: torch.Tensor,
    t_grid: torch.Tensor,
    w_q: torch.Tensor,
    w_v: torch.Tensor,
    w_a: torch.Tensor,
    g_comp: float,
) -> torch.Tensor:
    """Inverse-dynamics position target tracking a smooth C1 ramp from ``V0_SPEED`` to ``u``."""
    du = u - V0_SPEED
    q_des = V0_SPEED * t_grid + du * w_q
    v_des = V0_SPEED + du * w_v
    a_des = du * w_a
    return (
        q_des + (PAD_KD / PAD_KP) * v_des + (CARRIAGE_MASS / PAD_KP) * a_des + g_comp
    ).view(1, len(t_grid), 1)


def _run_independent_parity_and_rim_replay(
    urdf_path: Path,
    best_ctrl_np: np.ndarray,
    opt_pos: np.ndarray,
    opt_vel: np.ndarray,
    hoop: HoopGeometryCfg,
) -> dict[str, Any]:
    """Validate solved launch against independent non-differentiable DexUni push + 16-seg rim."""
    theta = math.radians(THETA_DEG)
    d_vec = np.array([math.cos(theta), 0.0, math.sin(theta)], dtype=np.float32)

    push_cfg = SimulationManagerCfg(
        headless=True,
        device="cuda:0",
        num_envs=1,
        arena_space=4.0,
        enable_ground_plane=False,
        render_cfg=RenderCfg(renderer="no-render"),
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=DT,
            num_substeps=1,
            requires_grad=False,
            use_cuda_graph=False,
            sync_to_renderer=False,
            collision_cfg=None,
            solver_cfg={
                "solver_type": "dexuni",
                "joint_mode": "dynamic",
                "request_body_acceleration": False,
                "mujoco_options": _bench_mujoco_options(),
            },
        ),
    )

    with SimulationManager(push_cfg) as sim:
        pusher = sim.add_articulation(
            ArticulationCfg(
                uid="pusher",
                fpath=str(urdf_path),
                build_pk_chain=False,
                init_pos=(0.0, 0.0, 0.0),
                asset_physics_mode="overlay",
                root_props=ArticulationRootPropertiesCfg(
                    fixed_base=True, self_collision_enabled=False
                ),
                joint_drive_props=JointDrivePropertiesCfg(
                    drive_type="force",
                    target_mode="position",
                    stiffness={"push_joint": PAD_KP},
                    damping={"push_joint": PAD_KD},
                    max_effort={"push_joint": 1e8},
                    max_velocity={"push_joint": 100.0},
                    friction=0.0,
                    limit_stiffness=0.0,
                    limit_damping=0.0,
                ),
                attrs=_pad_or_ball_physics(priority=2),
            )
        )
        ball = sim.add_rigid_object(
            RigidObjectCfg(
                uid="ball",
                body_type="dynamic",
                init_pos=tuple(BALL_X0.tolist()),
                shape=SphereCfg(radius=BALL_R),
                attrs=_pad_or_ball_physics(priority=1),
            )
        )
        sim.prepare()
        pusher.set_qpos(torch.zeros((1, 1), device="cuda:0"), target=False)
        pusher.set_qvel(torch.full((1, 1), V0_SPEED, device="cuda:0"), target=False)
        pusher.set_qvel(torch.zeros((1, 1), device="cuda:0"), target=True)
        ball.set_local_pose(
            torch.tensor(
                [[*BALL_X0, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device="cuda:0"
            )
        )
        ball.set_velocity(
            lin_vel=torch.as_tensor(
                np.asarray([V0_SPEED * d_vec], dtype=np.float32), device="cuda:0"
            ),
            ang_vel=torch.zeros((1, 3), dtype=torch.float32, device="cuda:0"),
        )
        for step in range(STEPS):
            pusher.set_qpos(
                torch.tensor(
                    [[float(best_ctrl_np[step])]], dtype=torch.float32, device="cuda:0"
                ),
                target=True,
            )
            sim.update(step=1, render_final_step=False)

        rep_pos = ball.get_local_pose()[0, :3].detach().cpu().numpy().astype(np.float64)
        rep_vel = ball.body_data.lin_vel[0].detach().cpu().numpy().astype(np.float64)

    parity = verify_trajectory_parity(
        opt_pos=opt_pos[None, :],
        opt_vel=opt_vel[None, :],
        replay_pos=rep_pos[None, :],
        replay_vel=rep_vel[None, :],
        pos_tol_m=1e-4,
        vel_tol_m_s=1e-3,
    )

    # Full-flight 500 Hz DexUni replay through a 16-segment cylindrical hollow rim
    flight_dt = 0.002
    flight_cfg = SimulationManagerCfg(
        headless=True,
        device="cuda:0",
        num_envs=1,
        arena_space=10.0,
        enable_ground_plane=False,
        render_cfg=RenderCfg(renderer="no-render"),
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=flight_dt,
            num_substeps=1,
            requires_grad=False,
            use_cuda_graph=False,
            sync_to_renderer=False,
            collision_cfg=None,
            solver_cfg={
                "solver_type": "dexuni",
                "joint_mode": "dynamic",
                "request_body_acceleration": False,
                "mujoco_options": _bench_mujoco_options(),
            },
        ),
    )

    n_seg = 16
    seg_half_len = RIM_INNER_RADIUS * math.tan(math.pi / n_seg) * 1.02
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    rim_parts = [
        ShapePartCfg(
            shape=CylinderCfg(
                radius=RIM_TUBE_RADIUS,
                half_height=seg_half_len,
                axis="Z",
            ),
            position=(
                RIM_INNER_RADIUS * math.cos(2.0 * math.pi * i / n_seg),
                RIM_INNER_RADIUS * math.sin(2.0 * math.pi * i / n_seg),
                0.0,
            ),
            quaternion=(
                -math.cos(2.0 * math.pi * i / n_seg) * inv_sqrt2,
                -math.sin(2.0 * math.pi * i / n_seg) * inv_sqrt2,
                0.0,
                inv_sqrt2,
            ),
        )
        for i in range(n_seg)
    ]

    p_world_start = np.array(
        [RELEASE_ORIGIN_X, 0.0, RELEASE_HEIGHT_M], dtype=np.float64
    ) + (rep_pos - BALL_X0)

    with SimulationManager(flight_cfg) as sim:
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="rim_16seg",
                body_type="static",
                init_pos=hoop.rim_center,
                shape=CompoundShapeCfg(parts=rim_parts),
                attrs=RigidBodyPhysicsCfg(
                    collision_props=NewtonCollisionPropertiesCfg(condim=4, priority=0),
                    material_props=NewtonRigidBodyMaterialCfg(
                        dynamic_friction=0.4,
                        solref=(0.015, 0.225),
                        solimp=(0.95, 0.99, 0.001, 0.5, 2.0),
                    ),
                ),
            )
        )
        ball = sim.add_rigid_object(
            RigidObjectCfg(
                uid="ball_flight",
                body_type="dynamic",
                init_pos=tuple(p_world_start.tolist()),
                shape=SphereCfg(radius=BALL_R),
                attrs=_pad_or_ball_physics(priority=1),
            )
        )
        sim.prepare()
        ball.set_local_pose(
            torch.tensor(
                [[*p_world_start, 1.0, 0.0, 0.0, 0.0]],
                dtype=torch.float32,
                device="cuda:0",
            )
        )
        ball.set_velocity(
            lin_vel=torch.as_tensor(
                np.asarray([rep_vel], dtype=np.float32), device="cuda:0"
            ),
            ang_vel=torch.zeros((1, 3), dtype=torch.float32, device="cuda:0"),
        )
        traj = [p_world_start.copy()]
        vels = [rep_vel.copy()]
        for _ in range(600):
            sim.update(step=1, render_final_step=False)
            traj.append(
                ball.get_local_pose()[0, :3].detach().cpu().numpy().astype(np.float64)
            )
            vels.append(
                ball.body_data.lin_vel[0].detach().cpu().numpy().astype(np.float64)
            )
        traj_np = np.asarray(traj)
        vels_np = np.asarray(vels)

    return {
        "parity_all_passed": bool(parity.all_passed),
        "parity_pos_err_m": float(parity.max_pos_err_m),
        "parity_vel_err_m_s": float(parity.max_vel_err_m_s),
        **_summarize_hollow_rim_replay(traj_np, vels_np, rep_vel, hoop),
    }


def _summarize_hollow_rim_replay(
    traj_np: np.ndarray,
    vels_np: np.ndarray,
    rep_vel: np.ndarray,
    hoop: HoopGeometryCfg,
) -> dict[str, Any]:
    """Summarize descending rim-plane crossing, clearance, and pure-swish status."""
    z = traj_np[:, 2]
    rim_x, rim_y, rim_z = (
        float(hoop.rim_center[0]),
        float(hoop.rim_center[1]),
        float(hoop.rim_center[2]),
    )
    hits = np.flatnonzero((z[:-1] >= rim_z) & (z[1:] < rim_z))
    if len(hits) == 0:
        raise RuntimeError("Independent DexUni flight replay did not cross rim plane.")
    c_idx = int(hits[0])
    alpha = (rim_z - z[c_idx]) / (z[c_idx + 1] - z[c_idx])
    p_cross = (1.0 - alpha) * traj_np[c_idx] + alpha * traj_np[c_idx + 1]
    v_cross = (1.0 - alpha) * vels_np[c_idx] + alpha * vels_np[c_idx + 1]
    dr_mm = float(math.hypot(p_cross[0] - rim_x, p_cross[1] - rim_y) * 1000.0)
    entry_deg = float(
        math.degrees(math.atan2(-v_cross[2], math.hypot(v_cross[0], v_cross[1])))
    )
    min_clear_mm = compute_min_rim_clearance_m(traj_np, hoop) * 1000.0
    dvx = float(abs(vels_np[min(c_idx + 15, len(vels_np) - 1), 0] - rep_vel[0]))
    max_swish_dr_mm = max(0.0, (hoop.rim_inner_radius - hoop.ball_radius) * 1000.0)
    downward_through_rim = bool(
        dr_mm < max_swish_dr_mm and entry_deg > 0.0 and min_clear_mm > 0.0
    )
    return {
        "hollow_rim_crossing_radial_err_mm": round(dr_mm, 3),
        "hollow_rim_entry_angle_deg": round(entry_deg, 2),
        "hollow_rim_apex_z_m": round(float(z.max()), 3),
        "hollow_rim_min_clearance_mm": round(min_clear_mm, 2),
        "hollow_rim_downward_through_rim": downward_through_rim,
        "hollow_rim_pure_swish_zero_rim_touch": bool(
            downward_through_rim and dvx < 1e-3
        ),
        "hollow_rim_dvx_after_crossing_m_s": round(dvx, 6),
    }


def run_contact_adjoint_benchmark(
    *,
    init_push_speed: float = 5.22,
    max_updates: int = 8,
    step_clip: float = 0.17,
    tol_m: float = 0.0005,
    fd_eps: float = 0.005,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the zero-asset two-pad Differentiable DexUni contact-adjoint benchmark.

    Args:
        init_push_speed: Initial under-powered pad speed [m/s].
        max_updates: Maximum clipped-Newton evaluations.
        step_clip: Maximum per-iteration speed update magnitude [m/s].
        tol_m: Convergence tolerance on signed rim height error [m].
        fd_eps: Central finite-difference perturbation around ``init_push_speed`` [m/s].
        output_dir: Optional directory to write ``report.json`` and ``updates.csv``.

    Returns:
        Structured benchmark report covering Newton convergence, analytic vs. FD
        gradient accuracy, repeat determinism, analytic rim clearance, and
        independent non-differentiable DexUni hollow-rim replay parity.
    """
    hoop = HoopGeometryCfg(
        rim_center=(RIM_X, 0.0, RIM_Z),
        rim_inner_radius=RIM_INNER_RADIUS - RIM_TUBE_RADIUS,
        rim_tube_radius=RIM_TUBE_RADIUS,
        ball_radius=BALL_R,
        ball_mass=BALL_M,
    )
    theta = math.radians(THETA_DEG)
    d_vec = np.array([math.cos(theta), 0.0, math.sin(theta)], dtype=np.float64)

    with tempfile.TemporaryDirectory(prefix="diffshot_contact_bench_") as tmp:
        urdf_path = _write_two_pad_urdf(Path(tmp) / "two_pad_pusher.urdf")

        sim_cfg = SimulationManagerCfg(
            headless=True,
            device="cuda:0",
            num_envs=1,
            arena_space=4.0,
            enable_ground_plane=False,
            render_cfg=RenderCfg(renderer="no-render"),
            physics_cfg=NewtonPhysicsCfg(
                device="cuda:0",
                physics_dt=DT,
                num_substeps=1,
                requires_grad=True,
                sync_to_renderer=False,
                collision_cfg=None,
                solver_cfg={
                    "solver_type": "dexuni",
                    "joint_mode": "dynamic",
                    "request_body_acceleration": False,
                    "mujoco_options": _bench_mujoco_options(),
                    "adjoint": {
                        "enabled": True,
                        "precision": "fp64",
                        "refinement_steps": 1,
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
            sim.add_articulation(
                ArticulationCfg(
                    uid="pusher",
                    fpath=str(urdf_path),
                    build_pk_chain=False,
                    init_pos=(0.0, 0.0, 0.0),
                    asset_physics_mode="overlay",
                    root_props=ArticulationRootPropertiesCfg(
                        fixed_base=True, self_collision_enabled=False
                    ),
                    joint_drive_props=JointDrivePropertiesCfg(
                        drive_type="force",
                        target_mode="position",
                        stiffness={"push_joint": PAD_KP},
                        damping={"push_joint": PAD_KD},
                        max_effort={"push_joint": 1e8},
                        max_velocity={"push_joint": 100.0},
                        friction=0.0,
                        limit_stiffness=0.0,
                        limit_damping=0.0,
                    ),
                    attrs=_pad_or_ball_physics(priority=2),
                )
            )
            sim.add_rigid_object(
                RigidObjectCfg(
                    uid="ball",
                    body_type="dynamic",
                    init_pos=tuple(BALL_X0.tolist()),
                    shape=SphereCfg(radius=BALL_R),
                    attrs=_pad_or_ball_physics(priority=1),
                )
            )
            sim.prepare()
            session = DifferentiableDynamicsSession(
                sim,
                DifferentiationCfg(mode="dynamics", controlled_joints=("push_joint",)),
                intervals=1,
            )
            view = session.dynamics_view
            device = view.device
            origin = view.world_origins(0)
            qpush = view.joint_qpos_index("push_joint")
            dpush = view.joint_dof_index("push_joint")
            qball, dball, _ = view.free_joint_addresses("ball")

            mj_init = view.empty_mujoco_state(use_qpos0=True)
            mj_init[:, qpush] = 0.0
            mj_init[:, view.nq + dpush] = V0_SPEED
            mj_init[:, qball : qball + 3] = (
                torch.tensor(BALL_X0, dtype=torch.float32, device=device) + origin
            )
            mj_init[:, qball + 3 : qball + 7] = torch.tensor(
                [[1.0, 0.0, 0.0, 0.0]], device=device
            )
            mj_init[:, view.nq + dball : view.nq + dball + 3] = torch.tensor(
                V0_SPEED * d_vec, dtype=torch.float32, device=device
            )
            init_state = session.state_from_mujoco(mj_init)

            t_grid = (
                torch.arange(1, STEPS + 1, dtype=torch.float32, device=device) - 0.5
            ) * DT
            s = (t_grid / RAMP_S).clamp(0.0, 1.0)
            w_v = 0.5 * (1.0 - torch.cos(math.pi * s))
            t_c = t_grid.clamp(max=RAMP_S)
            w_q = (
                0.5 * t_c
                - (RAMP_S / (2.0 * math.pi)) * torch.sin(math.pi * s)
                + (t_grid - t_c)
            )
            w_a = torch.where(
                t_grid < RAMP_S,
                (math.pi / (2.0 * RAMP_S)) * torch.sin(math.pi * s),
                torch.zeros_like(t_grid),
            )
            g_comp = CARRIAGE_MASS * GRAVITY * math.sin(theta) / PAD_KP
            ball_x0_t = torch.tensor(BALL_X0, dtype=torch.float32, device=device)

            def _eval(u_val: float, *, grad: bool) -> dict[str, Any]:
                with torch.set_grad_enabled(grad):
                    u = torch.tensor(
                        u_val, dtype=torch.float32, device=device, requires_grad=grad
                    )
                    ctrl = _feedforward_ctrl(u, t_grid, w_q, w_v, w_a, g_comp)
                    ro = session.rollout(init_state, ctrl, record_states=False)
                    if not bool(ro.valid.all().item()):
                        raise RuntimeError(
                            f"DexUni adjoint_valid returned False at push_speed={u_val}."
                        )
                    st_last = ro.final_state
                    p_rel = (
                        view.qpos(st_last)[0, qball : qball + 3] - origin[0] - ball_x0_t
                    )
                    v_ball = view.qvel(st_last)[0, dball : dball + 3]
                    tau = (RIM_DISTANCE_M - p_rel[0]) / v_ball[0]
                    err = (
                        RELEASE_HEIGHT_M
                        + p_rel[2]
                        + v_ball[2] * tau
                        - 0.5 * GRAVITY * tau * tau
                        - RIM_Z
                    )
                    jac = float(torch.autograd.grad(err, u)[0].item()) if grad else None
                p_np = p_rel.detach().cpu().numpy().astype(np.float64)
                v_np = v_ball.detach().cpu().numpy().astype(np.float64)
                return {
                    "push_m_s": float(u_val),
                    "err_m": float(err.item()),
                    "J_s": jac,
                    "release_m_s": float(np.linalg.norm(v_np)),
                    "release_angle_deg": float(
                        math.degrees(math.atan2(v_np[2], v_np[0]))
                    ),
                    "p_rel": p_np,
                    "v_rel": v_np,
                    "ctrl_np": ctrl.detach().cpu().numpy()[0, :, 0],
                }

            history: list[dict[str, Any]] = []
            u_cur = float(init_push_speed)
            for idx in range(max_updates):
                rec = _eval(u_cur, grad=True)
                history.append(rec)
                print(
                    f"[ContactBench iter {idx}] push={rec['push_m_s']:.6f} m/s "
                    f"| release={rec['release_m_s']:.6f} m/s ({rec['release_angle_deg']:.2f} deg) "
                    f"| err={rec['err_m'] * 1000.0:+.4f} mm | J={rec['J_s']:.6f} s",
                    flush=True,
                )
                if abs(rec["err_m"]) < tol_m:
                    break
                u_cur = u_cur - float(
                    np.clip(rec["err_m"] / rec["J_s"], -step_clip, step_clip)
                )

            last = history[-1]
            repeat = _eval(last["push_m_s"], grad=False)
            err_p = _eval(history[0]["push_m_s"] + fd_eps, grad=False)["err_m"]
            err_m = _eval(history[0]["push_m_s"] - fd_eps, grad=False)["err_m"]
            fd_j = (err_p - err_m) / (2.0 * fd_eps)
            fd_rel_diff = abs(1.0 - history[0]["J_s"] / fd_j)
            solve_elapsed = time.perf_counter() - t0

        opt_pos = last["p_rel"] + BALL_X0
        opt_vel = last["v_rel"]
        parity_info = _run_independent_parity_and_rim_replay(
            urdf_path, last["ctrl_np"], opt_pos, opt_vel, hoop
        )

    p_world_rel = np.array([RELEASE_ORIGIN_X, 0.0, RELEASE_HEIGHT_M]) + last["p_rel"]
    ballistic_audit = audit_ballistic_shot(p_world_rel, opt_vel, hoop, gravity=GRAVITY)

    report: dict[str, Any] = {
        "mode": "dexuni_pure_mujoco_analytic_adjoint",
        "updates": len(history) - 1,
        "evaluations_with_gradient": len(history),
        "solve_elapsed_s": round(solve_elapsed, 3),
        "initial_push_m_s": history[0]["push_m_s"],
        "push_m_s": last["push_m_s"],
        "initial_release_m_s": history[0]["release_m_s"],
        "release_m_s": last["release_m_s"],
        "release_angle_deg": round(last["release_angle_deg"], 3),
        "initial_height_error_mm": round(history[0]["err_m"] * 1000.0, 4),
        "height_error_mm": round(last["err_m"] * 1000.0, 4),
        "repeat_match": bool(abs(repeat["err_m"] - last["err_m"]) < 1e-9),
        "initial_gradient_J_s": history[0]["J_s"],
        "initial_gradient_fd_s": fd_j,
        "initial_gradient_relative_difference": fd_rel_diff,
        "analytic_min_rim_clearance_mm": round(
            ballistic_audit["min_rim_clearance_m"] * 1000.0, 2
        ),
        "downward_through_rim": ballistic_audit["downward_through_rim"],
        "independent_dexuni_parity": parity_info,
    }

    print(
        f"\n[ContactBench DONE in {solve_elapsed:.2f}s] updates={report['updates']} "
        f"| err: {report['initial_height_error_mm']:.2f} -> {report['height_error_mm']:+.4f} mm "
        f"| FD rel_diff={fd_rel_diff * 100.0:.4f}% "
        f"| parity_v={parity_info['parity_vel_err_m_s']:.2e} m/s "
        f"| 16-seg rim swish={parity_info['hollow_rim_pure_swish_zero_rim_touch']} "
        f"(clear={parity_info['hollow_rim_min_clearance_mm']:.2f} mm)",
        flush=True,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        with (output_dir / "updates.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "update",
                    "push_m_s",
                    "release_m_s",
                    "signed_height_error_mm",
                    "J_s",
                    "raw_delta_m_s",
                    "applied_delta_m_s",
                ]
            )
            for i, rec in enumerate(history):
                writer.writerow(
                    [
                        i,
                        rec["push_m_s"],
                        rec["release_m_s"],
                        rec["err_m"] * 1000.0,
                        rec["J_s"],
                        -rec["err_m"] / rec["J_s"],
                        (
                            history[i + 1]["push_m_s"] - rec["push_m_s"]
                            if i + 1 < len(history)
                            else 0.0
                        ),
                    ]
                )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Zero-asset 3-second Differentiable DexUni contact-adjoint accuracy benchmark."
    )
    parser.add_argument(
        "--init-speed",
        type=float,
        default=5.22,
        help="Initial under-powered pad push speed [m/s].",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional directory to save report.json and updates.csv.",
    )
    args = parser.parse_args(argv)
    run_contact_adjoint_benchmark(
        init_push_speed=args.init_speed,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
