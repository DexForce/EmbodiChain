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

"""Modular differentiable collision & contact force benchmark suite.

Runs three quantitative experiments on GPU using ``ComposableDiffProvider``:
  2A-1. Pre-contact dead-zone gradient & trajectory optimization (3 mm air gap).
  2A-2. Oblique sphere-sphere billiard ricochet comparing frozen-normal
        ``NewtonTangentPlaneCollision`` vs exact-normal-derivative
        ``SmoothAnalyticCollision`` (FD gradient parity + 40-step BPTT opt).
  2B.   Differentiable contact System ID recovering unknown ``contact_ke`` and
        ``contact_mu`` through ``DifferentiableEnv.set_physics_params()``.
"""

from __future__ import annotations

from dataclasses import replace as dc_replace
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from dexsim.engine.newton_physics import ProviderNewtonSolverCfg
from embodichain.extensions.solvers.physics.composable_diff import (
    ComposableDiffProvider,
    ModularKelvinVoigtContactForce,
    NewtonTangentPlaneCollision,
    SmoothAnalyticCollision,
    SmoothSoftplusContactForce,
)
from embodichain.lab.differentiation import DiffPhysicsParamSpec, DifferentiationCfg
from embodichain.lab.gym.envs import EmbodiedEnvCfg
from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    NewtonPhysicsCfg,
    RenderCfg,
    RigidObjectCfg,
    RobotCfg,
)
from embodichain.lab.sim.shapes import CubeCfg, SphereCfg

DEVICE = torch.device("cuda:0")


class _CustomUserExpBarrierContact:
    """User-defined 30-line exponential barrier + tanh friction contact law."""

    uses_native_solver_contacts = False

    def __init__(
        self, alpha: float = 120.0, scale: float = 0.02, v_smooth: float = 0.05
    ) -> None:
        self._alpha = float(alpha)
        self._scale = float(scale)
        self._v_smooth = float(v_smooth)

    def prepare(self, model: Any, device: Any, *, num_worlds: int) -> None:
        del model, device, num_worlds

    def compute_forces_warp(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError

    def compute_forces_torch(
        self,
        body_q: torch.Tensor,
        body_qd: torch.Tensor,
        contacts: Any,
        params: dict[str, torch.Tensor],
        *,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del dt
        tc = contacts.torch_contacts
        body_count = int(tc["body_count"])
        num_worlds = int(tc["num_worlds"])
        body_a = tc["body_a"]
        body_b = tc["body_b"]
        world = tc["world"].clamp(0, num_worlds - 1)
        d = tc["distance"]
        n = tc["normal"]
        ke = params["contact_ke"][world]
        mu = params["contact_mu"][world]

        fn = ke * self._scale * torch.exp((-self._alpha * d).clamp(-30.0, 8.0))
        v_b = body_qd[body_b.clamp(min=0), :3] * (body_b >= 0).unsqueeze(-1)
        v_a = body_qd[body_a.clamp(min=0), :3] * (body_a >= 0).unsqueeze(-1)
        v_rel = v_b - v_a
        vn = (v_rel * n).sum(dim=-1, keepdim=True)
        vt = v_rel - vn * n
        vt_norm = torch.sqrt((vt * vt).sum(dim=-1, keepdim=True) + 1e-10)
        ft = (
            -mu.unsqueeze(-1)
            * fn.unsqueeze(-1)
            * torch.tanh(vt_norm / self._v_smooth)
            * (vt / vt_norm)
        )
        f_b = fn.unsqueeze(-1) * n + ft
        wrench_b = torch.cat((f_b, torch.zeros_like(f_b)), dim=-1)
        body_f = torch.zeros((body_count, 6), dtype=body_q.dtype, device=body_q.device)
        mask_b = body_b >= 0
        body_f = body_f.index_add(0, body_b[mask_b], wrench_b[mask_b])
        mask_a = body_a >= 0
        body_f = body_f.index_add(0, body_a[mask_a], -wrench_b[mask_a])
        nf = torch.zeros((num_worlds,), dtype=body_q.dtype, device=body_q.device)
        nf = nf.index_add(0, world, fn)
        return body_f, nf.unsqueeze(-1)


def _make_scene(
    objects: list[RigidObjectCfg],
    *,
    collision: Any,
    contact_force: Any,
    enable_ground: bool = True,
    dt: float = 0.005,
    num_envs: int = 1,
    contact_ke: float = 4000.0,
    contact_kd: float = 40.0,
    contact_mu: float = 0.5,
    contact_beta: float = 400.0,
) -> SimulationManager:
    cfg = SimulationManagerCfg(
        headless=True,
        render_cfg=RenderCfg(renderer="no-render"),
        enable_ground_plane=enable_ground,
        arena_space=0.0,
        num_envs=num_envs,
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=dt,
            num_substeps=1,
            requires_grad=True,
            collision_cfg=None,
            use_cuda_graph=False,
            sync_to_renderer=False,
            solver_cfg=ProviderNewtonSolverCfg(
                provider_factory=ComposableDiffProvider,
                options={
                    "integrator": "semi_implicit",
                    "collision": collision,
                    "contact_force": contact_force,
                    "contact_ke": contact_ke,
                    "contact_kd": contact_kd,
                    "contact_mu": contact_mu,
                    "contact_beta": contact_beta,
                },
            ),
        ),
    )
    sim = SimulationManager(cfg)
    for obj in objects:
        sim.add_rigid_object(obj)
    sim.prepare()
    return sim


def exp_2a1_precontact_deadzone() -> dict[str, Any]:
    """Sphere starts 3 mm above ground plane (d = +0.003 m) with zero initial velocity.

    Single-step loss depends on upward rebound impulse / z-position via a control
    force that does not yet penetrate in step 1. Compares gradient signal across
    hard vs smooth contact laws.
    """
    print(
        "\n=== Experiment 2A-1: Pre-Contact Dead-Zone (3 mm gap above plane) ===",
        flush=True,
    )
    results: dict[str, Any] = {}
    configs = [
        ("NewtonTangent + KelvinVoigt", "newton_tangent", "kelvin_voigt", 400.0),
        ("NewtonTangent + Softplus(beta=400/m)", "newton_tangent", "softplus", 400.0),
        ("SmoothAnalytic + Softplus(beta=400/m)", "smooth_analytic", "softplus", 400.0),
        (
            "SmoothAnalytic + CustomExpBarrier",
            SmoothAnalyticCollision(),
            _CustomUserExpBarrierContact(),
            400.0,
        ),
    ]
    for label, col, cf, beta in configs:
        sim = _make_scene(
            [
                RigidObjectCfg(
                    uid="ball", shape=SphereCfg(radius=0.1), init_pos=(0.0, 0.0, 0.103)
                )
            ],
            collision=col,
            contact_force=cf,
            enable_ground=True,
            dt=0.002,
            contact_ke=3000.0,
            contact_kd=20.0,
            contact_mu=0.3,
            contact_beta=beta,
        )
        try:
            scene = sim.spawn_result
            base = scene.create_functional_state()

            # Measure 1-step gradient of contact normal force (and next z) wrt initial height z0
            # at gap d = +3 mm (no penetration yet!).
            def eval_step(z_offset: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                bq = base.physical["body_q"].clone()
                bq[0, 2] = bq[0, 2] + z_offset
                st = dc_replace(base, physical={**base.physical, "body_q": bq})
                st1 = scene.functional_step(st, {}, {}, 0.002, publish=False)
                nf = scene.functional_dynamics.contacts_from_state(
                    st1
                ).normal_force.sum()
                return st1.physical["body_qd"][0, 2], nf

            z_var = torch.tensor(0.0, device=DEVICE, requires_grad=True)
            vz1, nf1 = eval_step(z_var)
            vz1.backward()
            grad_vz_dz0 = float(z_var.grad.item())
            # Also FD check
            eps = 1e-4
            with torch.no_grad():
                vzp, _ = eval_step(torch.tensor(eps, device=DEVICE))
                vzm, _ = eval_step(torch.tensor(-eps, device=DEVICE))
            fd = float((vzp - vzm).item() / (2 * eps))
            rel = abs(grad_vz_dz0 - fd) / max(abs(fd), 1e-8) if abs(fd) > 1e-7 else 0.0

            # Now test 30-step Adam optimization of initial height offset z_off in [-0.01, +0.02]
            # starting from +4 mm air gap to achieve target rebound velocity vz_target = +0.08 m/s
            # in 2 steps (requires discovering contact!).
            z_opt = torch.tensor(0.001, device=DEVICE, requires_grad=True)
            opt = torch.optim.Adam([z_opt], lr=1.5e-3)
            loss_hist = []
            for _ in range(30):
                opt.zero_grad()
                bq = base.physical["body_q"].clone()
                bq[0, 2] = bq[0, 2] + z_opt
                st = dc_replace(base, physical={**base.physical, "body_q": bq})
                for _s in range(2):
                    st = scene.functional_step(st, {}, {}, 0.002, publish=False)
                loss = (st.physical["body_qd"][0, 2] - 0.02) ** 2
                loss.backward()
                opt.step()
                loss_hist.append(float(loss.item()))

            results[label] = {
                "precontact_nf_N": float(nf1.item()),
                "ad_dvz_dz0": grad_vz_dz0,
                "fd_dvz_dz0": fd,
                "fd_rel_err": rel,
                "opt_init_loss": loss_hist[0],
                "opt_final_loss": loss_hist[-1],
                "escaped_deadzone": bool(loss_hist[-1] < 0.25 * loss_hist[0]),
            }
            print(
                f"  {label:38s} | nf={nf1.item():7.3f} N | ad={grad_vz_dz0:9.4f} fd={fd:9.4f} (rel={rel:5.2%}) "
                f"| opt loss: {loss_hist[0]:.5f} -> {loss_hist[-1]:.5f} (escaped={results[label]['escaped_deadzone']})",
                flush=True,
            )
        finally:
            sim.close()
    return results


def exp_2a2_oblique_billiard_normal_derivative() -> dict[str, Any]:
    """Cue sphere strikes offset target sphere obliquely (curved rotating normal dn/dq != 0).

    Compares:
      - NewtonTangentPlaneCollision + SmoothSoftplus (frozen normal dn/dq = 0)
      - SmoothAnalyticCollision + SmoothSoftplus (exact analytic dn/dq != 0)
      - NewtonTangentPlaneCollision + ModularKelvinVoigt (hard ReLU + frozen normal)
      - NewtonTangentPlaneCollision + NativeNewton (Newton built-in penalty + frozen normal)
    Measures BOTH exact central-FD accuracy on steering gradient d(loss)/d(vy0)
    AND 40-step BPTT trajectory optimization to pocket the target sphere at (tx, ty).
    """
    print(
        "\n=== Experiment 2A-2: Oblique Sphere-Sphere Billiard Ricochet (Rotating Normal dn/dq) ===",
        flush=True,
    )
    results: dict[str, Any] = {}
    dt = 0.004
    horizon = 18
    # Cue ball at (0, 0, 0.1), target ball at (0.21, 0.08, 0.1) — oblique offset!
    # Zero gravity so motion is clean 2D billiard plane.
    target_xy = torch.tensor([0.34, 0.20], device=DEVICE)

    configs = [
        ("NewtonTangent + NativeNewton", "newton_tangent", "native"),
        ("NewtonTangent + KelvinVoigt", "newton_tangent", "kelvin_voigt"),
        ("NewtonTangent + SmoothSoftplus", "newton_tangent", "softplus"),
        ("SmoothAnalytic + SmoothSoftplus", "smooth_analytic", "softplus"),
    ]
    for label, col, cf in configs:
        cfg = SimulationManagerCfg(
            headless=True,
            render_cfg=RenderCfg(renderer="no-render"),
            enable_ground_plane=False,
            arena_space=0.0,
            num_envs=1,
            physics_cfg=NewtonPhysicsCfg(
                device="cuda:0",
                physics_dt=dt,
                num_substeps=1,
                gravity=(0.0, 0.0, 0.0),
                requires_grad=True,
                collision_cfg=None,
                use_cuda_graph=False,
                sync_to_renderer=False,
                solver_cfg=ProviderNewtonSolverCfg(
                    provider_factory=ComposableDiffProvider,
                    options={
                        "integrator": "semi_implicit",
                        "collision": col,
                        "contact_force": cf,
                        "contact_ke": 4000.0,
                        "contact_kd": 10.0,
                        "contact_mu": 0.05,
                        "contact_beta": 500.0,
                    },
                ),
            ),
        )
        sim = SimulationManager(cfg)
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="cue", shape=SphereCfg(radius=0.1), init_pos=(0.0, 0.0, 0.1)
            )
        )
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="target", shape=SphereCfg(radius=0.1), init_pos=(0.21, 0.08, 0.1)
            )
        )
        sim.prepare()
        try:
            scene = sim.spawn_result
            base = scene.create_functional_state()

            def rollout(v_xy: torch.Tensor) -> torch.Tensor:
                bqd = base.physical["body_qd"].clone()
                # body 0 = cue, body 1 = target
                bqd = bqd.clone()
                bqd[0, 0] = v_xy[0]
                bqd[0, 1] = v_xy[1]
                st = dc_replace(base, physical={**base.physical, "body_qd": bqd})
                for _ in range(horizon):
                    st = scene.functional_step(st, {}, {}, dt, publish=False)
                pos_target = st.physical["body_q"][1, :2]
                return ((pos_target - target_xy) ** 2).sum()

            # 1. Exact FD audit at initial launch velocity v0 = (2.5, 0.4)
            v0_base = torch.tensor([2.5, 0.4], device=DEVICE)
            v_var = v0_base.clone().requires_grad_(True)
            t0 = time.perf_counter()
            loss0 = rollout(v_var)
            loss0.backward()
            torch.cuda.synchronize()
            step_ms = 1e3 * (time.perf_counter() - t0)
            ad = v_var.grad.detach().clone()

            eps = 2e-3
            fds = []
            for d_idx in (0, 1):
                vp, vm = v0_base.clone(), v0_base.clone()
                vp[d_idx] += eps
                vm[d_idx] -= eps
                with torch.no_grad():
                    fds.append(float((rollout(vp) - rollout(vm)).item() / (2 * eps)))
            rel_vx = abs(ad[0].item() - fds[0]) / max(abs(fds[0]), 1e-6)
            rel_vy = abs(ad[1].item() - fds[1]) / max(abs(fds[1]), 1e-6)
            # Cosine similarity between AD gradient vector and true FD gradient vector
            fd_vec = torch.tensor(fds, device=DEVICE)
            cos_sim = float(torch.dot(ad, fd_vec) / (ad.norm() * fd_vec.norm() + 1e-12))

            # 2. 40-step Adam BPTT optimization to pocket the target ball
            v_opt = v0_base.clone().requires_grad_(True)
            opt = torch.optim.Adam([v_opt], lr=0.15)
            losses = []
            for _ in range(40):
                opt.zero_grad()
                l = rollout(v_opt)
                l.backward()
                opt.step()
                losses.append(float(l.item()))

            final_dist_cm = 100.0 * math.sqrt(losses[-1])
            init_dist_cm = 100.0 * math.sqrt(losses[0])
            results[label] = {
                "ad_grad": [float(ad[0].item()), float(ad[1].item())],
                "fd_grad": fds,
                "rel_err_vx": rel_vx,
                "rel_err_vy": rel_vy,
                "grad_cos_sim": cos_sim,
                "init_dist_cm": init_dist_cm,
                "final_dist_cm": final_dist_cm,
                "init_loss": losses[0],
                "final_loss": losses[-1],
                "fwd_bwd_18steps_ms": step_ms,
            }
            print(
                f"  {label:32s} | vy grad: ad={ad[1].item():8.4f} fd={fds[1]:8.4f} (rel={rel_vy:6.2%}) "
                f"| cos={cos_sim:+.4f} | dist: {init_dist_cm:5.2f}cm -> {final_dist_cm:5.2f}cm ({step_ms:.1f}ms)",
                flush=True,
            )
        finally:
            sim.close()
    return results


def exp_2b_contact_sysid() -> dict[str, Any]:
    """Recover unknown (contact_ke, contact_mu) via DifferentiableEnv.set_physics_params."""
    print(
        "\n=== Experiment 2B: Differentiable Contact System ID via DifferentiableEnv ===",
        flush=True,
    )
    results: dict[str, Any] = {}
    true_ke = 5000.0
    true_mu = 0.65
    init_ke = 1500.0
    init_mu = 0.20

    with tempfile.TemporaryDirectory() as tmpdir:
        anchor_urdf = Path(tmpdir) / "anchor.urdf"
        anchor_urdf.write_text(
            '<robot name="anchor"><link name="base"><inertial><mass value="1"/>'
            '<inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial></link></robot>'
        )

        class _SlideBounceEnv(DifferentiableEnv):
            def _setup_robot(self, **kwargs: Any) -> Any:
                del kwargs
                self.single_action_space = gym.spaces.Box(
                    -1.0, 1.0, shape=(2,), dtype=np.float32
                )
                self.single_observation_space = gym.spaces.Box(
                    -np.inf, np.inf, shape=(6,), dtype=np.float32
                )
                return self.robot

            def _declare_robot(self, **kwargs: Any) -> Any:
                self.sim.add_rigid_object(
                    RigidObjectCfg(
                        uid="slider",
                        shape=CubeCfg(size=(0.2, 0.2, 0.2)),
                        init_pos=(0.0, 0.0, 0.094),
                    )
                )
                return super()._declare_robot(**kwargs)

            def _map_action(
                self, state: Any, action: torch.Tensor
            ) -> dict[str, torch.Tensor]:
                del state
                fx = action[:, 0] * 35.0
                fz = action[:, 1] * 20.0
                z = torch.zeros_like(fx)
                w = torch.stack((fx, z, fz, z, z, z), dim=-1)
                return {"wrench": self.dynamics_view.body_wrench_tensor("slider", w)}

            def _observe(
                self, state: Any, task: dict[str, torch.Tensor]
            ) -> torch.Tensor:
                del task
                pos, _ = self.dynamics_view.body_poses(state, "slider")
                vel, _ = self.dynamics_view.body_velocities(state, "slider")
                return torch.cat((pos, vel), dim=-1)

            def _evaluate_transition(
                self,
                previous: Any,
                action: torch.Tensor,
                successor: Any,
                task: dict[str, torch.Tensor],
            ) -> tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                dict[str, torch.Tensor],
                dict[str, Any],
            ]:
                del previous, action
                obs = self._observe(successor, task)
                rew = -obs[:, 2] ** 2
                done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                return rew, done, done, task, {}

        for label, col_name in (
            ("NewtonTangent + SmoothSoftplus", "newton_tangent"),
            ("SmoothAnalytic + SmoothSoftplus", "smooth_analytic"),
        ):
            env = _SlideBounceEnv(
                EmbodiedEnvCfg(
                    num_envs=2,
                    max_episode_steps=40,
                    sim_steps_per_control=1,
                    robot=RobotCfg(
                        uid="anchor", fpath=str(anchor_urdf), build_pk_chain=False
                    ),
                    differentiation=DifferentiationCfg(
                        mode="dynamics",
                        params=(
                            DiffPhysicsParamSpec(
                                group="contact_ke",
                                entity=0,
                                bounds=(200.0, 20000.0),
                                name="ke",
                                batched=False,
                                custom_group=True,
                            ),
                            DiffPhysicsParamSpec(
                                group="contact_mu",
                                entity=0,
                                bounds=(0.01, 2.0),
                                name="mu",
                                batched=False,
                                custom_group=True,
                            ),
                        ),
                    ),
                    sim_cfg=SimulationManagerCfg(
                        headless=True,
                        render_cfg=RenderCfg(renderer="no-render"),
                        enable_ground_plane=True,
                        arena_space=0.0,
                        num_envs=2,
                        physics_cfg=NewtonPhysicsCfg(
                            device="cuda:0",
                            physics_dt=0.005,
                            num_substeps=1,
                            requires_grad=True,
                            collision_cfg=None,
                            use_cuda_graph=False,
                            sync_to_renderer=False,
                            solver_cfg=ProviderNewtonSolverCfg(
                                provider_factory=ComposableDiffProvider,
                                options={
                                    "integrator": "semi_implicit",
                                    "collision": col_name,
                                    "contact_force": "softplus",
                                    "contact_ke": true_ke,
                                    "contact_kd": 30.0,
                                    "contact_mu": true_mu,
                                    "contact_beta": 500.0,
                                },
                            ),
                        ),
                    ),
                )
            )
            try:
                horizon = 15
                act_seq = torch.zeros((horizon, 2, 2), device=DEVICE)
                act_seq[:, :, 0] = 1.0  # lateral sliding push (+35 N)
                act_seq[:, :, 1] = -0.5  # slight downward press (-10 N)

                def run_traj(ke_t: torch.Tensor, mu_t: torch.Tensor) -> torch.Tensor:
                    env.reset(seed=0)
                    env.set_physics_params({"ke": ke_t, "mu": mu_t})
                    obs_list = []
                    for t in range(horizon):
                        obs, _, _, _, _ = env.step(act_seq[t])
                        obs_list.append(obs)
                    return torch.stack(obs_list, dim=0)

                with torch.no_grad():
                    gt_traj = run_traj(
                        torch.tensor(true_ke, device=DEVICE),
                        torch.tensor(true_mu, device=DEVICE),
                    ).detach()

                # Optimize in log-space for scale-invariant conditioning
                log_ke = torch.tensor(
                    math.log(init_ke), device=DEVICE, requires_grad=True
                )
                log_mu = torch.tensor(
                    math.log(init_mu), device=DEVICE, requires_grad=True
                )
                opt = torch.optim.Adam([log_ke, log_mu], lr=0.08)
                losses = []
                t0 = time.perf_counter()
                for _ in range(80):
                    opt.zero_grad()
                    ke_cur = torch.exp(log_ke).clamp(200.0, 20000.0)
                    mu_cur = torch.exp(log_mu).clamp(0.01, 2.0)
                    pred = run_traj(ke_cur, mu_cur)
                    # Weight z-position (100x) and x-velocity (10x) so both ke and mu are strongly observable
                    diff = pred - gt_traj
                    loss = (
                        1000.0 * (diff[:, :, 2] ** 2).mean()
                        + 50.0 * (diff[:, :, 0] ** 2).mean()
                        + 10.0 * (diff[:, :, 3] ** 2).mean()
                        + 10.0 * (diff[:, :, 5] ** 2).mean()
                    )
                    loss.backward()
                    opt.step()
                    losses.append(float(loss.item()))
                torch.cuda.synchronize()
                elapsed_s = time.perf_counter() - t0
                est_ke = float(torch.exp(log_ke).item())
                est_mu = float(torch.exp(log_mu).item())
                ke_err = abs(est_ke - true_ke) / true_ke
                mu_err = abs(est_mu - true_mu) / true_mu
                results[label] = {
                    "true_ke": true_ke,
                    "init_ke": init_ke,
                    "est_ke": est_ke,
                    "ke_rel_err": ke_err,
                    "true_mu": true_mu,
                    "init_mu": init_mu,
                    "est_mu": est_mu,
                    "mu_rel_err": mu_err,
                    "init_loss": losses[0],
                    "final_loss": losses[-1],
                    "wall_s_80iters": elapsed_s,
                }
                print(
                    f"  {label:32s} | ke: {init_ke:.0f}->{est_ke:.1f} (true {true_ke:.0f}, err={ke_err:.2%}) "
                    f"| mu: {init_mu:.2f}->{est_mu:.4f} (true {true_mu:.2f}, err={mu_err:.2%}) "
                    f"| loss: {losses[0]:.4e}->{losses[-1]:.4e} ({elapsed_s:.1f}s)",
                    flush=True,
                )
            finally:
                env.close()
    return results


def main() -> None:
    out = {
        "exp_2a1_precontact_deadzone": exp_2a1_precontact_deadzone(),
        "exp_2a2_oblique_billiard_normal_derivative": exp_2a2_oblique_billiard_normal_derivative(),
        "exp_2b_contact_sysid": exp_2b_contact_sysid(),
    }
    print("\n=== JSON_SUMMARY_START ===")
    print(json.dumps(out, indent=2))
    print("=== JSON_SUMMARY_END ===")


if __name__ == "__main__":
    main()
