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
"""Static collider audit and 3-regime analytic VJP vs central FD gradient verification.

Implements Benchmark Proposal Metric #3 (Gradient Quality):
- Static collider pair audit via DexSim ``unsupported_collider_pairs``
- Coordinate-wise central finite differences vs analytic VJP from identical
  initial states across three requested contact regimes. Each sample records
  its observed regime separately after any perturbation of the initial pose.
    1. ``no_contact``        (airborne free flight: ncon == 0 throughout)
    2. ``persistent_contact`` (settled stance: ncon > 0 throughout)
    3. ``contact_switching``  (touchdown transition: ncon == 0 -> ncon > 0)
- Swept across precision modes (``fp64``, ``fp32_refined``, ``fp32``)
- Reports relative L2 error, cosine similarity, analytic/FD gradient norms, norm ratio,
  finiteness, and adjoint validity fraction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from .gradient_checks import contact_evidence, validate_resume

if TYPE_CHECKING:
    from ..envs.env import IsaacVelocityDiffEnv


def _scalar_objective(
    env: IsaacVelocityDiffEnv,
    st_seq: list[torch.Tensor],
    act_seq: torch.Tensor,
) -> torch.Tensor:
    """Smooth differentiable locomotion objective sensitive to root & joint states."""
    loss = torch.zeros((), dtype=torch.float32, device=env.device)
    for t, st in enumerate(st_seq):
        qpos = st[:, : env.nq]
        qvel = st[:, env.nq :]
        z = qpos[:, env._root_qadr + 2]
        v_xy = qvel[:, env._root_dadr : env._root_dadr + 2]
        w_b = qvel[:, env._root_dadr + 3 : env._root_dadr + 6]
        q_rel = qpos[:, env._act_qadr] - env._q_default.unsqueeze(0)
        # Rich smooth scalar mixing linear vel, ang vel, height, posture, action
        loss = loss + (
            (v_xy[:, 0] - 0.5).square().mean()
            + 0.5 * v_xy[:, 1].square().mean()
            + 0.2 * w_b.square().sum(dim=-1).mean()
            + 1.0 * (z - float(env.spec.init_root_pos[2])).square().mean()
            + 0.1 * q_rel.square().mean()
            + 0.01 * act_seq[t].square().mean()
        )
    return loss


def _rollout_from_state(
    env: IsaacVelocityDiffEnv,
    s0: torch.Tensor,
    act_seq: torch.Tensor,
    *,
    substeps_per_step: int,
    actuator_snap: tuple[tuple[torch.Tensor, ...], dict[str, Any]] | None = None,
) -> tuple[torch.Tensor, list[int], float]:
    if env._diff_actuator is not None and actuator_snap is not None:
        snap_tensors, snap_meta = actuator_snap
        env._diff_actuator.restore_state_tensors(tuple(t.clone() for t in snap_tensors))
        env._diff_actuator.restore_state_meta(snap_meta)
    st = s0
    st_seq: list[torch.Tensor] = []
    ncon_hist: list[int] = []
    valid_steps = 0
    total_substeps = 0
    for t in range(act_seq.shape[0]):
        if env._diff_actuator is not None:
            q_target = (
                env._q_default.unsqueeze(0) + float(env.spec.action_scale) * act_seq[t]
            )
            for _ in range(substeps_per_step):
                q_j = st[:, env._act_qadr]
                qd_j = st[:, env.nq + env._act_dadr]
                tau_sub = env._diff_actuator.compute(q_target, q_j, qd_j)
                ctrl = torch.matmul(q_j + tau_sub, env._act_to_ctrl_mat)
                st, con_view = env.functional_dynamics.step_mujoco(
                    st, ctrl, params=None
                )
                n_act = int((con_view.normal_force[0].detach() > 1e-4).sum().item())
                ncon_hist.append(n_act)
                valid_steps += int(con_view.adjoint_valid[0].item())
                total_substeps += 1
        else:
            ctrl = env._action_to_ctrl(act_seq[t])
            for _ in range(substeps_per_step):
                st, con_view = env.functional_dynamics.step_mujoco(
                    st, ctrl, params=None
                )
                n_act = int((con_view.normal_force[0].detach() > 1e-4).sum().item())
                ncon_hist.append(n_act)
                valid_steps += int(con_view.adjoint_valid[0].item())
                total_substeps += 1
        st_seq.append(st)
    loss = _scalar_objective(env, st_seq, act_seq)
    return loss, ncon_hist, valid_steps / max(1, total_substeps)


def _prepare_regime_states(env: IsaacVelocityDiffEnv) -> dict[str, torch.Tensor]:
    """Construct candidate states for three contact regimes (B=1)."""
    env.reset(seed=123)
    base_st = env._phys_state.detach().clone()
    if env.is_rough and env.terrain_map is not None:
        # Place over active undulating slope/rough region in L2 (x=2.2, y=1.8)
        base_st[:, env._root_qadr] = 2.2
        base_st[:, env._root_qadr + 1] = 1.8
        gz = env.terrain_map.query_height(
            base_st[:, env._root_qadr : env._root_qadr + 2]
        )
        base_st[:, env._root_qadr + 2] = gz + float(env.spec.init_root_pos[2]) + 0.03

    # 1. No contact: lift robot 0.80 m into free flight
    s_air = base_st.clone()
    s_air[:, env._root_qadr + 2] += 0.80

    # 2. Persistent contact: settle on ground/heightfield for 30 control steps (0.60 s)
    with torch.no_grad():
        st = base_st.clone()
        zero_act = torch.zeros((1, env.action_dim), device=env.device)
        if env._diff_actuator is not None:
            env._diff_actuator.reset_all(enable_dr=False)
            q_target = env._q_default.unsqueeze(0)
            for _ in range(30 * env.control_substeps):
                q_j = st[:, env._act_qadr]
                qd_j = st[:, env.nq + env._act_dadr]
                tau_sub = env._diff_actuator.compute(q_target, q_j, qd_j)
                ctrl = torch.matmul(q_j + tau_sub, env._act_to_ctrl_mat)
                st, _ = env.functional_dynamics.step_mujoco(st, ctrl, params=None)
        else:
            zero_ctrl = env._action_to_ctrl(zero_act)
            for _ in range(30 * env.control_substeps):
                st, _ = env.functional_dynamics.step_mujoco(st, zero_ctrl, params=None)
        s_stance = st.detach().clone()

    # 3. Contact switching: place 14 mm above settled stance with downward velocity -0.35 m/s
    with torch.no_grad():
        s_switch = s_stance.clone()
        s_switch[:, env.nq :] = 0.0
        s_switch[:, env._root_qadr + 2] += 0.014
        s_switch[:, env.nq + env._root_dadr + 2] = -0.35

    return {
        "no_contact": s_air,
        "persistent_contact": s_stance,
        "contact_switching": s_switch,
    }


def verify_per_world_dr_gradients(
    task_id: str,
    *,
    precisions: tuple[str, ...] = ("fp32_refined",),
    horizon: int = 2,
    substeps: int | None = None,
    eps: float = 5e-4,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Verify DexSim differentiable per-world mass + friction DR backward gradients vs central FD (B=4)."""
    from ..envs.env import IsaacVelocityDiffEnv

    scales = [0.7, 1.0, 1.3, 1.6]
    frics = [0.5, 0.7, 0.9, 1.1]
    out: dict[str, Any] = {
        "task": task_id,
        "mass_scales": scales,
        "frictions": frics,
        "precisions": {},
    }
    for prec in precisions:
        env = IsaacVelocityDiffEnv(
            task_id,
            num_envs=4,
            precision_mode=prec,
            device=device,
            seed=42,
            enable_dr=True,
            enable_obs_noise=False,
            enable_push=False,
            enable_physics_dr=True,
            use_forward_cuda_graph=False,
        )
        eff_substeps = int(env.control_substeps if substeps is None else substeps)
        try:
            env.reset(seed=42)
            mass = env._base_body_mass.clone()
            fric = env._base_geom_friction.clone()
            mov = env._mass_dr_bid - 1
            mass[:, mov] = mass[:, mov] * torch.tensor(scales, device=env.device)
            if fric.shape[1] > 1:
                fric[:, 1:] = torch.tensor(frics, device=env.device).unsqueeze(-1)
            params = {"body_mass": mass, "geom_friction": fric}

            with torch.no_grad():
                st = env._phys_state.clone()
                if env.is_rough and env.terrain_map is not None:
                    st[:, env._root_qadr] = 2.2
                    st[:, env._root_qadr + 1] = 1.8
                    gz = env.terrain_map.query_height(
                        st[:, env._root_qadr : env._root_qadr + 2]
                    )
                    st[:, env._root_qadr + 2] = (
                        gz + float(env.spec.init_root_pos[2]) + 0.03
                    )
                if env._diff_actuator is not None:
                    env._diff_actuator.reset_all(enable_dr=False)
                    q_target = env._q_default.unsqueeze(0).expand(4, -1)
                    for _ in range(25 * eff_substeps):
                        q_j = st[:, env._act_qadr]
                        qd_j = st[:, env.nq + env._act_dadr]
                        tau_sub = env._diff_actuator.compute(q_target, q_j, qd_j)
                        zc = torch.matmul(q_j + tau_sub, env._act_to_ctrl_mat)
                        st, _ = env.functional_dynamics.step_mujoco(
                            st, zc, params=params
                        )
                else:
                    zc = env._action_to_ctrl(
                        torch.zeros((4, env.action_dim), device=env.device)
                    )
                    for _ in range(25 * eff_substeps):
                        st, _ = env.functional_dynamics.step_mujoco(
                            st, zc, params=params
                        )
            s0 = st.detach().clone()
            act_snap = (
                (
                    tuple(
                        t.detach().clone() for t in env._diff_actuator.state_tensors()
                    ),
                    env._diff_actuator.state_meta(),
                )
                if env._diff_actuator is not None
                else None
            )
            gen = torch.Generator(device=env.device).manual_seed(777)
            u_base = 0.05 * torch.randn(
                (horizon, 4, env.action_dim), generator=gen, device=env.device
            )

            def _eval_vec(u_in: torch.Tensor) -> torch.Tensor:
                if env._diff_actuator is not None and act_snap is not None:
                    env._diff_actuator.restore_state_tensors(
                        tuple(t.clone() for t in act_snap[0])
                    )
                    env._diff_actuator.restore_state_meta(act_snap[1])
                cur = s0
                tot = torch.zeros(4, device=env.device)
                for t in range(horizon):
                    if env._diff_actuator is not None:
                        q_target = (
                            env._q_default.unsqueeze(0)
                            + float(env.spec.action_scale) * u_in[t]
                        )
                        for _ in range(eff_substeps):
                            q_j = cur[:, env._act_qadr]
                            qd_j = cur[:, env.nq + env._act_dadr]
                            tau_sub = env._diff_actuator.compute(q_target, q_j, qd_j)
                            c = torch.matmul(q_j + tau_sub, env._act_to_ctrl_mat)
                            cur, _ = env.functional_dynamics.step_mujoco(
                                cur, c, params=params
                            )
                    else:
                        c = env._action_to_ctrl(u_in[t])
                        for _ in range(eff_substeps):
                            cur, _ = env.functional_dynamics.step_mujoco(
                                cur, c, params=params
                            )
                    v_xy = cur[:, env.nq + env._root_dadr : env.nq + env._root_dadr + 2]
                    z = cur[:, env._root_qadr + 2]
                    tot = (
                        tot
                        + (v_xy[:, 0] - 0.5).square()
                        + 0.5 * v_xy[:, 1].square()
                        + (z - float(env.spec.init_root_pos[2])).square()
                    )
                return tot

            u_an = u_base.detach().clone().requires_grad_(True)
            loss_vec = _eval_vec(u_an)
            (g_an,) = torch.autograd.grad(loss_vec.sum(), u_an)
            g_fd = torch.zeros_like(u_base)
            with torch.no_grad():
                for t in range(horizon):
                    for j in range(env.action_dim):
                        up = u_base.detach().clone()
                        up[t, :, j] += eps
                        um = u_base.detach().clone()
                        um[t, :, j] -= eps
                        g_fd[t, :, j] = (_eval_vec(up) - _eval_vec(um)) / (2.0 * eps)

            worlds_res = []
            for w in range(4):
                a = g_an[:, w].reshape(-1).double()
                f = g_fd[:, w].reshape(-1).double()
                an_n = float(a.norm().item())
                fd_n = float(f.norm().item())
                cos = float(torch.dot(a, f).item() / max(an_n * fd_n, 1e-12))
                rel = float((a - f).norm().item() / max(fd_n, 1e-12))
                worlds_res.append(
                    {
                        "world": w,
                        "mass_scale": scales[w],
                        "friction": frics[w],
                        "cosine_sim": round(cos, 6),
                        "rel_l2": round(rel, 6),
                        "an_norm": round(an_n, 6),
                        "fd_norm": round(fd_n, 6),
                    }
                )
                print(
                    f"[PER-WORLD-DR][{task_id}][{prec}][w={w} m={scales[w]:.1f} mu={frics[w]:.1f}] "
                    f"cos={cos:.6f} rel_l2={rel:.5f} an={an_n:.5f} fd={fd_n:.5f}",
                    flush=True,
                )
            out["precisions"][prec] = worlds_res
        finally:
            env.close()
    return out


def verify_task_gradients(
    task_id: str,
    *,
    precisions: tuple[str, ...] = ("fp64", "fp32_refined", "fp32"),
    horizon: int = 2,
    substeps: int | None = None,
    eps: float = 5e-4,
    num_samples: int = 3,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Compare coordinate finite differences with analytic VJPs on three sets of states."""
    from ..envs.env import IsaacVelocityDiffEnv

    report: dict[str, Any] = {
        "task": task_id,
        "horizon": horizon,
        "substeps_per_step": substeps,
        "num_samples": int(num_samples),
        "eps": eps,
        "precisions": {},
    }

    for prec in precisions:
        env = IsaacVelocityDiffEnv(
            task_id,
            num_envs=1,
            precision_mode=prec,
            device=device,
            seed=42,
            enable_dr=False,
            enable_obs_noise=False,
            enable_push=False,
            enable_physics_dr=False,
            use_forward_cuda_graph=False,
            check_residual=(prec == "fp64"),
        )
        eff_substeps = int(env.control_substeps if substeps is None else substeps)
        report["substeps_per_step"] = eff_substeps
        try:
            if "audit" not in report:
                m = env.mj_model
                import mujoco

                gtypes: dict[str, int] = {}
                for g in range(m.ngeom):
                    gn = mujoco.mjtGeom(int(m.geom_type[g])).name
                    gtypes[gn] = gtypes.get(gn, 0) + 1
                report["audit"] = {
                    "nq": env.nq,
                    "nv": env.nv,
                    "nu": env.nu,
                    "action_dim": env.action_dim,
                    "obs_dim": env.obs_dim,
                    "control_substeps": int(env.control_substeps),
                    "nbody": int(m.nbody),
                    "ngeom": int(m.ngeom),
                    "geom_types": gtypes,
                    "unsupported_collider_pairs_count": len(
                        env.unsupported_collider_pairs
                    ),
                    "unsupported_collider_pairs": [
                        list(p) for p in env.unsupported_collider_pairs[:10]
                    ],
                }

            regime_states = _prepare_regime_states(env)
            prec_res: dict[str, Any] = {}
            for regime_name, s0_base in regime_states.items():
                sample_recs: list[dict[str, Any]] = []
                for samp_i in range(max(1, int(num_samples))):
                    gen = torch.Generator(device=env.device).manual_seed(
                        777 + samp_i * 97
                    )
                    u_base = 0.05 * torch.randn(
                        (horizon, 1, env.action_dim), generator=gen, device=env.device
                    )
                    s0 = s0_base.clone()
                    if samp_i > 0:
                        # Small deterministic state perturbation across samples
                        s0[:, env._act_qadr] += 0.015 * torch.randn(
                            (1, env.action_dim), generator=gen, device=env.device
                        )
                    if env._diff_actuator is not None:
                        env._diff_actuator.reset_all(enable_dr=False)
                        act_snap = (
                            tuple(
                                t.detach().clone()
                                for t in env._diff_actuator.state_tensors()
                            ),
                            env._diff_actuator.state_meta(),
                        )
                    else:
                        act_snap = None
                    # Analytic VJP
                    u_an = u_base.detach().clone().requires_grad_(True)
                    loss_an, ncon_hist, valid_frac = _rollout_from_state(
                        env,
                        s0.detach(),
                        u_an,
                        substeps_per_step=eff_substeps,
                        actuator_snap=act_snap,
                    )
                    (g_an,) = torch.autograd.grad(loss_an, u_an)
                    g_an_flat = g_an.detach().reshape(-1).double()

                    # Retain both perturbations. Equal counts alone cannot establish contact identity.
                    n_coord = int(u_base.numel())
                    g_fd_vals = np.zeros(n_coord, dtype=np.float64)
                    perturbations = []
                    with torch.no_grad():
                        u_flat = u_base.detach().reshape(-1)
                        for idx in range(n_coord):
                            u_p = u_flat.clone()
                            u_p[idx] += eps
                            lp, ncon_p, _ = _rollout_from_state(
                                env,
                                s0.detach(),
                                u_p.view_as(u_base),
                                substeps_per_step=eff_substeps,
                                actuator_snap=act_snap,
                            )
                            u_m = u_flat.clone()
                            u_m[idx] -= eps
                            lm, ncon_m, _ = _rollout_from_state(
                                env,
                                s0.detach(),
                                u_m.view_as(u_base),
                                substeps_per_step=eff_substeps,
                                actuator_snap=act_snap,
                            )
                            plus, minus = float(lp.item()), float(lm.item())
                            g_fd_vals[idx] = (plus - minus) / (2.0 * eps)
                            perturbations.append((ncon_p, ncon_m, plus, minus))

                    g_fd_flat = torch.as_tensor(
                        g_fd_vals, dtype=torch.float64, device=env.device
                    )
                    an_finite = bool(torch.isfinite(g_an_flat).all().item())
                    an_norm = (
                        float(torch.linalg.norm(g_an_flat).item())
                        if an_finite
                        else float("nan")
                    )
                    fd_norm = float(torch.linalg.norm(g_fd_flat).item())
                    zero_grad = bool(
                        an_finite and fd_norm <= 1e-12 and an_norm <= 1e-12
                    )
                    if zero_grad:
                        rel_l2, cos_sim, norm_ratio = 0.0, 1.0, 1.0
                    elif an_finite and fd_norm > 1e-12 and an_norm > 1e-12:
                        rel_l2 = float(
                            torch.linalg.norm(g_an_flat - g_fd_flat).item()
                            / max(fd_norm, 1e-12)
                        )
                        cos_sim = float(
                            torch.dot(g_an_flat, g_fd_flat).item() / (an_norm * fd_norm)
                        )
                        norm_ratio = float(an_norm / fd_norm)
                    else:
                        rel_l2, cos_sim, norm_ratio = (
                            float("nan"),
                            float("nan"),
                            float("nan"),
                        )

                    # Keep the original thresholds by requested regime for archived comparisons.
                    is_pass = bool(
                        an_finite
                        and valid_frac >= 0.99
                        and np.isfinite(cos_sim)
                        and (
                            cos_sim >= 0.99
                            if regime_name != "contact_switching"
                            else cos_sim >= 0.90
                        )
                        and (
                            rel_l2 <= 0.05
                            if regime_name != "contact_switching"
                            else rel_l2 <= 0.50
                        )
                    )
                    sample_recs.append(
                        {
                            "ncon_min": int(min(ncon_hist)),
                            "ncon_max": int(max(ncon_hist)),
                            "ncon_first": int(ncon_hist[0]),
                            "ncon_last": int(ncon_hist[-1]),
                            **contact_evidence(
                                regime_name,
                                ncon_hist,
                                float(loss_an.item()),
                                g_an_flat.tolist(),
                                g_fd_vals.tolist(),
                                perturbations,
                            ),
                            "adjoint_valid_frac": round(valid_frac, 4),
                            "finite": an_finite,
                            "zero_grad": zero_grad,
                            "an_norm": (
                                round(an_norm, 6) if np.isfinite(an_norm) else None
                            ),
                            "fd_norm": (
                                round(fd_norm, 6) if np.isfinite(fd_norm) else None
                            ),
                            "norm_ratio": (
                                round(norm_ratio, 6)
                                if np.isfinite(norm_ratio)
                                else None
                            ),
                            "rel_l2": round(rel_l2, 6) if np.isfinite(rel_l2) else None,
                            "cosine_sim": (
                                round(cos_sim, 6) if np.isfinite(cos_sim) else None
                            ),
                            "passed": is_pass,
                        }
                    )

                cos_vals = [
                    r["cosine_sim"] for r in sample_recs if r["cosine_sim"] is not None
                ]
                rel_vals = [r["rel_l2"] for r in sample_recs if r["rel_l2"] is not None]
                rat_vals = [
                    r["norm_ratio"] for r in sample_recs if r["norm_ratio"] is not None
                ]
                pass_rate = sum(1 for r in sample_recs if r["passed"]) / len(
                    sample_recs
                )
                s0_rec = sample_recs[0]
                med_cos = float(np.median(cos_vals)) if cos_vals else None
                med_rel = float(np.median(rel_vals)) if rel_vals else None
                med_rat = float(np.median(rat_vals)) if rat_vals else None
                prec_res[regime_name] = {
                    "regime_mismatches": sum(
                        not r["regime_matches"] for r in sample_recs
                    ),
                    "ncon_min": s0_rec["ncon_min"],
                    "ncon_max": s0_rec["ncon_max"],
                    "ncon_first": s0_rec["ncon_first"],
                    "ncon_last": s0_rec["ncon_last"],
                    "contact_consistent_frac": round(
                        float(
                            np.mean([r["contact_consistent_frac"] for r in sample_recs])
                        ),
                        4,
                    ),
                    "adjoint_valid_frac": round(
                        float(np.mean([r["adjoint_valid_frac"] for r in sample_recs])),
                        4,
                    ),
                    "finite": all(r["finite"] for r in sample_recs),
                    "pass_rate": round(pass_rate, 4),
                    "an_norm": s0_rec["an_norm"],
                    "fd_norm": s0_rec["fd_norm"],
                    "norm_ratio": round(med_rat, 6) if med_rat is not None else None,
                    "rel_l2": round(med_rel, 6) if med_rel is not None else None,
                    "cosine_sim": round(med_cos, 6) if med_cos is not None else None,
                    "exploded_or_vanished": bool(
                        (not all(r["finite"] for r in sample_recs))
                        or (med_rat is None)
                        or (med_rat > 10.0)
                        or (med_rat < 0.1)
                    ),
                    "samples": sample_recs,
                }
                print(
                    f"[{task_id:18s}][{prec:12s}][{regime_name:18s}] "
                    f"sub={eff_substeps} ncon={s0_rec['ncon_first']}->{s0_rec['ncon_last']} "
                    f"valid={prec_res[regime_name]['adjoint_valid_frac']:.2f} "
                    f"rel_l2={med_rel if med_rel is not None else float('nan'):.5f} "
                    f"cos={med_cos if med_cos is not None else float('nan'):.6f} "
                    f"mismatches={prec_res[regime_name]['regime_mismatches']} "
                    f"pass={pass_rate*100:.0f}%",
                    flush=True,
                )
            report["precisions"][prec] = prec_res
        finally:
            env.close()

    return report


def build_parser() -> argparse.ArgumentParser:
    """Build the diagnostic CLI without initializing the simulator."""
    p = argparse.ArgumentParser(
        description="Static Collider Audit & 3-Regime Gradient Check"
    )
    p.add_argument(
        "--tasks",
        nargs="+",
        default=["go2_flat_implicit", "h1_flat", "g1_37dof_flat", "cassie_flat"],
    )
    p.add_argument("--precisions", nargs="+", default=["fp64", "fp32_refined", "fp32"])
    p.add_argument("--horizon", type=int, default=2)
    p.add_argument("--substeps", type=int, default=None)
    p.add_argument("--num-samples", type=int, default=3)
    p.add_argument("--eps", type=float, default=5e-4)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--check-dr",
        action="store_true",
        help="Also run 4-world per-world mass+friction DR gradient check",
    )
    p.add_argument(
        "--out", type=str, default="outputs/diff_locomotion/audit/gradient_audit.json"
    )
    return p


def main() -> None:
    p = build_parser()
    args = p.parse_args()
    if min(args.horizon, args.num_samples) < 1 or (
        args.substeps is not None and args.substeps < 1
    ):
        p.error("Horizon, substeps and number of samples must be positive.")
    if not np.isfinite(args.eps) or args.eps <= 0:
        p.error("Use a finite, positive --eps.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if (args.resume and out_path.exists())
        else {}
    )
    if args.resume:
        validate_resume(
            results,
            horizon=args.horizon,
            substeps=args.substeps,
            num_samples=args.num_samples,
            eps=args.eps,
            precisions=args.precisions,
            check_dr=args.check_dr,
        )
    for t in args.tasks:
        if args.resume and t in results:
            print(f"[{t:18s}] Skipping already-verified task (--resume)", flush=True)
            continue
        results[t] = verify_task_gradients(
            t,
            precisions=tuple(args.precisions),
            horizon=args.horizon,
            substeps=args.substeps,
            num_samples=args.num_samples,
            eps=args.eps,
            device=args.device,
        )
        if args.check_dr:
            results[t]["per_world_dr"] = verify_per_world_dr_gradients(
                t,
                precisions=("fp32_refined",),
                horizon=args.horizon,
                substeps=args.substeps,
                eps=args.eps,
                device=args.device,
            )
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved gradient quality report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
