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

"""Task S5b: Differentiable Physics Parameters — Gradient-Adversarial DR & Online System ID.

Demonstrates two capabilities that black-box RL (e.g. PPO) mathematically cannot perform,
powered by the analytic differentiable physics parameter VJP in
``PureMuJoCoForestGPUAdjoint.step(..., params=...)`` on ``ForceSlideBoxEnv``:

1. **Experiment 1 — Gradient-Adversarial Domain Randomization (Grad-AdvDR-SHAC) vs
   Uniform-DR-SHAC vs Nominal-SHAC**:
   Computes exact ``d(task_loss) / d(phi)`` through multi-step frictional contact physics
   (``body_mass``, ``geom_friction``, ``actuator_kp``) and performs projected gradient ascent
   on per-world physics parameters to harden the policy against minimax worst-case regimes.

2. **Experiment 2 — Sub-Second CUDA-Graph Online System ID vs GPU-Batched Black-Box CEM**:
   Recovers 4 hidden physical parameters (``box_mass``, ``floor_friction``, ``tip_friction``,
   ``actuator_kp_z``) from a 16-step contact-rich trajectory in ``< 500 ms`` via a single
   captured ``torch.cuda.CUDAGraph()`` with exact analytic physics gradients, compared
   directly against a fully GPU-parallelized zero-gradient Cross-Entropy Method (CEM).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from embodichain.learning.rl.algo import APGActorCritic, APGActorCriticCfg
from embodichain.learning.rl.bptt import TruncatedBPTTStrategy
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.learning.rl.utils import OptimizerCfg

from ..core.runner import build_actor_critic, evaluate_policy
from .s5_force_slide import ForceSlideBoxEnv, _resolve_mj_id

# ---------------------------------------------------------------------------
# Physics Parameter Box & Evaluation Regimes
# ---------------------------------------------------------------------------

# 4D parameter vector phi = [box_mass, floor_friction, tip_friction, kp_scale]
PHI_NAMES: tuple[str, ...] = ("box_mass", "floor_friction", "tip_friction", "kp_scale")
PHI_NOMINAL: tuple[float, float, float, float] = (0.80, 0.05, 1.15, 1.00)
PHI_MIN: tuple[float, float, float, float] = (0.40, 0.02, 0.65, 0.65)
PHI_MAX: tuple[float, float, float, float] = (1.80, 0.16, 1.60, 1.35)

EVAL_REGIMES: list[dict[str, Any]] = [
    {
        "key": "nominal",
        "label": "1. Nominal",
        "phi": (0.80, 0.05, 1.15, 1.00),
    },
    {
        "key": "heavy_payload",
        "label": "2. Heavy Payload",
        "phi": (1.80, 0.05, 1.15, 1.00),
    },
    {
        "key": "high_drag_slippery",
        "label": "3. High Floor Drag + Slippery Tip",
        "phi": (1.20, 0.15, 0.70, 1.00),
    },
    {
        "key": "weak_servos",
        "label": "4. Weak Servos",
        "phi": (1.40, 0.10, 0.85, 0.68),
    },
    {
        "key": "adversarial_corner",
        "label": "5. Adversarial Worst Corner",
        "phi": (1.80, 0.16, 0.65, 0.65),
    },
]

# Experiment 2 SysID ground truth, nominal initial guess, and shared bounds:
# theta = [box_mass, floor_friction, tip_friction, actuator_kp_z]
SYSID_NAMES: tuple[str, ...] = (
    "box_mass",
    "floor_friction",
    "tip_friction",
    "actuator_kp_z",
)
SYSID_NOMINAL: tuple[float, float, float, float] = (0.80, 0.05, 1.15, 220.0)
SYSID_TRUE: tuple[float, float, float, float] = (1.55, 0.13, 0.82, 165.0)
SYSID_MIN: tuple[float, float, float, float] = (0.40, 0.02, 0.65, 143.0)
SYSID_MAX: tuple[float, float, float, float] = (1.80, 0.16, 1.60, 297.0)


# ---------------------------------------------------------------------------
# Differentiable Parameterized ForceSlideBoxEnv
# ---------------------------------------------------------------------------


class ParameterizedForceSlideBoxEnv(ForceSlideBoxEnv):
    """ForceSlideBoxEnv with per-world or shared differentiable physics parameters.

    Maps a compact 4D parameter tensor ``phi = [box_mass, floor_mu, tip_mu, kp_scale]``
    into the ``PureMuJoCoForestGPUAdjoint.step(..., params=...)`` dictionary:
    - ``body_mass``: replaces the box moving-body mass while keeping pusher link masses.
    - ``geom_friction``: sets BOTH ``floor`` and ``box_geom`` sliding friction to
      ``floor_mu`` (matching MuJoCo's ``max(mu_1, mu_2)`` contact combination rule so
      floor-box friction equals ``floor_mu`` everywhere on ``[0.02, 0.16]`` including
      below nominal ``0.05``, while tip-box friction is always ``max(tip_mu, floor_mu)
      = tip_mu`` since ``tip_mu >= 0.65 > 0.16 >= floor_mu``).
    - ``actuator_kp``: scales all three position actuators (or only ``act_z`` in SysID).
    """

    def __init__(
        self,
        num_envs: int = 64,
        *,
        precision_mode: str = "fp32_refined",
        device: str | torch.device = "cuda:0",
        seed: int = 0,
    ) -> None:
        super().__init__(
            num_envs=num_envs,
            precision_mode=precision_mode,
            device=device,
            seed=seed,
        )
        m = self.mj_model
        self._floor_geom_id = _resolve_mj_id(
            m, mujoco.mjtObj.mjOBJ_GEOM, m.ngeom, "floor"
        )
        self._tip_geom_id = _resolve_mj_id(
            m, mujoco.mjtObj.mjOBJ_GEOM, m.ngeom, "tip_geom"
        )
        self._box_geom_id = _resolve_mj_id(
            m, mujoco.mjtObj.mjOBJ_GEOM, m.ngeom, "box_geom"
        )
        self._box_mass_idx = self._box_body_id - 1

        self._default_params: dict[str, torch.Tensor] = self.adjoint.default_params()
        self._active_params: dict[str, torch.Tensor] | None = None

    def _step_params(self) -> Mapping[str, torch.Tensor] | None:
        return self._active_params

    def build_params_from_phi(self, phi: torch.Tensor) -> dict[str, torch.Tensor]:
        """Build differentiable ``params`` dict from ``phi`` of shape ``(4,)`` or ``(B, 4)``.

        ``phi = [box_mass, floor_friction, tip_friction, kp_scale]``.
        """
        batched = phi.ndim == 2
        mass_box = phi[:, 0] if batched else phi[0]
        floor_mu = phi[:, 1] if batched else phi[1]
        tip_mu = phi[:, 2] if batched else phi[2]
        kp_scale = phi[:, 3] if batched else phi[3]

        base_mass = self._default_params["body_mass"]
        mass_cols: list[torch.Tensor] = []
        for idx in range(base_mass.shape[0]):
            if idx == self._box_mass_idx:
                mass_cols.append(mass_box)
            else:
                mass_cols.append(base_mass[idx].expand_as(mass_box))
        body_mass = torch.stack(mass_cols, dim=-1).contiguous()

        base_gf = self._default_params["geom_friction"]
        gf_cols: list[torch.Tensor] = []
        for g in range(base_gf.shape[0]):
            if g == self._floor_geom_id or g == self._box_geom_id:
                gf_cols.append(floor_mu)
            elif g == self._tip_geom_id:
                gf_cols.append(tip_mu)
            else:
                gf_cols.append(base_gf[g].expand_as(floor_mu))
        geom_friction = torch.stack(gf_cols, dim=-1).contiguous()

        base_kp = self._default_params["actuator_kp"]
        if batched:
            actuator_kp = (base_kp.unsqueeze(0) * kp_scale.unsqueeze(-1)).contiguous()
        else:
            actuator_kp = (base_kp * kp_scale).contiguous()

        return {
            "body_mass": body_mass,
            "geom_friction": geom_friction,
            "actuator_kp": actuator_kp,
        }

    def build_sysid_params(self, theta: torch.Tensor) -> dict[str, torch.Tensor]:
        """Build differentiable ``params`` dict from ``theta`` of shape ``(4,)`` or ``(B, 4)``.

        ``theta = [box_mass, floor_friction, tip_friction, actuator_kp_z]`` where only
        the Z-axis actuator stiffness ``act_z`` varies (X/Y remain at nominal 220.0).
        """
        batched = theta.ndim == 2
        mass_box = theta[:, 0] if batched else theta[0]
        floor_mu = theta[:, 1] if batched else theta[1]
        tip_mu = theta[:, 2] if batched else theta[2]
        kp_z = theta[:, 3] if batched else theta[3]

        base_mass = self._default_params["body_mass"]
        mass_cols = [
            (
                mass_box
                if idx == self._box_mass_idx
                else base_mass[idx].expand_as(mass_box)
            )
            for idx in range(base_mass.shape[0])
        ]
        body_mass = torch.stack(mass_cols, dim=-1).contiguous()

        base_gf = self._default_params["geom_friction"]
        gf_cols = []
        for g in range(base_gf.shape[0]):
            if g == self._floor_geom_id or g == self._box_geom_id:
                gf_cols.append(floor_mu)
            elif g == self._tip_geom_id:
                gf_cols.append(tip_mu)
            else:
                gf_cols.append(base_gf[g].expand_as(floor_mu))
        geom_friction = torch.stack(gf_cols, dim=-1).contiguous()

        base_kp = self._default_params["actuator_kp"]
        kp_cols = [
            kp_z if a == self._act_z else base_kp[a].expand_as(kp_z)
            for a in range(base_kp.shape[0])
        ]
        actuator_kp = torch.stack(kp_cols, dim=-1).contiguous()

        return {
            "body_mass": body_mass,
            "geom_friction": geom_friction,
            "actuator_kp": actuator_kp,
        }

    def set_phi(self, phi: torch.Tensor | None) -> None:
        """Set active physics parameters from ``phi`` (or ``None`` for nominal)."""
        if phi is None:
            self._active_params = None
        else:
            self._active_params = self.build_params_from_phi(phi)


# ---------------------------------------------------------------------------
# Part 0: Finite-Difference Gradient Verification on ForceSlideBoxEnv
# ---------------------------------------------------------------------------


def _set_mj_model_params(
    mj_base: mujoco.MjModel,
    box_body_id: int,
    floor_geom_id: int,
    tip_geom_id: int,
    box_geom_id: int,
    act_z: int,
    phi: np.ndarray,
    *,
    kp_z_only: bool = False,
) -> mujoco.MjModel:
    """Apply 4D parameter vector to a deep-copied CPU MuJoCo MjModel for FP64 FD."""
    m = copy.deepcopy(mj_base)
    m.body_mass[box_body_id] = float(phi[0])
    sub = m.body_mass.copy()
    for b in range(m.nbody - 1, 0, -1):
        sub[m.body_parentid[b]] += sub[b]
    m.body_subtreemass[:] = sub

    m.geom_friction[floor_geom_id, 0] = float(phi[1])
    m.geom_friction[box_geom_id, 0] = float(phi[1])
    m.geom_friction[tip_geom_id, 0] = float(phi[2])

    if kp_z_only:
        kp = float(phi[3])
        m.actuator_gainprm[act_z, 0] = kp
        m.actuator_biasprm[act_z, 1] = -kp
    else:
        scale = float(phi[3])
        for a in range(m.nu):
            kp = float(mj_base.actuator_gainprm[a, 0]) * scale
            m.actuator_gainprm[a, 0] = kp
            m.actuator_biasprm[a, 1] = -kp
    return m


def _cpu_fp64_rollout_loss(
    mj_base: mujoco.MjModel,
    box_body_id: int,
    floor_geom_id: int,
    tip_geom_id: int,
    box_geom_id: int,
    act_z: int,
    phi_np: np.ndarray,
    st0_np: np.ndarray,
    ctrl_seq_np: np.ndarray,
    state_seed_np: np.ndarray,
    fn_seed_np: np.ndarray,
    *,
    kp_z_only: bool = False,
) -> float:
    """Exact CPU FP64 MuJoCo multi-step rollout loss matching GPU adjoint semantics."""
    m = _set_mj_model_params(
        mj_base,
        box_body_id,
        floor_geom_id,
        tip_geom_id,
        box_geom_id,
        act_z,
        phi_np,
        kp_z_only=kp_z_only,
    )
    d = mujoco.MjData(m)
    d.qpos[:] = st0_np[: m.nq]
    mujoco.mj_normalizeQuat(m, d.qpos)
    d.qvel[:] = st0_np[m.nq :]
    total = 0.0
    for t in range(ctrl_seq_np.shape[0]):
        d.ctrl[:] = ctrl_seq_np[t]
        mujoco.mj_step(m, d)
        st = np.r_[d.qpos, d.qvel]
        fn_tip = 0.0
        for c in range(d.ncon):
            con = d.contact[c]
            if con.efc_address < 0:
                continue
            frame = con.frame.reshape(3, 3)
            lf = np.zeros(6)
            mujoco.mj_contactForce(m, d, c, lf)
            f_world = lf[:3] @ frame
            fn_tip += 0.5 * (float(lf[0]) - float(f_world[2]))
        total += float(np.dot(st, state_seed_np[t])) + float(fn_tip * fn_seed_np[t])
    return total


def verify_param_gradients(
    precision_mode: str = "fp32_refined",
    device: str = "cuda:0",
    tol: float = 2e-3,
) -> dict[str, Any]:
    """Verify exact analytic physics parameter gradients on ForceSlideBoxEnv vs FP64 FD.

    Checks all 4 parameters (``box_mass``, ``floor_friction``, ``tip_friction``,
    ``actuator_kp``) across a multi-step contact-sliding rollout where BOTH
    floor-box sliding and tip-box shear/normal force are simultaneously active.
    """
    env = ParameterizedForceSlideBoxEnv(
        num_envs=1, precision_mode=precision_mode, device=device, seed=0
    )
    m = env.mj_model
    adj = env.adjoint

    # Construct a contact-rich sliding initial state:
    # - Box rests on floor with active XY velocity (floor-box sliding contact active)
    # - Pusher tip presses on top face of box with relative horizontal velocity so
    #   both normal contact force and tip-box tangential friction are actively engaged.
    st0_np = np.zeros(m.nq + m.nv, dtype=np.float64)
    st0_np[env._qbox + 0] = 0.02
    st0_np[env._qbox + 1] = -0.01
    st0_np[env._qbox + 2] = 0.0598
    st0_np[env._qbox + 3] = 1.0  # upright WXYZ quaternion
    st0_np[env._qx] = 0.025
    st0_np[env._qy] = -0.008
    st0_np[env._qz] = 0.1565  # ~3.3 mm compression -> ~6 N normal force

    # Initial velocities: box sliding in +X/+Y, tip moving faster in +X/-Y -> tip slips on box
    st0_np[m.nq + env._dx] = 0.55
    st0_np[m.nq + env._dy] = -0.35
    st0_np[m.nq + env._dz] = -0.04
    st0_np[m.nq + env._dbox + 0] = 0.18
    st0_np[m.nq + env._dbox + 1] = 0.08

    # 4 physics steps (2 control steps of ForceSlideBoxEnv) with active pushing & pressing
    H_fd = 4
    ctrl_seq_np = np.array(
        [
            [0.09, -0.05, 0.135],
            [0.10, -0.06, 0.138],
            [0.11, -0.05, 0.136],
            [0.12, -0.04, 0.134],
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(2026)
    state_seed_np = rng.standard_normal((H_fd, m.nq + m.nv))
    fn_seed_np = rng.standard_normal(H_fd)

    # Test point well inside Phi with active slip & floor drag
    phi_base_np = np.array([1.25, 0.11, 0.78, 0.85], dtype=np.float64)

    st0_t = torch.tensor(st0_np, dtype=torch.float32, device=device).unsqueeze(0)
    ctrl_t = torch.tensor(ctrl_seq_np, dtype=torch.float32, device=device).unsqueeze(1)
    s_seed_t = torch.tensor(state_seed_np, dtype=torch.float32, device=device)
    fn_seed_t = torch.tensor(fn_seed_np, dtype=torch.float32, device=device)

    phi_t = torch.tensor(
        phi_base_np, dtype=torch.float32, device=device, requires_grad=True
    )
    params_t = env.build_params_from_phi(phi_t)
    st = st0_t
    loss = torch.zeros((), dtype=torch.float32, device=device)
    for t in range(H_fd):
        st, con_out = adj.step(st, ctrl_t[t], params=params_t)
        fn_tip = ForceSlideBoxEnv._extract_tip_normal_force(con_out)
        loss = loss + (st[0] * s_seed_t[t]).sum() + fn_tip[0] * fn_seed_t[t]
    loss.backward()
    g_ana = phi_t.grad.detach().cpu().numpy().astype(np.float64)

    eps = 1e-5
    g_fd = np.zeros(4, dtype=np.float64)
    per_param: dict[str, dict[str, float]] = {}
    max_rel_err = 0.0
    for i, name in enumerate(PHI_NAMES):
        h = eps * max(1.0, abs(phi_base_np[i]))
        p_plus = phi_base_np.copy()
        p_minus = phi_base_np.copy()
        p_plus[i] += h
        p_minus[i] -= h
        lp = _cpu_fp64_rollout_loss(
            m,
            env._box_body_id,
            env._floor_geom_id,
            env._tip_geom_id,
            env._box_geom_id,
            env._act_z,
            p_plus,
            st0_np,
            ctrl_seq_np,
            state_seed_np,
            fn_seed_np,
        )
        lm = _cpu_fp64_rollout_loss(
            m,
            env._box_body_id,
            env._floor_geom_id,
            env._tip_geom_id,
            env._box_geom_id,
            env._act_z,
            p_minus,
            st0_np,
            ctrl_seq_np,
            state_seed_np,
            fn_seed_np,
        )
        g_fd[i] = (lp - lm) / (2.0 * h)
        rel = abs(g_ana[i] - g_fd[i]) / max(1e-6, abs(g_fd[i]))
        max_rel_err = max(max_rel_err, float(rel))
        per_param[name] = {
            "analytic": float(g_ana[i]),
            "fd_fp64": float(g_fd[i]),
            "rel_err": float(rel),
        }

    # Also verify kp_z-only (SysID parameterization) at hidden-truth neighborhood
    theta_base_np = np.array([1.35, 0.11, 0.78, 175.0], dtype=np.float64)
    theta_t = torch.tensor(
        theta_base_np, dtype=torch.float32, device=device, requires_grad=True
    )
    params_sys = env.build_sysid_params(theta_t)
    st = st0_t
    loss_sys = torch.zeros((), dtype=torch.float32, device=device)
    for t in range(H_fd):
        st, con_out = adj.step(st, ctrl_t[t], params=params_sys)
        fn_tip = ForceSlideBoxEnv._extract_tip_normal_force(con_out)
        loss_sys = loss_sys + (st[0] * s_seed_t[t]).sum() + fn_tip[0] * fn_seed_t[t]
    loss_sys.backward()
    g_kpz_ana = float(theta_t.grad[3].item())
    h_kpz = eps * max(1.0, abs(theta_base_np[3]))
    tp = theta_base_np.copy()
    tm = theta_base_np.copy()
    tp[3] += h_kpz
    tm[3] -= h_kpz
    g_kpz_fd = (
        _cpu_fp64_rollout_loss(
            m,
            env._box_body_id,
            env._floor_geom_id,
            env._tip_geom_id,
            env._box_geom_id,
            env._act_z,
            tp,
            st0_np,
            ctrl_seq_np,
            state_seed_np,
            fn_seed_np,
            kp_z_only=True,
        )
        - _cpu_fp64_rollout_loss(
            m,
            env._box_body_id,
            env._floor_geom_id,
            env._tip_geom_id,
            env._box_geom_id,
            env._act_z,
            tm,
            st0_np,
            ctrl_seq_np,
            state_seed_np,
            fn_seed_np,
            kp_z_only=True,
        )
    ) / (2.0 * h_kpz)
    kpz_rel = abs(g_kpz_ana - g_kpz_fd) / max(1e-6, abs(g_kpz_fd))
    per_param["actuator_kp_z"] = {
        "analytic": g_kpz_ana,
        "fd_fp64": float(g_kpz_fd),
        "rel_err": float(kpz_rel),
    }
    max_rel_err = max(max_rel_err, float(kpz_rel))

    vec_rel_err = float(
        np.linalg.norm(g_ana - g_fd) / max(1e-6, float(np.linalg.norm(g_fd)))
    )
    passed = bool(max_rel_err < tol and np.all(np.isfinite(g_ana)))

    env.close()
    del env
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "precision_mode": precision_mode,
        "horizon_substeps": H_fd,
        "tol": tol,
        "passed": passed,
        "max_rel_err": max_rel_err,
        "vec_rel_err": vec_rel_err,
        "per_param": per_param,
    }
    print(
        f"[FD-PARAM-CHECK] passed={passed} max_rel_err={max_rel_err:.3e} "
        f"vec_rel_err={vec_rel_err:.3e} (tol={tol:.1e})",
        flush=True,
    )
    for k, v in per_param.items():
        print(
            f"  {k:16s} | ana={v['analytic']:+12.6e} | fd={v['fd_fp64']:+12.6e} "
            f"| rel_err={v['rel_err']:.3e}",
            flush=True,
        )
    if not passed:
        raise AssertionError(
            f"Param FD verification failed: max_rel_err={max_rel_err:.3e} >= {tol:.1e}"
        )
    return res


# ---------------------------------------------------------------------------
# Part 1: Experiment 1 — Grad-AdvDR-SHAC vs Uniform-DR-SHAC vs Nominal-SHAC
# ---------------------------------------------------------------------------


def _sample_uniform_phi(
    batch_size: int,
    phi_min: torch.Tensor,
    phi_max: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    u = torch.rand(
        (batch_size, phi_min.shape[0]),
        dtype=torch.float32,
        device=phi_min.device,
        generator=generator,
    )
    return phi_min.unsqueeze(0) + u * (phi_max - phi_min).unsqueeze(0)


def _train_single_policy(
    mode: str,
    *,
    num_envs: int,
    eval_envs: int,
    horizon: int,
    num_updates: int,
    actor_lr: float,
    critic_lr: float,
    adv_interval: int,
    adv_alpha: float,
    adv_warmup_updates: int,
    adv_frac: float,
    adv_reseed_every_adv: int,
    adv_reseed_frac: float,
    precision_mode: str,
    device: torch.device,
    seed: int,
) -> tuple[torch.nn.Module, Any, dict[str, Any]]:
    """Train one policy (nominal | uniform_dr | grad_advdr) using SHAC + cosine LR."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = ParameterizedForceSlideBoxEnv(
        num_envs=num_envs, precision_mode=precision_mode, device=device, seed=seed
    )
    phi_min = torch.tensor(PHI_MIN, dtype=torch.float32, device=device)
    phi_max = torch.tensor(PHI_MAX, dtype=torch.float32, device=device)
    phi_span = phi_max - phi_min
    phi_nom = torch.tensor(PHI_NOMINAL, dtype=torch.float32, device=device)

    policy = build_actor_critic(
        env.obs_dim,
        env.action_dim,
        device,
        hidden=(256, 128),
        initial_std=0.3,
        actor_obs_norm=False,
        critic_obs_norm=False,
    )
    algo = APGActorCritic(
        APGActorCriticCfg(
            device=str(device),
            optimizer=OptimizerCfg(name="adam", learning_rate=actor_lr),
            critic_optimizer=OptimizerCfg(name="adam", learning_rate=critic_lr),
            gamma=0.99,
            gae_lambda=0.95,
            max_grad_norm=1.0,
            critic_max_grad_norm=1.0,
            critic_epochs=8,
            critic_minibatches=4,
            ent_coef=0.0,
            normalize_return=True,
            update_critic_normalization=False,
            skip_nonfinite_updates=True,
        ),
        policy,
    )
    strategy = TruncatedBPTTStrategy()
    trainer_cfg = DifferentiableTrainerCfg(
        segment_length=horizon,
        update_horizon=horizon,
        rollout_mode="truncated_bptt",
        deterministic_actions=False,
        clip_actions_to_space=True,
        action_adjoint_max_norm=10.0,
        normalize_observations=True,
        use_wandb=False,
    )
    trainer = DifferentiableTrainer(
        cfg=trainer_cfg,
        env=env,
        policy=policy,
        algorithm=algo,
        bptt_strategy=strategy,
    )

    actor_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        algo.optimizer, T_max=num_updates, eta_min=actor_lr * 0.08
    )
    critic_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        algo.critic_optimizer, T_max=num_updates, eta_min=critic_lr * 0.10
    )

    # Warmup backward kernels (both action and param VJP) before wall-clock timer
    env.reset(seed=seed)
    phi_w = phi_nom.unsqueeze(0).expand(num_envs, 4).clone().requires_grad_(True)
    env.set_phi(phi_w)
    a_w = torch.zeros(
        (num_envs, env.action_dim),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    _, r_w, _, _, _ = env.step(a_w)
    r_w.mean().backward()
    env.set_phi(None)
    env.detach_state()
    trainer.collector.reset(seed=seed)

    dr_gen = torch.Generator(device=device).manual_seed(seed + 12345)
    phi_batch = _sample_uniform_phi(num_envs, phi_min, phi_max, dr_gen)
    n_adv = max(1, int(round(num_envs * adv_frac)))
    adv_steps_taken = 0
    phi_history: list[dict[str, Any]] = []
    skipped_updates = 0

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for upd in range(num_updates):
        phi_leaf: torch.Tensor | None = None
        if mode == "nominal":
            env.set_phi(None)
        elif mode == "uniform_dr":
            phi_batch = _sample_uniform_phi(num_envs, phi_min, phi_max, dr_gen)
            env.set_phi(phi_batch)
        elif mode == "grad_advdr":
            if upd < adv_warmup_updates:
                # Brief Uniform-DR warmup so the policy first learns active box-dragging
                # before the differentiable adversary hunts worst-case slip boundaries.
                phi_batch = _sample_uniform_phi(num_envs, phi_min, phi_max, dr_gen)
                env.set_phi(phi_batch)
            else:
                # Refresh non-adversarial anchor worlds uniformly across Phi while keeping
                # the adversarial cohort (indices 0..n_adv-1) on the minimax frontier.
                if n_adv < num_envs:
                    phi_batch[n_adv:] = _sample_uniform_phi(
                        num_envs - n_adv, phi_min, phi_max, dr_gen
                    )
                if (upd - adv_warmup_updates) % adv_interval == 0:
                    phi_leaf = phi_batch.detach().clone().requires_grad_(True)
                    env.set_phi(phi_leaf)
                else:
                    env.set_phi(phi_batch.detach())
        else:
            raise ValueError(f"Unknown training mode: {mode!r}")

        _, train_m = trainer.bptt_strategy.run_update(trainer)
        actor_sched.step()
        critic_sched.step()
        if float(train_m.get("skipped_update", 0.0)) > 0.0:
            skipped_updates += 1

        if mode == "grad_advdr" and phi_leaf is not None:
            grad_phi = phi_leaf.grad
            if (
                grad_phi is not None
                and float(train_m.get("skipped_update", 0.0)) == 0.0
            ):
                with torch.no_grad():
                    g_adv = grad_phi[:n_adv]
                    valid = torch.isfinite(g_adv) & (g_adv.abs() > 1e-8)
                    step_dir = torch.where(
                        valid, torch.sign(g_adv), torch.zeros_like(g_adv)
                    )
                    phi_batch[:n_adv] = (
                        phi_batch[:n_adv] + adv_alpha * phi_span.unsqueeze(0) * step_dir
                    ).clamp(phi_min.unsqueeze(0), phi_max.unsqueeze(0))
                    adv_steps_taken += 1

                    # Periodic random re-seeding of 25% of adversarial worlds to avoid collapse.
                    if adv_reseed_every_adv > 0 and (
                        adv_steps_taken % adv_reseed_every_adv == 0
                    ):
                        n_reseed = max(1, int(round(n_adv * adv_reseed_frac)))
                        perm = torch.randperm(n_adv, device=device, generator=dr_gen)
                        idx_r = perm[:n_reseed]
                        phi_batch[idx_r] = _sample_uniform_phi(
                            n_reseed, phi_min, phi_max, dr_gen
                        )
            # Release autograd graph immediately after updating phi_batch
            env.set_phi(phi_batch.detach())

        if mode == "grad_advdr" and (
            upd == 0 or (upd + 1) % 40 == 0 or (upd + 1) == num_updates
        ):
            adv_slice = phi_batch[:n_adv]
            mean_p = adv_slice.mean(dim=0).detach().cpu().tolist()
            q75_p = torch.quantile(adv_slice, 0.75, dim=0).detach().cpu().tolist()
            q25_p = torch.quantile(adv_slice, 0.25, dim=0).detach().cpu().tolist()
            phi_history.append(
                {
                    "update": upd + 1,
                    "adv_mean": {k: round(v, 4) for k, v in zip(PHI_NAMES, mean_p)},
                    "adv_q25": {k: round(v, 4) for k, v in zip(PHI_NAMES, q25_p)},
                    "adv_q75": {k: round(v, 4) for k, v in zip(PHI_NAMES, q75_p)},
                }
            )

        if (upd + 1) % 40 == 0:
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            extra = (
                f" | adv_phi_mean={phi_history[-1]['adv_mean']}"
                if (mode == "grad_advdr" and phi_history)
                else ""
            )
            print(
                f"  [EXP1][{mode:11s}] upd={upd+1:3d}/{num_updates} "
                f"t={elapsed:5.1f}s skipped={skipped_updates}{extra}",
                flush=True,
            )

    torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0
    obs_norm = trainer.observation_normalizer

    # Clean up training env before returning trained policy + normalizer
    env.close()
    del env, trainer, algo, strategy
    gc.collect()
    torch.cuda.empty_cache()

    train_info = {
        "mode": mode,
        "num_updates": num_updates,
        "env_steps": num_updates * num_envs * horizon,
        "wall_sec": round(wall_sec, 3),
        "skipped_updates": skipped_updates,
        "adv_steps_taken": adv_steps_taken,
        "final_phi_stats": phi_history[-1] if phi_history else None,
        "phi_history": phi_history,
    }
    print(
        f"[EXP1][{mode:11s}] updates={num_updates} steps={train_info['env_steps']} "
        f"wall={wall_sec:.2f}s skipped={skipped_updates} adv_steps={adv_steps_taken}",
        flush=True,
    )
    if phi_history:
        print(
            f"  Grad-AdvDR final adv_phi_mean={phi_history[-1]['adv_mean']}", flush=True
        )
    return policy, obs_norm, train_info


def run_experiment_1_advdr(
    *,
    num_envs: int = 64,
    eval_envs: int = 64,
    horizon: int = 16,
    num_updates: int = 200,
    actor_lr: float = 1.5e-3,
    critic_lr: float = 3.0e-3,
    adv_interval: int = 2,
    adv_alpha: float = 0.10,
    adv_warmup_updates: int = 40,
    adv_frac: float = 0.50,
    adv_reseed_every_adv: int = 4,
    adv_reseed_frac: float = 0.25,
    precision_mode: str = "fp32_refined",
    device: str = "cuda:0",
    seed: int = 0,
) -> dict[str, Any]:
    """Run Experiment 1: Nominal-SHAC vs Uniform-DR-SHAC vs Grad-AdvDR-SHAC."""
    dev = torch.device(device)
    modes = [
        ("nominal", "Nominal-SHAC"),
        ("uniform_dr", "Uniform-DR-SHAC"),
        ("grad_advdr", "Grad-AdvDR-SHAC"),
    ]

    trained: dict[str, tuple[torch.nn.Module, Any, dict[str, Any]]] = {}
    for mode_key, _ in modes:
        trained[mode_key] = _train_single_policy(
            mode_key,
            num_envs=num_envs,
            eval_envs=eval_envs,
            horizon=horizon,
            num_updates=num_updates,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            adv_interval=adv_interval,
            adv_alpha=adv_alpha,
            adv_warmup_updates=adv_warmup_updates,
            adv_frac=adv_frac,
            adv_reseed_every_adv=adv_reseed_every_adv,
            adv_reseed_frac=adv_reseed_frac,
            precision_mode=precision_mode,
            device=dev,
            seed=seed,
        )

    # Shared deterministic evaluation across all 5 physical regimes
    eval_env = ParameterizedForceSlideBoxEnv(
        num_envs=eval_envs, precision_mode="fp32", device=dev, seed=seed + 1000
    )
    results_by_policy: dict[str, Any] = {}
    for mode_key, label in modes:
        policy, obs_norm, train_info = trained[mode_key]
        regime_metrics: dict[str, dict[str, float]] = {}
        for reg in EVAL_REGIMES:
            phi_eval = torch.tensor(reg["phi"], dtype=torch.float32, device=dev)
            eval_env.set_phi(phi_eval)
            ev = evaluate_policy(
                eval_env,
                policy,
                obs_normalizer=obs_norm,
                seed=9999,
            )
            regime_metrics[reg["key"]] = {
                "return": round(ev["eval_return"], 3),
                "return_std": round(ev["eval_return_std"], 3),
                "success_rate": round(ev["eval_success"], 4),
                "box_dist": round(ev["eval_box_dist"], 5),
                "force_err": round(ev["eval_force_err"], 5),
                "fn_tip": round(ev["eval_fn_tip"], 4),
            }
        rets = [m["return"] for m in regime_metrics.values()]
        succs = [m["success_rate"] for m in regime_metrics.values()]
        results_by_policy[mode_key] = {
            "label": label,
            "train": train_info,
            "regimes": regime_metrics,
            "summary": {
                "mean_return": round(float(np.mean(rets)), 3),
                "worst_return": round(float(np.min(rets)), 3),
                "mean_success_rate": round(float(np.mean(succs)), 4),
                "worst_success_rate": round(float(np.min(succs)), 4),
            },
        }

    eval_env.close()
    del eval_env, trained
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== EXP 1: 3 Policies x 5 Physical Regimes ===", flush=True)
    header = (
        f"{'Regime':34s} | {'Nominal (Ret/Succ/Dist/FErr)':28s} | "
        f"{'Uniform-DR (Ret/Succ/Dist/FErr)':31s} | {'Grad-AdvDR (Ret/Succ/Dist/FErr)':31s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for reg in EVAL_REGIMES:
        rk = reg["key"]
        cells = []
        for mk in ("nominal", "uniform_dr", "grad_advdr"):
            rm = results_by_policy[mk]["regimes"][rk]
            cells.append(
                f"{rm['return']:6.1f} / {rm['success_rate']*100:5.1f}% / "
                f"{rm['box_dist']:.3f} / {rm['force_err']:.2f}"
            )
        print(
            f"{reg['label']:34s} | {cells[0]:28s} | {cells[1]:31s} | {cells[2]:31s}",
            flush=True,
        )

    return {
        "config": {
            "num_envs": num_envs,
            "eval_envs": eval_envs,
            "horizon": horizon,
            "num_updates": num_updates,
            "actor_lr": actor_lr,
            "critic_lr": critic_lr,
            "adv_interval": adv_interval,
            "adv_alpha": adv_alpha,
            "adv_warmup_updates": adv_warmup_updates,
            "adv_frac": adv_frac,
            "adv_reseed_every_adv": adv_reseed_every_adv,
            "adv_reseed_frac": adv_reseed_frac,
            "precision_mode": precision_mode,
            "seed": seed,
            "phi_names": list(PHI_NAMES),
            "phi_nominal": list(PHI_NOMINAL),
            "phi_min": list(PHI_MIN),
            "phi_max": list(PHI_MAX),
        },
        "eval_regimes": EVAL_REGIMES,
        "policies": results_by_policy,
    }


# ---------------------------------------------------------------------------
# Part 2: Experiment 2 — Sub-Second CUDA-Graph Online System ID vs Black-Box CEM
# ---------------------------------------------------------------------------


def _build_sysid_probes(
    env: ParameterizedForceSlideBoxEnv,
    theta_true: torch.Tensor,
    H: int,
    B: int,
    device: torch.device,
    seed: int = 2026,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate B=16 settled, non-chattering physical probe trajectories of length H=16.

    First settles the pusher tip calmly onto the top face of the box (25 substeps of pure
    vertical contact so initial penetration rebound decays to zero), then applies smooth
    cosine-ramped excitation across two complementary probe groups so all 4 hidden
    parameters (``box_mass``, ``floor_friction``, ``tip_friction``, ``actuator_kp_z``)
    are simultaneously and smoothly identifiable:
    - Probes 0..7: High normal force (~12-16 N) + smooth horizontal box drag -> crisp
      ``box_mass``, ``floor_friction``, and ``actuator_kp_z`` identifiability.
    - Probes 8..15: Moderate firm normal force (~9-10 N) + larger smooth horizontal sweep
      -> cleanly engages tip-box Coulomb sliding for crisp ``tip_friction`` sensitivity.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    st_init = env._sample_initial_state(B, generator=gen)
    st_init[:, env._qz] = 0.1585

    angles = torch.linspace(0.0, 2.0 * math.pi, B + 1, device=device)[:-1]
    half = B // 2
    u_settle = torch.zeros((B, env.nu), dtype=torch.float32, device=device)
    u_settle[:, env._act_x] = st_init[:, env._qx]
    u_settle[:, env._act_y] = st_init[:, env._qy]
    u_settle[:half, env._act_z] = 0.125
    u_settle[half:, env._act_z] = 0.132

    true_params = env.build_sysid_params(theta_true)
    with torch.no_grad():
        s = st_init
        for _ in range(25):
            s, _ = env.adjoint.step(s, u_settle, params=true_params)
        st0 = s.clone()

    t_grid = torch.linspace(0.0, 1.0, H, device=device).unsqueeze(1)  # (H, 1)
    ramp = 0.5 * (1.0 - torch.cos(math.pi * t_grid))  # smooth C1 0 -> 1 ramp
    cx0 = st0[:, env._qx].unsqueeze(0)  # (1, B)
    cy0 = st0[:, env._qy].unsqueeze(0)  # (1, B)

    u_x = torch.zeros((H, B), dtype=torch.float32, device=device)
    u_y = torch.zeros((H, B), dtype=torch.float32, device=device)
    u_z = torch.zeros((H, B), dtype=torch.float32, device=device)

    u_x[:, :half] = cx0[:, :half] + 0.042 * ramp * torch.cos(angles[:half]).unsqueeze(0)
    u_y[:, :half] = cy0[:, :half] + 0.042 * ramp * torch.sin(angles[:half]).unsqueeze(0)
    u_z[:, :half] = 0.125 - 0.018 * ramp

    u_x[:, half:] = cx0[:, half:] + 0.064 * ramp * torch.cos(angles[half:]).unsqueeze(0)
    u_y[:, half:] = cy0[:, half:] + 0.064 * ramp * torch.sin(angles[half:]).unsqueeze(0)
    u_z[:, half:] = 0.132 - 0.004 * ramp

    ctrl_cols: list[torch.Tensor] = [
        torch.zeros((H, B), dtype=torch.float32, device=device) for _ in range(env.nu)
    ]
    ctrl_cols[env._act_x] = u_x.clamp(-0.20, 0.50)
    ctrl_cols[env._act_y] = u_y.clamp(-0.35, 0.35)
    ctrl_cols[env._act_z] = u_z.clamp(0.08, 0.26)
    ctrl_seq = torch.stack(ctrl_cols, dim=-1).contiguous()
    return st0.contiguous(), ctrl_seq


def _param_pct_errors(est: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    errs = np.abs(est - truth) / np.maximum(np.abs(truth), 1e-8) * 100.0
    out = {k: round(float(errs[i]), 4) for i, k in enumerate(SYSID_NAMES)}
    out["mean_pct_err"] = round(float(np.mean(errs)), 4)
    out["max_pct_err"] = round(float(np.max(errs)), 4)
    return out


def run_experiment_2_online_sysid(
    *,
    B: int = 16,
    H: int = 16,
    grad_iters: int = 80,
    grad_checkpoint_iter: int = 50,
    grad_lr: float = 0.16,
    cem_pop: int = 64,
    cem_iters: int = 20,
    cem_elites: int = 12,
    precision_mode: str = "fp32",
    device: str = "cuda:0",
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Experiment 2: Sub-second CUDA-Graph Analytic SysID vs GPU-Batched CEM."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = ParameterizedForceSlideBoxEnv(
        num_envs=B, precision_mode=precision_mode, device=dev, seed=seed
    )
    adj = env.adjoint

    theta_min = torch.tensor(SYSID_MIN, dtype=torch.float32, device=dev)
    theta_max = torch.tensor(SYSID_MAX, dtype=torch.float32, device=dev)
    theta_span = theta_max - theta_min
    theta_nom = torch.tensor(SYSID_NOMINAL, dtype=torch.float32, device=dev)
    theta_true = torch.tensor(SYSID_TRUE, dtype=torch.float32, device=dev)
    truth_np = np.array(SYSID_TRUE, dtype=np.float64)

    st0, ctrl_seq = _build_sysid_probes(
        env, theta_true=theta_true, H=H, B=B, device=dev, seed=seed
    )

    # 1. Generate ground-truth 16-step trajectory & contact forces under hidden parameters
    true_params = env.build_sysid_params(theta_true)
    with torch.no_grad():
        st = st0
        gt_states: list[torch.Tensor] = []
        gt_fn_tips: list[torch.Tensor] = []
        for t in range(H):
            st, con_out = adj.step(st, ctrl_seq[t], params=true_params)
            gt_states.append(st.clone())
            gt_fn_tips.append(
                ForceSlideBoxEnv._extract_tip_normal_force(con_out).clone()
            )
    gt_fn_mean = torch.stack(gt_fn_tips, dim=0).mean(dim=0)

    # Observable smooth sensor channels: joint + box poses `[:nq]`, contiguous linear
    # velocities `[nq : nq+5]` (tip vx/vy/vz + box planar vx/vy, excluding sub-milliradian
    # 4-corner flat-box micro-rocking chatter vz/wx/wy), and window-averaged wrist normal
    # force. Both Exact-Grad and CEM optimize this exact same objective function!
    nq = env.nq
    assert (
        env._dx == 0 and env._dy == 1 and env._dz == 2 and env._dbox == 3
    ), "Expected contiguous [tip_v(3), box_vxy(2)] velocity layout"
    gt_q = [g[:, :nq].contiguous() for g in gt_states]
    gt_v5 = [g[:, nq : nq + 5].contiguous() for g in gt_states]
    w_q = 10000.0
    w_v = 200.0
    w_fn = 0.04

    @torch.no_grad()
    def _eval_single_theta(
        theta_vec: torch.Tensor,
    ) -> tuple[float, float, float, float]:
        p = env.build_sysid_params(theta_vec)
        s = st0
        t_mse = torch.zeros((), dtype=torch.float32, device=dev)
        o_mse = torch.zeros((), dtype=torch.float32, device=dev)
        fn_s = torch.zeros(B, dtype=torch.float32, device=dev)
        obj_v = torch.zeros((), dtype=torch.float32, device=dev)
        for t in range(H):
            s, c = adj.step(s, ctrl_seq[t], params=p)
            fn = ForceSlideBoxEnv._extract_tip_normal_force(c)
            dq = s[:, :nq] - gt_q[t]
            dv = s[:, nq : nq + 5] - gt_v5[t]
            t_mse = t_mse + ((s - gt_states[t]) ** 2).mean()
            o_mse = o_mse + 0.5 * ((dq * dq).mean() + (dv * dv).mean())
            fn_s = fn_s + fn
            obj_v = obj_v + (w_q * (dq * dq).mean() + w_v * (dv * dv).mean())
        f_mse = ((fn_s * (1.0 / H) - gt_fn_mean) ** 2).mean()
        return (
            float((obj_v * (1.0 / H) + w_fn * f_mse).item()),
            float((t_mse * (1.0 / H)).item()),
            float((o_mse * (1.0 / H)).item()),
            float(f_mse.item()),
        )

    nom_obj_val, nom_traj_mse_val, nom_obs_traj_mse_val, nom_fn_mse_val = (
        _eval_single_theta(theta_nom)
    )

    # ------------------------------------------------------------------
    # Method A: Exact Analytic Gradient Online SysID (Single CUDA Graph)
    # ------------------------------------------------------------------
    init_frac = ((theta_nom - theta_min) / theta_span).clamp(1e-4, 1.0 - 1e-4)
    z_param = (
        torch.log(init_frac / (1.0 - init_frac)).clone().detach().requires_grad_(True)
    )
    opt = torch.optim.Adam([z_param], lr=grad_lr, betas=(0.85, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=grad_iters, eta_min=0.012
    )

    def _sysid_graph_loss() -> torch.Tensor:
        cur_theta = theta_min + theta_span * torch.sigmoid(z_param)
        cur_params = env.build_sysid_params(cur_theta)
        st_cur = st0
        obj = torch.zeros((), dtype=torch.float32, device=dev)
        fn_sum = torch.zeros(B, dtype=torch.float32, device=dev)
        for t in range(H):
            st_cur, con_out = adj.step(st_cur, ctrl_seq[t], params=cur_params)
            dq = st_cur[:, :nq] - gt_q[t]
            dv = st_cur[:, nq : nq + 5] - gt_v5[t]
            fn_sum = fn_sum + 0.5 * (con_out[..., 16] - con_out[..., 15]).sum(dim=-1)
            obj = obj + (w_q * (dq * dq).mean() + w_v * (dv * dv).mean())
        df = fn_sum * (1.0 / H) - gt_fn_mean
        return obj * (1.0 / H) + w_fn * (df * df).mean()

    # Warmup & capture single CUDA Graph on adj.capture_stream
    gc.collect()
    with torch.cuda.stream(adj.capture_stream):
        for _ in range(2):
            opt.zero_grad(set_to_none=False)
            lw = _sysid_graph_loss()
            lw.backward()
        opt.zero_grad(set_to_none=False)
    torch.cuda.synchronize()

    t_cap0 = time.perf_counter()
    graph = torch.cuda.CUDAGraph()
    gc.collect()
    gc.disable()
    try:
        with torch.cuda.stream(adj.capture_stream):
            with torch.cuda.graph(graph, stream=adj.capture_stream):
                opt.zero_grad(set_to_none=False)
                obj_g = _sysid_graph_loss()
                obj_g.backward()
    finally:
        gc.enable()
    torch.cuda.synchronize()
    capture_ms = (time.perf_counter() - t_cap0) * 1000.0

    # Timed online System ID optimization: record sub-500ms checkpoint AND full 80 iters
    ckpt_theta: torch.Tensor | None = None
    ckpt_ms: float = 0.0
    t_opt0 = time.perf_counter()
    with torch.cuda.stream(adj.capture_stream):
        for it in range(grad_iters):
            graph.replay()
            opt.step()
            sched.step()
            if (it + 1) == grad_checkpoint_iter:
                torch.cuda.synchronize()
                ckpt_ms = (time.perf_counter() - t_opt0) * 1000.0
                ckpt_theta = (
                    (theta_min + theta_span * torch.sigmoid(z_param)).detach().clone()
                )
    torch.cuda.synchronize()
    grad_wall_ms = (time.perf_counter() - t_opt0) * 1000.0

    ckpt_snap: dict[str, Any] | None = None
    if ckpt_theta is not None:
        ck_obj, ck_traj, ck_obs, ck_force = _eval_single_theta(ckpt_theta)
        est_ck = ckpt_theta.cpu().numpy().astype(np.float64)
        ckpt_snap = {
            "iters": grad_checkpoint_iter,
            "wall_ms": round(ckpt_ms, 2),
            "obj": ck_obj,
            "traj_mse": ck_traj,
            "obs_traj_mse": ck_obs,
            "force_mse": ck_force,
            "obj_reduction_x": round(nom_obj_val / max(ck_obj, 1e-12), 1),
            "est_params": {
                k: round(float(est_ck[i]), 5) for i, k in enumerate(SYSID_NAMES)
            },
            "pct_errors": _param_pct_errors(est_ck, truth_np),
        }

    # Evaluate final recovered parameters post-final-step
    est_theta_grad = (theta_min + theta_span * torch.sigmoid(z_param)).detach()
    est_grad_np = est_theta_grad.cpu().numpy().astype(np.float64)
    grad_final_obj, grad_final_traj_mse, grad_final_obs_mse, grad_final_force_mse = (
        _eval_single_theta(est_theta_grad)
    )
    grad_pct_errs = _param_pct_errors(est_grad_np, truth_np)

    # Free graph & B=16 env before allocating B*cem_pop=1024 CEM evaluator
    del graph, opt, sched, z_param
    env.close()
    del env
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Method B: GPU-Batched Black-Box CEM (N_pop=64 candidates x B=16 probes = 1024 worlds)
    # ------------------------------------------------------------------
    total_worlds = cem_pop * B
    cem_env = ParameterizedForceSlideBoxEnv(
        num_envs=total_worlds, precision_mode="fp32", device=dev, seed=seed + 1
    )
    cem_adj = cem_env.adjoint

    st0_cem = (
        st0.unsqueeze(0).expand(cem_pop, B, -1).reshape(total_worlds, -1).contiguous()
    )
    ctrl_cem = (
        ctrl_seq.unsqueeze(1)
        .expand(H, cem_pop, B, -1)
        .reshape(H, total_worlds, -1)
        .contiguous()
    )
    gt_states_cem = [
        g.unsqueeze(0).expand(cem_pop, B, -1).reshape(total_worlds, -1).contiguous()
        for g in gt_states
    ]
    gt_q_cem = [g[:, :nq].contiguous() for g in gt_states_cem]
    gt_v5_cem = [g[:, nq : nq + 5].contiguous() for g in gt_states_cem]
    gt_fn_mean_cem = (
        gt_fn_mean.unsqueeze(0).expand(cem_pop, B).reshape(total_worlds).contiguous()
    )

    @torch.no_grad()
    def _eval_cem_population(
        cand_theta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate all N_pop candidates on all B probes in one GPU batched rollout."""
        theta_worlds = (
            cand_theta.unsqueeze(1).expand(cem_pop, B, 4).reshape(total_worlds, 4)
        )
        params_w = cem_env.build_sysid_params(theta_worlds)
        st_cur = st0_cem
        obj_w = torch.zeros(total_worlds, dtype=torch.float32, device=dev)
        traj_w = torch.zeros(total_worlds, dtype=torch.float32, device=dev)
        obs_w = torch.zeros(total_worlds, dtype=torch.float32, device=dev)
        fn_sum_w = torch.zeros(total_worlds, dtype=torch.float32, device=dev)
        for t in range(H):
            st_cur, con_out = cem_adj.step(st_cur, ctrl_cem[t], params=params_w)
            fn = ForceSlideBoxEnv._extract_tip_normal_force(con_out)
            dq = st_cur[:, :nq] - gt_q_cem[t]
            dv = st_cur[:, nq : nq + 5] - gt_v5_cem[t]
            traj_w = traj_w + ((st_cur - gt_states_cem[t]) ** 2).mean(dim=-1)
            obs_w = obs_w + 0.5 * ((dq * dq).mean(dim=-1) + (dv * dv).mean(dim=-1))
            fn_sum_w = fn_sum_w + fn
            obj_w = obj_w + (
                w_q * (dq * dq).mean(dim=-1) + w_v * (dv * dv).mean(dim=-1)
            )
        fn_mse_w = (fn_sum_w * (1.0 / H) - gt_fn_mean_cem) ** 2
        obj_pop = (obj_w * (1.0 / H) + w_fn * fn_mse_w).reshape(cem_pop, B).mean(dim=-1)
        traj_pop = (traj_w * (1.0 / H)).reshape(cem_pop, B).mean(dim=-1)
        obs_pop = (obs_w * (1.0 / H)).reshape(cem_pop, B).mean(dim=-1)
        force_pop = fn_mse_w.reshape(cem_pop, B).mean(dim=-1)
        return obj_pop, traj_pop, obs_pop, force_pop

    # Warmup CEM GPU kernels before timing
    warm_cands = theta_nom.unsqueeze(0).expand(cem_pop, 4).clone()
    _ = _eval_cem_population(warm_cands)
    torch.cuda.synchronize()

    cem_gen = torch.Generator(device=dev).manual_seed(seed + 77)
    cem_mean = ((theta_nom - theta_min) / theta_span).clone()
    cem_std = torch.full((4,), 0.30, dtype=torch.float32, device=dev)

    best_obj = float("inf")
    best_traj_mse = float("inf")
    best_obs_mse = float("inf")
    best_force_mse = float("inf")
    best_theta_np = np.array(SYSID_NOMINAL, dtype=np.float64)

    matched_budget_snapshot: dict[str, Any] | None = None
    matched_50_snapshot: dict[str, Any] | None = None
    cem_trace: list[dict[str, Any]] = []

    t_cem0 = time.perf_counter()
    for it in range(cem_iters):
        eps_n = torch.randn(
            (cem_pop, 4), dtype=torch.float32, device=dev, generator=cem_gen
        )
        u_cands = (cem_mean.unsqueeze(0) + cem_std.unsqueeze(0) * eps_n).clamp(0.0, 1.0)
        u_cands[0] = cem_mean  # Elitist inclusion of current distribution mean
        theta_cands = theta_min.unsqueeze(0) + u_cands * theta_span.unsqueeze(0)

        obj_pop, traj_pop, obs_pop, force_pop = _eval_cem_population(theta_cands)
        order = torch.argsort(obj_pop)
        top_idx = order[:cem_elites]
        best_i = int(order[0].item())
        cur_best_obj = float(obj_pop[best_i].item())
        if cur_best_obj < best_obj:
            best_obj = cur_best_obj
            best_traj_mse = float(traj_pop[best_i].item())
            best_obs_mse = float(obs_pop[best_i].item())
            best_force_mse = float(force_pop[best_i].item())
            best_theta_np = (
                theta_cands[best_i].detach().cpu().numpy().astype(np.float64)
            )

        elites_u = u_cands[top_idx]
        cem_mean = 0.7 * elites_u.mean(dim=0) + 0.3 * cem_mean
        cem_std = (0.7 * elites_u.std(dim=0, unbiased=False) + 0.3 * cem_std).clamp(
            0.005, 0.5
        )

        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t_cem0) * 1000.0
        snap = {
            "iter": it + 1,
            "rollouts": (it + 1) * cem_pop,
            "wall_ms": round(elapsed_ms, 2),
            "best_obj": best_obj,
            "best_traj_mse": best_traj_mse,
            "best_obs_traj_mse": best_obs_mse,
            "best_force_mse": best_force_mse,
            "est_params": {
                k: round(float(best_theta_np[i]), 5) for i, k in enumerate(SYSID_NAMES)
            },
            "pct_errors": _param_pct_errors(best_theta_np, truth_np),
        }
        cem_trace.append(snap)
        if (
            ckpt_snap is not None
            and matched_50_snapshot is None
            and elapsed_ms >= ckpt_snap["wall_ms"]
        ):
            matched_50_snapshot = snap
        if matched_budget_snapshot is None and elapsed_ms >= grad_wall_ms:
            matched_budget_snapshot = snap

    cem_total_ms = cem_trace[-1]["wall_ms"]
    if matched_budget_snapshot is None:
        matched_budget_snapshot = cem_trace[-1]
    if matched_50_snapshot is None:
        matched_50_snapshot = cem_trace[-1]

    cem_env.close()
    del cem_env
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "config": {
            "B_probes": B,
            "H_steps": H,
            "grad_iters": grad_iters,
            "grad_checkpoint_iter": grad_checkpoint_iter,
            "grad_lr": grad_lr,
            "cem_pop": cem_pop,
            "cem_iters": cem_iters,
            "cem_elites": cem_elites,
            "cem_total_rollouts": cem_pop * cem_iters,
            "precision_mode": precision_mode,
            "seed": seed,
            "param_names": list(SYSID_NAMES),
            "nominal": dict(zip(SYSID_NAMES, SYSID_NOMINAL)),
            "ground_truth": dict(zip(SYSID_NAMES, SYSID_TRUE)),
            "bounds_min": dict(zip(SYSID_NAMES, SYSID_MIN)),
            "bounds_max": dict(zip(SYSID_NAMES, SYSID_MAX)),
        },
        "nominal_baseline": {
            "obj_loss": nom_obj_val,
            "traj_mse": nom_traj_mse_val,
            "obs_traj_mse": nom_obs_traj_mse_val,
            "force_mse": nom_fn_mse_val,
            "pct_errors": _param_pct_errors(
                np.array(SYSID_NOMINAL, dtype=np.float64), truth_np
            ),
        },
        "exact_grad_cuda_graph_50": ckpt_snap,
        "exact_grad_cuda_graph": {
            "iters": grad_iters,
            "wall_ms": round(grad_wall_ms, 2),
            "capture_ms": round(capture_ms, 2),
            "ms_per_iter": round(grad_wall_ms / grad_iters, 3),
            "final_obj": grad_final_obj,
            "final_traj_mse": grad_final_traj_mse,
            "final_obs_traj_mse": grad_final_obs_mse,
            "final_force_mse": grad_final_force_mse,
            "obj_reduction_x": round(nom_obj_val / max(grad_final_obj, 1e-12), 1),
            "est_params": {
                k: round(float(est_grad_np[i]), 5) for i, k in enumerate(SYSID_NAMES)
            },
            "pct_errors": grad_pct_errs,
        },
        "blackbox_cem_matched_50": matched_50_snapshot,
        "blackbox_cem_matched_time": matched_budget_snapshot,
        "blackbox_cem_full": {
            "iters": cem_iters,
            "total_rollouts": cem_pop * cem_iters,
            "wall_ms": cem_total_ms,
            "final_obj": best_obj,
            "final_traj_mse": best_traj_mse,
            "final_obs_traj_mse": best_obs_mse,
            "final_force_mse": best_force_mse,
            "obj_reduction_x": round(nom_obj_val / max(best_obj, 1e-12), 1),
            "est_params": {
                k: round(float(best_theta_np[i]), 5) for i, k in enumerate(SYSID_NAMES)
            },
            "pct_errors": _param_pct_errors(best_theta_np, truth_np),
            "trace": cem_trace,
        },
    }

    print(
        "\n=== EXP 2: Sub-Second Online System ID (Exact Grad CUDA Graph vs Black-Box CEM) ===",
        flush=True,
    )
    print(
        f"Nominal Init        | obj={nom_obj_val:.3e} | obs_mse={nom_obs_traj_mse_val:.3e} | "
        f"force_mse={nom_fn_mse_val:.3e} | mean_err={res['nominal_baseline']['pct_errors']['mean_pct_err']:.2f}%",
        flush=True,
    )
    if ckpt_snap is not None:
        print(
            f"Exact-Grad ({grad_checkpoint_iter:2d} it)  | time={ckpt_snap['wall_ms']:6.1f} ms | "
            f"obj={ckpt_snap['obj']:.3e} | obs_mse={ckpt_snap['obs_traj_mse']:.3e} | "
            f"mean_err={ckpt_snap['pct_errors']['mean_pct_err']:.2f}% (max={ckpt_snap['pct_errors']['max_pct_err']:.2f}%)",
            flush=True,
        )
    print(
        f"Exact-Grad ({grad_iters:2d} it)  | time={grad_wall_ms:6.1f} ms (cap={capture_ms:.1f} ms) | "
        f"obj={grad_final_obj:.3e} | obs_mse={grad_final_obs_mse:.3e} | force_mse={grad_final_force_mse:.3e} | "
        f"mean_err={grad_pct_errs['mean_pct_err']:.2f}% (max={grad_pct_errs['max_pct_err']:.2f}%)",
        flush=True,
    )
    print(
        f"  Recovered: {res['exact_grad_cuda_graph']['est_params']} "
        f"(pct err: {grad_pct_errs})",
        flush=True,
    )
    print(
        f"CEM (Match ~50 it)  | time={matched_50_snapshot['wall_ms']:6.1f} ms "
        f"({matched_50_snapshot['iter']} iters / {matched_50_snapshot['rollouts']} rollouts) | "
        f"obj={matched_50_snapshot['best_obj']:.3e} | mean_err={matched_50_snapshot['pct_errors']['mean_pct_err']:.2f}%",
        flush=True,
    )
    print(
        f"CEM (Match 80 it)   | time={matched_budget_snapshot['wall_ms']:6.1f} ms "
        f"({matched_budget_snapshot['iter']} iters / {matched_budget_snapshot['rollouts']} rollouts) | "
        f"obj={matched_budget_snapshot['best_obj']:.3e} | mean_err={matched_budget_snapshot['pct_errors']['mean_pct_err']:.2f}%",
        flush=True,
    )
    print(
        f"CEM (Full 20 it)    | time={cem_total_ms:6.1f} ms ({cem_iters} iters / {cem_pop*cem_iters} rollouts) | "
        f"obj={best_obj:.3e} | obs_mse={best_obs_mse:.3e} | force_mse={best_force_mse:.3e} | "
        f"mean_err={res['blackbox_cem_full']['pct_errors']['mean_pct_err']:.2f}%",
        flush=True,
    )
    print(
        f"  Recovered: {res['blackbox_cem_full']['est_params']} "
        f"(pct err: {res['blackbox_cem_full']['pct_errors']})",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Task S5b: Grad-AdvDR-SHAC & Sub-Second CUDA-Graph Online System ID."
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--precision", type=str, default="fp32_refined")
    parser.add_argument("--sysid-precision", type=str, default="fp32")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--eval-envs", type=int, default=64)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--actor-lr", type=float, default=1.5e-3)
    parser.add_argument("--critic-lr", type=float, default=3.0e-3)
    parser.add_argument("--adv-interval", type=int, default=2)
    parser.add_argument("--adv-alpha", type=float, default=0.10)
    parser.add_argument("--adv-warmup", type=int, default=40)
    parser.add_argument("--adv-frac", type=float, default=0.50)
    parser.add_argument("--adv-reseed-every", type=int, default=4)
    parser.add_argument("--adv-reseed-frac", type=float, default=0.25)
    parser.add_argument("--sysid-iters", type=int, default=80)
    parser.add_argument("--sysid-lr", type=float, default=0.16)
    parser.add_argument("--cem-pop", type=int, default=64)
    parser.add_argument("--cem-iters", type=int, default=20)
    parser.add_argument("--skip-exp1", action="store_true")
    parser.add_argument("--skip-exp2", action="store_true")
    parser.add_argument(
        "--out-json",
        type=str,
        default="outputs/diff_mujoco_rl_bench_s5b/s5b_results.json",
    )
    args = parser.parse_args()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {}
    payload["fd_param_check"] = verify_param_gradients(
        precision_mode=args.precision,
        device=args.device,
        tol=2e-3,
    )
    if not args.skip_exp1:
        payload["exp1_grad_advdr"] = run_experiment_1_advdr(
            num_envs=args.num_envs,
            eval_envs=args.eval_envs,
            horizon=args.horizon,
            num_updates=args.updates,
            actor_lr=args.actor_lr,
            critic_lr=args.critic_lr,
            adv_interval=args.adv_interval,
            adv_alpha=args.adv_alpha,
            adv_warmup_updates=args.adv_warmup,
            adv_frac=args.adv_frac,
            adv_reseed_every_adv=args.adv_reseed_every,
            adv_reseed_frac=args.adv_reseed_frac,
            precision_mode=args.precision,
            device=args.device,
            seed=args.seed,
        )
    if not args.skip_exp2:
        payload["exp2_online_sysid"] = run_experiment_2_online_sysid(
            B=16,
            H=16,
            grad_iters=args.sysid_iters,
            grad_lr=args.sysid_lr,
            cem_pop=args.cem_pop,
            cem_iters=args.cem_iters,
            precision_mode=args.sysid_precision,
            device=args.device,
            seed=args.seed + 2026,
        )

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[S5b] Saved full results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
