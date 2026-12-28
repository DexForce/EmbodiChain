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
"""Check installed solver options and asset paths before benchmarking."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from ..config import load_suite_config
from ..envs.actuators import ActuatorNetLSTMActuator
from ..envs.robots import get_task_spec, resolve_asset_path
from ..envs.runtime import build_adjoint, runtime_versions


def check_setup() -> dict[str, Any]:
    """Check the constructor and assets without starting a simulation.

    Returns:
        Runtime versions and the files found for the suite.
    """
    for deterministic in (False, True):
        build_adjoint(deterministic=deterministic)
    spec = load_suite_config("spec_v1_1")
    assets = set()
    for group in spec["tasks"].values():
        for task in group:
            robot = get_task_spec(task)
            assets.add(robot.asset_relpath)
            cfg = robot.actuator_cfg or {}
            if "network_file" in cfg:
                assets.add(cfg["network_file"])
    missing = []
    for name in sorted(assets):
        file = Path(resolve_asset_path(name))
        if not file.is_file() or file.stat().st_size == 0:
            missing.append(name)
    if missing:
        raise FileNotFoundError(
            "Set EMBODICHAIN_DATA_DIR and DIFF_LOCO_ASSET_DIR. Missing files: "
            + ", ".join(missing)
        )
    return {"versions": runtime_versions(), "assets": sorted(assets)}


def test_lstm_truncated_bptt(device: torch.device) -> dict[str, Any]:
    """Verify detached hidden-state LSTM has identical forward and bounded 64-substep BPTT grads."""
    jnames = [f"j{i}" for i in range(12)]
    B = 64
    torch.manual_seed(0)
    q_des_seq = torch.randn((64, B, 12), device=device) * 0.3
    q_seq = torch.randn((64, B, 12), device=device) * 0.2
    qd_seq = torch.randn((64, B, 12), device=device) * 0.5

    results: dict[str, Any] = {}
    taus_out: dict[str, torch.Tensor] = {}
    for flag_name, detach_flag in [("full_bptt", False), ("detached_hidden", True)]:
        act = ActuatorNetLSTMActuator(
            joint_names=jnames,
            num_envs=B,
            device=device,
            network_file="IsaacLab/ActuatorNets/ANYbotics/anydrive_3_lstm_jit.pt",
            effort_limit=80.0,
            saturation_effort=120.0,
            velocity_limit=7.5,
            detach_hidden_grad=detach_flag,
        )
        act.reset_all(enable_dr=False)
        qd_param = q_des_seq.clone().requires_grad_(True)
        taus = []
        for t in range(64):
            taus.append(act.compute(qd_param[t], q_seq[t], qd_seq[t]))
        tau_stack = torch.stack(taus, dim=0)
        loss = (tau_stack**2).mean()
        loss.backward()
        g = qd_param.grad
        assert g is not None and torch.isfinite(g).all()
        taus_out[flag_name] = tau_stack.detach()
        results[flag_name] = {
            "grad_norm_total": round(float(g.norm().item()), 6),
            "grad_norm_t0": round(float(g[0].norm().item()), 6),
            "grad_norm_t63": round(float(g[-1].norm().item()), 6),
            "grad_max_abs": round(float(g.abs().max().item()), 6),
            "grad_norm_per_step": [
                round(float(g[t].norm().item()), 6) for t in range(g.shape[0])
            ],
        }

    fwd_max_diff = float(
        (taus_out["full_bptt"] - taus_out["detached_hidden"]).abs().max().item()
    )
    results["forward_max_abs_diff"] = fwd_max_diff
    assert fwd_max_diff == 0.0, f"Forward mismatch: {fwd_max_diff}"
    print("[UNIT][LSTM] OK:", json.dumps(results), flush=True)
    return results


def bench_det_and_hotpath(device: torch.device) -> list[dict[str, Any]]:
    """Measure physics, environment stepping and eager backward at B=4096."""
    from ..envs.env import IsaacVelocityDiffEnv

    rows: list[dict[str, Any]] = []
    cases = [
        ("go2_flat_implicit", 4096, False),
        ("go2_flat_implicit", 4096, True),
        ("go2_rough_implicit", 4096, False),
        ("h1_flat", 4096, False),
        ("h1_rough", 4096, False),
        ("g1_37dof_flat", 4096, False),
        ("g1_37dof_rough", 4096, False),
        ("cassie_flat", 4096, False),
    ]
    for task, B, det in cases:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t_init0 = time.perf_counter()
        env = IsaacVelocityDiffEnv(
            task,
            num_envs=B,
            precision_mode="fp32_refined",
            device=device,
            seed=11,
            enable_dr=True,
            enable_obs_noise=True,
            enable_push=True,
            enable_physics_dr=False,
            deterministic=det,
            reward_mode="diff_smooth",
            eval_mode=False,
        )
        obs, _ = env.reset(seed=11)
        t_init = time.perf_counter() - t_init0
        act = torch.zeros((B, env.action_dim), device=device)

        # 1. Pure physics forward
        st = env._phys_state.detach().clone()
        ctrl = env._action_to_ctrl(act)
        with torch.no_grad():
            for _ in range(16):
                st, _ = env.functional_dynamics.step_mujoco(st, ctrl, params=None)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(40):
                for _ in range(env.control_substeps):
                    st, _ = env.functional_dynamics.step_mujoco(st, ctrl, params=None)
            torch.cuda.synchronize(device)
            pure_fwd_sps = (B * 40) / (time.perf_counter() - t0)

        # 2. Full optimized eager no_grad env.step (PPO collection speed)
        with torch.no_grad():
            for _ in range(6):
                env.step(act)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(30):
                env.step(act)
            torch.cuda.synchronize(device)
            ppo_env_sps = (B * 30) / (time.perf_counter() - t0)

        # 3. Eager H=16 BPTT (verify diff_smooth gradients finite & nonzero)
        env.detach_state()
        a_req = torch.zeros((B, env.action_dim), device=device, requires_grad=True)
        loss = torch.zeros((), device=device)
        for _ in range(16):
            _, r, _, _, _ = env.step(a_req)
            loss = loss - r.mean()
        loss.backward()
        assert a_req.grad is not None and torch.isfinite(a_req.grad).all()
        grad_norm = float(a_req.grad.norm().item())
        assert grad_norm > 0.0, f"{task}: zero diff_smooth gradient!"

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(2):
            env.detach_state()
            a_req = torch.zeros((B, env.action_dim), device=device, requires_grad=True)
            loss = torch.zeros((), device=device)
            for _ in range(16):
                _, r, _, _, _ = env.step(a_req)
                loss = loss - r.mean()
            loss.backward()
        torch.cuda.synchronize(device)
        bptt_h16_sps = (B * 16 * 2) / (time.perf_counter() - t0)

        vram_gb = round(torch.cuda.max_memory_reserved(device) / (1024.0**3), 2)
        row = {
            "task": task,
            "num_envs": B,
            "deterministic": det,
            "obs_dim": int(env.obs_dim),
            "action_dim": int(env.action_dim),
            "init_sec": round(t_init, 2),
            "pure_fwd_sps": round(pure_fwd_sps, 1),
            "ppo_env_step_sps": round(ppo_env_sps, 1),
            "eager_h16_sps": round(bptt_h16_sps, 1),
            "diff_smooth_grad_norm": round(grad_norm, 5),
            "peak_vram_gb": vram_gb,
        }
        rows.append(row)
        print(
            f"[SMOKE][{task:18s} B={B} det={str(det):5s}] "
            f"obs={env.obs_dim:3d} pure_fwd={pure_fwd_sps/1e3:6.1f}k "
            f"ppo_env={ppo_env_sps/1e3:6.1f}k eager_H16={bptt_h16_sps/1e3:5.1f}k "
            f"gnorm={grad_norm:.4f} vram={vram_gb:.2f}GB",
            flush=True,
        )
        env.close()
        del env
        torch.cuda.empty_cache()
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Differentiable Locomotion Pre-Flight Gate & Throughput Smoke Check"
    )
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Check solver options and asset files without stepping.",
    )
    p.add_argument(
        "--out",
        type=str,
        default="outputs/diff_locomotion/smoke/preflight.json",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    dev = torch.device(args.device)
    out = check_setup()
    if not args.check_only:
        out["lstm_unit_test"] = test_lstm_truncated_bptt(dev)
        out["batch1_smoke_and_det_ab"] = bench_det_and_hotpath(dev)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"WROTE {out_path}", flush=True)


if __name__ == "__main__":
    main()
