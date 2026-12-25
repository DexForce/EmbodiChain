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
"""Throughput (SPS / RTF) and Peak VRAM Scaling Benchmark (Proposal Metric #2).

Measures:
- Pure physics forward SPS & RTF across batch sizes B
- Forward + backward SPS & overhead ratio (t_fwd_bwd / t_fwd) across (B, H)
- Peak GPU VRAM (allocated & reserved MB) sweeping B = 1..OOM x H = 1..128
- Linear regression slopes: MB/env (fixed H) and MB/step (fixed B)

Uses isolated subprocesses per batch size B so CUDA OOM leaves zero allocator
fragmentation and peak VRAM measurements are strictly accurate.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..envs.env import IsaacVelocityDiffEnv
from ..envs.robots import list_tasks


def _probe_batch_size(
    task_id: str,
    num_envs: int,
    horizons: list[int],
    precision: str,
    warmup_iters: int,
    measure_iters: int,
    device: str,
) -> dict[str, Any]:
    dev = torch.device(device)
    torch.cuda.set_device(dev)
    _ = torch.empty(1, device=dev)
    torch.cuda.reset_peak_memory_stats(dev)
    res: dict[str, Any] = {
        "task": task_id,
        "num_envs": num_envs,
        "precision": precision,
        "oom_init": False,
        "fwd": None,
        "horizons": {},
    }

    try:
        env = IsaacVelocityDiffEnv(
            task_id,
            num_envs=num_envs,
            precision_mode=precision,
            device=dev,
            seed=7,
            enable_dr=False,
            enable_obs_noise=False,
            enable_push=False,
            enable_physics_dr=False,
            use_forward_cuda_graph=True,
        )
    except torch.cuda.OutOfMemoryError as exc:
        res["oom_init"] = True
        res["error"] = str(exc)
        return res

    try:
        # 1. Pure physics forward benchmark (no_grad) — supports both ImplicitPD and _diff_actuator
        env.reset(seed=7)
        zero_act = torch.zeros((num_envs, env.action_dim), device=dev)

        def _step_ctrl_once(
            state_in: torch.Tensor, act_in: torch.Tensor
        ) -> torch.Tensor:
            cur = state_in
            if env._diff_actuator is not None:
                q_target = (
                    env._q_default.unsqueeze(0) + float(env.spec.action_scale) * act_in
                )
                for _ in range(env.control_substeps):
                    q_j = cur[:, env._act_qadr]
                    qd_j = cur[:, env.nq + env._act_dadr]
                    tau_sub = env._diff_actuator.compute(q_target, q_j, qd_j)
                    ctrl_sub = torch.matmul(q_j + tau_sub, env._act_to_ctrl_mat)
                    cur, _ = env.functional_dynamics.step_mujoco(
                        cur, ctrl_sub, params=None
                    )
            else:
                ctrl_c = env._action_to_ctrl(act_in)
                for _ in range(env.control_substeps):
                    cur, _ = env.functional_dynamics.step_mujoco(
                        cur, ctrl_c, params=None
                    )
            return cur

        # Settle onto ground contacts first (8 ctrl steps = 0.16 s) so H=1..128 and pure fwd
        # all measure identical active-contact physics rather than t=0 freefall (ncon=0).
        with torch.no_grad():
            if env._diff_actuator is not None:
                env._diff_actuator.reset_all(enable_dr=False)
            settle_st = env._phys_state.detach().clone()
            for _ in range(max(8, warmup_iters)):
                settle_st = _step_ctrl_once(settle_st, zero_act)
            base_st = settle_st.detach().clone()
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            # Re-anchor at settled base_st for apples-to-apples initial state with fwd+bwd
            if env._diff_actuator is not None:
                env._diff_actuator.reset_all(enable_dr=False)
            st = base_st
            t0 = time.perf_counter()
            for _ in range(measure_iters):
                st = _step_ctrl_once(st, zero_act)
            torch.cuda.synchronize(dev)
            t_fwd = time.perf_counter() - t0
            fwd_peak_alloc_mb = torch.cuda.max_memory_allocated(dev) / (1024.0**2)
            fwd_peak_res_mb = torch.cuda.max_memory_reserved(dev) / (1024.0**2)

        n_sub = measure_iters * env.control_substeps
        substep_sps = (num_envs * n_sub) / max(t_fwd, 1e-9)
        ctrl_sps = (num_envs * measure_iters) / max(t_fwd, 1e-9)
        # RTF = simulated robot-seconds per wall-second (aggregate & per-env)
        agg_rtf = substep_sps * env.dt
        per_env_rtf = (n_sub * env.dt) / max(t_fwd, 1e-9)
        t_fwd_per_ctrl_step = t_fwd / max(measure_iters, 1)

        res["fwd"] = {
            "ctrl_sps": round(ctrl_sps, 1),
            "substep_sps": round(substep_sps, 1),
            "aggregate_rtf": round(agg_rtf, 2),
            "per_env_rtf": round(per_env_rtf, 3),
            "ms_per_ctrl_step": round(t_fwd_per_ctrl_step * 1e3, 4),
            "peak_alloc_mb": round(fwd_peak_alloc_mb, 2),
            "peak_reserved_mb": round(fwd_peak_res_mb, 2),
        }

        # 2. Pure-physics Forward + Backward across horizons H (apples-to-apples with pure fwd)
        for H in horizons:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            try:
                # Warmup 1 full H-step pure-physics fwd+bwd
                if env._diff_actuator is not None:
                    env._diff_actuator.reset_all(enable_dr=False)
                a_seq = torch.zeros(
                    (H, num_envs, env.action_dim), device=dev, requires_grad=True
                )
                st_fb = base_st
                for t in range(H):
                    st_fb = _step_ctrl_once(st_fb, a_seq[t])
                st_fb.sum().backward()
                del st_fb, a_seq

                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
                fb_iters = max(1, min(measure_iters, max(2, 16 // max(1, H // 4))))
                t0 = time.perf_counter()
                for _ in range(fb_iters):
                    if env._diff_actuator is not None:
                        env._diff_actuator.reset_all(enable_dr=False)
                    a_seq = torch.zeros(
                        (H, num_envs, env.action_dim), device=dev, requires_grad=True
                    )
                    st_fb = base_st
                    for t in range(H):
                        st_fb = _step_ctrl_once(st_fb, a_seq[t])
                    st_fb.sum().backward()
                    del st_fb, a_seq
                torch.cuda.synchronize(dev)
                t_fb = time.perf_counter() - t0
                peak_alloc_mb = torch.cuda.max_memory_allocated(dev) / (1024.0**2)
                peak_res_mb = torch.cuda.max_memory_reserved(dev) / (1024.0**2)

                fb_ctrl_steps = fb_iters * H
                fb_ctrl_sps = (num_envs * fb_ctrl_steps) / max(t_fb, 1e-9)
                t_fb_per_ctrl_step = t_fb / max(fb_ctrl_steps, 1)
                overhead_ratio = t_fb_per_ctrl_step / max(t_fwd_per_ctrl_step, 1e-9)
                res["horizons"][str(H)] = {
                    "oom": False,
                    "fwd_bwd_ctrl_sps": round(fb_ctrl_sps, 1),
                    "fwd_bwd_substep_sps": round(fb_ctrl_sps * env.control_substeps, 1),
                    "ms_per_ctrl_step": round(t_fb_per_ctrl_step * 1e3, 4),
                    "overhead_ratio": round(overhead_ratio, 3),
                    "peak_alloc_mb": round(peak_alloc_mb, 2),
                    "peak_reserved_mb": round(peak_res_mb, 2),
                }
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if (
                    isinstance(exc, RuntimeError)
                    and "out of memory" not in str(exc).lower()
                ):
                    raise
                res["horizons"][str(H)] = {"oom": True, "error": str(exc)[:200]}
                gc.collect()
                torch.cuda.empty_cache()
                # Larger H will also OOM
                for H_rem in horizons:
                    if H_rem > H and str(H_rem) not in res["horizons"]:
                        res["horizons"][str(H_rem)] = {
                            "oom": True,
                            "skipped_after_oom": True,
                        }
                break
    finally:
        env.close()

    return res


def _fit_linear_slopes(rows: list[dict[str, Any]], ref_H: int = 16) -> dict[str, Any]:
    """Fit MB/env (at fixed H=ref_H) and MB/step (at largest B with >=3 valid horizons)."""
    xs_b, ys_b = [], []
    for r in rows:
        h_rec = (r.get("horizons") or {}).get(str(ref_H))
        if h_rec and not h_rec.get("oom"):
            xs_b.append(float(r["num_envs"]))
            ys_b.append(float(h_rec["peak_alloc_mb"]))
    mb_per_env = None
    if len(xs_b) >= 2:
        slope, intercept = np.polyfit(xs_b, ys_b, 1)
        mb_per_env = {
            "slope_mb_per_env": round(float(slope), 4),
            "intercept_mb": round(float(intercept), 2),
            "ref_H": ref_H,
        }

    # Pick largest batch size with >= 3 non-OOM horizons for MB/step slope
    mb_per_step = None
    for r in reversed(rows):
        hs, ms = [], []
        for hk, hrec in (r.get("horizons") or {}).items():
            if not hrec.get("oom"):
                hs.append(float(hk))
                ms.append(float(hrec["peak_alloc_mb"]))
        if len(hs) >= 3:
            slope, intercept = np.polyfit(hs, ms, 1)
            mb_per_step = {
                "slope_mb_per_step": round(float(slope), 4),
                "slope_mb_per_env_step": round(float(slope / max(1, r["num_envs"])), 6),
                "intercept_mb": round(float(intercept), 2),
                "ref_B": int(r["num_envs"]),
            }
            break
    return {"mb_per_env": mb_per_env, "mb_per_step": mb_per_step}


def main() -> None:
    p = argparse.ArgumentParser(description="Throughput & VRAM B x H Scaling Benchmark")
    p.add_argument(
        "--tasks",
        nargs="+",
        default=[
            "go2_flat_implicit",
            "go2_rough_implicit",
            "h1_flat",
            "g1_37dof_flat",
            "cassie_flat",
            "spot_flat",
        ],
    )
    p.add_argument(
        "--batches",
        nargs="+",
        type=int,
        default=[1, 16, 64, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768],
    )
    p.add_argument(
        "--horizons", nargs="+", type=int, default=[1, 4, 8, 16, 32, 64, 128]
    )
    p.add_argument(
        "--precision",
        choices=["fp32", "fp32_refined", "mixed", "fp64"],
        default="fp32_refined",
    )
    p.add_argument("--warmup-iters", type=int, default=4)
    p.add_argument("--measure-iters", type=int, default=16)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument(
        "--out",
        type=str,
        default="outputs/diff_locomotion/throughput_vram/scaling.json",
    )
    p.add_argument("--resume", action="store_true")
    # Internal single-cell flag for subprocess isolation
    p.add_argument("--single-task", type=str, default=None)
    p.add_argument("--single-batch", type=int, default=None)
    args = p.parse_args()

    if args.single_task is not None and args.single_batch is not None:
        cell = _probe_batch_size(
            args.single_task,
            args.single_batch,
            args.horizons,
            args.precision,
            args.warmup_iters,
            args.measure_iters,
            args.device,
        )
        print("CELL_JSON:" + json.dumps(cell), flush=True)
        return

    gpu_name = torch.cuda.get_device_name(args.device)
    gpu_total_mb = round(
        torch.cuda.get_device_properties(args.device).total_memory / (1024.0**2), 1
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
        report.setdefault("tasks", {})
    else:
        report = {
            "gpu_name": gpu_name,
            "gpu_total_vram_mb": gpu_total_mb,
            "precision": args.precision,
            "batches": args.batches,
            "horizons": args.horizons,
            "tasks": {},
        }

    for task in args.tasks:
        existing_rows = (
            list((report["tasks"].get(task) or {}).get("rows", []))
            if args.resume
            else []
        )
        existing_by_b = {int(r["num_envs"]): r for r in existing_rows}
        rows: list[dict[str, Any]] = []
        for B in args.batches:
            if args.resume and B in existing_by_b:
                cell = existing_by_b[B]
                rows.append(cell)
                print(
                    f"[{task:18s}][B={B:5d}] Skipping already-measured cell (--resume)",
                    flush=True,
                )
                if (
                    cell.get("oom_init")
                    or cell.get("timeout")
                    or cell.get("fwd") is None
                ):
                    break
                continue
            cmd = [
                sys.executable,
                "-m",
                "scripts.benchmark.rl.diff_locomotion.evaluation.throughput_vram",
                "--single-task",
                task,
                "--single-batch",
                str(B),
                "--precision",
                args.precision,
                "--warmup-iters",
                str(args.warmup_iters),
                "--measure-iters",
                str(args.measure_iters),
                "--device",
                args.device,
                "--horizons",
                *[str(h) for h in args.horizons],
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                cell = None
                for line in proc.stdout.splitlines():
                    if line.startswith("CELL_JSON:"):
                        cell = json.loads(line[len("CELL_JSON:") :])
                if cell is None:
                    err_tail = (proc.stderr or proc.stdout)[-400:]
                    is_oom = ("OutOfMemory" in err_tail) or (
                        "out of memory" in err_tail.lower()
                    )
                    cell = {
                        "task": task,
                        "num_envs": B,
                        "oom_init": is_oom,
                        "error": err_tail,
                    }
            except subprocess.TimeoutExpired:
                cell = {
                    "task": task,
                    "num_envs": B,
                    "oom_init": False,
                    "timeout": True,
                    "error": "Timed out after 300s (arena build / memory bound)",
                }
            rows.append(cell)
            report["tasks"][task] = {
                "rows": rows,
                "vram_regression": _fit_linear_slopes(rows, ref_H=16),
            }
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            if cell.get("oom_init") or cell.get("timeout") or cell.get("fwd") is None:
                tag = (
                    "OOM at init"
                    if cell.get("oom_init")
                    else (
                        "TIMEOUT (300s)"
                        if cell.get("timeout")
                        else f"ERROR: {cell.get('error', '')[:160]}"
                    )
                )
                print(f"[{task:14s}][B={B:5d}] {tag}", flush=True)
                break
            fwd = cell["fwd"]
            h16 = cell["horizons"].get("16", {})
            h16_str = (
                "OOM"
                if h16.get("oom")
                else f"fb_sps={h16.get('fwd_bwd_ctrl_sps', 0):9.0f} ovh={h16.get('overhead_ratio', 0):.2f}x vram={h16.get('peak_alloc_mb', 0):.0f}MB"
            )
            print(
                f"[{task:14s}][B={B:5d}] fwd_ctrl_sps={fwd['ctrl_sps']:9.0f} "
                f"sub_sps={fwd['substep_sps']:10.0f} RTF={fwd['aggregate_rtf']:7.1f}x | H=16 {h16_str}",
                flush=True,
            )
        report["tasks"][task] = {
            "rows": rows,
            "vram_regression": _fit_linear_slopes(rows, ref_H=16),
        }
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved throughput/VRAM scaling report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
