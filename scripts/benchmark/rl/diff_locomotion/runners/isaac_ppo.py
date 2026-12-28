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
"""Evaluate the Isaac Lab 3.0.0 GA reference with RSL-RL PPO.

The training process collects native rollouts and saves policies on the
benchmark sample grid. A separate evaluation process disables observation
noise, pushes, startup randomization and the terrain curriculum. Commands
are sampled by Isaac Lab. The scoring thresholds are shared with DexSim.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from ..envs.isaac import ISAACLAB_TASK_MAP, build_env_and_agent_cfgs
from ..evaluation.isaac_metrics import evaluate_isaac_policy
from ..evaluation.scoring import summarize_learning_curve

# Exact Spec v1.0/v1.1 step-aligned budget at B=4,096
DEFAULT_TOTAL_STEPS: int = 41_287_680
DEFAULT_EVAL_INTERVAL_STEPS: int = 1_966_080


def run_phase_train(args: argparse.Namespace) -> None:
    """Train an official RSL-RL policy and save aligned checkpoints.

    Args:
        args: Task, seed, device, transition budget and output location.
    """
    import warp as wp

    wp.config.enable_backward = False

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    import numpy as np
    import torch
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    t0_process = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)

    meta = ISAACLAB_TASK_MAP[args.task]
    isaac_id = meta["isaac_id"]
    out_dir = Path(args.out_dir) / args.task / f"isaac_lab_seed{args.seed}"
    ckpt_dir = out_dir / "ckpts"
    out_dir.mkdir(parents=True, exist_ok=False)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "train_manifest.json"

    launcher_parser = argparse.ArgumentParser()
    add_launcher_args(launcher_parser)
    launcher_parser.set_defaults(
        device=args.device, visualizer=None, visualizer_explicit=True
    )
    launcher_args = launcher_parser.parse_args([])

    env_cfg, agent_cfg, agent_dict, orig_max_ep_steps = build_env_and_agent_cfgs(
        args, meta, num_envs=args.num_envs, seed=args.seed, clean_eval=False
    )
    steps_per_iter = int(agent_cfg.num_steps_per_env) * int(args.num_envs)
    total_iters = max(1, math.ceil(int(args.total_steps) / steps_per_iter))
    eval_iters = max(1, round(int(args.eval_interval) / steps_per_iter))
    agent_dict["max_iterations"] = total_iters
    agent_dict["save_interval"] = (
        total_iters + 999
    )  # we save exact aligned checkpoints ourselves

    status = "completed"
    stop_reason = "budget_reached"
    crash_msg: str | None = None
    nan_count = 0
    oom_count = 0
    t_setup_done = 0.0
    train_only_wall = 0.0
    ckpt_save_overhead = 0.0
    peak_vram_mb = 0.0
    checkpoints: list[dict[str, Any]] = []

    try:
        with launch_simulation(env_cfg, launcher_args):
            raw_env = gym.make(isaac_id, cfg=env_cfg)
            vec_env = RslRlVecEnvWrapper(
                raw_env, clip_actions=getattr(agent_cfg, "clip_actions", None)
            )
            try:
                runner = OnPolicyRunner(
                    vec_env,
                    agent_dict,
                    log_dir=str(out_dir / "rsl_logs"),
                    device=args.device,
                )
                t_setup_done = time.perf_counter() - t0_process

                # Save step-0 initial checkpoint
                t_s0 = time.perf_counter()
                p0 = ckpt_dir / "ckpt_0000.pt"
                runner.save(str(p0))
                ckpt_save_overhead += time.perf_counter() - t_s0
                checkpoints.append(
                    {
                        "iter": 0,
                        "env_steps": 0,
                        "train_wall_sec": 0.0,
                        "ckpt_path": str(p0),
                        "loss_finite": True,
                    }
                )

                # Wrap runner.alg.update so ONE uninterrupted runner.learn() call logs exact
                # per-checkpoint train_wall_sec, real loss/param finiteness, and aligned checkpoints.
                orig_update = runner.alg.update
                completed_iters = 0
                t_learn_start = time.perf_counter()

                def _hooked_update(*u_args: Any, **u_kwargs: Any) -> Any:
                    nonlocal completed_iters, nan_count, ckpt_save_overhead
                    loss_dict = orig_update(*u_args, **u_kwargs)
                    completed_iters += 1

                    # Real NaN/Inf audit on RSL-RL losses & policy params
                    loss_ok = True
                    if isinstance(loss_dict, dict):
                        for v in loss_dict.values():
                            if isinstance(v, (int, float)) and not math.isfinite(
                                float(v)
                            ):
                                loss_ok = False
                            elif isinstance(v, torch.Tensor) and not bool(
                                torch.isfinite(v).all()
                            ):
                                loss_ok = False
                    if not loss_ok:
                        nan_count += 1

                    should_save = (completed_iters % eval_iters == 0) or (
                        completed_iters == total_iters
                    )
                    if should_save:
                        torch.cuda.synchronize()
                        train_wall_now = (
                            time.perf_counter() - t_learn_start
                        ) - ckpt_save_overhead
                        pol_params_ok = all(
                            bool(torch.isfinite(p).all())
                            for p in runner.alg.get_policy().parameters()
                        )
                        if not pol_params_ok:
                            nan_count += 1
                        t_sv0 = time.perf_counter()
                        cp = ckpt_dir / f"ckpt_{completed_iters:04d}.pt"
                        runner.save(str(cp))
                        ckpt_save_overhead += time.perf_counter() - t_sv0
                        checkpoints.append(
                            {
                                "iter": int(completed_iters),
                                "env_steps": int(completed_iters * steps_per_iter),
                                "train_wall_sec": round(max(train_wall_now, 0.0), 4),
                                "ckpt_path": str(cp),
                                "loss_finite": bool(loss_ok and pol_params_ok),
                            }
                        )
                        print(
                            f"[{args.task}][ISAAC_LAB TRAIN s={args.seed}] "
                            f"it={completed_iters:4d}/{total_iters} "
                            f"steps={completed_iters * steps_per_iter:9d} "
                            f"train_t={train_wall_now:7.1f}s "
                            f"sps={(completed_iters * steps_per_iter) / max(train_wall_now, 1e-6) / 1e3:6.1f}k "
                            f"nan={nan_count}",
                            flush=True,
                        )
                    return loss_dict

                runner.alg.update = _hooked_update  # type: ignore[method-assign]
                runner.learn(
                    num_learning_iterations=total_iters, init_at_random_ep_len=True
                )
                torch.cuda.synchronize()
                train_only_wall = max(
                    (time.perf_counter() - t_learn_start) - ckpt_save_overhead, 1e-6
                )
                peak_vram_mb = round(
                    torch.cuda.max_memory_allocated(args.device) / (1024.0**2), 2
                )
            finally:
                vec_env.close()
    except torch.cuda.OutOfMemoryError as exc:
        oom_count += 1
        status = "oom"
        stop_reason = "oom"
        crash_msg = f"CUDA OOM: {exc}"
    except Exception as exc:
        status = "crash"
        stop_reason = "crash"
        crash_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        manifest = {
            "status": status,
            "stop_reason": stop_reason,
            "task": args.task,
            "isaac_id": isaac_id,
            "seed": int(args.seed),
            "num_envs": int(args.num_envs),
            "deterministic": bool(args.deterministic),
            "steps_per_iter": int(steps_per_iter),
            "total_iters": int(total_iters),
            "eval_iters": int(eval_iters),
            "orig_max_ep_steps": int(orig_max_ep_steps),
            "setup_wall_sec": round(t_setup_done, 3),
            "train_only_wall_sec": round(train_only_wall, 3),
            "ckpt_save_overhead_sec": round(ckpt_save_overhead, 3),
            "nan_count": int(nan_count),
            "oom_count": int(oom_count),
            "crash": crash_msg,
            "peak_vram_mb": float(peak_vram_mb),
            "checkpoints": checkpoints,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if status != "completed":
            fail_summary = {
                "status": status,
                "task": args.task,
                "isaac_id": isaac_id,
                "method": "isaac_lab",
                "seed": int(args.seed),
                "reward_mode": "isaac_raw_official",
                "backend": "newton_mjwarp",
                "deterministic": bool(args.deterministic),
                "stop_reason": stop_reason,
                "num_envs": int(args.num_envs),
                "setup_wall_sec": round(t_setup_done, 3),
                "eval_wall_sec": 0.0,
                "train_only_wall_sec": round(train_only_wall, 3),
                "train_only_sps": 0.0,
                "final_env_steps": checkpoints[-1]["env_steps"] if checkpoints else 0,
                "skipped_updates": 0,
                "nan_count": int(nan_count),
                "oom_count": int(oom_count),
                "crash": crash_msg,
                "peak_vram_mb": float(peak_vram_mb),
            }
            (out_dir / "summary.json").write_text(
                json.dumps(fail_summary, indent=2), encoding="utf-8"
            )

    if status != "completed":
        raise RuntimeError(crash_msg or status)


def _checked_manifest(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    manifest = json.loads((out_dir / "train_manifest.json").read_text(encoding="utf-8"))
    for key, expected in (
        ("status", "completed"),
        ("task", args.task),
        ("seed", args.seed),
        ("num_envs", args.num_envs),
        ("deterministic", args.deterministic),
    ):
        if manifest.get(key) != expected:
            raise ValueError(f"Training manifest does not match {key}={expected!r}.")
    total, interval = manifest["total_iters"], manifest["eval_iters"]
    if total < 1 or interval < 1:
        raise ValueError("Invalid training or evaluation interval.")
    ckpts = manifest["checkpoints"]
    if [x["iter"] for x in ckpts] != [*range(0, total, interval), total]:
        raise ValueError("Missing or unordered evaluation checkpoints.")
    for entry in ckpts:
        step = entry["iter"]
        if entry["env_steps"] != step * manifest["steps_per_iter"]:
            raise ValueError(f"Unexpected sample count for checkpoint {step}.")
        # The manifest may have been copied from a different output root.
        path = out_dir / "ckpts" / f"ckpt_{step:04d}.pt"
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(
                f"Missing checkpoint {path}. Train with --keep-all-ckpts to re-evaluate."
            )
        entry["ckpt_path"] = str(path)
    return manifest


def run_phase_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate a complete set of training checkpoints in a fresh process.

    Args:
        args: Training identity and evaluation settings.

    Returns:
        Summary of fresh evaluations and their execution times.
    """
    out_dir = Path(args.out_dir) / args.task / f"isaac_lab_seed{args.seed}"
    manifest = _checked_manifest(args, out_dir)
    ckpts = manifest["checkpoints"]
    import warp as wp

    wp.config.enable_backward = False

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    t0_eval_proc = time.perf_counter()
    meta = ISAACLAB_TASK_MAP[args.task]
    isaac_id = meta["isaac_id"]
    is_rough = "rough" in args.task

    orig_max_ep_steps = int(manifest.get("orig_max_ep_steps", 1000))
    eval_horizon = int(args.eval_horizon or orig_max_ep_steps)

    launcher_parser = argparse.ArgumentParser()
    add_launcher_args(launcher_parser)
    launcher_parser.set_defaults(
        device=args.device, visualizer=None, visualizer_explicit=True
    )
    launcher_args = launcher_parser.parse_args([])

    env_cfg, agent_cfg, agent_dict, _ = build_env_and_agent_cfgs(
        args, meta, num_envs=args.eval_scenes, seed=args.eval_seed, clean_eval=True
    )
    records: list[dict[str, Any]] = []
    best_score = (-1.0, -1e18)
    best_ckpt_src: Path | None = None
    last_ckpt_src: Path | None = None
    eval_cum_sec = 0.0
    t_eval_setup = 0.0

    with launch_simulation(env_cfg, launcher_args):
        raw_env = gym.make(isaac_id, cfg=env_cfg)
        vec_env = RslRlVecEnvWrapper(
            raw_env, clip_actions=getattr(agent_cfg, "clip_actions", None)
        )
        try:
            runner = OnPolicyRunner(
                vec_env,
                agent_dict,
                log_dir=str(out_dir / "rsl_eval_logs"),
                device=args.device,
            )
            t_eval_setup = time.perf_counter() - t0_eval_proc

            setup_train = float(manifest["setup_wall_sec"])
            for ck in ckpts:
                ck_path = Path(ck["ckpt_path"])
                t_ev0 = time.perf_counter()
                runner.load(str(ck_path), map_location=args.device)
                pol = runner.get_inference_policy(device=args.device)
                ev = evaluate_isaac_policy(
                    vec_env,
                    pol,
                    num_scenes=args.eval_scenes,
                    horizon=eval_horizon,
                    eval_seed=args.eval_seed,
                    foot_regex=meta["foot_regex"],
                    vel_yaw_th=meta["vel_yaw_th"],
                    yaw_frame=meta["yaw_frame"],
                    world_w=meta["world_w"],
                    is_rough=is_rough,
                )
                t_ev = time.perf_counter() - t_ev0
                eval_cum_sec += t_ev
                train_t = float(ck["train_wall_sec"])
                wall_cum = setup_train + train_t + eval_cum_sec

                rec = {
                    "task": args.task,
                    "isaac_id": isaac_id,
                    "method": "isaac_lab",
                    "seed": int(args.seed),
                    "env_steps": int(ck["env_steps"]),
                    "wall_sec": round(wall_cum, 3),
                    "train_wall_sec": round(train_t, 3),
                    "update": int(ck["iter"]),
                    **ev,
                }
                records.append(rec)

                last_ckpt_src = ck_path
                score = (ev["eval_success"], ev["eval_return"])
                if score > best_score:
                    best_score = score
                    best_ckpt_src = ck_path

                print(
                    f"[{args.task}][ISAAC_LAB EVAL s={args.seed}] "
                    f"steps={ck['env_steps']:9d} (it={ck['iter']:4d}) t={rec['wall_sec']:7.1f}s "
                    f"succ={ev['eval_success']*100:5.1f}% strict={ev['eval_strict_success']*100:5.1f}% "
                    f"surv={ev['eval_survival_rate']*100:5.1f}% ret={ev['eval_return']:7.2f} "
                    f"slip={ev['eval_foot_slip_mps']:.3f} exy={ev['eval_error_vel_xy']:.3f}",
                    flush=True,
                )
        finally:
            vec_env.close()

    if last_ckpt_src is None or best_ckpt_src is None or len(records) != len(ckpts):
        raise RuntimeError("Incomplete Isaac Lab evaluation.")

    train_only_wall = max(float(manifest["train_only_wall_sec"]), 1e-6)
    summary = summarize_learning_curve(records)
    summary.update(
        {
            "status": manifest["status"],
            "task": args.task,
            "isaac_id": isaac_id,
            "method": "isaac_lab",
            "seed": int(args.seed),
            "reward_mode": "isaac_raw_official",
            "backend": "newton_mjwarp",
            "deterministic": bool(args.deterministic),
            "stop_reason": manifest["stop_reason"],
            "num_envs": int(args.num_envs),
            "eval_scenes": int(args.eval_scenes),
            "eval_seed": int(args.eval_seed),
            "eval_horizon": eval_horizon,
            "setup_wall_sec": round(float(manifest["setup_wall_sec"]), 3),
            "eval_setup_wall_sec": round(t_eval_setup, 3),
            "eval_wall_sec": round(eval_cum_sec, 3),
            "train_only_wall_sec": round(train_only_wall, 3),
            "train_only_sps": float(
                summary.get("final_env_steps", 0) / train_only_wall
            ),
            "skipped_updates": 0,
            "nan_count": int(manifest["nan_count"]),
            "oom_count": int(manifest["oom_count"]),
            "crash": manifest["crash"],
            "peak_vram_mb": float(manifest["peak_vram_mb"]),
        }
    )
    # Preserve the previous curve and the training checkpoints on failure.
    curve = out_dir / "curve.jsonl"
    summary_path = out_dir / "summary.json"
    pending_curve = curve.with_suffix(".jsonl.tmp")
    pending_summary = summary_path.with_suffix(".json.tmp")
    pending_curve.write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    pending_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for source, name in ((last_ckpt_src, "latest.pt"), (best_ckpt_src, "best.pt")):
        temp = out_dir / (name + ".tmp")
        shutil.copy2(source, temp)
        temp.replace(out_dir / name)
    pending_curve.replace(curve)
    pending_summary.replace(summary_path)
    if not args.keep_all_ckpts:
        shutil.rmtree(out_dir / "ckpts", ignore_errors=True)
        shutil.rmtree(out_dir / "rsl_eval_logs", ignore_errors=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Define the Isaac Lab benchmark CLI.

    Returns:
        Parser for training and evaluation arguments.
    """
    p = argparse.ArgumentParser(
        description="Official Isaac Lab v3.0.0 Benchmark Runner (Spec v1.0)"
    )
    p.add_argument("--task", choices=sorted(ISAACLAB_TASK_MAP), required=True)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--total-steps", type=int, default=DEFAULT_TOTAL_STEPS)
    p.add_argument("--eval-interval", type=int, default=DEFAULT_EVAL_INTERVAL_STEPS)
    p.add_argument("--eval-scenes", type=int, default=256)
    p.add_argument("--eval-seed", type=int, default=9999)
    p.add_argument("--eval-horizon", type=int, default=None)
    p.add_argument("--deterministic", action="store_true", default=False)
    p.add_argument("--no-early-stop", action="store_true", default=True)
    p.add_argument("--keep-all-ckpts", action="store_true", default=False)
    p.add_argument("--phase", choices=["both", "train", "eval"], default="both")
    p.add_argument("--out-dir", type=str, default="outputs/diff_locomotion/isaac_lab")
    return p


def main() -> None:
    """Run the selected phase in the Isaac Lab interpreter."""
    args = build_parser().parse_args()
    if args.phase == "train":
        run_phase_train(args)
        return
    if args.phase == "eval":
        summary = run_phase_eval(args)
        print("SUMMARY:", json.dumps(summary, indent=2), flush=True)
        return

    # Release training resources before starting the evaluation process.
    base_cmd = [
        sys.executable,
        "-m",
        f"{__package__}.isaac_ppo",
        "--task",
        args.task,
        "--seed",
        str(args.seed),
        "--device",
        args.device,
        "--num-envs",
        str(args.num_envs),
        "--total-steps",
        str(args.total_steps),
        "--eval-interval",
        str(args.eval_interval),
        "--eval-scenes",
        str(args.eval_scenes),
        "--eval-seed",
        str(args.eval_seed),
        "--out-dir",
        args.out_dir,
    ]
    if args.eval_horizon is not None:
        base_cmd.extend(["--eval-horizon", str(args.eval_horizon)])
    if args.deterministic:
        base_cmd.append("--deterministic")
    if args.keep_all_ckpts:
        base_cmd.append("--keep-all-ckpts")

    rc1 = subprocess.run([*base_cmd, "--phase", "train"]).returncode
    if rc1 != 0:
        sys.exit(rc1)
    rc2 = subprocess.run([*base_cmd, "--phase", "eval"]).returncode
    if rc2 != 0:
        sys.exit(rc2)


if __name__ == "__main__":
    main()
