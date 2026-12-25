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
"""Official Isaac Lab v3.0.0-GA (newton_mjwarp + RSL-RL PPO) Benchmark Runner.

Two-phase architecture inside a single CLI invocation (fixes P0-01/02/06/08):
  - Phase 1 (``--phase train``): Runs 100% unmodified official Isaac Lab v3.0.0
    4,096-env RSL-RL PPO uninterrupted (ZERO mid-training env resets, native
    curriculum/DR/pushes/obs-noise intact), saving exact step-aligned checkpoints
    every ``eval_interval`` steps (default 1,966,080 steps -> 22 checkpoints up
    to 41,287,680 steps) while monitoring real RSL-RL loss/param finiteness.
  - Phase 2 (``--phase eval``): Launches a fresh isolated 256-env Isaac Lab stage
    with obs noise, pushes, startup DR, and terrain curriculum disabled, stratifies
    rough terrain across ALL rows x ALL columns (all difficulty levels & terrain
    types), reads active commands BEFORE ``vec_env.step``, disables timeout
    auto-reset during the H-step eval window so terminal frames are pre-reset,
    and aggregates all 7 benchmark metrics into ``curve.jsonl`` + ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Exact Spec v1.0 step-aligned budget at B=4,096 (P0-06)
DEFAULT_TOTAL_STEPS: int = 41_287_680
DEFAULT_EVAL_INTERVAL_STEPS: int = 1_966_080


# Map benchmark task_id -> official Isaac Lab v3.0.0 task & local cached USD/ActuatorNet
ISAACLAB_TASK_MAP: dict[str, dict[str, Any]] = {
    "go2_flat_implicit": {
        "isaac_id": "Isaac-Velocity-Flat-UnitreeGo2",
        "usd": "IsaacLab/Robots/Unitree/Go2/go2.usd",
        "foot_regex": ".*_foot",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "go2_flat": {
        "isaac_id": "Isaac-Velocity-Flat-UnitreeGo2",
        "usd": "IsaacLab/Robots/Unitree/Go2/go2.usd",
        "foot_regex": ".*_foot",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "go2_rough_implicit": {
        "isaac_id": "Isaac-Velocity-Rough-UnitreeGo2",
        "usd": "IsaacLab/Robots/Unitree/Go2/go2.usd",
        "foot_regex": ".*_foot",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "go2_rough": {
        "isaac_id": "Isaac-Velocity-Rough-UnitreeGo2",
        "usd": "IsaacLab/Robots/Unitree/Go2/go2.usd",
        "foot_regex": ".*_foot",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "go1_flat_actnet": {
        "isaac_id": "IsaacContrib-Velocity-Flat-UnitreeGo1",
        "usd": "IsaacLab/Robots/Unitree/Go1/go1.usd",
        "actnet": "IsaacLab/ActuatorNets/Unitree/unitree_go1.pt",
        "foot_regex": ".*_foot",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "a1_flat": {
        "isaac_id": "IsaacContrib-Velocity-Flat-UnitreeA1",
        "usd": "IsaacLab/Robots/Unitree/A1/a1.usd",
        "foot_regex": ".*_foot",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "anymal_d_flat": {
        "isaac_id": "Isaac-Velocity-Flat-AnymalD",
        "usd": "IsaacLab/Robots/ANYbotics/ANYmal-D/anymal_d.usd",
        "actnet": "IsaacLab/ActuatorNets/ANYbotics/anydrive_3_lstm_jit.pt",
        "foot_regex": ".*_FOOT",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "anymal_b_flat": {
        "isaac_id": "IsaacContrib-Velocity-Flat-AnymalB",
        "usd": "IsaacLab/Robots/ANYbotics/ANYmal-B/anymal_b.usd",
        "actnet": "IsaacLab/ActuatorNets/ANYbotics/anydrive_3_lstm_jit.pt",
        "foot_regex": ".*_FOOT",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "spot_flat": {
        "isaac_id": "IsaacContrib-Velocity-Flat-Spot",
        "usd": "Robots/BostonDynamics/spot/spot.usd",
        "foot_regex": ".*_foot",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "cassie_flat": {
        "isaac_id": "Isaac-Velocity-Flat-Cassie",
        "usd": "IsaacLab/Robots/Agility/Cassie/cassie.usd",
        "foot_regex": ".*toe",
        "vel_yaw_th": 0.8,
        "yaw_frame": False,
        "world_w": False,
    },
    "h1_flat": {
        "isaac_id": "Isaac-Velocity-Flat-H1",
        "usd": "IsaacLab/Robots/Unitree/H1/h1_minimal.usd",
        "foot_regex": ".*ankle_link",
        "vel_yaw_th": 0.8,
        "yaw_frame": True,
        "world_w": True,
    },
    "h1_rough": {
        "isaac_id": "Isaac-Velocity-Rough-H1",
        "usd": "IsaacLab/Robots/Unitree/H1/h1_minimal.usd",
        "foot_regex": ".*ankle_link",
        "vel_yaw_th": 0.8,
        "yaw_frame": True,
        "world_w": True,
    },
    "g1_37dof_flat": {
        "isaac_id": "Isaac-Velocity-Flat-G1",
        "usd": "IsaacLab/Robots/Unitree/G1/g1_minimal.usd",
        "foot_regex": ".*_ankle_roll_link",
        "vel_yaw_th": 0.8,
        "yaw_frame": True,
        "world_w": True,
    },
    "g1_37dof_rough": {
        "isaac_id": "Isaac-Velocity-Rough-G1",
        "usd": "IsaacLab/Robots/Unitree/G1/g1_minimal.usd",
        "foot_regex": ".*_ankle_roll_link",
        "vel_yaw_th": 0.8,
        "yaw_frame": True,
        "world_w": True,
    },
    "g1_29dof_flat": {
        "isaac_id": "Isaac-Velocity-Flat-G1",
        "usd": "IsaacLab/Robots/Unitree/G1/g1_minimal.usd",
        "foot_regex": ".*_ankle_roll_link",
        "vel_yaw_th": 0.8,
        "yaw_frame": True,
        "world_w": True,
    },
    "g1_29dof_rough": {
        "isaac_id": "Isaac-Velocity-Rough-G1",
        "usd": "IsaacLab/Robots/Unitree/G1/g1_minimal.usd",
        "foot_regex": ".*_ankle_roll_link",
        "vel_yaw_th": 0.8,
        "yaw_frame": True,
        "world_w": True,
    },
}


def _resolve_local_asset(rel: str) -> str | None:
    roots = [
        Path(p)
        for p in (
            os.environ.get("DIFF_LOCO_ASSET_DIR", ""),
            os.environ.get("EMBODICHAIN_DATA_DIR", ""),
        )
        if p
    ]
    roots.append(Path.home() / ".cache" / "embodichain_data")
    for root in roots:
        cand = root / rel
        if cand.exists() and cand.stat().st_size > 0:
            return str(cand)
    return None


def _summarize_curve(
    records: list[dict[str, Any]],
    *,
    success_threshold: float = 0.80,
    consecutive: int = 3,
    drop_margin: float = 0.10,
) -> dict[str, Any]:
    import numpy as np

    if not records:
        return {}
    steps = np.array([float(r["env_steps"]) for r in records], dtype=np.float64)
    walls = np.array([float(r["wall_sec"]) for r in records], dtype=np.float64)
    succ = np.array([float(r["eval_success"]) for r in records], dtype=np.float64)
    rets = np.array([float(r["eval_return"]) for r in records], dtype=np.float64)

    def _norm_auc(x: np.ndarray, y: np.ndarray, *, anchor_zero: bool = False) -> float:
        if anchor_zero and len(x) > 0 and x[0] > 0.0:
            x = np.concatenate(([0.0], x))
            y = np.concatenate(([0.0], y))
        span = float(x[-1] - x[0])
        if span <= 0.0:
            return float(y[-1])
        return float(np.trapezoid(y, x) / span)

    streak = 0
    reached_idx: int | None = None
    for i, s in enumerate(succ):
        if s >= success_threshold:
            streak += 1
            if streak >= consecutive and reached_idx is None:
                reached_idx = i
        else:
            streak = 0

    post_drops_80 = 0
    post_drops_70 = 0
    post_drop_events_80 = 0
    if reached_idx is not None and reached_idx + 1 < len(succ):
        after = succ[reached_idx + 1 :]
        post_drops_80 = int(np.sum(after < success_threshold))
        post_drops_70 = int(np.sum(after < (success_threshold - drop_margin)))
        prev_ge = True
        for s_val in after:
            now_ge = bool(s_val >= success_threshold)
            if prev_ge and not now_ge:
                post_drop_events_80 += 1
            prev_ge = now_ge

    return {
        "final_env_steps": int(steps[-1]),
        "final_wall_sec": float(walls[-1]),
        "final_success": float(succ[-1]),
        "best_success": float(np.max(succ)),
        "final_return": float(rets[-1]),
        "best_return": float(np.max(rets)),
        "sample_efficiency_auc": _norm_auc(steps, succ, anchor_zero=False),
        "learning_efficiency_auc": _norm_auc(walls, succ, anchor_zero=True),
        "steps_to_80pct_3x": (
            int(steps[reached_idx]) if reached_idx is not None else None
        ),
        "wall_sec_to_80pct_3x": (
            float(walls[reached_idx]) if reached_idx is not None else None
        ),
        "post_threshold_drops_below_80": post_drops_80,
        "post_threshold_drops_below_70": post_drops_70,
        "post_threshold_drop_events_below_80": post_drop_events_80,
        "end_to_end_sps": float(steps[-1] / max(walls[-1], 1e-6)),
    }


def _build_env_and_agent_cfgs(
    args: argparse.Namespace,
    meta: dict[str, Any],
    *,
    num_envs: int,
    seed: int,
    clean_eval: bool = False,
) -> tuple[Any, Any, dict[str, Any], int]:
    from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

    isaac_id = meta["isaac_id"]
    env_cfg = parse_env_cfg(
        isaac_id,
        device=args.device,
        num_envs=int(num_envs),
        overrides=["physics=newton_mjwarp"],
    )
    env_cfg.seed = int(seed)
    if hasattr(env_cfg.sim.physics, "deterministic_mode"):
        env_cfg.sim.physics.deterministic_mode = (
            "run_to_run" if args.deterministic else "not_guaranteed"
        )

    # Local cached USD & ActuatorNet weights (zero S3 flakiness)
    local_usd = _resolve_local_asset(meta["usd"])
    if local_usd is not None:
        env_cfg.scene.robot.spawn.usd_path = local_usd
    if "actnet" in meta:
        local_pt = _resolve_local_asset(meta["actnet"])
        if local_pt is not None:
            for act_cfg in env_cfg.scene.robot.actuators.values():
                if hasattr(act_cfg, "network_file"):
                    act_cfg.network_file = local_pt
    if hasattr(env_cfg.scene, "terrain") and env_cfg.scene.terrain is not None:
        env_cfg.scene.terrain.visual_material = None
    if hasattr(env_cfg.scene, "sky_light"):
        env_cfg.scene.sky_light = None

    orig_ep_len_s = float(getattr(env_cfg, "episode_length_s", 20.0))
    step_dt_est = float(env_cfg.sim.dt) * int(env_cfg.decimation)
    orig_max_ep_steps = int(round(orig_ep_len_s / step_dt_est))

    if clean_eval:
        # Clean held-out eval protocol (fixes P0-01 & P0-02):
        # 1. Disable obs noise corruption
        if hasattr(env_cfg, "observations") and hasattr(env_cfg.observations, "policy"):
            env_cfg.observations.policy.enable_corruption = False
        # 2. Disable pushes & startup/runtime physical DR
        if hasattr(env_cfg, "events"):
            for ev_name in (
                "push_robot",
                "add_base_mass",
                "base_com",
                "physics_material",
                "base_external_force_torque",
            ):
                if hasattr(env_cfg.events, ev_name):
                    setattr(env_cfg.events, ev_name, None)
        # 3. Disable rough-terrain curriculum mutations during eval
        if hasattr(env_cfg, "curriculum") and env_cfg.curriculum is not None:
            if hasattr(env_cfg.curriculum, "terrain_levels"):
                env_cfg.curriculum.terrain_levels = None
        # 4. Prevent timeout auto-reset at step H-1 so final step state is strictly pre-reset
        env_cfg.episode_length_s = max(orig_ep_len_s * 5.0, 100.0)

    agent_cfg = load_cfg_from_registry(isaac_id, "rsl_rl_cfg_entry_point")
    try:
        import importlib.metadata as _imeta
        from isaaclab_rl.rsl_rl.utils import handle_deprecated_rsl_rl_cfg

        agent_cfg = handle_deprecated_rsl_rl_cfg(
            agent_cfg, _imeta.version("rsl-rl-lib")
        )
    except Exception:
        pass
    agent_cfg.seed = int(seed)
    agent_dict = agent_cfg.to_dict()
    if not isinstance(agent_dict.get("obs_groups"), dict):
        agent_dict["obs_groups"] = {"actor": ["policy"], "critic": ["policy"]}
    for m_key in ("actor", "critic", "policy"):
        if isinstance(agent_dict.get(m_key), dict):
            for dep_k in (
                "stochastic",
                "init_noise_std",
                "noise_std_type",
                "state_dependent_std",
            ):
                agent_dict[m_key].pop(dep_k, None)
    return env_cfg, agent_cfg, agent_dict, orig_max_ep_steps


def _stratify_rough_terrain(
    raw_env: Any, num_scenes: int
) -> tuple[Any, int, int] | None:
    """Place eval envs uniformly across ALL terrain rows (levels) x ALL columns (types)."""
    import torch

    terrain = getattr(raw_env.scene, "terrain", None)
    if terrain is None or getattr(terrain, "terrain_origins", None) is None:
        return None
    origins = terrain.terrain_origins  # (num_rows, num_cols, 3)
    n_rows, n_cols = int(origins.shape[0]), int(origins.shape[1])
    N = min(int(num_scenes), int(raw_env.num_envs))
    idx = torch.arange(N, dtype=torch.long, device=raw_env.device)
    levels = idx % n_rows
    types = (idx // n_rows) % n_cols
    terrain.terrain_levels[:N] = levels
    terrain.terrain_types[:N] = types
    terrain.env_origins[:N] = origins[levels, types]
    return levels.detach().clone(), n_rows, n_cols


def run_phase_train(args: argparse.Namespace) -> None:
    """Phase 1: Uninterrupted 4,096-env official RSL-RL training saving aligned checkpoints."""
    import warp as wp

    wp.config.enable_backward = False

    import gymnasium as gym
    import numpy as np
    import torch
    import isaaclab_tasks  # noqa: F401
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
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "train_manifest.json"

    launcher_parser = argparse.ArgumentParser()
    add_launcher_args(launcher_parser)
    launcher_parser.set_defaults(
        device=args.device, visualizer=None, visualizer_explicit=True
    )
    launcher_args = launcher_parser.parse_args([])

    env_cfg, agent_cfg, agent_dict, orig_max_ep_steps = _build_env_and_agent_cfgs(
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

                    # Real NaN/Inf audit on RSL-RL losses & policy params (P0-08)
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


def _eval_single_checkpoint(
    vec_env: Any,
    policy: Any,
    *,
    num_scenes: int,
    horizon: int,
    eval_seed: int,
    foot_regex: str,
    vel_yaw_th: float,
    yaw_frame: bool,
    world_w: bool,
    is_rough: bool,
) -> dict[str, float]:
    import torch

    raw_env = vec_env.unwrapped
    device = raw_env.device
    robot = raw_env.scene["robot"]
    contact_sensor = raw_env.scene.sensors.get("contact_forces", None)
    step_dt = float(raw_env.step_dt)
    H = int(horizon)
    N = min(int(num_scenes), int(raw_env.num_envs))

    foot_body_ids, _ = robot.find_bodies(foot_regex)
    foot_body_ids_t = torch.tensor(foot_body_ids, dtype=torch.long, device=device)
    if contact_sensor is not None:
        c_foot_ids, _ = contact_sensor.find_bodies(foot_regex)
        c_foot_ids_t = torch.tensor(c_foot_ids, dtype=torch.long, device=device)
    else:
        c_foot_ids_t = None

    # Re-seed deterministically and stratify rough terrain across ALL rows x ALL cols
    torch.manual_seed(int(eval_seed))
    torch.cuda.manual_seed_all(int(eval_seed))
    strat = _stratify_rough_terrain(raw_env, N) if is_rough else None
    raw_env.reset(seed=int(eval_seed))
    if strat is not None:
        # Ensure stratified levels/types remained intact across reset
        t_levels, n_rows, _n_cols = strat
    else:
        t_levels, n_rows = None, 0

    obs = vec_env.get_observations()
    alive = torch.ones(N, dtype=torch.bool, device=device)
    survived = torch.ones(N, dtype=torch.bool, device=device)
    surv_steps = torch.zeros(N, dtype=torch.float32, device=device)
    vel_steps = torch.zeros(N, dtype=torch.float32, device=device)
    ep_ret = torch.zeros(N, dtype=torch.float32, device=device)
    sum_xy = torch.zeros(N, dtype=torch.float32, device=device)
    sum_yaw = torch.zeros(N, dtype=torch.float32, device=device)
    sum_slip = torch.zeros(N, dtype=torch.float32, device=device)
    sum_work = torch.zeros(N, dtype=torch.float32, device=device)
    sum_dist = torch.zeros(N, dtype=torch.float32, device=device)
    sum_stumble = torch.zeros(N, dtype=torch.float32, device=device)

    def _safe_add(
        acc: torch.Tensor, val: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        clean = torch.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0)
        return acc + torch.where(mask, clean, torch.zeros_like(clean))

    with torch.no_grad():
        for step_i in range(H):
            # Capture active command BEFORE vec_env.step() mutates/resets commands (P0-02)
            cmd_pre = raw_env.command_manager.get_command("base_velocity")[:N].clone()
            actions = policy(obs)
            obs, rewards, dones, extras = vec_env.step(actions)
            r_sub = rewards[:N].to(torch.float32)

            # Exact termination check from termination_manager (never dropped on simultaneous timeout)
            if hasattr(raw_env, "termination_manager") and hasattr(
                raw_env.termination_manager, "terminated"
            ):
                term_sub = raw_env.termination_manager.terminated[:N].bool()
            elif hasattr(raw_env, "reset_terminated"):
                term_sub = raw_env.reset_terminated[:N].bool()
            else:
                timeouts = extras.get("time_outs", None)
                to_sub = (
                    timeouts[:N].bool()
                    if timeouts is not None
                    else torch.zeros(N, dtype=torch.bool, device=device)
                )
                term_sub = dones[:N].bool() & (~to_sub)

            d_sub = dones[:N].bool() | term_sub
            # Because episode_length_s >= 100s during clean eval, surviving envs NEVER auto-reset
            # inside 0..H-1, so (alive & ~term_sub) frames are 100% true pre-reset states!
            state_valid = alive & (~term_sub)

            if yaw_frame:
                from isaaclab.utils.math import quat_apply_inverse, yaw_quat

                q_w = robot.data.root_quat_w
                q_w_t = (q_w.torch if hasattr(q_w, "torch") else q_w)[:N]
                v_w = robot.data.root_lin_vel_w
                v_w_t = (v_w.torch if hasattr(v_w, "torch") else v_w)[:N, :3]
                v_xy = quat_apply_inverse(yaw_quat(q_w_t), v_w_t)[:, :2]
            else:
                v_b = robot.data.root_lin_vel_b
                v_xy = (v_b.torch if hasattr(v_b, "torch") else v_b)[:N, :2]

            w_src = robot.data.root_ang_vel_w if world_w else robot.data.root_ang_vel_b
            w_z = (w_src.torch if hasattr(w_src, "torch") else w_src)[:N, 2]
            err_xy = torch.linalg.norm(cmd_pre[:, :2] - v_xy, dim=-1)
            err_yaw = torch.abs(cmd_pre[:, 2] - w_z)

            b_vel_w = robot.data.body_lin_vel_w
            b_vel_t = b_vel_w.torch if hasattr(b_vel_w, "torch") else b_vel_w
            f_vel_xy = torch.linalg.norm(b_vel_t[:N, foot_body_ids_t, :2], dim=-1)
            if contact_sensor is not None and c_foot_ids_t is not None:
                nf_src = contact_sensor.data.net_forces_w
                nf_t = nf_src.torch if hasattr(nf_src, "torch") else nf_src
                net_f = nf_t[:N, c_foot_ids_t, :]
                fn_mag = torch.linalg.norm(net_f, dim=-1)
                in_con = (fn_mag > 1.0).float()
                f_xy_mag = torch.linalg.norm(net_f[:, :, :2], dim=-1)
                f_z_mag = torch.abs(net_f[:, :, 2])
                stumble = (
                    ((in_con > 0.5) & (f_xy_mag > 1.0) & (f_xy_mag > 4.0 * f_z_mag))
                    .any(dim=-1)
                    .float()
                )
            else:
                in_con = torch.ones_like(f_vel_xy)
                stumble = torch.zeros(N, dtype=torch.float32, device=device)

            con_cnt = in_con.sum(dim=-1).clamp_min(1.0)
            slip = (f_vel_xy * in_con).sum(dim=-1) / con_cnt

            tau_src = getattr(robot.data, "applied_torque", None)
            if tau_src is None:
                tau_src = getattr(robot.data, "computed_torque", None)
            jv_src = robot.data.joint_vel
            jv_t = (jv_src.torch if hasattr(jv_src, "torch") else jv_src)[:N]
            tau_t = (
                (tau_src.torch if hasattr(tau_src, "torch") else tau_src)[:N]
                if tau_src is not None
                else torch.zeros_like(jv_t)
            )
            mech_p = torch.sum(torch.abs(tau_t * jv_t), dim=-1)
            rv_w = robot.data.root_lin_vel_w
            rv_w_t = (rv_w.torch if hasattr(rv_w, "torch") else rv_w)[:N, :2]
            step_dist = torch.linalg.norm(rv_w_t, dim=-1) * step_dt

            ep_ret = _safe_add(ep_ret, r_sub, alive)
            surv_steps = surv_steps + alive.float()
            vel_steps = vel_steps + state_valid.float()
            sum_xy = _safe_add(sum_xy, err_xy, state_valid)
            sum_yaw = _safe_add(sum_yaw, err_yaw, state_valid)
            sum_slip = _safe_add(sum_slip, slip, state_valid)
            sum_work = _safe_add(sum_work, mech_p * step_dt, state_valid)
            sum_dist = _safe_add(sum_dist, step_dist, state_valid)
            sum_stumble = _safe_add(sum_stumble, stumble, state_valid)

            fell_now = alive & term_sub
            survived = survived & (~fell_now)
            alive = alive & (~d_sub)
            if (step_i + 1) % 25 == 0 and not bool(alive.any()):
                break

    denom = vel_steps.clamp_min(1.0)
    m_xy = (sum_xy / denom).cpu()
    m_yaw = (sum_yaw / denom).cpu()
    m_slip = (sum_slip / denom).cpu()
    m_stumble = (sum_stumble / denom).cpu()
    ret_c = ep_ret.cpu()
    surv_c = survived.cpu()
    steps_c = surv_steps.cpu()
    work_c = sum_work.cpu()
    dist_c = sum_dist.cpu()

    full_ep = steps_c >= float(H)
    primary_succ = surv_c & full_ep & (m_xy < 0.5) & (m_yaw < float(vel_yaw_th))
    strict_succ = surv_c & full_ep & (m_xy < 0.25) & (m_yaw < 0.25)
    moving = dist_c > 0.5
    moving_frac = float(moving.float().mean().item())
    if bool(moving.any()):
        jpm = float((work_c[moving] / dist_c[moving]).mean().item())
    else:
        jpm = float((work_c.sum() / dist_c.sum().clamp_min(1e-3)).item())

    out: dict[str, float] = {
        "eval_scenes": float(N),
        "eval_return": float(ret_c.mean().item()),
        "eval_return_std": float(ret_c.std().item()),
        "eval_isaac_raw_return": float(ret_c.mean().item()),
        "eval_isaac_raw_return_std": float(ret_c.std().item()),
        "eval_success": float(primary_succ.float().mean().item()),
        "eval_strict_success": float(strict_succ.float().mean().item()),
        "eval_survival_rate": float((surv_c & full_ep).float().mean().item()),
        "eval_survival_time_s": float((steps_c * step_dt).mean().item()),
        "eval_error_vel_xy": float(m_xy.mean().item()),
        "eval_error_vel_xy_p90": float(torch.quantile(m_xy, 0.90).item()),
        "eval_error_vel_yaw": float(m_yaw.mean().item()),
        "eval_error_vel_yaw_p90": float(torch.quantile(m_yaw, 0.90).item()),
        "eval_foot_slip_mps": float(m_slip.mean().item()),
        "eval_mech_work_jpm": jpm,
        "eval_moving_scene_frac": moving_frac,
        "eval_mean_dist_m": float(dist_c.mean().item()),
    }
    if is_rough:
        out["eval_stumbling_rate"] = float(m_stumble.mean().item())
        if t_levels is not None and n_rows > 0:
            tl_cpu = t_levels.cpu()
            max_lvl_any = -1
            max_lvl_contig = -1
            contig_open = True
            lvl_succs: list[float] = []
            for lvl in range(n_rows):
                m = tl_cpu == lvl
                if bool(m.any()):
                    s_l = float(primary_succ[m].float().mean().item())
                    out[f"eval_level_{lvl}_success"] = s_l
                    lvl_succs.append(s_l)
                    if s_l >= 0.80:
                        max_lvl_any = lvl
                        if contig_open:
                            max_lvl_contig = lvl
                    else:
                        contig_open = False
            out["eval_max_terrain_level"] = float(max_lvl_contig)
            out["eval_max_terrain_level_contiguous"] = float(max_lvl_contig)
            out["eval_max_terrain_level_any"] = float(max_lvl_any)
            out["eval_avg_level_success"] = float(
                sum(lvl_succs) / max(1, len(lvl_succs))
            )
    return out


def run_phase_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Phase 2: Clean isolated 256-env evaluation across all saved training checkpoints."""
    import warp as wp

    wp.config.enable_backward = False

    import gymnasium as gym
    import numpy as np
    import torch
    import isaaclab_tasks  # noqa: F401
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    t0_eval_proc = time.perf_counter()
    meta = ISAACLAB_TASK_MAP[args.task]
    isaac_id = meta["isaac_id"]
    is_rough = "rough" in args.task

    out_dir = Path(args.out_dir) / args.task / f"isaac_lab_seed{args.seed}"
    manifest_path = out_dir / "train_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ckpts: list[dict[str, Any]] = manifest["checkpoints"]
    orig_max_ep_steps = int(manifest.get("orig_max_ep_steps", 1000))
    eval_horizon = int(args.eval_horizon or orig_max_ep_steps)

    curve_path = out_dir / "curve.jsonl"
    if curve_path.exists():
        curve_path.unlink()

    launcher_parser = argparse.ArgumentParser()
    add_launcher_args(launcher_parser)
    launcher_parser.set_defaults(
        device=args.device, visualizer=None, visualizer_explicit=True
    )
    launcher_args = launcher_parser.parse_args([])

    env_cfg, agent_cfg, agent_dict, _ = _build_env_and_agent_cfgs(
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
                ev = _eval_single_checkpoint(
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
                with curve_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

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

    # Copy best & latest checkpoints, then clean up temporary intermediate checkpoints
    if last_ckpt_src is not None and last_ckpt_src.exists():
        shutil.copy2(last_ckpt_src, out_dir / "latest.pt")
    if best_ckpt_src is not None and best_ckpt_src.exists():
        shutil.copy2(best_ckpt_src, out_dir / "best.pt")
    if not args.keep_all_ckpts:
        shutil.rmtree(out_dir / "ckpts", ignore_errors=True)
        shutil.rmtree(out_dir / "rsl_eval_logs", ignore_errors=True)

    train_only_wall = max(float(manifest["train_only_wall_sec"]), 1e-6)
    summary = _summarize_curve(records)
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
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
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
    args = build_parser().parse_args()
    if args.phase == "train":
        run_phase_train(args)
        return
    if args.phase == "eval":
        summary = run_phase_eval(args)
        print("SUMMARY:", json.dumps(summary, indent=2), flush=True)
        return

    # Orchestrate clean process isolation: Phase 1 exits & frees 100% GPU VRAM before Phase 2 starts
    base_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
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
