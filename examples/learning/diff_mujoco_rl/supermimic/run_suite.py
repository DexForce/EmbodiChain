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

"""Unified 3-way benchmark runner for all 5 emoPointer/supermimic_manipulation tasks.

Compares on the IDENTICAL ARX5 differentiable MuJoCo environment & OmniReset banks:
  1. ``cg_shac``    : Exact Differentiable MuJoCo + PR #1378 CUDAGraphTruncatedBPTTStrategy
  2. ``supermimic`` : Faithful SuperMimic (8-step open-loop WM + SO(3) + 16-step imagined APG)
  3. ``ppo``        : Black-box PPO baseline (3x+ sample budget)

Logs dual-axis (env_steps, wall_sec, pure_train_sec) curves + per-category OmniReset
success rates on a held-out test reset bank, and saves best checkpoints for 3-way videos.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

from embodichain.learning.rl.algo import APGActorCritic, APGActorCriticCfg, PPO, PPOCfg
from embodichain.learning.rl.buffer import RolloutBuffer
from embodichain.learning.rl.collector import SyncCollector
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.learning.rl.utils import OptimizerCfg

from examples.learning.diff_mujoco_rl.core.cuda_graph_bptt import (
    CUDAGraphTruncatedBPTTStrategy,
)
from examples.learning.diff_mujoco_rl.core.runner import build_actor_critic
from examples.learning.diff_mujoco_rl.supermimic.supermimic_algo import (
    SuperMimicTrainCfg,
    train_supermimic,
)
from examples.learning.diff_mujoco_rl.supermimic.tasks import (
    t1_box_in_bin,
    t2_lemon,
    t3_square,
    t4_mug_hang,
    t5_drawer,
)

TASK_MAP: dict[str, Any] = {
    "box_in_bin": t1_box_in_bin,
    "lemon": t2_lemon,
    "square": t3_square,
    "mug_hang": t4_mug_hang,
    "drawer": t5_drawer,
}


@torch.no_grad()
def evaluate_per_category(
    eval_env: Any,
    policy: torch.nn.Module,
    *,
    obs_normalizer: Any = None,
    seed: int = 10_000,
) -> dict[str, float]:
    """Deterministic held-out evaluation across every OmniReset category."""
    policy.eval()
    K = len(eval_env.RESET_CATEGORIES)
    H = int(eval_env.max_episode_steps)
    B = int(eval_env.num_envs)
    dev = eval_env.device

    cat_succs: list[float] = []
    cat_rets: list[float] = []
    res: dict[str, float] = {}

    for c in range(K):
        eval_env.set_reset_category(c)
        obs, _ = eval_env.reset(seed=seed + c * 31)
        tot_ret = torch.zeros(B, device=dev)
        alive = torch.ones(B, dtype=torch.bool, device=dev)
        succ_ever = torch.zeros(B, dtype=torch.bool, device=dev)

        for _ in range(H):
            obs_in = (
                obs_normalizer.normalize(obs) if obs_normalizer is not None else obs
            )
            td = TensorDict({"obs": obs_in}, batch_size=[B], device=dev)
            action = policy.get_action(td, deterministic=True)["action"].clamp(
                -1.0, 1.0
            )
            obs, reward, terminated, truncated, info = eval_env.step(action)
            tot_ret = tot_ret + torch.where(alive, reward, torch.zeros_like(reward))
            if "success" in info and isinstance(info["success"], torch.Tensor):
                succ_ever = succ_ever | (alive & info["success"].to(torch.bool))
            alive = alive & ~(terminated | truncated)
            if not bool(alive.any()):
                break

        sc = float(succ_ever.float().mean().item())
        rt = float(tot_ret.mean().item())
        cat_succs.append(sc)
        cat_rets.append(rt)
        res[f"cat{c}_success"] = round(sc, 4)
        res[f"cat{c}_return"] = round(rt, 2)

    eval_env.set_reset_category(None)
    res["eval_success"] = round(float(np.mean(cat_succs)), 4)
    res["eval_return"] = round(float(np.mean(cat_rets)), 2)
    policy.train()
    return res


def _save_ckpt(
    path: Path,
    *,
    algo: str,
    task: str,
    policy_state: dict[str, Any],
    obs_norm_state: dict[str, Any] | None,
    metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "algo": algo,
            "task": task,
            "policy": policy_state,
            "obs_norm": obs_norm_state,
            "metrics": metrics,
        },
        path,
    )


def _snap_state_dict(mod: torch.nn.Module | None) -> dict[str, Any] | None:
    if mod is None:
        return None
    return {
        k: (
            v.detach().cpu().clone()
            if isinstance(v, torch.Tensor)
            else copy.deepcopy(v)
        )
        for k, v in mod.state_dict().items()
    }


def run_cg_shac(
    task_name: str,
    mod: Any,
    *,
    out_dir: Path,
    num_envs: int,
    total_steps: int,
    eval_interval: int,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda:0")
    spec = dict(mod.TASK_SPEC)
    horizon = int(spec.get("horizon", 16))
    hidden = tuple(spec.get("hidden", (256, 256, 128)))
    actor_lr = 3.5e-4
    critic_lr = 1.5e-3

    env = mod.make_env(
        num_envs=num_envs, precision_mode="fp32_refined", seed=seed, bank_seed=seed
    )
    eval_env = mod.make_env(
        num_envs=32, precision_mode="fp32", seed=seed + 1000, bank_seed=seed + 7777
    )

    policy = build_actor_critic(
        env.obs_dim,
        env.action_dim,
        device,
        hidden=hidden,
        initial_std=0.25,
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
            critic_epochs=6,
            critic_minibatches=4,
            ent_coef=0.0,
            normalize_return=True,
            update_critic_normalization=False,
            skip_nonfinite_updates=True,
        ),
        policy,
    )
    strategy = CUDAGraphTruncatedBPTTStrategy(
        warmup_steps=2,
        capture_critic_update=True,
        use_fused_warp_fk=True,
        track_episode_stats=False,
    )
    trainer = DifferentiableTrainer(
        cfg=DifferentiableTrainerCfg(
            segment_length=horizon,
            update_horizon=horizon,
            rollout_mode="cuda_graph_shac",
            deterministic_actions=False,
            clip_actions_to_space=True,
            action_adjoint_max_norm=2.0,
            normalize_observations=True,
            use_wandb=False,
        ),
        env=env,
        policy=policy,
        algorithm=algo,
        bptt_strategy=strategy,
    )

    # Warmup kernels before timer
    env.reset(seed=seed)
    aw = torch.zeros((num_envs, env.action_dim), device=device, requires_grad=True)
    _, rw, _, _, _ = env.step(aw)
    rw.mean().backward()
    env.detach_state()
    trainer.collector.reset(seed=seed)

    log_path = out_dir / task_name / f"cg_shac_seed{seed}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_path.unlink()

    records: list[dict[str, Any]] = []

    def _log(rec: dict[str, Any]) -> None:
        records.append(rec)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        cats_str = "/".join(
            f"{rec[f'cat{c}_success']*100:3.0f}"
            for c in range(len(eval_env.RESET_CATEGORIES))
        )
        print(
            f"[{task_name:10s}][CG-SHAC] steps={rec['env_steps']:7d} "
            f"train={rec['pure_train_sec']:5.1f}s wall={rec['wall_sec']:5.1f}s "
            f"ret={rec['eval_return']:6.1f} succ={rec['eval_success']*100:5.1f}% [{cats_str}]",
            flush=True,
        )

    ev0 = evaluate_per_category(
        eval_env, policy, obs_normalizer=trainer.observation_normalizer
    )
    _log({"env_steps": 0, "wall_sec": 0.0, "pure_train_sec": 0.0, "update": 0, **ev0})

    est_upds = max(1, math.ceil(total_steps / (horizon * num_envs)))
    a_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        algo.optimizer, T_max=est_upds, eta_min=actor_lr * 0.08
    )
    c_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        algo.critic_optimizer, T_max=est_upds, eta_min=critic_lr * 0.1
    )

    best_score = -1e18
    best_pol = _snap_state_dict(policy)
    best_norm = _snap_state_dict(trainer.observation_normalizer)
    best_rec = records[0]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pure_train_sec = 0.0
    env_steps = 0
    upd = 0
    next_eval = eval_interval

    while env_steps < total_steps:
        torch.cuda.synchronize()
        ts = time.perf_counter()
        collected, m = strategy.run_update(trainer)
        a_sched.step()
        c_sched.step()
        torch.cuda.synchronize()
        pure_train_sec += time.perf_counter() - ts
        upd += 1
        env_steps += collected * num_envs

        if env_steps >= next_eval or env_steps >= total_steps:
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            ev = evaluate_per_category(
                eval_env, policy, obs_normalizer=trainer.observation_normalizer
            )
            rec = {
                "env_steps": int(env_steps),
                "wall_sec": round(wall, 3),
                "pure_train_sec": round(pure_train_sec, 3),
                "update": upd,
                "skipped": float(m.get("skipped_update", 0.0)),
                **ev,
            }
            _log(rec)
            score = ev["eval_return"] + 300.0 * ev["eval_success"]
            if score > best_score:
                best_score = score
                best_pol = _snap_state_dict(policy)
                best_norm = _snap_state_dict(trainer.observation_normalizer)
                best_rec = rec
            next_eval += eval_interval

    _save_ckpt(
        out_dir / task_name / f"cg_shac_seed{seed}_best.pt",
        algo="cg_shac",
        task=task_name,
        policy_state=best_pol,
        obs_norm_state=best_norm,
        metrics=best_rec,
    )
    strategy.reset_graph()
    env.close()
    eval_env.close()
    del env, eval_env, policy, algo, strategy, trainer
    gc.collect()
    torch.cuda.empty_cache()
    return best_rec


def run_supermimic(
    task_name: str,
    mod: Any,
    *,
    out_dir: Path,
    num_envs: int,
    total_steps: int,
    eval_interval: int,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    spec = dict(mod.TASK_SPEC)
    hidden = tuple(spec.get("hidden", (256, 256, 128)))

    env = mod.make_env(
        num_envs=num_envs, precision_mode="fp32", seed=seed, bank_seed=seed
    )
    eval_env = mod.make_env(
        num_envs=32, precision_mode="fp32", seed=seed + 1000, bank_seed=seed + 7777
    )

    log_path = out_dir / task_name / f"supermimic_seed{seed}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_path.unlink()

    def _log(rec: dict[str, Any]) -> None:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        cats_str = "/".join(
            f"{rec[f'cat{c}_success']*100:3.0f}"
            for c in range(len(eval_env.RESET_CATEGORIES))
        )
        print(
            f"[{task_name:10s}][SUPERMM] steps={rec['env_steps']:7d} "
            f"train={rec['pure_train_sec']:5.1f}s wall={rec['wall_sec']:5.1f}s "
            f"ret={rec['eval_return']:6.1f} succ={rec['eval_success']*100:5.1f}% [{cats_str}]",
            flush=True,
        )

    sm_cfg = SuperMimicTrainCfg(
        total_steps=total_steps,
        eval_interval_steps=eval_interval,
        collect_steps_per_iter=16,
        wm_window=8,
        horizon=16,
        wm_batch_size=256,
        wm_updates_per_iter=3,
        wm_warmup_fraction=0.10,
        policy_batch_size=256,
        policy_updates_per_iter=1,
        reset_start_fraction=0.25,
        wm_hidden=(512, 512, 512, 512),
        policy_hidden=hidden,
        critic_hidden=hidden,
        wm_lr=3e-4,
        actor_lr=3e-4,
        critic_lr=1e-3,
        critic_epochs=4,
        action_noise=0.15,
        seed=seed,
    )
    actor, records, _ = train_supermimic(
        env,
        eval_fn=lambda pol: evaluate_per_category(eval_env, pol, obs_normalizer=None),
        cfg=sm_cfg,
        log_fn=_log,
    )
    best_rec = max(records, key=lambda r: r["eval_return"] + 300.0 * r["eval_success"])
    _save_ckpt(
        out_dir / task_name / f"supermimic_seed{seed}_best.pt",
        algo="supermimic",
        task=task_name,
        policy_state=_snap_state_dict(actor),
        obs_norm_state=None,
        metrics=best_rec,
    )
    env.close()
    eval_env.close()
    del env, eval_env, actor
    gc.collect()
    torch.cuda.empty_cache()
    return best_rec


def run_ppo(
    task_name: str,
    mod: Any,
    *,
    out_dir: Path,
    num_envs: int,
    total_steps: int,
    eval_interval: int,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda:0")
    spec = dict(mod.TASK_SPEC)
    hidden = tuple(spec.get("hidden", (256, 256, 128)))
    rollout_steps = 32
    minibatches = 4

    env = mod.make_env(
        num_envs=num_envs, precision_mode="fp32", seed=seed, bank_seed=seed
    )
    eval_env = mod.make_env(
        num_envs=32, precision_mode="fp32", seed=seed + 1000, bank_seed=seed + 7777
    )

    policy = build_actor_critic(
        env.obs_dim,
        env.action_dim,
        device,
        hidden=hidden,
        initial_std=0.6,
        actor_obs_norm=True,
        critic_obs_norm=True,
    )
    batch_total = num_envs * rollout_steps
    mb_size = max(64, batch_total // minibatches)
    algo = PPO(
        PPOCfg(
            device=str(device),
            optimizer=OptimizerCfg(
                name="adam", learning_rate=float(spec.get("ppo_lr", 3e-4))
            ),
            batch_size=mb_size,
            gamma=0.99,
            gae_lambda=0.95,
            n_epochs=5,
            clip_coef=0.2,
            ent_coef=0.005,
            vf_coef=0.5,
            max_grad_norm=1.0,
            use_clipped_value_loss=True,
            schedule="adaptive",
            desired_kl=0.015,
            minimum_learning_rate=1e-5,
            maximum_learning_rate=3e-3,
            num_mini_batches=minibatches,
        ),
        policy,
    )
    buffer = RolloutBuffer(
        num_envs=num_envs,
        rollout_len=rollout_steps,
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        device=device,
        distribution_param_dim=policy.distribution_param_dim,
    )
    collector = SyncCollector(
        env=env, policy=policy, device=device, bootstrap_timeouts=True
    )

    log_path = out_dir / task_name / f"ppo_seed{seed}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_path.unlink()

    records: list[dict[str, Any]] = []

    def _log(rec: dict[str, Any]) -> None:
        records.append(rec)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        cats_str = "/".join(
            f"{rec[f'cat{c}_success']*100:3.0f}"
            for c in range(len(eval_env.RESET_CATEGORIES))
        )
        print(
            f"[{task_name:10s}][PPO    ] steps={rec['env_steps']:7d} "
            f"train={rec['pure_train_sec']:5.1f}s wall={rec['wall_sec']:5.1f}s "
            f"ret={rec['eval_return']:6.1f} succ={rec['eval_success']*100:5.1f}% [{cats_str}]",
            flush=True,
        )

    ev0 = evaluate_per_category(eval_env, policy, obs_normalizer=None)
    _log({"env_steps": 0, "wall_sec": 0.0, "pure_train_sec": 0.0, "update": 0, **ev0})

    best_score = -1e18
    best_pol = _snap_state_dict(policy)
    best_rec = records[0]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pure_train_sec = 0.0
    env_steps = 0
    upd = 0
    next_eval = eval_interval

    while env_steps < total_steps:
        torch.cuda.synchronize()
        ts = time.perf_counter()
        rollout = buffer.start_rollout()
        rollout = collector.collect(num_steps=rollout_steps, rollout=rollout)
        buffer.add(rollout)
        algo.update(buffer.get(flatten=False))
        torch.cuda.synchronize()
        pure_train_sec += time.perf_counter() - ts
        upd += 1
        env_steps += batch_total

        if env_steps >= next_eval or env_steps >= total_steps:
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            ev = evaluate_per_category(eval_env, policy, obs_normalizer=None)
            rec = {
                "env_steps": int(env_steps),
                "wall_sec": round(wall, 3),
                "pure_train_sec": round(pure_train_sec, 3),
                "update": upd,
                **ev,
            }
            _log(rec)
            score = ev["eval_return"] + 300.0 * ev["eval_success"]
            if score > best_score:
                best_score = score
                best_pol = _snap_state_dict(policy)
                best_rec = rec
            next_eval += eval_interval

    _save_ckpt(
        out_dir / task_name / f"ppo_seed{seed}_best.pt",
        algo="ppo",
        task=task_name,
        policy_state=best_pol,
        obs_norm_state=None,
        metrics=best_rec,
    )
    env.close()
    eval_env.close()
    del env, eval_env, policy, algo, buffer, collector
    gc.collect()
    torch.cuda.empty_cache()
    return best_rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tasks", type=str, default="box_in_bin,lemon,square,mug_hang,drawer"
    )
    parser.add_argument("--algos", type=str, default="cg_shac,supermimic,ppo")
    parser.add_argument("--seeds", type=str, default="0")
    parser.add_argument("--cg-steps", type=int, default=600_000)
    parser.add_argument("--sm-steps", type=int, default=600_000)
    parser.add_argument("--ppo-steps", type=int, default=1_800_000)
    parser.add_argument("--cg-envs", type=int, default=64)
    parser.add_argument("--sm-envs", type=int, default=128)
    parser.add_argument("--ppo-envs", type=int, default=256)
    parser.add_argument("--out-dir", type=str, default="outputs/supermimic_bench")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    algos = [a.strip() for a in args.algos.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    summary_path = out_dir / "suite_summary.json"
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {}
    )

    for t in tasks:
        mod = TASK_MAP[t]
        summary.setdefault(t, {})
        for algo in algos:
            for s in seeds:
                print(
                    f"\n================ {t} | {algo.upper()} | seed={s} ================",
                    flush=True,
                )
                if algo == "cg_shac":
                    rec = run_cg_shac(
                        t,
                        mod,
                        out_dir=out_dir,
                        num_envs=args.cg_envs,
                        total_steps=args.cg_steps,
                        eval_interval=50_000,
                        seed=s,
                    )
                elif algo == "supermimic":
                    rec = run_supermimic(
                        t,
                        mod,
                        out_dir=out_dir,
                        num_envs=args.sm_envs,
                        total_steps=args.sm_steps,
                        eval_interval=50_000,
                        seed=s,
                    )
                elif algo == "ppo":
                    rec = run_ppo(
                        t,
                        mod,
                        out_dir=out_dir,
                        num_envs=args.ppo_envs,
                        total_steps=args.ppo_steps,
                        eval_interval=150_000,
                        seed=s,
                    )
                else:
                    raise ValueError(algo)
                summary[t][f"{algo}_s{s}"] = rec
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== ALL REQUESTED BENCHMARKS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
