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
"""Unified CLI benchmark trainer for APG, SHAC, CG-SHAC, AHAC, PPO, and SuperMimic.

Enforces identical physics, tasks, observations, actions, resets, DR, policy
architecture, and 256-scene held-out evaluation across all methods.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from embodichain.learning.rl.algo import (
    APG,
    APGActorCritic,
    APGActorCriticCfg,
    APGCfg,
    PPO,
    PPOCfg,
)
from embodichain.learning.rl.bptt import (
    AdaptiveTruncatedBPTTStrategy,
    CheckpointedBPTTStrategy,
    TruncatedBPTTStrategy,
)
from embodichain.learning.rl.buffer import RolloutBuffer
from embodichain.learning.rl.collector import SyncCollector
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.learning.rl.policies import ActorCritic, ActorOnly
from embodichain.learning.rl.utils import OptimizerCfg

from ..config import resolve_train_defaults
from ..envs.env import IsaacVelocityDiffEnv
from ..envs.robots import get_task_spec, list_tasks
from ..evaluation.metrics import evaluate_velocity_policy, summarize_learning_curve


def build_loco_mlp(
    in_dim: int,
    out_dim: int,
    hidden: tuple[int, ...],
    *,
    last_scale: float = 0.05,
    activation: type[nn.Module] = nn.ELU,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        layers.append(activation())
        d = h
    head = nn.Linear(d, out_dim)
    nn.init.orthogonal_(head.weight, gain=last_scale)
    nn.init.zeros_(head.bias)
    layers.append(head)
    return nn.Sequential(*layers)


def build_loco_actor_critic(
    obs_dim: int,
    act_dim: int,
    device: torch.device,
    *,
    hidden: tuple[int, ...],
    initial_std: float = 1.0,
    actor_obs_norm: bool = True,
    critic_obs_norm: bool = True,
) -> ActorCritic:
    actor = build_loco_mlp(obs_dim, act_dim, hidden, last_scale=0.05)
    critic = build_loco_mlp(obs_dim, 1, hidden, last_scale=1.0)
    return ActorCritic(
        obs_dim=obs_dim,
        action_dim=act_dim,
        device=device,
        actor=actor,
        critic=critic,
        actor_obs_normalization=actor_obs_norm,
        critic_obs_normalization=critic_obs_norm,
        initial_action_std=initial_std,
        action_std_range=(0.05, 2.0),
    ).to(device)


def build_loco_actor_only(
    obs_dim: int,
    act_dim: int,
    device: torch.device,
    *,
    hidden: tuple[int, ...],
    initial_std: float = 0.2,
) -> ActorOnly:
    actor = build_loco_mlp(obs_dim, act_dim, hidden, last_scale=0.05)
    pol = ActorOnly(
        obs_dim=obs_dim,
        action_dim=act_dim,
        device=device,
        actor=actor,
    ).to(device)
    if hasattr(pol, "log_std") and isinstance(pol.log_std, nn.Parameter):
        with torch.no_grad():
            pol.log_std.fill_(math.log(initial_std))
    return pol


def save_portable_checkpoint(
    path: Path,
    *,
    task_id: str,
    method: str,
    seed: int,
    env: IsaacVelocityDiffEnv,
    policy: nn.Module,
    obs_normalizer: Any,
    env_steps: int,
    wall_sec: float,
    eval_metrics: dict[str, float],
) -> None:
    """Save compact portable checkpoint (< 2 MB) for robustness & Isaac Lab fidelity eval."""
    norm_state: dict[str, Any] | None = None
    if obs_normalizer is not None:
        # Exact parity with EmbodiChain normalization.py:133: (obs - mean) / (var.sqrt() + eps)
        eps_n = float(getattr(obs_normalizer, "epsilon", 1e-8))
        mean_cpu = obs_normalizer.mean.detach().cpu().reshape(-1)
        var_cpu = obs_normalizer.var.detach().cpu().reshape(-1)
        std_cpu = torch.sqrt(var_cpu.clamp_min(0.0)) + eps_n
        mask_attr = getattr(obs_normalizer, "normalize_mask", None)
        norm_state = {
            "mean": mean_cpu,
            "var": var_cpu,
            "std": std_cpu,
            "eps": eps_n,
            "eps_mode": "outside_sqrt",
            "normalize_mask": (
                mask_attr.detach().cpu().reshape(-1)
                if isinstance(mask_attr, torch.Tensor)
                else None
            ),
        }
    elif hasattr(policy, "obs_norm") and hasattr(policy.obs_norm, "mean"):
        eps_n = float(getattr(policy.obs_norm, "eps", 1e-2))
        mean_cpu = policy.obs_norm.mean.detach().cpu().reshape(-1)
        var_cpu = policy.obs_norm.var.detach().cpu().reshape(-1)
        norm_state = {
            "mean": mean_cpu,
            "var": var_cpu,
            "std": torch.sqrt(var_cpu + eps_n * eps_n),
            "eps": eps_n * eps_n,
            "eps_mode": "inside_sqrt",
        }
    elif getattr(policy, "actor_obs_normalizer", None) is not None:
        an = policy.actor_obs_normalizer
        if hasattr(an, "mean") and hasattr(an, "scale"):
            norm_state = {
                "mean": an.mean.detach().cpu().reshape(-1),
                "std": an.scale.detach().cpu().reshape(-1),
            }
        elif hasattr(an, "mean") and hasattr(an, "var"):
            eps_n = float(getattr(an, "epsilon", getattr(an, "eps", 1e-8)))
            mean_cpu = an.mean.detach().cpu().reshape(-1)
            var_cpu = an.var.detach().cpu().reshape(-1)
            norm_state = {
                "mean": mean_cpu,
                "var": var_cpu,
                "std": torch.sqrt(var_cpu.clamp_min(0.0)) + eps_n,
                "eps": eps_n,
                "eps_mode": "outside_sqrt",
            }

    payload = {
        "task_id": task_id,
        "method": method,
        "seed": seed,
        "env_steps": int(env_steps),
        "wall_sec": float(wall_sec),
        "obs_dim": int(env.obs_dim),
        "action_dim": int(env.action_dim),
        "joint_names": list(env.joint_names),
        "default_joint_pos": env._q_default.detach().cpu().tolist(),
        "action_scale": float(env.spec.action_scale),
        "action_clip": float(env.spec.action_clip),
        "action_tanh_bound": getattr(policy, "action_tanh_bound", None),
        "policy_hidden": list(env.spec.policy_hidden),
        "policy_class": type(policy).__name__,
        "policy_state_dict": {
            k: v.detach().cpu() for k, v in policy.state_dict().items()
        },
        "obs_normalizer": norm_state,
        "eval_metrics": dict(eval_metrics),
    }
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    t0_process = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    spec = get_task_spec(args.task)
    total_steps = int(args.total_steps or spec.default_total_steps)
    eval_interval = int(args.eval_interval or spec.default_eval_interval_steps)
    eval_envs = min(int(args.eval_scenes), int(args.eval_batch_size))

    run_dirname = (
        str(args.run_name) if args.run_name else f"{args.method}_seed{args.seed}"
    )
    out_dir = Path(args.out_dir) / args.task / run_dirname
    out_dir.mkdir(parents=True, exist_ok=True)
    curve_path = out_dir / "curve.jsonl"
    if curve_path.exists():
        curve_path.unlink()

    env: IsaacVelocityDiffEnv | None = None
    eval_env: IsaacVelocityDiffEnv | None = None
    records: list[dict[str, Any]] = []
    best_score = (-1.0, -1e18)
    eval_wall_total = 0.0
    t_setup_done = 0.0

    # Dual early-stopping tracker (Spec v1.0 §5.2)
    stop_reason = "budget_reached"
    status = "completed"
    conv_streak = 0
    conv_reached_steps: int | None = None
    should_stop_flag = False
    skipped_updates = 0
    critic_skipped_updates = 0
    nan_count = 0
    oom_count = 0
    crash_msg: str | None = None

    def _check_early_stop(env_steps: int, ev: dict[str, float]) -> bool:
        nonlocal stop_reason, conv_streak, conv_reached_steps, should_stop_flag
        if args.no_early_stop or env_steps <= 0:
            return False
        succ = float(ev.get("eval_success", 0.0))
        if succ >= float(args.early_stop_success_th):
            conv_streak += 1
            if conv_streak >= 3 and conv_reached_steps is None:
                conv_reached_steps = int(env_steps)
        else:
            conv_streak = 0

        # 1. Converged + steady-state confirmation window (+10.5M steps)
        if (
            conv_reached_steps is not None
            and args.early_stop_converged_extra > 0
            and (env_steps - conv_reached_steps) >= int(args.early_stop_converged_extra)
        ):
            stop_reason = "converged_plus_10m"
            should_stop_flag = True
            return True

        # 2. Non-convergent plateau early-stop
        win = int(args.early_stop_nonconv_window)
        if (
            conv_reached_steps is None
            and args.early_stop_nonconv_min_steps > 0
            and env_steps >= int(args.early_stop_nonconv_min_steps)
            and len(records) >= win + 1
        ):
            recent = records[-win:]
            all_low_succ = all(float(r.get("eval_success", 0.0)) < 0.05 for r in recent)
            ret_delta = float(recent[-1].get("eval_return", 0.0)) - float(
                recent[0].get("eval_return", 0.0)
            )
            all_low_surv = all(
                float(r.get("eval_survival_rate", 0.0)) < 0.10 for r in recent
            )
            if all_low_succ and (ret_delta < 1.0 or all_low_surv):
                stop_reason = "early_stop_non_convergent"
                should_stop_flag = True
                return True
        return False

    def _do_eval(
        policy: nn.Module,
        obs_norm: Any,
        env_steps: int,
        wall_sec: float,
        update: int,
        extra: dict[str, Any],
    ) -> dict[str, float]:
        nonlocal best_score, eval_wall_total
        assert env is not None and eval_env is not None
        t_ev0 = time.perf_counter()
        ev = evaluate_velocity_policy(
            eval_env,
            policy,
            obs_normalizer=obs_norm,
            num_scenes=args.eval_scenes,
            eval_seed=args.eval_seed,
        )
        t_ev = time.perf_counter() - t_ev0
        eval_wall_total += t_ev
        wall_now = time.perf_counter() - t0_process
        train_wall_now = max(wall_now - eval_wall_total - t_setup_done, 0.0)
        rec = {
            "task": args.task,
            "method": args.method,
            "seed": args.seed,
            "env_steps": int(env_steps),
            "wall_sec": round(float(wall_now), 3),
            "train_wall_sec": round(float(train_wall_now), 3),
            "update": int(update),
            **extra,
            **ev,
        }
        records.append(rec)
        with curve_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        save_portable_checkpoint(
            out_dir / "latest.pt",
            task_id=args.task,
            method=args.method,
            seed=args.seed,
            env=env,
            policy=policy,
            obs_normalizer=obs_norm,
            env_steps=env_steps,
            wall_sec=rec["wall_sec"],
            eval_metrics=ev,
        )
        score = (ev["eval_success"], ev["eval_return"])
        if score > best_score:
            best_score = score
            save_portable_checkpoint(
                out_dir / "best.pt",
                task_id=args.task,
                method=args.method,
                seed=args.seed,
                env=env,
                policy=policy,
                obs_normalizer=obs_norm,
                env_steps=env_steps,
                wall_sec=rec["wall_sec"],
                eval_metrics=ev,
            )
        print(
            f"[{args.task}][{args.method.upper()} s={args.seed} {args.reward_mode}] "
            f"steps={env_steps:9d} t={rec['wall_sec']:7.1f}s "
            f"succ={ev['eval_success']*100:5.1f}% strict={ev['eval_strict_success']*100:5.1f}% "
            f"surv={ev['eval_survival_rate']*100:5.1f}% ret={ev['eval_return']:7.2f} "
            f"raw={ev.get('eval_isaac_raw_return', ev['eval_return']):7.2f} "
            f"slip={ev['eval_foot_slip_mps']:.3f} cslip={ev.get('eval_contact_slip_mps', ev['eval_foot_slip_mps']):.3f} "
            f"exy={ev['eval_error_vel_xy']:.3f}",
            flush=True,
        )
        _check_early_stop(env_steps, ev)
        return ev

    try:
        use_branchless_ckpt = args.method == "apg" and args.apg_mode == "checkpointed"
        env = IsaacVelocityDiffEnv(
            args.task,
            num_envs=args.num_envs,
            precision_mode=args.precision,
            device=device,
            seed=args.seed,
            enable_dr=not args.no_dr,
            enable_obs_noise=not args.no_dr,
            enable_push=not args.no_dr,
            enable_physics_dr=bool(args.enable_physics_dr),
            deterministic=bool(args.deterministic),
            enable_multiccd=bool(args.enable_multiccd),
            reward_mode=args.reward_mode,
            eval_mode=False,
            max_episode_steps=args.max_episode_steps,
            vel_shaping_weight=args.vel_shaping_weight,
            force_branchless_step=use_branchless_ckpt,
        )
        eval_env = IsaacVelocityDiffEnv(
            args.task,
            num_envs=eval_envs,
            precision_mode="fp32",
            device=device,
            seed=args.seed + 10_000,
            enable_dr=True,
            enable_obs_noise=False,
            enable_push=False,
            enable_physics_dr=False,
            deterministic=False,
            enable_multiccd=bool(args.enable_multiccd),
            reward_mode=args.reward_mode,
            eval_mode=True,
            max_episode_steps=args.max_episode_steps,
        )
        t_setup_done = time.perf_counter() - t0_process

        if args.method == "ppo":
            policy = build_loco_actor_critic(
                env.obs_dim,
                env.action_dim,
                device,
                hidden=spec.policy_hidden,
                initial_std=1.0,
                actor_obs_norm=True,
                critic_obs_norm=True,
            )
            rollout_steps = int(args.ppo_horizon)
            batch_total = env.num_envs * rollout_steps
            mb_size = max(64, batch_total // int(args.ppo_minibatches))
            ppo_cfg = PPOCfg(
                device=str(device),
                optimizer=OptimizerCfg(name="adam", learning_rate=args.ppo_lr),
                batch_size=mb_size,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                n_epochs=args.ppo_epochs,
                clip_coef=0.2,
                ent_coef=args.ppo_ent_coef,
                vf_coef=1.0,
                max_grad_norm=1.0,
                use_clipped_value_loss=True,
                schedule="adaptive",
                desired_kl=args.ppo_desired_kl,
                minimum_learning_rate=1e-5,
                maximum_learning_rate=1e-2,
                num_mini_batches=args.ppo_minibatches,
            )
            algo = PPO(ppo_cfg, policy)
            buffer = RolloutBuffer(
                num_envs=env.num_envs,
                rollout_len=rollout_steps,
                obs_dim=env.obs_dim,
                action_dim=env.action_dim,
                device=device,
                distribution_param_dim=policy.distribution_param_dim,
            )
            collector = SyncCollector(
                env=env, policy=policy, device=device, bootstrap_timeouts=True
            )
            _do_eval(policy, None, 0, time.perf_counter() - t0_process, 0, {})
            env_steps = 0
            next_eval = eval_interval
            upd = 0
            while env_steps < total_steps:
                rollout = buffer.start_rollout()
                rollout = collector.collect(num_steps=rollout_steps, rollout=rollout)
                buffer.add(rollout)
                train_m = algo.update(buffer.get(flatten=False))
                upd += 1
                env_steps += batch_total
                actor_l = float(train_m.get("actor_loss", 0.0))
                value_l = float(train_m.get("value_loss", 0.0))
                all_fin = all(
                    math.isfinite(float(v))
                    for v in train_m.values()
                    if isinstance(v, (int, float))
                )
                params_fin = all(
                    bool(torch.isfinite(p).all()) for p in policy.parameters()
                )
                if not (all_fin and params_fin):
                    nan_count += 1
                if env_steps >= next_eval or env_steps >= total_steps:
                    torch.cuda.synchronize()
                    _do_eval(
                        policy,
                        None,
                        env_steps,
                        time.perf_counter() - t0_process,
                        upd,
                        {
                            "actor_loss": actor_l,
                            "value_loss": value_l,
                            "train_loss": actor_l + value_l,
                        },
                    )
                    next_eval += eval_interval
                    if should_stop_flag:
                        print(
                            f"[{args.task}][PPO] Early stop: {stop_reason} at {env_steps}",
                            flush=True,
                        )
                        break

        elif args.method == "supermimic":
            from .supermimic import SuperMimicLocoCfg, train_supermimic_loco

            sm_cfg = SuperMimicLocoCfg(
                wm_hidden=(512, 512, 512),
                buffer_capacity_steps=args.sm_buffer_steps,
                collect_steps_per_iter=args.sm_collect_steps,
                warmup_collect_steps=args.sm_warmup_steps,
                wm_warmup_fraction=args.sm_wm_warmup_frac,
                wm_window=args.sm_wm_window,
                wm_batch_size=args.sm_wm_batch,
                wm_updates_per_iter=args.sm_wm_updates,
                wm_lr=args.sm_wm_lr,
                wm_error_floor=args.sm_error_floor,
                imagine_batch_size=args.sm_imagine_batch,
                imagine_horizon=args.horizon,
                policy_updates_per_iter=args.sm_policy_updates,
                actor_lr=args.sm_actor_lr,
                critic_lr=args.sm_critic_lr,
                fit_real_values=not args.sm_no_fit_real_values,
                action_tanh_bound=args.sm_action_bound,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
            )
            _, sm_tel = train_supermimic_loco(
                env,
                eval_env,
                total_steps=total_steps,
                eval_interval_steps=eval_interval,
                eval_scenes=args.eval_scenes,
                seed=args.seed,
                cfg=sm_cfg,
                eval_callback=_do_eval,
                t0_wall=t0_process,
                should_stop_fn=lambda: should_stop_flag,
            )
            skipped_updates += int(sm_tel.get("skipped_updates", 0))
            nan_count += int(sm_tel.get("nan_count", 0))

        else:
            # Differentiable physics RL: apg | shac | cg_shac | ahac
            if args.method == "apg":
                # Default pure APG uses continuous-state TruncatedBPTTStrategy (CUDA Graph)
                # matching CG-SHAC (H=16, init_std=0.3, stochastic exploration) so the ONLY variable
                # isolated is removal of the Critic; --apg-mode checkpointed preserves episodic replay.
                is_ckpt_apg = args.apg_mode == "checkpointed"
                policy = build_loco_actor_only(
                    env.obs_dim,
                    env.action_dim,
                    device,
                    hidden=spec.policy_hidden,
                    initial_std=(
                        args.apg_init_std if is_ckpt_apg else args.shac_init_std
                    ),
                )
                algo = APG(
                    APGCfg(
                        device=str(device),
                        optimizer=OptimizerCfg(
                            name="adam", learning_rate=args.actor_lr
                        ),
                        gamma=args.gamma,
                        max_grad_norm=1.0,
                        ent_coef=args.shac_ent_coef,
                        skip_nonfinite_updates=True,
                    ),
                    policy,
                )
                if is_ckpt_apg:
                    strategy = CheckpointedBPTTStrategy()
                    rollout_mode = "checkpointed_bptt"
                    seg_len = int(args.horizon)
                    upd_horizon = int(args.apg_update_horizon or (args.horizon * 2))
                    use_cg = False
                    det_actions = True
                else:
                    strategy = TruncatedBPTTStrategy(
                        use_cuda_graph=True,
                        warmup_steps=2,
                        capture_critic_update=False,
                    )
                    rollout_mode = "segmented"
                    seg_len = int(args.horizon)
                    upd_horizon = int(args.horizon)
                    use_cg = True
                    det_actions = False
            else:
                det_actions = False
                policy = build_loco_actor_critic(
                    env.obs_dim,
                    env.action_dim,
                    device,
                    hidden=spec.policy_hidden,
                    initial_std=args.shac_init_std,
                    actor_obs_norm=False,
                    critic_obs_norm=False,
                )
                algo = APGActorCritic(
                    APGActorCriticCfg(
                        device=str(device),
                        optimizer=OptimizerCfg(
                            name="adam", learning_rate=args.actor_lr
                        ),
                        critic_optimizer=OptimizerCfg(
                            name="adam", learning_rate=args.critic_lr
                        ),
                        gamma=args.gamma,
                        gae_lambda=args.gae_lambda,
                        max_grad_norm=1.0,
                        critic_max_grad_norm=1.0,
                        critic_epochs=args.shac_critic_epochs,
                        critic_minibatches=args.shac_critic_minibatches,
                        ent_coef=args.shac_ent_coef,
                        normalize_return=True,
                        update_critic_normalization=False,
                        skip_nonfinite_updates=True,
                    ),
                    policy,
                )
                seg_len = int(args.horizon)
                upd_horizon = int(args.horizon)
                if args.method == "shac":
                    strategy = TruncatedBPTTStrategy()
                    rollout_mode = "segmented"
                    use_cg = False
                elif args.method == "cg_shac":
                    # Upstream EmbodiChain TruncatedBPTTStrategy CUDA Graph mode
                    strategy = TruncatedBPTTStrategy(
                        use_cuda_graph=True,
                        warmup_steps=2,
                        capture_critic_update=True,
                    )
                    rollout_mode = "segmented"
                    use_cg = True
                elif args.method == "cg_nablapo":
                    # Local benchmark NablaPO-inspired strategy built on EmbodiChain's CUDA Graph runner
                    # (median-relative adjoint clip + RMS action targets [optionally cosine-annealed] + K-step MSE)
                    from .nablapo import CUDAGraphNablaPOStrategy

                    est_upds_nabla = max(
                        1, math.ceil(total_steps / (upd_horizon * env.num_envs))
                    )
                    strategy = CUDAGraphNablaPOStrategy(
                        median_kappa=args.nabla_kappa,
                        target_step_rms=args.nabla_step_rms,
                        target_step_rms_final=args.nabla_step_rms_final,
                        anneal_start_frac=args.nabla_anneal_start_frac,
                        total_updates=est_upds_nabla,
                        target_steps=args.nabla_steps,
                        target_minibatch_size=args.nabla_minibatch_size,
                        target_action_bound=args.nabla_action_bound,
                        warmup_steps=2,
                        capture_critic_update=True,
                    )
                    rollout_mode = "segmented"
                    use_cg = True
                elif args.method == "ahac":
                    strategy = AdaptiveTruncatedBPTTStrategy(
                        min_segment_length=max(4, seg_len // 4),
                        contact_metric_key="contact_impulse",
                        contact_threshold=args.ahac_contact_threshold,
                        shrink_factor=0.5,
                        growth_step=2,
                        max_clipped_fraction=0.25,
                    )
                    rollout_mode = "adaptive_truncated_bptt"
                    use_cg = False
                else:
                    raise ValueError(f"Unsupported method: {args.method!r}")

            trainer_cfg = DifferentiableTrainerCfg(
                segment_length=seg_len,
                update_horizon=upd_horizon,
                rollout_mode=rollout_mode,
                use_cuda_graph=use_cg,
                deterministic_actions=det_actions,
                clip_actions_to_space=True,
                action_adjoint_max_norm=args.action_adjoint_max_norm,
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
            trainer.collector.reset(seed=args.seed)
            _do_eval(
                policy,
                trainer.observation_normalizer,
                0,
                time.perf_counter() - t0_process,
                0,
                {},
            )

            env_steps = 0
            next_eval = eval_interval
            upd = 0
            est_upds = max(1, math.ceil(total_steps / (upd_horizon * env.num_envs)))
            actor_sched = (
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    algo.optimizer, T_max=est_upds, eta_min=args.actor_lr * 0.08
                )
                if args.cosine_lr
                else None
            )
            critic_sched = (
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    algo.critic_optimizer, T_max=est_upds, eta_min=args.critic_lr * 0.1
                )
                if (args.cosine_lr and hasattr(algo, "critic_optimizer"))
                else None
            )

            while env_steps < total_steps:
                collected, train_m = trainer.bptt_strategy.run_update(trainer)
                if actor_sched is not None:
                    actor_sched.step()
                if critic_sched is not None:
                    critic_sched.step()
                upd += 1
                env_steps += collected * env.num_envs
                if float(train_m.get("skipped_update", 0.0)) > 0.5:
                    skipped_updates += 1
                    nan_count += 1
                if float(train_m.get("critic_skipped_update", 0.0)) > 0.5:
                    critic_skipped_updates += 1
                    nan_count += 1
                if env_steps >= next_eval or env_steps >= total_steps:
                    torch.cuda.synchronize()
                    _do_eval(
                        policy,
                        trainer.observation_normalizer,
                        env_steps,
                        time.perf_counter() - t0_process,
                        upd,
                        {
                            "skipped_updates": skipped_updates,
                            "critic_skipped_updates": critic_skipped_updates,
                            "chunk_len": float(
                                train_m.get("bptt_current_segment_length", seg_len)
                            ),
                            "adjoint_preclip_mean": float(
                                train_m.get("action_adjoint_preclip_mean_norm", 0.0)
                            ),
                            "adjoint_preclip_max": float(
                                train_m.get("action_adjoint_preclip_max_norm", 0.0)
                            ),
                            "adjoint_clipped_frac": float(
                                train_m.get("action_adjoint_clipped_fraction", 0.0)
                            ),
                        },
                    )
                    next_eval += eval_interval
                    if should_stop_flag:
                        print(
                            f"[{args.task}][{args.method.upper()}] Early stop: {stop_reason} at {env_steps}",
                            flush=True,
                        )
                        break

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
        total_wall = time.perf_counter() - t0_process
        try:
            peak_vram_mb = round(
                torch.cuda.max_memory_allocated(device) / (1024.0**2), 2
            )
        except Exception:
            peak_vram_mb = 0.0
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        if eval_env is not None:
            try:
                eval_env.close()
            except Exception:
                pass
        train_only_wall = max(total_wall - eval_wall_total - t_setup_done, 1e-6)
        summary = summarize_learning_curve(records)
        summary.update(
            {
                "status": status,
                "task": args.task,
                "method": args.method,
                "provenance": (
                    "benchmark_nablapo_extension"
                    if args.method == "cg_nablapo"
                    else "embodichain_upstream"
                ),
                "apg_mode": args.apg_mode if args.method == "apg" else None,
                "seed": args.seed,
                "reward_mode": args.reward_mode,
                "run_name": run_dirname,
                "nabla_step_rms": (
                    args.nabla_step_rms if args.method == "cg_nablapo" else None
                ),
                "nabla_step_rms_final": (
                    args.nabla_step_rms_final if args.method == "cg_nablapo" else None
                ),
                "nabla_anneal_start_frac": (
                    args.nabla_anneal_start_frac
                    if args.method == "cg_nablapo"
                    else None
                ),
                "deterministic": bool(args.deterministic),
                "enable_physics_dr": bool(args.enable_physics_dr),
                "stop_reason": stop_reason,
                "num_envs": args.num_envs,
                "precision": args.precision,
                "horizon": args.horizon,
                "setup_wall_sec": round(t_setup_done, 3),
                "eval_wall_sec": round(eval_wall_total, 3),
                "train_only_wall_sec": round(train_only_wall, 3),
                "train_only_sps": float(
                    summary.get("final_env_steps", 0) / train_only_wall
                ),
                "skipped_updates": skipped_updates,
                "critic_skipped_updates": critic_skipped_updates,
                "nan_count": nan_count,
                "oom_count": oom_count,
                "crash": crash_msg,
                "peak_vram_mb": peak_vram_mb,
            }
        )
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Differentiable Locomotion Benchmark Runner"
    )
    p.add_argument(
        "--algo-config",
        type=str,
        default=None,
        help="Optional algorithm YAML config name (under configs/algorithms/) or path.",
    )
    p.add_argument(
        "--suite-config",
        type=str,
        default=None,
        help="Optional benchmark suite YAML config name (under configs/suites/) or path.",
    )
    p.add_argument("--task", choices=list_tasks(), required=True)
    p.add_argument(
        "--method",
        choices=["ppo", "apg", "shac", "cg_shac", "cg_nablapo", "ahac", "supermimic"],
        default=None,
    )
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--eval-scenes", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--eval-seed", type=int, default=9999)
    p.add_argument("--max-episode-steps", type=int, default=None)
    p.add_argument(
        "--reward-mode",
        choices=["diff_smooth", "diff_smooth_v2", "isaac_raw"],
        default="diff_smooth",
    )
    p.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional output subdir name override",
    )
    p.add_argument("--deterministic", action="store_true", default=False)
    p.add_argument("--enable-physics-dr", action="store_true", default=False)
    p.add_argument("--enable-multiccd", action="store_true", default=False)
    # Dual early stopping (Spec v1.0 §5.2)
    p.add_argument("--no-early-stop", action="store_true", default=False)
    p.add_argument("--early-stop-success-th", type=float, default=0.80)
    p.add_argument("--early-stop-converged-extra", type=int, default=10_485_760)
    p.add_argument("--early-stop-nonconv-min-steps", type=int, default=20_971_520)
    p.add_argument("--early-stop-nonconv-window", type=int, default=4)
    p.add_argument(
        "--precision",
        choices=["fp32", "fp32_refined", "mixed", "fp64"],
        default="fp32_refined",
    )
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument(
        "--apg-mode", choices=["truncated", "checkpointed"], default="truncated"
    )
    p.add_argument("--apg-update-horizon", type=int, default=None)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--actor-lr", type=float, default=2e-3)
    p.add_argument("--critic-lr", type=float, default=5e-3)
    p.add_argument("--cosine-lr", action="store_true", default=True)
    p.add_argument("--no-cosine-lr", dest="cosine_lr", action="store_false")
    p.add_argument("--shac-critic-epochs", type=int, default=8)
    p.add_argument("--shac-critic-minibatches", type=int, default=4)
    p.add_argument("--shac-ent-coef", type=float, default=0.0)
    p.add_argument("--shac-init-std", type=float, default=0.3)
    p.add_argument("--apg-init-std", type=float, default=0.2)
    p.add_argument("--action-adjoint-max-norm", type=float, default=10.0)
    p.add_argument("--nabla-kappa", type=float, default=3.0)
    p.add_argument("--nabla-step-rms", type=float, default=0.08)
    p.add_argument(
        "--nabla-step-rms-final",
        type=float,
        default=None,
        help="Optional cosine-annealing final RMS step radius (None => constant target_step_rms)",
    )
    p.add_argument("--nabla-anneal-start-frac", type=float, default=0.30)
    p.add_argument("--nabla-steps", type=int, default=6)
    p.add_argument("--nabla-minibatch-size", type=int, default=0)
    p.add_argument("--nabla-action-bound", type=float, default=6.0)
    p.add_argument("--ahac-contact-threshold", type=float, default=None)
    # PPO hyperparameters (Isaac Lab v3.0.0 defaults)
    p.add_argument("--ppo-horizon", type=int, default=24)
    p.add_argument("--ppo-epochs", type=int, default=5)
    p.add_argument("--ppo-minibatches", type=int, default=4)
    p.add_argument("--ppo-lr", type=float, default=1e-3)
    p.add_argument("--ppo-ent-coef", type=float, default=0.01)
    p.add_argument("--ppo-desired-kl", type=float, default=0.01)
    # SuperMimic hyperparameters (scaled for B=4096 unified Spec v1.0)
    p.add_argument("--sm-buffer-steps", type=int, default=256)
    p.add_argument("--sm-collect-steps", type=int, default=16)
    p.add_argument("--sm-warmup-steps", type=int, default=32)
    p.add_argument("--sm-wm-warmup-frac", type=float, default=0.06)
    p.add_argument("--sm-wm-window", type=int, default=4)
    p.add_argument("--sm-wm-batch", type=int, default=2048)
    p.add_argument("--sm-wm-updates", type=int, default=24)
    p.add_argument("--sm-wm-lr", type=float, default=4e-4)
    p.add_argument("--sm-error-floor", type=float, default=5e-3)
    p.add_argument("--sm-actor-lr", type=float, default=3e-4)
    p.add_argument("--sm-critic-lr", type=float, default=1e-3)
    p.add_argument("--sm-action-bound", type=float, default=3.0)
    p.add_argument("--sm-no-fit-real-values", action="store_true")
    p.add_argument("--sm-imagine-batch", type=int, default=2048)
    p.add_argument("--sm-policy-updates", type=int, default=8)
    # Ablations / output
    p.add_argument("--vel-shaping-weight", type=float, default=0.0)
    p.add_argument("--no-dr", action="store_true")
    p.add_argument(
        "--no-physics-dr", action="store_true"
    )  # kept for CLI backward compat
    p.add_argument("--out-dir", type=str, default="outputs/diff_locomotion/runs")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments with optional YAML algorithm/suite defaults."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--algo-config", type=str, default=None)
    pre.add_argument("--suite-config", type=str, default=None)
    pre.add_argument("--method", type=str, default=None)
    pre_args, _ = pre.parse_known_args(argv)

    p = build_parser()
    if pre_args.algo_config is not None or pre_args.suite_config is not None:
        yaml_defaults = resolve_train_defaults(
            algo_config=pre_args.algo_config,
            suite_config=pre_args.suite_config,
            method=pre_args.method,
        )
        p.set_defaults(**yaml_defaults)

    args = p.parse_args(argv)
    if not args.method:
        p.error("--method is required unless specified by --algo-config.")
    return args


def main() -> None:
    args = parse_args()
    summary = run_training(args)
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
