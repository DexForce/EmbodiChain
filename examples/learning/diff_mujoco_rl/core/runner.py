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

"""Unified fair APG / SHAC / AHAC / Checkpointed-BPTT vs PPO benchmark runner."""

from __future__ import annotations

import inspect
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from tensordict import TensorDict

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
from embodichain.learning.rl.normalization import RunningObservationNormalizer
from embodichain.learning.rl.policies import ActorCritic, ActorOnly
from embodichain.learning.rl.utils import OptimizerCfg

from .base_env import DiffMuJoCoBaseEnv


class _UpdateNormalizer(RunningObservationNormalizer):
    """Apply the same Welford update after all segments of a policy update."""

    def __init__(self, env: DiffMuJoCoBaseEnv) -> None:
        super().__init__(
            env.obs_dim, env.device, getattr(env, "observation_normalize_mask", None)
        )
        self._samples = []

    def update(self, observations: torch.Tensor) -> None:
        self._samples.append(observations.detach())

    def flush(self) -> None:
        if self._samples:
            super().update(torch.cat(self._samples, dim=0))
            self._samples.clear()


def make_mlp(
    in_dim: int,
    out_dim: int,
    hidden: tuple[int, ...] = (256, 128),
    *,
    last_tanh: bool = True,
    last_scale: float = 0.01,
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
    if last_tanh:
        layers.append(nn.Tanh())
    return nn.Sequential(*layers)


def build_actor_critic(
    obs_dim: int,
    act_dim: int,
    device: torch.device,
    *,
    hidden: tuple[int, ...] = (256, 128),
    initial_std: float = 0.5,
    actor_tanh: bool = True,
    actor_obs_norm: bool = True,
    critic_obs_norm: bool = True,
) -> ActorCritic:
    actor = make_mlp(
        obs_dim, act_dim, hidden=hidden, last_tanh=actor_tanh, last_scale=0.05
    )
    critic = make_mlp(obs_dim, 1, hidden=hidden, last_tanh=False, last_scale=1.0)
    return ActorCritic(
        obs_dim=obs_dim,
        action_dim=act_dim,
        device=device,
        actor=actor,
        critic=critic,
        actor_obs_normalization=actor_obs_norm,
        critic_obs_normalization=critic_obs_norm,
        initial_action_std=initial_std,
        action_std_range=(0.05, 1.5),
    ).to(device)


def build_actor_only(
    obs_dim: int,
    act_dim: int,
    device: torch.device,
    *,
    hidden: tuple[int, ...] = (256, 128),
    initial_std: float = 0.25,
    actor_tanh: bool = True,
) -> ActorOnly:
    actor = make_mlp(
        obs_dim, act_dim, hidden=hidden, last_tanh=actor_tanh, last_scale=0.05
    )
    policy = ActorOnly(
        obs_dim=obs_dim,
        action_dim=act_dim,
        device=device,
        actor=actor,
    ).to(device)
    with torch.no_grad():
        policy.log_std.fill_(math.log(initial_std))
    return policy


@torch.no_grad()
def evaluate_policy(
    env: DiffMuJoCoBaseEnv,
    policy: nn.Module,
    *,
    obs_normalizer: Any = None,
    horizon: int | None = None,
    seed: int = 9999,
) -> dict[str, float]:
    """Run deterministic full-horizon evaluation and collect task metrics.

    Episode success is scored on each environment's terminal step (matching
    ``embodichain.learning.rl.evaluation.evaluate_episodes``).
    """
    policy.eval()
    H = env.max_episode_steps if horizon is None else int(horizon)
    obs, _ = env.reset(seed=seed)
    total_ret = torch.zeros(env.num_envs, device=env.device)
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    ep_success = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    last_success = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    metric_sums: dict[str, torch.Tensor] = {}
    metric_counts: dict[str, int] = {}

    for _ in range(H):
        obs_in = obs_normalizer.normalize(obs) if obs_normalizer is not None else obs
        td = TensorDict({"obs": obs_in}, batch_size=[env.num_envs], device=env.device)
        out = policy.get_action(td, deterministic=True)
        action = out["action"].clamp(-1.0, 1.0)
        obs, reward, terminated, truncated, info = env.step(action)
        total_ret = total_ret + torch.where(alive, reward, torch.zeros_like(reward))
        done = (terminated | truncated).to(torch.bool)
        done_now = alive & done
        if "success" in info:
            s_val = info["success"]
            if isinstance(s_val, torch.Tensor):
                s_bool = s_val.to(device=env.device, dtype=torch.bool)
                last_success = torch.where(alive, s_bool, last_success)
                ep_success = torch.where(done_now, s_bool, ep_success)
        for k, v in info.items():
            if k in ("terminal_observation", "contact_impulse", "success"):
                continue
            if (
                isinstance(v, torch.Tensor)
                and v.ndim == 1
                and v.shape[0] == env.num_envs
            ):
                metric_sums[k] = (
                    metric_sums.get(k, torch.zeros((), device=env.device))
                    + v[alive].mean()
                    if alive.any()
                    else metric_sums.get(k, torch.zeros((), device=env.device))
                )
                metric_counts[k] = metric_counts.get(k, 0) + 1
            elif isinstance(v, (int, float)):
                metric_sums[k] = metric_sums.get(
                    k, torch.zeros((), device=env.device)
                ) + float(v)
                metric_counts[k] = metric_counts.get(k, 0) + 1
        alive = alive & (~done)
        if not bool(alive.any()):
            break

    # If a caller supplied horizon < max_episode_steps, score surviving rows by their final step.
    ep_success = torch.where(alive, last_success, ep_success)

    res = {
        "eval_return": float(total_ret.mean().item()),
        "eval_return_std": float(total_ret.std().item()),
        "eval_success": float(ep_success.float().mean().item()),
    }
    for k, s in metric_sums.items():
        res[f"eval_{k}"] = float(s.item() / max(metric_counts[k], 1))
    policy.train()
    return res


def verify_env_gradients(
    env: DiffMuJoCoBaseEnv,
    *,
    horizon: int = 4,
    eps: float = 1e-3,
    seed: int = 42,
) -> dict[str, float]:
    """Verify multi-step analytic reward gradient vs central finite differences."""
    torch.manual_seed(seed)
    env.reset(seed=seed)
    u_seq = (
        0.25
        * torch.randn(
            (horizon, env.num_envs, env.action_dim),
            dtype=torch.float32,
            device=env.device,
        )
    ).requires_grad_(True)

    # Analytic gradient
    env.reset(seed=seed)
    tot = torch.zeros((), dtype=torch.float32, device=env.device)
    for t in range(horizon):
        _, rew, _, _, _ = env.step(u_seq[t])
        tot = tot + rew.mean()
    tot.backward()
    an_grad = u_seq.grad.detach().clone()

    # Central FD on a random directional probe (fast & exact O(1) evals)
    rng = torch.Generator(device=env.device).manual_seed(seed + 1)
    direction = torch.randn(u_seq.shape, generator=rng, device=env.device)
    direction = direction / direction.norm().clamp_min(1e-8)

    @torch.no_grad()
    def eval_dir_per_env(alpha: float) -> torch.Tensor:
        env.reset(seed=seed)
        acc = torch.zeros(env.num_envs, dtype=torch.float64, device=env.device)
        for t in range(horizon):
            _, rew, _, _, _ = env.step((u_seq.detach() + alpha * direction)[t])
            acc = acc + rew.to(torch.float64)
        return acc

    r_0 = eval_dir_per_env(0.0)
    r_plus = eval_dir_per_env(eps)
    r_minus = eval_dir_per_env(-eps)

    an_env = (an_grad * direction).sum(dim=(0, 2)).to(torch.float64) * float(
        env.num_envs
    )
    fd_env = (r_plus - r_minus) / (2.0 * eps)
    fd_plus = (r_plus - r_0) / eps
    fd_minus = (r_0 - r_minus) / eps

    # Detect piecewise-smooth contact-manifold jumps where one-sided derivatives diverge by O(1/eps).
    smooth_mask = (fd_plus - fd_minus).abs() <= (
        0.25 * (fd_plus.abs() + fd_minus.abs()) + 0.05 / max(eps, 1e-6) * eps
    )
    an_dir = float((an_grad * direction).sum().item())
    fd_dir = float(fd_env.mean().item())
    rel_err = abs(an_dir - fd_dir) / max(abs(fd_dir), 1e-6)

    smooth_envs = int(smooth_mask.sum().item())
    if smooth_envs > 0:
        an_smooth = float(an_env[smooth_mask].mean().item())
        fd_smooth = float(fd_env[smooth_mask].mean().item())
        smooth_rel_err = abs(an_smooth - fd_smooth) / max(abs(fd_smooth), 1e-6)
    else:
        smooth_rel_err = float("inf")

    return {
        "an_dir": an_dir,
        "fd_dir": fd_dir,
        "rel_err": rel_err,
        "smooth_rel_err": smooth_rel_err,
        "smooth_envs": float(smooth_envs),
        "total_envs": float(env.num_envs),
        "grad_norm": float(an_grad.norm().item()),
        "finite": float(torch.isfinite(an_grad).all().item()),
    }


@dataclass
class BenchConfig:
    task_name: str
    algo: str  # "shac" | "ahac" | "apg" | "checkpointed_shac" | "ppo"
    num_envs: int = 256
    eval_envs: int = 64
    total_steps: int = 500_000
    eval_interval_steps: int = 50_000
    horizon: int = 16
    gamma: float = 0.99
    gae_lambda: float = 0.95
    actor_lr: float = 2e-3
    critic_lr: float = 5e-3
    ppo_lr: float = 3e-4
    ppo_horizon: int = 32
    ppo_epochs: int = 5
    ppo_minibatches: int = 4
    ppo_ent_coef: float = 0.005
    ppo_desired_kl: float = 0.015
    ppo_max_lr: float = 3e-3
    shac_ent_coef: float = 0.0
    shac_critic_epochs: int = 8
    shac_critic_minibatches: int = 4
    action_adjoint_max_norm: float = 10.0
    apg_beta1: float = 0.9
    ahac_min_segment: int = 4
    ahac_contact_threshold: float | None = None
    hidden: tuple[int, ...] = (256, 128)
    seed: int = 0
    precision_mode: str = "fp32_refined"
    deterministic: bool | None = None
    cosine_lr: bool = False
    shac_initial_std: float = 0.3
    shac_deterministic_fraction: float = 0.0
    ppo_initial_std: float = 0.6
    out_dir: str = "outputs/diff_mujoco_rl_bench"
    segment_length: int | None = None
    freeze_update_norm: bool = False
    actor_tanh: bool = True


def _call_env_factory(
    env_factory: Callable[..., DiffMuJoCoBaseEnv],
    num_envs: int,
    precision_mode: str,
    seed: int,
    *,
    deterministic: bool | None = None,
) -> DiffMuJoCoBaseEnv:
    sig = inspect.signature(env_factory)
    if deterministic is not None and (
        "deterministic" in sig.parameters
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    ):
        return env_factory(num_envs, precision_mode, seed, deterministic=deterministic)
    return env_factory(num_envs, precision_mode, seed)


def run_benchmark(
    env_factory: Callable[..., DiffMuJoCoBaseEnv],
    cfg: BenchConfig,
    *,
    evaluation_callback: Callable[..., dict[str, float]] | None = None,
    auxiliary_update: Callable[[nn.Module, Any], None] | None = None,
    training_state_callback: Callable[[dict[str, Any]], None] | None = None,
    checkpoint_callback: Callable[[nn.Module, Any], None] | None = None,
    ppo_continue: Callable[[int, nn.Module], bool] | None = None,
    gradient_callback: Callable[[dict[str, float]], None] | None = None,
    ppo_before_batch: Callable[[int, PPO], None] | None = None,
    ppo_project: Callable[[nn.Module, torch.Tensor], dict[str, float]] | None = None,
    ppo_after_batch: Callable[[int, dict[str, float]], None] | None = None,
    before_update: Callable[[int, DifferentiableTrainer], None] | None = None,
    stop_at_steps: int | None = None,
) -> dict[str, Any]:
    """Run one algorithm and record its learning curve.

    An optional evaluator replaces the default policy evaluation at step zero
    and each recorded interval, excluding the unrecorded warm-up. The final
    callback gets the policy and any external observation normalizer.
    For compute-matched controls, ppo_continue can sample additional whole
    batches after the fixed-budget evaluation. It owns extension snapshots.
    The PPO hooks run before collection and after optimization, respectively.
    Their step counts refer to completed transitions. Early stopping at a
    validation boundary preserves the full LR schedule.
    """
    actor_sched = critic_sched = None
    limit = cfg.total_steps if stop_at_steps is None else stop_at_steps
    if stop_at_steps is not None and (
        ppo_continue is not None
        or not 0 < limit <= cfg.total_steps
        or limit % cfg.eval_interval_steps
    ):
        raise ValueError("Early stopping needs a fixed validation boundary")

    def evaluate(*args, **kwargs):
        if training_state_callback is not None:
            training_state_callback(
                dict(
                    algorithm=algo.state_dict(),
                    actor_schedule=actor_sched.state_dict() if actor_sched else None,
                    critic_schedule=critic_sched.state_dict() if critic_sched else None,
                )
            )
        return (evaluation_callback or evaluate_policy)(*args, **kwargs)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda:0")

    env = _call_env_factory(
        env_factory,
        cfg.num_envs,
        cfg.precision_mode,
        cfg.seed,
        deterministic=cfg.deterministic,
    )
    eval_env = _call_env_factory(
        env_factory,
        cfg.eval_envs,
        "fp32",
        cfg.seed + 1000,
        deterministic=cfg.deterministic,
    )

    out_path = Path(cfg.out_dir) / cfg.task_name
    out_path.mkdir(parents=True, exist_ok=True)
    log_file = out_path / f"{cfg.algo}_seed{cfg.seed}.jsonl"
    if log_file.exists():
        log_file.unlink()

    records: list[dict[str, Any]] = []

    def _log(rec: dict[str, Any]) -> None:
        records.append(rec)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    if cfg.algo == "ppo":
        policy = build_actor_critic(
            env.obs_dim,
            env.action_dim,
            device,
            hidden=cfg.hidden,
            initial_std=cfg.ppo_initial_std,
            actor_tanh=cfg.actor_tanh,
            actor_obs_norm=True,
            critic_obs_norm=True,
        )
        rollout_steps = cfg.ppo_horizon
        batch_total = cfg.num_envs * rollout_steps
        mb_size = max(64, batch_total // cfg.ppo_minibatches)
        ppo_cfg = PPOCfg(
            device=str(device),
            optimizer=OptimizerCfg(name="adam", learning_rate=cfg.ppo_lr),
            batch_size=mb_size,
            gamma=cfg.gamma,
            gae_lambda=cfg.gae_lambda,
            n_epochs=cfg.ppo_epochs,
            clip_coef=0.2,
            ent_coef=cfg.ppo_ent_coef,
            vf_coef=0.5,
            max_grad_norm=1.0,
            use_clipped_value_loss=True,
            schedule="adaptive",
            desired_kl=cfg.ppo_desired_kl,
            minimum_learning_rate=1e-5,
            maximum_learning_rate=cfg.ppo_max_lr,
            num_mini_batches=cfg.ppo_minibatches,
        )
        algo = PPO(ppo_cfg, policy)
        buffer = RolloutBuffer(
            num_envs=cfg.num_envs,
            rollout_len=rollout_steps,
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            device=device,
            distribution_param_dim=policy.distribution_param_dim,
        )
        collector = SyncCollector(
            env=env, policy=policy, device=device, bootstrap_timeouts=True
        )

        # Warmup 1 step so Warp JIT is excluded from wall-clock training time.
        if evaluation_callback is None:
            _ = evaluate_policy(eval_env, policy, seed=cfg.seed + 777)
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        ev0 = evaluate(eval_env, policy, seed=cfg.seed + 777)
        _log({"env_steps": 0, "wall_sec": 0.0, "update": 0, **ev0})

        env_steps = 0
        next_eval = cfg.eval_interval_steps
        upd = 0
        while env_steps < limit or (
            ppo_continue is not None and ppo_continue(env_steps, policy)
        ):
            if ppo_before_batch is not None:
                ppo_before_batch(env_steps, algo)
            rollout = buffer.start_rollout()
            rollout = collector.collect(num_steps=rollout_steps, rollout=rollout)
            buffer.add(rollout)
            batch = buffer.get(flatten=False)
            # Keep raw, pre-action training observations. PPO may normalize
            # its working batch in place. Exclude the bootstrap slot.
            if ppo_project is not None:
                raw = batch["obs"][:, :-1].detach().clone().flatten(0, 1)
            train_m = algo.update(batch)
            if ppo_project is not None:
                train_m.update(ppo_project(policy, raw))
            if auxiliary_update is not None:
                auxiliary_update(policy, None)
            upd += 1
            env_steps += batch_total
            if ppo_after_batch is not None:
                ppo_after_batch(env_steps, train_m)
            if env_steps > cfg.total_steps and ppo_continue is not None:
                continue
            if env_steps >= next_eval or env_steps >= cfg.total_steps:
                torch.cuda.synchronize()
                wall = time.perf_counter() - t0
                ev = evaluate(eval_env, policy, seed=cfg.seed + 777)
                rec = {
                    "env_steps": env_steps,
                    "wall_sec": round(wall, 3),
                    "update": upd,
                    # PPO reports individual losses, not a total_loss field.
                    **{k: float(v) for k, v in train_m.items()},
                    "action_std": policy.action_std.detach().cpu().tolist(),
                    **ev,
                }
                _log(rec)
                print(
                    f"[{cfg.task_name}][PPO s={cfg.seed}] steps={env_steps:7d} "
                    f"t={wall:6.1f}s ret={ev['eval_return']:8.3f} "
                    f"succ={ev['eval_success']*100:5.1f}%",
                    flush=True,
                )
                next_eval += cfg.eval_interval_steps
    else:
        if cfg.algo == "apg":
            policy = build_actor_only(
                env.obs_dim,
                env.action_dim,
                device,
                hidden=cfg.hidden,
                initial_std=0.2,
                actor_tanh=cfg.actor_tanh,
            )
            algo = APG(
                APGCfg(
                    device=str(device),
                    optimizer=OptimizerCfg(
                        name="adam",
                        learning_rate=cfg.actor_lr,
                        kwargs={"betas": (cfg.apg_beta1, 0.999)},
                    ),
                    gamma=cfg.gamma,
                    max_grad_norm=1.0,
                    ent_coef=cfg.shac_ent_coef,
                    skip_nonfinite_updates=True,
                ),
                policy,
            )
            strategy = TruncatedBPTTStrategy()
            rollout_mode = "truncated_bptt"
        else:
            policy = build_actor_critic(
                env.obs_dim,
                env.action_dim,
                device,
                hidden=cfg.hidden,
                initial_std=cfg.shac_initial_std,
                actor_tanh=cfg.actor_tanh,
                actor_obs_norm=False,
                critic_obs_norm=False,
            )
            algo = APGActorCritic(
                APGActorCriticCfg(
                    device=str(device),
                    optimizer=OptimizerCfg(name="adam", learning_rate=cfg.actor_lr),
                    critic_optimizer=OptimizerCfg(
                        name="adam", learning_rate=cfg.critic_lr
                    ),
                    gamma=cfg.gamma,
                    gae_lambda=cfg.gae_lambda,
                    max_grad_norm=1.0,
                    critic_max_grad_norm=1.0,
                    critic_epochs=cfg.shac_critic_epochs,
                    critic_minibatches=cfg.shac_critic_minibatches,
                    ent_coef=cfg.shac_ent_coef,
                    normalize_return=True,
                    update_critic_normalization=False,
                    skip_nonfinite_updates=True,
                ),
                policy,
            )
            if cfg.algo == "shac":
                strategy = TruncatedBPTTStrategy()
                rollout_mode = "truncated_bptt"
            elif cfg.algo == "ahac":
                strategy = AdaptiveTruncatedBPTTStrategy(
                    min_segment_length=cfg.ahac_min_segment,
                    contact_metric_key="contact_impulse",
                    contact_threshold=cfg.ahac_contact_threshold,
                    shrink_factor=0.5,
                    growth_step=2,
                    max_clipped_fraction=0.25,
                )
                rollout_mode = "adaptive_truncated_bptt"
            elif cfg.algo == "checkpointed_shac":
                strategy = CheckpointedBPTTStrategy()
                rollout_mode = "checkpointed_bptt"
            else:
                raise ValueError(f"Unknown algo: {cfg.algo!r}")

        upd_horizon = (
            cfg.horizon * 2 if cfg.algo == "checkpointed_shac" else cfg.horizon
        )
        trainer_cfg = DifferentiableTrainerCfg(
            segment_length=(
                cfg.segment_length if cfg.segment_length is not None else cfg.horizon
            ),
            update_horizon=upd_horizon,
            rollout_mode=rollout_mode,
            deterministic_actions=(cfg.algo == "apg"),
            clip_actions_to_space=True,
            action_adjoint_max_norm=cfg.action_adjoint_max_norm,
            normalize_observations=True,
            use_wandb=False,
        )
        batch_norm = _UpdateNormalizer(env) if cfg.freeze_update_norm else None
        trainer = DifferentiableTrainer(
            observation_normalizer=batch_norm,
            cfg=trainer_cfg,
            env=env,
            policy=policy,
            algorithm=algo,
            bptt_strategy=strategy,
        )

        # Warmup backward kernels once (on a tiny dummy step) before wall-clock timer!
        obs_w, _ = env.reset(seed=cfg.seed)
        a_w = torch.zeros(
            (env.num_envs, env.action_dim),
            device=device,
            dtype=torch.float32,
            requires_grad=True,
        )
        _, r_w, _, _, _ = env.step(a_w)
        r_w.mean().backward()
        env.detach_state()
        trainer.collector.reset(seed=cfg.seed)
        if evaluation_callback is None:
            _ = evaluate_policy(
                eval_env,
                policy,
                obs_normalizer=trainer.observation_normalizer,
                seed=cfg.seed + 777,
            )
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        ev0 = evaluate(
            eval_env,
            policy,
            obs_normalizer=trainer.observation_normalizer,
            seed=cfg.seed + 777,
        )
        _log({"env_steps": 0, "wall_sec": 0.0, "update": 0, **ev0})

        env_steps = 0
        next_eval = cfg.eval_interval_steps
        upd = 0
        est_total_upds = max(
            1, math.ceil(cfg.total_steps / (upd_horizon * env.num_envs))
        )
        actor_sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                algo.optimizer, T_max=est_total_upds, eta_min=cfg.actor_lr * 0.08
            )
            if cfg.cosine_lr
            else None
        )
        critic_sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                algo.critic_optimizer, T_max=est_total_upds, eta_min=cfg.critic_lr * 0.1
            )
            if (cfg.cosine_lr and hasattr(algo, "critic_optimizer"))
            else None
        )
        while env_steps < limit:
            if cfg.algo == "shac" and cfg.shac_deterministic_fraction:
                trainer.cfg.deterministic_actions = upd >= est_total_upds * (
                    1 - cfg.shac_deterministic_fraction
                )
            if before_update is not None:
                before_update(upd + 1, trainer)
            collected, train_m = trainer.bptt_strategy.run_update(trainer)
            if batch_norm is not None:
                batch_norm.flush()
            if gradient_callback is not None:
                gradient_callback(train_m)
            if auxiliary_update is not None:
                auxiliary_update(policy, trainer.observation_normalizer)
            if actor_sched is not None:
                actor_sched.step()
            if critic_sched is not None:
                critic_sched.step()
            upd += 1
            env_steps += collected * env.num_envs
            if env_steps >= next_eval or env_steps >= cfg.total_steps:
                torch.cuda.synchronize()
                wall = time.perf_counter() - t0
                ev = evaluate(
                    eval_env,
                    policy,
                    obs_normalizer=trainer.observation_normalizer,
                    seed=cfg.seed + 777,
                )
                rec = {
                    "env_steps": env_steps,
                    "wall_sec": round(wall, 3),
                    "update": upd,
                    "skipped": float(train_m.get("skipped_update", 0.0)),
                    "chunk_len": float(
                        train_m.get(
                            "bptt_current_segment_length", trainer_cfg.segment_length
                        )
                    ),
                    **ev,
                }
                _log(rec)
                print(
                    f"[{cfg.task_name}][{cfg.algo.upper()} s={cfg.seed}] "
                    f"steps={env_steps:7d} t={wall:6.1f}s "
                    f"ret={ev['eval_return']:8.3f} succ={ev['eval_success']*100:5.1f}% "
                    f"chunk={rec['chunk_len']:.0f}",
                    flush=True,
                )
                next_eval += cfg.eval_interval_steps

    if checkpoint_callback is not None:
        checkpoint_callback(
            policy, None if cfg.algo == "ppo" else trainer.observation_normalizer
        )
    return {
        "task": cfg.task_name,
        "algo": cfg.algo,
        "seed": cfg.seed,
        "records": records,
    }
