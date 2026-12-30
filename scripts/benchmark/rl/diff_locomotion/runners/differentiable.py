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
"""Shared optimizer, rollout and learning-rate setup for analytic gradients."""

from __future__ import annotations

import math

import torch

from embodichain.learning.rl.algo import APG, APGActorCritic, APGActorCriticCfg, APGCfg
from embodichain.learning.rl.bptt import (
    AdaptiveTruncatedBPTTStrategy,
    CheckpointedBPTTStrategy,
    TruncatedBPTTStrategy,
)
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.learning.rl.utils import OptimizerCfg

from ..algorithms.networks import build_loco_actor_critic, build_loco_actor_only
from ..config import uses_window_trace
from ..experiments.diagnostics import WindowTrace
from ..experiments.startup import make_schedule
from .controls import gradual_normalizer, graph_strategy
from .progress import RunRecorder

__all__ = ["train_differentiable"]


def _trainer(record: RunRecorder, total_steps: int) -> DifferentiableTrainer:
    args = record.args
    env = record.env
    variant = record.controls
    device = env.device
    if args.method == "apg":
        # Truncated APG uses a critic-free policy and stochastic rollouts.
        is_ckpt_apg = args.apg_mode == "checkpointed"
        policy = build_loco_actor_only(
            env.obs_dim,
            env.action_dim,
            device,
            hidden=env.spec.policy_hidden,
            initial_std=(args.apg_init_std if is_ckpt_apg else args.shac_init_std),
        )
        algo = APG(
            APGCfg(
                device=str(device),
                optimizer=OptimizerCfg(name="adam", learning_rate=args.actor_lr),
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
        sdk_settings = dict(variant.get("sdk_shac", {}))
        policy = build_loco_actor_critic(
            env.obs_dim,
            env.action_dim,
            device,
            hidden=env.spec.policy_hidden,
            initial_std=args.shac_init_std,
            actor_obs_norm=False,
            critic_obs_norm=False,
            output_gain=sdk_settings.pop("output_gain", None),
        )
        algo = APGActorCritic(
            APGActorCriticCfg(
                device=str(device),
                optimizer=OptimizerCfg(name="adam", learning_rate=args.actor_lr),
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
                **sdk_settings,
            ),
            policy,
        )
        seg_len = int(args.horizon)
        upd_horizon = int(args.horizon)
        if args.method == "shac":
            strategy = TruncatedBPTTStrategy()
            rollout_mode = "segmented"
            use_cg = False
        elif args.method in ("cg_shac", "cg_nablapo"):
            windows = max(1, math.ceil(total_steps / (upd_horizon * env.num_envs)))
            strategy = graph_strategy(args, variant, windows, record.folder)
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
        observation_normalizer=gradual_normalizer(env, variant),
    )
    return trainer


def train_differentiable(
    record: RunRecorder, total_steps: int, eval_interval: int
) -> None:
    """Run APG, SHAC or NablaPO with one shared evaluation schedule.

    Args:
        record: Recorder bound to the separate training and evaluation environments.
        total_steps: Budget in real environment transitions.
        eval_interval: Transitions between evaluations.
    """
    args = record.args
    env = record.env
    trainer = _trainer(record, total_steps)
    variant = record.controls
    algo = trainer.algorithm
    upd_horizon = trainer.cfg.update_horizon
    trace = None
    if uses_window_trace(variant):
        trace = WindowTrace(
            trainer,
            upd_horizon,
            record.folder / "windows.jsonl",
            split_gradient=getattr(args, "split_gradient", False),
            trace_substeps=getattr(args, "trace_substeps", False),
        )
        trainer.bptt_strategy._cuda_graph_runner.trace = trace
    trainer.collector.reset(seed=args.seed)
    record.evaluate(trainer.policy, trainer.observation_normalizer, 0, 0, {})
    next_eval = eval_interval
    est_upds = max(1, math.ceil(total_steps / (upd_horizon * env.num_envs)))
    warmup = variant.get("warmup", 0)
    actor_sched = (
        make_schedule(algo.optimizer, est_upds, 0.08, warmup)
        if args.cosine_lr
        else None
    )
    critic_sched = (
        make_schedule(algo.critic_optimizer, est_upds, 0.10, warmup)
        if args.cosine_lr and hasattr(algo, "critic_optimizer")
        else None
    )

    while trainer.global_step < total_steps:
        train_m = trainer.update_once()
        env_steps = trainer.global_step
        upd = trainer.num_updates
        if trace is not None:
            trace.record(trainer, upd, train_m)
        if actor_sched is not None:
            actor_sched.step()
        if critic_sched is not None:
            critic_sched.step()
        record.count_update(train_m, skipped=trainer.num_skipped_updates)
        prefix = upd == args.max_updates and env_steps < total_steps
        if prefix:
            record.stop_reason = "prefix_with_full_schedule"
        if env_steps >= next_eval or env_steps >= total_steps or prefix:
            torch.cuda.synchronize()
            record.evaluate(
                trainer.policy,
                trainer.observation_normalizer,
                env_steps,
                upd,
                {
                    "skipped_updates": record.skipped_updates,
                    "critic_skipped_updates": record.critic_skipped_updates,
                    "critic_skipped_minibatches": record.critic_skipped_minibatches,
                    "chunk_len": float(
                        train_m.get(
                            "bptt_current_segment_length", trainer.cfg.segment_length
                        )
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
            if record.stopped:
                break
