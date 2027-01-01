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

from embodichain.learning.rl.algo import (
    APG,
    APGActorCritic,
    APGActorCriticCfg,
    APGCfg,
    HybridAPGActorCritic,
    HybridAPGActorCriticCfg,
)
from embodichain.learning.rl.bptt import (
    AdaptiveTruncatedBPTTStrategy,
    CheckpointedBPTTStrategy,
    TruncatedBPTTStrategy,
)
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.learning.optim.ema import PolicyEMACfg
from embodichain.learning.rl.utils import LRSchedulerCfg, OptimizerCfg

from ..algorithms.networks import build_loco_actor_critic, build_loco_actor_only
from ..config import uses_window_trace
from ..experiments.diagnostics import WindowTrace
from ..experiments.startup import make_schedule
from .controls import gradual_normalizer, graph_strategy
from .progress import RunRecorder

__all__ = ["train_differentiable"]


def _effective_warmup(args, variant: dict) -> int:
    if "warmup" in variant:
        return int(variant["warmup"])
    if args.method == "shac_bng":
        return int(getattr(args, "shac_bng_warmup", 20))
    return 0


def _use_native_scheduler(args, variant: dict) -> bool:
    return (
        bool(getattr(args, "schedule_critic_lr", False))
        and bool(args.cosine_lr)
        and _effective_warmup(args, variant) == 0
        and args.method in ("cg_shac", "shac", "shac_bng", "hybrid_apg", "ahac")
    )


def _estimate_total_updates(args, num_envs: int, total_steps: int) -> int:
    h1 = int(args.horizon)
    h2 = getattr(args, "horizon_stage2", None)
    sw = int(getattr(args, "horizon_switch_update", 240))
    if h2 is not None and int(h2) != h1 and sw > 0:
        steps_p1 = sw * h1 * num_envs
        if total_steps <= steps_p1:
            return max(1, math.ceil(total_steps / (h1 * num_envs)))
        rem = total_steps - steps_p1
        return sw + max(1, math.ceil(rem / (int(h2) * num_envs)))
    return max(1, math.ceil(total_steps / (h1 * num_envs)))


def _optimizer_cfg(name: str, lr: float, *, muon_lr_mult: float = 1.0) -> OptimizerCfg:
    if name == "normuon":
        return OptimizerCfg(
            name="normuon",
            learning_rate=float(lr),
            kwargs={"muon_lr_mult": float(muon_lr_mult)},
        )
    return OptimizerCfg(name=name, learning_rate=float(lr))


def _trainer(record: RunRecorder, total_steps: int) -> DifferentiableTrainer:
    args = record.args
    env = record.env
    variant = record.controls
    device = env.device
    est_upds = _estimate_total_updates(args, int(env.num_envs), total_steps)
    use_native_sched = _use_native_scheduler(args, variant)
    native_lr_scheduler = (
        LRSchedulerCfg(
            name="cosine",
            kwargs={"T_max": est_upds, "eta_min": float(args.actor_lr) * 0.08},
        )
        if use_native_sched
        else LRSchedulerCfg()
    )
    model_seed = getattr(args, "model_seed", None)
    rollout_seed = getattr(args, "rollout_seed", None)
    if model_seed is not None:
        torch.manual_seed(int(model_seed))
    actor_opt_name = str(getattr(args, "optimizer", "adam"))
    critic_opt_name = str(getattr(args, "critic_optimizer", "adam"))
    muon_lr_mult = float(getattr(args, "muon_lr_mult", 1.0))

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
        apg_extra = {}
        if getattr(args, "fo_desired_kl", None) is not None:
            apg_extra["fo_desired_kl"] = float(args.fo_desired_kl)
        if getattr(args, "fo_kl_hard_limit", None) is not None:
            apg_extra["fo_kl_hard_limit"] = float(args.fo_kl_hard_limit)
        algo = APG(
            APGCfg(
                device=str(device),
                optimizer=OptimizerCfg(name="adam", learning_rate=args.actor_lr),
                gamma=args.gamma,
                max_grad_norm=1.0,
                ent_coef=args.shac_ent_coef,
                skip_nonfinite_updates=True,
                **apg_extra,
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
                graph_chunk_steps=getattr(args, "graph_chunk_steps", None),
            )
            rollout_mode = "segmented"
            seg_len = int(args.horizon)
            upd_horizon = int(args.horizon)
            use_cg = True
            det_actions = False
    else:
        det_actions = False
        sdk_settings = dict(variant.get("sdk_shac", {}))
        output_gain = sdk_settings.pop(
            "output_gain", getattr(args, "output_gain", None)
        )
        init_std = (
            float(getattr(args, "hybrid_init_std", args.shac_init_std))
            if args.method == "hybrid_apg"
            else float(args.shac_init_std)
        )
        z2_sym = None
        if bool(getattr(args, "z2_symmetry", False)) and hasattr(env, "joint_names"):
            from ..envs.symmetry import build_loco_z2_symmetry

            hgrid = (
                tuple(env.spec.height_scan_grid)
                if getattr(env, "is_rough", False)
                else None
            )
            z2_sym = build_loco_z2_symmetry(env.joint_names, height_scan_grid=hgrid)
        policy = build_loco_actor_critic(
            env.obs_dim,
            env.action_dim,
            device,
            hidden=env.spec.policy_hidden,
            initial_std=init_std,
            actor_obs_norm=False,
            critic_obs_norm=False,
            output_gain=output_gain,
            distributional_critic=bool(getattr(args, "distributional_critic", False)),
            critic_num_ensembles=int(getattr(args, "critic_num_ensembles", 2)),
            critic_num_bins=int(getattr(args, "critic_num_bins", 32)),
            critic_v_min=float(getattr(args, "critic_v_min", -4.0)),
            critic_v_max=float(getattr(args, "critic_v_max", 20.0)),
            critic_use_symlog=bool(getattr(args, "critic_symlog", False)),
            z2_symmetry=z2_sym,
        )
        if (
            "target_critic_alpha" not in sdk_settings
            and getattr(args, "target_critic_alpha", None) is not None
        ):
            sdk_settings["target_critic_alpha"] = float(args.target_critic_alpha)
        if getattr(args, "critic_clip_coef", None) is not None:
            sdk_settings["critic_clip_coef"] = float(args.critic_clip_coef)
        if getattr(args, "fo_desired_kl", None) is not None:
            sdk_settings["fo_desired_kl"] = float(args.fo_desired_kl)
        if getattr(args, "fo_kl_hard_limit", None) is not None:
            sdk_settings["fo_kl_hard_limit"] = float(args.fo_kl_hard_limit)
        if int(getattr(args, "critic_replay_windows", 1)) > 1:
            sdk_settings["critic_replay_windows"] = int(args.critic_replay_windows)
        if int(getattr(args, "input_whitening_interval", 0)) > 0:
            sdk_settings["input_whitening_interval"] = int(
                args.input_whitening_interval
            )
        if use_native_sched:
            sdk_settings["schedule_critic_learning_rate"] = True

        common_ac_kwargs = dict(
            device=str(device),
            optimizer=_optimizer_cfg(
                actor_opt_name, args.actor_lr, muon_lr_mult=muon_lr_mult
            ),
            lr_scheduler=native_lr_scheduler,
            critic_optimizer=_optimizer_cfg(
                critic_opt_name, args.critic_lr, muon_lr_mult=muon_lr_mult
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
        )
        if args.method == "hybrid_apg":
            algo = HybridAPGActorCritic(
                HybridAPGActorCriticCfg(
                    **common_ac_kwargs,
                    fo_actor_coef=float(getattr(args, "hybrid_fo_coef", 1.0)),
                    ppo_actor_coef=float(getattr(args, "hybrid_ppo_coef", 1.0)),
                    ppo_clip_coef=float(getattr(args, "hybrid_ppo_clip_coef", 0.2)),
                    ppo_epochs=int(getattr(args, "hybrid_ppo_epochs", 5)),
                    ppo_minibatches=int(getattr(args, "hybrid_ppo_minibatches", 4)),
                    ppo_ent_coef=float(getattr(args, "hybrid_ppo_ent_coef", 0.005)),
                    ppo_actor_lr=float(getattr(args, "hybrid_ppo_lr", 1e-3)),
                    ppo_desired_kl=getattr(args, "hybrid_ppo_desired_kl", 0.01),
                    ppo_before_fo=bool(getattr(args, "hybrid_ppo_before_fo", True)),
                    fo_stop_update=getattr(args, "hybrid_fo_stop_update", None),
                ),
                policy,
            )
        else:
            algo = APGActorCritic(APGActorCriticCfg(**common_ac_kwargs), policy)
        seg_len = int(args.horizon)
        upd_horizon = int(args.horizon)
        if args.method == "shac":
            strategy = TruncatedBPTTStrategy()
            rollout_mode = "segmented"
            use_cg = False
        elif args.method in ("cg_shac", "shac_bng", "hybrid_apg", "cg_nablapo"):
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

    h2 = getattr(args, "horizon_stage2", None)
    seg_schedule: tuple[tuple[int, int], ...] = (
        ((int(getattr(args, "horizon_switch_update", 240)), int(h2)),)
        if h2 is not None and int(h2) != seg_len
        else ()
    )
    policy_ema_cfg = (
        PolicyEMACfg(
            enabled=True,
            tau_start=float(getattr(args, "policy_ema_tau_start", 0.25)),
            tau_mid=float(getattr(args, "policy_ema_tau_mid", 0.04)),
            tau_end=float(getattr(args, "policy_ema_tau_end", 0.015)),
            mid_update=max(1, int(est_upds * 0.25)),
            end_update=max(2, int(est_upds * 0.80)),
        )
        if bool(getattr(args, "policy_ema", False))
        else None
    )

    trainer_cfg = DifferentiableTrainerCfg(
        segment_length=seg_len,
        update_horizon=upd_horizon,
        rollout_mode=rollout_mode,
        use_cuda_graph=use_cg,
        deterministic_actions=det_actions,
        clip_actions_to_space=True,
        action_adjoint_max_norm=args.action_adjoint_max_norm,
        action_adjoint_clip_quantile=float(
            getattr(args, "action_adjoint_clip_quantile", None) or 0.0
        ),
        normalize_observations=True,
        rollout_seed=rollout_seed,
        policy_ema=policy_ema_cfg,
        segment_length_schedule=seg_schedule,
        policy_amp_dtype=getattr(args, "policy_amp_dtype", None),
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
    """Run APG, SHAC, SHAC-BNG, HybridAPG or legacy NablaPO with shared eval.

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
    rollout_seed = getattr(args, "rollout_seed", None)
    trainer.collector.reset(
        seed=int(args.seed if rollout_seed is None else rollout_seed)
    )
    record.evaluate(trainer.eval_policy, trainer.observation_normalizer, 0, 0, {})
    next_eval = eval_interval
    est_upds = _estimate_total_updates(args, int(env.num_envs), total_steps)
    warmup = _effective_warmup(args, variant)
    use_native_sched = _use_native_scheduler(args, variant)
    actor_sched = (
        make_schedule(algo.optimizer, est_upds, 0.08, warmup)
        if args.cosine_lr and not use_native_sched
        else None
    )
    critic_sched = (
        make_schedule(algo.critic_optimizer, est_upds, 0.10, warmup)
        if args.cosine_lr and not use_native_sched and hasattr(algo, "critic_optimizer")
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
                trainer.eval_policy,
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
