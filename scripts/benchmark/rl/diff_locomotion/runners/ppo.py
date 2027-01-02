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
"""Model-free reference on the shared locomotion environment."""

from __future__ import annotations

import math

import torch

from embodichain.learning.rl.algo import PPO, PPOCfg
from embodichain.learning.rl.buffer import RolloutBuffer
from embodichain.learning.rl.collector import SyncCollector
from embodichain.learning.rl.utils import OptimizerCfg

from ..algorithms.networks import build_loco_actor_critic
from .progress import RunRecorder

__all__ = ["train_ppo"]


def train_ppo(record: RunRecorder, total_steps: int, eval_interval: int) -> None:
    """Collect stochastic PPO rollouts and update the policy with the SDK learner.

    Args:
        record: Recorder bound to the separate training and evaluation environments.
        total_steps: Budget in real environment transitions.
        eval_interval: Transitions between evaluations.
    """
    args = record.args
    env = record.env
    device = env.device
    policy = build_loco_actor_critic(
        env.obs_dim,
        env.action_dim,
        device,
        hidden=env.spec.policy_hidden,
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
    record.evaluate(policy, None, 0, 0, {})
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
        params_fin = all(bool(torch.isfinite(p).all()) for p in policy.parameters())
        if not (all_fin and params_fin):
            record.nan_count += 1
        if env_steps >= next_eval or env_steps >= total_steps:
            torch.cuda.synchronize()
            record.evaluate(
                policy,
                None,
                env_steps,
                upd,
                {
                    "actor_loss": actor_l,
                    "value_loss": value_l,
                    "train_loss": actor_l + value_l,
                },
            )
            next_eval += eval_interval
            if record.stopped:
                break
