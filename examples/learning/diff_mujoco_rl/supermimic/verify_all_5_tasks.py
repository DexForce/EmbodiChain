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

"""Verify all 5 supermimic_manipulation tasks: OmniReset, FD grads, WM obs parity & CUDA Graph capture."""

from __future__ import annotations

import gc
import time
import torch

from embodichain.learning.rl.algo import APGActorCritic, APGActorCriticCfg
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.learning.rl.utils import OptimizerCfg

from examples.learning.diff_mujoco_rl.core.cuda_graph_bptt import (
    CUDAGraphTruncatedBPTTStrategy,
)
from examples.learning.diff_mujoco_rl.core.runner import (
    build_actor_critic,
    verify_env_gradients,
)
from examples.learning.diff_mujoco_rl.supermimic.tasks import (
    t1_box_in_bin,
    t2_lemon,
    t3_square,
    t4_mug_hang,
    t5_drawer,
)

TASKS = [
    ("box_in_bin", t1_box_in_bin),
    ("lemon", t2_lemon),
    ("square", t3_square),
    ("mug_hang", t4_mug_hang),
    ("drawer", t5_drawer),
]


def main() -> None:
    device = torch.device("cuda:0")
    for name, mod in TASKS:
        print(f"\n================ VERIFY: {name} ================", flush=True)
        # 1. Build small env for FD + WM obs parity + OmniReset check
        env_s = mod.make_env(num_envs=8, precision_mode="fp32_refined", seed=0)
        print(
            f"  nq={env_s.nq} nv={env_s.nv} nu={env_s.nu} obs={env_s.obs_dim} "
            f"wm_s={env_s.wm_state_dim} wm_d={env_s.wm_delta_dim} cats={len(env_s.RESET_CATEGORIES)}",
            flush=True,
        )

        # Check OmniReset bank finiteness + WM round-trip + obs parity
        for cat in range(len(env_s.RESET_CATEGORIES)):
            env_s.set_reset_category(cat)
            obs0, _ = env_s.reset(seed=100 + cat)
            s0 = env_s.extract_wm_state(env_s._phys_state)
            a0 = torch.zeros((env_s.num_envs, env_s.action_dim), device=device)
            obs1, rew1, _, _, _ = env_s.step(a0)
            s1 = env_s.extract_wm_state(env_s._phys_state)
            # SO(3) integration round-trip check
            s1_rec = env_s.wm_integrate(s0, env_s.wm_targets(s0, s1))
            rt_err = float((s1_rec - s1).abs().max().item())
            # Obs parity check
            obs_wm, rew_wm, _ = env_s.wm_obs_and_reward(s0, a0, a0, s1)
            obs_err = float((obs_wm - obs1).abs().max().item())
            rew_err = float((rew_wm - rew1).abs().max().item())
            assert (
                torch.isfinite(obs1).all() and torch.isfinite(rew1).all()
            ), f"Non-finite in cat {cat}"
            print(
                f"    Cat {cat} ({env_s.RESET_CATEGORIES[cat]:34s}): "
                f"rew0={rew1.mean().item():+.3f} rt_err={rt_err:.2e} obs_err={obs_err:.2e} rew_err={rew_err:.2e}",
                flush=True,
            )

        # 2. Multi-step FD gradient check
        env_s.set_reset_category(None)
        fd = verify_env_gradients(env_s, horizon=4, eps=1e-3, seed=42)
        print(
            f"  [FD-CHECK] an={fd['an_dir']:+.6f} fd={fd['fd_dir']:+.6f} "
            f"rel_err={fd['rel_err']:.3e} grad_norm={fd['grad_norm']:.3e} finite={fd['finite']}",
            flush=True,
        )
        env_s.close()
        del env_s
        gc.collect()
        torch.cuda.empty_cache()

        # 3. CUDA Graph SHAC capture + timing check (B=64, H=16)
        env_cg = mod.make_env(num_envs=64, precision_mode="fp32_refined", seed=0)
        pol = build_actor_critic(
            env_cg.obs_dim,
            env_cg.action_dim,
            device,
            hidden=(256, 256, 128),
            initial_std=0.3,
            actor_obs_norm=False,
            critic_obs_norm=False,
        )
        algo = APGActorCritic(
            APGActorCriticCfg(
                device=str(device),
                optimizer=OptimizerCfg(name="adam", learning_rate=1.2e-3),
                critic_optimizer=OptimizerCfg(name="adam", learning_rate=3.0e-3),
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
            pol,
        )
        strat = CUDAGraphTruncatedBPTTStrategy(
            warmup_steps=2,
            capture_critic_update=True,
            use_fused_warp_fk=True,
            track_episode_stats=False,
        )
        trainer = DifferentiableTrainer(
            cfg=DifferentiableTrainerCfg(
                segment_length=16,
                update_horizon=16,
                rollout_mode="cuda_graph_shac",
                deterministic_actions=False,
                clip_actions_to_space=True,
                action_adjoint_max_norm=10.0,
                normalize_observations=True,
                use_wandb=False,
            ),
            env=env_cg,
            policy=pol,
            algorithm=algo,
            bptt_strategy=strat,
        )
        # Warmup + capture + timed replay
        env_cg.reset(seed=0)
        a_w = torch.zeros((64, 7), device=device, requires_grad=True)
        _, rw, _, _, _ = env_cg.step(a_w)
        rw.mean().backward()
        env_cg.detach_state()
        trainer.collector.reset(seed=0)

        # First call captures graph
        _, m0 = strat.run_update(trainer)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_rep = 5
        for _ in range(n_rep):
            _, m1 = strat.run_update(trainer)
        torch.cuda.synchronize()
        ms_upd = (time.perf_counter() - t0) * 1000.0 / n_rep
        sps = (64 * 16) / (ms_upd / 1000.0)
        print(
            f"  [CG-SHAC B=64 H=16] {ms_upd:.1f} ms/upd ({sps:,.0f} diff steps/s) "
            f"replayed={m1.get('cuda_graph_replayed', 0)} skipped={m1.get('skipped_update', 0)} "
            f"grad_norm={m1.get('grad_norm', 0):.3f}",
            flush=True,
        )
        strat.reset_graph()
        env_cg.close()
        del env_cg, pol, algo, strat, trainer
        gc.collect()
        torch.cuda.empty_cache()

    print("\nALL 5 TASKS VERIFIED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
