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

"""1:1 micro-benchmark: FD gradient + Eager SHAC vs CG-SHAC throughput on S1-S5."""

from __future__ import annotations

import gc
import time

import torch

from embodichain.learning.rl.algo import APGActorCritic, APGActorCriticCfg
from embodichain.learning.rl.bptt import TruncatedBPTTStrategy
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
from examples.learning.diff_mujoco_rl.tasks import (
    push_cube,
    air_hover,
    cart_pole,
    ur10_push,
    ant,
    quad_hover,
    lab_openarm,
    lab_franka,
    lab_arl,
    lab_humanoid,
    lab_ant,
    lab_cartpole_showcase,
    lab_cartpole,
    s1_bimanual_flip,
    s2_dex_inhand_cube,
    s3_arm_peg_insert,
    s4_quadruped_track,
    s5_force_slide,
)

CASES = [
    ("s4_quadruped_track", s4_quadruped_track, 64, "fp32_refined"),
    ("s4_quadruped_track", s4_quadruped_track, 256, "fp32"),
    ("s5_force_slide", s5_force_slide, 64, "fp32_refined"),
    ("s3_arm_peg_insert", s3_arm_peg_insert, 128, "fp32_refined"),
    ("s2_dex_inhand_cube", s2_dex_inhand_cube, 256, "fp32_refined"),
    ("s1_bimanual_flip", s1_bimanual_flip, 256, "fp32_refined"),
    ("push_cube", push_cube, 64, "fp32_refined"),
    ("air_hover", air_hover, 64, "fp32_refined"),
    ("cart_pole", cart_pole, 64, "fp32_refined"),
    ("ur10_push", ur10_push, 64, "fp32_refined"),
    ("ant", ant, 64, "fp32_refined"),
    ("quad_hover", quad_hover, 64, "fp32_refined"),
    ("lab_openarm", lab_openarm, 64, "fp32_refined"),
    ("lab_franka", lab_franka, 64, "fp32_refined"),
    ("lab_arl", lab_arl, 64, "fp32_refined"),
    ("lab_humanoid", lab_humanoid, 64, "fp32_refined"),
    ("lab_ant", lab_ant, 64, "fp32_refined"),
    ("lab_cartpole_showcase", lab_cartpole_showcase, 64, "fp32_refined"),
    ("lab_cartpole", lab_cartpole, 64, "fp32_refined"),
]


def main() -> None:
    seen_fd = set()
    for name, mod, B, prec in CASES:
        print(f"\n=== VERIFY {name} (B={B}, prec={prec}) ===", flush=True)
        if name not in seen_fd:
            seen_fd.add(name)
            env_fd = mod.make_env(8, prec, 0)
            fd = verify_env_gradients(env_fd, horizon=4, eps=1e-3, seed=42)
            print(
                f"  [FD] an={fd['an_dir']:+.6f} fd={fd['fd_dir']:+.6f} "
                f"rel={fd['rel_err']:.3e} fin={fd['finite']}",
                flush=True,
            )
            env_fd.close()
            del env_fd
            gc.collect()
            torch.cuda.empty_cache()

        env = mod.make_env(B, prec, 0)
        hidden = tuple(mod.TASK_SPEC.get("hidden", (256, 128)))
        pol = build_actor_critic(
            env.obs_dim,
            env.action_dim,
            torch.device("cuda:0"),
            hidden=hidden,
            initial_std=0.3,
            actor_obs_norm=False,
            critic_obs_norm=False,
        )
        algo = APGActorCritic(
            APGActorCriticCfg(
                device="cuda:0",
                optimizer=OptimizerCfg(name="adam", learning_rate=1e-3),
                critic_optimizer=OptimizerCfg(name="adam", learning_rate=3e-3),
                gamma=0.99,
                gae_lambda=0.95,
                max_grad_norm=1.0,
                critic_max_grad_norm=1.0,
                critic_epochs=8,
                critic_minibatches=4,
                ent_coef=0.0,
                normalize_return=True,
                update_critic_normalization=False,
                skip_nonfinite_updates=True,
            ),
            pol,
        )

        eager = TruncatedBPTTStrategy()
        tr_e = DifferentiableTrainer(
            cfg=DifferentiableTrainerCfg(
                segment_length=16,
                update_horizon=16,
                rollout_mode="truncated_bptt",
                deterministic_actions=False,
                clip_actions_to_space=True,
                action_adjoint_max_norm=10.0,
                normalize_observations=True,
                use_wandb=False,
            ),
            env=env,
            policy=pol,
            algorithm=algo,
            bptt_strategy=eager,
        )
        tr_e.collector.reset(seed=0)
        for _ in range(2):
            eager.run_update(tr_e)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_e = 6
        for _ in range(n_e):
            eager.run_update(tr_e)
        torch.cuda.synchronize()
        ms_e = 1000.0 * (time.perf_counter() - t0) / n_e

        cg = CUDAGraphTruncatedBPTTStrategy(
            warmup_steps=2,
            capture_critic_update=True,
            use_fused_warp_fk=True,
            track_episode_stats=False,
        )
        tr_c = DifferentiableTrainer(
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
            env=env,
            policy=pol,
            algorithm=algo,
            bptt_strategy=cg,
        )
        tr_c.collector.reset(seed=0)
        for _ in range(4):
            cg.run_update(tr_c)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_c = 15
        rep, skp = 0.0, 0.0
        for _ in range(n_c):
            _, m = cg.run_update(tr_c)
            rep += float(m.get("cuda_graph_replayed", 0.0))
            skp += float(m.get("skipped_update", 0.0))
        torch.cuda.synchronize()
        ms_c = 1000.0 * (time.perf_counter() - t0) / n_c
        tps = (16 * B) / (ms_c / 1000.0)
        print(
            f"  [PERF] Eager={ms_e:.2f} ms/upd | CG-SHAC={ms_c:.2f} ms/upd "
            f"({tps:,.0f} diff steps/s) | speedup={ms_e/ms_c:.2f}x | "
            f"replayed={rep/n_c:.1f} skipped={skp/n_c:.1f}",
            flush=True,
        )
        cg.reset_graph()
        env.close()
        del env, pol, algo, eager, tr_e, cg, tr_c
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
