# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""End-to-end SHAC (APGActorCritic) training benchmark on unmodified DiffCartPole-v1.

Compares two differentiable physics backends on the exact same task, policy,
algorithm, and DifferentiableTrainer configuration:
  1. DexUni (closed-source PureMuJoCoFunctionalDynamics analytic adjoint)
  2. ComposableDiffProvider (open-source Newton Featherstone Warp Tape)
"""

from __future__ import annotations

import copy
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from dexsim.engine.newton_physics import ProviderNewtonSolverCfg
from embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_cartpole import (
    DiffCartPoleEnv,
)
from embodichain.extensions.solvers.physics.composable_diff import (
    ComposableDiffProvider,
)
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.sim.cfg import JointDrivePropertiesCfg
from embodichain.learning.rl.algo import APGActorCritic, APGActorCriticCfg
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.learning.rl.policies.registry import build_policy
from embodichain.learning.rl.utils import LRSchedulerCfg, OptimizerCfg

REPO_ROOT = Path(__file__).resolve().parents[2]
CARTPOLE_DIR = (
    REPO_ROOT
    / "extensions/src/embodichain/extensions/benchmarks/model_based_rl/tasks/configs/balance_flight/diff_cartpole"
)
DEVICE = torch.device("cuda:0")


def _build_env_cfg(backend: str, num_envs: int) -> Any:
    raw = yaml.safe_load((CARTPOLE_DIR / "env.yaml").read_text())
    raw["num_envs"] = int(num_envs)
    raw["arena_space"] = 0.0
    raw["enable_ground_plane"] = False
    if backend == "composable_featherstone":
        # Remove MuJoCo-specific contype/conaffinity collision mask and actuator_names
        # authored for DexUni (collision is disabled for both backends on CartPole).
        raw.get("robot", {}).pop("attrs", None)
        raw.get("env", {}).get("differentiation", {}).pop("actuator_names", None)
    cfg = config_to_cfg(raw)
    cfg.sim_cfg.physics_cfg.use_cuda_graph = False
    if backend == "dexuni":
        return cfg
    if backend == "composable_featherstone":
        cfg.sim_cfg.physics_cfg.solver_cfg = ProviderNewtonSolverCfg(
            provider_factory=ComposableDiffProvider,
            options={"integrator": "featherstone", "collision": "none"},
        )
        # Preserve env.yaml zero stiffness/damping/limit_stiffness for exact physics parity with DexUni
        return cfg
    raise ValueError(f"Unknown backend: {backend}")


def _fd_audit(env: DiffCartPoleEnv, horizon: int = 5) -> dict[str, float]:
    """Central finite-difference gradient check over 5 control steps (10 physics steps)."""
    torch.manual_seed(7)
    actions_base = torch.empty((horizon, env.num_envs, 1), device=DEVICE).uniform_(
        -0.5, 0.5
    )

    def eval_env_loss(a_seq: torch.Tensor, e: int) -> torch.Tensor:
        env.reset(seed=42)
        total = torch.zeros((), device=DEVICE)
        for t in range(horizon):
            _, rew, _, _, _ = env.step(a_seq[t])
            total = total + rew[e]
        return total

    # Warmup
    wa = actions_base.clone().requires_grad_(True)
    eval_env_loss(wa, 1).backward()
    torch.cuda.synchronize()

    a_var = actions_base.clone().requires_grad_(True)
    t0 = time.perf_counter()
    loss = eval_env_loss(a_var, 1)
    loss.backward()
    torch.cuda.synchronize()
    step_ms = 1e3 * (time.perf_counter() - t0)
    ad = a_var.grad.detach().clone()

    eps = 2e-3
    rels = []
    for t in (0, 2, 4):
        ap, am = actions_base.clone(), actions_base.clone()
        ap[t, 1, 0] += eps
        am[t, 1, 0] -= eps
        with torch.no_grad():
            fd = (eval_env_loss(ap, 1) - eval_env_loss(am, 1)).item() / (2.0 * eps)
        rels.append(abs(ad[t, 1, 0].item() - fd) / max(abs(fd), 1e-6))
    return {
        "fd_max_rel_err": float(max(rels)),
        "fd_mean_rel_err": float(sum(rels) / len(rels)),
        "five_step_fwd_bwd_ms": float(step_ms),
    }


def _run_shac_backend(
    backend: str,
    *,
    num_envs: int = 64,
    total_updates: int = 50,
    segment_length: int = 16,
    seed: int = 0,
) -> dict[str, Any]:
    print(
        f"\n=== Running DiffCartPole-v1 SHAC on backend={backend} (num_envs={num_envs}, updates={total_updates}) ===",
        flush=True,
    )
    shac_yaml = yaml.safe_load((CARTPOLE_DIR / "agents/shac.yaml").read_text())

    env = DiffCartPoleEnv(_build_env_cfg(backend, num_envs))
    eval_env = DiffCartPoleEnv(_build_env_cfg(backend, 32))
    try:
        fd_stats = _fd_audit(eval_env, horizon=5)
        print(
            f"  [{backend}] FD audit (5 ctrl steps / 10 phys steps): "
            f"max_rel={fd_stats['fd_max_rel_err']:.4%}, mean_rel={fd_stats['fd_mean_rel_err']:.4%}, "
            f"5-step fwd+bwd={fd_stats['five_step_fwd_bwd_ms']:.2f} ms",
            flush=True,
        )

        torch.manual_seed(seed)
        policy = build_policy(
            copy.deepcopy(shac_yaml["policy"]),
            env.single_observation_space,
            env.single_action_space,
            DEVICE,
        )
        algo_cfg = APGActorCriticCfg(
            device="cuda:0",
            optimizer=OptimizerCfg(name="adam", learning_rate=0.002),
            critic_optimizer=OptimizerCfg(name="adam", learning_rate=0.005),
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.0,
            critic_epochs=8,
            critic_minibatches=4,
            max_grad_norm=1.0,
            critic_max_grad_norm=1.0,
            normalize_return=True,
            update_critic_normalization=False,
            skip_nonfinite_updates=True,
            lr_scheduler=LRSchedulerCfg(name="cosine", kwargs={"eta_min": 2.0e-4}),
        )
        algo = APGActorCritic(algo_cfg, policy)

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer_cfg = DifferentiableTrainerCfg(
                segment_length=segment_length,
                update_horizon=segment_length,
                rollout_mode="segmented",
                deterministic_actions=False,
                clip_actions_to_space=True,
                action_adjoint_max_norm=1.0,
                normalize_observations=True,
                rollout_seed=seed,
                checkpoint_dir=tmpdir,
                experiment_name=f"cartpole_{backend}",
                save_frequency_updates=0,
                eval_frequency_steps=40 * segment_length * num_envs,
                num_eval_episodes=32,
                eval_seed=777,
                use_cuda_graph=False,
            )
            trainer = DifferentiableTrainer(
                trainer_cfg,
                env,
                policy,
                algo,
                eval_env=eval_env,
            )
            pre_eval = trainer._evaluate()
            print(f"  [{backend}] Pre-train eval: {pre_eval}", flush=True)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            summary = trainer.train(total_updates=total_updates)
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0

            post_eval = trainer._evaluate()
            print(
                f"  [{backend}] Post-train eval ({wall_s:.2f}s): {post_eval}",
                flush=True,
            )

            total_steps = int(
                summary.get("global_step", total_updates * segment_length * num_envs)
            )
            eval_curve = [
                {
                    "step": int(e.get("global_step", 0)),
                    "avg_reward": float(e.get("eval/avg_reward", 0.0)),
                    "avg_length": float(e.get("eval/avg_length", 0.0)),
                    "success_rate": float(e.get("eval/success_rate", 0.0)),
                }
                for e in trainer.eval_history
            ]
            best_success = max(
                [e["success_rate"] for e in eval_curve]
                + [float(post_eval.get("eval/success_rate", 0.0))]
            )
            best_reward = max(
                [e["avg_reward"] for e in eval_curve]
                + [float(post_eval.get("eval/avg_reward", -1e9))]
            )
            return {
                "backend": backend,
                "eval_curve": eval_curve,
                "best_eval_success_rate": best_success,
                "best_eval_avg_reward": best_reward,
                "num_envs": num_envs,
                "total_updates": total_updates,
                "total_env_steps": total_steps,
                "train_wall_s": float(wall_s),
                "env_steps_per_sec": float(total_steps / max(wall_s, 1e-6)),
                "ms_per_update": float(1e3 * wall_s / max(total_updates, 1)),
                "fd_audit": fd_stats,
                "pre_eval": {
                    k: float(v)
                    for k, v in pre_eval.items()
                    if isinstance(v, (int, float))
                },
                "post_eval": {
                    k: float(v)
                    for k, v in post_eval.items()
                    if isinstance(v, (int, float))
                },
                "last_train_metrics": {
                    k: float(v)
                    for k, v in summary.get("last_train_metrics", {}).items()
                    if isinstance(v, (int, float))
                },
            }
    finally:
        env.close()
        eval_env.close()


def main() -> None:
    results = {}
    for backend in ("dexuni", "composable_featherstone"):
        results[backend] = _run_shac_backend(
            backend,
            num_envs=512,
            total_updates=160,
            segment_length=16,
            seed=0,
        )
    print("\n=== SHAC_JSON_SUMMARY_START ===")
    print(json.dumps(results, indent=2))
    print("=== SHAC_JSON_SUMMARY_END ===")


if __name__ == "__main__":
    main()
