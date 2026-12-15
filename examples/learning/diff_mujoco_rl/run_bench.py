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

"""Unified CLI entrypoint for APG / SHAC / AHAC / Checkpointed-BPTT vs PPO benchmarks."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

from examples.learning.diff_mujoco_rl.core import (
    BenchConfig,
    run_benchmark,
    verify_env_gradients,
)

TASK_MODULES: dict[str, str] = {
    "s1_bimanual_flip": "examples.learning.diff_mujoco_rl.tasks.s1_bimanual_flip",
    "s2_dex_inhand_cube": "examples.learning.diff_mujoco_rl.tasks.s2_dex_inhand_cube",
    "s3_arm_peg_insert": "examples.learning.diff_mujoco_rl.tasks.s3_arm_peg_insert",
    "s4_quadruped_track": "examples.learning.diff_mujoco_rl.tasks.s4_quadruped_track",
    "s5_force_slide": "examples.learning.diff_mujoco_rl.tasks.s5_force_slide",
}


def load_task(name: str):
    if name not in TASK_MODULES:
        raise ValueError(f"Unknown task {name!r}; available: {sorted(TASK_MODULES)}")
    return importlib.import_module(TASK_MODULES[name])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run APG/SHAC/AHAC/Checkpointed-BPTT vs PPO benchmarks on diff-MuJoCo."
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="s4_quadruped_track,s5_force_slide,s3_arm_peg_insert,s1_bimanual_flip,s2_dex_inhand_cube",
        help="Comma-separated list of task names.",
    )
    parser.add_argument(
        "--algos",
        type=str,
        default="shac,ahac,ppo",
        help="Comma-separated list of algorithms: shac,ahac,apg,checkpointed_shac,ppo",
    )
    parser.add_argument(
        "--seeds", type=str, default="0,1", help="Comma-separated seeds."
    )
    parser.add_argument(
        "--num-envs", type=int, default=0, help="Override num_envs (0=task default)."
    )
    parser.add_argument(
        "--total-steps",
        type=int,
        default=0,
        help="Override total_steps for APG/SHAC/AHAC (0=task default).",
    )
    parser.add_argument(
        "--ppo-steps",
        type=int,
        default=0,
        help="Override total_steps for PPO (0=same or task ppo_total_steps).",
    )
    parser.add_argument(
        "--eval-interval", type=int, default=0, help="Override eval_interval_steps."
    )
    parser.add_argument(
        "--ppo-eval-interval",
        type=int,
        default=0,
        help="Override eval_interval_steps for PPO.",
    )
    parser.add_argument(
        "--precision", type=str, default="fp32_refined", help="Precision mode."
    )
    parser.add_argument(
        "--cosine-lr",
        action="store_true",
        help="Enable cosine LR decay for APG/SHAC/AHAC.",
    )
    parser.add_argument("--out-dir", type=str, default="outputs/diff_mujoco_rl_bench")
    parser.add_argument(
        "--verify-fd",
        action="store_true",
        help="Run FD gradient verification before training.",
    )
    parser.add_argument("--smoke", action="store_true", help="Quick smoke test mode.")
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    algos = [a.strip() for a in args.algos.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    summary: list[dict[str, Any]] = []
    for tname in tasks:
        mod = load_task(tname)
        spec: dict[str, Any] = dict(getattr(mod, "TASK_SPEC", {}))
        if args.verify_fd:
            env_fd = mod.make_env(8, args.precision, 0)
            fd = verify_env_gradients(env_fd, horizon=4)
            print(f"[FD-CHECK] {tname}: {fd}", flush=True)
            del env_fd

        for algo in algos:
            for seed in seeds:
                num_envs = args.num_envs or int(spec.get("num_envs", 256))
                total_steps = args.total_steps or int(spec.get("total_steps", 300_000))
                eval_iv = args.eval_interval or int(
                    spec.get("eval_interval_steps", 25_000)
                )
                if args.smoke:
                    num_envs = min(num_envs, 64)
                    total_steps = 16_384
                    eval_iv = 8_192

                if algo == "ppo" and not args.smoke:
                    if args.ppo_steps > 0:
                        total_steps = args.ppo_steps
                    elif args.total_steps == 0:
                        total_steps = int(spec.get("ppo_total_steps", total_steps))
                    if args.ppo_eval_interval > 0:
                        eval_iv = args.ppo_eval_interval
                    elif args.eval_interval == 0:
                        eval_iv = int(spec.get("ppo_eval_interval_steps", eval_iv))

                cfg = BenchConfig(
                    task_name=tname,
                    algo=algo,
                    num_envs=num_envs,
                    eval_envs=int(spec.get("eval_envs", 64)),
                    total_steps=total_steps,
                    eval_interval_steps=eval_iv,
                    horizon=int(spec.get("horizon", 16)),
                    gamma=float(spec.get("gamma", 0.99)),
                    gae_lambda=float(spec.get("gae_lambda", 0.95)),
                    actor_lr=float(spec.get("actor_lr", 2e-3)),
                    critic_lr=float(spec.get("critic_lr", 5e-3)),
                    ppo_lr=float(spec.get("ppo_lr", 5e-4)),
                    ppo_horizon=int(spec.get("ppo_horizon", 32)),
                    ppo_epochs=int(spec.get("ppo_epochs", 5)),
                    ppo_minibatches=int(spec.get("ppo_minibatches", 4)),
                    ppo_ent_coef=float(spec.get("ppo_ent_coef", 0.005)),
                    ppo_desired_kl=float(spec.get("ppo_desired_kl", 0.015)),
                    shac_ent_coef=float(spec.get("shac_ent_coef", 0.0)),
                    shac_critic_epochs=int(spec.get("shac_critic_epochs", 8)),
                    action_adjoint_max_norm=float(
                        spec.get("action_adjoint_max_norm", 10.0)
                    ),
                    ahac_min_segment=int(spec.get("ahac_min_segment", 4)),
                    ahac_contact_threshold=spec.get("ahac_contact_threshold", None),
                    hidden=tuple(spec.get("hidden", (256, 128))),
                    seed=seed,
                    precision_mode=args.precision,
                    cosine_lr=args.cosine_lr,
                    out_dir=args.out_dir,
                )
                res = run_benchmark(mod.make_env, cfg)
                last = res["records"][-1]
                best = max(res["records"], key=lambda r: r["eval_return"])
                summary.append(
                    {
                        "task": tname,
                        "algo": algo,
                        "seed": seed,
                        "final_steps": last["env_steps"],
                        "final_wall_sec": last["wall_sec"],
                        "final_return": last["eval_return"],
                        "best_return": best["eval_return"],
                        "best_return_steps": best["env_steps"],
                        "best_return_wall": best["wall_sec"],
                        "final_success": last["eval_success"],
                        "best_success": max(r["eval_success"] for r in res["records"]),
                    }
                )

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n=== SUMMARY ===", flush=True)
    for row in summary:
        print(
            f"  {row['task']:20s} | {row['algo']:16s} s={row['seed']} | "
            f"best_ret={row['best_return']:8.2f} (@{row['best_return_steps']:7d} steps, {row['best_return_wall']:5.1f}s) | "
            f"best_succ={row['best_success']*100:5.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
