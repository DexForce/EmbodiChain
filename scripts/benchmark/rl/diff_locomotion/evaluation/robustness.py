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
"""Zero-Shot Physical Perturbation Robustness Evaluator (Proposal Metric #7).

Loads a portable checkpoint (``best.pt`` / ``latest.pt``) from any method
(PPO / APG / SHAC / CG-SHAC / AHAC / SuperMimic) and evaluates it zero-shot
on 256 held-out initial scenes across:
- nominal (mass 1.0, friction 1.0)
- mass -20% (0.8) and mass +20% (1.2)
- friction -20% (0.8) and friction +20% (1.2)
- worst corners: (mass 1.2, friction 0.8) and (mass 0.8, friction 1.2)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from ..runners.checkpoints import load_portable_policy, replay_reward
from .metrics import evaluate_velocity_policy

ROBUSTNESS_REGIMES: tuple[tuple[str, float, float], ...] = (
    ("nominal", 1.0, 1.0),
    ("mass_0.8", 0.8, 1.0),
    ("mass_1.2", 1.2, 1.0),
    ("friction_0.8", 1.0, 0.8),
    ("friction_1.2", 1.0, 1.2),
    ("corner_heavy_slippery", 1.2, 0.8),
    ("corner_light_sticky", 0.8, 1.2),
)


def evaluate_checkpoint_robustness(
    ckpt_path: Path,
    *,
    num_scenes: int = 256,
    batch_size: int = 256,
    eval_seed: int = 9999,
    device: str = "cuda:0",
    reward_mode: str | None = None,
) -> dict[str, Any]:
    from ..envs.env import IsaacVelocityDiffEnv

    dev = torch.device(device)
    ckpt, policy, obs_norm = load_portable_policy(ckpt_path, dev)
    task_id = str(ckpt["task_id"])
    reward_mode = replay_reward(ckpt, reward_mode)

    env = IsaacVelocityDiffEnv(
        task_id,
        num_envs=min(num_scenes, batch_size),
        precision_mode="fp32",
        device=dev,
        seed=eval_seed,
        enable_dr=True,
        enable_obs_noise=False,
        enable_push=False,
        enable_physics_dr=False,
        mass_scale_override=1.0,
        friction_scale_override=1.0,
        eval_mode=True,
        reward_mode=reward_mode,
    )
    regimes_out: dict[str, Any] = {}
    try:
        for name, m_scale, f_scale in ROBUSTNESS_REGIMES:
            env.set_robustness_scales(mass_scale=m_scale, friction_scale=f_scale)
            ev = evaluate_velocity_policy(
                env,
                policy,
                obs_normalizer=obs_norm,
                num_scenes=num_scenes,
                eval_seed=eval_seed,
            )
            regimes_out[name] = {
                "mass_scale": m_scale,
                "friction_scale": f_scale,
                **ev,
            }
            print(
                f"[ROBUST][{task_id}][{ckpt['method']} s={ckpt['seed']}][{name:22s}] "
                f"succ={ev['eval_success']*100:5.1f}% surv={ev['eval_survival_rate']*100:5.1f}% "
                f"exy={ev['eval_error_vel_xy']:.3f} eyaw={ev['eval_error_vel_yaw']:.3f}",
                flush=True,
            )
    finally:
        env.close()

    nom_succ = regimes_out["nominal"]["eval_success"]
    single_keys = ("mass_0.8", "mass_1.2", "friction_0.8", "friction_1.2")
    corner_keys = ("corner_heavy_slippery", "corner_light_sticky")
    perturbed = {k: v for k, v in regimes_out.items() if k != "nominal"}
    worst_name = min(perturbed, key=lambda k: perturbed[k]["eval_success"])
    worst_succ = perturbed[worst_name]["eval_success"]
    mean_pert_succ = sum(v["eval_success"] for v in perturbed.values()) / len(perturbed)

    single_pert = {k: regimes_out[k] for k in single_keys if k in regimes_out}
    worst_single = min(single_pert, key=lambda k: single_pert[k]["eval_success"])
    mean_single = sum(v["eval_success"] for v in single_pert.values()) / len(
        single_pert
    )

    corner_pert = {k: regimes_out[k] for k in corner_keys if k in regimes_out}
    worst_corner = min(corner_pert, key=lambda k: corner_pert[k]["eval_success"])
    mean_corner = sum(v["eval_success"] for v in corner_pert.values()) / len(
        corner_pert
    )

    return {
        "checkpoint": str(ckpt_path),
        "task": task_id,
        "method": ckpt["method"],
        "variant": ckpt.get("variant"),
        "training_reward": ckpt.get("reward_mode"),
        "reward_mode": reward_mode,
        "eval_seed": eval_seed,
        "num_scenes": num_scenes,
        "batch_size": batch_size,
        "seed": ckpt["seed"],
        "env_steps": ckpt["env_steps"],
        "nominal_success": nom_succ,
        "mean_single_factor_success": round(mean_single, 4),
        "single_factor_success_drop": round(nom_succ - mean_single, 4),
        "worst_single_factor_regime": worst_single,
        "worst_single_factor_success": single_pert[worst_single]["eval_success"],
        "mean_corner_success": round(mean_corner, 4),
        "worst_corner_regime": worst_corner,
        "worst_corner_success": corner_pert[worst_corner]["eval_success"],
        "mean_perturbed_success": round(mean_pert_succ, 4),
        "mean_success_drop": round(nom_succ - mean_pert_succ, 4),
        "worst_regime": worst_name,
        "worst_success": worst_succ,
        "worst_success_drop": round(nom_succ - worst_succ, 4),
        "regimes": regimes_out,
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description="Zero-Shot Mass/Friction Robustness Evaluator"
    )
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--num-scenes", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-seed", type=int, default=9999)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument(
        "--reward-mode", choices=("diff_smooth", "diff_smooth_v2", "isaac_raw")
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    done_ckpts: set[str] = set()
    if args.resume and out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
        for row in results:
            mode = args.reward_mode or row.get("training_reward")
            if (
                not mode
                or set(row.get("regimes", {}))
                != {name for name, _, _ in ROBUSTNESS_REGIMES}
                or row.get("reward_mode") != mode
                or row.get("eval_seed") != args.eval_seed
                or row.get("num_scenes") != args.num_scenes
                or row.get("batch_size") != args.batch_size
            ):
                raise ValueError(
                    "Cannot resume with different or incomplete evaluation settings."
                )
            done_ckpts.add(row["checkpoint"])

    for c in args.checkpoints:
        if str(c) in done_ckpts:
            print(f"[ROBUST] Skipping completed checkpoint {c}", flush=True)
            continue
        res = evaluate_checkpoint_robustness(
            Path(c),
            num_scenes=args.num_scenes,
            batch_size=args.batch_size,
            eval_seed=args.eval_seed,
            device=args.device,
            reward_mode=args.reward_mode,
        )
        results.append(res)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved robustness report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
