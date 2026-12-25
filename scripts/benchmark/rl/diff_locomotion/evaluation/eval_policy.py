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
"""Standalone single/multi-checkpoint 256-scene physical policy evaluator CLI.

Loads portable checkpoints (``latest.pt`` / ``best.pt`` produced by
``runners/train.py``) and runs the exact held-out 256-scene physical benchmark
evaluation (zero observation noise, zero pushes, zero mass/friction DR) so
maintainers can reproduce primary/strict success, velocity tracking errors,
contact slip, and mechanical cost of transport with one command.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from ..envs.env import IsaacVelocityDiffEnv
from .metrics import evaluate_velocity_policy
from .robustness import load_portable_policy


def evaluate_checkpoint(
    ckpt_path: Path,
    *,
    num_scenes: int = 256,
    batch_size: int = 256,
    eval_seed: int = 9999,
    reward_mode: str = "diff_smooth_v2",
    precision: str = "fp32",
    deterministic: bool = False,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Evaluate a single portable locomotion checkpoint on held-out DexSim scenes.

    Args:
        ckpt_path: Path to a portable ``.pt`` checkpoint from ``runners/train.py``.
        num_scenes: Total held-out evaluation scenarios (benchmark default: 256).
        batch_size: Parallel environments per evaluation batch.
        eval_seed: Deterministic evaluation seed (benchmark default: 9999).
        reward_mode: Reward mode logged alongside raw Isaac Lab return.
        precision: DexSim precision mode for evaluation (benchmark default: ``fp32``).
        deterministic: Whether to enable deterministic MuJoCo contact ordering.
        device: Torch CUDA device string.

    Returns:
        Dictionary containing checkpoint metadata and all 256-scene physical metrics.
    """
    dev = torch.device(device)
    ckpt, policy, obs_norm = load_portable_policy(ckpt_path, dev)
    task_id = str(ckpt["task_id"])
    method = str(ckpt.get("method", "unknown"))
    seed = int(ckpt.get("seed", 0))

    env = IsaacVelocityDiffEnv(
        task_id,
        num_envs=min(int(num_scenes), int(batch_size)),
        precision_mode=precision,
        device=dev,
        seed=int(eval_seed),
        enable_dr=True,
        enable_obs_noise=False,
        enable_push=False,
        enable_physics_dr=False,
        deterministic=bool(deterministic),
        reward_mode=reward_mode,
        eval_mode=True,
    )
    try:
        metrics = evaluate_velocity_policy(
            env,
            policy,
            obs_normalizer=obs_norm,
            num_scenes=int(num_scenes),
            eval_seed=int(eval_seed),
        )
    finally:
        env.close()

    return {
        "checkpoint": str(ckpt_path),
        "task_id": task_id,
        "method": method,
        "seed": seed,
        "env_steps": int(ckpt.get("env_steps", 0)),
        "num_scenes": int(num_scenes),
        "eval_seed": int(eval_seed),
        "metrics": metrics,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for single/multi-checkpoint policy evaluation."""
    p = argparse.ArgumentParser(
        description="Evaluate portable DexSim locomotion checkpoints on 256 held-out scenes."
    )
    p.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="One or more portable .pt checkpoints (latest.pt / best.pt).",
    )
    p.add_argument("--num-scenes", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-seed", type=int, default=9999)
    p.add_argument(
        "--reward-mode",
        choices=["diff_smooth", "diff_smooth_v2", "isaac_raw"],
        default="diff_smooth_v2",
    )
    p.add_argument(
        "--precision",
        choices=["fp32", "fp32_refined", "mixed", "fp64"],
        default="fp32",
    )
    p.add_argument("--deterministic", action="store_true", default=False)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output JSON file path to persist evaluation results.",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    results: list[dict[str, Any]] = []
    for raw_path in args.checkpoints:
        res = evaluate_checkpoint(
            Path(raw_path),
            num_scenes=args.num_scenes,
            batch_size=args.batch_size,
            eval_seed=args.eval_seed,
            reward_mode=args.reward_mode,
            precision=args.precision,
            deterministic=args.deterministic,
            device=args.device,
        )
        m = res["metrics"]
        print(
            f"[{res['task_id']}][{res['method']} s={res['seed']}] "
            f"primary={m['eval_success']*100:5.1f}% "
            f"strict={m['eval_strict_success']*100:5.1f}% "
            f"surv={m['eval_survival_rate']*100:5.1f}% "
            f"exy={m['eval_error_vel_xy']:.3f} "
            f"eyaw={m['eval_error_vel_yaw']:.3f} "
            f"cslip={m.get('eval_contact_slip_mps', m['eval_foot_slip_mps']):.3f} "
            f"work={m['eval_work_per_meter']:.1f} J/m",
            flush=True,
        )
        results.append(res)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"WROTE {out_path}", flush=True)


if __name__ == "__main__":
    main()
