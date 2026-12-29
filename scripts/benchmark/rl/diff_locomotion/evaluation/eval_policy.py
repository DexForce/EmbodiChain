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

from ..runners.checkpoints import load_portable_policy, replay_reward
from .metrics import evaluate_velocity_policy
from .trajectory import Trajectory


def evaluate_checkpoint(
    ckpt_path: Path,
    *,
    num_scenes: int = 256,
    batch_size: int = 256,
    eval_seed: int = 9999,
    reward_mode: str | None = None,
    precision: str = "fp32",
    deterministic: bool = False,
    device: str = "cuda:0",
    normalizer_from: Path | None = None,
    trace_path: Path | None = None,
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
        normalizer_from: Substitute external statistics from the same training run.
        trace_path: Optional new NumPy archive for one evaluation batch.

    Returns:
        Dictionary containing checkpoint metadata and all 256-scene physical metrics.
    """
    from ..envs.env import IsaacVelocityDiffEnv

    if min(num_scenes, batch_size) <= 0:
        raise ValueError("Evaluation requires positive scene and batch sizes.")
    if trace_path and (trace_path.exists() or batch_size < num_scenes):
        raise ValueError(
            "Select a new trace file and evaluate all scenes in a single batch."
        )
    dev = torch.device(device)
    ckpt, policy, obs_norm = load_portable_policy(ckpt_path, dev)
    task_id = str(ckpt["task_id"])
    method = str(ckpt.get("method", "unknown"))
    seed = int(ckpt.get("seed", 0))

    reward_mode = replay_reward(ckpt, reward_mode)
    source = ckpt
    if normalizer_from is not None:
        source, _, replacement = load_portable_policy(normalizer_from, dev)
        for key in (
            "task_id",
            "seed",
            "method",
            "variant",
            "obs_dim",
            "joint_names",
            "policy_class",
        ):
            if source.get(key) != ckpt.get(key):
                raise ValueError(f"Incompatible normalization source: {key}.")
        if obs_norm is None or replacement is None:
            raise ValueError(
                "Both checkpoints must have external observation statistics."
            )
        obs_norm = replacement
    trace = Trajectory() if trace_path else None
    env = IsaacVelocityDiffEnv(
        task_id,
        num_envs=min(int(num_scenes), int(batch_size)),
        precision_mode=precision,
        device=dev,
        seed=(seed if eval_seed == 9999 else eval_seed) + 10000,
        enable_dr=True,
        enable_obs_noise=False,
        enable_push=False,
        enable_physics_dr=False,
        deterministic=bool(deterministic),
        reward_mode=reward_mode,
        eval_mode=True,
        record_tracking=trace is not None,
    )
    try:
        metrics = evaluate_velocity_policy(
            env,
            policy,
            obs_normalizer=obs_norm,
            num_scenes=int(num_scenes),
            eval_seed=int(eval_seed),
            trace=trace,
        )
        counts = (
            trace.save(trace_path, env.spec, metrics)
            if trace is not None and trace_path is not None
            else None
        )
    finally:
        env.close()

    return {
        "checkpoint": str(ckpt_path),
        "task_id": task_id,
        "method": method,
        "variant": ckpt.get("variant"),
        "training_reward": ckpt.get("reward_mode"),
        "reward_mode": reward_mode,
        "normalizer": str(normalizer_from or ckpt_path),
        "normalizer_steps": int(source.get("env_steps", 0)),
        "outcomes": counts,
        "seed": seed,
        "env_steps": int(ckpt.get("env_steps", 0)),
        "num_scenes": int(num_scenes),
        "eval_seed": int(eval_seed),
        "precision": precision,
        "deterministic": bool(deterministic),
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
    p.add_argument(
        "--normalizer-from",
        type=Path,
        help="Use external statistics from another snapshot of this run.",
    )
    p.add_argument(
        "--trace",
        type=Path,
        help="Record one checkpoint and batch, including active frames and commands.",
    )
    p.add_argument("--num-scenes", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-seed", type=int, default=9999)
    p.add_argument(
        "--reward-mode",
        choices=["diff_smooth", "diff_smooth_v2", "isaac_raw"],
        help="Use the recorded mode by default. Required for unlabelled checkpoints.",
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
    parser = build_parser()
    args = parser.parse_args()
    if args.trace and len(args.checkpoints) != 1:
        parser.error("--trace requires one checkpoint.")
    if args.out and args.trace and Path(args.out).resolve() == args.trace.resolve():
        parser.error("Choose distinct output paths for --trace and --out.")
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
            normalizer_from=args.normalizer_from,
            trace_path=args.trace,
        )
        m = res["metrics"]
        print(
            f"[{res['task_id']}][{res['method']} s={res['seed']}] "
            f"primary={m['eval_success']*100:5.1f}% "
            f"strict={m['eval_strict_success']*100:5.1f}% "
            f"surv={m['eval_survival_rate']*100:5.1f}% "
            f"exy={m['eval_error_vel_xy']:.3f} "
            f"eyaw={m['eval_error_vel_yaw']:.3f} "
            f"cslip={m['eval_contact_slip_mps']:.3f} "
            f"work={m['eval_mech_work_jpm']:.1f} J/m",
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
