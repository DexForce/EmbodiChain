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
"""Launch one DexSim locomotion run in a fresh output directory."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from ..config import load_variant, require_sdk_support
from ..envs.robots import get_task_spec
from ..envs.runtime import runtime_versions
from .options import build_parser as build_parser
from .options import parse_args as parse_args

__all__ = ["build_parser", "parse_args", "run_training", "main"]


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Build isolated environments and dispatch the selected algorithm.

    Args:
        args: Settings from the suite, variant and command line.

    Returns:
        Metrics and completion status for this run.
    """
    import numpy as np
    import torch

    from ..envs.env import IsaacVelocityDiffEnv
    from .progress import RunRecorder

    if args.method == "ppo":
        from .ppo import train_ppo as run
    elif args.method == "supermimic":
        from .supermimic import train_model as run
    else:
        from .differentiable import train_differentiable as run
    variant = load_variant(args.variant)
    require_sdk_support(variant)
    if args.method == "supermimic" and not args.sm_no_fit_real_values:
        print(
            "Historical SuperMimic control: real-value targets can cross a timeout. See SPEC.md.",
            flush=True,
        )
    t0_process = time.perf_counter()
    model_seed = int(args.seed if args.model_seed is None else args.model_seed)
    rollout_seed = int(args.seed if args.rollout_seed is None else args.rollout_seed)
    torch.manual_seed(model_seed)
    np.random.seed(rollout_seed)
    device = torch.device(args.device)

    spec = get_task_spec(args.task)
    total_steps = int(args.total_steps or spec.default_total_steps)
    eval_interval = int(args.eval_interval or spec.default_eval_interval_steps)
    eval_envs = min(int(args.eval_scenes), int(args.eval_batch_size))

    label = args.variant or args.method
    run_dirname = args.run_name or f"{label}_seed{args.seed}"
    if Path(run_dirname).name != run_dirname or run_dirname in (".", ".."):
        raise ValueError("Use a single run name and select the parent with --out-dir.")
    out_dir = Path(args.out_dir) / args.task / run_dirname
    out_dir.mkdir(parents=True, exist_ok=False)

    record = RunRecorder(args, variant, out_dir, t0_process)
    environments = ExitStack()
    error: BaseException | None = None
    try:
        output_gain = variant.get("sdk_shac", {}).get("output_gain", args.output_gain)
        actor_gain, critic_gain = (
            (0.05, 1.0)
            if output_gain is None
            else (float(output_gain), float(output_gain))
        )
        effective = {
            "args": vars(args),
            "controls": variant,
            "resolved_seeds": {"model_seed": model_seed, "rollout_seed": rollout_seed},
            "resolved_init": {
                "orthogonal_init": True,
                "actor_output_gain": actor_gain,
                "critic_output_gain": critic_gain,
            },
            **runtime_versions(),
            "device": torch.cuda.get_device_name(device),
        }
        if variant.get("measure_fit"):
            effective["sample_seed_base"] = 1_000_000 + 10_000 * args.seed
        (out_dir / "effective.json").write_text(
            json.dumps(effective, indent=2, default=str), encoding="utf-8"
        )
        use_branchless_ckpt = args.method == "apg" and args.apg_mode == "checkpointed"
        env = IsaacVelocityDiffEnv(
            args.task,
            num_envs=args.num_envs,
            precision_mode=args.precision,
            device=device,
            seed=rollout_seed,
            enable_dr=not args.no_dr,
            enable_obs_noise=not args.no_dr,
            enable_push=not args.no_dr,
            enable_physics_dr=bool(args.enable_physics_dr),
            deterministic=bool(args.deterministic),
            enable_multiccd=bool(args.enable_multiccd),
            reward_mode=args.reward_mode,
            eval_mode=False,
            max_episode_steps=args.max_episode_steps,
            vel_shaping_weight=args.vel_shaping_weight,
            force_branchless_step=use_branchless_ckpt,
            policy_only_barrier=bool(getattr(args, "policy_only_barrier", False)),
            failure_branch_prob=float(getattr(args, "failure_branch_prob", 0.0)),
        )
        environments.callback(env.close)
        eval_env = IsaacVelocityDiffEnv(
            args.task,
            num_envs=eval_envs,
            precision_mode="fp32",
            device=device,
            seed=args.seed + 10_000,
            enable_dr=True,
            enable_obs_noise=False,
            enable_push=False,
            enable_physics_dr=False,
            deterministic=False,
            enable_multiccd=bool(args.enable_multiccd),
            reward_mode=args.reward_mode,
            eval_mode=True,
            max_episode_steps=args.max_episode_steps,
        )

        environments.callback(eval_env.close)
        record.bind(env, eval_env)
        run(record, total_steps, eval_interval)
    except torch.cuda.OutOfMemoryError as exc:
        error = exc
    except BaseException as exc:
        error = exc
        raise
    finally:
        elapsed = time.perf_counter() - t0_process
        peak = (
            round(torch.cuda.max_memory_allocated(device) / (1024.0**2), 2)
            if torch.cuda.is_initialized()
            else None
        )
        # Reuse requires a clean shutdown, but the benchmark clock stops above.
        try:
            environments.close()
        except BaseException as cleanup_error:
            if error is None:
                error = cleanup_error
                raise
            error.add_note(f"Environment cleanup also failed: {cleanup_error!r}")
        finally:
            summary = record.finish(elapsed, peak, error)
    return summary


def main() -> None:
    """Train one policy, returning a failure code for incomplete runs."""
    summary = run_training(parse_args())
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)
    if summary["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
