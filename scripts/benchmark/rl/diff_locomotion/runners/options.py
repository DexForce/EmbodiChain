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
"""Resolve command-line options before importing CUDA or the simulator."""

from __future__ import annotations

import argparse
import math

from ..config import load_variant, resolve_train_defaults, uses_window_trace
from ..envs.robots import get_task_spec, list_tasks

__all__ = ["build_parser", "parse_args"]


def build_parser() -> argparse.ArgumentParser:
    """Describe a training run without importing the simulation backend.

    Returns:
        A parser with built-in defaults before resolving a suite or variant.
    """
    p = argparse.ArgumentParser(
        description="Differentiable Locomotion Benchmark Runner", allow_abbrev=False
    )
    p.add_argument(
        "--algo-config",
        type=str,
        default=None,
        help="Optional algorithm YAML config name (under configs/algorithms/) or path.",
    )
    p.add_argument(
        "--suite-config",
        type=str,
        default=None,
        help="Optional benchmark suite YAML config name (under configs/suites/) or path.",
    )
    p.add_argument("--case", help="Case identifier in the selected ablation suite.")
    p.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Named control from configs/experiments/variants.yaml.",
    )
    p.add_argument(
        "--split-gradient",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Reconstruct two disjoint environment gradients for direct or n6.",
    )
    p.add_argument(
        "--trace-substeps",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Record an implicit-PD forward replay in a separate diagnostic run.",
    )
    p.add_argument(
        "--max-updates",
        type=int,
        default=None,
        help="Stop at a rollout prefix without changing the full schedule.",
    )
    p.add_argument("--task", choices=list_tasks())
    p.add_argument(
        "--method",
        choices=[
            "ppo",
            "apg",
            "shac",
            "cg_shac",
            "shac_bng",
            "hybrid_apg",
            "cg_nablapo",
            "ahac",
            "supermimic",
        ],
        default=None,
    )
    p.add_argument("--seed", type=int, default=11)
    p.add_argument(
        "--model-seed",
        type=int,
        default=None,
        help="Optional PR #1493 seed decoupling for policy initialization (defaults to --seed).",
    )
    p.add_argument(
        "--rollout-seed",
        type=int,
        default=None,
        help="Optional PR #1493 seed decoupling for environment rollout RNG (defaults to --seed).",
    )
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--eval-scenes", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--eval-seed", type=int, default=9999)
    p.add_argument("--max-episode-steps", type=int, default=None)
    p.add_argument(
        "--reward-mode",
        choices=["diff_smooth", "diff_smooth_v2", "isaac_raw"],
        default="diff_smooth",
    )
    p.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional output subdir name override",
    )
    p.add_argument("--deterministic", action="store_true", default=False)
    physics = p.add_mutually_exclusive_group()
    physics.add_argument("--enable-physics-dr", action="store_true", default=False)
    physics.add_argument(
        "--no-physics-dr",
        action="store_true",
        help="Disable physics parameter randomization.",
    )
    p.add_argument("--enable-multiccd", action="store_true", default=False)
    # Dual early stopping (Spec v1.0 §5.2)
    p.add_argument("--no-early-stop", action="store_true", default=False)
    p.add_argument("--early-stop-success-th", type=float, default=0.80)
    p.add_argument("--early-stop-converged-extra", type=int, default=10_485_760)
    p.add_argument("--early-stop-nonconv-min-steps", type=int, default=20_971_520)
    p.add_argument("--early-stop-nonconv-window", type=int, default=4)
    p.add_argument(
        "--precision",
        choices=["fp32", "fp32_refined", "mixed", "fp64"],
        default="fp32_refined",
    )
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument(
        "--apg-mode", choices=["truncated", "checkpointed"], default="truncated"
    )
    p.add_argument("--apg-update-horizon", type=int, default=None)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--actor-lr", type=float, default=2e-3)
    p.add_argument("--critic-lr", type=float, default=5e-3)
    p.add_argument("--cosine-lr", action="store_true", default=True)
    p.add_argument("--no-cosine-lr", dest="cosine_lr", action="store_false")
    p.add_argument("--shac-critic-epochs", type=int, default=8)
    p.add_argument("--shac-critic-minibatches", type=int, default=4)
    p.add_argument("--shac-ent-coef", type=float, default=0.0)
    p.add_argument("--shac-init-std", type=float, default=0.3)
    p.add_argument("--apg-init-std", type=float, default=0.2)
    p.add_argument("--action-adjoint-max-norm", type=float, default=10.0)
    # PR #1493 core SDK controls (explicit to prevent silent default drift)
    p.add_argument("--output-gain", type=float, default=None)
    p.add_argument("--target-critic-alpha", type=float, default=None)
    p.add_argument("--critic-clip-coef", type=float, default=None)
    p.add_argument("--schedule-critic-lr", action="store_true", default=False)
    p.add_argument("--fo-desired-kl", type=float, default=None)
    p.add_argument("--fo-kl-hard-limit", type=float, default=None)
    p.add_argument("--graph-chunk-steps", type=int, default=None)
    p.add_argument("--action-adjoint-clip-quantile", type=float, default=None)
    p.add_argument("--advance-rng", action="store_true", default=False)
    # P0/P1 pure analytic gradient upgrades (NorMuon, Twin HL-Gauss, Policy EMA, H-switch, AMP, Z2, Policy-only barrier, Failure pool)
    p.add_argument(
        "--optimizer",
        choices=["adam", "adamw", "normuon"],
        default="adam",
    )
    p.add_argument(
        "--critic-optimizer",
        choices=["adam", "adamw", "normuon"],
        default="adam",
    )
    p.add_argument("--muon-lr-mult", type=float, default=1.0)
    p.add_argument("--input-whitening-interval", type=int, default=0)
    p.add_argument("--distributional-critic", action="store_true", default=False)
    p.add_argument("--critic-num-ensembles", type=int, default=2)
    p.add_argument("--critic-num-bins", type=int, default=32)
    p.add_argument("--critic-v-min", type=float, default=-4.0)
    p.add_argument("--critic-v-max", type=float, default=20.0)
    p.add_argument("--critic-symlog", action="store_true", default=False)
    p.add_argument("--critic-replay-windows", type=int, default=1)
    p.add_argument("--policy-ema", action="store_true", default=False)
    p.add_argument("--policy-ema-tau-start", type=float, default=0.25)
    p.add_argument("--policy-ema-tau-mid", type=float, default=0.04)
    p.add_argument("--policy-ema-tau-end", type=float, default=0.015)
    p.add_argument("--horizon-stage2", type=int, default=None)
    p.add_argument("--horizon-switch-update", type=int, default=240)
    p.add_argument(
        "--policy-amp-dtype",
        choices=["bfloat16", "float16"],
        default=None,
    )
    p.add_argument("--policy-only-barrier", action="store_true", default=False)
    p.add_argument("--failure-branch-prob", type=float, default=0.0)
    p.add_argument("--z2-symmetry", action="store_true", default=False)
    # PR #1492 bounded natural-gradient SHAC (shac_bng) controls
    p.add_argument("--shac-bng-limit", type=float, default=0.02)
    p.add_argument("--shac-bng-relative-clip", type=float, default=3.0)
    p.add_argument("--shac-bng-damping", type=float, default=0.02)
    p.add_argument("--shac-bng-iterations", type=int, default=16)
    p.add_argument("--shac-bng-warmup", type=int, default=20)
    # PR #1493 HybridAPGActorCritic (hybrid_apg) controls
    p.add_argument("--hybrid-fo-coef", type=float, default=1.0)
    p.add_argument("--hybrid-ppo-coef", type=float, default=1.0)
    p.add_argument("--hybrid-ppo-clip-coef", type=float, default=0.2)
    p.add_argument("--hybrid-ppo-epochs", type=int, default=5)
    p.add_argument("--hybrid-ppo-minibatches", type=int, default=4)
    p.add_argument("--hybrid-ppo-lr", type=float, default=1e-3)
    p.add_argument("--hybrid-ppo-ent-coef", type=float, default=0.005)
    p.add_argument("--hybrid-ppo-desired-kl", type=float, default=0.01)
    p.add_argument(
        "--hybrid-ppo-before-fo",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--hybrid-fo-stop-update", type=int, default=None)
    p.add_argument("--hybrid-init-std", type=float, default=0.3)
    p.add_argument("--nabla-kappa", type=float, default=3.0)
    p.add_argument("--nabla-step-rms", type=float, default=0.08)
    p.add_argument(
        "--nabla-step-rms-final",
        type=float,
        default=None,
        help="Optional cosine-annealing final RMS step radius (None => constant target_step_rms)",
    )
    p.add_argument("--nabla-anneal-start-frac", type=float, default=0.30)
    p.add_argument("--nabla-steps", type=int, default=6)
    p.add_argument("--nabla-minibatch-size", type=int, default=0)
    p.add_argument("--nabla-action-bound", type=float, default=6.0)
    p.add_argument("--ahac-contact-threshold", type=float, default=None)
    # PPO hyperparameters (Isaac Lab v3.0.0 defaults)
    p.add_argument("--ppo-horizon", type=int, default=24)
    p.add_argument("--ppo-epochs", type=int, default=5)
    p.add_argument("--ppo-minibatches", type=int, default=4)
    p.add_argument("--ppo-lr", type=float, default=1e-3)
    p.add_argument("--ppo-ent-coef", type=float, default=0.01)
    p.add_argument("--ppo-desired-kl", type=float, default=0.01)
    # SuperMimic hyperparameters (scaled for B=4096 unified Spec v1.0)
    p.add_argument("--sm-buffer-steps", type=int, default=256)
    p.add_argument("--sm-collect-steps", type=int, default=16)
    p.add_argument("--sm-warmup-steps", type=int, default=32)
    p.add_argument("--sm-wm-warmup-frac", type=float, default=0.06)
    p.add_argument("--sm-wm-window", type=int, default=4)
    p.add_argument("--sm-wm-batch", type=int, default=2048)
    p.add_argument("--sm-wm-updates", type=int, default=24)
    p.add_argument("--sm-wm-lr", type=float, default=4e-4)
    p.add_argument("--sm-error-floor", type=float, default=5e-3)
    p.add_argument("--sm-actor-lr", type=float, default=3e-4)
    p.add_argument("--sm-critic-lr", type=float, default=1e-3)
    p.add_argument("--sm-action-bound", type=float, default=3.0)
    p.add_argument("--sm-no-fit-real-values", action="store_true")
    p.add_argument("--sm-imagine-batch", type=int, default=2048)
    p.add_argument("--sm-policy-updates", type=int, default=8)
    # Ablations / output
    p.add_argument("--vel-shaping-weight", type=float, default=0.0)
    p.add_argument("--no-dr", action="store_true")
    p.add_argument("--out-dir", type=str, default="outputs/diff_locomotion/runs")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Apply a suite, one optional control, then explicit parameter overrides.

    Args:
        argv: Training flags, or None to read the process arguments.

    Returns:
        A self-contained argument namespace for one training run.
    """
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for key in ("algo-config", "suite-config", "method", "variant", "case"):
        pre.add_argument("--" + key)
    selected, _ = pre.parse_known_args(argv)
    p = build_parser()
    if selected.case and selected.variant:
        p.error("Choose one of --case and --variant.")
    try:
        variant = load_variant(selected.variant)
        if variant and selected.method and selected.method != variant["method"]:
            p.error("--method and --variant select different algorithms.")
        suite = selected.suite_config
        if selected.case:
            suite = suite or "ablations"
        elif variant:
            suite = suite or "spec_v1_1"
        defaults = resolve_train_defaults(
            algo_config=selected.algo_config,
            suite_config=suite,
            case=selected.case,
            method=selected.method or variant.get("method"),
        )
    except (ValueError, FileNotFoundError, KeyError) as err:
        p.error(str(err))
    defaults.update(variant.get("train_args", {}))
    p.set_defaults(suite_config=suite, **defaults)
    args = p.parse_args(argv)
    if args.variant != selected.variant:
        p.error("Choose the variant explicitly with --variant.")
    if not args.task or not args.method:
        p.error(
            "Specify a task and method with --task and --method, --algo-config, --variant or --case."
        )
    if args.case and (args.task, args.seed) != (defaults["task"], defaults["seed"]):
        p.error("The selected case fixes both task and seed.")
    if args.max_updates is not None and (
        args.max_updates <= 0
        or args.method not in ("cg_shac", "shac_bng", "hybrid_apg", "cg_nablapo")
    ):
        p.error(
            "--max-updates requires a positive CG-SHAC, SHAC-BNG, HybridAPG or CG-NablaPO prefix."
        )
    if getattr(args, "split_gradient", False) and (
        args.variant not in ("direct", "n6")
        or args.num_envs < 2
        or (args.variant == "n6" and args.nabla_minibatch_size)
    ):
        p.error(
            "--split-gradient requires direct or full-batch n6 and at least two environments."
        )
    if variant.get("clip_during_bptt") and not (
        math.isfinite(args.action_adjoint_max_norm) and args.action_adjoint_max_norm > 0
    ):
        p.error("The step limit control needs a finite positive adjoint limit.")
    if args.nabla_steps < 1 or args.nabla_minibatch_size < 0:
        p.error("Actor regression requires positive steps and nonnegative batch size.")
    if args.no_physics_dr:
        args.enable_physics_dr = False
    if getattr(args, "trace_substeps", False) and (
        not uses_window_trace(variant)
        or get_task_spec(args.task).actuator_cfg is not None
        or args.enable_physics_dr
        or args.enable_multiccd
        or args.deterministic
        or args.precision != "fp32_refined"
    ):
        p.error(
            "--trace-substeps needs a window diagnostic variant, implicit PD, "
            "fp32_refined and the default physics settings."
        )
    if args.enable_physics_dr and args.no_dr:
        p.error("--enable-physics-dr conflicts with --no-dr.")
    for key in (
        "num_envs",
        "eval_scenes",
        "eval_batch_size",
        "total_steps",
        "eval_interval",
        "max_episode_steps",
        "horizon",
        "ppo_horizon",
        "ppo_epochs",
        "ppo_minibatches",
        "shac_critic_epochs",
        "shac_critic_minibatches",
        "sm_collect_steps",
        "sm_wm_window",
        "sm_wm_batch",
        "sm_imagine_batch",
        "early_stop_nonconv_window",
    ):
        value = getattr(args, key)
        if value is not None and value <= 0:
            p.error(f"--{key.replace('_','-')} must be positive.")
    if args.method == "supermimic":
        initial = max(args.sm_warmup_steps, args.sm_wm_window + 2) * args.num_envs
        if (
            args.total_steps or get_task_spec(args.task).default_total_steps
        ) <= initial:
            p.error("SuperMimic needs a budget beyond its initial replay collection.")
        if args.sm_buffer_steps < args.sm_wm_window:
            p.error("The replay buffer must hold at least one full world-model window.")
        if min(args.sm_policy_updates, args.sm_wm_updates, args.sm_warmup_steps) < 0:
            p.error("SuperMimic update and warmup counts cannot be negative.")
    if args.method in ("cg_shac", "shac_bng", "hybrid_apg", "cg_nablapo"):
        total = args.total_steps or get_task_spec(args.task).default_total_steps
        rows = args.num_envs * args.horizon
        windows = (total + rows - 1) // rows
        if args.max_updates and args.max_updates > windows:
            p.error("--max-updates exceeds the full schedule.")
        effective_warmup = variant.get(
            "warmup", args.shac_bng_warmup if args.method == "shac_bng" else 0
        )
        if args.cosine_lr and not 0 <= effective_warmup < windows:
            p.error(
                "The schedule must exceed warmup. Use --max-updates for short prefixes."
            )
        if args.method == "cg_nablapo" and args.nabla_minibatch_size > rows:
            p.error(
                "The actor minibatch exceeds the rollout. Use zero for a full batch."
            )
    return args
