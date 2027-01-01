# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Build benchmark strategies without changing EmbodiChain learner defaults."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Any

from embodichain.learning.rl.bptt import TruncatedBPTTStrategy

from ..config import uses_local_update
from .rollout import LOCOMOTION_RNG_KEYS

__all__ = ["graph_strategy", "gradual_normalizer"]


def graph_strategy(
    args: Namespace, variant: dict[str, Any], total: int, out_dir: Path
) -> TruncatedBPTTStrategy:
    """Choose the native, bounded natural-gradient, hybrid, or legacy strategy.

    Args:
        args: Fully resolved benchmark arguments.
        variant: Optional named experimental controls.
        total: Planned full number of physics windows.
        out_dir: Exclusive run directory for optional diagnostics.

    Returns:
        One strategy instance that owns its graph state.
    """
    advance_rng = bool(
        variant.get("advance_rng", False) or getattr(args, "advance_rng", False)
    )
    preserve_rng = LOCOMOTION_RNG_KEYS if advance_rng else None
    chunk_steps = getattr(args, "graph_chunk_steps", None)

    if args.method == "hybrid_apg":
        return TruncatedBPTTStrategy(
            use_cuda_graph=True,
            warmup_steps=2,
            capture_critic_update=False,
            graph_chunk_steps=chunk_steps,
            preserve_rng_keys=preserve_rng,
        )
    if args.method == "shac_bng":
        from .shac import ExperimentalSHACStrategy, SHACUpdateCfg

        shac_overrides = dict(variant.get("shac", {}))
        cfg = SHACUpdateCfg(
            direction=shac_overrides.pop("direction", "natural"),
            fixed_std=shac_overrides.pop("fixed_std", True),
            limit=shac_overrides.pop(
                "limit", float(getattr(args, "shac_bng_limit", 0.02))
            ),
            relative_clip=shac_overrides.pop(
                "relative_clip", float(getattr(args, "shac_bng_relative_clip", 3.0))
            ),
            damping=shac_overrides.pop(
                "damping", float(getattr(args, "shac_bng_damping", 0.02))
            ),
            iterations=shac_overrides.pop(
                "iterations", int(getattr(args, "shac_bng_iterations", 16))
            ),
            **shac_overrides,
        )
        warmup = int(variant.get("warmup", getattr(args, "shac_bng_warmup", 20)))
        return ExperimentalSHACStrategy(
            cfg,
            total_updates=total,
            warmup=warmup,
            advance_rng=advance_rng,
            graph_chunk_steps=chunk_steps,
        )
    if args.method == "cg_shac":
        if not uses_local_update(variant):
            return TruncatedBPTTStrategy(
                use_cuda_graph=True,
                warmup_steps=2,
                capture_critic_update=True,
                graph_chunk_steps=chunk_steps,
                preserve_rng_keys=preserve_rng,
            )
        from .shac import ExperimentalSHACStrategy, SHACUpdateCfg

        return ExperimentalSHACStrategy(
            SHACUpdateCfg(**variant.get("shac", {})),
            total_updates=total,
            warmup=variant.get("warmup", 0),
            advance_rng=advance_rng,
            graph_chunk_steps=chunk_steps,
        )
    if args.method != "cg_nablapo":
        raise ValueError(f"Unsupported graph method {args.method}.")
    from .nablapo import CUDAGraphNablaPOStrategy

    measure = variant.get("measure_fit", False)
    return CUDAGraphNablaPOStrategy(
        step_adjoint_limit=(
            args.action_adjoint_max_norm if variant.get("clip_during_bptt") else 0.0
        ),
        median_kappa=args.nabla_kappa,
        target_step_rms=args.nabla_step_rms,
        target_step_rms_final=args.nabla_step_rms_final,
        anneal_start_frac=args.nabla_anneal_start_frac,
        total_updates=total,
        target_steps=args.nabla_steps,
        target_minibatch_size=args.nabla_minibatch_size,
        target_action_bound=args.nabla_action_bound,
        advance_rng=advance_rng,
        sample_seed=args.seed if measure else None,
        fit_log=out_dir / "fit.jsonl" if measure else None,
    )


def gradual_normalizer(env: Any, variant: dict[str, Any]) -> Any:
    """Build an alternative normalizer for the single gradual control.

    Args:
        env: Environment exposing a flat observation space.
        variant: Selected trial settings.

    Returns:
        The slow statistics control, or None for the trainer default.
    """
    if variant.get("shac", {}).get("startup") != "gradual":
        return None
    from ..experiments.startup import GradualNormalizer

    return GradualNormalizer(
        env.single_observation_space.shape[-1],
        env.device,
        getattr(env, "observation_normalize_mask", None),
    )
