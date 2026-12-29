# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Measure training-clip risk without writing any evidence back to the learner."""

from __future__ import annotations

import argparse
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
import time

import torch

from embodichain.data_pipeline.datasets.motion import MotionCorpus
from .._components import ScreenCfg
from .._screen import MotionScreen
from .._storage.checkpoint import load_evaluation_state
from .._storage.identity import identity, verify_deployment
from .._world import build_measured_env, build_model
from .physical import prepare_evaluation
from .rollout import load_policy, load_scored_checkpoint

__all__ = ["screen_checkpoint"]


@torch.no_grad()
def screen_checkpoint(
    checkpoint: Path,
    *,
    batch: int = 2048,
    segment: int = 500,
    pre_roll: int = 100,
    start_gap: float | None = None,
    graph: bool = True,
    actor: str | None = None,
) -> dict:
    """Estimate risk on every training clip using frozen FP32 actor and dynamics.

    Args:
        checkpoint: Full training checkpoint including the world model.
        batch: Maximum number of simultaneous prediction windows.
        segment: Scored transitions per window. Zero rolls out whole clips.
        pre_roll: Additional context transitions before each scored window.
        start_gap: Optional override of initial leg clearance in metres.
        graph: Capture a fixed-width CUDA prediction step.
        actor: Optional live or EMA actor in place of the configured evaluation actor.

    Returns:
        Per-clip peak risk, zero-based peak and practice frames, peak body error in
        metres, elapsed prediction time and identity for matched physical scoring.
    """
    cfg = ScreenCfg(batch=batch, segment=segment, pre_roll=pre_roll, graph=graph)
    state, checkpoint_digest = load_scored_checkpoint(
        checkpoint, partial(load_evaluation_state, actor=actor)
    )
    if state["purpose"] != "training":
        raise ValueError("Screening requires a full training checkpoint with dynamics")
    gym, flow = deepcopy(state["gym_config"]), deepcopy(state["config"]["workflow"])
    opts = prepare_evaluation(gym)
    if start_gap is not None:
        opts["start_gap"] = start_gap
    gym["num_envs"] = 1
    flow.update(tf32=False, kind="test")
    flow["execution"]["compile_mode"] = None
    corpus = MotionCorpus(Path(flow["corpus"])) if flow.get("corpus") else None
    digest = state["identity"].get("corpus_digest")
    if (corpus.digest if corpus else None) != digest:
        raise ValueError("Screening requires the original training corpus")
    env = build_measured_env(gym, flow)
    try:
        verify_deployment(state, identity(env))
        m = env.motion
        training = state["identity"]["motion"]
        if m.content_digest != training["content_digest"] or tuple(m.names) != tuple(
            training["names"]
        ):
            raise ValueError("Screening cannot substitute evaluation clips")
        groups = m.names
        if corpus:
            corpus.train.verify(m.content_digest, m.names)
            groups = list(zip(corpus.train.sources, corpus.train.groups, strict=True))
        policy = load_policy(env, state["policy"])
        policy.cfg.amp_bfloat16 = False
        model = build_model(env, flow["method"]["world_model"])
        model.load_state_dict(state["model"]["model"])
        model.cfg.amp_bfloat16 = False
        model.eval()
        torch.cuda.synchronize(env.device)
        torch.cuda.reset_peak_memory_stats(env.device)
        start = time.perf_counter()
        result = MotionScreen(env, model, policy.actor, cfg).run()
        assert result.body_error is not None
        risk, frame, practice, error = (
            result.risk.tolist(),
            (result.peak_frame - m.starts).tolist(),
            (result.practice_frame - m.starts).tolist(),
            result.body_error.tolist(),
        )
        seconds = time.perf_counter() - start
        return dict(
            evaluation_role="training_screen",
            checkpoint_sha256=checkpoint_digest,
            actor_source=state["actor_source"],
            corpus_digest=digest,
            motion_digest=m.content_digest,
            start_gap=env.motion_cfg.start_gap,
            clearance=env.profile.clearance if env.motion_cfg.start_gap else None,
            full_horizon=True,
            segment=segment,
            pre_roll=pre_roll,
            seconds=seconds,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(env.device),
            clips=[
                dict(
                    clip=name,
                    group=json.dumps(group, ensure_ascii=False) if corpus else group,
                    reference_steps=length - 1,
                    risk=r,
                    peak_frame=f,
                    practice_frame=target,
                    body_error_m=e,
                )
                for name, group, length, r, f, target, e in zip(
                    m.names,
                    groups,
                    m.lengths.tolist(),
                    risk,
                    frame,
                    practice,
                    error,
                    strict=True,
                )
            ],
        )
    finally:
        env.close()


def main() -> None:
    """Score a training checkpoint and optionally validate its ranking."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--actor",
        choices=("live", "ema"),
        help="Override the evaluation actor in a full training checkpoint",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--physical", type=Path)
    parser.add_argument("--historical", type=Path)
    parser.add_argument("--fraction", type=float, default=0.15)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--segment", type=int, default=500)
    parser.add_argument("--pre-roll", type=int, default=100)
    parser.add_argument("--start-gap", type=float)
    parser.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.historical and not args.physical:
        parser.error("--historical requires --physical")
    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be in (0,1]")
    if args.output.resolve() in {
        p.resolve() for p in (args.checkpoint, args.physical, args.historical) if p
    }:
        parser.error("Use a separate output path")
    result = screen_checkpoint(
        args.checkpoint,
        actor=args.actor,
        batch=args.batch,
        segment=args.segment,
        pre_roll=args.pre_roll,
        start_gap=args.start_gap,
        graph=args.graph,
    )
    if args.physical:
        from .ranking import compare_screen

        result["comparison"] = compare_screen(
            result,
            json.loads(args.physical.read_text()),
            fraction=args.fraction,
            historical=(
                json.loads(args.historical.read_text()) if args.historical else None
            ),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + chr(10))
