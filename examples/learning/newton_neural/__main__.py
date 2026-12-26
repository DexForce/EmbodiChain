# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Command-line entry point for optional Newton Neural workflows."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="embodichain run-example learning/newton_neural",
        description="Record, train, audit, and benchmark upstream Newton Neural checkpoints.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    record = commands.add_parser(
        "record", help="Record Cartpole or Ant reference trajectories."
    )
    record.add_argument("--robot", choices=("cartpole", "ant"), required=True)
    record.add_argument("--worlds", type=int, default=64)
    record.add_argument("--frames", type=int, default=256)
    record.add_argument("--seed", type=int, default=42)
    record.add_argument("--device", default="cuda:0")
    record.add_argument("--output", type=Path, required=True)

    train = commands.add_parser(
        "train", help="Fit a FlashNeRD checkpoint on recorded trajectories."
    )
    train.add_argument("--updates", type=int, default=2000)
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--noise", type=float, default=0.1)
    train.add_argument("--learning-rate", type=float, default=2e-3)
    train.add_argument("--compile-loss", action="store_true")
    train.add_argument("--seed", type=int, default=100)
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--output", type=Path, required=True)

    audit = commands.add_parser(
        "audit", help="Audit open-loop rollout error and live native stepping."
    )
    audit.add_argument("--worlds", type=int, default=16)
    audit.add_argument("--legacy-checkpoint", type=Path, default=None)
    audit.add_argument(
        "--precision", choices=("fp32", "tf32", "fp16", "bf16"), default="fp32"
    )
    audit.add_argument("--compile", action="store_true")
    audit.add_argument("--outer-cuda-graph", action="store_true")
    audit.add_argument("--inner-cuda-graph", action="store_true")
    audit.add_argument("--device", default="cuda:0")
    audit.add_argument("--output", type=Path, required=True)

    setup = commands.add_parser(
        "anymal-setup",
        help="Build normalized ANYmal-C checkpoint and matched PPO benchmark configs.",
    )
    setup.add_argument("--contact-mode", choices=("probes", "set"), default="probes")
    setup.add_argument(
        "--precision", choices=("fp32", "tf32", "fp16", "bf16"), default="fp16"
    )
    setup.add_argument("--inner-cuda-graph", action="store_true")
    setup.add_argument("--no-compile", action="store_true")
    setup.add_argument("--record-episode-outcomes", action="store_true")
    setup.add_argument("--train-updates", type=int, default=0)
    setup.add_argument("--seed", type=int, default=42)
    setup.add_argument("--device", default="cuda:0")
    setup.add_argument("--output", type=Path, required=True)

    bench = commands.add_parser(
        "anymal-bench",
        help="Run alternating DexUni vs Newton Neural ANYmal-C PPO throughput benchmarks.",
    )
    bench.add_argument("--envs", type=int, default=4096)
    bench.add_argument("--steps", type=int, default=24)
    bench.add_argument("--warmup", type=int, default=3)
    bench.add_argument("--updates", type=int, default=50)
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--contact-mode", choices=("probes", "set"), default="probes")
    bench.add_argument(
        "--precision", choices=("fp32", "tf32", "fp16", "bf16"), default="fp16"
    )
    bench.add_argument("--inner-cuda-graph", action="store_true")
    bench.add_argument("--record-episode-outcomes", action="store_true")
    bench.add_argument("--no-profile", action="store_true")
    bench.add_argument("--train-updates", type=int, default=0)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--output", type=Path, required=True)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Dispatch Newton Neural example subcommands."""
    args = _build_parser().parse_args(argv)
    if args.command == "record":
        from ._reference import record_reference

        record_reference(
            args.robot,
            args.output,
            worlds=args.worlds,
            frames=args.frames,
            device=args.device,
            seed=args.seed,
        )
    elif args.command == "train":
        from ._train import train

        train(
            args.output,
            device=args.device,
            updates=args.updates,
            batch_size=args.batch_size,
            seed=args.seed,
            noise=args.noise,
            learning_rate=args.learning_rate,
            compile_loss=args.compile_loss,
        )
    elif args.command == "audit":
        from ._reference import audit

        audit(
            args.output,
            device=args.device,
            worlds=args.worlds,
            legacy=args.legacy_checkpoint,
            precision=args.precision,
            compile_model=args.compile,
            outer_cuda_graph=args.outer_cuda_graph,
            inner_cuda_graph=args.inner_cuda_graph,
        )
    elif args.command == "anymal-setup":
        from ._anymal_bench import setup_anymal_benchmark

        setup_anymal_benchmark(
            args.output,
            device=args.device,
            seed=args.seed,
            contact_mode=args.contact_mode,
            precision=args.precision,
            outer_cuda_graph=not args.inner_cuda_graph,
            compile_model=not args.no_compile,
            record_episode_outcomes=args.record_episode_outcomes,
            train_updates=args.train_updates,
        )
    elif args.command == "anymal-bench":
        from ._anymal_bench import run_alternating_benchmark

        run_alternating_benchmark(
            args.output,
            envs=args.envs,
            steps=args.steps,
            warmup=args.warmup,
            updates=args.updates,
            repeats=args.repeats,
            seed=args.seed,
            contact_mode=args.contact_mode,
            precision=args.precision,
            outer_cuda_graph=not args.inner_cuda_graph,
            record_episode_outcomes=args.record_episode_outcomes,
            with_profile=not args.no_profile,
            train_updates=args.train_updates,
        )


if __name__ == "__main__":
    main()
