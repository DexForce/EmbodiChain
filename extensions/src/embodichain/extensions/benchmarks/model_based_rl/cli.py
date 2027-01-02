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

"""CLI entrypoint for ``embodichain benchmark model-based-rl``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .contracts import json_safe
from .registry import (
    METHOD_REGISTRY,
    list_suites,
    load_suite,
    load_task_registry,
    resolve_task_config_dir,
)
from .reporting import aggregate_records, write_report_bundle
from .runner import (
    _eval_worker,
    _grad_worker,
    _throughput_worker,
    _train_worker,
    run_benchmark_suite,
)
from .validation import validate_suite

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    """Construct the ``embodichain benchmark model-based-rl`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="embodichain benchmark model-based-rl",
        description=(
            "Standardized Model-Based RL benchmark across differentiable solver "
            "(dynamics), neural dynamics (ndm), and kinematics tracks."
        ),
    )
    # Hidden isolated subprocess worker flags.
    parser.add_argument(
        "--_train-worker", type=Path, default=None, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--_eval-worker", type=Path, default=None, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--_grad-worker", type=Path, default=None, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--_throughput-worker", type=Path, default=None, help=argparse.SUPPRESS
    )

    sub = parser.add_subparsers(dest="subcommand")

    # -- list ---------------------------------------------------------------
    list_p = sub.add_parser("list", help="List registered suites, tasks, and methods.")
    list_p.add_argument("--json", action="store_true", dest="as_json")

    # -- validate -----------------------------------------------------------
    val_p = sub.add_parser(
        "validate", help="Validate suite YAML, task contracts, and agent configs."
    )
    val_p.add_argument("--suite", default="dynamics_standard")

    # -- run ----------------------------------------------------------------
    run_p = sub.add_parser("run", help="Run a Model-Based RL benchmark suite.")
    run_p.add_argument("--suite", default="dynamics_smoke")
    run_p.add_argument("--tasks", nargs="+", default=None)
    run_p.add_argument("--methods", nargs="+", default=None)
    run_p.add_argument("--seeds", nargs="+", type=int, default=None)
    run_p.add_argument("--device", default="cuda:0")
    run_p.add_argument("--iterations", type=int, default=None)
    run_p.add_argument("--num-envs", type=int, default=None)
    run_p.add_argument("--eval-episodes", type=int, default=None)
    run_p.add_argument("--eval-envs", type=int, default=32)
    run_p.add_argument(
        "--checkpoint-selection",
        choices=("latest", "best"),
        default="latest",
        help="Checkpoint role to evaluate after training (latest or best).",
    )
    run_p.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and re-evaluate existing runs under --output.",
    )
    run_p.add_argument(
        "--curve-every-updates",
        type=int,
        help="Run isolated validation every N updates and at the final checkpoint.",
    )
    run_p.add_argument(
        "--early-stop",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Stop at the first validation pass. Built-in suites default to full budget.",
    )
    run_p.add_argument("--resume", action="store_true")
    run_p.add_argument("--save-traces", action="store_true")
    run_p.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/benchmarks/model_based_rl"),
    )

    # -- audit-grad ---------------------------------------------------------
    grad_p = sub.add_parser(
        "audit-grad",
        help="Run analytic VJP vs finite-difference gradient quality audits.",
    )
    grad_p.add_argument("--suite", default="dynamics_standard")
    grad_p.add_argument("--tasks", nargs="+", default=None)
    grad_p.add_argument("--device", default="cuda:0")
    grad_p.add_argument("--num-envs", type=int, default=8)
    grad_p.add_argument("--horizon-steps", type=int, default=6)
    grad_p.add_argument("--rel-err-tol", type=float, default=1.0e-2)
    grad_p.add_argument("--output", type=Path, default=None)

    # -- bench-perf ---------------------------------------------------------
    perf_p = sub.add_parser(
        "bench-perf",
        help="Measure forward, forward+backward throughput, and peak VRAM.",
    )
    perf_p.add_argument("--suite", default="dynamics_standard")
    perf_p.add_argument("--tasks", nargs="+", default=None)
    perf_p.add_argument("--device", default="cuda:0")
    perf_p.add_argument("--num-envs", type=int, default=64)
    perf_p.add_argument("--horizon-h", type=int, default=16)
    perf_p.add_argument("--sweep-envs", nargs="+", type=int, default=None)
    perf_p.add_argument("--sweep-horizons", nargs="+", type=int, default=None)
    perf_p.add_argument("--output", type=Path, default=None)

    # -- report -------------------------------------------------------------
    rep_p = sub.add_parser(
        "report",
        help="Rebuild summary.csv and report.md from an existing results.json.",
    )
    rep_p.add_argument("--input", type=Path, required=True)
    rep_p.add_argument("--output", type=Path, default=None)

    plot = sub.add_parser("plot", help="Plot validation curves from results.json.")
    plot.add_argument("--input", type=Path, required=True)
    plot.add_argument("--output", type=Path, default=None)
    plot.add_argument("--format", choices=("png", "pdf", "svg"), default="png")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the ``embodichain benchmark model-based-rl`` CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args._train_worker is not None:
        _train_worker(args._train_worker)
        return 0
    if args._eval_worker is not None:
        _eval_worker(args._eval_worker)
        return 0
    if args._grad_worker is not None:
        _grad_worker(args._grad_worker)
        return 0
    if args._throughput_worker is not None:
        _throughput_worker(args._throughput_worker)
        return 0

    if args.subcommand is None:
        parser.print_help()
        return 0

    if args.subcommand == "list":
        tasks = load_task_registry()
        suites = list_suites()
        payload = {
            "suites": list(suites),
            "methods": sorted(METHOD_REGISTRY.keys()),
            "tasks": {
                tid: {
                    "env_id": t.env_id,
                    "family": t.family,
                    "track": t.track,
                    "ownership": t.ownership,
                    "algorithms": list(t.algorithms),
                }
                for tid, t in tasks.items()
            },
        }
        if args.as_json:
            print(json.dumps(payload, indent=2))
        else:
            print("Suites:", ", ".join(suites))
            print("Methods:", ", ".join(payload["methods"]))
            print("Tasks:")
            for tid, info in payload["tasks"].items():
                print(
                    f"  - {tid} ({info['env_id']}) "
                    f"[{info['family']} / {info['track']} / {info['ownership']}] "
                    f"algos={','.join(info['algorithms'])}"
                )
        return 0

    if args.subcommand == "validate":
        issues = validate_suite(args.suite)
        if issues:
            for issue in issues:
                print(
                    f"[{issue.severity.upper()}] {issue.task_id}: {issue.message}",
                    file=sys.stderr,
                )
            return 1
        suite = load_suite(args.suite)
        print(
            f"Suite {suite.suite_id!r} validated cleanly "
            f"({len(suite.tasks)} tasks, track={suite.track})."
        )
        return 0

    if args.subcommand == "run":
        report = run_benchmark_suite(
            args.suite,
            output_dir=args.output,
            device=args.device,
            tasks_override=args.tasks,
            methods_override=args.methods,
            seeds_override=args.seeds,
            iterations_override=args.iterations,
            num_envs_override=args.num_envs,
            eval_episodes_override=args.eval_episodes,
            eval_envs=args.eval_envs,
            checkpoint_selection=args.checkpoint_selection,
            curve_every_updates=args.curve_every_updates,
            early_stop=args.early_stop,
            eval_only=args.eval_only,
            resume=args.resume,
            save_traces=args.save_traces,
        )
        print(
            f"Benchmark report written to {args.output.resolve()} ({len(report.runs)} runs)."
        )
        crashed = [r for r in report.runs if r.get("status") == "crashed"]
        if crashed:
            for item in crashed:
                print(
                    f"[CRASHED] {item.get('task_id')}/{item.get('method_id')} "
                    f"seed={item.get('seed')}: {item.get('error')}",
                    file=sys.stderr,
                )
            return 1
        return 0

    if args.subcommand == "audit-grad":
        from .evaluators.gradient import audit_task_gradients

        suite = load_suite(args.suite)
        registry = load_task_registry()
        selected = args.tasks or suite.tasks
        records = []
        for tid in selected:
            task = registry[tid]
            rec = audit_task_gradients(
                task=task,
                task_config_dir=resolve_task_config_dir(task),
                device=args.device,
                num_envs=args.num_envs,
                horizon_steps=args.horizon_steps,
                rel_err_tol=args.rel_err_tol,
            )
            records.append(json_safe(asdict(rec)))
        text = json.dumps(records, indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0 if all(r.get("overall_passed") for r in records) else 1

    if args.subcommand == "bench-perf":
        from .evaluators.throughput import measure_task_throughput

        suite = load_suite(args.suite)
        registry = load_task_registry()
        selected = args.tasks or suite.tasks
        records = []
        for tid in selected:
            task = registry[tid]
            rec = measure_task_throughput(
                task=task,
                task_config_dir=resolve_task_config_dir(task),
                device=args.device,
                num_envs=args.num_envs,
                horizon_h=args.horizon_h,
                sweep_envs=args.sweep_envs,
                sweep_horizons=args.sweep_horizons,
            )
            records.append(json_safe(asdict(rec)))
        text = json.dumps(records, indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0

    if args.subcommand == "plot":
        from ._plotting import write_learning_curves

        raw = json.loads(args.input.read_text(encoding="utf-8"))
        out_dir = args.output or args.input.parent / "curves"
        try:
            paths = write_learning_curves(raw, out_dir, image_format=args.format)
        except ModuleNotFoundError as exc:
            if exc.name != "matplotlib":
                raise
            parser.error(
                "Plotting requires matplotlib. Install with pip install matplotlib."
            )
        if not paths:
            parser.error("No measured validation success curves found in this report.")
        print(f"Wrote {len(paths)} learning curve figures to {out_dir.resolve()}")
        return 0

    if args.subcommand == "report":
        raw = json.loads(args.input.read_text(encoding="utf-8"))
        if "runs" in raw:
            raw["aggregates"] = aggregate_records(raw["runs"])
        out_dir = args.output or args.input.parent
        _, _, md_path = write_report_bundle(out_dir, raw)
        print(f"Rebuilt benchmark report at {md_path}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
