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

"""Compatibility shim forwarding to ``embodichain benchmark model-based-rl``.

The canonical implementation lives in
:mod:`embodichain.extensions.benchmarks.model_based_rl` (``dynamics`` track).
This module preserves historical imports and ``python -m scripts.benchmark.rl.differentiable_rl``
CLI flags for downstream scripts and tests.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from embodichain.extensions.benchmarks.model_based_rl.contracts import SuiteSpec
from embodichain.extensions.benchmarks.model_based_rl.evaluators.robustness import (
    build_physics_corner_grid,
    summarize_ood_regimes,
)
from embodichain.extensions.benchmarks.model_based_rl.registry import (
    load_task_registry,
    resolve_agent_config,
)
from embodichain.extensions.benchmarks.model_based_rl.reporting import (
    aggregate_records,
    format_markdown_report as _format_mbrl_markdown_report,
)
from embodichain.extensions.benchmarks.model_based_rl.runner import run_benchmark_suite


def format_markdown_report(
    metadata: Mapping[str, Any],
    aggregates: Sequence[Mapping[str, Any]],
) -> str:
    """Render Markdown report preserving the legacy ``(metadata, aggregates)`` signature."""
    rendered = _format_mbrl_markdown_report(aggregates, metadata=metadata)
    rendered = rendered.replace(
        "## Policy Performance & Training Efficiency",
        "## Table 1 — Training Throughput & Nominal Evaluation",
    )
    rendered = rendered.replace(
        "## Zero-Shot Robustness & OOD Physics Perturbations",
        "## Table 2 — Physics-Corner OOD Robustness",
    )
    return rendered


__all__ = [
    "BENCHMARK_TASKS",
    "DifferentiableTaskSpec",
    "aggregate_records",
    "build_physics_corner_grid",
    "format_markdown_report",
    "main",
    "resolve_agent_config",
    "summarize_ood_regimes",
]


@dataclass(frozen=True)
class DifferentiableTaskSpec:
    """Legacy metadata view over a ``model_based_rl`` ``dynamics`` task."""

    name: str
    env_id: str
    config_dir: str
    algorithms: tuple[str, ...]
    supports_ood_corners: bool = False


def _build_legacy_tasks() -> dict[str, DifferentiableTaskSpec]:
    tasks: dict[str, DifferentiableTaskSpec] = {}
    for task_id, spec in load_task_registry().items():
        if spec.track != "dynamics":
            continue
        algos = list(spec.algorithms)
        if "shac" in algos and "shac_eager" not in algos:
            idx = algos.index("shac") + 1
            algos.insert(idx, "shac_eager")
        tasks[task_id] = DifferentiableTaskSpec(
            name=spec.task_id,
            env_id=spec.env_id,
            config_dir=spec.config_dir,
            algorithms=tuple(algos),
            supports_ood_corners=spec.supports_ood_corners,
        )
    return tasks


BENCHMARK_TASKS: dict[str, DifferentiableTaskSpec] = _build_legacy_tasks()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse legacy CLI flags and forward to ``model_based_rl``."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.benchmark.rl.differentiable_rl",
        description=(
            "Compatibility wrapper around 'embodichain benchmark model-based-rl' "
            "for the differentiable physics (dynamics) track."
        ),
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list(BENCHMARK_TASKS.keys()),
        help=f"Tasks to benchmark (registered: {', '.join(BENCHMARK_TASKS)}).",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=None,
        help="Method subset (e.g. shac shac_eager ahac grad_advdr ppo).",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/benchmarks/differentiable_rl",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=256)
    parser.add_argument("--eval-num-envs", type=int, default=32)
    parser.add_argument("--eval-seed", type=int, default=777)
    parser.add_argument("--eval-ood-corners", action="store_true", default=False)
    parser.add_argument("--resume", action="store_true", default=False)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``dynamics`` track via ``model_based_rl.run_benchmark_suite``."""
    args = parse_args(argv)
    task_ids = tuple(
        name.strip() for item in args.tasks for name in item.split(",") if name.strip()
    )
    methods = (
        tuple(
            m.strip().lower()
            for item in args.algorithms
            for m in item.split(",")
            if m.strip()
        )
        if args.algorithms is not None
        else ("shac", "shac_eager", "ahac", "ppo")
    )
    suite = SuiteSpec(
        suite_id="differentiable_rl_compat",
        tier="standard",
        track="dynamics",
        tasks=task_ids,
        methods=methods,
        seeds=tuple(int(s) for s in args.seeds),
        eval_episodes=int(args.eval_episodes),
        eval_seed=int(args.eval_seed),
        iterations_override=args.iterations,
        num_envs_override=args.num_envs,
        enable_robustness=bool(args.eval_ood_corners),
    )
    run_benchmark_suite(
        suite,
        output_dir=Path(args.output).expanduser().resolve(),
        device=args.device,
        eval_envs=int(args.eval_num_envs),
        resume=bool(args.resume),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
