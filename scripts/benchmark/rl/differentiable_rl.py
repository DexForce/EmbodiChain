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
import sys
from typing import Any

import yaml

from embodichain.extensions.benchmarks.model_based_rl.contracts import (
    CriterionSpec,
    SuiteSpec,
    TaskSpec,
)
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
        if spec.track != "dynamics" or spec.executor != "gym":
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


def _build_custom_task_spec(task_dir_override: str | Path) -> TaskSpec:
    """Build a validated :class:`TaskSpec` for a custom ``--task-dir`` recipe folder."""
    task_dir = Path(task_dir_override).expanduser().resolve()
    env_yaml = task_dir / "env.yaml"
    if not env_yaml.is_file():
        raise FileNotFoundError(f"Expected env.yaml under --task-dir {task_dir}.")
    env_data = yaml.safe_load(env_yaml.read_text(encoding="utf-8")) or {}
    env_id = str(env_data["id"])
    agents_dir = task_dir / "agents"
    if not agents_dir.is_dir():
        raise FileNotFoundError(
            f"Expected agents/ directory under --task-dir {task_dir}."
        )
    algos = [p.stem for p in sorted(agents_dir.glob("*.yaml"))]
    if "shac" in algos and "shac_eager" not in algos:
        algos.insert(algos.index("shac") + 1, "shac_eager")
    diff_cfg = (
        env_data.get("env", {}).get("differentiation", {})
        if isinstance(env_data.get("env"), Mapping)
        else {}
    )
    has_params = bool(isinstance(diff_cfg, Mapping) and diff_cfg.get("params"))
    spec = TaskSpec(
        task_id=task_dir.name,
        env_id=env_id,
        family="free_object_manipulation",
        track="dynamics",
        ownership="benchmark",
        config_dir=str(task_dir),
        algorithms=tuple(algos),
        primary_criterion=CriterionSpec(
            name="custom_task_success",
            kind="final_step",
            metric_key="success",
            threshold=0.5,
            comparator=">=",
        ),
        supports_ood_corners=has_params,
    )
    spec.validate()
    return spec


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
        "--task-dir",
        type=str,
        default=None,
        help="Optional single task config directory containing env.yaml and agents/.",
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
    parser.add_argument(
        "--checkpoint-selection",
        choices=("latest", "best"),
        default="latest",
        help="Checkpoint selector for post-training evaluation.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        default=False,
        help="Skip training and re-evaluate existing runs under --output.",
    )
    parser.add_argument("--resume", action="store_true", default=False)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``dynamics`` track via ``model_based_rl.run_benchmark_suite``."""
    args = parse_args(argv)
    extra_tasks: dict[str, TaskSpec] | None = None
    if args.task_dir is not None:
        custom_task = _build_custom_task_spec(args.task_dir)
        extra_tasks = {custom_task.task_id: custom_task}
        task_ids = (custom_task.task_id,)
        default_per_task = {custom_task.task_id: custom_task.algorithms}
    else:
        task_ids = tuple(
            name.strip()
            for item in args.tasks
            for name in item.split(",")
            if name.strip()
        )
        default_per_task = {
            tid: BENCHMARK_TASKS[tid].algorithms
            for tid in task_ids
            if tid in BENCHMARK_TASKS
        }

    if args.algorithms is not None:
        explicit_methods = tuple(
            m.strip().lower()
            for item in args.algorithms
            for m in item.split(",")
            if m.strip()
        )
        suite_methods = explicit_methods
        task_methods_override = None
    else:
        # Preserve each task's declared algorithm set (e.g. grad_advdr on force_slide).
        ordered_union: list[str] = []
        for tid in task_ids:
            for algo in default_per_task.get(
                tid, ("shac", "shac_eager", "ahac", "ppo")
            ):
                if algo not in ordered_union:
                    ordered_union.append(algo)
        suite_methods = tuple(ordered_union)
        task_methods_override = {
            tid: default_per_task.get(tid, ("shac", "shac_eager", "ahac", "ppo"))
            for tid in task_ids
        }

    suite = SuiteSpec(
        suite_id="differentiable_rl_compat",
        tier="standard",
        track="dynamics",
        tasks=task_ids,
        methods=suite_methods,
        seeds=tuple(int(s) for s in args.seeds),
        eval_episodes=int(args.eval_episodes),
        eval_seed=int(args.eval_seed),
        iterations_override=args.iterations,
        num_envs_override=args.num_envs,
        enable_robustness=bool(args.eval_ood_corners),
    )
    suite.validate()
    report = run_benchmark_suite(
        suite,
        output_dir=Path(args.output).expanduser().resolve(),
        device=args.device,
        task_methods_override=task_methods_override,
        extra_tasks=extra_tasks,
        eval_envs=int(args.eval_num_envs),
        checkpoint_selection=args.checkpoint_selection,
        eval_only=bool(args.eval_only),
        resume=bool(args.resume),
    )
    crashed = [r for r in report.runs if r.get("status") == "crashed"]
    if crashed:
        for item in crashed:
            print(
                f"[benchmark] FAILED {item.get('task_id')}/{item.get('method_id')} "
                f"seed={item.get('seed')}: {item.get('error')}",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
