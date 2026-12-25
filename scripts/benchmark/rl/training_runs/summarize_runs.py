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

"""Summarize run records: one row per run and one line per method.

The numbers of a run (``run_record.json`` of ``collect_run``):

``last_rate_pct``
    Success rate of its last evaluated checkpoint.
``first_pass_step_M`` / ``first_pass_wall_min``
    Environment steps and training time of the first evaluation at or above
    the pass line (empty: never passed).
``held_after_pass``
    Whether the evaluations right after it passed as well (empty: never
    passed, or too few later evaluations).
``area_common_range``
    Area under the success-rate curve from 0 to ``--area-steps``, divided by
    that range (0 before the first evaluation; after the last one the last
    value is kept).
``train_steps_per_s``
    Trainer log: steps between its first and last line over the time between
    them, so start-up and compilation are left out.
``whole_run_steps_per_s``
    Steps of the last checkpoint over its training time (start-up included).
``skipped_updates`` / ``nonfinite_grad_max`` / ``clipped_grad_max``
    Trainer log of the differentiable methods: updates the trainer skipped,
    and the largest fraction of non-finite and of clipped action gradients
    in one update.
``grad_p10`` / ``grad_p90`` / ``grad_max``
    Trainer log: 10th and 90th percentile over the updates of the mean
    action-gradient norm before clipping, and the largest norm.
``mass_x0.8`` ... ``mass_x1.2`` / ``worst_drop_within_20pct_pts``
    Successes of the last checkpoint with every body mass scaled, and the
    largest loss of success rate for factors 0.8 to 1.2 in percentage points.

``--area-steps`` defaults to the smallest training budget among the records
of a task, so every method of the task is measured over the same range.

Run: python -m scripts.benchmark.rl.training_runs.summarize_runs <run_record.json> ... [--out summary.csv] [--report summary.md]
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "METHOD_ORDER",
    "area",
    "band",
    "first_pass",
    "format_markdown_report",
    "load",
    "main",
    "method_label",
    "method_rank",
    "method_summary",
    "table",
    "training_variant",
]

#: Order of the methods in tables and figures.
METHOD_ORDER = ("PPO", "APG", "SHAC (Eager)", "SHAC (CG)", "AHAC")


def training_variant(train_config: Mapping[str, Any]) -> str:
    """Name the deployment of the task a training config trains on.

    A task ships its standard environment as ``env.yaml`` and other
    deployments as ``env.<variant>.yaml``: ``""`` for the standard one,
    ``isaaclab_reward`` for ``env.isaaclab_reward.yaml``.
    """
    trainer = train_config.get("trainer") or {}
    parts = Path(str(trainer.get("gym_config") or "")).name.split(".")
    return ".".join(parts[1:-1]) if len(parts) > 2 else ""


def method_label(train_config: Mapping[str, Any]) -> str:
    """Name the method a training config runs.

    The actor-critic differentiable trainer serves several methods that
    differ in their trainer settings; other algorithms keep their config name.

    A run on another deployment of the task than the standard one is not a
    further seed of the standard one, so its :func:`training_variant` is added
    to the label: ``ppo`` on ``env.isaaclab_reward.yaml`` is
    ``PPO [isaaclab_reward]``.
    """
    name = str(train_config["algorithm"]["name"])
    trainer = train_config.get("trainer") or {}
    if name == "ppo":
        label = "PPO"
    elif name == "apg":
        label = "APG"
    elif name != "apg_actor_critic":
        label = name
    elif (trainer.get("adversarial_dr") or {}).get("enabled"):
        label = "Grad-AdvDR"
    elif trainer.get("rollout_mode") == "adaptive_truncated_bptt":
        label = "AHAC"
    else:
        label = "SHAC (CG)" if trainer.get("use_cuda_graph") else "SHAC (Eager)"
    variant = training_variant(train_config)
    return f"{label} [{variant}]" if variant else label


def method_rank(method: str) -> tuple[int, str]:
    """Return the sort key of a method label: a variant follows its method."""
    base = method.split(" [")[0]
    rank = METHOD_ORDER.index(base) if base in METHOD_ORDER else len(METHOD_ORDER)
    return rank, method


def load(paths: Iterable[str | Path]) -> dict[str, dict[str, Any]]:
    """Load run records as arrays over their evaluated checkpoints.

    Returns:
        ``{"<task>/<method>/s<seed>": run}`` where a run holds its ``record``,
        ``task``, ``method``, ``seed``, the ``steps``, training time ``wall``
        (seconds), ``success`` count and ``rate`` (percent) of every
        evaluation, the ``pass_rate`` line in percent, and per swept
        parameter group the ``(factors, rates)`` of the last checkpoint in
        ``sweeps``.

    Raises:
        ValueError: A record holds more than one number of evaluation
            environments, two records are of the same task, method and seed,
            or runs of a task that trained on the same deployment were
            evaluated on different gym configs: their success rates then do
            not measure the same thing.
    """
    runs: dict[str, dict[str, Any]] = {}
    for path in sorted(str(item) for item in paths):
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        tests = record["tests"]
        counts = record["test"]["worlds"]
        if len(counts) != 1:
            # collect_run writes no such record: every success count of a run
            # is divided by the same number of episodes.
            raise ValueError(
                f"{path}: its evaluations use different numbers of "
                f"environments ({counts})."
            )
        worlds = float(counts[0])
        success = np.array([t["success"] for t in tests], dtype=float)
        run: dict[str, Any] = {
            "record": record,
            "task": str(record["task"]),
            "method": method_label(record["train_config"]),
            "seed": int(record["seed"]),
            "train_variant": training_variant(record["train_config"]),
            "test_gym_config": record["test"].get("gym_config"),
            "steps": np.array([t["step"] for t in tests], dtype=float),
            "wall": np.array([t["train_seconds"] for t in tests], dtype=float),
            "success": success,
            "rate": success / worlds * 100.0,
            "pass_rate": float(record["test"]["pass_count"]) / worlds * 100.0,
            "sweeps": {},
        }
        for group, rows in (record.get("sweeps") or {}).items():
            rows = [r for r in rows if r["step"] == tests[-1]["step"]]
            run["sweeps"][group] = (
                np.array([r["factor"] for r in rows], dtype=float),
                np.array([r["success"] for r in rows], dtype=float) / worlds * 100.0,
            )
        name = f"{run['task']}/{run['method']}/s{run['seed']}"
        if name in runs:
            raise ValueError(f"Two records of {name}: {path}.")
        runs[name] = run
    # Runs of a task that trained on the same deployment are the seeds and
    # methods of one comparison, so they have to be evaluated on the same gym
    # config. A record names that gym config only if it is not the one of the
    # training, which is the same file for all runs of such a group. Runs that
    # trained on different deployments are told apart by their labels and are
    # not compared here: one may be evaluated on its own gym config and the
    # other on that same file by name.
    evaluated: dict[tuple[str, str], dict[str | None, list[str]]] = {}
    for name, run in runs.items():
        on = evaluated.setdefault((run["task"], run["train_variant"]), {})
        on.setdefault(run["test_gym_config"], []).append(name)
    for (task, variant), on in evaluated.items():
        if len(on) > 1:
            found = "; ".join(
                f"{gym_config or 'the gym config of the training'}: "
                f"{', '.join(names)}"
                for gym_config, names in sorted(
                    on.items(), key=lambda item: str(item[0])
                )
            )
            trained = f" trained on its deployment {variant}" if variant else ""
            raise ValueError(
                f"The runs of {task}{trained} were evaluated on different gym "
                f"configs, so their success rates cannot be compared ({found}). "
                "Summarize them in separate calls."
            )
    return runs


def first_pass(run: Mapping[str, Any]) -> int | None:
    """Return the index of the first evaluation at or above the pass line."""
    hit = np.nonzero(run["rate"] >= run["pass_rate"] - 1.0e-9)[0]
    return int(hit[0]) if len(hit) else None


def area(run: Mapping[str, Any], upto: float) -> float:
    """Return the area under the success-rate curve as a share of the rectangle.

    The curve starts at 0 at step 0, is linear between evaluations and keeps
    its last value up to ``upto`` environment steps.
    """
    x = np.concatenate([[0.0], run["steps"]])
    y = np.concatenate([[0.0], run["rate"] / 100.0])
    grid = np.linspace(0.0, upto, 2001)
    curve = np.interp(grid, x, y)
    return float(np.sum((curve[1:] + curve[:-1]) * np.diff(grid)) / 2.0 / upto)


def band(
    seeds: Sequence[Mapping[str, Any]], key: str, points: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the mean and range of the success rate over the seeds of a method.

    The band spans from the latest first evaluation to the latest last
    evaluation of the seeds; a seed that stopped earlier keeps its last value.

    Args:
        seeds: Runs of one task and method.
        key: ``"steps"`` or ``"wall"``, the axis the curves are aligned on.
        points: Number of evenly spaced grid points; ``None`` uses every
            evaluated value of any seed.

    Returns:
        ``(grid, mean, lowest, highest)`` in percent.
    """
    low = max(float(seed[key][0]) for seed in seeds)
    high = max(float(seed[key][-1]) for seed in seeds)
    if points is None:
        grid = np.unique(np.concatenate([seed[key] for seed in seeds]))
        grid = grid[(grid >= low) & (grid <= high)]
    else:
        grid = np.linspace(low, high, points)
    stack = np.stack([np.interp(grid, seed[key], seed["rate"]) for seed in seeds])
    return grid, stack.mean(0), stack.min(0), stack.max(0)


def _row(name: str, run: Mapping[str, Any], area_steps: float) -> dict[str, Any]:
    record = run["record"]
    log = record.get("trainer_log") or {}
    worlds = float(record["test"]["worlds"][0])
    passed = first_pass(run)

    def logged(key: str) -> Any:
        return "" if log.get(key) is None else log[key]

    held = record.get("held_after_pass")
    row: dict[str, Any] = {
        "task": run["task"],
        "method": run["method"],
        "run": name,
        "seed": run["seed"],
        "end": record.get("end"),
        "processes": len(record.get("segments", [])),
        "tests": len(run["steps"]),
        "last_step_M": round(float(run["steps"][-1]) / 1e6, 2),
        "last_success": int(run["success"][-1]),
        "last_rate_pct": round(float(run["rate"][-1]), 1),
        "best_success": int(run["success"].max()),
        "first_pass_step_M": (
            "" if passed is None else round(float(run["steps"][passed]) / 1e6, 2)
        ),
        "first_pass_wall_min": (
            "" if passed is None else round(float(run["wall"][passed]) / 60.0, 1)
        ),
        "held_after_pass": "" if held is None else held,
        "area_common_range": round(area(run, area_steps), 3),
        "area_range_M": round(area_steps / 1e6, 2),
        "train_steps_per_s": round(log["sps"]) if log.get("sps") else "",
        "whole_run_steps_per_s": (
            round(record["whole_run_steps_per_s"])
            if record.get("whole_run_steps_per_s")
            else ""
        ),
        "skipped_updates": "" if log.get("skipped") is None else int(log["skipped"]),
        "nonfinite_grad_max": logged("nonfinite"),
        "clipped_grad_max": logged("clipped"),
        "grad_p10": logged("grad_p10"),
        "grad_p90": logged("grad_p90"),
        "grad_max": logged("grad_max"),
    }
    factors, rates = run["sweeps"].get("body_mass", (np.array([]), np.array([])))
    if all(np.isclose(factors, factor).any() for factor in (0.8, 1.0, 1.2)):

        def successes(factor: float) -> int:
            return int(
                round(float(rates[np.isclose(factors, factor)][0]) * worlds / 100)
            )

        inside = rates[(factors > 0.79) & (factors < 1.21)]
        nominal = float(rates[np.isclose(factors, 1.0)][0])
        row.update(
            {
                "mass_x0.8": successes(0.8),
                "mass_x1.0": successes(1.0),
                "mass_x1.2": successes(1.2),
                "worst_within_20pct": int(round(float(inside.min()) * worlds / 100)),
                "worst_drop_within_20pct_pts": round(nominal - float(inside.min()), 1),
            }
        )
    return row


def table(
    runs: Mapping[str, Mapping[str, Any]], area_steps: float | None = None
) -> list[dict[str, Any]]:
    """Return one row of summary numbers per run, ordered by task, method, seed.

    Args:
        runs: Result of :func:`load`.
        area_steps: Range of the area under the curve; ``None`` uses the
            smallest training budget among the records of each task.
    """
    budgets: dict[str, float] = {}
    for run in runs.values():
        budget = float(run["record"]["budget_steps"])
        budgets[run["task"]] = min(budgets.get(run["task"], budget), budget)
    order = sorted(
        runs,
        key=lambda n: (
            runs[n]["task"],
            method_rank(runs[n]["method"]),
            runs[n]["seed"],
        ),
    )
    return [
        _row(name, runs[name], area_steps or budgets[runs[name]["task"]])
        for name in order
    ]


def method_summary(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Summarize the rows of :func:`table` per task and method.

    Mean and range over the seeds are reported; steps and time to the first
    pass cover the seeds that passed.
    """
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["task"], row["method"]), []).append(row)

    def spread(values: list[float]) -> tuple[float, float, float] | None:
        if not values:
            return None
        array = np.asarray(values, dtype=float)
        return float(array.mean()), float(array.min()), float(array.max())

    def column(group: list[Mapping[str, Any]], key: str) -> list[float]:
        return [float(row[key]) for row in group if row.get(key, "") != ""]

    return [
        {
            "task": task,
            "method": method,
            "seeds": len(group),
            "passed": sum(row["first_pass_step_M"] != "" for row in group),
            "held_after_pass": sum(row["held_after_pass"] is True for row in group),
            "last_rate_pct": spread(column(group, "last_rate_pct")),
            "first_pass_step_M": spread(column(group, "first_pass_step_M")),
            "first_pass_wall_min": spread(column(group, "first_pass_wall_min")),
            "area_common_range": spread(column(group, "area_common_range")),
            "train_steps_per_s": spread(column(group, "train_steps_per_s")),
            "worst_drop_within_20pct_pts": spread(
                column(group, "worst_drop_within_20pct_pts")
            ),
        }
        for (task, method), group in groups.items()
    ]


def _spread_text(value: tuple[float, float, float] | None, digits: int = 1) -> str:
    if value is None:
        return "-"
    mean, low, high = value
    if digits == 0:
        return f"{mean:,.0f} [{low:,.0f}, {high:,.0f}]"
    return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def _leaderboard(summaries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Rank the methods by their mean last success rate over all tasks."""
    methods: dict[str, list[Mapping[str, Any]]] = {}
    for item in summaries:
        methods.setdefault(item["method"], []).append(item)
    rows = []
    for method, items in methods.items():
        seeds = sum(item["seeds"] for item in items)
        rate = sum(item["last_rate_pct"][0] * item["seeds"] for item in items) / seeds
        rows.append(
            {
                "method": method,
                "tasks": len(items),
                "runs": seeds,
                "passed": sum(item["passed"] for item in items),
                "rate": rate,
            }
        )
    rows.sort(key=lambda row: (-row["rate"], method_rank(row["method"])))
    return rows


def format_markdown_report(
    rows: Sequence[Mapping[str, Any]], summaries: Sequence[Mapping[str, Any]]
) -> str:
    """Format the per-method summary as the benchmark report.

    Args:
        rows: Result of :func:`table`.
        summaries: Result of :func:`method_summary` for the same rows.
    """
    lines = [
        "# Differentiable RL training runs",
        "",
        "## Time & Memory",
        "",
        "| Task | Method | Seeds | First pass (min) | Training-phase steps/s |",
        "|---|---|---:|---:|---:|",
    ]
    for item in summaries:
        lines.append(
            f"| {item['task']} | {item['method']} | {item['seeds']} "
            f"| {_spread_text(item['first_pass_wall_min'])} "
            f"| {_spread_text(item['train_steps_per_s'], 0)} |"
        )
    lines += [
        "",
        "## Success & Other Metrics",
        "",
        "| Task | Method | Seeds | Passed | Held after pass | Last success (%) "
        "| First pass (M steps) | Area under curve | Worst drop, mass x0.8-1.2 (pts) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summaries:
        lines.append(
            f"| {item['task']} | {item['method']} | {item['seeds']} | {item['passed']} "
            f"| {item['held_after_pass']} | {_spread_text(item['last_rate_pct'])} "
            f"| {_spread_text(item['first_pass_step_M'], 2)} "
            f"| {_spread_text(item['area_common_range'], 3)} "
            f"| {_spread_text(item['worst_drop_within_20pct_pts'])} |"
        )
    lines += [
        "",
        "## Leaderboard",
        "",
        "| Rank | Method | Tasks | Runs | Passed | Mean last success (%) |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(_leaderboard(summaries), start=1):
        lines.append(
            f"| {rank} | {row['method']} | {row['tasks']} | {row['runs']} "
            f"| {row['passed']} | {row['rate']:.1f} |"
        )
    area_ranges = sorted({(row["task"], row["area_range_M"]) for row in rows})
    lines += [
        "",
        "## Notes",
        "",
        "- Cells are the mean [lowest, highest] over the seeds of a method; first-pass "
        "columns cover the seeds that passed.",
        "- Training time is the wall time of the training process up to a "
        "checkpoint; the evaluations run in separate processes. Steps/s is taken "
        "from the trainer log between its first and last line.",
        "- Peak memory of a training run is not recorded; `measure_engine` reports "
        "the memory of a rollout and its backward pass.",
        "- Area under the success-rate curve covers "
        + "; ".join(f"0 to {steps} M steps for {task}" for task, steps in area_ranges)
        + ".",
        "- One row per run is in the CSV written next to this report.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Write the summary CSV and Markdown report of the given records."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument("--area-steps", type=float)
    parser.add_argument("--out", type=Path, default=Path("summary.csv"))
    parser.add_argument("--report", type=Path, default=Path("summary.md"))
    args = parser.parse_args(argv)
    rows = table(load(args.records), args.area_steps)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys, restval="")
        writer.writeheader()
        writer.writerows(rows)
    report = format_markdown_report(rows, method_summary(rows))
    args.report.write_text(report, encoding="utf-8")
    print(report)
    print(f"Summary saved: {args.out}")
    print(f"Markdown report saved: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
