# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Expand one report comparison into isolated training commands."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple

from ..config import (
    CONFIGS_ROOT,
    load_suite_config,
    load_variant,
    load_yaml,
    require_sdk_support,
)

__all__ = ["Trial", "comparison", "study_settings", "study_parser", "main"]

_TABLE = CONFIGS_ROOT / "experiments"
_BASELINES = frozenset(
    {"cg_shac", "ppo", "cg_nablapo", "apg", "supermimic", "isaac_lab"}
)
_GO2 = {"go2_flat_implicit", "go2_rough_implicit"}


class Trial(NamedTuple):
    """One physical training run. Multiple display names can refer to it."""

    suite: str
    task: str
    seed: int
    arm: str
    prefix: int | None
    num_envs: int | None = None

    @property
    def name(self) -> str:
        """Identify a training run within one suite and task.

        Returns:
            Directory name including nondefault batch size and prefix if set.
        """
        suffix = f"_u{self.prefix}" if self.prefix else ""
        size = f"_b{self.num_envs}" if self.num_envs else ""
        return f"{self.arm}{size}_seed{self.seed}{suffix}"

    def folder(self, root: Path) -> Path:
        """Resolve a run without creating files.

        Args:
            root: Output root shared by the studies.

        Returns:
            Per-suite, per-task, per-arm working directory.
        """
        return root / self.suite / self.task / self.name

    def command(self, root: Path, isaac_python: str | None = None) -> list[str]:
        """Build a process command without shell interpretation.

        Args:
            root: Output root.
            isaac_python: Interpreter for the separate official Isaac Lab installation.

        Returns:
            Argument vector for one training process.
        """
        common = [
            "--task",
            self.task,
            "--seed",
            str(self.seed),
            "--out-dir",
            str(root / self.suite),
        ]
        package = __package__.rsplit(".", 1)[0]
        if self.arm == "isaac_lab":
            return [
                isaac_python or "ISAAC_LAB_PYTHON",
                "-m",
                package + ".runners.isaac_ppo",
                *common,
            ]
        args = ["--suite-config", self.suite, "--run-name", self.name]
        args += ["--algo-config" if self.arm in _BASELINES else "--variant", self.arm]
        if self.num_envs is not None:
            args += ["--num-envs", str(self.num_envs)]
        if self.prefix is not None:
            args += ["--max-updates", str(self.prefix)]
        return [sys.executable, "-m", package + ".runners.train", *common, *args]


def _resolve(suite: str, task: str, seed: int, arm: str, prefix: int | None) -> Trial:
    if arm == "isaac_lab":
        # Both Go2 actuator views use the same official reference.
        if task in ("go2_flat", "go2_rough"):
            task += "_implicit"
        suite = "spec_v1_0"
    if arm in ("scaled", "tuned"):
        arm = (
            {"scaled": "wide", "tuned": "natural40"}[arm] if task in _GO2 else "robust"
        )
    return Trial(suite, task, seed, arm, prefix)


def study_settings(name: str) -> dict[str, Any]:
    """Read one study definition.

    Args:
        name: Key in the study table.

    Returns:
        Study controls including the sampling order and any prefix length.
    """
    table = load_yaml(_TABLE / "studies.yaml")
    if name not in table:
        raise ValueError(f"Unknown study {name!r}. Choose from {list(table)}.")
    row = table[name]
    if row.get("suite") == "b_scaling":
        protocol = load_suite_config("b_scaling")
        row["tasks"] = protocol["tasks"]
        row["arms"] = {
            f"{method}_b{size}": (method, size)
            for size in protocol["batch_sizes"]
            for method in protocol["methods"]
        }
    return row


def comparison(
    study: str,
    *,
    task: str | None = None,
    seed: int | None = None,
    arms: list[str] | None = None,
) -> dict[tuple[str, int, str], Trial]:
    """Resolve logical task/seed/arm cells to the distinct runs they use.

    Args:
        study: View name in the experiment table.
        task: Optional task filter.
        seed: Optional training seed filter.
        arms: Optional labels in the selected comparison.

    Returns:
        Ordered mapping preserving the recorded blocking of fitting trials.
    """
    row = study_settings(study)
    suite = row.get("suite", "spec_v1_1")
    protocol = load_suite_config(suite)
    tasks = row["tasks"]
    if isinstance(tasks, str):
        tasks = protocol["tasks"][tasks]
    seeds = row.get("seeds", protocol["seeds"])
    labels = list(row["arms"])
    if arms and set(arms) - set(labels):
        raise ValueError(f"Unknown arm for {study}. Choose from {labels}.")
    result = {}
    for i, s in enumerate(seeds):
        for j in range(len(tasks)):
            rotate = row.get("rotate", False)
            t = tasks[(j + 2 * i) % len(tasks)] if rotate else tasks[j]
            if (task is not None and t != task) or (seed is not None and s != seed):
                continue
            block = i * len(tasks) + j
            for k in range(len(labels)):
                step = -k if (block // len(labels)) % 2 else k
                arm = labels[(block + step) % len(labels)] if rotate else labels[k]
                if arms and arm not in arms:
                    continue
                prefix = (
                    None if arm in row.get("reuse_full", ()) else row.get("max_updates")
                )
                if suite == "b_scaling":
                    method, size = row["arms"][arm]
                    # The largest batch uses the original Spec v1.0 training records.
                    trial = (
                        Trial("spec_v1_0", t, s, method, None)
                        if size == 4096
                        else Trial(suite, t, s, method, None, size)
                    )
                else:
                    trial = _resolve(suite, t, s, arm, prefix)
                result[t, s, arm] = trial
    if not result:
        raise ValueError(f"No {study} cells match task={task}, seed={seed}.")
    return result


def study_parser(description: str | None) -> argparse.ArgumentParser:
    """Build the shared study and selection arguments.

    Args:
        description: CLI summary for the requested operation.

    Returns:
        Parser for a named study, run root and optional subset.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("study", choices=list(load_yaml(_TABLE / "studies.yaml")))
    parser.add_argument(
        "--root", type=Path, default=Path("outputs/diff_locomotion/studies")
    )
    parser.add_argument("--task")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arms", nargs="+")
    return parser


def main() -> None:
    """Print the plan, or execute it serially in fresh output directories."""
    parser = study_parser(__doc__)
    parser.add_argument(
        "--isaac-python", help="Python inside the official Isaac Lab installation."
    )
    parser.add_argument(
        "--execute", action="store_true", help="Run the printed commands in order."
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Skip existing runs after verifying their settings and complete curves.",
    )
    args = parser.parse_args()
    cells = comparison(args.study, task=args.task, seed=args.seed, arms=args.arms)
    trials = list(dict.fromkeys(cells.values()))
    if args.reuse:
        from .records import load_run

        pending = []
        for trial in trials:
            if trial.folder(args.root).exists():
                load_run(trial, args.root)
                print(f"Reusing {trial.folder(args.root)}", file=sys.stderr)
            else:
                pending.append(trial)
        trials = pending
    if args.execute:
        for arm in sorted({trial.arm for trial in trials} - _BASELINES):
            require_sdk_support(load_variant(arm))
        if any(x.arm == "isaac_lab" for x in trials) and not args.isaac_python:
            parser.error("Choose --isaac-python or restrict --arms to DexSim methods.")
        for trial in trials:
            path = trial.folder(args.root)
            if path.exists():
                parser.error(
                    f"Output already exists: {path}. Choose a new root, --reuse or restrict --arms."
                )
    for trial in trials:
        cmd = trial.command(args.root, args.isaac_python)
        print(shlex.join(cmd), flush=True)
        if args.execute:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
