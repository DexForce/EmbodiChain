# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Read complete, matched runs without initializing a learner or a simulator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config import load_suite_config, load_variant
from ..runners.options import parse_args
from .fit_stats import FitObservation, fit_metrics

if TYPE_CHECKING:
    from .plan import Trial

__all__ = ["load_run"]


def _check(record: dict[str, Any], expected: dict[str, Any], path: Path) -> None:
    for key, value in expected.items():
        if key not in record or record[key] != value:
            raise ValueError(
                f"{path}: expected {key}={value!r}, got {record.get(key)!r}."
            )


def _settings(trial: Trial, root: Path) -> tuple[dict[str, Any], int, dict[str, Any]]:
    folder = trial.folder(root)
    if trial.arm == "isaac_lab":
        settings = load_suite_config(trial.suite)["protocol"]
        settings.update(method="isaac_lab", reward_mode="isaac_raw_official")
    else:
        settings = vars(parse_args(trial.command(root)[3:]))
        path = folder / "effective.json"
        actual = json.loads(path.read_text(encoding="utf-8"))
        if any(actual["args"].get(k) for k in ("split_gradient", "trace_substeps")):
            raise ValueError(
                f"{path}: keep additional diagnostics separate from timed studies."
            )
        _check(actual, {"controls": load_variant(settings["variant"])}, path)
        # Copies of a completed study may live on a different host or GPU.
        _check(
            actual["args"],
            {k: v for k, v in settings.items() if k not in ("device", "out_dir")},
            path,
        )
    summary = folder / "summary.json"
    identity = {"task": trial.task, "seed": trial.seed, "method": settings["method"]}
    if trial.arm != "isaac_lab":
        identity["variant"] = settings["variant"]
    end = settings["total_steps"]
    if trial.prefix:
        end = trial.prefix * settings["num_envs"] * settings["horizon"]
    expected = dict(
        identity,
        status="completed",
        reward_mode=settings["reward_mode"],
        num_envs=settings["num_envs"],
        final_env_steps=end,
    )
    if trial.arm == "isaac_lab":
        expected.update(
            backend="newton_mjwarp",
            eval_seed=settings["eval_seed"],
            eval_scenes=settings["eval_scenes"],
            deterministic=settings["deterministic"],
            eval_horizon=1000,
        )
    _check(json.loads(summary.read_text(encoding="utf-8")), expected, summary)
    return dict(identity, eval_scenes=settings["eval_scenes"]), end, settings


def load_run(
    trial: Trial, root: Path, *, observations: list[FitObservation] | None = None
) -> tuple[list[dict[str, Any]], dict[str, float | None]]:
    """Require a complete protocol grid before computing any statistics.

    Args:
        trial: Resolved physical run.
        root: Parent directory of all suite outputs.
        observations: Optional destination for validated actor-fit probes.

    Returns:
        Chronological evaluations including the initial policy, and actor-fit
        diagnostics when the selected variant requires them.
    """
    identity, end, settings = _settings(trial, root)
    interval = settings["eval_interval"]
    path = trial.folder(root) / "curve.jsonl"
    records = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]
    if [r["env_steps"] for r in records] != [*range(0, end, interval), end]:
        raise ValueError(f"{path}: missing, duplicate or off-grid evaluations.")
    for i, r in enumerate(records):
        _check(r, identity, path)
        for key in ("wall_sec", "train_wall_sec"):
            if (
                not math.isfinite(r[key])
                or r[key] < 0
                or (i and r[key] <= records[i - 1][key])
            ):
                raise ValueError(f"{path}: invalid {key} at evaluation {i}.")
        if r["train_wall_sec"] > r["wall_sec"]:
            raise ValueError(
                f"{path}: training exceeds elapsed time at evaluation {i}."
            )
        rates = (r["eval_strict_success"], r["eval_success"], r["eval_survival_rate"])
        if not 0 <= rates[0] <= rates[1] <= rates[2] <= 1 or not all(
            float(x * r["eval_scenes"]).is_integer() for x in rates
        ):
            raise ValueError(
                f"{path}: invalid success or survival counts at evaluation {i}."
            )
    stats = {}
    if load_variant(settings.get("variant")).get("measure_fit"):
        stats = fit_metrics(
            path.with_name("fit.jsonl"), settings, end, observations=observations
        )
    return records, stats
