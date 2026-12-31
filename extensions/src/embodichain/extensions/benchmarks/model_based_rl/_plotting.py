# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Learning curves from saved Model-Based RL validation histories."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = ["write_learning_curves"]

_COLORS = ("#1967ad", "#cf5126", "#128478", "#7553a5", "#bd7700", "#a13466")


def _number(value: object) -> float:
    if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
        return float(value)
    return math.nan


def _success(point: Mapping[str, Any]) -> float:
    value = _number(point.get("success_rate"))
    return value if value <= 1 else math.nan


def _figure(
    task: str, runs: Sequence[Mapping[str, Any]], colors: Mapping[str, str]
) -> Figure:
    from matplotlib.figure import Figure
    from matplotlib.ticker import EngFormatter, PercentFormatter

    rows = math.ceil(len(runs) / 3)
    fig = Figure(figsize=(11, 4.4 + rows * 0.25))
    left, right = fig.subplots(1, 2, sharey=True)
    fig.suptitle(task, fontsize=15, fontweight="bold", y=0.97)
    handles = []
    seeds = list(dict.fromkeys(run.get("seed") for run in runs))
    markers = ("o", "s", "^", "v", "P", "X")
    thresholds = {_number((r.get("efficiency") or {}).get("threshold")) for r in runs}
    for run in runs:
        history = run["eval_history"]
        method = run["method_id"]
        label = method
        if run.get("seed") is not None:
            label += f" · seed {run['seed']}"
        stopped = run.get("stop_reason") == "validation_threshold"
        if stopped:
            label += " · threshold stop"
        marker = markers[seeds.index(run.get("seed")) % len(markers)]
        y = [_success(point) for point in history]
        for ax, field in ((left, "step"), (right, "wall_time_s")):
            if field == "step":
                x = [
                    _number(point.get("step", point.get("global_step")))
                    for point in history
                ]
            else:
                x = [_number(point.get("wall_time_s")) for point in history]
            # NaNs break the line at missing measurements. Do not extend
            # a stopped run or reuse held-out scores as curve endpoints.
            if not any(math.isfinite(a) and math.isfinite(b) for a, b in zip(x, y)):
                continue
            (line,) = ax.plot(
                x,
                y,
                color=colors[method],
                linewidth=1.7,
                marker=marker,
                markersize=3.5,
                label=label,
            )
            if ax is left:
                handles.append(line)
            if stopped and math.isfinite(x[-1]) and math.isfinite(y[-1]):
                ax.scatter(
                    x[-1],
                    y[-1],
                    s=55,
                    marker="D",
                    color=colors[method],
                    edgecolor="white",
                    zorder=3,
                )

    for ax, title, xlabel in (
        (left, "Sample efficiency", "Training transitions"),
        (right, "Training efficiency", "Elapsed training time (s)"),
    ):
        if ax.lines and len(thresholds) == 1:
            threshold = next(iter(thresholds))
            if 0 <= threshold <= 1:
                ax.axhline(threshold, color="#687888", lw=1, ls=(0, (4, 4)), zorder=1)
        ax.set_title(title, loc="left", fontsize=11, pad=11)
        ax.set_xlabel(xlabel, labelpad=8)
        ax.set_ylim(-0.025, 1.025)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlim(left=0)
        ax.grid(axis="y", color="#dce3ea", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#9aa6b2")
        ax.tick_params(colors="#36495d", length=3)
        if not ax.lines:
            ax.text(
                0.5,
                0.5,
                "No timing data",
                ha="center",
                va="center",
                transform=ax.transAxes,
                bbox={"facecolor": "white", "edgecolor": "none"},
            )
    left.xaxis.set_major_formatter(EngFormatter(sep=""))
    left.set_ylabel("Success rate", labelpad=8)
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=min(len(handles), 3),
        frameon=False,
        fontsize=9,
    )
    height = fig.get_figheight()
    fig.subplots_adjust(
        left=0.09,
        right=0.97,
        wspace=0.12,
        top=1 - 0.85 / height,
        bottom=(0.73 + rows * 0.25) / height,
    )
    return fig


def write_learning_curves(
    report: Mapping[str, Any],
    output_dir: Path,
    *,
    image_format: Literal["png", "pdf", "svg"] = "png",
) -> list[Path]:
    """Plot measured validation success against samples and time for each task.

    Args:
        report: Benchmark results with per-run evaluation histories.
        output_dir: Destination directory for per-task figures.
        image_format: Output file format.

    Returns:
        Figure paths ordered by task ID. Runs without usable history are omitted.
    """
    if image_format not in ("png", "pdf", "svg"):
        raise ValueError("Expected png, pdf or svg output.")
    tasks: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for run in report["runs"]:
        if run.get("status") in ("not_run", "skipped", "crashed"):
            continue
        history = run.get("eval_history") or []
        if any(
            math.isfinite(_number(p.get("step", p.get("global_step"))))
            and math.isfinite(_success(p))
            for p in history
        ):
            tasks[run["task_id"]].append(run)
    methods = sorted({run["method_id"] for runs in tasks.values() for run in runs})
    colors = {m: _COLORS[i % len(_COLORS)] for i, m in enumerate(methods)}
    paths = []
    for task, runs in sorted(tasks.items()):
        fig = _figure(task, runs, colors)
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{quote(task, safe='')}.{image_format}"
        fig.savefig(path, dpi=160, bbox_inches="tight")
        fig.clear()
        paths.append(path)
    return paths
