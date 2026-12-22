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

"""Draw the figures of run records and engine measurements.

From run records (``collect_run``), one panel per task:

``sample_efficiency.png``
    Success rate against environment steps.
``training_efficiency.png``
    Success rate against training time.
``robustness.png``
    Success rate of the last checkpoint against the body-mass scale factor.
    Every other swept parameter group gets ``robustness_<group>.png``.

The line is the mean over the seeds of a method and the band their range,
from the latest first evaluation to the latest last evaluation of the seeds.

From engine measurements (``measure_engine``), one set per task:
``forward_throughput``, ``backward_throughput``, ``memory`` and
``gradient_quality``. The line is the median and the band the range of the
repeats (the middle half of the environments for the gradient check).

Run: python -m scripts.benchmark.rl.training_runs.metric_figures --records <run_record.json> ... --engine <measure_engine json> ... --out figures
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from .summarize_runs import METHOD_ORDER, band, load, method_rank

__all__ = ["METHOD_COLORS", "draw_engine_figures", "draw_run_figures", "main"]

#: One colour per method, the same in every figure (checked for colour-vision
#: deficiency separation as a categorical palette in this order).
METHOD_COLORS = dict(
    zip(METHOD_ORDER, ("#257de0", "#f47230", "#00b894", "#7a4fd0", "#b8860b"))
)
_OTHER_METHOD = "#5c6670"
#: Line styles of the deployment variants of one method, in label order.
_VARIANT_DASHES = (
    (0, (5, 2)),
    (0, (1.2, 1.6)),
    (0, (5, 1.6, 1.2, 1.6)),
    (0, (9, 2.5)),
    (0, (3, 1.2)),
    (0, (9, 1.6, 1.2, 1.6, 1.2, 1.6)),
)
#: Axis label of the robustness figure per swept parameter group.
_SWEEP_LABELS = {
    "body_mass": "body-mass scale factor",
    "geom_friction": "friction scale factor",
}
_FORWARD, _BACKWARD = "#b8860b", "#7a4fd0"
#: One hue from light to dark for an ordered series.
_RAMP = ("#bda9ef", "#9a78e2", "#7446cc", "#4a2591")
_PANEL, _INK, _MUTED = "#f0f0f0", "#262626", "#5c6670"
_DASH = (0, (4, 3))
_ENV_TICKS = (1, 4, 16, 64, 256, 1024, 4096, 16384)
_ENV_LABELS = ("1", "4", "16", "64", "256", "1k", "4k", "16k")


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.family": "DejaVu Serif", "mathtext.fontset": "dejavuserif"}
    )
    return plt


def _task_title(task: str) -> str:
    """Shorten an environment id such as ``DiffCartPole-v1`` to ``CartPole``."""
    return re.sub(r"^Diff|-v\d+$", "", task)


def _file_name(label: str) -> str:
    """Return a label read from a result file as one path component.

    Task ids and parameter group names come from the JSON files that are
    drawn. They name directories and files below ``--out``, so anything but
    letters, digits, ``.``, ``_`` and ``-`` is replaced: a label with a path
    separator or ``..`` cannot lead out of the output directory.
    """
    return re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("._") or "unnamed"


def _panel(ax: Any, title: str) -> None:
    ax.set_facecolor(_PANEL)
    ax.grid(True, which="major", color="white", lw=1.3)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(which="both", length=0, labelsize=10.5, colors=_INK)
    ax.set_title(title, color=_INK, fontsize=15.5, pad=5)


def _legend_columns(handles: Sequence[Any], width: float) -> int:
    """Return how many legend entries fit side by side in ``width`` inches."""
    longest = max(len(handle.get_label()) for handle in handles)
    entry = 0.8 + 0.1 * longest
    return max(1, min(len(handles), int((width - 0.4) // entry)))


def _grid(
    count: int, handles: Sequence[Any], columns: int = 4
) -> tuple[Any, list[Any], dict[str, Any]]:
    """Return a figure with ``count`` panels and room for the legend below."""
    plt = _pyplot()
    columns = min(columns, count)
    rows = -(-count // columns)
    width = 5.4 if count == 1 else 0.9 + 3.2 * columns
    legend_columns = _legend_columns(handles, width)
    legend_rows = -(-len(handles) // legend_columns)
    bottom = 1.0 + 0.27 * legend_rows
    height = (3.25 if count == 1 else 2.9 * rows + 0.1) + bottom
    fig, axes = plt.subplots(
        rows, columns, figsize=(width, height), dpi=200, squeeze=False
    )
    fig.subplots_adjust(
        left=0.82 / width,
        right=1 - 0.2 / width,
        top=1 - 0.4 / height,
        bottom=bottom / height,
        wspace=0.22,
        hspace=0.4,
    )
    panels = list(axes.flat)
    for ax in panels[count:]:
        ax.set_visible(False)
    layout = {"handles": list(handles), "columns": legend_columns, "height": height}
    return fig, panels[:count], layout


def _finish(fig: Any, layout: Mapping[str, Any], path: Path) -> Path:
    fig.legend(
        handles=layout["handles"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.06 / layout["height"]),
        ncol=layout["columns"],
        frameon=True,
        fancybox=True,
        shadow={"ox": 1.3, "oy": -1.3, "color": "#9a9a9a", "alpha": 0.5},
        facecolor="white",
        edgecolor="#cfcfcf",
        fontsize=11.5,
        labelcolor=_INK,
        handlelength=2.3,
        columnspacing=1.8,
        borderpad=0.55,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    _pyplot().close(fig)
    return path


def _line(color: str, label: str, **style: Any) -> Any:
    from matplotlib.lines import Line2D

    return Line2D([], [], color=color, lw=style.pop("lw", 2.2), label=label, **style)


def _by_task(
    runs: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, list[Mapping[str, Any]]]]:
    """Group runs as ``{task: {method: [seeds...]}}`` in table order."""
    grouped: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    for run in runs.values():
        grouped.setdefault(run["task"], {}).setdefault(run["method"], []).append(run)
    ordered: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    for task in sorted(grouped):
        methods = sorted(grouped[task], key=method_rank)
        ordered[task] = {method: grouped[task][method] for method in methods}
    return ordered


def _method_styles(
    tasks: Mapping[str, Mapping[str, Any]],
) -> dict[str, tuple[str, Any]]:
    """Return colour and line style per method label, in legend order.

    A deployment variant (``PPO [isaaclab_reward]``) keeps the colour of its
    method and is dashed.
    """
    methods = sorted(
        {m for per_task in tasks.values() for m in per_task}, key=method_rank
    )
    styles: dict[str, tuple[str, Any]] = {}
    variants: dict[str, int] = {}
    for method in methods:
        base = method.split(" [")[0]
        color = METHOD_COLORS.get(base, _OTHER_METHOD)
        if method == base:
            styles[method] = (color, "-")
            continue
        count = variants.get(base, 0)
        variants[base] = count + 1
        styles[method] = (color, _VARIANT_DASHES[count % len(_VARIANT_DASHES)])
    return styles


def _method_handles(styles: Mapping[str, tuple[str, Any]]) -> list[Any]:
    return [_line(color, method, ls=dash) for method, (color, dash) in styles.items()]


def draw_run_figures(runs: Mapping[str, Mapping[str, Any]], out: Path) -> list[Path]:
    """Draw the success-rate figures of the given runs.

    Args:
        runs: Result of :func:`~.summarize_runs.load`.
        out: Output directory.

    Returns:
        The written files.
    """
    tasks = _by_task(runs)
    written: list[Path] = []
    axes_spec = (
        ("steps", 1e6, r"environment steps ($\times10^{6}$)", "sample_efficiency"),
        ("wall", 60.0, "training time (min)", "training_efficiency"),
    )
    styles = _method_styles(tasks)
    handles = _method_handles(styles) + [_line(_MUTED, "pass line", lw=1.1, ls=_DASH)]
    for key, scale, xlabel, name in axes_spec:
        fig, panels, layout = _grid(len(tasks), handles)
        for index, (ax, (task, methods)) in enumerate(zip(panels, tasks.items())):
            _panel(ax, _task_title(task))
            for method, seeds in methods.items():
                color, dash = styles[method]
                if len(seeds) == 1:
                    x, y = seeds[0][key] / scale, seeds[0]["rate"]
                    ax.plot(x, y, color=color, lw=2.0, ls=dash, zorder=4)
                    continue
                grid, mean, low, high = band(seeds, key, None if key == "steps" else 80)
                ax.fill_between(
                    grid / scale, low, high, color=color, alpha=0.2, lw=0, zorder=2
                )
                ax.plot(grid / scale, mean, color=color, lw=2.0, ls=dash, zorder=4)
            pass_rates = {s["pass_rate"] for seeds in methods.values() for s in seeds}
            for rate in pass_rates:
                ax.axhline(rate, color=_MUTED, lw=1.1, ls=_DASH, zorder=3)
            ax.set_ylim(-4, 104)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.set_xlim(left=0)
            ax.set_xlabel(xlabel, color=_INK, fontsize=13.5)
            if index % min(4, len(tasks)) == 0:
                ax.set_ylabel("Success rate (%)", color=_INK, fontsize=13.5)
        written.append(_finish(fig, layout, out / f"{name}.png"))

    groups = sorted(
        {
            group
            for methods in tasks.values()
            for seeds in methods.values()
            for seed in seeds
            for group in seed["sweeps"]
        },
        key=lambda group: (group != "body_mass", group),
    )
    for group in groups:
        swept: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
        for task, methods in tasks.items():
            for method, seeds in methods.items():
                with_sweep = [seed for seed in seeds if group in seed["sweeps"]]
                if with_sweep:
                    swept.setdefault(task, {})[method] = with_sweep
        name = (
            "robustness" if group == "body_mass" else f"robustness_{_file_name(group)}"
        )
        present = {method for methods in swept.values() for method in methods}
        fig, panels, layout = _grid(
            len(swept),
            _method_handles({m: style for m, style in styles.items() if m in present}),
        )
        for index, (ax, (task, methods)) in enumerate(zip(panels, swept.items())):
            _panel(ax, _task_title(task))
            for method, seeds in methods.items():
                color, dash = styles[method]
                factors = seeds[0]["sweeps"][group][0]
                rates = []
                for seed in seeds:
                    if np.array_equal(seed["sweeps"][group][0], factors):
                        rates.append(seed["sweeps"][group][1])
                    else:
                        print(
                            f"Note: {task}/{method}/s{seed['seed']} was swept with "
                            f"other {group} factors and is not in {name}.png."
                        )
                stack = np.stack(rates)
                if len(stack) > 1:
                    ax.fill_between(
                        factors,
                        stack.min(0),
                        stack.max(0),
                        color=color,
                        alpha=0.2,
                        lw=0,
                        zorder=2,
                    )
                ax.plot(factors, stack.mean(0), color=color, lw=2.0, ls=dash, zorder=4)
            ax.set_ylim(-4, 104)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            label = _SWEEP_LABELS.get(group, f"{group} scale factor")
            ax.set_xlabel(label, color=_INK, fontsize=13.5)
            if index % min(4, len(swept)) == 0:
                ax.set_ylabel("Success rate (%)", color=_INK, fontsize=13.5)
        written.append(_finish(fig, layout, out / f"{name}.png"))
    return written


def _spread(values: Sequence[float]) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=float)
    return float(np.median(array)), float(array.min()), float(array.max())


def _log_x(ax: Any, ticks: Sequence[int], labels: Sequence[str] | None = None) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(ticks))
    ax.set_xticklabels(list(labels) if labels else [str(t) for t in ticks])
    ax.minorticks_off()


def _env_axis(ax: Any, counts: Sequence[int]) -> None:
    shown = [(t, l) for t, l in zip(_ENV_TICKS, _ENV_LABELS) if t <= max(counts)]
    _log_x(ax, [t for t, _ in shown], [l for _, l in shown])
    ax.set_xlabel("parallel environments", color=_INK, fontsize=13.5)


def _banded(
    ax: Any,
    x: Sequence[float],
    triples: Sequence[tuple[float, float, float]],
    color: str,
) -> None:
    median, low, high = (np.array(values) for values in zip(*triples))
    ax.fill_between(x, low, high, color=color, alpha=0.2, lw=0, zorder=2)
    ax.plot(x, median, color=color, lw=2.0, zorder=4)


def _measured(row: Mapping[str, Any]) -> dict[int, list[Mapping[str, Any]]]:
    """Return the rollout lengths of one measurement that were not skipped."""
    return {
        int(length): rows
        for length, rows in row["both"].items()
        if isinstance(rows, list)
    }


def draw_engine_figures(
    measurements: Sequence[Mapping[str, Any]],
    out: Path,
    *,
    window: int = 32,
    envs: int = 4096,
) -> list[Path]:
    """Draw the engine figures of one task.

    Args:
        measurements: Results of ``measure_engine`` for one task, one per
            number of parallel environments.
        out: Output directory.
        window: Rollout length of the throughput-against-environments panel.
        envs: Environment count of the throughput-against-length panel; the
            largest measured count when this one is missing.

    Returns:
        The written files.
    """
    rows = {int(m["envs"]): m for m in sorted(measurements, key=lambda m: m["envs"])}
    title = _task_title(str(next(iter(rows.values()))["task"]))
    counts = list(rows)
    written: list[Path] = []
    forward_line = _line(_FORWARD, "forward only")
    backward_line = _line(_BACKWARD, "forward + backward")
    forward = {
        n: _spread([r["steps_per_s"] for r in rows[n]["forward"]]) for n in counts
    }

    fig, (ax,), layout = _grid(1, [forward_line])
    _panel(ax, title)
    _banded(ax, counts, [forward[n] for n in counts], _FORWARD)
    _env_axis(ax, counts)
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_ylabel("Steps per second", color=_INK, fontsize=13.5)
    written.append(_finish(fig, layout, out / "forward_throughput.png"))

    with_window = [n for n in counts if window in _measured(rows[n])]
    envs = envs if envs in rows else max(rows)
    lengths = sorted(_measured(rows[envs]))
    if with_window and lengths:
        fig, (left, right), layout = _grid(2, [forward_line, backward_line])
        _panel(left, f"{title}, {window}-step rollout")
        _banded(left, with_window, [forward[n] for n in with_window], _FORWARD)
        both = [
            _spread([r["steps_per_s"] for r in _measured(rows[n])[window]])
            for n in with_window
        ]
        _banded(left, with_window, both, _BACKWARD)
        _env_axis(left, with_window)
        left.set_yscale("log")
        left.minorticks_off()
        left.set_ylabel("Steps per second", color=_INK, fontsize=13.5)

        _panel(right, f"{title}, {envs:,} envs")
        reference = _spread([r["steps_per_s"] / 1e3 for r in rows[envs]["forward"]])
        ends = [lengths[0], lengths[-1]]
        right.fill_between(
            ends, reference[1], reference[2], color=_FORWARD, alpha=0.2, lw=0, zorder=2
        )
        right.plot(ends, [reference[0]] * 2, color=_FORWARD, lw=2.0, zorder=3)
        both = [
            _spread([r["steps_per_s"] / 1e3 for r in _measured(rows[envs])[length]])
            for length in lengths
        ]
        _banded(right, lengths, both, _BACKWARD)
        _log_x(right, lengths)
        right.set_ylim(0, None)
        right.set_xlabel("rollout length (steps)", color=_INK, fontsize=13.5)
        right.set_ylabel(
            r"Steps per second ($\times10^{3}$)", color=_INK, fontsize=13.5
        )
        written.append(_finish(fig, layout, out / "backward_throughput.png"))

    picked = [n for n in (256, 1024, 4096, 16384) if n in rows and _measured(rows[n])]
    picked = picked or [n for n in counts if _measured(rows[n])][-4:]
    if picked:
        handles = [
            _line(color, f"{n:,} envs")
            for n, color in zip(picked, _RAMP[-len(picked) :])
        ]
        fig, (ax,), layout = _grid(1, handles)
        _panel(ax, title)
        for n, handle in zip(picked, handles):
            measured = _measured(rows[n])
            peak = [
                max(r["peak_bytes"] for r in measured[length]) / 2**20
                for length in sorted(measured)
            ]
            ax.plot(sorted(measured), peak, color=handle.get_color(), lw=2.0, zorder=4)
        _log_x(ax, sorted(_measured(rows[picked[0]])))
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_xlabel("rollout length (steps)", color=_INK, fontsize=13.5)
        ax.set_ylabel("PyTorch peak memory (MiB)", color=_INK, fontsize=13.5)
        written.append(_finish(fig, layout, out / "memory.png"))

    gradient = next(
        (row["gradient"] for row in rows.values() if row.get("gradient")), None
    )
    if gradient:
        handles = [
            _line(_BACKWARD, "backpropagation vs finite difference"),
            _line(_MUTED, "1%", lw=1.1, ls=_DASH),
        ]
        fig, (ax,), layout = _grid(1, handles)
        _panel(ax, title)
        lengths = sorted(int(h) for h, v in gradient.items() if v["relative_error"])
        errors = [np.array(gradient[str(h)]["relative_error"]) * 100 for h in lengths]
        ax.fill_between(
            lengths,
            [np.percentile(e, 25) for e in errors],
            [np.percentile(e, 75) for e in errors],
            color=_BACKWARD,
            alpha=0.2,
            lw=0,
            zorder=2,
        )
        ax.plot(
            lengths, [np.median(e) for e in errors], color=_BACKWARD, lw=2.0, zorder=4
        )
        ax.axhline(1.0, color=_MUTED, lw=1.1, ls=_DASH, zorder=3)
        _log_x(ax, lengths)
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_xlabel("rollout length (steps)", color=_INK, fontsize=13.5)
        ax.set_ylabel("Relative error (%)", color=_INK, fontsize=13.5)
        written.append(_finish(fig, layout, out / "gradient_quality.png"))
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """Draw the figures of the given records and engine measurements."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--records", nargs="*", type=Path, default=[])
    parser.add_argument("--engine", nargs="*", type=Path, default=[])
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    written: list[Path] = []
    if args.records:
        written += draw_run_figures(load(args.records), args.out)
    by_task: dict[str, list[dict[str, Any]]] = {}
    for path in args.engine:
        measurement = json.loads(path.read_text(encoding="utf-8"))
        by_task.setdefault(str(measurement["task"]), []).append(measurement)
    directories: dict[str, str] = {}
    for task, measurements in sorted(by_task.items()):
        directory = args.out
        if len(by_task) > 1:
            name = _file_name(_task_title(task))
            if name in directories:
                raise SystemExit(
                    f"The engine figures of {directories[name]} and {task} would "
                    f"both go to {args.out / name}; draw them in separate calls."
                )
            directories[name] = task
            directory = args.out / name
        written += draw_engine_figures(measurements, directory)
    for path in written:
        print(f"Figure saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
