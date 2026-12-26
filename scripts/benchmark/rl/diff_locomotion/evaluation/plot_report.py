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
"""Pure-CPU static figure generator for the differentiable locomotion benchmark report.

Reads ``results/benchmark_summary.json`` (no GPU or simulator required) and
renders 6 lightweight, publication-style PNG charts into ``figures/`` for
direct Markdown viewing in ``REPORT.md``:
  1. ``01_throughput_wallclock.png`` — Batch throughput (SPS) & per-task 41.29M wall-clock
  2. ``02_reward_potential_evolution.png`` — ``isaac_raw`` vs ``v1.0`` vs ``v1.1`` potential & gradient
  3. ``03_v10_to_v11_success.png`` — Spec v1.0 -> v1.1 macro shift & 12-task strict success
  4. ``04_learning_curves.png`` — 6 representative tasks strict success learning curves (mean +/- std)
  5. ``05_b_scaling_and_stability.png`` — Parallelism B-scaling (256 -> 4,096) accuracy vs wall-clock
  6. ``06_robustness_and_fidelity.png`` — +/-20% perturbation robustness & Isaac Lab v3.0.0 transfer
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY_PATH = _PKG_ROOT / "results" / "benchmark_summary.json"
DEFAULT_FIGURES_DIR = _PKG_ROOT / "figures"

# Colorblind-safe Okabe-Ito + Continuity slate palette
COLORS: dict[str, str] = {
    "cg_shac": "#0072B2",
    "cg_nablapo": "#5B5CE6",
    "ppo": "#009E73",
    "apg": "#E69F00",
    "isaac_lab": "#D55E00",
    "ink": "#0F172A",
    "muted": "#475569",
    "grid": "#E2E8F0",
    "surface": "#FFFFFF",
    "panel": "#F8FAFC",
}

METHOD_LABELS: dict[str, str] = {
    "cg_shac": "DexSim CG-SHAC",
    "cg_nablapo": "DexSim CG-NablaPO*",
    "ppo": "DexSim PPO",
    "apg": "DexSim Pure APG",
    "isaac_lab": "Isaac Lab PPO",
}

SHORT_TASK_LABELS: dict[str, str] = {
    "go2_flat_implicit": "Go2 Flat (Imp)",
    "go2_rough_implicit": "Go2 Rough (Imp)",
    "cassie_flat": "Cassie Flat",
    "h1_flat": "H1 Flat",
    "h1_rough": "H1 Rough",
    "g1_37dof_flat": "G1-37DoF Flat",
    "g1_37dof_rough": "G1-37DoF Rough",
    "go2_flat": "Go2 Flat (DC)",
    "go2_rough": "Go2 Rough (DC)",
    "go1_flat_actnet": "Go1 Flat (MLP)",
    "anymal_d_flat": "ANYmal-D (LSTM)",
    "spot_flat": "Spot Flat (500Hz)",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.facecolor": COLORS["surface"],
            "figure.facecolor": COLORS["surface"],
            "xtick.color": COLORS["muted"],
            "ytick.color": COLORS["ink"],
            "text.color": COLORS["ink"],
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.7,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "legend.fontsize": 8.5,
        }
    )


def _clean_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, linestyle="-", alpha=0.85)
    ax.set_axisbelow(True)


def _save_fig(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor=COLORS["surface"])
    plt.close(fig)
    return out_path


def plot_throughput_wallclock(data: dict[str, Any], out_dir: Path) -> Path:
    """Plot Batch 1 & 2 training throughput (SPS) and per-task 41.29M wall-clock."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.0, 1.55]}
    )

    methods = ["cg_shac", "cg_nablapo", "isaac_lab", "ppo"]
    b1 = data["macro"]["batch1_v1_1"]
    b2 = data["macro"]["batch2_v1_1"]

    x = np.arange(2)
    width = 0.19
    for idx, m in enumerate(methods):
        vals = [b1[m]["train_sps_k"], b2[m]["train_sps_k"]]
        offsets = x + (idx - 1.5) * width
        bars = ax1.bar(
            offsets,
            vals,
            width=width * 0.9,
            color=COLORS[m],
            label=METHOD_LABELS[m],
            edgecolor="none",
        )
        for bi, bar in enumerate(bars):
            h = bar.get_height()
            anchor = (
                b1["isaac_lab"]["train_sps_k"]
                if bi == 0
                else b2["isaac_lab"]["train_sps_k"]
            )
            ratio = h / max(anchor, 1e-6)
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 4.0,
                f"{h:.0f}k\n({ratio:.2f}x)",
                ha="center",
                va="bottom",
                fontsize=7.4,
                color=COLORS["ink"],
                fontweight="bold" if m == "cg_shac" else "normal",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Batch 1\n(7 ImplicitPD)", "Batch 2\n(5 Explicit Act.)"])
    ax1.set_ylabel("Pure Training Throughput (k SPS)")
    ax1.set_ylim(0, 265)
    ax1.set_title("Mean Training Throughput (B = 4,096)")
    _clean_axes(ax1, "y")

    # Right panel: per-task wall-clock time (minutes) for all 12 tasks
    task_order = list(data["tasks"]["batch1_implicit_pd"].keys()) + list(
        data["tasks"]["batch2_explicit_actuators"].keys()
    )
    all_tasks = {
        **data["tasks"]["batch1_implicit_pd"],
        **data["tasks"]["batch2_explicit_actuators"],
    }
    y = np.arange(len(task_order))
    h_bar = 0.20
    for idx, m in enumerate(["cg_shac", "cg_nablapo", "isaac_lab", "ppo"]):
        mins = []
        for tid in task_order:
            entry = (
                all_tasks[tid]["isaac_lab"]
                if m == "isaac_lab"
                else all_tasks[tid]["v1_1"].get(m)
            )
            mins.append((entry["train_wall_sec"] / 60.0) if entry else 0.0)
        ax2.barh(
            y + (1.5 - idx) * h_bar,
            mins,
            height=h_bar * 0.9,
            color=COLORS[m],
            alpha=0.92,
        )

    ax2.axhline(6.5, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels([SHORT_TASK_LABELS[t] for t in task_order], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Pure Training Wall-Clock for 41.29M Steps (min, lower is faster)")
    ax2.set_xlim(0, 10.2)
    ax2.set_title("Per-Task Training Wall-Clock (Batch 1 Top / Batch 2 Bottom)")
    _clean_axes(ax2, "x")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=4,
        fontsize=8.8,
    )
    fig.suptitle(
        "DexSim Differentiable Physics Throughput & Wall-Clock vs Isaac Lab v3.0.0-GA",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    return _save_fig(fig, out_dir / "01_throughput_wallclock.png")


def plot_reward_potential_evolution(out_dir: Path) -> Path:
    """Plot velocity tracking potential and first-order restoring gradient: raw vs v1.0 vs v1.1."""
    e = np.linspace(0.0, 3.0, 600)
    r_raw = 1.5 * np.exp(-(e**2) / 0.25)
    g_raw = 1.5 * (2.0 * e / 0.25) * np.exp(-(e**2) / 0.25)  # -dr/de

    # v1.0 diff_smooth: r_raw + 0.25 + 2.5 * 0.2 * softplus((1.0 - charb(0.1)) / 0.2)
    charb_v1 = np.sqrt(e**2 + 0.01) - 0.1
    z_v1 = (1.0 - charb_v1) / 0.2
    sp_v1 = np.log1p(np.exp(-np.abs(z_v1))) + np.maximum(z_v1, 0.0)
    sig_v1 = 1.0 / (1.0 + np.exp(-z_v1))
    r_v1 = r_raw + 0.25 + 2.5 * 0.2 * sp_v1
    g_v1 = g_raw + 2.5 * sig_v1 * (e / np.sqrt(e**2 + 0.01))

    # v1.1 diff_smooth_v2: r_raw + 2.5 - 1.5 * (sqrt(e^2 + 0.25^2) - 0.25)
    charb_v2 = np.sqrt(e**2 + 0.25**2) - 0.25
    r_v2 = r_raw + 2.5 - 1.5 * charb_v2
    g_v2 = g_raw + 1.5 * (e / np.sqrt(e**2 + 0.25**2))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    ax1.axvspan(
        1.0,
        3.0,
        color="#FEF2F2",
        alpha=0.65,
        label="Raw Gaussian dead zone (e > 1 m/s)",
    )
    ax1.plot(
        e,
        r_raw,
        color=COLORS["isaac_lab"],
        linestyle="--",
        linewidth=2.0,
        label="Original Isaac Lab (isaac_raw)",
    )
    ax1.plot(
        e,
        r_v1,
        color=COLORS["cg_shac"],
        linestyle="-.",
        linewidth=2.0,
        label="Spec v1.0 (diff_smooth)",
    )
    ax1.plot(
        e,
        r_v2,
        color=COLORS["cg_nablapo"],
        linestyle="-",
        linewidth=2.4,
        label="Spec v1.1 (diff_smooth_v2)",
    )
    ax1.axhline(0.0, color="#94A3B8", linewidth=0.8, linestyle=":")
    ax1.set_xlabel("Planar Velocity Error $e_{xy}$ (m/s)")
    ax1.set_ylabel("Velocity Reward Rate $r_{\\mathrm{vel}}(e_{xy})$ (s$^{-1}$)")
    ax1.set_title("Reward Value vs Velocity Tracking Error")
    ax1.set_xlim(0.0, 3.0)
    _clean_axes(ax1, "both")
    ax1.legend(loc="lower left", fontsize=8.3)

    ax2.axvspan(1.0, 3.0, color="#FEF2F2", alpha=0.65)
    ax2.plot(
        e,
        g_raw,
        color=COLORS["isaac_lab"],
        linestyle="--",
        linewidth=2.0,
        label="isaac_raw (vanishes past 1 m/s)",
    )
    ax2.plot(
        e,
        g_v1,
        color=COLORS["cg_shac"],
        linestyle="-.",
        linewidth=2.0,
        label="Spec v1.0 (decays past 1 m/s)",
    )
    ax2.plot(
        e,
        g_v2,
        color=COLORS["cg_nablapo"],
        linestyle="-",
        linewidth=2.4,
        label="Spec v1.1 (constant 1.5 far-field slope)",
    )
    ax2.axhline(
        1.5, color=COLORS["cg_nablapo"], linewidth=0.8, linestyle=":", alpha=0.6
    )
    ax2.annotate(
        "Zero distortion at e=0\nConstant slope -> 1.5 at large error",
        xy=(2.1, 1.49),
        xytext=(1.15, 2.65),
        fontsize=8.2,
        color=COLORS["cg_nablapo"],
        arrowprops={"arrowstyle": "->", "color": COLORS["cg_nablapo"], "lw": 1.1},
    )
    ax2.annotate(
        "Raw gradient ~ 0\n(CG-SHAC stalls at 7.4%)",
        xy=(1.55, 0.06),
        xytext=(1.35, 0.85),
        fontsize=8.2,
        color=COLORS["isaac_lab"],
        arrowprops={"arrowstyle": "->", "color": COLORS["isaac_lab"], "lw": 1.1},
    )
    ax2.set_xlabel("Planar Velocity Error $e_{xy}$ (m/s)")
    ax2.set_ylabel(
        "Restoring Gradient $-\\partial r_{\\mathrm{vel}} / \\partial e_{xy}$"
    )
    ax2.set_title("Analytical Restoring Gradient (Exact 1st Derivative)")
    ax2.set_xlim(0.0, 3.0)
    ax2.set_ylim(-0.15, 6.4)
    _clean_axes(ax2, "both")
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.suptitle(
        "Velocity Potential Evolution: Removing Both Far-Field Dead Zone and Near-Zero Distortion",
        fontsize=11.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir / "02_reward_potential_evolution.png")


def plot_v10_to_v11_success(data: dict[str, Any], out_dir: Path) -> Path:
    """Plot macro v1.0 -> v1.1 strict success gain and 12-task v1.1 strict success breakdown."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.5), gridspec_kw={"width_ratios": [1.0, 1.55]}
    )

    methods = ["cg_nablapo", "cg_shac", "ppo", "apg"]
    labels = [
        "CG-NablaPO*\n(B1)",
        "CG-SHAC\n(B1)",
        "DexSim PPO\n(B1)",
        "CG-NablaPO*\n(B2)",
        "CG-SHAC\n(B2)",
        "DexSim PPO\n(B2)",
    ]
    b1_10, b1_11 = data["macro"]["batch1_v1_0"], data["macro"]["batch1_v1_1"]
    b2_10, b2_11 = data["macro"]["batch2_v1_0"], data["macro"]["batch2_v1_1"]

    v10_vals = [
        b1_10["cg_nablapo"]["strict_pct"],
        b1_10["cg_shac"]["strict_pct"],
        b1_10["ppo"]["strict_pct"],
        b2_10["cg_nablapo"]["strict_pct"],
        b2_10["cg_shac"]["strict_pct"],
        b2_10["ppo"]["strict_pct"],
    ]
    v11_vals = [
        b1_11["cg_nablapo"]["strict_pct"],
        b1_11["cg_shac"]["strict_pct"],
        b1_11["ppo"]["strict_pct"],
        b2_11["cg_nablapo"]["strict_pct"],
        b2_11["cg_shac"]["strict_pct"],
        b2_11["ppo"]["strict_pct"],
    ]
    bar_colors = [COLORS["cg_nablapo"], COLORS["cg_shac"], COLORS["ppo"]] * 2

    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(
        x - w / 2,
        v10_vals,
        width=w,
        color=bar_colors,
        alpha=0.35,
        edgecolor=bar_colors,
        linewidth=1.1,
        label="Spec v1.0 (diff_smooth)",
    )
    bars_11 = ax1.bar(
        x + w / 2,
        v11_vals,
        width=w,
        color=bar_colors,
        alpha=0.95,
        label="Spec v1.1 (diff_smooth_v2)",
    )

    ax1.axhline(
        b1_11["isaac_lab"]["strict_pct"],
        xmin=0.0,
        xmax=0.5,
        color=COLORS["isaac_lab"],
        linestyle="--",
        linewidth=1.3,
        label=f"Isaac Lab B1 ({b1_11['isaac_lab']['strict_pct']:.1f}%)",
    )
    ax1.axhline(
        b2_11["isaac_lab"]["strict_pct"],
        xmin=0.5,
        xmax=1.0,
        color=COLORS["isaac_lab"],
        linestyle=":",
        linewidth=1.5,
        label=f"Isaac Lab B2 ({b2_11['isaac_lab']['strict_pct']:.1f}%)",
    )
    ax1.axvline(2.5, color="#94A3B8", linestyle="--", linewidth=0.9)

    for xi, (u0, u1) in enumerate(zip(v10_vals, v11_vals)):
        delta = u1 - u0
        sign = "+" if delta >= 0 else ""
        ax1.text(
            xi + w / 2,
            u1 + 1.8,
            f"{u1:.1f}%\n({sign}{delta:.1f})",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=COLORS["ink"],
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Strict Success Rate (%)  [e_xy < 0.25, e_yaw < 0.25]")
    ax1.set_ylim(0, 114)
    ax1.set_title("Macro Strict Success Shift: Spec v1.0 -> Spec v1.1", pad=46)
    _clean_axes(ax1, "y")
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=7.6,
    )

    # Right panel: 12-task v1.1 strict success comparison
    task_order = list(data["tasks"]["batch1_implicit_pd"].keys()) + list(
        data["tasks"]["batch2_explicit_actuators"].keys()
    )
    all_tasks = {
        **data["tasks"]["batch1_implicit_pd"],
        **data["tasks"]["batch2_explicit_actuators"],
    }
    y = np.arange(len(task_order))
    h_bar = 0.20
    for idx, m in enumerate(["cg_nablapo", "cg_shac", "ppo", "isaac_lab"]):
        vals = []
        for tid in task_order:
            entry = (
                all_tasks[tid]["isaac_lab"]
                if m == "isaac_lab"
                else all_tasks[tid]["v1_1"].get(m)
            )
            vals.append(entry["strict_pct"] if entry else 0.0)
        ax2.barh(
            y + (1.5 - idx) * h_bar,
            vals,
            height=h_bar * 0.9,
            color=COLORS[m],
            label=METHOD_LABELS[m],
            alpha=0.92,
        )

    ax2.axvline(80.0, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.8)
    ax2.axhline(6.5, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels([SHORT_TASK_LABELS[t] for t in task_order], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Spec v1.1 Strict Success Rate (%, 3-seed mean)")
    ax2.set_xlim(0, 106)
    ax2.set_title("Per-Task Strict Success Across All 12 Tasks (v1.1)", pad=34)
    _clean_axes(ax2, "x")
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        fontsize=7.8,
        ncol=4,
    )

    fig.suptitle(
        "Spec v1.0 -> v1.1 Strict Tracking Accuracy Gain Across ImplicitPD & Explicit Actuators",
        fontsize=11.4,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir / "03_v10_to_v11_success.png")


def plot_learning_curves(data: dict[str, Any], out_dir: Path) -> Path:
    """Plot 2x3 representative tasks v1.1 strict success learning curves (mean +/- std)."""
    selected = [
        ("batch1_implicit_pd", "go2_flat_implicit", "Go2 Flat (ImplicitPD)"),
        ("batch1_implicit_pd", "go2_rough_implicit", "Go2 Rough (ImplicitPD)"),
        ("batch1_implicit_pd", "h1_flat", "H1 Flat (Humanoid)"),
        ("batch1_implicit_pd", "g1_37dof_rough", "G1-37DoF Rough (Mesh)"),
        ("batch2_explicit_actuators", "go1_flat_actnet", "Go1 Flat (ActNet-MLP)"),
        ("batch2_explicit_actuators", "spot_flat", "Spot Flat (500 Hz DelayedPD)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.2), sharex=True, sharey=True)
    plot_methods = [
        ("cg_nablapo", "-", 2.2),
        ("cg_shac", "-", 1.9),
        ("ppo", "-.", 1.9),
        ("isaac_lab", "--", 1.8),
    ]

    for ax, (batch_key, tid, title) in zip(axes.flat, selected):
        td = data["tasks"][batch_key][tid]
        for m, ls, lw in plot_methods:
            entry = td["isaac_lab"] if m == "isaac_lab" else td["v1_1"].get(m)
            if not entry or not entry.get("curve"):
                continue
            cv = entry["curve"]
            xs = np.asarray(cv["steps_m"], dtype=float)
            ym = np.asarray(cv["strict_mean"], dtype=float)
            ys = np.asarray(cv["strict_std"], dtype=float)
            ax.plot(
                xs,
                ym,
                color=COLORS[m],
                linestyle=ls,
                linewidth=lw,
                label=METHOD_LABELS[m],
            )
            ax.fill_between(
                xs,
                np.clip(ym - ys, 0.0, 100.0),
                np.clip(ym + ys, 0.0, 100.0),
                color=COLORS[m],
                alpha=0.14,
            )
        ax.axhline(80.0, color="#94A3B8", linestyle=":", linewidth=1.0)
        ax.set_title(title, fontsize=10.0)
        ax.set_xlim(0.0, 42.0)
        ax.set_ylim(-2.0, 104.0)
        _clean_axes(ax, "both")

    for ax in axes[1, :]:
        ax.set_xlabel("Environment Steps (Millions)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Strict Success (%)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.975),
        ncol=4,
        fontsize=9.0,
    )
    fig.suptitle(
        "Spec v1.1 Learning Curves: Strict Success Rate vs Environment Steps (3-Seed Mean +/- 1 Std)",
        fontsize=11.5,
        fontweight="bold",
        y=1.015,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    return _save_fig(fig, out_dir / "04_learning_curves.png")


def plot_b_scaling_and_stability(data: dict[str, Any], out_dir: Path) -> Path:
    """Plot B-scaling (256 -> 4,096) final primary success and wall-clock time."""
    bs = data["b_scaling"]
    batches = [256, 512, 1024, 2048, 4096]
    x = np.arange(len(batches))
    x_labels = [f"B={b}\n({41287680 // (b * 16):,} upds)" for b in batches]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))

    configs = [
        (
            "go2_flat_implicit",
            "cg_nablapo",
            COLORS["cg_nablapo"],
            "-",
            "o",
            "Go2 Flat · CG-NablaPO*",
        ),
        (
            "go2_flat_implicit",
            "cg_shac",
            COLORS["cg_shac"],
            "-",
            "s",
            "Go2 Flat · CG-SHAC",
        ),
        (
            "go2_rough_implicit",
            "cg_nablapo",
            COLORS["cg_nablapo"],
            "--",
            "^",
            "Go2 Rough · CG-NablaPO*",
        ),
        (
            "go2_rough_implicit",
            "cg_shac",
            COLORS["cg_shac"],
            "--",
            "D",
            "Go2 Rough · CG-SHAC",
        ),
    ]

    for tid, m, col, ls, mk, lbl in configs:
        succs = [bs[tid][m][str(b)]["final_primary_pct"] for b in batches]
        walls = [bs[tid][m][str(b)]["train_wall_sec"] / 60.0 for b in batches]
        ax1.plot(
            x,
            succs,
            color=col,
            linestyle=ls,
            marker=mk,
            linewidth=2.1,
            markersize=6.0,
            label=lbl,
        )
        ax2.plot(
            x,
            walls,
            color=col,
            linestyle=ls,
            marker=mk,
            linewidth=2.1,
            markersize=6.0,
            label=lbl,
        )

    ax1.axhline(80.0, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=8.0)
    ax1.set_ylabel("Final Primary Success (%)")
    ax1.set_ylim(-3.0, 106.0)
    ax1.set_title("Accuracy vs Parallelism B (Fixed 41.29M Budget)")
    _clean_axes(ax1, "both")

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=8.0)
    ax2.set_ylabel("Pure Training Wall-Clock for 41.29M Steps (min)")
    ax2.set_title("Wall-Clock Cost vs Parallelism B (10.8x Penalty at B=256)")
    _clean_axes(ax2, "both")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=4,
        fontsize=8.6,
    )
    fig.suptitle(
        "Parallelism B-Scaling Diagnosis: Why Large-Batch CG-SHAC Needs Multi-Step Regression",
        fontsize=11.2,
        fontweight="bold",
        y=1.015,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    return _save_fig(fig, out_dir / "05_b_scaling_and_stability.png")


def plot_robustness_and_fidelity(data: dict[str, Any], out_dir: Path) -> Path:
    """Plot +/-20% robustness heatmap and cross-engine Isaac Lab v3.0.0 transfer."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.6), gridspec_kw={"width_ratios": [1.05, 1.35]}
    )

    rob = data["robustness_v1_1"]
    rob_tasks = list(data["tasks"]["batch1_implicit_pd"].keys()) + list(
        data["tasks"]["batch2_explicit_actuators"].keys()
    )
    methods = ["cg_shac", "cg_nablapo", "ppo"]

    mat = np.zeros((len(rob_tasks), len(methods)), dtype=float)
    ann: list[list[str]] = []
    for i, tid in enumerate(rob_tasks):
        row_txt = []
        for j, m in enumerate(methods):
            cell = rob.get(tid, {}).get(m)
            if cell:
                sf = cell["single_factor_pct"]
                drop = sf - cell["nominal_pct"]
                mat[i, j] = sf
                sign = "+" if drop >= 0 else ""
                row_txt.append(f"{sf:.1f}%\n({sign}{drop:.1f})")
            else:
                mat[i, j] = np.nan
                row_txt.append("—")
        ann.append(row_txt)

    im = ax1.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")
    for i in range(len(rob_tasks)):
        for j in range(len(methods)):
            val = mat[i, j]
            txt_col = (
                "#FFFFFF" if (not np.isnan(val) and val >= 58.0) else COLORS["ink"]
            )
            ax1.text(
                j,
                i,
                ann[i][j],
                ha="center",
                va="center",
                fontsize=7.6,
                color=txt_col,
                fontweight="bold",
            )

    ax1.set_xticks(range(len(methods)))
    ax1.set_xticklabels(["CG-SHAC", "CG-NablaPO*", "DexSim PPO"], fontsize=8.8)
    ax1.set_yticks(range(len(rob_tasks)))
    ax1.set_yticklabels([SHORT_TASK_LABELS[t] for t in rob_tasks], fontsize=8.3)
    ax1.axhline(6.5, color="#FFFFFF", linewidth=1.8)
    ax1.set_title(
        "Zero-Shot +/-20% Mass/Friction Success\n(Cell: Single-Factor % & Delta vs Nominal)"
    )
    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cbar.ax.tick_params(labelsize=8.0)

    # Right panel: Cross-engine Isaac Lab v3.0.0 transfer success (%)
    fid = data["isaac_fidelity_v1_1"]
    fid_tasks = list(fid.keys())
    y = np.arange(len(fid_tasks))
    h_bar = 0.24
    for idx, m in enumerate(["cg_nablapo", "cg_shac", "ppo"]):
        dex_vals = [fid[t].get(m, {}).get("dexsim_pct", 0.0) for t in fid_tasks]
        il_vals = [fid[t].get(m, {}).get("isaaclab_pct", 0.0) for t in fid_tasks]
        offs = y + (1 - idx) * h_bar
        ax2.barh(
            offs,
            dex_vals,
            height=h_bar * 0.88,
            color=COLORS[m],
            alpha=0.22,
            edgecolor=COLORS[m],
            linewidth=0.9,
        )
        ax2.barh(
            offs,
            il_vals,
            height=h_bar * 0.88,
            color=COLORS[m],
            alpha=0.95,
            label=f"{METHOD_LABELS[m]} (Isaac Lab)",
        )

    fid_labels = [
        SHORT_TASK_LABELS[t] + (" *" if t in ("go2_flat", "spot_flat") else "")
        for t in fid_tasks
    ]
    ax2.axvline(80.0, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(fid_labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel(
        "Closed-Loop Transfer Success (%)  [Faint = DexSim, Solid = Isaac Lab]"
    )
    ax2.set_xlim(0, 106)
    ax2.set_title(
        "Cross-Engine Transfer to Official Isaac Lab v3.0.0-GA\n(* Known Asset/Terrain Delta: Go2 Armature & Spot Cobblestone)",
        pad=26,
    )
    _clean_axes(ax2, "x")
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        fontsize=7.6,
    )

    fig.suptitle(
        "Spec v1.1 Generalization: Physical Perturbation Robustness & Cross-Engine Fidelity",
        fontsize=11.4,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir / "06_robustness_and_fidelity.png")


def generate_all_figures(
    summary_path: Path = DEFAULT_SUMMARY_PATH,
    out_dir: Path = DEFAULT_FIGURES_DIR,
) -> list[Path]:
    """Generate all 6 benchmark report PNG figures from ``benchmark_summary.json``.

    Args:
        summary_path: Path to ``results/benchmark_summary.json``.
        out_dir: Destination directory for generated PNG files.

    Returns:
        Ordered list of generated PNG file paths.
    """
    _configure_style()
    data = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    return [
        plot_throughput_wallclock(data, out_dir),
        plot_reward_potential_evolution(out_dir),
        plot_v10_to_v11_success(data, out_dir),
        plot_learning_curves(data, out_dir),
        plot_b_scaling_and_stability(data, out_dir),
        plot_robustness_and_fidelity(data, out_dir),
    ]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Regenerate static PNG figures for the differentiable locomotion benchmark report."
    )
    p.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    return p


def main() -> None:
    args = build_parser().parse_args()
    paths = generate_all_figures(args.summary, args.out_dir)
    for p in paths:
        print(f"WROTE {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
