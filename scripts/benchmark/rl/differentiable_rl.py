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

"""Standard differentiable MuJoCo RL benchmark and OOD corner evaluator.

Runs matched head-to-head training and deterministic evaluation across the
official differentiable RL task suite (``SHAC (CG)``, ``SHAC (Eager)``,
``AHAC``, ``Grad-AdvDR``, and ``PPO``) strictly through EmbodiChain's unified
``train_from_config`` and ``evaluate_episodes`` entry points.

Each ``(task, algorithm, seed)`` run executes in an isolated subprocess so
Newton/DexSim simulator state, CUDA Graph pools, and peak GPU memory samples
never leak across runs. When ``--eval-ood-corners`` is enabled on a task that
exposes bounded differentiable physics parameters (for example ``ForceSlide-v1``
with ``box_mass`` and ``box_friction``), every trained policy is additionally
evaluated at the nominal regime and all :math:`2^K` parameter-bound corners via
``env.set_physics_params(...)``.

Example:
    Run head-to-head ``SHAC`` vs ``Grad-AdvDR`` vs ``PPO`` with OOD corner
    evaluation on ``ForceSlide-v1``::

        python -m scripts.benchmark.rl.differentiable_rl \\
            --tasks force_slide \\
            --algorithms shac shac_eager grad_advdr ppo \\
            --seeds 0 \\
            --eval-ood-corners \\
            --output outputs/benchmarks/diff_rl_force_slide
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import itertools
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import yaml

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

_CG_BPTT_OPTION_KEYS = frozenset(
    {"warmup_steps", "capture_critic_update", "track_episode_stats"}
)


@dataclass(frozen=True)
class DifferentiableTaskSpec:
    """Metadata describing one standard differentiable RL benchmark task."""

    name: str
    env_id: str
    config_dir: str
    algorithms: tuple[str, ...]
    supports_ood_corners: bool = False


BENCHMARK_TASKS: dict[str, DifferentiableTaskSpec] = {
    "force_slide": DifferentiableTaskSpec(
        name="force_slide",
        env_id="ForceSlide-v1",
        config_dir="embodichain/extensions/tasks/configs/tasks/manipulation/force_slide",
        algorithms=("shac", "shac_eager", "ahac", "grad_advdr", "ppo"),
        supports_ood_corners=True,
    ),
    "diff_quadruped": DifferentiableTaskSpec(
        name="diff_quadruped",
        env_id="DiffQuadrupedTrack-v1",
        config_dir="embodichain/extensions/tasks/configs/tasks/locomotion/velocity/diff_quadruped",
        algorithms=("shac", "shac_eager", "ahac", "ppo"),
        supports_ood_corners=False,
    ),
    "diff_peg_insert": DifferentiableTaskSpec(
        name="diff_peg_insert",
        env_id="DiffPegInsert-v1",
        config_dir="embodichain/extensions/tasks/configs/tasks/manipulation/diff_peg_insert",
        algorithms=("shac", "shac_eager", "ahac", "ppo"),
        supports_ood_corners=False,
    ),
    "diff_inhand_cube": DifferentiableTaskSpec(
        name="diff_inhand_cube",
        env_id="DiffDexInHandCube-v1",
        config_dir="embodichain/extensions/tasks/configs/tasks/manipulation/dexterous/diff_inhand_cube",
        algorithms=("shac", "shac_eager", "ahac", "ppo"),
        supports_ood_corners=False,
    ),
    "diff_bimanual_flip": DifferentiableTaskSpec(
        name="diff_bimanual_flip",
        env_id="DiffBimanualFlip-v1",
        config_dir="embodichain/extensions/tasks/configs/tasks/manipulation/diff_bimanual_flip",
        algorithms=("shac", "shac_eager", "ahac", "ppo"),
        supports_ood_corners=False,
    ),
    "diff_cartpole": DifferentiableTaskSpec(
        name="diff_cartpole",
        env_id="DiffCartPole-v1",
        config_dir="embodichain/extensions/tasks/configs/tasks/classic_control/diff_cartpole",
        algorithms=("shac", "shac_eager", "ahac", "ppo"),
        supports_ood_corners=False,
    ),
    "diff_openarm_drawer": DifferentiableTaskSpec(
        name="diff_openarm_drawer",
        env_id="DiffOpenArmDrawer-v1",
        config_dir="embodichain/extensions/tasks/configs/tasks/manipulation/diff_openarm_drawer",
        algorithms=("shac", "shac_eager", "ahac", "ppo"),
        supports_ood_corners=False,
    ),
}


def resolve_agent_config(
    config_dir: Path,
    algorithm: str,
) -> tuple[Path, dict[str, Any]]:
    """Return ``(agent_yaml_path, trainer_overrides)`` for one algorithm key.

    ``shac_eager`` reuses ``agents/shac.yaml`` with CUDA Graphs disabled so
    CG vs Eager comparisons share identical hyperparameters and schedules.
    """
    algo_key = algorithm.strip().lower()
    if algo_key == "shac_eager":
        base_path = config_dir / "agents" / "shac.yaml"
        if not base_path.is_file():
            raise FileNotFoundError(
                f"shac_eager requires agents/shac.yaml under {config_dir}."
            )
        return base_path, {"use_cuda_graph": False, "__strip_cg_bptt_options__": True}

    base_path = config_dir / "agents" / f"{algo_key}.yaml"
    if not base_path.is_file():
        raise FileNotFoundError(
            f"Agent config {base_path} does not exist for algorithm {algorithm!r}."
        )
    return base_path, {}


def _format_param_value(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(f"{float(v):.4g}" for v in value) + "]"
    return f"{float(value):.4g}"


def build_physics_corner_grid(
    nominal: Mapping[str, Any],
    bounds: Mapping[str, tuple[Any, Any]],
) -> list[dict[str, Any]]:
    """Build deterministic nominal + :math:`2^K` physics-parameter corner regimes.

    Args:
        nominal: Mapping from parameter name to its nominal scalar or sequence value.
        bounds: Mapping from parameter name to ``(low, high)`` bound values.

    Returns:
        Ordered list starting with the ``nominal`` regime followed by every
        ``(low, high)`` corner across all bounded parameters.
    """
    names = tuple(bounds.keys())
    if not names:
        return []
    regimes: list[dict[str, Any]] = [
        {
            "regime": "nominal",
            "label": "nominal",
            "is_corner": False,
            "params": {
                name: nominal[name] if name in nominal else bounds[name][0]
                for name in names
            },
        }
    ]
    axis_choices = [
        (("low", bounds[name][0]), ("high", bounds[name][1])) for name in names
    ]
    for combo in itertools.product(*axis_choices):
        label = "/".join(tag for tag, _ in combo)
        params = {name: value for name, (_, value) in zip(names, combo)}
        regime = ",".join(
            f"{name}={_format_param_value(params[name])}" for name in names
        )
        regimes.append(
            {
                "regime": regime,
                "label": label,
                "is_corner": True,
                "params": params,
            }
        )
    return regimes


def _finite_float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out


def summarize_ood_regimes(regimes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize nominal, mean-corner, and worst-corner OOD evaluation metrics."""
    nominal_entry = next(
        (entry for entry in regimes if not bool(entry.get("is_corner", False))),
        None,
    )
    corners = [entry for entry in regimes if bool(entry.get("is_corner", False))]

    nominal_ret = (
        _finite_float(nominal_entry["metrics"].get("eval/avg_reward"))
        if nominal_entry is not None
        else float("nan")
    )
    nominal_succ = (
        _finite_float(nominal_entry["metrics"].get("eval/success_rate"))
        if nominal_entry is not None
        else float("nan")
    )

    if not corners:
        return {
            "nominal_return": nominal_ret,
            "nominal_success_rate": nominal_succ,
            "mean_corner_return": float("nan"),
            "mean_corner_success_rate": float("nan"),
            "worst_corner_return": float("nan"),
            "worst_corner_success_rate": float("nan"),
            "worst_corner_regime": None,
            "corner_drop_return": float("nan"),
        }

    corner_returns = [
        _finite_float(entry["metrics"].get("eval/avg_reward")) for entry in corners
    ]
    corner_successes = [
        _finite_float(entry["metrics"].get("eval/success_rate")) for entry in corners
    ]
    finite_return_pairs = [
        (idx, val) for idx, val in enumerate(corner_returns) if math.isfinite(val)
    ]
    if finite_return_pairs:
        worst_idx, worst_ret = min(finite_return_pairs, key=lambda pair: pair[1])
        worst_regime = str(corners[worst_idx]["regime"])
        mean_corner_ret = float(np.mean([val for _, val in finite_return_pairs]))
    else:
        worst_ret = float("nan")
        worst_regime = None
        mean_corner_ret = float("nan")

    finite_succ = [val for val in corner_successes if math.isfinite(val)]
    mean_corner_succ = float(np.mean(finite_succ)) if finite_succ else float("nan")
    worst_corner_succ = float(min(finite_succ)) if finite_succ else float("nan")
    drop_ret = (
        nominal_ret - worst_ret
        if math.isfinite(nominal_ret) and math.isfinite(worst_ret)
        else float("nan")
    )
    return {
        "nominal_return": nominal_ret,
        "nominal_success_rate": nominal_succ,
        "mean_corner_return": mean_corner_ret,
        "mean_corner_success_rate": mean_corner_succ,
        "worst_corner_return": worst_ret,
        "worst_corner_success_rate": worst_corner_succ,
        "worst_corner_regime": worst_regime,
        "corner_drop_return": drop_ret,
    }


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite:
        return float("nan"), float("nan")
    mean = float(np.mean(finite))
    std = float(np.std(finite)) if len(finite) > 1 else 0.0
    return mean, std


def aggregate_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-seed benchmark records by ``(task, algorithm)``."""
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    order: list[tuple[str, str]] = []
    for record in records:
        key = (str(record["task"]), str(record["algorithm"]))
        if key not in grouped:
            order.append(key)
        grouped[key].append(record)

    summary_rows: list[dict[str, Any]] = []
    by_task_algo: dict[tuple[str, str], dict[str, Any]] = {}
    for task, algo in order:
        items = grouped[(task, algo)]
        wall_mean, wall_std = _mean_std([float(r["wall_time_s"]) for r in items])
        sps_mean, sps_std = _mean_std([float(r["sps"]) for r in items])
        steps_mean, _ = _mean_std([float(r["total_steps"]) for r in items])
        vram_mean, _ = _mean_std(
            [
                float(r["peak_vram_mb"])
                for r in items
                if r.get("peak_vram_mb") is not None
            ]
        )
        nom_ret_mean, nom_ret_std = _mean_std(
            [
                _finite_float(
                    r.get("eval", {}).get("nominal", {}).get("eval/avg_reward")
                )
                for r in items
            ]
        )
        nom_succ_mean, nom_succ_std = _mean_std(
            [
                _finite_float(
                    r.get("eval", {}).get("nominal", {}).get("eval/success_rate")
                )
                for r in items
            ]
        )

        ood_summaries = [
            r["eval"]["ood_summary"]
            for r in items
            if isinstance(r.get("eval", {}).get("ood_summary"), Mapping)
        ]
        ood_agg: dict[str, Any] | None = None
        if ood_summaries:
            mc_ret_mean, mc_ret_std = _mean_std(
                [_finite_float(s.get("mean_corner_return")) for s in ood_summaries]
            )
            mc_succ_mean, mc_succ_std = _mean_std(
                [
                    _finite_float(s.get("mean_corner_success_rate"))
                    for s in ood_summaries
                ]
            )
            per_seed_worst_regimes = [
                str(s["worst_corner_regime"])
                for s in ood_summaries
                if s.get("worst_corner_regime")
            ]
            # Aggregate per-regime breakdown across seeds.
            per_regime_returns: dict[str, list[float]] = defaultdict(list)
            per_regime_successes: dict[str, list[float]] = defaultdict(list)
            per_regime_is_corner: dict[str, bool] = {}
            regime_order: list[str] = []
            for r in items:
                for entry in r.get("eval", {}).get("ood_regimes") or ():
                    rname = str(entry["regime"])
                    if rname not in per_regime_returns:
                        regime_order.append(rname)
                        per_regime_is_corner[rname] = bool(
                            entry.get("is_corner", rname != "nominal")
                        )
                    per_regime_returns[rname].append(
                        _finite_float(entry["metrics"].get("eval/avg_reward"))
                    )
                    per_regime_successes[rname].append(
                        _finite_float(entry["metrics"].get("eval/success_rate"))
                    )
            per_regime = [
                {
                    "regime": rname,
                    "is_corner": per_regime_is_corner[rname],
                    "return_mean": _mean_std(per_regime_returns[rname])[0],
                    "return_std": _mean_std(per_regime_returns[rname])[1],
                    "success_mean": _mean_std(per_regime_successes[rname])[0],
                    "success_std": _mean_std(per_regime_successes[rname])[1],
                }
                for rname in regime_order
            ]
            corner_per_regime = [
                entry
                for entry in per_regime
                if entry["is_corner"] and math.isfinite(entry["return_mean"])
            ]
            if corner_per_regime:
                # Choose the worst corner after averaging each corner across seeds
                # so the reported regime label matches the reported return/success.
                worst_corner = min(corner_per_regime, key=lambda e: e["return_mean"])
                wc_ret_mean = worst_corner["return_mean"]
                wc_ret_std = worst_corner["return_std"]
                wc_succ_mean = worst_corner["success_mean"]
                wc_succ_std = worst_corner["success_std"]
                worst_corner_regime: str | None = str(worst_corner["regime"])
            else:
                wc_ret_mean, wc_ret_std = _mean_std(
                    [_finite_float(s.get("worst_corner_return")) for s in ood_summaries]
                )
                wc_succ_mean, wc_succ_std = _mean_std(
                    [
                        _finite_float(s.get("worst_corner_success_rate"))
                        for s in ood_summaries
                    ]
                )
                unique_regimes = list(dict.fromkeys(per_seed_worst_regimes))
                worst_corner_regime = (
                    unique_regimes[0] if len(unique_regimes) == 1 else None
                )
            ood_agg = {
                "mean_corner_return_mean": mc_ret_mean,
                "mean_corner_return_std": mc_ret_std,
                "worst_corner_return_mean": wc_ret_mean,
                "worst_corner_return_std": wc_ret_std,
                "mean_corner_success_mean": mc_succ_mean,
                "mean_corner_success_std": mc_succ_std,
                "worst_corner_success_mean": wc_succ_mean,
                "worst_corner_success_std": wc_succ_std,
                "worst_corner_regime": worst_corner_regime,
                "per_seed_worst_corner_regimes": per_seed_worst_regimes,
                "per_regime": per_regime,
            }

        row = {
            "task": task,
            "env_id": str(items[0].get("env_id", task)),
            "algorithm": algo,
            "num_seeds": len(items),
            "total_steps": int(round(steps_mean)) if math.isfinite(steps_mean) else 0,
            "wall_time_mean_s": wall_mean,
            "wall_time_std_s": wall_std,
            "sps_mean": sps_mean,
            "sps_std": sps_std,
            "peak_vram_mean_mb": vram_mean,
            "nominal_return_mean": nom_ret_mean,
            "nominal_return_std": nom_ret_std,
            "nominal_success_mean": nom_succ_mean,
            "nominal_success_std": nom_succ_std,
            "cg_speedup_sps": float("nan"),
            "ood": ood_agg,
        }
        summary_rows.append(row)
        by_task_algo[(task, algo)] = row

    for row in summary_rows:
        if row["algorithm"] == "shac":
            eager = by_task_algo.get((row["task"], "shac_eager"))
            if (
                eager is not None
                and math.isfinite(row["sps_mean"])
                and math.isfinite(eager["sps_mean"])
                and eager["sps_mean"] > 0.0
            ):
                row["cg_speedup_sps"] = row["sps_mean"] / eager["sps_mean"]
    return summary_rows


def _fmt_num(
    mean: float, std: float = 0.0, *, precision: int = 2, show_std: bool = False
) -> str:
    if not math.isfinite(mean):
        return "n/a"
    if show_std and math.isfinite(std):
        return f"{mean:.{precision}f} ± {std:.{precision}f}"
    return f"{mean:.{precision}f}"


def _fmt_pct(mean: float, std: float = 0.0, *, show_std: bool = False) -> str:
    if not math.isfinite(mean):
        return "n/a"
    if show_std and math.isfinite(std):
        return f"{100.0 * mean:.1f}% ± {100.0 * std:.1f}%"
    return f"{100.0 * mean:.1f}%"


def format_markdown_report(
    metadata: Mapping[str, Any],
    aggregated: Sequence[Mapping[str, Any]],
) -> str:
    """Format a Markdown benchmark report with training and OOD robustness tables."""
    lines = [
        "# Differentiable MuJoCo RL Benchmark Report",
        "",
        "## Environment & Hardware",
        "",
        f"- **Timestamp (UTC)**: `{metadata.get('timestamp_utc', 'unknown')}`",
        f"- **GPU**: `{metadata.get('gpu_name', 'cpu')}`",
        f"- **Python / PyTorch / CUDA**: `{metadata.get('python_version', 'n/a')}` / "
        f"`{metadata.get('torch_version', 'n/a')}` / `{metadata.get('cuda_version', 'n/a')}`",
        f"- **EmbodiChain / DexSim**: `{metadata.get('embodichain_version', 'n/a')}` / "
        f"`{metadata.get('dexsim_version', 'n/a')}`",
        f"- **Evaluation Protocol**: `{metadata.get('eval_episodes', 'n/a')}` episodes, "
        f"seed `{metadata.get('eval_seed', 'n/a')}`, checkpoint `{metadata.get('checkpoint_selection', 'latest')}`",
        "",
        "## Table 1 — Training Throughput & Nominal Evaluation",
        "",
        "| Task | Algorithm | Seeds | Steps | Wall (s) | SPS | CG Speedup | Nominal Return | Nominal Success | Peak VRAM (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregated:
        multi = int(row.get("num_seeds", 1)) > 1
        speedup = (
            f"{row['cg_speedup_sps']:.2f}x"
            if math.isfinite(float(row.get("cg_speedup_sps", float("nan"))))
            else "-"
        )
        lines.append(
            "| {env_id} | `{algo}` | {seeds} | {steps:,} | {wall} | {sps} | {speedup} | {ret} | {succ} | {vram} |".format(
                env_id=row["env_id"],
                algo=row["algorithm"],
                seeds=row["num_seeds"],
                steps=int(row["total_steps"]),
                wall=_fmt_num(
                    row["wall_time_mean_s"],
                    row["wall_time_std_s"],
                    precision=1,
                    show_std=multi,
                ),
                sps=_fmt_num(
                    row["sps_mean"], row["sps_std"], precision=0, show_std=multi
                ),
                speedup=speedup,
                ret=_fmt_num(
                    row["nominal_return_mean"],
                    row["nominal_return_std"],
                    precision=2,
                    show_std=multi,
                ),
                succ=_fmt_pct(
                    row["nominal_success_mean"],
                    row["nominal_success_std"],
                    show_std=multi,
                ),
                vram=_fmt_num(row["peak_vram_mean_mb"], precision=1),
            )
        )

    ood_rows = [row for row in aggregated if isinstance(row.get("ood"), Mapping)]
    if ood_rows:
        lines.extend(
            [
                "",
                "## Table 2 — Physics-Corner OOD Robustness",
                "",
                "| Task | Algorithm | Nominal Return | Mean-Corner Return | Worst-Corner Return | Nominal Success | Mean-Corner Success | Worst-Corner Success | Worst Corner |",
                "|---|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in ood_rows:
            multi = int(row.get("num_seeds", 1)) > 1
            ood = row["ood"]
            worst_label = (
                f"`{ood['worst_corner_regime']}`"
                if ood.get("worst_corner_regime")
                else "n/a"
            )
            lines.append(
                "| {env_id} | `{algo}` | {nom_r} | {mc_r} | {wc_r} | {nom_s} | {mc_s} | {wc_s} | {worst} |".format(
                    env_id=row["env_id"],
                    algo=row["algorithm"],
                    nom_r=_fmt_num(
                        row["nominal_return_mean"],
                        row["nominal_return_std"],
                        precision=2,
                        show_std=multi,
                    ),
                    mc_r=_fmt_num(
                        ood["mean_corner_return_mean"],
                        ood["mean_corner_return_std"],
                        precision=2,
                        show_std=multi,
                    ),
                    wc_r=_fmt_num(
                        ood["worst_corner_return_mean"],
                        ood["worst_corner_return_std"],
                        precision=2,
                        show_std=multi,
                    ),
                    nom_s=_fmt_pct(
                        row["nominal_success_mean"],
                        row["nominal_success_std"],
                        show_std=multi,
                    ),
                    mc_s=_fmt_pct(
                        ood["mean_corner_success_mean"],
                        ood["mean_corner_success_std"],
                        show_std=multi,
                    ),
                    wc_s=_fmt_pct(
                        ood["worst_corner_success_mean"],
                        ood["worst_corner_success_std"],
                        show_std=multi,
                    ),
                    worst=worst_label,
                )
            )

        lines.extend(
            [
                "",
                "### Per-Regime OOD Breakdown",
                "",
                "| Task | Algorithm | Regime | Eval Return | Eval Success |",
                "|---|---|---|---:|---:|",
            ]
        )
        for row in ood_rows:
            multi = int(row.get("num_seeds", 1)) > 1
            for entry in row["ood"].get("per_regime", ()):
                lines.append(
                    "| {env_id} | `{algo}` | `{regime}` | {ret} | {succ} |".format(
                        env_id=row["env_id"],
                        algo=row["algorithm"],
                        regime=entry["regime"],
                        ret=_fmt_num(
                            entry["return_mean"],
                            entry["return_std"],
                            precision=2,
                            show_std=multi,
                        ),
                        succ=_fmt_pct(
                            entry["success_mean"],
                            entry["success_std"],
                            show_std=multi,
                        ),
                    )
                )

    lines.append("")
    return "\n".join(lines)


def _collect_metadata(args: argparse.Namespace) -> dict[str, Any]:
    from embodichain import __version__ as embodichain_version

    try:
        import dexsim

        dexsim_version = getattr(dexsim, "__version__", "unknown")
    except Exception:
        dexsim_version = "unavailable"
    gpu_name = "cpu"
    if torch.cuda.is_available():
        try:
            dev = torch.device(args.device)
            idx = dev.index if dev.type == "cuda" and dev.index is not None else 0
            gpu_name = torch.cuda.get_device_name(idx)
        except Exception:
            gpu_name = torch.cuda.get_device_name(0)
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_name": gpu_name,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "none",
        "embodichain_version": embodichain_version,
        "dexsim_version": dexsim_version,
        "device": args.device,
        "eval_episodes": args.eval_episodes,
        "eval_num_envs": args.eval_num_envs,
        "eval_seed": args.eval_seed,
        "eval_ood_corners": bool(args.eval_ood_corners),
        "checkpoint_selection": args.checkpoint_selection,
    }


def _resolve_task_spec(
    task_name: str,
    task_dir_override: str | None = None,
) -> tuple[DifferentiableTaskSpec, Path]:
    from embodichain.utils.config_paths import resolve_config_path

    if task_dir_override is not None:
        task_dir = Path(task_dir_override).expanduser().resolve()
        env_yaml = task_dir / "env.yaml"
        if not env_yaml.is_file():
            raise FileNotFoundError(f"Expected env.yaml under --task-dir {task_dir}.")
        with env_yaml.open("r", encoding="utf-8") as fh:
            env_data = yaml.safe_load(fh)
        agents_dir = task_dir / "agents"
        algos = tuple(sorted(p.stem for p in agents_dir.glob("*.yaml")))
        if "shac" in algos and "shac_eager" not in algos:
            algos = (*algos, "shac_eager")
        spec = DifferentiableTaskSpec(
            name=task_dir.name,
            env_id=str(env_data["id"]),
            config_dir=str(task_dir),
            algorithms=algos,
            supports_ood_corners=bool(
                (env_data.get("env") or {}).get("differentiation", {}).get("params")
            ),
        )
        return spec, task_dir

    key = task_name.strip().lower()
    if key not in BENCHMARK_TASKS:
        raise ValueError(
            f"Unknown task {task_name!r}; expected one of {sorted(BENCHMARK_TASKS)}."
        )
    spec = BENCHMARK_TASKS[key]
    env_path = resolve_config_path(f"{spec.config_dir}/env.yaml").resolve()
    return spec, env_path.parent


def _find_latest_run_dir(work_dir: Path) -> Path:
    from embodichain.learning.rl.policy_evaluation.manifest import RUN_MANIFEST_NAME

    outputs_dir = work_dir / "outputs"
    manifests = sorted(
        outputs_dir.glob(f"*/{RUN_MANIFEST_NAME}"),
        key=lambda p: p.stat().st_mtime,
    )
    if not manifests:
        raise FileNotFoundError(
            f"No {RUN_MANIFEST_NAME} found under {outputs_dir}; training may have failed."
        )
    return manifests[-1].parent


def _run_train_worker(spec_path: Path) -> None:
    """Isolated subprocess worker executing ``train_from_config``."""
    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )
    from embodichain.lab.sim.sim_manager import SimulationManager
    from embodichain.learning.rl.policy_evaluation.manifest import RunManifest
    from embodichain.learning.rl.train import train_from_config
    from embodichain.utils.config_paths import resolve_config_path

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    run_dir = Path(spec["run_dir"]).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    agent_yaml = Path(spec["agent_yaml"]).resolve()
    with agent_yaml.open("r", encoding="utf-8") as fh:
        cfg_data = yaml.safe_load(fh)

    trainer_cfg = dict(cfg_data["trainer"])
    trainer_cfg["seed"] = int(spec["seed"])
    trainer_cfg["device"] = str(spec["device"])
    trainer_cfg["exp_name"] = f"{spec['task']}_{spec['algorithm']}_s{spec['seed']}"
    trainer_cfg["gym_config"] = str(
        resolve_config_path(trainer_cfg["gym_config"]).resolve()
    )
    if spec.get("iterations") is not None:
        trainer_cfg["iterations"] = int(spec["iterations"])
    if spec.get("num_envs") is not None:
        trainer_cfg["num_envs"] = int(spec["num_envs"])

    overrides = dict(spec.get("trainer_overrides") or {})
    strip_cg_opts = bool(overrides.pop("__strip_cg_bptt_options__", False))
    trainer_cfg.update(overrides)
    if strip_cg_opts and isinstance(trainer_cfg.get("bptt_options"), Mapping):
        filtered = {
            k: v
            for k, v in trainer_cfg["bptt_options"].items()
            if k not in _CG_BPTT_OPTION_KEYS
        }
        trainer_cfg["bptt_options"] = filtered or None

    cfg_data["trainer"] = trainer_cfg
    materialized_cfg = run_dir / "train_config.yaml"
    materialized_cfg.write_text(
        yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8"
    )

    discover_task_packages()
    execute_init_hooks()

    device = torch.device(trainer_cfg["device"])
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    prev_cwd = Path.cwd()
    os.chdir(run_dir)
    t0 = time.perf_counter()
    try:
        train_summary = train_from_config(materialized_cfg)
    finally:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        wall_time_s = time.perf_counter() - t0
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            if device.type == "cuda" and torch.cuda.is_available()
            else None
        )
        SimulationManager.flush_cleanup_queue()
        os.chdir(prev_cwd)

    manifest_run_dir = _find_latest_run_dir(run_dir)
    manifest = RunManifest.load(manifest_run_dir)
    latest_ckpt = manifest.checkpoints.get("latest")
    best_ckpt = manifest.checkpoints.get("best")
    ckpt_to_inspect = latest_ckpt or best_ckpt
    if ckpt_to_inspect is None:
        raise FileNotFoundError(f"RunManifest at {manifest_run_dir} has no checkpoint.")
    payload = torch.load(ckpt_to_inspect, map_location="cpu", weights_only=True)
    total_steps = int(payload.get("global_step", 0))
    num_updates = int(payload.get("num_updates", 0))
    sps = float(total_steps) / wall_time_s if wall_time_s > 0.0 else 0.0

    result = {
        "task": spec["task"],
        "env_id": spec["env_id"],
        "algorithm": spec["algorithm"],
        "seed": int(spec["seed"]),
        "run_dir": str(run_dir),
        "manifest_dir": str(manifest_run_dir),
        "latest_checkpoint": str(latest_ckpt) if latest_ckpt is not None else None,
        "best_checkpoint": str(best_ckpt) if best_ckpt is not None else None,
        "total_steps": total_steps,
        "num_updates": num_updates,
        "wall_time_s": wall_time_s,
        "sps": sps,
        "peak_vram_mb": peak_vram_mb,
        "trainer_summary": (
            {
                k: v
                for k, v in train_summary.items()
                if isinstance(v, (int, float, str, bool, type(None)))
            }
            if isinstance(train_summary, Mapping)
            else None
        ),
    }
    (run_dir / "train_result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )


def _tensor_to_plain(tensor: torch.Tensor) -> Any:
    detached = tensor.detach().cpu()
    if detached.ndim == 0 or detached.numel() == 1:
        return float(detached.reshape(()).item())
    return [float(v) for v in detached.reshape(-1).tolist()]


def _broadcast_param_value(template: torch.Tensor, value: Any) -> torch.Tensor:
    if isinstance(value, (list, tuple)):
        base = torch.as_tensor(value, dtype=template.dtype, device=template.device)
        return base.expand_as(template).clone()
    return torch.full_like(template, float(value))


def _run_eval_worker(spec_path: Path) -> None:
    """Isolated subprocess worker running nominal + optional OOD corner evaluation."""
    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )
    from embodichain.lab.sim.sim_manager import SimulationManager
    from embodichain.learning.rl.evaluation import evaluate_episodes
    from embodichain.learning.rl.normalization import RunningObservationNormalizer
    from embodichain.learning.rl.policy_evaluation.manifest import RunManifest
    from embodichain.learning.rl.runtime import build_gym_policy_runtime
    from embodichain.utils.utility import load_config

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    run_dir = Path(spec["run_dir"]).resolve()
    manifest_dir = Path(spec["manifest_dir"]).resolve()
    manifest = RunManifest.load(manifest_dir)

    requested = str(spec["checkpoint_selection"])
    selected = requested
    ckpt_path = manifest.checkpoints.get(requested)
    if ckpt_path is None:
        selected, ckpt_path = manifest.select_checkpoint("latest")

    train_cfg_path = manifest.configs["train"]
    gym_cfg_path = manifest.configs.get("gym")
    config = load_config(train_cfg_path)
    config["trainer"] = dict(config["trainer"])
    if gym_cfg_path is not None:
        config["trainer"]["gym_config"] = str(gym_cfg_path)

    discover_task_packages()
    execute_init_hooks()

    device = torch.device(spec["device"])
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(device)
    eval_seed = int(spec["eval_seed"])
    eval_episodes = int(spec["eval_episodes"])
    eval_num_envs = int(spec["eval_num_envs"])

    runtime = build_gym_policy_runtime(
        config,
        device=device,
        simulation_device=device,
        num_envs=eval_num_envs,
        headless=True,
        renderer="no-render",
        gpu_id=(
            device.index if device.type == "cuda" and device.index is not None else 0
        ),
        seed=eval_seed,
        config_dir=train_cfg_path.parent,
    )
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        runtime.policy.load_state_dict(payload["policy"])

        obs_transform = None
        saved_norm = payload.get("observation_normalizer")
        if saved_norm is not None:
            mean = torch.as_tensor(saved_norm["mean"])
            normalizer = RunningObservationNormalizer(
                observation_dim=int(mean.numel()),
                device=device,
            )
            normalizer.load_state_dict(saved_norm)
            obs_transform = normalizer.normalize

        nominal_metrics = evaluate_episodes(
            policy=runtime.policy,
            env=runtime.env,
            num_episodes=eval_episodes,
            device=device,
            seed=eval_seed,
            observation_transform=obs_transform,
        )

        ood_regimes: list[dict[str, Any]] | None = None
        ood_summary: dict[str, Any] | None = None
        if bool(spec.get("eval_ood_corners", False)) and hasattr(
            runtime.env, "physics_param_bounds"
        ):
            raw_bounds = runtime.env.physics_param_bounds()
            if raw_bounds:
                raw_defaults = runtime.env.default_physics_params(batched=False)
                batched_defaults = runtime.env.default_physics_params(batched=True)
                plain_defaults = {
                    k: _tensor_to_plain(v) for k, v in raw_defaults.items()
                }
                plain_bounds = {
                    k: (_tensor_to_plain(lo), _tensor_to_plain(hi))
                    for k, (lo, hi) in raw_bounds.items()
                }
                grid = build_physics_corner_grid(plain_defaults, plain_bounds)
                ood_regimes = []
                try:
                    for entry in grid:
                        if not entry["is_corner"]:
                            metrics = dict(nominal_metrics)
                        else:
                            param_tensors = {
                                name: _broadcast_param_value(
                                    batched_defaults[name], val
                                )
                                for name, val in entry["params"].items()
                            }
                            runtime.env.set_physics_params(param_tensors)
                            metrics = evaluate_episodes(
                                policy=runtime.policy,
                                env=runtime.env,
                                num_episodes=eval_episodes,
                                device=device,
                                seed=eval_seed,
                                observation_transform=obs_transform,
                            )
                        ood_regimes.append({**entry, "metrics": metrics})
                finally:
                    runtime.env.set_physics_params(None)
                ood_summary = summarize_ood_regimes(ood_regimes)
    finally:
        runtime.close()
        SimulationManager.flush_cleanup_queue()

    eval_result = {
        "checkpoint": str(ckpt_path),
        "selected_checkpoint": selected,
        "nominal": nominal_metrics,
        "ood_regimes": ood_regimes,
        "ood_summary": ood_summary,
    }
    (run_dir / "eval_result.json").write_text(
        json.dumps(eval_result, indent=2), encoding="utf-8"
    )


def _run_subprocess(flag: str, spec_path: Path) -> None:
    cmd = [
        sys.executable,
        "-m",
        "scripts.benchmark.rl.differentiable_rl",
        flag,
        str(spec_path),
    ]
    subprocess.run(cmd, check=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the differentiable RL benchmark."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.benchmark.rl.differentiable_rl",
        description=(
            "Run head-to-head SHAC (CG/Eager), AHAC, Grad-AdvDR, and PPO "
            "benchmarks on standard differentiable MuJoCo RL tasks."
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
        help="Algorithm subset (e.g. shac shac_eager ahac grad_advdr ppo).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0],
        help="Training random seeds.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/benchmarks/differentiable_rl",
        help="Output directory for per-run artifacts, results.json, and report.md.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="PyTorch/simulation device (e.g. cuda:0).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="Optional iteration override for smoke runs.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Optional parallel environment count override.",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=32,
        help="Deterministic evaluation episodes per regime.",
    )
    parser.add_argument(
        "--eval-num-envs",
        type=int,
        default=32,
        help="Parallel environments used during evaluation.",
    )
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=777,
        help="Deterministic seed shared across all evaluation regimes.",
    )
    parser.add_argument(
        "--eval-ood-corners",
        action="store_true",
        default=False,
        help="Evaluate all 2^K physics-parameter bound corners when supported.",
    )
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
    parser.add_argument(
        "--_worker-train", type=str, default=None, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--_worker-eval", type=str, default=None, help=argparse.SUPPRESS
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the differentiable RL benchmark suite and write ``results.json`` / ``report.md``."""
    args = parse_args(argv)
    if args._worker_train is not None:
        _run_train_worker(Path(args._worker_train))
        return 0
    if args._worker_eval is not None:
        _run_eval_worker(Path(args._worker_eval))
        return 0

    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    task_entries: list[tuple[DifferentiableTaskSpec, Path]] = []
    if args.task_dir is not None:
        task_entries.append(_resolve_task_spec("custom", args.task_dir))
    else:
        for item in args.tasks:
            for name in item.split(","):
                name = name.strip()
                if name:
                    task_entries.append(_resolve_task_spec(name))

    records: list[dict[str, Any]] = []
    for spec, task_dir in task_entries:
        algos = (
            tuple(
                a.strip().lower()
                for item in args.algorithms
                for a in item.split(",")
                if a.strip()
            )
            if args.algorithms is not None
            else spec.algorithms
        )
        for algo in algos:
            agent_yaml, trainer_overrides = resolve_agent_config(task_dir, algo)
            for seed in args.seeds:
                run_dir = output_dir / "runs" / spec.name / algo / f"seed_{seed}"
                run_dir.mkdir(parents=True, exist_ok=True)
                train_result_path = run_dir / "train_result.json"

                if not args.eval_only:
                    print(
                        f"\n[benchmark] Training task={spec.env_id} algo={algo} seed={seed}",
                        flush=True,
                    )
                    train_spec_path = run_dir / "train_spec.json"
                    train_spec_path.write_text(
                        json.dumps(
                            {
                                "task": spec.name,
                                "env_id": spec.env_id,
                                "algorithm": algo,
                                "seed": int(seed),
                                "device": args.device,
                                "agent_yaml": str(agent_yaml),
                                "trainer_overrides": trainer_overrides,
                                "iterations": args.iterations,
                                "num_envs": args.num_envs,
                                "run_dir": str(run_dir),
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    _run_subprocess("--_worker-train", train_spec_path)

                if not train_result_path.is_file():
                    raise FileNotFoundError(
                        f"Missing {train_result_path}; run without --eval-only first."
                    )
                train_result = json.loads(train_result_path.read_text(encoding="utf-8"))

                print(
                    f"[benchmark] Evaluating task={spec.env_id} algo={algo} seed={seed} "
                    f"(ood_corners={args.eval_ood_corners})",
                    flush=True,
                )
                eval_spec_path = run_dir / "eval_spec.json"
                eval_spec_path.write_text(
                    json.dumps(
                        {
                            "run_dir": str(run_dir),
                            "manifest_dir": train_result["manifest_dir"],
                            "device": args.device,
                            "eval_seed": args.eval_seed,
                            "eval_episodes": args.eval_episodes,
                            "eval_num_envs": args.eval_num_envs,
                            "eval_ood_corners": bool(args.eval_ood_corners),
                            "checkpoint_selection": args.checkpoint_selection,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                _run_subprocess("--_worker-eval", eval_spec_path)
                eval_result = json.loads(
                    (run_dir / "eval_result.json").read_text(encoding="utf-8")
                )

                record = {**train_result, "eval": eval_result}
                records.append(record)

    metadata = _collect_metadata(args)
    aggregated = aggregate_records(records)
    report_md = format_markdown_report(metadata, aggregated)

    (output_dir / "results.json").write_text(
        json.dumps(
            {
                "metadata": metadata,
                "records": records,
                "aggregated": aggregated,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "report.md").write_text(report_md, encoding="utf-8")
    print(f"\n{report_md}", flush=True)
    print(f"[benchmark] Saved report to {output_dir / 'report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
