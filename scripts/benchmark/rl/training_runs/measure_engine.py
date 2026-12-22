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

"""Measure the simulation side of one differentiable task with random actions.

One process measures one number of parallel environments:

``forward``
    Control steps per second without gradients.
``both``
    For each rollout length, the time of a rollout that keeps gradients and
    of the backward pass through it, and the memory peak over the two.
``gradient`` (``--grad-check``)
    Per environment, the derivative of the summed reward along its own
    gradient direction against a central difference from the same start
    state.

Timing is ``time.perf_counter()`` around the work with PyTorch and Warp
synchronized before the clock starts and before it stops. The first pass of
every shape warms up and is left out; ``--repeats`` passes follow and the
report gives their median. The memory peak is PyTorch's CUDA allocator
counter, reset before and read after each of those passes outside the timed
window; memory that Warp or the physics backend allocates outside PyTorch is
not included. A rollout length is skipped once twice the last peak would
pass ``--cap-gb``, so a shared card is not filled.

Run: python -m scripts.benchmark.rl.training_runs.measure_engine <agent.yaml> --envs 4096 --out engine/envs_4096.json --grad-check
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import json
from pathlib import Path
import statistics
import time
from typing import Any

import torch

from .collect_run import code_state, gpu_state

__all__ = [
    "check_gradient",
    "format_markdown_report",
    "main",
    "measure_forward",
    "measure_rollout_and_backward",
]

_GIB = 2**30
_RESET_SEED = 141


def _synchronize() -> None:
    """Wait for the queued PyTorch and Warp work of the current device."""
    torch.cuda.synchronize()
    try:
        import warp as wp
    except ImportError:
        return
    wp.synchronize()


def measure_forward(
    env: Any, actions: torch.Tensor, repeats: int
) -> list[dict[str, float]]:
    """Time ``repeats`` forward-only rollouts of ``actions`` after one warm-up.

    Args:
        env: Vectorized environment.
        actions: ``[steps, num_envs, action_dim]`` actions.
        repeats: Timed rollouts.

    Returns:
        ``steps_per_s`` and ``seconds`` of every timed rollout.
    """
    steps, num_envs = actions.shape[:2]
    rows = []
    with torch.no_grad():
        for repeat in range(repeats + 1):
            env.reset(seed=_RESET_SEED)
            _synchronize()
            start = time.perf_counter()
            for step in range(steps):
                env.step(actions[step])
            _synchronize()
            seconds = time.perf_counter() - start
            if repeat:
                rows.append(
                    {"steps_per_s": num_envs * steps / seconds, "seconds": seconds}
                )
    return rows


def measure_rollout_and_backward(
    env: Any, draw: Callable[[int], torch.Tensor], horizon: int, repeats: int
) -> list[dict[str, Any]]:
    """Time a rollout that keeps gradients and the backward pass through it.

    Args:
        env: Differentiable vectorized environment.
        draw: Returns fresh ``[steps, num_envs, action_dim]`` actions.
        horizon: Rollout length in control steps.
        repeats: Timed passes after one warm-up pass.

    Returns:
        Per timed pass ``rollout_s``, ``backward_s``, ``steps_per_s`` over the
        two, the allocator's ``peak_bytes`` during them, the ``base_bytes``
        allocated before, and whether the action gradient was finite.
    """
    rows = []
    for repeat in range(repeats + 1):
        env.reset(seed=_RESET_SEED)
        actions = draw(horizon).requires_grad_(True)
        num_envs = actions.shape[1]
        _synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        total = torch.zeros(num_envs, device=actions.device)
        for step in range(horizon):
            _, reward, _, _, _ = env.step(actions[step])
            total = total + reward
        _synchronize()
        middle = time.perf_counter()
        total.sum().backward()
        _synchronize()
        end = time.perf_counter()
        peak = torch.cuda.max_memory_allocated()
        finite = bool(torch.isfinite(actions.grad).all())
        del total, actions
        if repeat:
            rows.append(
                {
                    "rollout_s": middle - start,
                    "backward_s": end - middle,
                    "steps_per_s": num_envs * horizon / (end - start),
                    "peak_bytes": peak,
                    "base_bytes": base,
                    "grad_finite": finite,
                }
            )
    return rows


def check_gradient(
    env: Any, draw: Callable[[int], torch.Tensor], horizon: int, eps: float
) -> dict[str, Any]:
    """Compare the backpropagated gradient with a central difference.

    For every environment the summed reward of a rollout is differentiated
    along the direction of its own action gradient, where the analytic
    derivative equals the gradient's norm. Environments whose episode ends
    inside one of the three rollouts are left out.

    Args:
        env: Differentiable vectorized environment.
        draw: Returns fresh ``[steps, num_envs, action_dim]`` actions.
        horizon: Rollout length in control steps.
        eps: Step of the central difference along the unit direction.

    Returns:
        ``valid`` and ``ended_inside`` environment counts and, per valid
        environment, ``relative_error``, ``analytic`` and
        ``finite_difference``.
    """
    env.reset(seed=11)
    state_tensors, state_metadata = env.capture_checkpoint_state()
    actions = draw(horizon).requires_grad_(True)
    num_envs, device = actions.shape[1], actions.device
    total = torch.zeros(num_envs, device=device, dtype=torch.float64)
    ended = torch.zeros(num_envs, dtype=torch.bool, device=device)
    for step in range(horizon):
        _, reward, terminated, truncated, _ = env.step(actions[step])
        total = total + reward.double()
        ended |= terminated | truncated
    total.sum().backward()
    gradient = actions.grad.detach()
    norm = gradient.permute(1, 0, 2).reshape(num_envs, -1).norm(dim=1)
    direction = gradient / norm.clamp_min(1.0e-12)[None, :, None]
    base_actions = actions.detach()
    del total, actions

    def rollout(delta: float) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            env.restore_checkpoint_state(
                tuple(tensor.clone() for tensor in state_tensors), state_metadata
            )
            reward_sum = torch.zeros(num_envs, device=device, dtype=torch.float64)
            over = torch.zeros(num_envs, dtype=torch.bool, device=device)
            for step in range(horizon):
                _, reward, terminated, truncated, _ = env.step(
                    base_actions[step] + delta * direction[step]
                )
                reward_sum = reward_sum + reward.double()
                over |= terminated | truncated
        return reward_sum, over

    plus, over_plus = rollout(eps)
    minus, over_minus = rollout(-eps)
    difference = (plus - minus) / (2.0 * eps)
    ended_inside = ended | over_plus | over_minus
    valid = ~ended_inside & (norm > 0) & torch.isfinite(norm)
    relative = (norm.double() - difference).abs() / difference.abs().clamp_min(1.0e-12)
    env.reset(seed=_RESET_SEED)
    return {
        "eps": eps,
        "valid": int(valid.sum()),
        "ended_inside": int(ended_inside.sum()),
        "relative_error": relative[valid].cpu().tolist(),
        "analytic": norm[valid].cpu().tolist(),
        "finite_difference": difference[valid].cpu().tolist(),
    }


def _table(rows: Sequence[Mapping[str, Any]], empty: str) -> list[str]:
    if not rows:
        return [empty]
    headers = list(rows[0])
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *("| " + " | ".join(str(row[h]) for h in headers) + " |" for row in rows),
    ]


def format_markdown_report(result: Mapping[str, Any]) -> str:
    """Format one measurement as the benchmark report."""
    envs = result["envs"]
    forward = statistics.median(row["steps_per_s"] for row in result["forward"])
    forward_ms = statistics.median(row["seconds"] for row in result["forward"]) * 1e3
    perf_rows: list[dict[str, Any]] = [
        {
            "num_envs": envs,
            "rollout_steps": result["forward_steps"],
            "mode": "forward only",
            "cost_time_ms": f"{forward_ms:.2f}",
            "steps_per_s": f"{forward:,.0f}",
            "rollout_ms": f"{forward_ms:.2f}",
            "backward_ms": "-",
            "peak_gpu_mb": "-",
        }
    ]
    metric_rows: list[dict[str, Any]] = []
    for horizon, rows in result["both"].items():
        if not isinstance(rows, list):
            continue
        perf_rows.append(
            {
                "num_envs": envs,
                "rollout_steps": horizon,
                "mode": "forward + backward",
                "cost_time_ms": f"{statistics.median(r['rollout_s'] + r['backward_s'] for r in rows) * 1e3:.2f}",
                "steps_per_s": f"{statistics.median(r['steps_per_s'] for r in rows):,.0f}",
                "rollout_ms": f"{statistics.median(r['rollout_s'] for r in rows) * 1e3:.2f}",
                "backward_ms": f"{statistics.median(r['backward_s'] for r in rows) * 1e3:.2f}",
                "peak_gpu_mb": f"{max(r['peak_bytes'] for r in rows) / 2**20:.1f}",
            }
        )
        check = result["gradient"].get(horizon)
        errors = (check or {}).get("relative_error") or []
        metric_rows.append(
            {
                "num_envs": envs,
                "rollout_steps": horizon,
                "finite_action_gradient": all(r["grad_finite"] for r in rows),
                "gradient_check_envs": check["valid"] if check else "-",
                "median_relative_error_pct": (
                    f"{statistics.median(errors) * 100:.4f}" if errors else "-"
                ),
                "max_relative_error_pct": f"{max(errors) * 100:.4f}" if errors else "-",
            }
        )
    machine = result.get("machine") or {}
    code = result.get("code") or {}
    versions = {
        name: version
        for name, version in code.items()
        if name not in ("commit", "uncommitted_changes") and version
    }
    skipped = [h for h, rows in result["both"].items() if not isinstance(rows, list)]
    notes = [
        f"Task `{result['task']}`, control step {result['step_dt']} s, "
        f"action dimension {result['action_dim']}, random actions.",
        f"Device `{result['device']}` ({machine.get('gpu', 'unknown GPU')}, "
        f"{machine.get('gpu_memory_used_mib', '?')} MiB in use and "
        f"{machine.get('gpu_utilization_pct', '?')}% utilization before the "
        "measurement); "
        + ", ".join(f"{name} {version}" for name, version in versions.items())
        + ".",
        f"Wall time from `time.perf_counter()` with PyTorch and Warp synchronized "
        f"around every pass; one warm-up pass, then the median of {result['repeats']} "
        f"passes. `cost_time_ms` is one pass: the rollout, and the backward pass "
        f"where it is taken. {result.get('cpu_threads', '?')} PyTorch CPU threads.",
        "`peak_gpu_mb` is the peak of PyTorch's CUDA allocator over a rollout and "
        "its backward pass, read outside the timed window of the same pass; "
        "allocations outside PyTorch and CPU memory are not measured.",
        "No algorithms are compared, so there is no leaderboard.",
    ]
    if skipped:
        notes.append(
            "Rollout lengths skipped to stay under the memory cap: "
            + ", ".join(skipped)
            + "."
        )
    lines = [
        "# Differentiable simulation throughput, memory and gradient check",
        "",
        "## Time & Memory",
        "",
        *_table(perf_rows, "No time/memory rows were produced."),
        "",
        "## Success & Other Metrics",
        "",
        *_table(metric_rows, "No success/metric rows were produced."),
        "",
        "## Leaderboard",
        "",
        "No leaderboard rows were produced.",
        "",
        "## Notes",
        "",
        *(f"- {note}" for note in notes),
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Measure one environment count and write the JSON result and report."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "agent", type=Path, help="agent config of a differentiable method"
    )
    parser.add_argument("--envs", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True, help="result JSON")
    parser.add_argument("--report", type=Path, help="default: <out>.md")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--horizons", default="1,2,4,8,16,32,64,128")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--forward-steps", type=int, default=128)
    parser.add_argument("--cap-gb", type=float, default=10.0)
    parser.add_argument("--grad-check", action="store_true")
    parser.add_argument("--eps", type=float, default=1.0e-3)
    parser.add_argument("--action-scale", type=float, default=0.3)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be positive.")
    horizons = [int(horizon) for horizon in args.horizons.split(",")]

    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )
    from embodichain.lab.sim.sim_manager import SimulationManager
    from embodichain.learning.rl.runtime import build_gym_policy_runtime
    from embodichain.utils.config_paths import resolve_config_path
    from embodichain.utils.utility import load_config

    discover_task_packages()
    execute_init_hooks()
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None:
        # Synchronization and the memory counters act on the current device.
        # A device without an index is the current one already.
        torch.cuda.set_device(device)
    agent = resolve_config_path(args.agent).resolve()
    runtime = build_gym_policy_runtime(
        load_config(str(agent)),
        device=device,
        simulation_device=device,
        num_envs=args.envs,
        headless=True,
        renderer="no-render",
        gpu_id=device.index or 0,
        seed=11,
        config_dir=agent.parent,
    )
    try:
        env = runtime.env
        action_dim = int(env.single_action_space.shape[-1])
        generator = torch.Generator(device=device).manual_seed(108)

        def draw(steps: int) -> torch.Tensor:
            actions = torch.empty((steps, args.envs, action_dim), device=device)
            return actions.uniform_(
                -args.action_scale, args.action_scale, generator=generator
            )

        result: dict[str, Any] = {
            "task": runtime.env_id,
            "agent": str(args.agent),
            "envs": args.envs,
            "device": str(device),
            "step_dt": float(env.step_dt),
            "action_dim": action_dim,
            "max_episode_steps": int(env.max_episode_steps),
            "repeats": args.repeats,
            "forward_steps": args.forward_steps,
            "action_scale": args.action_scale,
            "cpu_threads": torch.get_num_threads(),
            "code": code_state(),
            "machine": gpu_state(str(device)),
            "forward": measure_forward(env, draw(args.forward_steps), args.repeats),
            "both": {},
            "gradient": {},
        }
        last_peak = 0.0
        for horizon in horizons:
            if 2.0 * last_peak > args.cap_gb * _GIB:
                result["both"][str(horizon)] = {
                    "skipped": f"twice the last peak passes {args.cap_gb} GiB"
                }
                continue
            rows = measure_rollout_and_backward(env, draw, horizon, args.repeats)
            last_peak = max(row["peak_bytes"] for row in rows)
            result["both"][str(horizon)] = rows
        if args.grad_check:
            for horizon in horizons:
                if isinstance(result["both"][str(horizon)], list):
                    result["gradient"][str(horizon)] = check_gradient(
                        env, draw, horizon, args.eps
                    )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result), encoding="utf-8")
        report = args.report or args.out.with_suffix(".md")
        report.write_text(format_markdown_report(result), encoding="utf-8")
        print(format_markdown_report(result))
        print(f"Result saved: {args.out}")
        print(f"Markdown report saved: {report}")
    finally:
        runtime.close()
        SimulationManager.flush_cleanup_queue()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
