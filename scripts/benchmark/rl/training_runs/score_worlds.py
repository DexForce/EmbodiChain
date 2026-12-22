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

"""Evaluate checkpoints on held-out start states.

Every checkpoint is evaluated with
:func:`embodichain.learning.rl.evaluation.evaluate_episodes` on ``--worlds``
parallel environments reset with ``--seed``. The first episode of every
environment counts (``episode_allocation="balanced"``), the policy acts
deterministically, the observation normalizer saved in the checkpoint is
applied, and success is the task's own ``info["success"]`` at the step the
episode ends. The environment is built once and reset with the same seed
before every evaluation, so all checkpoints see the same start states.

``--sweep GROUP=F1,F2,...`` repeats the evaluation with every entry of one
physics parameter group (``body_mass``, ``geom_friction``, ...) multiplied by
each factor. Nothing is trained and the checkpoint is not changed.

One JSON per evaluation is written to ``--out-dir``: ``<checkpoint stem>.json``,
or ``<checkpoint stem>__<group>_x<factor>.json`` for a sweep. An evaluation
whose file exists is skipped unless ``--force`` is given.

Run: python -m scripts.benchmark.rl.training_runs.score_worlds <agent.yaml> <checkpoint> [<checkpoint> ...] --out-dir DIR
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import torch

__all__ = [
    "ParameterGroupScale",
    "evaluate_policy",
    "load_checkpoint",
    "main",
    "parse_sweeps",
    "result_name",
]


def parse_sweeps(items: Sequence[str]) -> list[tuple[str | None, float]]:
    """Expand ``GROUP=F1,F2,...`` arguments into ``(group, factor)`` settings.

    Without any argument the result is the single nominal setting ``(None, 1.0)``.
    """
    settings: list[tuple[str | None, float]] = []
    for item in items:
        group, separator, factors = item.partition("=")
        if not group or not separator or not factors:
            raise ValueError(f"--sweep expects GROUP=F1,F2,..., got {item!r}.")
        settings.extend((group, float(factor)) for factor in factors.split(","))
    return settings or [(None, 1.0)]


def result_name(checkpoint: Path, group: str | None, factor: float) -> str:
    """Return the result file stem of one evaluation."""
    return checkpoint.stem + (f"__{group}_x{factor:g}" if group else "")


class ParameterGroupScale:
    """Scale every entry of one physics parameter group of a differentiable task.

    ``DifferentiableEnv.set_physics_params`` reaches the parameters a task
    declares under ``env.differentiation.params``. A sweep scales a whole
    group whether the task declares it or not, so this helper binds every row
    of the group on the task's functional dynamics and lets the transition use
    that binding for the evaluation. :meth:`restore` puts the task's own
    binding back.

    Args:
        env: A ``DifferentiableEnv`` task in ``dynamics`` mode.
    """

    def __init__(self, env: Any) -> None:
        base = getattr(env, "unwrapped", env)
        transition = getattr(base, "_executor", None)
        if transition is None or getattr(transition, "service", None) is None:
            raise RuntimeError(
                "A parameter sweep needs a DifferentiableEnv task with "
                "env.differentiation.mode=dynamics."
            )
        self._transition = transition
        self._task_binding = transition.binding
        self._bindings: dict[str, tuple[Any, dict[str, torch.Tensor], int]] = {}

    def apply(self, group: str, factor: float) -> int:
        """Multiply every entry of ``group`` by ``factor`` for the following steps.

        Returns:
            The number of scaled entries per environment.
        """
        from embodichain.lab._mujoco_parameters import (
            DiffMuJoCoParamBinding,
            DiffPhysicsParamSpec,
        )

        if group not in self._bindings:
            dynamics = self._transition.service
            defaults = dynamics.param_spec.defaults((group,), batched=False)
            rows = int(defaults[group].shape[0])
            specs = tuple(
                DiffPhysicsParamSpec(group=group, entity=row, name=f"{group}:{row}")
                for row in range(rows)
            )
            binding = DiffMuJoCoParamBinding(dynamics, SimpleNamespace(params=specs))
            nominal = binding.default_physics_params(batched=True)
            self._bindings[group] = (binding, nominal, rows)
        binding, nominal, rows = self._bindings[group]
        binding.set_physics_params(
            {name: value * factor for name, value in nominal.items()}
        )
        # The transition asks its binding for the step parameters at every
        # control step.
        self._transition.binding = binding
        return rows

    def restore(self) -> None:
        """Put the task's own parameter binding back."""
        self._transition.binding = self._task_binding


def load_checkpoint(
    policy: torch.nn.Module, checkpoint: Path, device: torch.device
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Load a checkpoint into ``policy`` and return its observation transform.

    Returns:
        The frozen ``normalize`` of the observation normalizer saved in the
        checkpoint, or ``None`` when the run trained without one.
    """
    from embodichain.learning.rl.normalization import RunningObservationNormalizer

    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    policy.load_state_dict(payload["policy"])
    saved = payload.get("observation_normalizer")
    if saved is None:
        return None
    mean = torch.as_tensor(saved["mean"])
    normalizer = RunningObservationNormalizer(
        observation_dim=int(mean.numel()), device=device
    )
    normalizer.load_state_dict(saved)
    return normalizer.normalize


def evaluate_policy(
    policy: torch.nn.Module,
    env: Any,
    *,
    worlds: int,
    seed: int,
    device: torch.device,
    observation_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Evaluate the first episode of every environment.

    Args:
        policy: Policy with the checkpoint already loaded.
        env: Vector environment with ``worlds`` parallel environments.
        worlds: Number of parallel environments, one scored episode each.
        seed: Reset seed that fixes the held-out start states.
        device: Policy device.
        observation_transform: Frozen observation preprocessing of the run.

    Returns:
        ``success`` (count), ``success_rate``, its 95% Wilson interval
        ``success_rate_ci95``, ``mean_return``, ``mean_length`` and the
        ``per_world`` success, return and length in environment order.
    """
    from embodichain.learning.rl.evaluation import evaluate_episodes

    episodes: dict[int, dict[str, Any]] = {}

    def keep(episode: dict[str, Any]) -> None:
        episodes[int(episode["env_id"])] = episode

    torch.manual_seed(seed)
    metrics = evaluate_episodes(
        policy=policy,
        env=env,
        num_episodes=worlds,
        device=device,
        seed=seed,
        observation_transform=observation_transform,
        episode_allocation="balanced",
        on_scored_episode=keep,
    )
    if sorted(episodes) != list(range(worlds)):
        raise RuntimeError(
            f"Expected one scored episode for each of {worlds} environments, "
            f"got {len(episodes)}; build the environment with num_envs={worlds}."
        )
    ordered = [episodes[index] for index in range(worlds)]
    if any("success" not in episode for episode in ordered):
        raise RuntimeError("The task reports no info['success'] to evaluate.")
    success = [int(float(episode["success"]) > 0.5) for episode in ordered]
    return {
        "success": sum(success),
        "success_rate": sum(success) / worlds,
        "success_rate_ci95": [
            metrics.get("eval/success_ci95_low"),
            metrics.get("eval/success_ci95_high"),
        ],
        "mean_return": float(metrics["eval/avg_reward"]),
        "mean_length": float(metrics["eval/avg_length"]),
        "per_world": {
            "success": success,
            "return": [round(float(episode["return"]), 4) for episode in ordered],
            "length": [int(episode["length"]) for episode in ordered],
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Evaluate the given checkpoints and write one JSON per evaluation."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("agent", type=Path, help="training config of the run")
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=256)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--sweep", action="append", default=[], metavar="GROUP=F1,F2,..."
    )
    parser.add_argument(
        "--force", action="store_true", help="evaluate again even if the JSON exists"
    )
    args = parser.parse_args(argv)
    settings = parse_sweeps(args.sweep)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        (checkpoint, group, factor)
        for checkpoint in args.checkpoints
        for group, factor in settings
        if args.force
        or not (
            args.out_dir / f"{result_name(checkpoint, group, factor)}.json"
        ).exists()
    ]
    if not pending:
        return 0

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
    agent = resolve_config_path(args.agent).resolve()
    config = load_config(str(agent))
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    runtime = build_gym_policy_runtime(
        config,
        device=device,
        simulation_device=device,
        num_envs=args.worlds,
        headless=True,
        renderer="no-render",
        gpu_id=(
            device.index if device.type == "cuda" and device.index is not None else 0
        ),
        seed=args.seed,
        config_dir=agent.parent,
    )
    try:
        scale = (
            ParameterGroupScale(runtime.env)
            if any(group for _, group, _ in pending)
            else None
        )
        loaded: Path | None = None
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None
        for checkpoint, group, factor in pending:
            if checkpoint != loaded:
                transform = load_checkpoint(runtime.policy, checkpoint, device)
                loaded = checkpoint
            started = time.perf_counter()
            rows = 0
            if scale is not None:
                scale.restore()
                if group:
                    rows = scale.apply(group, factor)
            metrics = evaluate_policy(
                runtime.policy,
                runtime.env,
                worlds=args.worlds,
                seed=args.seed,
                device=device,
                observation_transform=transform,
            )
            result = {
                "task": runtime.env_id,
                "agent": str(args.agent),
                "checkpoint": str(checkpoint),
                "worlds": args.worlds,
                "seed": args.seed,
                "group": group,
                "factor": factor,
                "scaled_rows": rows,
                **metrics,
                "seconds": round(time.perf_counter() - started, 1),
            }
            out = args.out_dir / f"{result_name(checkpoint, group, factor)}.json"
            # In one step: a process stopped half-way leaves no cut-off file
            # behind for run_one, which reads every result of the directory.
            partial = out.with_name(out.name + ".partial")
            partial.write_text(json.dumps(result), encoding="utf-8")
            os.replace(partial, out)
            summary = {
                key: value
                for key, value in result.items()
                if key not in ("per_world", "agent")
            }
            summary["checkpoint"] = checkpoint.name
            print("SCORE " + json.dumps(summary), flush=True)
        if scale is not None:
            scale.restore()
    finally:
        runtime.close()
        SimulationManager.flush_cleanup_queue()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
