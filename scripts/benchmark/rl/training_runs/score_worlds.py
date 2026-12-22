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
episode ends. Every evaluation builds its own environment and resets it with
the same seed, so all checkpoints see the same start states: a task may keep
state across resets (a curriculum level, start-state weights that follow the
outcome of earlier episodes), and that state must not pass from one evaluation
to the next.

``--gym-config`` evaluates on another deployment of the task than the one the
agent config trains on, for tasks that have a deployment for evaluation. The
results name it the same way however the path was written.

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
from collections.abc import Callable, Mapping, Sequence
import json
import os
from pathlib import Path
import time
from typing import Any

import torch

__all__ = [
    "ParameterGroupScale",
    "evaluate_policy",
    "gym_config_name",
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


class _ScaledStepParameters:
    """Step parameters of a task with every entry of one group scaled.

    Stands in for the parameter binding of a task's transition. The parameters
    the task itself has set stay as they are, in the scaled group and in every
    other group; calls other than :meth:`build_step_params` go to the task's
    binding.
    """

    def __init__(self, binding: Any, dynamics: Any, group: str, factor: float) -> None:
        self._binding = binding
        self._dynamics = dynamics
        self._group = group
        self._factor = float(factor)
        defaults = dynamics.param_spec.defaults((group,), batched=False)[group]
        defaults = defaults.detach().to(
            device=torch.device(dynamics.device), dtype=torch.float32
        )
        self.rows = int(defaults.shape[0])
        worlds = int(dynamics.worlds)
        # The values of a task that sets none of the group, one per row and
        # environment, as ``param_spec.patch`` takes them.
        self._nominal = {
            row: defaults[row].expand(worlds, *defaults[row].shape) * self._factor
            for row in range(self.rows)
        }

    def build_step_params(
        self, overrides: Mapping[str, torch.Tensor] | None = None
    ) -> Mapping[str, torch.Tensor]:
        """Return the task's step parameters with the group scaled."""
        own = self._binding.build_step_params(overrides)
        base = self._dynamics.parameters() if own is None else own
        if self._group in base:
            # The task has set entries of the group: its tensor holds every
            # row, with the nominal value where the task set none.
            scaled = dict(base)
            scaled[self._group] = base[self._group] * self._factor
            return scaled
        return self._dynamics.param_spec.patch(
            base=base, **{self._group: self._nominal}
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._binding, name)


class ParameterGroupScale:
    """Scale every entry of one physics parameter group of a differentiable task.

    ``DifferentiableEnv.set_physics_params`` reaches the parameters a task
    declares under ``env.differentiation.params``. A sweep scales a whole
    group whether the task declares it or not, so this helper lets the
    transition take its step parameters from the task's own binding with the
    group scaled on top: values the task has set (a randomized mass, friction
    or gain) stay in force and are scaled where they belong to the group.
    :meth:`restore` puts the task's own binding back.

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

    def apply(self, group: str, factor: float) -> int:
        """Multiply every entry of ``group`` by ``factor`` for the following steps.

        Returns:
            The number of scaled entries per environment.
        """
        scaled = _ScaledStepParameters(
            self._task_binding, self._transition.service, group, factor
        )
        # The transition asks its binding for the step parameters at every
        # control step.
        self._transition.binding = scaled
        return scaled.rows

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


#: The task configs in the repository and in the installed package.
_TASK_CONFIGS = Path("embodichain/extensions/tasks/configs")


def gym_config_name(path: Path) -> str:
    """Return the name a gym config file gets in results and records.

    One of the packaged task configs is named by its repository-style path
    (``embodichain/extensions/tasks/configs/...``), which is the same from
    every checkout and working directory. Any other file is named by its
    absolute path.
    """
    from embodichain.utils.config_paths import resolve_config_path

    resolved = Path(path).resolve()
    # The directory that repository-style paths stand for; with a base
    # directory a same-named directory below the working directory is ignored.
    packaged = resolve_config_path(_TASK_CONFIGS / "tasks", base_dir=Path.cwd())
    packaged = packaged.resolve().parent
    if resolved.is_relative_to(packaged):
        return (_TASK_CONFIGS / resolved.relative_to(packaged)).as_posix()
    return resolved.as_posix()


def _training_gym_config(config: Mapping[str, Any], agent_dir: Path) -> Path | None:
    """Return the gym config file an agent config trains on, if it names one.

    Found as the training entry point finds it: beside the agent config if a
    relative reference names a file there, else as a config path.
    """
    from embodichain.utils.config_paths import resolve_config_path

    value = (config.get("trainer") or {}).get("gym_config")
    if not value:
        return None
    reference = Path(str(value)).expanduser()
    beside = agent_dir / reference
    if not reference.is_absolute() and beside.exists():
        return beside.resolve()
    return resolve_config_path(reference).resolve()


def _register_tasks() -> None:
    """Make the task environments of the installed packages known to Gym."""
    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )

    discover_task_packages()
    execute_init_hooks()


def _open_runtime(
    config: dict[str, Any],
    *,
    config_dir: Path,
    worlds: int,
    seed: int,
    device: torch.device,
) -> Any:
    """Build the task with ``worlds`` environments and the policy of ``config``."""
    from embodichain.learning.rl.runtime import build_gym_policy_runtime

    return build_gym_policy_runtime(
        config,
        device=device,
        simulation_device=device,
        num_envs=worlds,
        headless=True,
        renderer="no-render",
        gpu_id=(
            device.index if device.type == "cuda" and device.index is not None else 0
        ),
        seed=seed,
        config_dir=config_dir,
    )


def _close_runtime(runtime: Any) -> None:
    """Close an environment and release what the simulation holds for it."""
    from embodichain.lab.sim.sim_manager import SimulationManager

    runtime.close()
    SimulationManager.flush_cleanup_queue()


def main(argv: Sequence[str] | None = None) -> int:
    """Evaluate the given checkpoints and write one JSON per evaluation."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("agent", type=Path, help="training config of the run")
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--gym-config",
        type=Path,
        help="gym config to evaluate on instead of the one the agent config trains on",
    )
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

    from embodichain.utils.config_paths import resolve_config_path
    from embodichain.utils.utility import load_config

    _register_tasks()
    agent = resolve_config_path(args.agent).resolve()
    config = load_config(str(agent))
    # Named in the results only when it is not the gym config of the training,
    # and by one name for every spelling of its path.
    evaluated_on: str | None = None
    if args.gym_config is not None:
        gym_config = resolve_config_path(args.gym_config).resolve()
        if gym_config != _training_gym_config(config, agent.parent):
            evaluated_on = gym_config_name(gym_config)
        config["trainer"]["gym_config"] = str(gym_config)
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    for checkpoint, group, factor in pending:
        # A new environment for every evaluation: state a task keeps across
        # resets must not reach the next checkpoint or the next factor.
        runtime = _open_runtime(
            config,
            config_dir=agent.parent,
            worlds=args.worlds,
            seed=args.seed,
            device=device,
        )
        try:
            transform = load_checkpoint(runtime.policy, checkpoint, device)
            rows = ParameterGroupScale(runtime.env).apply(group, factor) if group else 0
            started = time.perf_counter()
            metrics = evaluate_policy(
                runtime.policy,
                runtime.env,
                worlds=args.worlds,
                seed=args.seed,
                device=device,
                observation_transform=transform,
            )
            seconds = round(time.perf_counter() - started, 1)
            task = runtime.env_id
        finally:
            _close_runtime(runtime)
        result = {
            "task": task,
            "agent": str(args.agent),
            "gym_config": evaluated_on,
            "checkpoint": str(checkpoint),
            "worlds": args.worlds,
            "seed": args.seed,
            "group": group,
            "factor": factor,
            "scaled_rows": rows,
            **metrics,
            "seconds": seconds,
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
