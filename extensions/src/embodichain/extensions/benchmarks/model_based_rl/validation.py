# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Static and runtime contract validator for Model-Based RL benchmark suites."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .contracts import SuiteSpec, TaskSpec
from .registry import (
    load_suite,
    load_task_registry,
    resolve_agent_config,
    resolve_method,
    resolve_task_config_dir,
)

__all__ = [
    "ValidationIssue",
    "validate_suite",
    "validate_task_contract",
]


@dataclass(frozen=True)
class ValidationIssue:
    """Single contract validation diagnostic for a task or suite."""

    task_id: str
    severity: str
    message: str


def validate_task_contract(
    task: TaskSpec,
    *,
    check_registration: bool = True,
) -> list[ValidationIssue]:
    """Validate one :class:`TaskSpec` against its YAML files and RL config contracts."""
    if task.executor == "manipulation":
        task.validate()
        return [
            ValidationIssue(task.task_id, "error", f"Unsupported method {key!r}.")
            for key in task.algorithms
            if key not in ("apg", "shac", "ppo")
        ]
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg, get_manager_modules
    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
        get_env_spec,
    )
    from embodichain.learning.rl import (
        AdversarialDRCfg,
        DifferentiableTrainerCfg,
        build_bptt_strategy,
        normalize_rollout_mode,
    )
    from embodichain.learning.rl.algo import get_registered_algo_names
    from embodichain.utils.config_paths import resolve_config_path

    from .tasks import register_tasks

    issues: list[ValidationIssue] = []

    if check_registration:
        discover_task_packages()
        execute_init_hooks()
        register_tasks()
        try:
            spec = get_env_spec(task.env_id)
            if not spec.supports_rl:
                issues.append(
                    ValidationIssue(
                        task.task_id,
                        "error",
                        f"Environment {task.env_id!r} has supports_rl=False.",
                    )
                )
        except Exception as exc:
            issues.append(
                ValidationIssue(
                    task.task_id,
                    "error",
                    f"Environment {task.env_id!r} is not registered: {exc}",
                )
            )

    try:
        config_dir = resolve_task_config_dir(task)
    except FileNotFoundError as exc:
        issues.append(ValidationIssue(task.task_id, "error", str(exc)))
        return issues

    env_yaml = config_dir / "env.yaml"
    if not env_yaml.is_file():
        issues.append(
            ValidationIssue(task.task_id, "error", f"Missing env.yaml at {env_yaml}.")
        )
        return issues

    raw_env = yaml.safe_load(env_yaml.read_text(encoding="utf-8"))
    if raw_env.get("id") != task.env_id:
        issues.append(
            ValidationIssue(
                task.task_id,
                "error",
                f"env.yaml id {raw_env.get('id')!r} != TaskSpec.env_id {task.env_id!r}.",
            )
        )
    try:
        env_cfg = config_to_cfg(
            raw_env, manager_modules=get_manager_modules(), source_path=env_yaml
        )
        if env_cfg.differentiation is None:
            issues.append(
                ValidationIssue(
                    task.task_id,
                    "error",
                    "env.yaml must declare env.differentiation.",
                )
            )
        else:
            if env_cfg.differentiation.mode != task.track:
                issues.append(
                    ValidationIssue(
                        task.task_id,
                        "error",
                        f"env.differentiation.mode={env_cfg.differentiation.mode!r} "
                        f"!= task.track={task.track!r}.",
                    )
                )
            env_cfg.differentiation.validate()
    except Exception as exc:
        issues.append(
            ValidationIssue(
                task.task_id,
                "error",
                f"Strict Gym config decoding failed for {env_yaml}: {exc}",
            )
        )

    registered_algos = set(get_registered_algo_names())
    for algo_key in task.algorithms:
        try:
            resolve_method(algo_key)
            agent_path, _ = resolve_agent_config(config_dir, algo_key)
        except Exception as exc:
            issues.append(ValidationIssue(task.task_id, "error", str(exc)))
            continue

        cfg = yaml.safe_load(agent_path.read_text(encoding="utf-8"))
        gym_ref = cfg.get("trainer", {}).get("gym_config")
        if not gym_ref:
            issues.append(
                ValidationIssue(
                    task.task_id,
                    "error",
                    f"Agent {agent_path} is missing trainer.gym_config.",
                )
            )
        else:
            resolved_gym = resolve_config_path(
                gym_ref, base_dir=agent_path.parent
            ).resolve()
            if resolved_gym != env_yaml.resolve():
                issues.append(
                    ValidationIssue(
                        task.task_id,
                        "error",
                        f"Agent {agent_path} resolves gym_config to {resolved_gym}, "
                        f"expected {env_yaml.resolve()}.",
                    )
                )

        algo_name = str(cfg.get("algorithm", {}).get("name", "")).lower()
        if algo_name not in registered_algos:
            issues.append(
                ValidationIssue(
                    task.task_id,
                    "error",
                    f"Agent {agent_path} references unknown algorithm {algo_name!r}.",
                )
            )

        trainer_cfg = cfg.get("trainer", {})
        if "rollout_mode" in trainer_cfg:
            try:
                mode = normalize_rollout_mode(trainer_cfg["rollout_mode"])
                use_cg = bool(trainer_cfg.get("use_cuda_graph", False))
                bptt_opts = dict(trainer_cfg.get("bptt_options") or {})
                strategy_opts = dict(bptt_opts)
                if use_cg:
                    strategy_opts["use_cuda_graph"] = True
                strategy = build_bptt_strategy(mode, **strategy_opts)
                adv = trainer_cfg.get("adversarial_dr")
                diff_cfg = DifferentiableTrainerCfg(
                    rollout_mode=mode,
                    use_cuda_graph=use_cg,
                    segment_length=int(trainer_cfg["segment_length"]),
                    update_horizon=int(trainer_cfg["update_horizon"]),
                    action_adjoint_max_norm=float(
                        trainer_cfg.get("action_adjoint_max_norm", 0.0)
                    ),
                    action_adjoint_clip_quantile=float(
                        trainer_cfg.get("action_adjoint_clip_quantile", 0.0)
                    ),
                    adversarial_dr=AdversarialDRCfg(**adv) if adv else None,
                    bptt_options=bptt_opts or None,
                )
                strategy.validate_config(diff_cfg, diff_cfg.update_horizon)
            except Exception as exc:
                issues.append(
                    ValidationIssue(
                        task.task_id,
                        "error",
                        f"Invalid differentiable trainer config in {agent_path}: {exc}",
                    )
                )

    return issues


def validate_suite(
    suite: str | Path | SuiteSpec,
    *,
    check_registration: bool = True,
) -> list[ValidationIssue]:
    """Validate every task and method declared by a suite."""
    suite_spec = suite if isinstance(suite, SuiteSpec) else load_suite(suite)
    registry = load_task_registry()
    issues: list[ValidationIssue] = []

    if suite_spec.suite_id == "manipulation" and (
        suite_spec.seeds != (11,)
        or suite_spec.eval_episodes != 256
        or suite_spec.iterations_override is not None
        or suite_spec.num_envs_override is not None
    ):
        issues.append(
            ValidationIssue(
                suite_spec.suite_id,
                "error",
                "Manipulation requires seed 11, 256 held-out episodes and fixed budgets.",
            )
        )

    for method_id in suite_spec.methods:
        try:
            resolve_method(method_id)
        except KeyError as exc:
            issues.append(ValidationIssue(suite_spec.suite_id, "error", str(exc)))

    for task_id in suite_spec.tasks:
        if task_id not in registry:
            issues.append(
                ValidationIssue(
                    task_id,
                    "error",
                    f"Suite {suite_spec.suite_id!r} references unknown task {task_id!r}.",
                )
            )
            continue
        task = registry[task_id]
        if (task.executor == "manipulation") != (suite_spec.suite_id == "manipulation"):
            issues.append(
                ValidationIssue(
                    task_id, "error", "Run manipulation tasks in their own suite."
                )
            )
        if task.executor == "manipulation" and not set(suite_spec.methods).issubset(
            task.algorithms
        ):
            issues.append(
                ValidationIssue(
                    task_id, "error", "Unsupported manipulation suite method."
                )
            )
        if task.track != suite_spec.track:
            issues.append(
                ValidationIssue(
                    task_id,
                    "error",
                    f"Task track {task.track!r} does not match suite track {suite_spec.track!r}.",
                )
            )
        issues.extend(
            validate_task_contract(task, check_registration=check_registration)
        )

    return issues
