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

"""Declarative task, method, and suite registry for the Model-Based RL benchmark."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from embodichain.utils.config_paths import resolve_config_path

from .contracts import CriterionSpec, MethodSpec, SuiteSpec, TaskSpec

__all__ = [
    "METHOD_REGISTRY",
    "list_suites",
    "load_suite",
    "load_task_registry",
    "resolve_agent_config",
    "resolve_method",
    "resolve_task_config_dir",
]

_PACKAGE_ROOT = Path(__file__).resolve().parent
_SUITES_DIR = _PACKAGE_ROOT / "suites"
_TASKS_DIR = _SUITES_DIR / "tasks"

_CG_BPTT_OPTION_KEYS = frozenset(
    {
        "warmup_steps",
        "capture_critic_update",
        "track_episode_stats",
        "graph_chunk_steps",
    }
)

METHOD_REGISTRY: dict[str, MethodSpec] = {
    "ppo": MethodSpec(
        method_id="ppo",
        algorithm="ppo",
        family="model_free",
        role="baseline",
        runtime_backend="eager",
        value_bootstrap=True,
        uses_physics_gradient=False,
        agent_config_key="ppo",
    ),
    "apg": MethodSpec(
        method_id="apg",
        algorithm="apg",
        family="analytic",
        role="candidate",
        runtime_backend="eager",
        value_bootstrap=False,
        uses_physics_gradient=True,
        agent_config_key="apg",
    ),
    "shac": MethodSpec(
        method_id="shac",
        algorithm="shac",
        family="analytic",
        role="candidate",
        runtime_backend="cuda_graph",
        value_bootstrap=True,
        uses_physics_gradient=True,
        agent_config_key="shac",
    ),
    "shac_eager": MethodSpec(
        method_id="shac_eager",
        algorithm="shac",
        family="analytic",
        role="reference",
        runtime_backend="eager",
        value_bootstrap=True,
        uses_physics_gradient=True,
        agent_config_key="shac",
        trainer_overrides={
            "use_cuda_graph": False,
            "__strip_cg_bptt_options__": True,
        },
    ),
    "ahac": MethodSpec(
        method_id="ahac",
        algorithm="ahac",
        family="analytic",
        role="candidate",
        runtime_backend="eager",
        value_bootstrap=True,
        uses_physics_gradient=True,
        agent_config_key="ahac",
    ),
    "grad_advdr": MethodSpec(
        method_id="grad_advdr",
        algorithm="grad_advdr",
        family="analytic",
        role="candidate",
        runtime_backend="eager",
        value_bootstrap=True,
        uses_physics_gradient=True,
        agent_config_key="grad_advdr",
    ),
    "hybrid": MethodSpec(
        method_id="hybrid",
        algorithm="hybrid_apg",
        family="hybrid",
        role="candidate",
        runtime_backend="cuda_graph",
        value_bootstrap=True,
        uses_physics_gradient=True,
        agent_config_key="hybrid",
    ),
    "channel_hybrid": MethodSpec(
        method_id="channel_hybrid",
        algorithm="channel_hybrid",
        family="hybrid",
        role="candidate",
        runtime_backend="eager",
        value_bootstrap=True,
        uses_physics_gradient=True,
        agent_config_key="channel_hybrid",
    ),
    "update_hybrid": MethodSpec(
        method_id="update_hybrid",
        algorithm="update_hybrid",
        family="hybrid",
        role="candidate",
        runtime_backend="eager",
        value_bootstrap=True,
        uses_physics_gradient=True,
        agent_config_key="update_hybrid",
    ),
    "supermimic": MethodSpec(
        method_id="supermimic",
        algorithm="supermimic",
        family="surrogate",
        role="reference",
        runtime_backend="eager",
        value_bootstrap=True,
        uses_physics_gradient=False,
        agent_config_key="supermimic",
    ),
}


for _method_spec in METHOD_REGISTRY.values():
    _method_spec.validate()


def _parse_criterion(raw: dict[str, Any]) -> CriterionSpec:
    spec = CriterionSpec(
        name=str(raw["name"]),
        kind=raw["kind"],
        metric_key=str(raw.get("metric_key", "success")),
        threshold=float(raw.get("threshold", 0.5)),
        comparator=raw.get("comparator", ">="),
        hold_steps=int(raw.get("hold_steps", 1)),
        description=str(raw.get("description", "")),
    )
    spec.validate()
    return spec


@lru_cache(maxsize=1)
def load_task_registry() -> dict[str, TaskSpec]:
    """Load all declarative task definitions from ``suites/tasks/*.yaml``."""
    registry: dict[str, TaskSpec] = {}
    for yaml_path in sorted(_TASKS_DIR.glob("*.yaml")):
        payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        tasks_block = payload.get("tasks", {})
        if not isinstance(tasks_block, dict):
            raise ValueError(f"Expected mapping under 'tasks' in {yaml_path}.")
        for task_id, entry in tasks_block.items():
            if task_id in registry:
                raise ValueError(
                    f"Duplicate benchmark task_id {task_id!r} in {yaml_path}."
                )
            strict_raw = entry.get("strict_criterion")
            spec = TaskSpec(
                task_id=str(task_id),
                env_id=str(entry["env_id"]),
                family=entry["family"],
                track=entry["track"],
                ownership=entry["ownership"],
                config_dir=entry.get("config_dir"),
                executor=entry.get("executor", "gym"),
                eval_seed=entry.get("eval_seed"),
                algorithms=tuple(str(a) for a in entry["algorithms"]),
                primary_criterion=_parse_criterion(entry["primary_criterion"]),
                strict_criterion=(
                    _parse_criterion(strict_raw) if strict_raw is not None else None
                ),
                specialist_metrics=tuple(
                    str(k) for k in entry.get("specialist_metrics", ())
                ),
                supports_ood_corners=bool(entry.get("supports_ood_corners", False)),
                robustness_perturbation_scale=float(
                    entry.get("robustness_perturbation_scale", 0.20)
                ),
                sim_prerequisites=tuple(
                    str(p) for p in entry.get("sim_prerequisites", ("rigid_only",))
                ),
                grad_tags=tuple(str(t) for t in entry.get("grad_tags", ())),
                isaac_reference_id=entry.get("isaac_reference_id"),
                notes=str(entry.get("notes", "")),
            )
            spec.validate()
            registry[task_id] = spec
    return registry


def list_suites() -> tuple[str, ...]:
    """Return available built-in suite IDs in sorted order."""
    return tuple(sorted(p.stem for p in _SUITES_DIR.glob("*.yaml")))


def load_suite(suite: str | Path) -> SuiteSpec:
    """Load one built-in suite by ID or a custom suite YAML file path."""
    candidate = Path(suite)
    if candidate.is_file():
        yaml_path = candidate
    else:
        yaml_path = _SUITES_DIR / f"{suite}.yaml"
        if not yaml_path.is_file():
            raise FileNotFoundError(
                f"Unknown suite {suite!r}; available built-in suites: {list_suites()}."
            )
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    spec = SuiteSpec(
        suite_id=str(raw["suite_id"]),
        tier=raw["tier"],
        track=raw["track"],
        tasks=tuple(str(t) for t in raw["tasks"]),
        methods=tuple(str(m) for m in raw["methods"]),
        seeds=tuple(int(s) for s in raw.get("seeds", (0,))),
        selection_protocol=raw.get("selection_protocol", "fixed_budget"),
        eval_episodes=int(raw.get("eval_episodes", 256)),
        eval_seed=int(raw.get("eval_seed", 777)),
        val_seed=int(raw.get("val_seed", 2731)),
        success_threshold=float(raw.get("success_threshold", 0.80)),
        sustain_evals=int(raw.get("sustain_evals", 3)),
        iterations_override=(
            int(raw["iterations_override"])
            if raw.get("iterations_override") is not None
            else None
        ),
        num_envs_override=(
            int(raw["num_envs_override"])
            if raw.get("num_envs_override") is not None
            else None
        ),
        enable_gradient_audit=bool(raw.get("enable_gradient_audit", False)),
        enable_throughput_bench=bool(raw.get("enable_throughput_bench", False)),
        enable_robustness=bool(raw.get("enable_robustness", False)),
        enable_fidelity=bool(raw.get("enable_fidelity", False)),
        protocol_version=str(raw.get("protocol_version", "1.0")),
        description=str(raw.get("description", "")),
    )
    spec.validate()
    return spec


def resolve_method(method_id: str) -> MethodSpec:
    """Resolve a canonical method identifier from :data:`METHOD_REGISTRY`."""
    key = method_id.strip().lower()
    if key not in METHOD_REGISTRY:
        raise KeyError(
            f"Unknown method {method_id!r}; expected one of {sorted(METHOD_REGISTRY)}."
        )
    return METHOD_REGISTRY[key]


def resolve_task_config_dir(task: TaskSpec) -> Path:
    """Resolve a task's configuration directory for both benchmark and official tasks."""
    if task.config_dir is None:
        raise ValueError(f"Task {task.task_id!r} has no Gym config directory.")
    raw_path = Path(task.config_dir).expanduser()
    if raw_path.is_absolute():
        path = raw_path.resolve()
        if not path.is_dir():
            raise FileNotFoundError(
                f"Task config directory not found for {task.task_id!r}: {path}"
            )
        return path
    if task.ownership == "benchmark":
        path = (_PACKAGE_ROOT / task.config_dir).resolve()
        if not path.is_dir():
            raise FileNotFoundError(
                f"Benchmark task config directory not found for {task.task_id!r}: {path}"
            )
        return path
    path = resolve_config_path(task.config_dir).resolve()
    if not path.is_dir():
        raise FileNotFoundError(
            f"Official task config directory not found for {task.task_id!r}: {path}"
        )
    return path


def resolve_agent_config(
    config_dir: Path,
    algorithm: str,
) -> tuple[Path, dict[str, Any]]:
    """Return ``(agent_yaml_path, trainer_overrides)`` for one method or algorithm key.

    ``shac_eager`` reuses ``agents/shac.yaml`` with CUDA Graphs disabled so
    runtime comparisons share identical hyperparameters and schedules.
    """
    algo_key = algorithm.strip().lower()
    method = METHOD_REGISTRY.get(algo_key)
    agent_stem = method.resolved_agent_key if method is not None else algo_key
    overrides = dict(method.trainer_overrides) if method is not None else {}

    agent_path = config_dir / "agents" / f"{agent_stem}.yaml"
    if not agent_path.is_file():
        raise FileNotFoundError(
            f"Agent config not found for {algorithm!r}: expected {agent_path}."
        )
    return agent_path, overrides
