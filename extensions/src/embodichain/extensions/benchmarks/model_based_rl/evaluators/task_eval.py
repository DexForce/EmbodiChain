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

"""Unified held-out episode evaluation and fixed-trajectory rescoring."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import math
from pathlib import Path
from typing import Any

from ..contracts import CriterionSpec, TaskSpec

__all__ = [
    "evaluate_policy_checkpoint",
    "rescore_episode_traces",
]


def _passes_comparison(value: float, threshold: float, comparator: str) -> bool:
    if not math.isfinite(value):
        return False
    if comparator == ">=":
        return value >= threshold
    if comparator == ">":
        return value > threshold
    if comparator == "<=":
        return value <= threshold
    if comparator == "<":
        return value < threshold
    raise ValueError(f"Unsupported comparator {comparator!r}.")


def _evaluate_episode_criterion(
    steps: Sequence[Mapping[str, float]],
    criterion: CriterionSpec,
) -> bool:
    """Evaluate one :class:`CriterionSpec` on a single episode's scalar trace."""
    if not steps:
        return False
    key = criterion.metric_key
    values = [float(step[key]) for step in steps if key in step]
    if not values:
        return False
    if criterion.kind == "final_step":
        return _passes_comparison(values[-1], criterion.threshold, criterion.comparator)
    if criterion.kind == "first_hit":
        return any(
            _passes_comparison(v, criterion.threshold, criterion.comparator)
            for v in values
        )
    if criterion.kind == "cumulative_count":
        hits = sum(
            1
            for v in values
            if _passes_comparison(v, criterion.threshold, criterion.comparator)
        )
        return hits >= max(1, criterion.hold_steps)
    if criterion.kind == "sustained_hold":
        window = values[-max(1, criterion.hold_steps) :]
        return len(window) >= max(1, criterion.hold_steps) and all(
            _passes_comparison(v, criterion.threshold, criterion.comparator)
            for v in window
        )
    if criterion.kind == "peak_constraint":
        return all(
            _passes_comparison(v, criterion.threshold, criterion.comparator)
            for v in values
        )
    raise ValueError(f"Unsupported criterion kind {criterion.kind!r}.")


def rescore_episode_traces(
    episodes: Sequence[Sequence[Mapping[str, float]]],
    criterion: CriterionSpec,
    *,
    require_primary: CriterionSpec | None = None,
) -> dict[str, Any]:
    """Rescore fixed episode traces under an alternate physical acceptance test.

    Supports RQ2 sensitivity analyses by evaluating primary and strict physical
    criteria on the exact same trajectories without retraining or re-simulating.
    """
    total = len(episodes)
    if total == 0:
        return {"num_episodes": 0, "passed": 0, "success_rate": None}
    passed = 0
    for trace in episodes:
        ok = _evaluate_episode_criterion(trace, criterion)
        if ok and require_primary is not None:
            ok = _evaluate_episode_criterion(trace, require_primary)
        if ok:
            passed += 1
    return {
        "criterion": criterion.name,
        "num_episodes": total,
        "passed": passed,
        "success_rate": passed / total,
    }


def _tensor_to_plain(tensor: Any) -> Any:
    if tensor.ndim == 0:
        return float(tensor.item())
    return [float(x) for x in tensor.detach().cpu().tolist()]


def _broadcast_param_value(template: Any, value: Any) -> Any:
    import torch

    scalar_or_vec = torch.as_tensor(value, dtype=template.dtype, device=template.device)
    return scalar_or_vec.expand_as(template).clone()


def _scale_env_mass_friction(
    env: Any,
    *,
    mass_scale: float,
    friction_scale: float,
) -> dict[str, Any] | None:
    """Apply zero-shot mass/friction multipliers when the env exposes physics params."""
    if not hasattr(env, "default_physics_params") or not hasattr(
        env, "set_physics_params"
    ):
        return None
    defaults = env.default_physics_params()
    if not defaults:
        return None
    patched: dict[str, Any] = {}
    for name, template in defaults.items():
        lower = name.lower()
        if "mass" in lower:
            patched[name] = template * float(mass_scale)
        elif "friction" in lower:
            patched[name] = template * float(friction_scale)
        else:
            patched[name] = template.clone()
    return patched


def evaluate_policy_checkpoint(
    *,
    task: TaskSpec,
    task_config_dir: Path,
    agent_yaml: Path,
    checkpoint_path: Path,
    device: str = "cuda:0",
    num_episodes: int = 256,
    num_eval_envs: int = 32,
    eval_seed: int = 777,
    eval_ood_corners: bool = False,
    eval_mass_friction: bool = False,
    save_traces: bool = False,
) -> dict[str, Any]:
    """Evaluate one trained checkpoint on held-out scenarios using ``evaluate_episodes``."""
    import torch
    import yaml

    from embodichain.lab.gym.utils.gym_utils import config_to_cfg, get_manager_modules
    from embodichain.lab.gym.utils.registration import (
        build_env,
        discover_task_packages,
        execute_init_hooks,
    )
    from embodichain.learning.rl.evaluation import evaluate_episodes
    from embodichain.learning.rl.policies import build_policy
    from embodichain.learning.rl.utils.normalization import RunningMeanStd
    from embodichain.utils.config_paths import resolve_config_path

    from ..tasks import register_tasks
    from .robustness import (
        build_mass_friction_perturbation_grid,
        build_physics_corner_grid,
        summarize_ood_regimes,
        summarize_robustness_regimes,
    )

    discover_task_packages()
    execute_init_hooks()
    register_tasks()

    agent_cfg = yaml.safe_load(agent_yaml.read_text(encoding="utf-8"))
    gym_path = resolve_config_path(
        agent_cfg["trainer"]["gym_config"], base_dir=agent_yaml.parent
    ).resolve()
    raw_env = yaml.safe_load(gym_path.read_text(encoding="utf-8"))
    raw_env["num_envs"] = int(min(num_eval_envs, num_episodes))
    raw_env["device"] = device
    raw_env["headless"] = True
    raw_env["renderer"] = "no-render"
    if (
        isinstance(raw_env.get("physics_config"), dict)
        and isinstance(raw_env["physics_config"].get("solver_cfg"), dict)
        and isinstance(raw_env["physics_config"]["solver_cfg"].get("adjoint"), dict)
    ):
        raw_env["physics_config"]["solver_cfg"]["adjoint"][
            "use_forward_cuda_graph"
        ] = False

    env_cfg = config_to_cfg(
        raw_env, manager_modules=get_manager_modules(), source_path=gym_path
    )
    env = build_env(task.env_id, base_env_cfg=env_cfg)
    try:
        dev = torch.device(device)
        policy = build_policy(
            copy.deepcopy(agent_cfg["policy"]),
            env.single_observation_space,
            env.single_action_space,
            dev,
        )
        payload = torch.load(checkpoint_path, map_location=dev, weights_only=False)
        state_dict = payload.get("policy_state_dict") or payload.get("policy")
        if state_dict is None:
            raise KeyError(
                f"Checkpoint {checkpoint_path} has neither 'policy_state_dict' nor 'policy'."
            )
        policy.load_state_dict(state_dict)
        policy.eval()

        obs_transform = None
        obs_rms_state = payload.get("obs_rms")
        if isinstance(obs_rms_state, dict):
            obs_shape = tuple(env.single_observation_space.shape)
            rms = RunningMeanStd(shape=obs_shape, device=dev)
            rms.load_state_dict(obs_rms_state)
            obs_transform = lambda obs: rms.normalize(obs)  # noqa: E731

        scored_specialist: dict[str, list[float]] = {}
        strict_values: list[float] = []
        episode_traces: list[list[dict[str, float]]] = []

        def _on_scored_episode(ep: dict[str, Any]) -> None:
            metrics = ep.get("metrics") or {}
            for key in task.specialist_metrics:
                if key in metrics:
                    scored_specialist.setdefault(key, []).append(float(metrics[key]))
            if task.strict_criterion is not None:
                skey = task.strict_criterion.metric_key
                if skey in metrics:
                    strict_values.append(float(metrics[skey]))
            if save_traces:
                episode_traces.append([{k: float(v) for k, v in metrics.items()}])

        def _eval_once() -> dict[str, float]:
            return evaluate_episodes(
                policy=policy,
                env=env,
                num_episodes=num_episodes,
                device=dev,
                seed=eval_seed,
                observation_transform=obs_transform,
                episode_allocation="balanced",
                on_scored_episode=_on_scored_episode,
            )

        nominal_metrics = _eval_once()
        specialist_summary = {
            k: (sum(vals) / len(vals)) for k, vals in scored_specialist.items() if vals
        }
        strict_rate: float | None = None
        if task.strict_criterion is not None and strict_values:
            strict_passed = sum(
                1
                for v in strict_values
                if _passes_comparison(
                    v,
                    task.strict_criterion.threshold,
                    task.strict_criterion.comparator,
                )
            )
            strict_rate = strict_passed / len(strict_values)

        out: dict[str, Any] = {
            "nominal": nominal_metrics,
            "specialist_metrics": specialist_summary,
            "strict_success_rate": strict_rate,
            "ood_regimes": None,
            "ood_summary": None,
            "robustness": None,
        }
        if save_traces:
            out["traces"] = episode_traces

        if (
            eval_ood_corners
            and task.supports_ood_corners
            and hasattr(env, "default_physics_params")
            and hasattr(env, "physics_param_bounds")
            and hasattr(env, "set_physics_params")
        ):
            defaults = env.default_physics_params()
            bounds_tensors = env.physics_param_bounds()
            nominal_plain = {k: _tensor_to_plain(v[0]) for k, v in defaults.items()}
            bounds_plain = {
                k: (_tensor_to_plain(lo), _tensor_to_plain(hi))
                for k, (lo, hi) in bounds_tensors.items()
            }
            grid = build_physics_corner_grid(nominal_plain, bounds_plain)
            ood_results: list[dict[str, Any]] = []
            for entry in grid:
                if not entry["is_corner"]:
                    ood_results.append({**entry, "metrics": nominal_metrics})
                    continue
                override = {
                    k: _broadcast_param_value(defaults[k], v)
                    for k, v in entry["params"].items()
                }
                env.set_physics_params(override)
                try:
                    metrics = evaluate_episodes(
                        policy=policy,
                        env=env,
                        num_episodes=num_episodes,
                        device=dev,
                        seed=eval_seed,
                        observation_transform=obs_transform,
                        episode_allocation="balanced",
                    )
                finally:
                    env.set_physics_params(None)
                ood_results.append({**entry, "metrics": metrics})
            out["ood_regimes"] = ood_results
            out["ood_summary"] = summarize_ood_regimes(ood_results)
            out["robustness"] = summarize_robustness_regimes(
                ood_results, mode="ood_corners"
            )
        elif eval_mass_friction:
            grid = build_mass_friction_perturbation_grid(
                task.robustness_perturbation_scale
            )
            mf_results: list[dict[str, Any]] = []
            supported = True
            for entry in grid:
                if not entry["is_perturbed"]:
                    mf_results.append({**entry, "metrics": nominal_metrics})
                    continue
                patched = _scale_env_mass_friction(
                    env,
                    mass_scale=entry["mass_scale"],
                    friction_scale=entry["friction_scale"],
                )
                if patched is None:
                    supported = False
                    break
                env.set_physics_params(patched)
                try:
                    metrics = evaluate_episodes(
                        policy=policy,
                        env=env,
                        num_episodes=num_episodes,
                        device=dev,
                        seed=eval_seed,
                        observation_transform=obs_transform,
                        episode_allocation="balanced",
                    )
                finally:
                    env.set_physics_params(None)
                mf_results.append({**entry, "metrics": metrics})
            if supported and mf_results:
                out["robustness"] = summarize_robustness_regimes(
                    mf_results, mode="mass_friction_20pct"
                )
        return out
    finally:
        env.close()
