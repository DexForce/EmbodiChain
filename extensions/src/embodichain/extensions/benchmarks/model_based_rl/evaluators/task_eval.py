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

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import CriterionSpec, RobustnessRecord, TaskSpec

__all__ = [
    "EpisodeTraceCollector",
    "evaluate_policy_checkpoint",
    "rescore_episode_traces",
]

_NON_METRIC_INFO_KEYS = frozenset(
    {
        "metrics",
        "terminal_observation",
        "terminal_observation_mask",
        "terminal_outcomes",
        "deferred_reset_ids",
        "requires_reset_after_backward",
        "contact_impulse",
    }
)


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


def _extract_per_env_scalar_values(value: Any, num_envs: int) -> list[float] | None:
    """Convert a per-env scalar tensor/array to a float list of length ``num_envs``."""
    try:
        import torch

        is_tensor = isinstance(value, torch.Tensor)
    except Exception:
        is_tensor = False

    if is_tensor:
        if value.numel() == 0:
            return None
        if value.ndim == 0:
            if num_envs != 1:
                return None
            return [float(value.detach().item())]
        if value.shape[0] != num_envs:
            return None
        if value.ndim != 1 and value.shape[1:] != (1,):
            return None
        return [float(x) for x in value.detach().reshape(num_envs).cpu().tolist()]

    if isinstance(value, (bool, int, float)):
        return [float(value)] if num_envs == 1 else None
    if isinstance(value, (str, bytes, Mapping)):
        return None
    try:
        array = np.asarray(value)
    except Exception:
        return None
    if array.dtype == object or array.size == 0:
        return None
    if array.ndim == 0:
        return [float(array.item())] if num_envs == 1 else None
    if array.shape[0] != num_envs:
        return None
    if array.ndim != 1 and array.shape[1:] != (1,):
        return None
    return [float(x) for x in array.reshape(num_envs).tolist()]


def _extract_step_scalar_metrics(
    info: Mapping[str, Any],
    num_envs: int,
) -> dict[str, list[float]]:
    """Extract per-env scalar metrics from both top-level dynamics info and ``info['metrics']``."""
    extracted: dict[str, list[float]] = {}
    for key, value in info.items():
        if key in _NON_METRIC_INFO_KEYS:
            continue
        vals = _extract_per_env_scalar_values(value, num_envs)
        if vals is not None:
            extracted[str(key)] = vals
    nested = info.get("metrics")
    if isinstance(nested, Mapping):
        for key, value in nested.items():
            vals = _extract_per_env_scalar_values(value, num_envs)
            if vals is not None:
                extracted[str(key)] = vals
    return extracted


class EpisodeTraceCollector:
    """Collect per-step dynamics metrics, strict criteria, and rescoring traces.

    Hooks into :func:`embodichain.learning.rl.evaluation.evaluate_episodes` via
    ``on_step`` and ``on_scored_episode`` so top-level ``DifferentiableEnv``
    scalars (e.g. ``opening``, ``handle_grasp``, ``strict_success``, ``jam_rate``,
    ``success``) are captured at every step of each scored episode, including
    mid-episode peak constraints.
    """

    def __init__(
        self,
        *,
        task: TaskSpec,
        num_envs: int,
        num_episodes: int,
        episode_allocation: str = "balanced",
        save_traces: bool = False,
    ) -> None:
        self.task = task
        self.num_envs = int(num_envs)
        self.save_traces = bool(save_traces)
        self._step_buffers: list[list[dict[str, float]]] = [
            [] for _ in range(self.num_envs)
        ]
        self._scored_counts: list[int] = [0] * self.num_envs
        if episode_allocation == "balanced":
            base = int(num_episodes) // self.num_envs
            rem = int(num_episodes) % self.num_envs
            self._quotas: list[int] | None = [
                base + (1 if idx < rem else 0) for idx in range(self.num_envs)
            ]
        else:
            self._quotas = None
        self.scored_specialist: dict[str, list[float]] = {}
        self.strict_passed: int = 0
        self.strict_total: int = 0
        self.episode_traces: list[list[dict[str, float]]] = []

    def on_step(self, info: Mapping[str, Any]) -> None:
        """Record per-env scalar step metrics before episode termination handling."""
        if not isinstance(info, Mapping):
            return
        step_scalars = _extract_step_scalar_metrics(info, self.num_envs)
        if not step_scalars:
            return
        for env_id in range(self.num_envs):
            if (
                self._quotas is not None
                and self._scored_counts[env_id] >= self._quotas[env_id]
            ):
                continue
            self._step_buffers[env_id].append(
                {k: vals[env_id] for k, vals in step_scalars.items()}
            )

    def on_scored_episode(self, ep: Mapping[str, Any]) -> None:
        """Finalize one scored episode's trace, specialist metrics, and strict score."""
        env_id = int(ep["env_id"])
        length = int(ep.get("length", 0))
        self._scored_counts[env_id] += 1

        buf = self._step_buffers[env_id]
        if length > 0 and buf:
            trace = list(buf[-length:])
        else:
            trace = []
        buf.clear()

        terminal_metrics: dict[str, float] = {}
        raw_metrics = ep.get("metrics")
        if isinstance(raw_metrics, Mapping):
            for k, v in raw_metrics.items():
                terminal_metrics[str(k)] = float(v)
        if "success" in ep and ep["success"] is not None:
            terminal_metrics["success"] = float(ep["success"])

        if not trace:
            if terminal_metrics:
                trace = [terminal_metrics]
        elif terminal_metrics:
            merged_final = dict(trace[-1])
            for k, v in terminal_metrics.items():
                merged_final.setdefault(k, v)
            trace[-1] = merged_final

        final_step = trace[-1] if trace else {}
        for key in self.task.specialist_metrics:
            if key in final_step:
                self.scored_specialist.setdefault(key, []).append(
                    float(final_step[key])
                )

        if self.task.strict_criterion is not None:
            skey = self.task.strict_criterion.metric_key
            if any(skey in step for step in trace):
                self.strict_total += 1
                ok = _evaluate_episode_criterion(trace, self.task.strict_criterion)
                if ok and self.task.primary_criterion is not None:
                    ok = _evaluate_episode_criterion(trace, self.task.primary_criterion)
                if ok:
                    self.strict_passed += 1

        if self.save_traces:
            self.episode_traces.append(trace)

    def summarize_specialist(self) -> dict[str, float]:
        """Return per-metric averages across all scored episodes."""
        return {
            k: (sum(vals) / len(vals))
            for k, vals in self.scored_specialist.items()
            if vals
        }

    @property
    def strict_success_rate(self) -> float | None:
        """Return strict physical success rate or ``None`` if unavailable."""
        if self.strict_total == 0:
            return None
        return self.strict_passed / self.strict_total


def _tensor_to_plain(tensor: Any) -> Any:
    if tensor.ndim == 0:
        return float(tensor.item())
    return [float(x) for x in tensor.detach().cpu().tolist()]


def _broadcast_param_value(template: Any, value: Any) -> Any:
    import torch

    scalar_or_vec = torch.as_tensor(value, dtype=template.dtype, device=template.device)
    return scalar_or_vec.expand_as(template).clone()


@contextmanager
def _perturbed_mass_friction(
    env: Any,
    *,
    mass_scale: float,
    friction_scale: float,
) -> Iterator[bool]:
    """Temporarily scale body mass/inertia and geom friction on ``env``.

    Supports both tasks declaring explicit ``differentiation.params`` and all
    DexUni MuJoCo ``DifferentiableEnv`` tasks (via ``mjw_model`` arrays +
    ``service.sync_model_from_mjwarp()``), restoring exact nominal arrays on
    exit.
    """
    # Path 1: explicit differentiable physics params declaring mass/friction.
    if hasattr(env, "default_physics_params") and hasattr(env, "set_physics_params"):
        defaults = env.default_physics_params()
        if defaults and any(
            ("mass" in k.lower() or "friction" in k.lower()) for k in defaults
        ):
            patched: dict[str, Any] = {}
            for name, template in defaults.items():
                lower = name.lower()
                if "mass" in lower:
                    patched[name] = template * float(mass_scale)
                elif "friction" in lower:
                    patched[name] = template * float(friction_scale)
                else:
                    patched[name] = template.clone()
            env.set_physics_params(patched)
            try:
                yield True
            finally:
                env.set_physics_params(None)
            return

    # Path 2: DexUni pure_mujoco model arrays (covers all non-OOD dynamics tasks).
    service = getattr(getattr(env, "_executor", None), "service", None)
    if service is None and hasattr(env, "dynamics_view"):
        try:
            service = getattr(env.dynamics_view, "_service", None)
        except Exception:
            service = None
    inner = getattr(getattr(service, "adjoint", None), "_inner", None)
    mjw_model = getattr(inner, "mjw_model", None)
    if (
        service is not None
        and mjw_model is not None
        and hasattr(service, "sync_model_from_mjwarp")
        and hasattr(mjw_model, "body_mass")
        and hasattr(mjw_model, "geom_friction")
    ):
        import warp as wp

        mass_t = wp.to_torch(mjw_model.body_mass)
        orig_mass = mass_t.clone()
        inertia_arr = getattr(mjw_model, "body_inertia", None)
        inertia_t = wp.to_torch(inertia_arr) if inertia_arr is not None else None
        orig_inertia = inertia_t.clone() if inertia_t is not None else None
        fric_t = wp.to_torch(mjw_model.geom_friction)
        orig_fric = fric_t.clone()
        pair_fric_arr = getattr(mjw_model, "pair_friction", None)
        pair_fric_t = (
            wp.to_torch(pair_fric_arr)
            if pair_fric_arr is not None and int(getattr(pair_fric_arr, "size", 0)) > 0
            else None
        )
        orig_pair_fric = pair_fric_t.clone() if pair_fric_t is not None else None

        try:
            mass_t.mul_(float(mass_scale))
            if inertia_t is not None:
                inertia_t.mul_(float(mass_scale))
            fric_t.mul_(float(friction_scale))
            if pair_fric_t is not None:
                pair_fric_t.mul_(float(friction_scale))
            service.sync_model_from_mjwarp()
            yield True
        finally:
            mass_t.copy_(orig_mass)
            if inertia_t is not None and orig_inertia is not None:
                inertia_t.copy_(orig_inertia)
            fric_t.copy_(orig_fric)
            if pair_fric_t is not None and orig_pair_fric is not None:
                pair_fric_t.copy_(orig_pair_fric)
            service.sync_model_from_mjwarp()
        return

    yield False


def evaluate_policy_checkpoint(
    *,
    task: TaskSpec,
    task_config_dir: Path,
    agent_yaml: Path,
    checkpoint_path: Path,
    gym_config_override: Path | None = None,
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

    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )
    from embodichain.learning.rl.evaluation import evaluate_episodes
    from embodichain.learning.rl.normalization import RunningObservationNormalizer
    from embodichain.learning.rl.runtime import build_gym_policy_runtime
    from embodichain.utils.config_paths import resolve_config_path

    from ..tasks import register_tasks
    from .robustness import (
        build_mass_friction_perturbation_grid,
        build_physics_corner_grid,
        summarize_ood_regimes,
        summarize_robustness_regimes,
    )

    del task_config_dir  # Gym path is resolved from agent_yaml or gym_config_override.
    discover_task_packages()
    execute_init_hooks()
    register_tasks()

    agent_cfg = yaml.safe_load(agent_yaml.read_text(encoding="utf-8"))
    if gym_config_override is not None:
        gym_path = Path(gym_config_override).expanduser().resolve()
        agent_cfg = dict(agent_cfg)
        agent_cfg["trainer"] = dict(agent_cfg["trainer"])
        agent_cfg["trainer"]["gym_config"] = str(gym_path)
    else:
        gym_path = resolve_config_path(
            agent_cfg["trainer"]["gym_config"], base_dir=agent_yaml.parent
        ).resolve()
    raw_env = yaml.safe_load(gym_path.read_text(encoding="utf-8"))
    if raw_env.get("id") != task.env_id:
        raise ValueError(
            f"Expected {task.env_id} in {gym_path}, got {raw_env.get('id')!r}."
        )
    clip_actions = bool(agent_cfg["trainer"].get("clip_actions_to_space", False))
    eval_batch_envs = int(min(num_eval_envs, num_episodes))
    raw_env["num_envs"] = eval_batch_envs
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

    dev = torch.device(device)
    gpu_id = dev.index if dev.type == "cuda" and dev.index is not None else 0
    runtime = build_gym_policy_runtime(
        agent_cfg,
        device=dev,
        num_envs=eval_batch_envs,
        headless=True,
        renderer="no-render",
        gpu_id=gpu_id,
        seed=eval_seed,
        config_dir=agent_yaml.parent,
        resolved_gym=raw_env,
    )
    env = runtime.env
    policy = runtime.policy
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state_dict = payload.get("policy") or payload.get("policy_state_dict")
        if state_dict is None:
            raise KeyError(
                f"Checkpoint {checkpoint_path} has neither 'policy' nor 'policy_state_dict'."
            )
        policy.load_state_dict(state_dict)
        policy.to(dev)
        policy.eval()

        obs_transform = None
        saved_norm = payload.get("observation_normalizer")
        if isinstance(saved_norm, Mapping):
            mean = torch.as_tensor(saved_norm["mean"])
            normalizer = RunningObservationNormalizer(
                observation_dim=int(mean.numel()),
                device=dev,
            )
            normalizer.load_state_dict(saved_norm)
            obs_transform = normalizer.normalize

        collector = EpisodeTraceCollector(
            task=task,
            num_envs=int(env.num_envs),
            num_episodes=num_episodes,
            episode_allocation="balanced",
            save_traces=save_traces,
        )

        nominal_metrics = evaluate_episodes(
            policy=policy,
            env=env,
            num_episodes=num_episodes,
            device=dev,
            seed=eval_seed,
            on_step=collector.on_step,
            observation_transform=obs_transform,
            clip_actions_to_space=clip_actions,
            episode_allocation="balanced",
            on_scored_episode=collector.on_scored_episode,
        )

        out: dict[str, Any] = {
            "nominal": nominal_metrics,
            "specialist_metrics": collector.summarize_specialist(),
            "strict_success_rate": collector.strict_success_rate,
            "ood_regimes": None,
            "ood_summary": None,
            "robustness": None,
        }
        if save_traces:
            out["traces"] = collector.episode_traces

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
                        clip_actions_to_space=clip_actions,
                        episode_allocation="balanced",
                    )
                finally:
                    env.set_physics_params(None)
                ood_results.append({**entry, "metrics": metrics})
            out["ood_regimes"] = ood_results
            out["ood_summary"] = summarize_ood_regimes(ood_results)
            out["robustness"] = asdict(
                summarize_robustness_regimes(ood_results, mode="ood_corners")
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
                with _perturbed_mass_friction(
                    env,
                    mass_scale=entry["mass_scale"],
                    friction_scale=entry["friction_scale"],
                ) as applied:
                    if not applied:
                        supported = False
                        break
                    metrics = evaluate_episodes(
                        policy=policy,
                        env=env,
                        num_episodes=num_episodes,
                        device=dev,
                        seed=eval_seed,
                        observation_transform=obs_transform,
                        clip_actions_to_space=clip_actions,
                        episode_allocation="balanced",
                    )
                mf_results.append({**entry, "metrics": metrics})
            if supported and mf_results:
                out["robustness"] = asdict(
                    summarize_robustness_regimes(mf_results, mode="mass_friction_20pct")
                )
            else:
                out["robustness"] = asdict(
                    RobustnessRecord(
                        status="not_run",
                        mode="mass_friction_20pct",
                        notes="Environment does not expose mass/friction parameters.",
                    )
                )
        return out
    finally:
        runtime.close()
