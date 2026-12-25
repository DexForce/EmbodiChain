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
"""YAML configuration loaders and CLI default resolution for the locomotion benchmark.

Pure-CPU module with zero simulator imports so benchmark suites, algorithm
hyperparameters, and declarative task specifications can be inspected and
validated without a GPU or DexSim runtime.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DIFF_LOCO_ROOT = Path(__file__).resolve().parent
CONFIGS_ROOT = DIFF_LOCO_ROOT / "configs"

# Exact argparse destination names accepted by runners/train.py.
VALID_TRAIN_ARG_KEYS: frozenset[str] = frozenset(
    {
        "task",
        "method",
        "seed",
        "device",
        "num_envs",
        "total_steps",
        "eval_interval",
        "eval_scenes",
        "eval_batch_size",
        "eval_seed",
        "max_episode_steps",
        "reward_mode",
        "run_name",
        "deterministic",
        "enable_physics_dr",
        "enable_multiccd",
        "no_early_stop",
        "early_stop_success_th",
        "early_stop_converged_extra",
        "early_stop_nonconv_min_steps",
        "early_stop_nonconv_window",
        "precision",
        "horizon",
        "apg_mode",
        "apg_update_horizon",
        "gamma",
        "gae_lambda",
        "actor_lr",
        "critic_lr",
        "cosine_lr",
        "shac_critic_epochs",
        "shac_critic_minibatches",
        "shac_ent_coef",
        "shac_init_std",
        "apg_init_std",
        "action_adjoint_max_norm",
        "nabla_kappa",
        "nabla_step_rms",
        "nabla_step_rms_final",
        "nabla_anneal_start_frac",
        "nabla_steps",
        "nabla_minibatch_size",
        "nabla_action_bound",
        "ahac_contact_threshold",
        "ppo_horizon",
        "ppo_epochs",
        "ppo_minibatches",
        "ppo_lr",
        "ppo_ent_coef",
        "ppo_desired_kl",
        "sm_buffer_steps",
        "sm_collect_steps",
        "sm_warmup_steps",
        "sm_wm_warmup_frac",
        "sm_wm_window",
        "sm_wm_batch",
        "sm_wm_updates",
        "sm_wm_lr",
        "sm_error_floor",
        "sm_actor_lr",
        "sm_critic_lr",
        "sm_action_bound",
        "sm_no_fit_real_values",
        "sm_imagine_batch",
        "sm_policy_updates",
        "vel_shaping_weight",
        "no_dr",
        "no_physics_dr",
        "out_dir",
    }
)


def _resolve_config_path(subdir: str, name_or_path: str | Path) -> Path:
    """Resolve a bare config name (without ``.yaml``) or explicit file path."""
    candidate = Path(name_or_path)
    if candidate.exists():
        return candidate
    if not candidate.suffix:
        by_name = CONFIGS_ROOT / subdir / f"{candidate.name}.yaml"
        if by_name.exists():
            return by_name
    by_rel = CONFIGS_ROOT / subdir / candidate.name
    if by_rel.exists():
        return by_rel
    raise FileNotFoundError(
        f"Config {name_or_path!r} not found under {CONFIGS_ROOT / subdir}"
    )


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from disk.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed dictionary contents.
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping in {path}, got {type(data).__name__}")
    return data


def list_algorithm_configs() -> list[str]:
    """List available algorithm YAML config names."""
    return sorted(p.stem for p in (CONFIGS_ROOT / "algorithms").glob("*.yaml"))


def list_suite_configs() -> list[str]:
    """List available benchmark suite YAML config names."""
    return sorted(p.stem for p in (CONFIGS_ROOT / "suites").glob("*.yaml"))


def load_algorithm_config(name_or_path: str | Path) -> dict[str, Any]:
    """Load an algorithm configuration YAML by name or path.

    Args:
        name_or_path: Algorithm name (e.g. ``"cg_nablapo"``) or path to a YAML file.

    Returns:
        Parsed algorithm config mapping.
    """
    return load_yaml(_resolve_config_path("algorithms", name_or_path))


def load_suite_config(name_or_path: str | Path) -> dict[str, Any]:
    """Load a benchmark suite configuration YAML by name or path.

    Args:
        name_or_path: Suite name (e.g. ``"spec_v1_1"``) or path to a YAML file.

    Returns:
        Parsed suite config mapping.
    """
    return load_yaml(_resolve_config_path("suites", name_or_path))


def load_task_configs(name_or_path: str | Path) -> dict[str, Any]:
    """Load a declarative task-batch YAML specification by name or path.

    Args:
        name_or_path: Batch name (e.g. ``"batch1_implicit_pd"``) or YAML path.

    Returns:
        Parsed task-batch mapping.
    """
    return load_yaml(_resolve_config_path("tasks", name_or_path))


def _validate_train_keys(mapping: dict[str, Any], source: str) -> None:
    unknown = sorted(set(mapping) - VALID_TRAIN_ARG_KEYS)
    if unknown:
        raise KeyError(
            f"Unknown train argument key(s) in {source}: {unknown}. "
            "Every key must match an argparse destination in runners/train.py."
        )


def resolve_train_defaults(
    *,
    algo_config: str | Path | None = None,
    suite_config: str | Path | None = None,
    method: str | None = None,
) -> dict[str, Any]:
    """Resolve merged ``runners/train.py`` defaults from algorithm and suite YAMLs.

    Precedence (lowest to highest):
      1. ``runners/train.py`` argparse built-in defaults
      2. Algorithm YAML ``train_args`` (from ``algo_config``, or auto-resolved from ``method``)
      3. Suite YAML ``protocol`` (for DexSim train keys) + ``method_overrides[method]``
      4. Explicit CLI flags passed to ``runners/train.py``

    Args:
        algo_config: Optional algorithm config name or YAML path.
        suite_config: Optional suite config name or YAML path.
        method: Optional CLI ``--method`` override used to look up algorithm/suite overrides.

    Returns:
        Flat dictionary mapping ``runners/train.py`` argparse destinations to values.
    """
    merged: dict[str, Any] = {}
    resolved_method = method

    if algo_config is not None:
        algo_cfg = load_algorithm_config(algo_config)
        if algo_cfg.get("runner", "dexsim") != "dexsim":
            raise ValueError(
                f"Algorithm config {algo_config!r} targets runner "
                f"{algo_cfg.get('runner')!r}, not 'dexsim' (runners/train.py)."
            )
        if resolved_method is None and algo_cfg.get("method"):
            resolved_method = str(algo_cfg["method"])
            merged["method"] = resolved_method
        train_args = algo_cfg.get("train_args") or {}
        _validate_train_keys(train_args, f"algo_config={algo_config}")
        merged.update(train_args)
    elif suite_config is not None and resolved_method is not None:
        auto_path = CONFIGS_ROOT / "algorithms" / f"{resolved_method}.yaml"
        if auto_path.exists():
            algo_cfg = load_yaml(auto_path)
            if algo_cfg.get("runner", "dexsim") == "dexsim":
                train_args = algo_cfg.get("train_args") or {}
                _validate_train_keys(train_args, str(auto_path))
                merged.update(train_args)

    if suite_config is not None:
        suite_cfg = load_suite_config(suite_config)
        protocol = suite_cfg.get("protocol") or {}
        proto_train = {k: v for k, v in protocol.items() if k in VALID_TRAIN_ARG_KEYS}
        merged.update(proto_train)
        overrides_all = suite_cfg.get("method_overrides") or {}
        if resolved_method is not None and resolved_method in overrides_all:
            m_ov = overrides_all[resolved_method] or {}
            _validate_train_keys(
                m_ov, f"suite_config={suite_config}[{resolved_method}]"
            )
            merged.update(m_ov)

    if resolved_method is not None:
        merged["method"] = resolved_method

    return merged


__all__ = [
    "CONFIGS_ROOT",
    "DIFF_LOCO_ROOT",
    "VALID_TRAIN_ARG_KEYS",
    "list_algorithm_configs",
    "list_suite_configs",
    "load_algorithm_config",
    "load_suite_config",
    "load_task_configs",
    "load_yaml",
    "resolve_train_defaults",
]
