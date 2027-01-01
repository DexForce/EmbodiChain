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

import json
import math
from dataclasses import asdict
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
        "variant",
        "split_gradient",
        "trace_substeps",
        "max_updates",
        "seed",
        "model_seed",
        "rollout_seed",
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
        "output_gain",
        "target_critic_alpha",
        "critic_clip_coef",
        "schedule_critic_lr",
        "fo_desired_kl",
        "fo_kl_hard_limit",
        "graph_chunk_steps",
        "action_adjoint_clip_quantile",
        "advance_rng",
        "optimizer",
        "critic_optimizer",
        "muon_lr_mult",
        "input_whitening_interval",
        "distributional_critic",
        "critic_num_ensembles",
        "critic_num_bins",
        "critic_v_min",
        "critic_v_max",
        "critic_symlog",
        "critic_replay_windows",
        "policy_ema",
        "policy_ema_tau_start",
        "policy_ema_tau_mid",
        "policy_ema_tau_end",
        "horizon_stage2",
        "horizon_switch_update",
        "policy_amp_dtype",
        "policy_only_barrier",
        "failure_branch_prob",
        "z2_symmetry",
        "shac_bng_limit",
        "shac_bng_relative_clip",
        "shac_bng_damping",
        "shac_bng_iterations",
        "shac_bng_warmup",
        "hybrid_fo_coef",
        "hybrid_ppo_coef",
        "hybrid_ppo_clip_coef",
        "hybrid_ppo_epochs",
        "hybrid_ppo_minibatches",
        "hybrid_ppo_lr",
        "hybrid_ppo_ent_coef",
        "hybrid_ppo_desired_kl",
        "hybrid_ppo_before_fo",
        "hybrid_fo_stop_update",
        "hybrid_init_std",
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
    if candidate.is_file():
        return candidate
    if candidate.name == str(name_or_path):
        filename = candidate if candidate.suffix else candidate.with_suffix(".yaml")
        built_in = CONFIGS_ROOT / subdir / filename
        if built_in.is_file():
            return built_in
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


def _task_record(task_id: str) -> dict[str, Any]:
    from .envs.robots import get_task_spec

    record = asdict(get_task_spec(task_id))
    # Retain the original YAML representation of the Spot linkage table.
    for group in (record["actuator_cfg"] or {}).get("groups", ()):
        if (table := group.get("joint_parameter_lookup")) and task_id == "spot_flat":
            group["joint_parameter_lookup"] = {
                "table_ref": "envs.robots._SPOT_KNEE_LOOKUP",
                "num_points": len(table),
                "first_point": table[0],
                "last_point": table[-1],
            }
    # Map tuple-valued fields to the same lists as a complete YAML file.
    return json.loads(json.dumps(record, allow_nan=False))


def load_task_configs(name_or_path: str | Path) -> dict[str, Any]:
    """Expand a batch of registry names or read a full task mapping.

    Args:
        name_or_path: Batch name (e.g. ``"batch1_implicit_pd"``) or YAML path.

    Returns:
        A fresh mapping containing one expanded record per selected task.
    """
    batch = load_yaml(_resolve_config_path("tasks", name_or_path))
    tasks = batch.get("tasks")
    if isinstance(tasks, dict):
        return batch
    if (
        not isinstance(tasks, list)
        or not tasks
        or not all(isinstance(k, str) for k in tasks)
    ):
        raise ValueError("Expected a list of task IDs or a complete task mapping.")
    if len(set(tasks)) != len(tasks):
        raise ValueError("Task selection contains duplicate IDs.")
    batch["tasks"] = {key: _task_record(key) for key in tasks}
    return batch


def _validate_train_keys(mapping: dict[str, Any], source: str) -> None:
    unknown = sorted(set(mapping) - VALID_TRAIN_ARG_KEYS)
    if unknown:
        raise KeyError(
            f"Unknown train argument key(s) in {source}: {unknown}. "
            "Every key must match an argparse destination in runners/train.py."
        )


def uses_local_update(controls: dict[str, Any]) -> bool:
    """Identify a benchmark policy update independently of SDK critic settings.

    Args:
        controls: Resolved settings for a training run.

    Returns:
        True when the benchmark supplies the update or its instrumentation.
    """
    return bool(controls) and ("sdk_shac" not in controls or "shac" in controls)


def uses_window_trace(controls: dict[str, Any]) -> bool:
    """Identify benchmark strategies that record diagnostic windows.

    Args:
        controls: Resolved settings for a training run.

    Returns:
        True for instrumented local updates. SDK runs use the native runner.
    """
    return uses_local_update(controls) and not controls.get("measure_fit")


def require_sdk_support(controls: dict[str, Any]) -> None:
    """Check optional learner features before starting any requested runs.

    Args:
        controls: Resolved settings for a training run.
    """
    if "target_critic_alpha" not in controls.get("sdk_shac", {}):
        return
    from dataclasses import fields

    from embodichain.learning.rl.algo import APGActorCriticCfg

    if "target_critic_alpha" not in {f.name for f in fields(APGActorCriticCfg)}:
        raise RuntimeError(
            "This study needs CG-SHAC target critic support. See the SDK comparison "
            "in configs/experiments/README.md for the tested EmbodiChain revision."
        )


def load_variant(name: str | None) -> dict[str, Any]:
    """Resolve a benchmark experiment without loading the simulator.

    Args:
        name: Report arm identifier. None selects unmodified method defaults.

    Returns:
        Controls for a single variant, independent of the other arms.
    """
    if not name:
        return {}
    variants = load_yaml(CONFIGS_ROOT / "experiments" / "variants.yaml")
    if name not in variants:
        raise ValueError(
            f"Unknown experiment {name!r}. Choose from {sorted(variants)}."
        )
    row = variants[name]
    extra = set(row) - {
        "method",
        "warmup",
        "advance_rng",
        "measure_fit",
        "clip_during_bptt",
        "shac",
        "sdk_shac",
        "train_args",
    }
    if extra or row["method"] not in (
        "cg_shac",
        "shac_bng",
        "hybrid_apg",
        "cg_nablapo",
    ):
        raise ValueError(f"Invalid variant {name!r} ({extra}).")
    if "sdk_shac" in row:
        native = row["sdk_shac"]
        allowed = {"method", "sdk_shac"}
        if "shac" in row:
            allowed.update(("shac", "warmup", "advance_rng"))
        if (
            row["method"] != "cg_shac"
            or set(row) - allowed
            or not isinstance(native, dict)
            or set(native) - {"output_gain", "target_critic_alpha"}
            or not all(
                type(v) in (float, int) and math.isfinite(v) for v in native.values()
            )
            or native.get("output_gain", 1) <= 0
            or not 0 <= native.get("target_critic_alpha", 0) < 1
        ):
            raise ValueError(f"Invalid native SHAC settings for {name!r}.")
    if row.get("shac") and row["method"] != "cg_shac":
        raise ValueError("SHAC controls require cg_shac.")
    if row.get("clip_during_bptt") and row["method"] != "cg_nablapo":
        raise ValueError("The step limit control belongs to target fitting.")
    if row.get("measure_fit") and row["method"] != "cg_nablapo":
        raise ValueError("Actor fit measurements require cg_nablapo.")
    args = row.get("train_args", {})
    _validate_train_keys(args, name)
    if set(args) & {
        "variant",
        "task",
        "method",
        "out_dir",
        "run_name",
        "seed",
        "max_updates",
    }:
        raise ValueError(f"{name!r} cannot override run identity.")
    return row


def resolve_train_defaults(
    *,
    algo_config: str | Path | None = None,
    suite_config: str | Path | None = None,
    method: str | None = None,
    case: str | None = None,
) -> dict[str, Any]:
    """Resolve merged ``runners/options.py`` defaults from algorithm and suite YAMLs.

    Precedence (lowest to highest):
      1. ``runners/train.py`` argparse built-in defaults
      2. Algorithm YAML ``train_args`` (from ``algo_config``, or auto-resolved from ``method``)
      3. Suite YAML ``protocol`` (for DexSim train keys) + ``method_overrides[method]``
      4. Ablation case or experiment variant settings
      5. Explicit CLI flags passed to ``runners/train.py``

    Args:
        algo_config: Optional algorithm config name or YAML path.
        suite_config: Optional suite config name or YAML path.
        method: Optional CLI ``--method`` used to look up algorithm/suite overrides.
        case: Required selection for a suite with multiple ablation cases.

    Returns:
        Flat dictionary mapping ``runners/train.py`` argparse destinations to values.
    """
    merged: dict[str, Any] = {}
    resolved_method = method
    algo_name: str | None = None

    suite_cfg = load_suite_config(suite_config) if suite_config is not None else {}
    cases = {entry["id"]: entry for entry in suite_cfg.get("cases", [])}
    selection = {}
    if cases or case is not None:
        if case not in cases:
            raise ValueError(f"Choose --case from {list(cases)} for {suite_config}.")
        selection = cases[case]
        if method and selection["method"] != method:
            raise ValueError(f"Method {method!r} conflicts with case {case!r}.")
        resolved_method = selection["method"]

    if algo_config is not None:
        algo_cfg = load_algorithm_config(algo_config)
        algo_name = str(algo_cfg.get("name") or Path(algo_config).stem)
        if algo_cfg.get("runner", "dexsim") != "dexsim":
            raise ValueError(
                f"Algorithm config {algo_config!r} targets runner "
                f"{algo_cfg.get('runner')!r}, not 'dexsim' (runners/train.py)."
            )
        if algo_cfg.get("method"):
            if resolved_method is not None and resolved_method != algo_cfg["method"]:
                raise ValueError(
                    f"Method {resolved_method!r} conflicts with {algo_config!r}."
                )
            resolved_method = str(algo_cfg["method"])
        train_args = algo_cfg.get("train_args") or {}
        _validate_train_keys(train_args, f"algo_config={algo_config}")
        if train_args.get("method", resolved_method) != resolved_method:
            raise ValueError("Conflicting method in algorithm train_args.")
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
        protocol = suite_cfg.get("protocol") or {}
        proto_train = {k: v for k, v in protocol.items() if k in VALID_TRAIN_ARG_KEYS}
        merged.update(proto_train)
        overrides_all = suite_cfg.get("method_overrides") or {}
        override_key = (
            algo_name
            if (algo_name is not None and algo_name in overrides_all)
            else resolved_method
        )
        if override_key is not None and override_key in overrides_all:
            m_ov = overrides_all[override_key] or {}
            _validate_train_keys(m_ov, f"suite_config={suite_config}[{override_key}]")
            merged.update(m_ov)

    if selection:
        overrides = selection["overrides"]
        _validate_train_keys(overrides, f"case={case}")
        merged.update(overrides)
        merged.update(
            task=selection["task"],
            seed=selection["seed"],
            run_name=f"{case}_seed{selection['seed']}",
        )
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
    "load_variant",
    "load_yaml",
    "require_sdk_support",
    "resolve_train_defaults",
    "uses_local_update",
    "uses_window_trace",
]
