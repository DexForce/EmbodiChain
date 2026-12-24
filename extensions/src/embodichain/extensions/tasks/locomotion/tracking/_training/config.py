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

"""Validate active motion workflows and resolve their training schedules."""

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
from typing import Any

from embodichain.lab.gym.utils.composition import resolve_gym_components
from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config
from .._deployment import deployment_options
from .evaluation.protocol import resolve_evaluation

__all__: list[str] = []


_ROOT = "embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking"


def preset_names() -> tuple[str, ...]:
    """Keep CLI selection and recipe validation on the same packaged method list."""
    return ("supermimic", *load_config(f"{_ROOT}/presets.yaml")["methods"])


_WORKFLOW_KEYS = frozenset(
    {
        "kind",
        "seed",
        "buffer_steps",
        "prefill_steps",
        "wm_batches",
        "wm_batch",
        "wm_horizon",
        "wm_hidden",
        "norm_update_every",
        "action_noise",
        "eval_every",
        "wm_cuda_graph",
        "policy_first",
        "zero_critic_output",
        "group_by_policy_update",
        "mimic_cuda_graph",
        "collections",
        "snapshot_every",
        "checkpoint_every",
        "learning_batch",
        "horizon",
        "lr_final_fraction",
        "lr_decay_steps",
        "deterministic_fraction",
        "updates_per_collect",
        "wm_learning_rate",
        "mimic",
        "warmup_updates",
        "log_every",
        "compile_mode",
        "episode_context_in_info",
        "task_options",
        "clips",
        "motion_path",
        "quaternion_order",
        "evaluate_final",
        "action_adjoint_max_norm",
        "tf32",
        "learning_mode",
        "wm_checkpoint",
        "first_eval",
        "eval_cap",
    }
)


def _override(
    base: dict,
    values: dict,
    *,
    strict: bool = True,
    allowed: frozenset[str] = frozenset(),
) -> None:
    """Merge a partial block without dropping siblings or accepting typos."""
    for key, value in values.items():
        if strict and key not in base and key not in allowed:
            raise ValueError(f"Unknown motion preset override {key!r}")
        if isinstance(base.get(key), dict):
            if not isinstance(value, dict):
                raise ValueError(f"Expected a mapping for {key}")
            _override(base[key], value, strict=strict)
        else:
            base[key] = value


def compose(recipe: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Resolve relative paths once and expand compact selectors to the common schema."""
    unknown = set(recipe) - {"trainer", "workflow", "policy", "algorithm"}
    if unknown:
        raise ValueError(f"Unknown top-level motion recipe fields: {sorted(unknown)}")
    data = deepcopy(recipe)
    trainer = data.get("trainer")
    if (
        not isinstance(trainer, dict)
        or not isinstance(data.get("workflow"), dict)
        or set(trainer) - {"num_envs", "gym_config"}
        or "gym_config" not in trainer
    ):
        raise ValueError(
            "Expected top-level workflow and trainer.gym_config with optional num_envs"
        )
    path = trainer.pop("gym_config")
    if not isinstance(path, str) or not path:
        raise ValueError(
            "Bind this agent to a deployment with train-rl --gym-config or train.py --env and --agent"
        )
    if not path.startswith("embodichain/"):
        resolved = resolve_config_path(path, base_dir=directory).resolve()
        packaged = resolve_config_path(f"{_ROOT}/catalog.yaml").resolve().parent
        path = (
            f"{_ROOT}/{resolved.name}" if resolved.parent == packaged else str(resolved)
        )
    preset = data["workflow"].pop("preset", None)
    if preset is None and not {"policy", "algorithm"} <= data.keys():
        raise ValueError("Full recipes require policy and algorithm")
    if preset is not None:
        presets = load_config(f"{_ROOT}/presets.yaml")
        options = deployment_options(load_config(path))
        if "mimic" in data["workflow"]:
            raise ValueError("Choose a single known motion tracking preset")
        if preset == "supermimic" and options["state_layout"] == "scene":
            defaults = presets[preset]
        elif preset in presets["methods"]:
            defaults = presets["defaults"]
            defaults["workflow"].update(presets["layouts"][options["state_layout"]])
            _override(defaults, presets["methods"][preset], strict=False)
            defaults["workflow"]["mimic"]["name"] = preset
        else:
            raise ValueError(
                "Choose a single known motion tracking preset for this deployment"
            )
        # Optional workflow fields need not have defaults. Nested blocks still
        # reject misspelled settings against the selected preset.
        _override(defaults["workflow"], data.pop("workflow"), allowed=_WORKFLOW_KEYS)
        _override(defaults, data)
        data = defaults
    data["trainer"]["gym_config"] = path
    return data


def deployment(recipe: dict) -> dict:
    """Resolve the deployment and record the effective batch before saving the recipe."""
    trainer = recipe["trainer"]
    path = resolve_config_path(trainer["gym_config"]).resolve()
    gym = resolve_gym_components(load_config(path), base_dir=path.parent).config
    gym["num_envs"] = trainer["num_envs"]
    options = deployment_options(gym)
    resolve_evaluation(gym["env"]["extensions"], trainer["gym_config"])
    flow = recipe["workflow"]
    for key, value in flow.get("task_options", {}).items():
        if key in ("profile", "state_layout"):
            raise ValueError(
                "Select profile and state_layout in the physical deployment"
            )
        options.setdefault(key, value)
    for key in ("clips", "motion_path", "quaternion_order"):
        if flow.get(key) is not None:
            options[key] = flow[key]
    if options["state_layout"] == "packed":
        # Preserve the packed rollout budget even when a YAML override shrinks the scene.
        options["gamma"] = recipe["algorithm"]["cfg"]["gamma"]
        flow["learning_batch"] = min(flow["learning_batch"], gym["num_envs"])
        if options.get("quaternion_order") == "xyzw":
            del options["quaternion_order"]
    return gym


def policy_boundary(collections: int, rate: float) -> int:
    """Convert physical steps to an exact committed update count."""
    bound = collections * rate
    if (
        collections < 1
        or not math.isfinite(bound)
        or abs(bound - round(bound)) > 1e-9
        or bound < 1
    ):
        raise ValueError("Use a positive collection count ending on a policy update")
    return round(bound)


def _validate_switches(workflow: dict[str, Any]) -> None:
    """Reject ambiguous learning switches before creating the physical scene."""
    for key in (
        "policy_first",
        "zero_critic_output",
        "group_by_policy_update",
        "wm_cuda_graph",
        "mimic_cuda_graph",
    ):
        if not isinstance(workflow.get(key, False), bool):
            raise ValueError(f"{key} must be a boolean")


def validate_mimic(
    workflow: dict[str, Any], algorithm: dict[str, Any], layout: str
) -> None:
    """Check both tracking presets before building a simulator."""
    mimic = workflow.get("mimic")
    if mimic is not None:
        methods = load_config(f"{_ROOT}/presets.yaml")["methods"]
        name = mimic.get("name") if isinstance(mimic, dict) else None
        if not isinstance(name, str) or name not in methods:
            raise ValueError(f"Invalid {layout} tracking preset")
        spec = methods[name]["workflow"]["mimic"]
        if (
            set(mimic) - {"name"} != set(spec)
            or mimic.get("hidden_norm") != spec["hidden_norm"]
            or mimic.get("tie_actor") is not spec["tie_actor"]
            or not 0 <= mimic.get("ema", -1) < 1
            or not 0 <= mimic.get("mirror_fraction", -1) <= 1
            or not 0 <= mimic.get("hard_fraction", 0.0) <= 1
            or not 0 < mimic.get("actor_final_fraction", -1) <= 1
            or mimic.get("actor_decay_start", -1) < 0
            or mimic.get("actor_decay_length", 0) <= 0
        ):
            raise ValueError(f"Invalid {layout} tracking preset")
        optimizer = algorithm["cfg"].get("optimizer", {})
        if str(optimizer.get("name", "adam")).lower() != "adam" or set(
            optimizer.get("kwargs", {})
        ) - {"betas", "eps", "weight_decay", "fused"}:
            raise ValueError(
                "Tracking actor requires Adam with betas, eps, weight_decay or fused"
            )
        if algorithm["cfg"].get("lr_scheduler") is not None:
            raise ValueError(
                "The tracking workflow schedules hidden Muon and Adam together"
            )


def validate_recipe(config: dict, layout: str) -> None:
    """Validate all learning settings before allocating simulation or replay state."""
    for path, expected in (
        ("policy", "motion_tracking"),
        ("algorithm", "apg_actor_critic"),
    ):
        name = config[path].get("name")
        if not isinstance(name, str) or name.lower() != expected:
            raise ValueError(
                f"Motion training requires {path}.name={expected!r}, got {name!r}"
            )
    w = config["workflow"]
    unknown = set(w) - _WORKFLOW_KEYS
    if unknown:
        raise ValueError(f"Unknown workflow options: {sorted(unknown)}")
    _validate_switches(w)
    if w.get("mimic_cuda_graph") and not w.get("mimic"):
        raise ValueError("mimic_cuda_graph requires a tracking preset")
    validate_mimic(w, config["algorithm"], layout)
    clip = w.get("action_adjoint_max_norm", 0.0)
    if type(clip) not in (int, float) or not math.isfinite(clip) or clip < 0:
        raise ValueError("action_adjoint_max_norm must be finite and nonnegative")
    fixed = w.get("learning_mode") == "fixed_world_model"
    if (
        w["kind"] not in ("test", "convergence")
        or w.get("learning_mode", "online") not in ("online", "fixed_world_model")
        or not 0 < config["algorithm"]["cfg"]["gamma"] < 1
        or not 0 < w["updates_per_collect"] <= 1
        or not w["buffer_steps"] >= w["prefill_steps"] >= max(10, w["wm_horizon"])
        or (fixed and (w["wm_batches"] or w["warmup_updates"]))
        or (not fixed and w["wm_batches"] < 1)
        or min(
            w["snapshot_every"],
            w["checkpoint_every"],
            w["warmup_updates"],
            w["eval_every"],
        )
        < 0
        or min(
            config["trainer"]["num_envs"],
            w["collections"],
            w["learning_batch"],
            w["horizon"],
            w["wm_horizon"],
            w["wm_batch"],
            w["norm_update_every"],
            w["lr_decay_steps"],
            w["log_every"],
        )
        < 1
    ):
        raise ValueError("Invalid training budget or replay window")
    if layout == "packed":
        if (
            w.get("wm_checkpoint")
            or fixed
            or w.get("quaternion_order") not in (None, "xyzw")
        ):
            raise ValueError(
                "Packed training requires online learning and XYZW motions"
            )
    if w.get("group_by_policy_update"):
        for key in (
            "collections",
            "snapshot_every",
            "checkpoint_every",
            "eval_every",
            "first_eval",
        ):
            if w.get(key):
                policy_boundary(w[key], w["updates_per_collect"])


def recipe_identity(config: dict[str, Any]) -> dict[str, Any]:
    """Exclude paths, reporting and runtime switches from the learning identity."""
    result = deepcopy(config)
    for key in (
        "collections",
        "snapshot_every",
        "checkpoint_every",
        "eval_every",
        "first_eval",
        "evaluate_final",
        "log_every",
        "compile_mode",
        "wm_cuda_graph",
        "mimic_cuda_graph",
        "episode_context_in_info",
        "wm_checkpoint",
        "motion_path",
    ):
        result["workflow"].pop(key, None)
    result["trainer"].pop("gym_config")
    result.pop("policy")
    return result
