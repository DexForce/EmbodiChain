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
from dataclasses import asdict
import math
from pathlib import Path
from typing import Any

from embodichain.lab.gym.utils.composition import resolve_gym_components
from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config
from .._deployment import TrackingOptions, deployment_options
from .components import ExecutionCfg, MethodCfg, SamplingCfg, TiltedReferenceCfg
from .evaluation.protocol import resolve_evaluation

__all__: list[str] = []


_ROOT = "embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking"


def preset_names() -> tuple[str, ...]:
    """Keep CLI selection and recipe validation on the same packaged method list."""
    return tuple(load_config(f"{_ROOT}/presets.yaml")["methods"])


# Optional launch fields have no value until supplied by a recipe or the CLI.
_OPTIONAL = {
    "clips",
    "motion_path",
    "quaternion_order",
    "action_adjoint_max_norm",
    "learning_mode",
    "wm_checkpoint",
    "first_eval",
    "eval_cap",
}


def _select_variant(base: dict, values: dict, path: str) -> None:
    """Change variant defaults before applying explicit siblings, regardless of key order."""
    if (
        path == "workflow.method.sampling"
        and values.get("kind", base["kind"]) != base["kind"]
    ):
        kind = values["kind"]
        if kind not in ("uniform", "tilted_reference"):
            raise ValueError(f"{path}.kind must be uniform or tilted_reference")
        base.clear()
        base.update(
            asdict(SamplingCfg() if kind == "uniform" else TiltedReferenceCfg())
        )
    elif (
        path == "workflow.method.world_model"
        and values.get("kind", base["kind"]) != base["kind"]
    ):
        base["hidden_norm"] = "layer" if values["kind"] == "structured" else None
    elif (
        path == "workflow.method.ema"
        and values.get("enabled", base["enabled"]) != base["enabled"]
    ):
        base["evaluation"] = "ema" if values["enabled"] else "live"


def _override(base: dict, values: dict, path: str = "") -> None:
    """Merge a partial block against the typed defaults, reporting the full YAML path."""
    if not isinstance(values, dict):
        raise ValueError(f"Expected a mapping for {path}")
    _select_variant(base, values, path)
    for key, value in values.items():
        field = f"{path}.{key}" if path else str(key)
        if key not in base:
            if path == "workflow" and key in _OPTIONAL:
                base[key] = value
                continue
            if path == "workflow.task_options":
                if key in TrackingOptions.__dataclass_fields__:
                    base[key] = asdict(TrackingOptions())[key]
            if key not in base:
                raise ValueError(f"Unknown motion recipe field {field}")
        default = base[key]
        if isinstance(default, dict):
            _override(default, value, field)
            continue
        if field in (
            "workflow.execution.compile_mode",
            "workflow.method.world_model.hidden_norm",
        ):
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{field} must be a string or null")
        elif isinstance(default, float):
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"{field} must be a finite number")
            value = float(value)
        elif isinstance(default, (tuple, list)):
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"{field} must be a sequence")
            value = list(value)
        elif default is not None and type(value) is not type(default):
            raise ValueError(f"{field} must be {type(default).__name__}")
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
        resolved = resolve_config_path(path, base_dir=directory).absolute()
        packaged = resolve_config_path(f"{_ROOT}/catalog.yaml").absolute().parent
        path = (
            f"{_ROOT}/{resolved.name}" if resolved.parent == packaged else str(resolved)
        )
    preset = data["workflow"].pop("preset", None)
    if preset is None and not {"policy", "algorithm"} <= data.keys():
        raise ValueError("Full recipes require policy and algorithm")
    presets = load_config(f"{_ROOT}/presets.yaml")
    defaults = presets["defaults"]
    defaults["workflow"].update(
        method=asdict(MethodCfg()), execution=asdict(ExecutionCfg())
    )
    if preset is not None:
        if not isinstance(preset, str) or preset not in presets["methods"]:
            raise ValueError("workflow.preset must name a known motion tracking preset")
        _override(defaults, presets["methods"][preset])
    _override(defaults, data)
    defaults["workflow"]["preset"] = preset
    defaults["trainer"]["gym_config"] = path
    return defaults


def deployment(recipe: dict) -> dict:
    """Resolve the deployment and record the effective batch before saving the recipe."""
    trainer = recipe["trainer"]
    path = resolve_config_path(trainer["gym_config"]).absolute()
    components = resolve_gym_components(load_config(path), base_dir=path.parent)
    gym = components.config
    gym["num_envs"] = trainer["num_envs"]
    options = deployment_options(gym)
    resolve_evaluation(gym["env"]["extensions"], components.env_owner_dir)
    flow = recipe["workflow"]
    for key, value in flow.get("task_options", {}).items():
        if key == "profile":
            raise ValueError("Select profile in the physical deployment")
        options.setdefault(key, value)
    for key in ("clips", "motion_path", "quaternion_order"):
        if flow.get(key) is not None:
            options[key] = flow[key]
    options.setdefault("gamma", recipe["algorithm"]["cfg"]["gamma"])
    return gym


def _validate_optimizer(block: dict, path: str, *, muon: bool = False) -> None:
    name = block["name"].lower()
    if name not in ("adam", "adamw") or (muon and name != "adam"):
        raise ValueError(
            f"{path}.name requires Adam with Muon, otherwise Adam or AdamW"
        )
    kwargs = block["kwargs"]
    betas = kwargs["betas"]
    if len(betas) != 2 or any(
        type(v) not in (float, int) or not 0 <= v < 1 for v in betas
    ):
        raise ValueError(f"{path}.kwargs.betas must contain two values in [0, 1)")
    if block["learning_rate"] <= 0 or kwargs["eps"] <= 0 or kwargs["weight_decay"] < 0:
        raise ValueError(
            f"{path} needs positive learning_rate and eps and nonnegative weight_decay"
        )


def _validate_components(config: dict) -> None:
    flow = config["workflow"]
    method = flow["method"]
    wm = method["world_model"]
    policy = config["policy"]["cfg"]
    algorithm = config["algorithm"]["cfg"]
    muon = method["muon"]
    _validate_optimizer(
        wm["optimizer"],
        "workflow.method.world_model.optimizer",
        muon=muon["world_model"],
    )
    _validate_optimizer(
        algorithm["optimizer"],
        "algorithm.cfg.optimizer",
        muon=muon["actor_encoder"] or muon["actor_decoder"],
    )
    _validate_optimizer(algorithm["critic_optimizer"], "algorithm.cfg.critic_optimizer")
    if wm["kind"] not in ("structured", "kinematic"):
        raise ValueError(
            "workflow.method.world_model.kind must be structured or kinematic"
        )
    norms = ("layer", "rms") if wm["kind"] == "structured" else (None,)
    if wm["hidden_norm"] not in norms:
        raise ValueError(
            f"workflow.method.world_model.hidden_norm must be one of {norms} for {wm['kind']}"
        )
    if wm["normalization_epsilon"] <= 0 or wm["norm_update_every"] < 1:
        raise ValueError(
            "workflow.method.world_model normalization_epsilon and norm_update_every must be positive"
        )
    for component, path, widths in (
        ("world_model", "workflow.method.world_model.hidden_dims", wm["hidden_dims"]),
        ("actor_encoder", "policy.cfg.encoder_hidden", policy["encoder_hidden"]),
        ("actor_decoder", "policy.cfg.decoder_hidden", policy["decoder_hidden"]),
        (None, "policy.cfg.critic_hidden", policy["critic_hidden"]),
    ):
        if not widths or any(type(n) is not int or n <= 0 for n in widths):
            raise ValueError(f"{path} requires positive integer widths")
        if muon.get(component) and len(widths) < 2:
            raise ValueError(
                f"workflow.method.muon.{component} requires an interior weight in {path}"
            )
    if policy["latent_dim"] < 1 or policy["normalization_epsilon"] <= 0:
        raise ValueError(
            "policy.cfg.latent_dim and normalization_epsilon must be positive"
        )
    if method["symmetry"]["tie_actor"] and any(
        width % 2
        for width in [
            policy["latent_dim"],
            *policy["encoder_hidden"],
            *policy["decoder_hidden"],
        ]
    ):
        raise ValueError(
            "workflow.method.symmetry.tie_actor requires even latent_dim and actor widths"
        )
    sampling = method["sampling"]
    if sampling["kind"] == "tilted_reference" and (
        not 0 < sampling["priority_fraction"] <= 1
        or sampling["lookahead"] < 0
        or not -1 <= sampling["tilt_threshold"] <= 1
    ):
        raise ValueError(
            "workflow.method.sampling requires priority_fraction in (0, 1], lookahead >= 0 and tilt_threshold in [-1, 1]"
        )
    if not 0 <= method["augmentation"]["mirror_fraction"] <= 1:
        raise ValueError(
            "workflow.method.augmentation.mirror_fraction must be in [0, 1]"
        )
    ema = method["ema"]
    if not 0 <= ema["decay"] < 1:
        raise ValueError("workflow.method.ema.decay must be in [0, 1)")
    if ema["evaluation"] not in ("live", "ema") or (
        ema["evaluation"] == "ema" and not ema["enabled"]
    ):
        raise ValueError(
            "workflow.method.ema.evaluation must be live or ema (requires enabled)"
        )
    lr = method["lr_schedule"]
    actor = lr["actor_multiplier"]
    if lr["counter"] not in ("collections", "policy_updates"):
        raise ValueError(
            "workflow.method.lr_schedule.counter must be collections or policy_updates"
        )
    if lr["decay_steps"] < 1 or not 0 < lr["final_fraction"] <= 1:
        raise ValueError(
            "workflow.method.lr_schedule requires positive decay_steps and final_fraction in (0, 1]"
        )
    if (
        actor["start"] < 0
        or actor["length"] <= 0
        or not 0 < actor["final_fraction"] <= 1
    ):
        raise ValueError(
            "workflow.method.lr_schedule.actor_multiplier requires start >= 0, length > 0 and final_fraction in (0, 1]"
        )
    if flow["execution"]["compile_mode"] not in (
        None,
        "default",
        "reduce-overhead",
        "max-autotune",
        "max-autotune-no-cudagraphs",
    ):
        raise ValueError(
            "workflow.execution.compile_mode must be a torch.compile mode or null"
        )


def validate_recipe(config: dict, gym: dict) -> None:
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
    from .._task import MotionTrackingCfg

    task = MotionTrackingCfg(**deployment_options(gym).get("task", {}))
    w = config["workflow"]
    _validate_components(config)
    clip = w.get("action_adjoint_max_norm", 0.0)
    if type(clip) not in (int, float) or not math.isfinite(clip) or clip < 0:
        raise ValueError("action_adjoint_max_norm must be finite and nonnegative")
    fixed = w.get("learning_mode") == "fixed_world_model"
    if (
        w["kind"] not in ("test", "convergence")
        or w.get("learning_mode", "online") not in ("online", "fixed_world_model")
        or not 0 < config["algorithm"]["cfg"]["gamma"] < 1
        or not 0 < w["updates_per_collect"] <= 1
        or not w["buffer_steps"]
        >= w["prefill_steps"]
        >= max(task.history_steps, w["wm_horizon"])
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
            w["log_every"],
        )
        < 1
    ):
        raise ValueError("Invalid training budget or replay window")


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
        "execution",
        "preset",
        "episode_context_in_info",
        "wm_checkpoint",
        "motion_path",
    ):
        result["workflow"].pop(key, None)
    method = result["workflow"]["method"]
    if not method["ema"]["enabled"]:
        method["ema"] = {"enabled": False}
    result["trainer"].pop("gym_config")
    result.pop("policy")
    return result
