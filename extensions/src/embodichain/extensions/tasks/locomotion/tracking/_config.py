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
from typing import Any, NamedTuple

from embodichain.data_pipeline.datasets.motion import MotionCorpus

from embodichain.lab.gym.utils.composition import resolve_gym_components
from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config
from ._deployment import TrackingOptions, deployment_options
from ._components import (
    ExecutionCfg,
    MethodCfg,
    sampling_defaults,
    validate_adjoint_clipping,
    window_counts,
)
from .evaluation.protocol import resolve_evaluation

__all__: list[str] = []


_ROOT = "embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking"


def preset_names() -> tuple[str, ...]:
    """Keep CLI selection and recipe validation on the same packaged method list."""
    return tuple(load_config(f"{_ROOT}/presets.yaml")["methods"])


# Optional launch fields have no value until supplied by a recipe or the CLI.
_OPTIONAL = {
    "clips": [],
    "motion_path": "",
    "corpus": "",
    "quaternion_order": "",
    "action_adjoint_max_norm": 0.0,
    "learning_mode": "online",
    "wm_checkpoint": "",
    "first_eval": 0,
    "horizon_switch": 0,
    "late_horizon": 0,
    "late_batch": 0,
    "wm_only_cycles": 0,
    "wm_switch_cycle": 0,
    "wm_switch_seconds": 0.0,
    "wm_staged_batches": 0,
    "lagged_actor": False,
    "wm_batches_after_switch": 0,
    "eval_cap": 0,
}


def _merge_defaults(target: dict, defaults: dict) -> None:
    """Fill missing leaves without replacing explicit deployment values."""
    for key, value in defaults.items():
        if key not in target:
            target[key] = deepcopy(value)
        elif isinstance(target[key], dict) and isinstance(value, dict):
            _merge_defaults(target[key], value)


def _select_variant(base: dict, values: dict, path: str) -> None:
    """Change variant defaults before applying explicit siblings, regardless of key order."""
    if (
        path == "workflow.method.sampling"
        and values.get("kind", base["kind"]) != base["kind"]
    ):
        kind = values["kind"]
        base.clear()
        base.update(asdict(sampling_defaults(kind)))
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


def _override(
    base: dict, values: dict, path: str = "", *, schema: dict | None = None
) -> None:
    """Merge a partial block against the typed defaults, reporting the full YAML path."""
    if not isinstance(values, dict):
        raise ValueError(f"Expected a mapping for {path}")
    _select_variant(base, values, path)
    if path == "workflow.task_options":
        # Keep these defaults sparse. Deployment files independently own their leaves.
        schema = asdict(TrackingOptions())
        for name in (
            "motion_path",
            "quaternion_order",
            "clips",
            "compile_mode",
            "gamma",
        ):
            del schema[name]
    fields = base if schema is None else schema
    for key, value in values.items():
        field = f"{path}.{key}" if path else str(key)
        if key in fields:
            default = fields[key]
        elif path == "workflow" and key in _OPTIONAL:
            default = _OPTIONAL[key]
        elif field == "algorithm.cfg.reward_gamma":
            default = 1.0
        elif field == "algorithm.cfg.normalize_return":
            default = True
        else:
            raise ValueError(f"Unknown motion recipe field {field}")
        if isinstance(default, dict):
            _override(
                base.setdefault(key, {}),
                value,
                field,
                schema=default if schema is not None else None,
            )
            continue
        if field in (
            "workflow.execution.compile_mode",
            "workflow.method.world_model.hidden_norm",
        ):
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{field} must be a string or null")
        elif field == "workflow.method.world_model.semi_implicit" and value is None:
            base[key] = None
            continue
        elif (
            isinstance(default, float)
            or field == "workflow.method.world_model.semi_implicit"
        ):
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"{field} must be a finite number")
            value = float(value)
        elif isinstance(default, (tuple, list)):
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"{field} must be a sequence")
            value = list(value)
            if field.endswith(".kwargs.betas"):
                if len(value) != 2 or any(
                    type(v) not in (float, int) or not 0 <= v < 1 for v in value
                ):
                    raise ValueError(f"{field} must contain two values in [0, 1)")
                value = list(map(float, value))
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
    workflow = data["workflow"]
    if isinstance(workflow.get("corpus"), str) and workflow["corpus"]:
        workflow["corpus"] = str(
            (directory / Path(workflow["corpus"]).expanduser()).resolve()
        )
    if "preset" in workflow and "source_preset" in workflow:
        raise ValueError(
            "workflow.preset and workflow.source_preset are mutually exclusive"
        )
    preset = workflow.pop("preset", None)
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
    source = workflow.pop("source_preset", preset)
    if source is not None and (not isinstance(source, str) or not source.strip()):
        raise ValueError("workflow.source_preset must be a nonempty name or null")
    _override(defaults, data)
    flow = defaults["workflow"]
    flow["method"] = asdict(MethodCfg.resolve(flow["method"]))
    flow["execution"] = asdict(ExecutionCfg(**flow["execution"]))
    flow["source_preset"] = source
    defaults["trainer"]["gym_config"] = path
    return defaults


class Deployment(NamedTuple):
    """One resolved gym config and its optional reference corpus."""

    gym: dict
    corpus: MotionCorpus | None


def deployment(recipe: dict) -> Deployment:
    """Resolve the deployment and record the effective batch before saving the recipe."""
    trainer = recipe["trainer"]
    path = resolve_config_path(trainer["gym_config"]).absolute()
    components = resolve_gym_components(load_config(path), base_dir=path.parent)
    gym = components.config
    gym["num_envs"] = trainer["num_envs"]
    options = deployment_options(gym)
    corpus = None
    flow = recipe["workflow"]
    _merge_defaults(options, flow["task_options"])
    if flow.get("corpus"):
        # The corpus replaces the deployment's default archive. Explicit
        # recipe inputs and deployment-level subsets still conflict.
        if any(
            flow.get(k) is not None
            for k in ("motion_path", "clips", "quaternion_order")
        ) or {"clips", "quaternion_order"}.intersection(options):
            raise ValueError(
                "A corpus owns its motion path, complete clip selection and XYZW order"
            )
        corpus = MotionCorpus(Path(flow["corpus"]))
        options["motion_path"] = str(corpus.train.path)
        if corpus.sampling:
            _merge_defaults(options, {"sampler": corpus.sampling})
        if corpus.evaluation == "full_clip":
            gym["env"]["extensions"].pop("motion_evaluation", None)
    resolve_evaluation(gym["env"]["extensions"], components.env_owner_dir)
    for key in ("clips", "motion_path", "quaternion_order"):
        if flow.get(key) is not None:
            options[key] = flow[key]
    options.setdefault("gamma", recipe["algorithm"]["cfg"]["gamma"])
    if options.get("curriculum", {}).get("kind", "none") != "none":
        # Practice truncates explicitly. First-frame exams run until failure or clip end.
        gym["max_episode_steps"] = 2**31 - 1
    return Deployment(gym, corpus)


def _validate_optimizer(block: dict, path: str, *, muon: bool = False) -> None:
    name = block["name"].lower()
    if name not in ("adam", "adamw") or (muon and name != "adam"):
        raise ValueError(
            f"{path}.name requires Adam with Muon, otherwise Adam or AdamW"
        )
    kwargs = block["kwargs"]
    if block["learning_rate"] <= 0 or kwargs["eps"] <= 0 or kwargs["weight_decay"] < 0:
        raise ValueError(
            f"{path} needs positive learning_rate and eps and nonnegative weight_decay"
        )


def _validate_components(config: dict, opts: dict) -> None:
    flow = config["workflow"]
    method = flow["method"]
    wm = method["world_model"]
    if opts.get("task", {}).get("reference_heading_preview") and not opts.get(
        "reference_displacement", True
    ):
        raise ValueError("reference_heading_preview requires reference_displacement")
    cost = method["actor_cost"]
    if cost["progress_weight"] and cost["progress_steps"] > flow["horizon"]:
        raise ValueError("progress_steps exceeds the imagination horizon")
    if config["algorithm"]["cfg"].get("reward_gamma", 1.0) < 0:
        raise ValueError("reward_gamma must be nonnegative")
    if not 0 <= config["algorithm"]["cfg"].get("critic_target_tau", 0) <= 1:
        raise ValueError("critic_target_tau must lie in [0, 1]")
    if flow["execution"]["actor_geometry"] != "step" and wm["kind"] != "structured":
        raise ValueError("Batched actor_geometry requires a structured world model")
    validate_adjoint_clipping(
        method["adjoint_clip"],
        method["adjoint_clip_mode"],
        method["action_adjoint_rms_clip"],
    )
    if method["action_adjoint_rms_clip"] and flow.get("action_adjoint_max_norm"):
        raise ValueError(
            "Choose either action_adjoint_rms_clip or action_adjoint_max_norm"
        )
    from ._curriculum import CurriculumCfg

    curriculum = CurriculumCfg(**opts.get("curriculum", {}))
    if method["symmetry"]["tie_world_model"] and wm["kind"] != "structured":
        raise ValueError("tie_world_model requires structured dynamics")
    if method["symmetry"]["average_actor"] and method["symmetry"]["tie_actor"]:
        raise ValueError("Choose either tied weights or actor reflection averaging")
    starts, screen = method["starts"], method["screen"]
    if starts["priority_share"] and not screen["every"]:
        raise ValueError("Priority starts require world-model screening")
    if (screen["prefix_steps"] or screen["near_threshold"]) and (
        curriculum.kind != "exam" or not screen["every"]
    ):
        raise ValueError("Prefix screening and rotation require active exam screening")
    if (
        curriculum.reset_previous_setpoint or curriculum.physical_setpoint_clip
    ) and not opts.get("task", {}).get("setpoint_history"):
        raise ValueError(
            "reset_previous_setpoint or physical_setpoint_clip requires setpoint_history"
        )
    if starts["deployment_share"] and not method["ema"]["enabled"]:
        raise ValueError("Deployment starts require an EMA policy")
    if curriculum.exam_risk_ramp and (curriculum.kind != "exam" or not screen["every"]):
        raise ValueError("The risk-based exam share requires exams and screening")
    if starts["exam_share"] and curriculum.kind != "exam":
        raise ValueError("Exam starts require a physical exam curriculum")
    physical_clock = screen["every"] and screen["trigger"] == "physical"
    if (
        method["lr_schedule"]["adaptive"] or physical_clock
    ) and curriculum.kind == "none":
        raise ValueError("Physical progress requires a physical practice curriculum")
    snapshots = method["snapshots"]
    recheck = curriculum.review_start > 0 and curriculum.risk_share > 0
    if recheck and flow.get("lagged_actor") and curriculum.actor == "ema":
        raise ValueError("lagged_actor cannot prefetch EMA rechecks")
    for label, source, enabled in (
        ("exams", curriculum.actor, curriculum.kind == "exam" or recheck),
        ("screen", screen["actor"], screen["every"]),
        ("snapshots", snapshots["source"], snapshots["count"]),
    ):
        if source not in ("live", "ema") or (
            enabled and source == "ema" and not method["ema"]["enabled"]
        ):
            raise ValueError(
                f"{label} actor must be live or ema (requires enabled EMA)"
            )
    if curriculum.kind != "none" and opts.get("fixed_clip_assignment"):
        raise ValueError("A curriculum requires dynamic reset assignment")
    policy = config["policy"]["cfg"]
    algorithm = config["algorithm"]["cfg"]
    muon = method["muon"]
    if muon["precondition"] < 0 or (
        muon["precondition"]
        and (
            not muon["normuon"]
            or not (muon["actor_encoder"] or muon["actor_decoder"])
            or flow["execution"]["compile_mode"] is not None
        )
    ):
        raise ValueError("Preconditioning needs a NorMuon actor and compile_mode: null")
    if muon["critic"]:
        _validate_optimizer(
            algorithm["critic_optimizer"], "critic_optimizer", muon=True
        )
        if len(policy["critic_hidden"]) < 2 or policy.get("twin_critic"):
            raise ValueError("Critic Muon requires one critic with interior weights")
    late = tuple(
        flow.get(k, 0) for k in ("horizon_switch", "late_horizon", "late_batch")
    )
    if any(late) and (min(late) < 1 or late[1] <= flow["horizon"]):
        raise ValueError(
            "Set positive horizon_switch, a longer late_horizon and positive late_batch together"
        )
    if flow["execution"]["device_fit_gate"] and (
        wm["kind"] != "structured"
        or muon["world_model"]
        or wm["optimizer"]["name"].lower() != "adam"
        or not wm["optimizer"]["kwargs"]["fused"]
        or flow.get("wm_staged_batches")
    ):
        raise ValueError(
            "device_fit_gate needs structured, fused Adam and unstaged fitting"
        )
    if method["soap"]["enabled"] and (
        muon["actor_encoder"]
        or muon["actor_decoder"]
        or algorithm["optimizer"]["name"].lower() != "adam"
        or algorithm["optimizer"]["kwargs"]["weight_decay"]
    ):
        raise ValueError("SOAP requires Adam without weight decay or actor Muon")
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
    bins = policy.get("critic_bins", 0)
    if type(bins) is not int or (bins and (bins < 3 or policy["twin_critic"])):
        raise ValueError(
            "critic_bins requires zero or at least three bins and one critic"
        )
    if bins and not 0 <= algorithm["gamma"] < 1:
        raise ValueError("A distributional critic requires gamma in [0, 1)")
    if method["symmetry"]["tie_critic"] and any(
        width % 2 for width in policy["critic_hidden"]
    ):
        raise ValueError(
            "workflow.method.symmetry.tie_critic requires even critic widths"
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
    from ._task import MotionTrackingCfg

    task = MotionTrackingCfg(**deployment_options(gym).get("task", {}))
    w = config["workflow"]
    near = config["policy"]["cfg"].get("near_frames", 0)
    if type(near) is not int or not 0 <= near <= len(task.future_offsets):
        raise ValueError("near_frames must be a nonnegative count within the preview")
    if w["method"]["bound_critic"] or config["policy"]["cfg"].get("critic_bins"):
        weights = task.reward_weights
        if (
            not all(math.isfinite(v) for v in weights)
            or min(weights[:6]) < 0
            or max(weights[6:]) > 0
        ):
            raise ValueError(
                "A bounded critic requires nonnegative tracking weights and nonpositive penalties"
            )
    _validate_components(config, deployment_options(gym))
    window_counts(w["method"], w["wm_batch"])
    clip = w.get("action_adjoint_max_norm", 0.0)
    if type(clip) not in (int, float) or not math.isfinite(clip) or clip < 0:
        raise ValueError("action_adjoint_max_norm must be finite and nonnegative")
    fixed = w.get("learning_mode") == "fixed_world_model"
    switch = w.get("wm_switch_cycle", 0)
    switch_time = w.get("wm_switch_seconds", 0.0)
    later = w.get("wm_batches_after_switch", 0)
    staged = w.get("wm_staged_batches", 0)
    if not 0 <= staged <= min(w["wm_batches"], later or w["wm_batches"]):
        raise ValueError("wm_staged_batches exceeds the smallest online fit budget")
    lagged = w.get("lagged_actor", False)
    if lagged and (
        fixed
        or staged
        or not 0.125 <= w["updates_per_collect"] <= 1
        or w["execution"]["compile_mode"] is not None
        or deployment_options(gym).get("curriculum", {}).get("kind") == "exam"
    ):
        raise ValueError(
            "lagged_actor requires online collection, 1–8 steps per cycle, "
            "no exams, no staged fits and compile_mode: null"
        )
    if w["execution"]["overlap_collection"] and (
        not (staged or lagged) or w["execution"]["compile_mode"] is not None
    ):
        raise ValueError(
            "overlap_collection needs staged batches or lagged_actor and compile_mode: null"
        )
    initial = w.get("wm_only_cycles", 0)
    if (
        min(switch, later, initial) < 0
        or not 0 <= switch_time < math.inf
        or bool(switch or switch_time) != bool(later)
        or (fixed and (switch or switch_time or initial))
        or (
            initial
            and initial
            >= math.floor(w["collections"] * w["updates_per_collect"] + 1e-12)
        )
    ):
        raise ValueError("Invalid online world model schedule")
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
