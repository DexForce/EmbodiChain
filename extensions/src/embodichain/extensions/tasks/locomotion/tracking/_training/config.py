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
from typing import Any

__all__: list[str] = []


MIMIC_NORMALIZATION = {"blinkmimic": "layer", "xmimic_v2": "rms"}


def runtime_flow(recipe: dict) -> dict:
    """Read the active baseline recipes in their native budget units.

    Compact presets already carry a shared physical schedule. The standalone
    packed baseline counts policy updates. SuperMimic sets the imagined batch
    in the trainer and the measured batch in the workflow.
    """
    trainer = recipe["trainer"]
    if "workflow" not in recipe:
        return dict(
            trainer["workflow"],
            seed=trainer["seed"],
            learning_batch=trainer["num_envs"],
        )
    flow = recipe["workflow"]
    if flow.get("mimic"):
        return flow
    return dict(
        flow,
        updates_per_collect=flow["utd"],
        wm_learning_rate=flow["lr"],
        lr_final_fraction=flow["lr_final_frac"],
        lr_decay_steps=flow["lr_decay_iters"],
        deterministic_fraction=flow["collect_det_frac"],
        collections=flow["iterations"],
        snapshot_every=flow["save_every"],
        learning_batch=trainer["num_envs"],
    )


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


def validate_wm_cuda_graph(workflow: dict[str, Any]) -> None:
    """Reject ambiguous graph switches before allocating the physical scene."""
    if not isinstance(workflow.get("wm_cuda_graph", False), bool):
        raise ValueError("wm_cuda_graph must be a boolean")


def validate_mimic(
    workflow: dict[str, Any], algorithm: dict[str, Any], layout: str
) -> None:
    """Check both tracking presets before building a simulator."""
    if not isinstance(workflow.get("mimic_cuda_graph", False), bool):
        raise ValueError("mimic_cuda_graph must be a boolean")
    mimic = workflow.get("mimic")
    if mimic is not None:
        if (
            not isinstance(mimic, dict)
            or mimic.get("name") not in MIMIC_NORMALIZATION
            or mimic.get("hidden_norm") != MIMIC_NORMALIZATION[mimic["name"]]
            or not 0 <= mimic.get("ema", -1) < 1
            or not 0 <= mimic.get("mirror_fraction", -1) <= 1
            or not 0 <= mimic.get("hard_fraction", 0.0) <= 1
            or (mimic.get("hard_fraction", 0.0) and mimic["name"] == "blinkmimic")
            or not 0 < mimic.get("actor_final_fraction", -1) <= 1
            or mimic.get("actor_decay_start", -1) < 0
            or mimic.get("actor_decay_length", 0) <= 0
        ):
            raise ValueError(f"Invalid {layout} tracking preset")
        rate = workflow["updates_per_collect"]
        if (
            not 0 < rate <= 1
            or min(
                workflow["learning_batch"],
                workflow["collections"],
                workflow["snapshot_every"],
            )
            < 1
        ):
            raise ValueError("Invalid physical collection schedule")
        if layout == "packed":
            policy_boundary(workflow["collections"], rate)
            policy_boundary(workflow["snapshot_every"], rate)
            if workflow["eval_every"]:
                policy_boundary(workflow["eval_every"], rate)
        if algorithm["cfg"].get("lr_scheduler") is not None:
            raise ValueError(
                "The tracking workflow schedules hidden Muon and Adam together"
            )


def validate_recipe(config: dict[str, Any]) -> None:
    """Check the managed scene composition before allocating its environment."""
    validate_wm_cuda_graph(config["workflow"])
    validate_mimic(config["workflow"], config["algorithm"], "scene")

    for path, block, expected in (
        (
            "trainer.learning_env",
            config["trainer"].get("learning_env"),
            "MotionTrackingModelRL",
        ),
        ("policy", config["policy"], "motion_tracking"),
        ("algorithm", config["algorithm"], "apg_actor_critic"),
    ):
        name = block.get("name") if isinstance(block, dict) else None
        if not isinstance(name, str) or name.lower() != expected.lower():
            raise ValueError(
                f"Scene motion training requires {path}.name={expected!r}; got {name!r}."
            )


def recipe_identity(config: dict[str, Any]) -> dict[str, Any]:
    """Select learning settings that must match before restoring any live state."""
    result = deepcopy(config)
    workflow = result["workflow"]
    for key in (
        "iterations",
        "collections",
        "snapshot_every",
        "eval_every",
        "evaluate_final",
        "save_every",
        "log_every",
        "compile_mode",
        "wm_cuda_graph",
        "mimic_cuda_graph",
        "episode_context_in_info",
        "wm_checkpoint",
        "collection_env",
        "evaluation_env",
    ):
        workflow.pop(key, None)
    result["trainer"]["learning_env"].get("cfg", {}).pop("compile_mode", None)
    # The policy's resolved dimensions and numerical settings have their own identity.
    result.pop("policy")
    return result


def validate_packed(cfg: dict) -> None:
    """Check loop bounds before allocating a DexUni world or a replay buffer."""
    trainer = cfg["trainer"]
    w = runtime_flow(cfg)
    validate_wm_cuda_graph(w)
    validate_mimic(w, cfg["algorithm"], "packed")
    if not isinstance(w.get("external_eval", False), bool) or (
        w.get("external_eval") and w["eval_every"]
    ):
        raise ValueError("External packed evaluation requires eval_every=0")
    if "recovery" in w:
        raise ValueError(
            "packed recovery curricula are no longer supported. Use the RWM baseline for a new run."
        )
    if w["method"] != "rwm":
        raise ValueError("packed motion training requires the RWM workflow")
    if (
        cfg["policy"]["name"] != "motion_tracking"
        or cfg["algorithm"]["name"] != "apg_actor_critic"
    ):
        raise ValueError("packed requires motion_tracking and apg_actor_critic")
    if (
        min(
            w["collections"] if w.get("mimic") else trainer["iterations"],
            trainer["num_envs"],
            trainer["save_frequency_updates"],
            w["horizon"],
        )
        < 1
        or w["eval_every"] < 0
    ):
        raise ValueError("Invalid packed training budget")
    if not 0 < cfg["algorithm"]["cfg"]["gamma"] < 1:
        raise ValueError("Expected a discount between zero and one")
    if not (
        0 < w["updates_per_collect"] <= 1
        and w["buffer_steps"] >= w["prefill_steps"] >= max(10, w["wm_horizon"])
        and min(
            w["wm_horizon"],
            w["wm_batches"],
            w["wm_batch"],
            w["norm_update_every"],
            w["lr_decay_steps"],
        )
        > 0
    ):
        raise ValueError("Invalid packed RWM budget or replay window")
