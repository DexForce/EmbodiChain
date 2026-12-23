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

"""Normalize the online recipe and its saved pre-configuration checkpoints."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

__all__: list[str] = []


def normalize_recipe(config: dict[str, Any]) -> dict[str, Any]:
    """Return trainer/policy/algorithm blocks and task-owned workflow settings."""
    result = deepcopy(config)
    if "trainer" in result:
        if "workflow" not in result and "workflow" in result["trainer"]:
            result["workflow"] = result["trainer"].pop("workflow")
        if set(result) != {"trainer", "policy", "algorithm", "workflow"}:
            raise ValueError(
                "Motion recipes require trainer, policy, algorithm and workflow."
            )
        return result
    workflow = result
    collection = workflow.pop("gym_config")
    trainer = {
        "learning_env": {
            "name": "MotionTrackingModelRL",
            "cfg": {"horizon": workflow.pop("horizon")},
        },
        "num_envs": workflow.pop("pi_batch"),
        "rollout_mode": "complete",
        "deterministic_actions": True,
    }
    actor_hidden = workflow.pop("actor_hidden")
    policy = {
        "name": "motion_tracking",
        "cfg": {
            "latent_dim": workflow.pop("latent"),
            "encoder_hidden": actor_hidden,
            "decoder_hidden": list(actor_hidden),
            "critic_hidden": workflow.pop("critic_hidden"),
            "amp_bfloat16": workflow["amp"],
        },
    }
    algorithm = {
        "name": "apg_actor_critic",
        "cfg": {
            "gamma": workflow.pop("gamma"),
            "gae_lambda": workflow.pop("lambda"),
            "max_grad_norm": 1.0,
            "optimizer": {
                "learning_rate": workflow["lr"],
                "kwargs": {"betas": [0.9, 0.95], "fused": True},
            },
            "critic_optimizer": {
                "learning_rate": workflow["lr"],
                "kwargs": {"fused": True},
            },
            "critic_epochs": workflow.pop("critic_epochs"),
            "critic_minibatches": workflow.pop("critic_minibatches"),
            "actor_grad_value_clip": 0.1,
            "update_critic_normalization": True,
        },
    }
    workflow["collection_env"] = collection
    workflow["evaluation_env"] = collection
    return dict(trainer=trainer, policy=policy, algorithm=algorithm, workflow=workflow)


def validate_wm_cuda_graph(workflow: dict[str, Any]) -> None:
    """Reject ambiguous graph switches before allocating the physical scene."""
    if not isinstance(workflow.get("wm_cuda_graph", False), bool):
        raise ValueError("wm_cuda_graph must be a boolean")


def validate_mimic(
    workflow: dict[str, Any], algorithm: dict[str, Any], robot: str
) -> None:
    """Check both tracking presets before building a simulator."""
    if not isinstance(workflow.get("mimic_cuda_graph", False), bool):
        raise ValueError("mimic_cuda_graph must be a boolean")
    mimic = workflow.get("mimic")
    if mimic is not None:
        presets = {"blinkmimic": "layer", "xmimic_v2": "rms"}
        if (
            not isinstance(mimic, dict)
            or mimic.get("name") not in presets
            or mimic.get("hidden_norm") != presets[mimic["name"]]
            or not 0 <= mimic.get("ema", -1) < 1
            or not 0 <= mimic.get("mirror_fraction", -1) <= 1
            or not 0 <= mimic.get("hard_fraction", 0.0) <= 1
            or (mimic.get("hard_fraction", 0.0) and mimic["name"] == "blinkmimic")
            or not 0 < mimic.get("actor_final_fraction", -1) <= 1
            or mimic.get("actor_decay_start", -1) < 0
            or mimic.get("actor_decay_length", 0) <= 0
        ):
            raise ValueError(f"Invalid {robot} tracking preset")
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
    result = normalize_recipe(config)
    workflow = result["workflow"]
    for key in (
        "iterations",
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
    w = trainer["workflow"]
    validate_wm_cuda_graph(w)
    validate_mimic(w, cfg["algorithm"], "packed")
    if w.get("mimic") and w.get("learning_batch", 0) < 1:
        raise ValueError("packed tracking requires a positive learning_batch")
    if "snapshot_updates" in w and w["snapshot_updates"] < 1:
        raise ValueError("snapshot_updates must be positive")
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
            trainer["iterations"],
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
