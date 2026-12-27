# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Identify the actual deployment when saving and verifying a policy."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from xml.etree import ElementTree as ET
from typing import Any, TYPE_CHECKING

from embodichain.data_pipeline.datasets.motion import MotionStartSamplerCfg

if TYPE_CHECKING:
    from ...motion_tracking import MotionTrackingEnv

__all__: list[str] = []


def physics_digest(urdf: str) -> str:
    """Hash physical declarations independently of visual mesh paths and whitespace."""
    root = ET.fromstring(urdf)
    for link in root.iter("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    canonical = ET.canonicalize(ET.tostring(root, encoding="unicode"), strip_text=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def identity(env: MotionTrackingEnv) -> dict:
    """Bind checkpoints to actual calibration, independent of external profile paths."""
    task = env.task
    profile = env.profile
    return dict(
        physics=physics_digest(env.urdf),
        floor=profile.floor,
        motion=env.motion.content_digest,
        joints=env.names,
        rest=env.rest.tolist(),
        scale=env.scale.tolist(),
        reference_weight=task.reference_weight.tolist(),
        drives=profile.drives,
        links=(profile.root, profile.torso, profile.tracked_links),
        contact=(profile.head, profile.feet, profile.head_geometry),
        step_dt=env.step_dt,
        solver_steps=env.solver_steps,
        observation=dict(
            reference_displacement=task.reference_displacement,
            reference_orientation_history=task.reference_orientation_history,
            xy_feedback=task.xy_feedback,
            future_offsets=task.cfg.future_offsets,
            align_body_velocity_heading=task.cfg.align_body_velocity_heading,
        ),
    )


def verify_deployment(state: dict, current: dict) -> None:
    """Allow independent motions while checking the saved simulation and controls."""
    if "reference_policy" in state:
        if state["physics"] is not None and state["physics"] != current["physics"]:
            raise ValueError("Registered policy and deployment physics differ")
    elif any(
        state["identity"].get(k) != v for k, v in current.items() if k != "motion"
    ):
        raise ValueError("Checkpoint and deployment physics or controls differ")


def canonical_recipe(config: dict[str, Any]) -> dict[str, Any]:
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
        "task_options",  # Resolved into the deployment and task identity.
        "source_preset",
        "episode_context_in_info",
        "wm_checkpoint",
        "motion_path",
        "corpus",
    ):
        result["workflow"].pop(key, None)
    method = result["workflow"]["method"]
    if not method["ema"]["enabled"]:
        method["ema"] = {"enabled": False}
    lr = method["lr_schedule"]
    if lr["actor_multiplier"]["final_fraction"] == 1:
        lr.pop("actor_multiplier")
    result["trainer"].pop("gym_config")
    result.pop("policy")
    return result


def motion_identity(motion: Any) -> dict:
    """Describe the actual reference clips used in one invocation."""
    return dict(
        names=motion.names,
        lengths=motion.lengths.cpu().tolist(),
        fps=motion.fps,
        content_digest=motion.content_digest,
    )


def training_identity(
    env: MotionTrackingEnv,
    gym_config: dict,
    config: dict,
    *,
    reflection: tuple | None,
    model: dict,
    policy: dict,
) -> dict:
    """Bind learning settings to the effective deployment and learned networks."""
    gym = deepcopy(gym_config)
    gym["env"]["extensions"]["motion_tracking"].pop("compile_mode", None)
    task = env.motion_cfg.to_dict()
    task.pop("compile_mode", None)
    return {
        **identity(env),
        "task": task,
        "gym": gym,
        "reflection": reflection,
        "model_weights": env.profile.model_weights,
        "motion": motion_identity(env.motion),
        "training": canonical_recipe(config),
        "wm": model,
        "policy": policy,
    }


def verify_training_identity(saved: dict, current: dict) -> None:
    """Compare effective sampler options, including omitted configuration defaults."""
    task = saved.get("task", {})
    if "sampler" in task:
        effective = MotionStartSamplerCfg(**task["sampler"]).to_dict()
        saved = dict(saved, task=dict(task, sampler=effective))
    if saved != current:
        raise ValueError("Training checkpoint recipe or task identity differs.")


def training_digest(saved_identity: dict) -> str:
    """Identify the learned networks and recipe independently of evaluation settings."""
    recipe = {k: saved_identity[k] for k in ("training", "policy", "wm")}
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
