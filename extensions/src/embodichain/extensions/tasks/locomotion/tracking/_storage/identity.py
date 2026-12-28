# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Identify the actual deployment when saving and verifying a policy."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from xml.etree import ElementTree as ET
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ..motion_tracking import MotionTrackingEnv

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
        # Evaluation may enable projection even on a raw-start training run.
        clearance=deepcopy(profile.clearance),
        step_dt=env.step_dt,
        solver_steps=env.solver_steps,
        observation=dict(
            reference_displacement=task.reference_displacement,
            reference_orientation_history=task.reference_orientation_history,
            xy_feedback=task.xy_feedback,
            velocity_feedforward=task.cfg.velocity_feedforward,
            setpoint_history=task.cfg.setpoint_history,
            critic_root_error=task.cfg.critic_root_error,
            critic_tracking_errors=task.cfg.critic_tracking_errors,
            reference_heading_preview=task.cfg.reference_heading_preview,
            future_offsets=task.cfg.future_offsets,
            align_body_velocity_heading=task.cfg.align_body_velocity_heading,
        ),
    )


def _controls(values: dict) -> dict:
    """An absent opt-in control and an explicitly disabled one are equivalent."""
    result = values.copy()
    for key in (
        "velocity_feedforward",
        "setpoint_history",
        "critic_root_error",
        "critic_tracking_errors",
        "reference_heading_preview",
    ):
        if result.get(key) == 0:
            del result[key]
    return result


def resume_identity(saved: dict) -> dict:
    """Compare effective settings without rewriting the stored recipe or clip bank."""
    result = saved.copy()
    if "observation" in saved:
        result["observation"] = _controls(saved["observation"])
    if "task" in saved.get("task", {}):
        task = saved["task"]
        result["task"] = dict(task, task=_controls(task["task"]))
    if "training" in saved:
        recipe = result["training"] = deepcopy(saved["training"])
        cfg = recipe["algorithm"]["cfg"]
        if cfg.get("critic_target_tau") == 0:
            del cfg["critic_target_tau"]
        if cfg.get("actor_spike_scale", 0) == 0:
            cfg.pop("actor_spike_scale", None)
            cfg.pop("actor_spike_window", None)
        flow = recipe["workflow"]
        method = flow["method"]
        starts = method.get("starts", {})
        if not starts.get("backward_share") and not starts.get("lateral_share"):
            for key in ("backward_share", "lateral_share", "direction_min_speed"):
                starts.pop(key, None)
        cost = method.get("actor_cost", {})
        if cost.get("progress_weight", 0) == 0:
            for key in ("progress_weight", "progress_steps", "progress_speed_scale"):
                cost.pop(key, None)
        for block, key in (
            (flow, "wm_switch_seconds"),
            (flow, "wm_staged_batches"),
            (flow, "lagged_actor"),
            (method, "adjoint_clip"),
            (method["ema"], "start_seconds"),
            (method["ema"], "half_life_seconds"),
        ):
            if block.get(key) == 0:
                del block[key]
    return result


def verify_deployment(state: dict, current: dict) -> None:
    """Allow independent motions while checking the saved simulation and controls."""
    if "reference_policy" in state:
        if state["physics"] is not None and state["physics"] != current["physics"]:
            raise ValueError("Registered policy and deployment physics differ")
        return
    for key, value in current.items():
        if key == "motion":
            continue
        saved = state["identity"].get(key)
        if key == "observation" and isinstance(saved, dict):
            saved, value = _controls(saved), _controls(value)
        if saved != value:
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
    corpus_digest: str | None,
    reflection: tuple | None,
    model: dict,
    policy: dict,
) -> dict:
    """Bind learning settings to the effective deployment and learned networks."""
    gym = deepcopy(gym_config)
    task = env.motion_cfg.to_dict()
    for switch in ("compile_mode", "masked_reset"):
        gym["env"]["extensions"]["motion_tracking"].pop(switch, None)
        task.pop(switch, None)
    return {
        **identity(env),
        "task": task,
        "gym": gym,
        "reflection": reflection,
        "model_weights": env.profile.model_weights,
        "motion": motion_identity(env.motion),
        "corpus_digest": corpus_digest,
        "training": canonical_recipe(config),
        "wm": model,
        "policy": policy,
    }


def training_digest(saved_identity: dict) -> str:
    """Identify the learned networks and recipe independently of evaluation settings."""
    recipe = {k: saved_identity[k] for k in ("training", "policy", "wm")}
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
