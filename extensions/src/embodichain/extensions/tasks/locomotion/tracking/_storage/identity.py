# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Identify the actual deployment when saving and verifying a policy."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from xml.etree import ElementTree as ET
from typing import Any, TYPE_CHECKING

from .schema import (
    SCHEMA,
    active_controls,
    fixed_identity as fixed_identity,
    fixed_metadata as fixed_metadata,
    resume_identity as resume_identity,
)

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
    result = dict(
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
            actor_body_errors=task.cfg.actor_body_errors,
            reference_heading_preview=task.cfg.reference_heading_preview,
            future_offsets=task.cfg.future_offsets,
            align_body_velocity_heading=task.cfg.align_body_velocity_heading,
        ),
    )
    if env.motion_cfg.physical_setpoint_clip:
        result["physical_setpoint_clip"] = env.motion_cfg.physical_setpoint_clip
    return result


def verify_deployment(state: dict, current: dict) -> None:
    """Allow independent motions while checking the saved simulation and controls."""
    if "reference_policy" in state:
        if state["physics"] is not None and state["physics"] != current["physics"]:
            raise ValueError("Registered policy and deployment physics differ")
        return
    # A disabled actuator limit is omitted so that historical reports remain comparable.
    for key in current.keys() | {"physical_setpoint_clip"}:
        if key == "motion" or (
            key == "clearance"
            and state.get("schema") == SCHEMA
            and key not in state["identity"]
        ):
            continue
        saved, value = state["identity"].get(key), current.get(key)
        if key == "observation" and isinstance(saved, dict):
            saved, value = active_controls(saved), active_controls(value)
        if saved != value:
            raise ValueError("Checkpoint and deployment physics or controls differ")


def training_motion(state: dict) -> tuple[str, tuple[str, ...]] | None:
    """Bind default evaluation to the saved clips, including standalone archives."""
    if "reference_policy" in state:
        return None
    motion = state["identity"]["motion"]
    return motion["content_digest"], tuple(motion["names"])


def verify_motion(motion: Any, expected: tuple[str, tuple[str, ...]] | None) -> None:
    """Check the loaded library before collecting or scoring physical transitions."""
    if expected is not None and expected != (motion.content_digest, motion.names):
        raise ValueError(
            "Motion corpus split differs from the expected states or clip order"
        )


def wm_source_digests(
    state: dict, *, importing: bool = False
) -> tuple[str | None, ...]:
    """Track motion libraries used to fit imported dynamics, including unknown sources."""
    flow = state.get("config", {}).get("workflow", {})
    fixed = flow.get("learning_mode") == "fixed_world_model"
    sources = state.get("wm_source_digests", ())
    if not isinstance(sources, (tuple, list)) or any(
        item is not None and (not isinstance(item, str) or not item) for item in sources
    ):
        raise ValueError("Invalid world-model source digests")
    # A legacy tracking run could lose its initialization path on resume.
    # Only standalone fits (learner) and explicit fresh runs have no ancestors.
    if not sources and (
        fixed
        or flow.get("wm_checkpoint")
        or ("wm_source_digests" not in state and "learner" not in state)
    ):
        sources = (None,)
    if not importing or fixed:
        # Policy-only training does not fit the frozen dynamics on its own motions.
        return tuple(sources)
    motion = state.get("identity", {}).get("motion")
    digest = motion.get("content_digest") if isinstance(motion, dict) else motion
    return (*sources, digest if isinstance(digest, str) and digest else None)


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
