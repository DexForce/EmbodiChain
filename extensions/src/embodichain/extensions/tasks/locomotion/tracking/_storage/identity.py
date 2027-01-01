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
            actor_body_errors=task.cfg.actor_body_errors,
            reference_heading_preview=task.cfg.reference_heading_preview,
            future_offsets=task.cfg.future_offsets,
            align_body_velocity_heading=task.cfg.align_body_velocity_heading,
        ),
    )


_CONTROLS = (
    "velocity_feedforward",
    "setpoint_history",
    "critic_root_error",
    "critic_tracking_errors",
    "actor_body_errors",
    "reference_heading_preview",
    "imagined_contact_weight",
)


def _controls(values: dict) -> dict:
    """An absent opt-in control and an explicitly disabled one are equivalent."""
    result = {k: v for k, v in values.items() if k not in _CONTROLS or v != 0}
    if not result.get("imagined_contact_weight"):
        result.pop("imagined_contact_height", None)
    return result


def _fixed_options(options: dict) -> bool:
    """Remove only deployment extensions with no effect in the fixed presets."""
    course = options.get("curriculum", {})
    if course.get("kind", "none") != "none" or course.get("physical_setpoint_clip"):
        return False
    options.pop("curriculum", None)
    for name in (
        "compact_motion",
        "masked_reset",
        "start_gap",
        "enable_self_collision",
        "randomize_friction_once",
    ):
        if options.pop(name, False):
            return False
    if "task" in options:
        options["task"] = _controls(options["task"])
        if options["task"].keys() & set(_CONTROLS):
            return False
    return True


def _fixed_recipe(config: dict) -> bool:
    """Project a copy to the schema 8 vocabulary only for inactive extensions."""
    from .._components import MethodCfg

    flow = config["workflow"]
    method = flow["method"]
    defaults = MethodCfg().to_dict()
    if any(
        method.get("muon", {}).pop(k, 0.95) != 0.95
        for k in ("actor_momentum", "world_momentum")
    ):
        return False
    if method["world_model"].pop("loss_decay", 1.0) != 1.0:
        return False
    for key in (
        "bound_critic",
        "adjoint_clip",
        "action_adjoint_rms_clip",
        "starts",
        "screen",
        "snapshots",
        "actor_cost",
    ):
        if method.pop(key, defaults[key]) != defaults[key]:
            return False
    for block, keys in (
        (flow, ("horizon_switch", "late_horizon", "late_batch")),
        (method["symmetry"], ("tie_critic", "tie_world_model")),
        (method["ema"], ("ramp_updates", "final_decay", "warmup")),
        (
            method.get("muon", {}),
            ("normuon", "precondition", "critic", "actor_matrix_decay"),
        ),
        (method["lr_schedule"].get("actor_multiplier", {}), ("cosine",)),
        (method["lr_schedule"], ("phases",)),
        (method["world_model"], ("body_frame", "contact_features", "huber_delta")),
        (config.get("policy", {}).get("cfg", {}), ("near_frames", "critic_bins")),
    ):
        if any(block.pop(k, None) for k in keys):
            return False
    for key in ("actor_geometry", "policy_cuda_graph"):
        flow.get("execution", {}).pop(key, None)
    return _fixed_options(flow.get("task_options", {}))


def fixed_identity(saved: dict) -> dict | None:
    """Return metadata understood by original fixed learners, or require schema 9."""
    result = deepcopy(saved)
    if "training" in result and not _fixed_recipe(result["training"]):
        return None
    if "observation" in result:
        result["observation"] = _controls(result["observation"])
        if result["observation"].keys() & set(_CONTROLS):
            return None
    if "task" in result and not _fixed_options(result["task"]):
        return None
    if "gym" in result and not _fixed_options(
        result["gym"]["env"]["extensions"]["motion_tracking"]
    ):
        return None
    for name, keys in (
        ("wm", ("body_frame", "drive_features")),
        ("policy", ("near_frames", "critic_bins", "body_dim", "critic_limit")),
    ):
        if any(result.get(name, {}).pop(k, None) for k in keys):
            return None
    result.pop("clearance", None)
    return result


def fixed_metadata(config: dict, gym: dict, saved: dict) -> dict | None:
    """Keep recipe, deployment and identity in the same vocabulary on disk."""
    recipe = deepcopy(config)
    if not _fixed_recipe(recipe):
        return None
    deployment = deepcopy(gym)
    if not _fixed_options(deployment["env"]["extensions"]["motion_tracking"]):
        return None
    fixed = fixed_identity(saved)
    if fixed is None:
        return None
    return dict(config=recipe, gym_config=deployment, identity=fixed)


def _omit_defaults(values: dict, **defaults: Any) -> None:
    for key, default in defaults.items():
        if key in values and values[key] == default:
            del values[key]


def strip_inactive_experiments(recipe: dict) -> None:
    """Read expanded schema 9 recipes without accepting retired training behavior.

    Only exact inactive settings can be discarded. Other values stay visible to
    strict field validation and checkpoint identity comparisons.
    """
    flow = recipe["workflow"]
    method = flow.get("method", {})
    _omit_defaults(recipe.get("policy", {}).get("cfg", {}), twin_critic=False)
    _omit_defaults(
        recipe["algorithm"].get("cfg", {}),
        critic_target_tau=0,
        actor_spike_scale=0,
        actor_spike_window=200,
    )
    _omit_defaults(
        flow.get("execution", {}),
        compile_fit=False,
        device_fit_gate=False,
        overlap_collection=False,
    )
    _omit_defaults(
        flow.get("task_options", {}).get("curriculum", {}),
        carry_slots=0,
        reverse_share=0,
    )
    _omit_defaults(method.get("world_model", {}), semi_implicit=None, body_loss=0)
    _omit_defaults(method.get("symmetry", {}), average_actor=False)
    _omit_defaults(method.get("ema", {}), start_seconds=0, half_life_seconds=0)
    _omit_defaults(method.get("lr_schedule", {}), adaptive=False)
    _omit_defaults(method.get("screen", {}), trigger="periodic")
    _omit_defaults(
        method.get("starts", {}),
        memory_share=0,
        priority_share=0,
        balance_sources=False,
        backward_share=0,
        lateral_share=0,
        direction_min_speed=0.4,
        capacity=131072,
    )
    _omit_defaults(
        method.get("actor_cost", {}),
        progress_weight=0,
        progress_steps=16,
        progress_speed_scale=0.25,
    )
    _omit_defaults(
        method,
        adjoint_clip_mode="rms" if method.get("adjoint_clip") else "median",
        soap=dict(enabled=False, precondition_every=50, encoder_lr_multiplier=0.1),
        archive=dict(share=0, capacity=16384),
    )


def resume_identity(saved: dict) -> dict:
    """Compare effective settings without rewriting the stored recipe or clip bank."""
    from .._curriculum import curriculum_identity

    result = deepcopy(saved)
    if saved.get("corpus_digest") is not None:
        # Compare archives by content. Both original locators remain on disk.
        result["task"].pop("motion_path", None)
        result["gym"]["env"]["extensions"]["motion_tracking"].pop("motion_path", None)
    if "observation" in saved:
        result["observation"] = _controls(saved["observation"])
    task = result.get("task", {})
    if "task" in task:
        task["task"] = _controls(task["task"])
    if not task.get("randomize_friction_once"):
        task.pop("randomize_friction_once", None)
    if "curriculum" in task:
        task["curriculum"] = curriculum_identity(task["curriculum"])
    if "gym" in result:
        options = result["gym"]["env"]["extensions"]["motion_tracking"]
        if "curriculum" in options:
            options["curriculum"] = curriculum_identity(options["curriculum"])
    model, policy = result.get("wm", {}), result.get("policy", {})
    _omit_defaults(
        model,
        body_frame=False,
        drive_features=(),
        semi_implicit=None,
        body_loss=0,
        body_links=(),
    )
    _omit_defaults(
        policy,
        near_frames=0,
        body_dim=0,
        critic_bins=0,
        critic_limit=0,
        twin_critic=False,
        reflection=None,
    )
    if "training" in saved:
        recipe = result["training"]
        strip_inactive_experiments(recipe)
        flow = recipe["workflow"]
        method = flow["method"]
        _omit_defaults(flow, horizon_switch=0, late_horizon=0, late_batch=0)
        _omit_defaults(
            method["world_model"],
            body_frame=False,
            contact_features=False,
            huber_delta=0,
            loss_decay=1,
        )
        _omit_defaults(
            method.get("muon", {}),
            actor_momentum=0.95,
            world_momentum=0.95,
            actor_matrix_decay=0,
            normuon=False,
            critic=False,
            precondition=0,
        )
        _omit_defaults(
            method.get("symmetry", {}), tie_critic=False, tie_world_model=False
        )
        _omit_defaults(method["ema"], warmup=0, ramp_updates=0, final_decay=0)
        rates = method["lr_schedule"]
        _omit_defaults(rates.get("actor_multiplier", {}), cosine=False)
        starts = method.get("starts", {})
        if not starts.get("deployment_share"):
            for key in ("deployment_burn", "deployment_worlds", "deployment_steps"):
                starts.pop(key, None)
        screen = method.get("screen", {})
        if not screen.get("near_threshold"):
            screen.pop("rotation", None)
        _omit_defaults(screen, prefix_steps=0, near_threshold=0)
        _omit_defaults(method, adjoint_clip=0, action_adjoint_rms_clip=0)
    return result


def verify_deployment(state: dict, current: dict) -> None:
    """Allow independent motions while checking the saved simulation and controls."""
    if "reference_policy" in state:
        if state["physics"] is not None and state["physics"] != current["physics"]:
            raise ValueError("Registered policy and deployment physics differ")
        return
    for key, value in current.items():
        if key == "motion" or (
            key == "clearance"
            and state.get("schema") == 8
            and key not in state["identity"]
        ):
            continue
        saved = state["identity"].get(key)
        if key == "observation" and isinstance(saved, dict):
            saved, value = _controls(saved), _controls(value)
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
