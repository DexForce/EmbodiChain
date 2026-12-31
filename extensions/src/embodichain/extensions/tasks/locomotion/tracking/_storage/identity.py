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
    if config["algorithm"]["cfg"].keys() & {"reward_gamma", "normalize_return"}:
        return False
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
        "adjoint_clip_mode",
        "action_adjoint_rms_clip",
        "soap",
        "archive",
        "starts",
        "screen",
        "snapshots",
        "actor_cost",
    ):
        if method.pop(key, defaults[key]) != defaults[key]:
            return False
    for block, keys in (
        (
            flow,
            (
                "horizon_switch",
                "late_horizon",
                "late_batch",
                "wm_only_cycles",
                "wm_switch_cycle",
                "wm_switch_seconds",
                "wm_staged_batches",
                "wm_batches_after_switch",
                "lagged_actor",
            ),
        ),
        (method["symmetry"], ("average_actor", "tie_critic", "tie_world_model")),
        (
            method["ema"],
            (
                "start_seconds",
                "half_life_seconds",
                "ramp_updates",
                "final_decay",
                "warmup",
            ),
        ),
        (
            method.get("muon", {}),
            ("normuon", "precondition", "critic", "actor_matrix_decay"),
        ),
        (method["lr_schedule"].get("actor_multiplier", {}), ("cosine",)),
        (method["lr_schedule"], ("adaptive", "phases")),
        (
            method["world_model"],
            (
                "semi_implicit",
                "body_loss",
                "body_frame",
                "contact_features",
                "huber_delta",
            ),
        ),
        (config["algorithm"]["cfg"], ("actor_spike_scale", "critic_target_tau")),
        (
            config.get("policy", {}).get("cfg", {}),
            ("twin_critic", "near_frames", "critic_bins"),
        ),
    ):
        if any(block.pop(k, None) for k in keys):
            return False
    config["algorithm"]["cfg"].pop("actor_spike_window", None)
    # The choice of execution path is not a learning setting. Older runners
    # can continue with their own implementations of these operations.
    execution = flow.get("execution", {})
    for key in (
        "actor_geometry",
        "policy_cuda_graph",
        "compile_fit",
        "overlap_collection",
        "device_fit_gate",
    ):
        execution.pop(key, None)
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
        (
            "wm",
            (
                "semi_implicit",
                "body_links",
                "body_loss",
                "body_frame",
                "drive_features",
            ),
        ),
        (
            "policy",
            (
                "reflection",
                "twin_critic",
                "near_frames",
                "critic_bins",
                "body_dim",
                "critic_limit",
            ),
        ),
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
    model = result.get("wm", {})
    for key in ("body_frame", "drive_features"):
        if not model.get(key):
            model.pop(key, None)
    policy = result.get("policy", {})
    for key in ("near_frames", "body_dim", "critic_bins", "critic_limit"):
        if policy.get(key) == 0:
            del policy[key]
    if "training" in saved:
        recipe = result["training"]
        cfg = recipe["algorithm"]["cfg"]
        if cfg.get("critic_target_tau") == 0:
            del cfg["critic_target_tau"]
        if cfg.get("actor_spike_scale", 0) == 0:
            cfg.pop("actor_spike_scale", None)
            cfg.pop("actor_spike_window", None)
        flow = recipe["workflow"]
        method = flow["method"]
        if method.get("adjoint_clip_mode") == "median" or not method.get(
            "adjoint_clip"
        ):
            method.pop("adjoint_clip_mode", None)
        wm = method.get("world_model", {})
        if wm.get("loss_decay") == 1.0:
            del wm["loss_decay"]
        muon = method.get("muon", {})
        for key in ("actor_momentum", "world_momentum"):
            if muon.get(key) == 0.95:
                del muon[key]
        starts = method.get("starts", {})
        if not starts.get("deployment_share"):
            for key in ("deployment_burn", "deployment_worlds", "deployment_steps"):
                starts.pop(key, None)
        screen = method.get("screen", {})
        if not screen.get("near_threshold"):
            screen.pop("near_threshold", None)
            screen.pop("rotation", None)
        if not screen.get("prefix_steps"):
            screen.pop("prefix_steps", None)
        if not starts.get("backward_share") and not starts.get("lateral_share"):
            for key in ("backward_share", "lateral_share", "direction_min_speed"):
                starts.pop(key, None)
        cost = method.get("actor_cost", {})
        if cost.get("progress_weight", 0) == 0:
            for key in ("progress_weight", "progress_steps", "progress_speed_scale"):
                cost.pop(key, None)
        for block, key in (
            (method.get("lr_schedule", {}).get("actor_multiplier", {}), "cosine"),
            (wm, "contact_features"),
            (wm, "body_frame"),
            (wm, "huber_delta"),
            (flow, "horizon_switch"),
            (flow, "late_horizon"),
            (flow, "late_batch"),
            (muon, "actor_matrix_decay"),
            (method.get("symmetry", {}), "tie_critic"),
            (method.get("symmetry", {}), "tie_world_model"),
            (method.get("muon", {}), "normuon"),
            (method.get("muon", {}), "critic"),
            (method.get("muon", {}), "precondition"),
            (method["ema"], "warmup"),
            (method["ema"], "ramp_updates"),
            (method["ema"], "final_decay"),
            (flow, "wm_switch_seconds"),
            (flow, "wm_staged_batches"),
            (flow, "lagged_actor"),
            (method, "adjoint_clip"),
            (method, "action_adjoint_rms_clip"),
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
