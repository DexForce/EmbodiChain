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

"""Read historical motion configurations and project fixed checkpoints for schema 8."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

__all__: list[str] = []

SCHEMA = 8
LESSON_SCHEMA = 9
LESSONS = frozenset({"course", "practice", "starts"})
_LIMIT = "physical_setpoint_clip"


def upgrade_options(options: dict) -> None:
    """Move the actuator limit out of legacy curricula without mutating nested input."""
    course = options.get("curriculum")
    if not isinstance(course, dict) or _LIMIT not in course:
        return
    if _LIMIT in options:
        raise ValueError("Specify physical_setpoint_clip only once in tracking options")
    options["curriculum"] = course.copy()
    options[_LIMIT] = options["curriculum"].pop(_LIMIT)


def _upgrade_saved_options(options: dict) -> None:
    upgrade_options(options)
    _omit_defaults(options.get("curriculum", {}), carry_slots=0, reverse_share=0)


def upgrade_recipe(recipe: dict) -> None:
    """Accept historical controls and only retire inactive fields in saved recipes."""
    flow = recipe["workflow"]
    options = flow.get("task_options")
    if "source_preset" in flow:
        _strip_inactive_experiments(recipe)
    elif isinstance(options, dict):
        upgrade_options(options)


def check_schema(state: dict) -> None:
    """Reject implicit learning settings before attempting to load any weights."""
    schema = state.get("schema")
    if type(schema) is not int or schema not in (SCHEMA, LESSON_SCHEMA):
        raise ValueError(
            f"Expected a self-contained schema {SCHEMA} or {LESSON_SCHEMA} motion checkpoint. "
            "Use the original training revision to evaluate or resume older artifacts."
        )
    if schema == SCHEMA and state.keys() & LESSONS:
        raise ValueError("Schema 8 cannot restore curriculum state")

    saved = state.get("identity", {})
    try:
        if schema == LESSON_SCHEMA:
            _upgrade_controls(state, saved)
        elif "corpus_digest" not in saved and "task" in saved:
            _upgrade_pre_corpus(state, saved)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Incomplete schema {schema} motion checkpoint") from exc


def _upgrade_pre_corpus(state: dict, saved: dict) -> None:
    """Recover the original standalone archive settings from the saved task."""
    task = saved["task"]
    path = task["motion_path"]
    samplers = [task["sampler"]]
    if "sampler" in state:
        samplers.append(state["sampler"]["config"])
    if (
        not isinstance(path, str)
        or not path
        or state["config"]["workflow"].get("corpus")
        or any("clusters" in cfg or "failure_fraction" in cfg for cfg in samplers)
    ):
        raise ValueError("Missing schema 8 motion path or corpus identity")

    # The original resolver filled only a copy of the deployment. An explicit
    # path must agree with the task that actually loaded the motion.
    for gym in (saved["gym"], state["gym_config"]):
        options = gym["env"]["extensions"]["motion_tracking"]
        if options.setdefault("motion_path", path) != path:
            raise ValueError("Saved motion path differs from the task identity")
        # Only this historical asset moved. Keep the saved physics digest.
        robot = gym["robot"]
        if robot.get("fpath") == "LAFAN1G1/robot/g1_29dof_rev_1_0.urdf":
            robot["fpath"] = "UnitreeG1Motion/g1_29dof_rev_1_0.urdf"

    saved["corpus_digest"] = None
    for sampler in samplers:
        sampler.update(clusters=0, failure_fraction=0.0)


def _upgrade_task(saved: dict) -> dict:
    """Bind the optional actuator rule to the deployment identity used by reports."""
    task = saved.get("task", {})
    upgrade_options(task)
    if task.get(_LIMIT):
        saved.setdefault(_LIMIT, task[_LIMIT])
    return task


def _upgrade_controls(state: dict, saved: dict) -> None:
    """Keep the legacy limit in the deployment after evaluation disables practice."""
    flow = state.get("config", {}).get("workflow", {})
    _upgrade_saved_options(flow.get("task_options", {}))
    task = _upgrade_task(saved)
    limit = task.get(_LIMIT, 0)
    if saved.get(_LIMIT, 0) != limit:
        raise ValueError("Saved physical_setpoint_clip differs from the task identity")
    for gym in (state.get("gym_config"), saved.get("gym")):
        if not gym:
            continue
        options = gym["env"]["extensions"]["motion_tracking"]
        _upgrade_saved_options(options)
        if "task" in saved and options.get(_LIMIT, 0) != limit:
            raise ValueError(
                "Saved physical_setpoint_clip differs from the task identity"
            )

    # Earlier schema 9 writers repeated the actuator rule in the sampler.
    # Check agreement before passing a control-free identity to the sampler.
    course = state.get("course", {})
    identity = course.get("identity")
    if (
        isinstance(identity, tuple)
        and identity
        and isinstance(identity[0], dict)
        and _LIMIT in identity[0]
    ):
        cfg = identity[0].copy()
        if cfg.pop(_LIMIT) != limit:
            raise ValueError("Saved physical_setpoint_clip differs from the curriculum")
        course["identity"] = (cfg, *identity[1:])


def curriculum_identity(options: Mapping[str, Any]) -> dict[str, Any]:
    """Compare curriculum settings across schema 9's opt-in reset additions."""
    optional = (
        "risk_share",
        "rare_share",
        "velocity_share",
        "review_start",
        "refill_on_exam",
        "reset_previous_setpoint",
        _LIMIT,
    )
    result = {k: v for k, v in options.items() if k not in optional or v != 0}
    # Legacy schema 9 exams recorded review settings even though exams never used them.
    for key in ("reverse_share", "carry_slots", "carry_max_age"):
        if (
            result.get("kind") != "review"
            or not result.get(key)
            or key == "carry_max_age"
        ):
            result.pop(key, None)
    return result


_CONTROLS = (
    "velocity_feedforward",
    "setpoint_history",
    "critic_root_error",
    "critic_tracking_errors",
    "actor_body_errors",
    "reference_heading_preview",
    "imagined_contact_weight",
)


def active_controls(values: dict) -> dict:
    """An absent opt-in control and an explicitly disabled one are equivalent."""
    result = {k: v for k, v in values.items() if k not in _CONTROLS or v != 0}
    if not result.get("imagined_contact_weight"):
        result.pop("imagined_contact_height", None)
    return result


def _fixed_options(options: dict) -> bool:
    """Remove only deployment extensions with no effect in the fixed presets."""
    upgrade_options(options)
    if options.get("curriculum", {}).get("kind", "none") != "none":
        return False
    options.pop("curriculum", None)
    for name in (
        "compact_motion",
        _LIMIT,
        "masked_reset",
        "start_gap",
        "enable_self_collision",
        "randomize_friction_once",
    ):
        if options.pop(name, False):
            return False
    if "task" in options:
        options["task"] = active_controls(options["task"])
        if options["task"].keys() & set(_CONTROLS):
            return False
    return True


def _omit_learning_defaults(recipe: dict) -> bool:
    """Normalize optional learning fields for comparison and report schema 8 eligibility."""
    flow = recipe["workflow"]
    method = flow["method"]
    compatible = True
    for block, defaults in (
        (flow, dict(horizon_switch=0, late_horizon=0, late_batch=0)),
        (method, dict(adjoint_clip=0, action_adjoint_rms_clip=0)),
        (
            method["world_model"],
            dict(body_frame=False, contact_features=False, huber_delta=0, loss_decay=1),
        ),
        (
            method.get("muon", {}),
            dict(
                actor_momentum=0.95,
                world_momentum=0.95,
                actor_matrix_decay=0,
                normuon=False,
                critic=False,
                precondition=0,
            ),
        ),
        (method.get("symmetry", {}), dict(tie_critic=False, tie_world_model=False)),
        (method["ema"], dict(warmup=0, ramp_updates=0, final_decay=0)),
        (method["lr_schedule"].get("actor_multiplier", {}), dict(cosine=False)),
    ):
        _omit_defaults(block, **defaults)
        if block.keys() & defaults.keys():
            compatible = False
    return compatible


def _fixed_recipe(config: dict) -> bool:
    """Project a copy to the schema 8 vocabulary only for inactive extensions."""
    from .._components import MethodCfg

    flow = config["workflow"]
    method = flow["method"]
    if not _omit_learning_defaults(config):
        return False
    defaults = MethodCfg().to_dict()
    for key in ("bound_critic", "starts", "screen", "snapshots", "actor_cost"):
        if method.pop(key, defaults[key]) != defaults[key]:
            return False
    if method["lr_schedule"].pop("phases", None):
        return False
    policy = config.get("policy", {}).get("cfg", {})
    if policy.pop("near_frames", 0) or policy.pop("critic_bins", 0):
        return False
    for key in ("actor_geometry", "policy_cuda_graph"):
        flow.get("execution", {}).pop(key, None)
    return _fixed_options(flow.get("task_options", {}))


def fixed_identity(saved: dict) -> dict | None:
    """Return metadata understood by original fixed learners, or require schema 9."""
    result = deepcopy(saved)
    if result.pop(_LIMIT, 0):
        return None
    if "training" in result and not _fixed_recipe(result["training"]):
        return None
    if "observation" in result:
        result["observation"] = active_controls(result["observation"])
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


def _strip_inactive_experiments(recipe: dict) -> None:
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
    _upgrade_saved_options(flow.get("task_options", {}))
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
    result = deepcopy(saved)
    if saved.get("corpus_digest") is not None:
        # Compare archives by content. Both original locators remain on disk.
        result["task"].pop("motion_path", None)
        result["gym"]["env"]["extensions"]["motion_tracking"].pop("motion_path", None)
    if "observation" in saved:
        result["observation"] = active_controls(saved["observation"])
    task = _upgrade_task(result)
    if "task" in task:
        task["task"] = active_controls(task["task"])
    if not task.get("randomize_friction_once"):
        task.pop("randomize_friction_once", None)
    gym = result.get("gym")
    gym_options = gym["env"]["extensions"]["motion_tracking"] if gym else {}
    upgrade_options(gym_options)
    for options in (task, gym_options):
        _omit_defaults(options, physical_setpoint_clip=0)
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
        _strip_inactive_experiments(recipe)
        _omit_learning_defaults(recipe)
        method = recipe["workflow"]["method"]
        starts = method.get("starts", {})
        if not starts.get("deployment_share"):
            for key in ("deployment_burn", "deployment_worlds", "deployment_steps"):
                starts.pop(key, None)
        screen = method.get("screen", {})
        if not screen.get("near_threshold"):
            screen.pop("rotation", None)
        _omit_defaults(screen, prefix_steps=0, near_threshold=0)
    return result
