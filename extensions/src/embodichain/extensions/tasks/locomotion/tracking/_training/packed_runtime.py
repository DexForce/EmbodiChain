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

"""Packed environment construction, artifact identity and policy loading."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from embodichain.extensions.models.policy.motion_tracking import MotionTrackingPolicy
from embodichain.extensions.tasks.locomotion.tracking._task import MotionTrackingCfg
from .. import h1_motion  # Register the legacy environment ID.
from .._packed import (
    PackedTrackingEnv,
    _state,
)
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import build_env
from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config

__all__: list[str] = []

CONFIG = "embodichain/extensions/tasks/configs/tasks/locomotion/tracking/h1_motion"


def make_env(
    num_envs: int,
    *,
    motion: Path | None = None,
    clips: list[str] | None = None,
    seed: int = 0,
    evaluation: bool = False,
    gym_config: str = CONFIG + "/env.dexuni.yaml",
) -> PackedTrackingEnv:
    """Load the same deployment in the training and independent evaluation workers."""
    config = load_config(gym_config)
    if (
        config["id"] not in ("DexForceH1MotionRL-v1", "MotionTrackingRL-v1")
        or num_envs < 1
    ):
        raise ValueError("Expected a positive batch and a packed motion task")
    options = config["env"]["extensions"]["motion_tracking"]
    if clips is not None:
        options["clips"] = clips
    if motion is not None:
        options["motion_path"] = str(motion.expanduser().resolve())
    if evaluation:
        options.update(
            reset_noise=False, observation_noise=False, adaptive_sampling=False
        )
    config["num_envs"] = num_envs
    cfg = config_to_cfg(config)
    cfg.seed = seed
    return build_env(config["id"], base_env_cfg=cfg)


def anchors(e: PackedTrackingEnv) -> list[tuple[int, int]]:
    """Return applicable hard starts in local frame numbers for this clip layout."""
    if not e.profile.anchors:
        return []
    bank = json.loads(resolve_config_path(e.profile.anchors).read_text())
    return [
        (i, f)
        for i, (key, n) in enumerate(
            zip(e.motion.names, e.motion.lengths.tolist(), strict=True)
        )
        if key in bank and n == bank[key]["length"]
        for f in bank[key]["frames"]
    ]


_REFERENCE_GOAL = "reference_displacement_v1"
_DEFAULT_OFFSETS = MotionTrackingCfg().future_offsets


def reference_displacement(saved: dict) -> bool:
    """Untagged H1 checkpoints used the measured torso position."""
    mode = saved.get("actor_goal")
    if mode not in (None, _REFERENCE_GOAL):
        raise ValueError(f"Unknown H1 actor goal: {mode!r}")
    return mode == _REFERENCE_GOAL


def identity(e: PackedTrackingEnv) -> dict:
    """Bind artifacts to motion content, ordered joints, actuator and geometry arrays."""
    digest = hashlib.sha256()
    for field in (
        "geom_type",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_bodyid",
        "geom_contype",
        "geom_conaffinity",
        "geom_condim",
        "geom_friction",
        "geom_solref",
        "geom_solimp",
        "geom_margin",
        "geom_gap",
        "exclude_signature",
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "body_pos",
        "body_quat",
        "jnt_range",
        "jnt_axis",
        "dof_armature",
        "dof_damping",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_trnid",
        "jnt_actfrcrange",
    ):
        digest.update(getattr(e.model, field).tobytes())
    result = dict(
        physics=digest.hexdigest(),
        motion=e.motion.content_digest,
        joints=e.names,
        rest=e.rest.tolist(),
        scale=e.scale.tolist(),
        step_dt=e.step_dt,
    )
    # Preserve existing identities when the new switches are at their defaults.
    if e.solver_steps != 4:
        result["solver_steps"] = e.solver_steps
    if e.task.reference_displacement:
        result["actor_goal"] = _REFERENCE_GOAL
    if e.task.cfg.future_offsets != _DEFAULT_OFFSETS:
        result["future_offsets"] = e.task.cfg.future_offsets
    if e.task.cfg.align_body_velocity_heading:
        result["align_body_velocity_heading"] = True
    return result


def load_policy(e: PackedTrackingEnv, path: Path | dict) -> MotionTrackingPolicy:
    """Accept a policy snapshot or a complete H1 training checkpoint."""
    ck = (
        path
        if isinstance(path, dict)
        else torch.load(path, map_location="cpu", weights_only=True)
    )
    state = dict(ck["policy"])
    # Older stochastic snapshots still replay through the mean actor.
    state.pop("log_std", None)
    saved = ck.get("h1", {})
    use_reference = reference_displacement(saved)
    offsets = tuple(saved.get("future_offsets", _DEFAULT_OFFSETS))
    align = saved.get("align_body_velocity_heading", False)
    current = identity(e)
    for field in ("actor_goal", "future_offsets", "align_body_velocity_heading"):
        current.pop(field, None)
    # Evaluation may intentionally select a subset or a new reference archive.
    if saved.get("solver_steps", 4) != e.solver_steps:
        raise ValueError("Checkpoint solver integration cadence differs")
    if "h1" in ck:
        if any(saved.get(key) != v for key, v in current.items() if key != "motion"):
            raise ValueError("Checkpoint and H1 physical or control identities differ")
    else:
        legacy = ck.get("physics", ck.get("meta", {}).get("world", {}))
        if legacy.get("sha256") != current["physics"]:
            raise ValueError("Missing or incompatible H1 physical model identity")
    if (
        e.task.reference_displacement,
        e.task.cfg.future_offsets,
        e.task.cfg.align_body_velocity_heading,
    ) != (use_reference, offsets, align):
        options = e.options.replace(
            reference_displacement=use_reference,
            future_offsets=offsets,
            align_body_velocity_heading=align,
        )
        cfg = options.tracking_cfg()
        e.options = options
        e.task.reference_displacement = use_reference
        e._tracking_cfg = e.task.cfg = cfg
        e.task.future_offsets = torch.tensor(
            cfg.future_offsets, dtype=torch.long, device=e.device
        )
        e.obs = e.observe(_state(e.x), e.frame, e.history)
        # Gym caches spaces from the first observation. A saved preview can
        # change the width, including when reusing a scene for a second policy.
        e._init_raw_obs = e.obs
        for key in (
            "single_observation_space",
            "observation_space",
            "flattened_observation_space",
        ):
            e.__dict__.pop(key, None)
    net = MotionTrackingPolicy.from_config(
        {"cfg": state["_extra_state"]},
        obs_space=e.single_observation_space,
        action_space=e.single_action_space,
        device=e.device,
    )
    net.load_state_dict(state, strict=True)
    net.actor.cfg.amp_bfloat16 = False
    return net.eval()
