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

"""Construct packed environments and identify their physical deployment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .. import h1_motion  # Register the standalone model-based task.
from .._packed import PackedTrackingEnv
from ..motion_tracking import _deployment_options
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import build_env
from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config

__all__: list[str] = []


def make_env(
    num_envs: int,
    *,
    motion: Path | None = None,
    clips: list[str] | None = None,
    seed: int = 0,
    evaluation: bool = False,
    gym_config: str,
    observation: dict | None = None,
) -> PackedTrackingEnv:
    """Load the same deployment in the training and independent evaluation workers."""
    config = load_config(gym_config)
    if num_envs < 1:
        raise ValueError("Expected a positive environment count")
    options = _deployment_options(config, "packed")
    if clips is not None:
        options["clips"] = clips
    if motion is not None:
        options["motion_path"] = str(motion.expanduser().resolve())
    if observation is not None:
        options.update(observation)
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
    return dict(
        physics=digest.hexdigest(),
        motion=e.motion.content_digest,
        joints=e.names,
        rest=e.rest.tolist(),
        scale=e.scale.tolist(),
        step_dt=e.step_dt,
        solver_steps=e.solver_steps,
        observation=dict(
            reference_displacement=e.task.reference_displacement,
            future_offsets=e.task.cfg.future_offsets,
            align_body_velocity_heading=e.task.cfg.align_body_velocity_heading,
        ),
    )
