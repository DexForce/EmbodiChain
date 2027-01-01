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

"""Shared rollout, recording and score reduction for physical evaluations."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import os
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from embodichain.extensions.models.dynamics.rwm import (
        KinematicWorldModel,
        TransitionReplay,
    )
    from ..motion_tracking import MotionTrackingEnv

__all__: list[str] = []


@torch.no_grad()
def rollout(
    actor: Callable,
    observe: Callable,
    advance: Callable,
    active: torch.Tensor,
    horizon: int,
    *,
    check_every: int = 1,
) -> torch.Tensor:
    """Run from the supplied clip starts. A stopped row can never rejoin a clip.

    Count only transitions through the first terminal successor.
    """
    for step in range(1, horizon + 1):
        if (step - 1) % check_every == 0 and not bool(active.any()):
            break
        action = actor(observe())
        active = active & advance(step, action, active)
    return active


def record_trajectory(
    path: Path,
    env: Any,
    state: np.ndarray,
    reference: np.ndarray,
    active: np.ndarray,
) -> None:
    """Record a contiguous prefix per clip with its explicit reference frame origin."""
    np.savez_compressed(
        path,
        profile=env.profile_key,
        first_frame=0,
        state=state,
        reference=reference,
        active=active,
        dt=env.step_dt,
        names=env.motion.names,
        joint_names=env.names,
        tracked_link_names=env.profile.tracked_links,
    )


def load_scored_checkpoint(
    path: Path, load: Callable[[Path], dict]
) -> tuple[dict, str]:
    """Map and fingerprint the same checkpoint while training replaces latest.pt."""
    with path.open("rb") as stream:
        # torch.load(mmap=True) requires a path. Pin the open inode on Linux
        # and reject a concurrent replacement elsewhere before scoring.
        pinned = Path(f"/proc/self/fd/{stream.fileno()}")
        source = pinned if pinned.is_file() else path
        state = load(source)
        if not os.path.samestat(os.fstat(stream.fileno()), source.stat()):
            raise ValueError("Checkpoint changed while loading. Use a fixed snapshot.")
        return state, hashlib.file_digest(stream, "sha256").hexdigest()


def load_policy(env: Any, weights: dict) -> torch.nn.Module:
    """Validate the policy inputs and actions used for inference and strictly load all weights."""
    from embodichain.extensions.models.policy.motion_tracking import (
        MotionTrackingPolicy,
        MotionTrackingPolicyCfg,
    )

    cfg = MotionTrackingPolicyCfg(**weights["_extra_state"])
    if (
        cfg.history_dim + cfg.goal_dim + cfg.body_dim
        != env.single_observation_space["policy"].shape[-1]
        or cfg.action_dim != env.single_action_space.shape[-1]
    ):
        raise ValueError(
            "Policy observation or action dimensions differ from the deployment"
        )
    net = MotionTrackingPolicy(cfg, device=env.device)
    net.load_state_dict(weights, strict=True)
    return net.eval()


def load_prediction(
    env: MotionTrackingEnv, saved: dict, *, collect_steps: int, seed: int
) -> tuple[KinematicWorldModel, torch.nn.Module, TransitionReplay]:
    """Restore the frozen networks with a fresh, evaluation-sized measurement buffer."""
    from .._world import build_model, build_replay

    model = build_model(env, saved["config"]["workflow"]["method"]["world_model"])
    model.load_state_dict(saved["model"]["model"])
    policy = load_policy(env, saved["policy"])
    replay = build_replay(
        env, model, capacity=collect_steps, seed=seed, record_actions=True
    )
    return model.eval(), policy, replay
