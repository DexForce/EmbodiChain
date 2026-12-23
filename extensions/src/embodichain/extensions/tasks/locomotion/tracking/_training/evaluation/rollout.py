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
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .drift import summarize_drift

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

    Managed scenes measure the last usable successor before auto-reset. Packed
    scenes freeze each row on failure. Each driver owns just that transition
    and its statistics. Polling packed rows by group avoids a host sync per tick.
    """
    for step in range(1, horizon + 1):
        if (step - 1) % check_every == 0 and not bool(active.any()):
            break
        action = actor(observe())
        active = active & advance(step, action, active)
    return active


def summary(
    rows: list[dict],
    *,
    complete: list[bool],
    roots: list[float | None],
    coverage: list[float],
    invalid: int,
) -> dict:
    """Reduce clip metrics using each recording format's original frame convention."""
    return dict(
        clips=len(rows),
        complete=sum(complete),
        complete_under_50cm=sum(
            done and root is not None and root <= 0.5
            for done, root in zip(complete, roots, strict=True)
        ),
        coverage=float(np.mean(coverage)),
        reward=sum(r["normalized_return"] for r in rows) / len(rows),
        invalid=invalid,
        **summarize_drift(rows),
    )


def record_trajectory(
    path: Path,
    env: Any,
    state: np.ndarray,
    reference: np.ndarray,
    active: np.ndarray,
    *,
    first_frame: int,
) -> None:
    """Record a contiguous prefix per clip with its explicit reference frame origin."""
    np.savez_compressed(
        path,
        profile=env.profile_key,
        first_frame=first_frame,
        state=state,
        reference=reference,
        active=active,
        dt=env.step_dt,
        names=env.motion.names,
        joint_names=env.names,
        tracked_link_names=env.profile.tracked_links,
    )


def load_policy(env: Any, weights: dict) -> torch.nn.Module:
    """Build against the actual observation spaces and strictly load the actor and critic."""
    from embodichain.extensions.models.policy.motion_tracking import (
        MotionTrackingPolicy,
    )

    net = MotionTrackingPolicy.from_config(
        {"cfg": weights["_extra_state"]},
        obs_space=env.single_observation_space,
        action_space=env.single_action_space,
        device=env.device,
    )
    net.load_state_dict(weights, strict=True)
    net.actor.cfg.amp_bfloat16 = False
    return net.eval()
