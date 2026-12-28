# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Identify the actual deployment when saving and verifying a policy."""

from __future__ import annotations

import hashlib
from xml.etree import ElementTree as ET
from typing import TYPE_CHECKING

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
