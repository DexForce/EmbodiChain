# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Rigid image fitting with separate, explicitly selected visual application.

Backward-compatible re-export of :mod:`gs_world.rendering.pose_fit`.
"""

from __future__ import annotations

from gs_world.rendering.pose_fit import (
    PoseEstimate,
    VisualPoseApplicationError,
    VisualPoseReceipt,
    apply_visual_poses,
    fit_object_pose,
    fit_object_poses_batched,
)

__all__ = [
    "PoseEstimate",
    "VisualPoseReceipt",
    "VisualPoseApplicationError",
    "fit_object_pose",
    "fit_object_poses_batched",
    "apply_visual_poses",
]
