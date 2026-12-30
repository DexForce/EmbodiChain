# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Engine-independent GS-World contracts."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .protocols import (
    FieldDecoder,
    JointFeedback,
    Motion,
    Physics,
    PinholeViews,
    Renderer,
    StateDecoder,
    StateFrame,
)

__all__ = [
    "FieldDecoder",
    "JointFeedback",
    "Motion",
    "Physics",
    "PinholeViews",
    "Renderer",
    "StateDecoder",
    "StateFrame",
    "GaussianTarget",
    "GaussianViews",
    "GaussianRenderState",
    "GaussianImages",
    "GaussianRenderer",
    "GaussianPointTable",
    "GaussianPointState",
    "TensorGaussianRenderer",
    "SceneToPointConverter",
    "PoseEstimate",
    "fit_object_pose",
    "apply_visual_poses",
]

_MODULES = {
    "GaussianTarget": "gaussian_types",
    "GaussianViews": "gaussian_types",
    "GaussianRenderState": "gaussian_types",
    "GaussianImages": "gaussian_types",
    "GaussianRenderer": "gaussian",
    "GaussianPointTable": "tensor",
    "GaussianPointState": "tensor",
    "TensorGaussianRenderer": "tensor",
    "SceneToPointConverter": "conversion",
    "PoseEstimate": "pose_fit",
    "fit_object_pose": "pose_fit",
    "apply_visual_poses": "pose_fit",
}


def __getattr__(name: str) -> Any:
    """Load value types/adapters lazily; constructors own backend initialization."""
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module(f"{__name__}.{_MODULES[name]}"), name)
    globals()[name] = value
    return value
