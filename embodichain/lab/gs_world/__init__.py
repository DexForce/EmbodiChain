# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Engine-independent GS-World contracts and EmbodiChain adapters."""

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
    VisualPoseApplier,
)

__all__ = [
    "FieldDecoder",
    "JointFeedback",
    "Motion",
    "Physics",
    "PinholeViews",
    "CameraViews",
    "RenderOptions",
    "DifferentiableDenoiser",
    "Renderer",
    "StateDecoder",
    "StateFrame",
    "VisualPoseApplier",
    "GaussianTarget",
    "GaussianViews",
    "GaussianRenderState",
    "GaussianImages",
    "RenderImages",
    "RenderCapabilities",
    "GaussianRenderer",
    "GaussianPointTable",
    "GaussianPointState",
    "BatchedGaussianPointState",
    "TensorGaussianRenderer",
    "SceneToPointConverter",
    "PointTableBuilder",
    "PoseEstimate",
    "fit_object_pose",
    "fit_object_poses_batched",
    "apply_visual_poses",
    "create_renderer",
    "create_point_renderer",
    "SceneBundle",
    "LoadedSceneBundle",
    "load_scene_bundle",
    "export_world_state",
    "WorldState",
    "RigidBodyState",
    "ArticulationState",
    "DeformableEntityState",
    "LightState",
    "MeshRenderState",
    "HybridRenderState",
]

_LOCAL_MODULES: dict[str, str] = {
    "CameraViews": "protocols",
    "RenderOptions": "protocols",
    "DifferentiableDenoiser": "protocols",
    "GaussianTarget": "gaussian_types",
    "GaussianViews": "gaussian_types",
    "GaussianRenderState": "gaussian_types",
    "GaussianImages": "gaussian_types",
    "RenderImages": "gaussian_types",
    "RenderCapabilities": "gaussian_types",
    "GaussianRenderer": "gaussian",
    "GaussianPointTable": "gaussian_types",
    "GaussianPointState": "gaussian_types",
    "BatchedGaussianPointState": "gaussian_types",
    "TensorGaussianRenderer": "tensor",
    "SceneToPointConverter": "conversion",
    "PoseEstimate": "pose_fit",
    "fit_object_pose": "pose_fit",
    "fit_object_poses_batched": "pose_fit",
    "apply_visual_poses": "pose_fit",
    "LoadedSceneBundle": "scene_ingest",
    "load_scene_bundle": "scene_ingest",
    "export_world_state": "scene_ingest",
}

_EXTERNAL_MODULES: dict[str, str] = {
    "PointTableBuilder": "gs_world.rendering.point_builder",
    "create_renderer": "gs_world.registry",
    "create_point_renderer": "gs_world.registry",
    "SceneBundle": "gs_world.scene",
    "WorldState": "gs_world.physics.state",
    "RigidBodyState": "gs_world.physics.state",
    "ArticulationState": "gs_world.physics.state",
    "DeformableEntityState": "gs_world.physics.state",
    "LightState": "gs_world.physics.state",
    "MeshRenderState": "gs_world.rendering.mesh_types",
    "HybridRenderState": "gs_world.rendering.mesh_types",
}


def __getattr__(name: str) -> Any:
    """Load value types/adapters lazily; constructors own backend initialization."""
    local_mod = _LOCAL_MODULES.get(name)
    if local_mod is not None:
        value = getattr(import_module(f"{__name__}.{local_mod}"), name)
        globals()[name] = value
        return value
    ext_mod = _EXTERNAL_MODULES.get(name)
    if ext_mod is not None:
        value = getattr(import_module(ext_mod), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
