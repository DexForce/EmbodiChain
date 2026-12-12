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
"""Scene-owned resources and completed-layer readback for DexSim captures."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

__all__ = [
    "create_capture_scene",
    "load_gaussian_instances",
    "create_grouped_cameras",
    "read_camera_layers",
]


def create_capture_scene(world: Any, replicas: int = 1) -> tuple[Any, list[str]]:
    """Create one Scene owner, optionally retaining the replicated-arena workload.

    Args:
        world: Live manually updated World, owned by the caller.
        replicas: Number of coincident isolated arenas; one uses the default.

    Returns:
        The owning Scene and ordered arena names for resource creation.
    """
    from dexsim import spawn

    builder = spawn.SceneBuilder(world)
    names = ["default"]
    if replicas > 1:
        builder.replicate(replicas, name_format="capture_{i:03d}")
        names = [f"capture_{index:03d}" for index in range(replicas)]
    scene = builder.finalize()
    scene.set_environment_light_emission([0.0, 0.0, 0.0])
    scene.set_environment_light_intensity(0.0)
    return scene, names


def load_gaussian_instances(
    scene: Any,
    arenas: Sequence[str],
    source_path: Path,
    pose: np.ndarray,
    *,
    lod_path: Path | None = None,
) -> list[Any]:
    """Load a resource once and clone it through its Scene owner.

    Args:
        scene: Scene returned by ``create_capture_scene``.
        arenas: Ordered destination arena names.
        source_path: Original PLY/GSQ capture; never copied or rebaked here.
        pose: Shared asset-to-world matrix.
        lod_path: Optional prebuilt dynamic hierarchy.

    Returns:
        Ordered live handles using the public cloning contract.
    """
    from dexsim import spawn

    source = scene.add_gaussian_splat(
        spawn.GaussianSplatDesc(
            "capture_source",
            str(source_path),
            lod_path=str(lod_path) if lod_path is not None else None,
            lod_enabled=lod_path is not None,
            pose=pose,
            per_env=False,
        ),
        arena_name=arenas[0],
    )
    instances = [source]
    for index, arena in enumerate(arenas[1:], 1):
        clone = scene.clone_gaussian_splat(
            source.path, new_name=f"capture_clone_{index:03d}", arena_name=arena
        )
        if clone.get_resource_id() != source.get_resource_id():
            raise RuntimeError("Gaussian clone duplicated immutable GPU residency")
        clone.set_world_pose(pose)
        instances.append(clone)
    return instances


def create_grouped_cameras(
    scene: Any,
    descriptors: Sequence[Any],
    arena_names: Sequence[str],
    *,
    name: str = "capture_group",
) -> tuple[Any, list[Any]]:
    """Create a public camera group and its Scene-owned member cameras.

    Args:
        scene: Live Scene owner.
        descriptors: Ordered public ``CameraDesc`` values with matching layouts.
        arena_names: One destination arena for each camera.
        name: Target name within the Scene.

    Returns:
        The group handle and its cameras in layer order.
    """
    first = descriptors[0]
    group = scene.create_camera_group(
        name,
        first.width,
        first.height,
        len(descriptors),
        headless=first.headless,
        view_flags=first.view_flags,
    )
    cameras = list(
        scene.add_cameras(descriptors, arena_names=arena_names, camera_groups=group)
    )
    for camera in cameras:
        camera.open_camera()
    return group, cameras


def read_camera_layers(
    cameras: Sequence[Any], method: str = "get_rgb_map"
) -> np.ndarray:
    """Copy completed group layers through public cameras, without rendering.

    Args:
        cameras: Cameras in the native target's layer order.
        method: Public attachment getter on ``SpawnedCamera``.

    Returns:
        A CPU-owned batch. Readback is deliberately outside benchmark timing.
    """
    return np.stack(
        [np.array(getattr(camera, method)(), copy=True) for camera in cameras]
    )
