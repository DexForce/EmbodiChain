# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared data-cache asset resolution and mesh loading utilities for scene prefabs."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from embodichain.lab.sim.scene.provider import (
    PreparedSceneArtifacts,
    SceneArtifactStatus,
)
from embodichain.scene_registry import SceneSpec

__all__ = [
    "camera_pair",
    "data_root",
    "default_studio_lights",
    "load_zup_mesh",
    "prepare_data_assets",
    "resolve_asset_subpath",
    "status_for_data_assets",
]


def data_root(options_root: Path | None) -> Path:
    """Resolve the active EmbodiChain data cache root."""
    from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT

    if options_root is not None:
        return Path(options_root).expanduser().resolve()
    return Path(EMBODICHAIN_DEFAULT_DATA_ROOT).expanduser().resolve()


def resolve_asset_subpath(subpath: str, *, root: Path, prepare: bool) -> Path:
    """Resolve an absolute path or ``AssetClass/relative/path`` inside ``root``."""
    from embodichain.data.dataset import _resolve_data_subpath

    return _resolve_data_subpath(subpath, data_root=root, download=prepare)


def status_for_data_assets(
    spec: SceneSpec, *, root: Path, required_subpaths: Mapping[str, str]
) -> SceneArtifactStatus:
    """Inspect local cache readiness for ``required_subpaths`` without downloading."""
    del spec
    missing: list[str] = []
    paths: dict[str, Path] = {}
    for key, subpath in required_subpaths.items():
        try:
            paths[key] = resolve_asset_subpath(subpath, root=root, prepare=False)
        except FileNotFoundError:
            missing.append(subpath)
    return SceneArtifactStatus(
        ready=not missing,
        data_root=root,
        missing=tuple(missing),
        paths=paths,
    )


def prepare_data_assets(
    spec: SceneSpec,
    *,
    root: Path,
    required_subpaths: Mapping[str, str],
    offline: bool,
    extra_metadata: Mapping[str, Any] | None = None,
) -> PreparedSceneArtifacts:
    """Resolve and optionally download all required scene data assets."""
    resolved: dict[str, Path] = {}
    for key, subpath in required_subpaths.items():
        resolved[key] = resolve_asset_subpath(subpath, root=root, prepare=not offline)
    metadata: dict[str, Any] = {"scene_id": spec.scene_id}
    if extra_metadata:
        metadata.update(extra_metadata)
    return PreparedSceneArtifacts(data_root=root, paths=resolved, metadata=metadata)


def load_zup_mesh(
    path: Path,
    *,
    scale: float | tuple[float, float, float] = 1.0,
    source_up: str = "auto",
) -> tuple[Any, Any, tuple[float, float, float], tuple[float, float, float]]:
    """Load a mesh as Z-up ``(vertices_f32, faces_i32, bmin, bmax)``.

    Args:
        path: Local mesh path (``.glb``, ``.obj``, ``.ply``).
        scale: Uniform or per-axis scale factor applied before bounds.
        source_up: ``"Y"``, ``"Z"``, or ``"auto"`` (treats ``.glb``/``.gltf`` as Y-up).
    """
    import numpy as np
    import trimesh

    loaded = trimesh.load(path, force="mesh")
    if isinstance(scale, (int, float)):
        scale_vec = np.array([float(scale)] * 3, dtype=np.float64)
    else:
        scale_vec = np.asarray(scale, dtype=np.float64)
    verts = np.asarray(loaded.vertices, dtype=np.float64)
    up = (
        "Y"
        if source_up == "auto" and path.suffix.lower() in {".glb", ".gltf"}
        else ("Z" if source_up == "auto" else source_up.upper())
    )
    if up == "Y":
        verts = verts[:, [0, 2, 1]] * np.array([1.0, -1.0, 1.0])
    verts = verts * scale_vec
    faces = np.asarray(loaded.faces, dtype=np.int32)
    bmin = tuple(float(v) for v in verts.min(axis=0))
    bmax = tuple(float(v) for v in verts.max(axis=0))
    return verts.astype(np.float32), faces, bmin, bmax


def default_studio_lights() -> tuple[Any, ...]:
    """Return balanced studio key + fill lights delegated to core scene defaults."""
    from embodichain.lab.sim.scene.providers import default_scene_lights

    return default_scene_lights()


def camera_pair(
    spec: SceneSpec,
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """Extract optional default preview camera eye/target from ``spec.provider_config``."""
    eye = spec.provider_config.get("camera_eye")
    target = spec.provider_config.get("camera_target")
    if (
        isinstance(eye, (list, tuple))
        and len(eye) == 3
        and isinstance(target, (list, tuple))
        and len(target) == 3
    ):
        return (
            (float(eye[0]), float(eye[1]), float(eye[2])),
            (float(target[0]), float(target[1]), float(target[2])),
        )
    return None
