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


def _asset_cache_prefix(asset_name: str) -> str:
    from embodichain.data import get_data_class

    asset_cls = get_data_class(asset_name)
    if asset_cls is None:
        return asset_name
    return str(getattr(asset_cls, "cache_prefix", asset_cls.__name__))


def _extract_dir(asset_name: str, root: Path) -> Path:
    return root / "extract" / _asset_cache_prefix(asset_name)


def resolve_asset_subpath(subpath: str, *, root: Path, prepare: bool) -> Path:
    """Resolve an absolute path or ``AssetClass/relative/path`` inside ``root``."""
    candidate = Path(subpath).expanduser()
    if candidate.is_absolute():
        if candidate.exists():
            return candidate.resolve()
        raise FileNotFoundError(f"Scene asset path does not exist: {candidate}")
    parts = Path(subpath).parts
    if not parts:
        raise ValueError("Asset subpath cannot be empty.")
    asset_name = parts[0]
    rel = Path(*parts[1:]) if len(parts) > 1 else Path()
    expected = _extract_dir(asset_name, root) / rel
    if expected.exists():
        return expected.resolve()
    if not prepare:
        raise FileNotFoundError(
            f"Scene asset {subpath!r} is not cached under {root}. "
            "Run 'embodichain playground scene prepare <scene_id>' or omit --offline."
        )
    from embodichain.data import get_data_class

    asset_cls = get_data_class(asset_name)
    if asset_cls is None:
        raise FileNotFoundError(
            f"Unknown data asset {asset_name!r} while resolving {subpath!r}."
        )
    dataset = asset_cls(data_root=str(root))
    resolved = Path(dataset.extract_dir) / rel
    if not resolved.exists():
        raise FileNotFoundError(
            f"Prepared data asset {asset_name!r} did not contain {rel.as_posix()!r} "
            f"(checked {resolved})."
        )
    return resolved.resolve()


def status_for_data_assets(
    spec: SceneSpec, *, root: Path, required_subpaths: Mapping[str, str]
) -> SceneArtifactStatus:
    """Inspect local cache readiness for ``required_subpaths`` without downloading."""
    del spec
    missing: list[str] = []
    paths: dict[str, Path] = {}
    for key, subpath in required_subpaths.items():
        candidate = Path(subpath).expanduser()
        if candidate.is_absolute():
            if candidate.exists():
                paths[key] = candidate.resolve()
            else:
                missing.append(subpath)
            continue
        parts = Path(subpath).parts
        expected = (
            _extract_dir(parts[0], root) / Path(*parts[1:])
            if len(parts) > 1
            else _extract_dir(parts[0], root)
        )
        if expected.exists():
            paths[key] = expected.resolve()
        else:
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
    verts = np.asarray(loaded.vertices, dtype=np.float64) * scale_vec
    up = (
        "Y"
        if source_up == "auto" and path.suffix.lower() in {".glb", ".gltf"}
        else ("Z" if source_up == "auto" else source_up.upper())
    )
    if up == "Y":
        verts = verts[:, [0, 2, 1]] * np.array([1.0, -1.0, 1.0])
    faces = np.asarray(loaded.faces, dtype=np.int32)
    bmin = tuple(float(v) for v in verts.min(axis=0))
    bmax = tuple(float(v) for v in verts.max(axis=0))
    return verts.astype(np.float32), faces, bmin, bmax


def default_studio_lights() -> tuple[Any, ...]:
    """Return balanced studio key + fill lights for scene previews."""
    from embodichain.lab.sim.cfg import LightCfg

    return (
        LightCfg(
            uid="scene_key_light",
            light_type="sun",
            color=(0.98, 0.96, 0.92),
            intensity=2.1,
            direction=(-0.35, 0.45, -1.0),
        ),
        LightCfg(
            uid="scene_fill_light",
            light_type="point",
            color=(0.86, 0.91, 1.0),
            intensity=6.5,
            radius=14.0,
            init_pos=(1.8, -1.8, 2.4),
        ),
    )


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
