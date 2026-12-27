# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Policy-free scene provider protocols, build contracts, and GenSim export helpers.

This module intentionally avoids importing ``embodichain.lab.policy`` or
``embodichain.extensions`` so both Gym environments, Expansion Engine hosts,
and Playground sessions can consume registered scenes without circular imports.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from embodichain.scene_registry import SceneRegionSpec, SceneSpec

if TYPE_CHECKING:
    from embodichain.lab.sim.cfg import LightCfg, UsdImportCfg
    from embodichain.lab.sim.scene import SceneFragment, SceneRecipe
    from embodichain.lab.sim.scene.expansion import (
        FixedSceneCandidateSource,
        SceneLayoutInput,
        SceneRandomizationPolicyCfg,
    )

__all__ = [
    "ExpandableSceneProvider",
    "GenSimEditableSceneProvider",
    "PreparedSceneArtifacts",
    "ProceduralSceneProvider",
    "SceneArtifactStatus",
    "SceneBuildOptions",
    "SceneBuildResult",
    "SceneProvider",
    "SceneTerrainData",
    "apply_scene_entity_filters",
    "clear_scene_provider_cache",
    "export_fragment_to_gensim",
    "resolve_scene_provider",
]


@dataclass(frozen=True, slots=True)
class SceneArtifactStatus:
    """Offline cache readiness report for one scene specification."""

    ready: bool
    data_root: Path
    missing: tuple[str, ...] = ()
    paths: Mapping[str, Path] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize into JSON-compatible primitives."""
        return {
            "ready": self.ready,
            "data_root": str(self.data_root),
            "missing": list(self.missing),
            "paths": {key: str(val) for key, val in self.paths.items()},
        }


@dataclass(frozen=True, slots=True)
class PreparedSceneArtifacts:
    """Verified local files materialized by a scene provider."""

    data_root: Path
    paths: Mapping[str, Path] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize into JSON-compatible primitives."""
        return {
            "data_root": str(self.data_root),
            "paths": {key: str(val) for key, val in self.paths.items()},
            "metadata": deepcopy(dict(self.metadata)),
        }


@dataclass(frozen=True)
class SceneBuildOptions:
    """Policy-free build options shared by Playground, Gym, Expansion, and GenSim."""

    physics_backend: str | None = None
    seed: int | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    include_presentation: bool = False
    presentation_pack: str | None = None
    needs_rendering: bool = False
    exclude_uids: tuple[str, ...] = ()
    entity_overrides: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    num_envs: int = 1

    @property
    def presentation(self) -> bool:
        """Alias for :attr:`include_presentation` for backward compatibility."""
        return self.include_presentation

    @property
    def use_presentation(self) -> bool:
        """Alias for :attr:`include_presentation`."""
        return self.include_presentation

    @property
    def scene_overrides(self) -> Mapping[str, Any]:
        """Alias for :attr:`params` for backward compatibility."""
        return self.params


@dataclass(frozen=True)
class SceneTerrainData:
    """Explicit collision mesh and curriculum tile origins for locomotion scenes."""

    vertices: Any
    triangles: Any
    origins: Any
    terrain_types: tuple[str, ...] = ()
    tile_size_m: float = 8.0
    heightfield: Any | None = None


@dataclass(frozen=True)
class SceneBuildResult:
    """Concrete Lab declarations returned by a scene provider before preparation."""

    usd_cfg: UsdImportCfg | None = None
    fragment: SceneFragment | None = None
    presentation_fragment: SceneFragment | None = None
    recipe: SceneRecipe | None = None
    lights: tuple[LightCfg, ...] = ()
    camera_eye_target: (
        tuple[tuple[float, float, float], tuple[float, float, float]] | None
    ) = None
    terrain_data: SceneTerrainData | None = None
    regions: Mapping[str, SceneRegionSpec] = field(default_factory=dict)
    fingerprint: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class SceneProvider(Protocol):
    """Lazy runtime provider protocol for registered reusable scenes."""

    def artifact_status(
        self, spec: SceneSpec, *, data_root: Path | None = None
    ) -> SceneArtifactStatus: ...

    def prepare(
        self,
        spec: SceneSpec,
        *,
        data_root: Path | None = None,
        offline: bool = False,
    ) -> PreparedSceneArtifacts: ...

    def build_scene(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: Any,
    ) -> SceneBuildResult: ...


@runtime_checkable
class ProceduralSceneProvider(SceneProvider, Protocol):
    """Optional capability for scenes exposing reusable :class:`SceneRecipe` builders."""

    def build_recipe(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
    ) -> SceneRecipe | None: ...


@runtime_checkable
class ExpandableSceneProvider(SceneProvider, Protocol):
    """Optional capability for scenes exposing ExpansionEngine layout inputs & sources."""

    def export_layout_input(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
        preset_id: str | None = None,
    ) -> tuple[SceneLayoutInput, SceneRandomizationPolicyCfg]: ...

    def build_expansion_source(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
        preset_id: str | None = None,
        seed: int = 0,
        candidate_count: int = 16,
    ) -> FixedSceneCandidateSource: ...


@runtime_checkable
class GenSimEditableSceneProvider(SceneProvider, Protocol):
    """Optional capability for scenes that export an editable GenSim ``scene_export/``."""

    def export_editable_gensim(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
        output_dir: Path,
    ) -> Path: ...


_PROVIDER_LOCK = RLock()
_PROVIDER_CACHE: dict[str, SceneProvider] = {}


def clear_scene_provider_cache() -> None:
    """Clear the cached scene provider instances."""
    with _PROVIDER_LOCK:
        _PROVIDER_CACHE.clear()


def resolve_scene_provider(spec: SceneSpec) -> SceneProvider:
    """Lazily import and instantiate the :class:`SceneProvider` for ``spec``."""
    target = spec.provider_path
    with _PROVIDER_LOCK:
        cached = _PROVIDER_CACHE.get(target)
        if cached is not None:
            return cached

    module_name, sep, symbol_name = target.partition(":")
    if not sep or not module_name or not symbol_name:
        raise ValueError(
            f"Invalid scene provider_path {target!r}; expected 'module:Class'."
        )
    module = import_module(module_name)
    symbol = getattr(module, symbol_name, None)
    if symbol is None:
        raise ImportError(
            f"Scene provider symbol {symbol_name!r} not found in {module_name!r}."
        )
    provider = symbol() if isinstance(symbol, type) else symbol
    if not isinstance(provider, SceneProvider):
        raise TypeError(
            f"Resolved scene provider {target!r} does not implement SceneProvider."
        )
    with _PROVIDER_LOCK:
        _PROVIDER_CACHE[target] = provider
    return provider


def apply_scene_entity_filters(
    fragment: SceneFragment,
    *,
    exclude_uids: Sequence[str] = (),
    entity_overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> SceneFragment:
    """Return a copy of ``fragment`` with explicit UID exclusions and field overrides.

    Args:
        fragment: Source :class:`SceneFragment`.
        exclude_uids: Entity UIDs to omit from the returned fragment.
        entity_overrides: Optional mapping ``uid -> {field: value}`` applied
            after exclusions. Unknown UIDs fail closed with ``ValueError``.

    Returns:
        Filtered and overridden :class:`SceneFragment` preserving anchors.
    """
    from embodichain.lab.sim.cfg import RigidBodyPhysicsCfg
    from embodichain.lab.sim.scene import SceneFragment as _SceneFragment

    excluded = set(exclude_uids)
    overrides = dict(entity_overrides or {})
    present_uids = {cfg.uid for cfg in fragment.entities}
    unknown_excluded = sorted(excluded - present_uids)
    if unknown_excluded:
        raise ValueError(
            f"exclude_uids contains unknown scene entities: {unknown_excluded}. "
            f"Available UIDs: {sorted(present_uids)}."
        )
    unknown_overrides = sorted(set(overrides) - (present_uids - excluded))
    if unknown_overrides:
        raise ValueError(
            f"entity_overrides references unknown or excluded entities: {unknown_overrides}."
        )

    kept = []
    for cfg in fragment.entities:
        if cfg.uid in excluded:
            continue
        cloned = deepcopy(cfg)
        patch = overrides.get(cfg.uid)
        if patch:
            for key, val in patch.items():
                if key == "attrs" and isinstance(val, Mapping):
                    base = (
                        cloned.attrs.to_dict()
                        if hasattr(cloned.attrs, "to_dict")
                        else {}
                    )
                    merged = deepcopy(base)
                    for sub_k, sub_v in val.items():
                        if isinstance(sub_v, Mapping) and isinstance(
                            merged.get(sub_k), dict
                        ):
                            merged[sub_k].update(sub_v)
                        else:
                            merged[sub_k] = deepcopy(sub_v)
                    cloned.attrs = RigidBodyPhysicsCfg.from_dict(merged)
                elif key in {"init_pos", "init_rot"}:
                    setattr(cloned, key, tuple(float(v) for v in val))
                    if hasattr(cloned, "init_local_pose"):
                        cloned.init_local_pose = None
                elif hasattr(cloned, key):
                    setattr(cloned, key, deepcopy(val))
                else:
                    raise ValueError(
                        f"Unsupported override field {key!r} for entity {cfg.uid!r}."
                    )
        kept.append(cloned)
    return _SceneFragment(kept, anchors=deepcopy(dict(fragment.anchors)))


def _entity_trimesh_zup(cfg: Any) -> Any | None:
    """Build a Z-up trimesh for one rigid/visual entity cfg for GenSim export."""
    import numpy as np
    import trimesh

    from embodichain.lab.sim.shapes import CubeCfg, CylinderCfg, MeshCfg, SphereCfg

    shape = getattr(cfg, "shape", None)
    if shape is None:
        return None
    if isinstance(shape, CubeCfg):
        return trimesh.creation.box(extents=[float(v) for v in shape.size])
    if isinstance(shape, SphereCfg):
        return trimesh.creation.icosphere(subdivisions=2, radius=float(shape.radius))
    if isinstance(shape, CylinderCfg):
        return trimesh.creation.cylinder(
            radius=float(shape.radius),
            height=2.0 * float(shape.half_height),
            sections=24,
        )
    if isinstance(shape, MeshCfg):
        if shape.vertices is not None and shape.triangles is not None:
            verts = np.asarray(shape.vertices, dtype=np.float64)
            faces = np.asarray(shape.triangles, dtype=np.int64)
            return trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        if shape.fpath:
            path = Path(str(shape.fpath))
            if path.is_file():
                mesh = trimesh.load(path, force="mesh")
                if path.suffix.lower() in {".glb", ".gltf"}:
                    verts = np.asarray(mesh.vertices, dtype=np.float64)
                    verts_zup = verts[:, [0, 2, 1]] * np.array([1.0, -1.0, 1.0])
                    return trimesh.Trimesh(
                        vertices=verts_zup,
                        faces=np.asarray(mesh.faces, dtype=np.int64),
                        process=False,
                    )
                return mesh
    return None


def export_fragment_to_gensim(
    spec: SceneSpec,
    fragment: SceneFragment,
    *,
    output_dir: Path,
    support_uid: str | None = None,
    parent_by_uid: Mapping[str, str] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Export a :class:`SceneFragment` into a portable GenSim ``scene_export/`` directory.

    Meshes are written as editable Y-up GLBs under ``mesh_assets/<uid>/<uid>.glb``
    alongside ``scene_config.json`` and ``scene_graph.json`` matching the GenSim
    portable scene contract so ``gensim scene edit`` or :class:`GenSimSceneProvider`
    can re-import the scene cleanly.
    """
    import numpy as np
    import trimesh

    from embodichain.lab.sim.cfg import ArticulationCfg, RigidObjectCfg

    root = Path(output_dir).expanduser().resolve()
    mesh_root = root / "mesh_assets"
    mesh_root.mkdir(parents=True, exist_ok=True)

    parents = dict(parent_by_uid or {})
    background_entries: list[dict[str, Any]] = []
    rigid_entries: list[dict[str, Any]] = []
    articulation_entries: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    for cfg in fragment.entities:
        uid = str(cfg.uid)
        pos = [float(v) for v in getattr(cfg, "init_pos", (0.0, 0.0, 0.0))]
        rot = [float(v) for v in getattr(cfg, "init_rot", (0.0, 0.0, 0.0))]

        if isinstance(cfg, ArticulationCfg):
            artic_entry = {
                "uid": uid,
                "fpath": str(cfg.fpath),
                "init_pos": pos,
                "init_rot": rot,
                "fixed_base": bool(getattr(cfg.root_props, "fixed_base", True)),
            }
            articulation_entries.append(artic_entry)
            nodes.append(
                {
                    "object_id": uid,
                    "kind": "articulation",
                    "parent_id": parents.get(uid),
                    "position": pos,
                    "rotation_deg": rot,
                    "source_asset": str(cfg.fpath),
                }
            )
            if uid in parents and parents[uid] is not None:
                edges.append(
                    {"parent_id": parents[uid], "child_id": uid, "relation": "on"}
                )
            continue

        if not isinstance(cfg, RigidObjectCfg):
            continue

        mesh_zup = _entity_trimesh_zup(cfg)
        if mesh_zup is None:
            continue
        # Convert Z-up vertices to editable glTF Y-up: (x, y, z)_zup -> (x, z, -y)_yup
        verts_zup = np.asarray(mesh_zup.vertices, dtype=np.float64)
        verts_yup = np.column_stack(
            [verts_zup[:, 0], verts_zup[:, 2], -verts_zup[:, 1]]
        )
        mesh_yup = trimesh.Trimesh(
            vertices=verts_yup,
            faces=np.asarray(mesh_zup.faces, dtype=np.int64),
            process=False,
        )
        rel_mesh = Path("mesh_assets") / uid / f"{uid}.glb"
        abs_mesh = root / rel_mesh
        abs_mesh.parent.mkdir(parents=True, exist_ok=True)
        mesh_yup.export(abs_mesh)

        bmin, bmax = verts_zup.min(axis=0), verts_zup.max(axis=0)
        entry: dict[str, Any] = {
            "uid": uid,
            "body_type": str(cfg.body_type or "dynamic"),
            "body_scale": [1.0, 1.0, 1.0],
            "init_pos": pos,
            "init_rot": rot,
            "shape": {"shape_type": "Mesh", "fpath": rel_mesh.as_posix()},
            "attrs": (cfg.attrs.to_dict() if hasattr(cfg.attrs, "to_dict") else {}),
        }
        if cfg.body_type == "static" or uid == support_uid:
            background_entries.append(entry)
        else:
            rigid_entries.append(entry)

        nodes.append(
            {
                "object_id": uid,
                "kind": "rigid",
                "body_type": str(cfg.body_type or "dynamic"),
                "parent_id": parents.get(uid),
                "position": pos,
                "rotation_deg": rot,
                "extents_zup": [float(v) for v in (bmax - bmin)],
                "mesh_path": rel_mesh.as_posix(),
            }
        )
        if uid in parents and parents[uid] is not None:
            edges.append({"parent_id": parents[uid], "child_id": uid, "relation": "on"})

    scene_config = {
        "schema": "embodichain.gensim-scene-export/v1",
        "source_scene_id": spec.scene_id,
        "support_uid": support_uid,
        "background": background_entries,
        "rigid_object": rigid_entries,
        "articulation": articulation_entries,
        "anchors": [anchor.to_dict() for anchor in spec.anchors],
        "regions": [region.to_dict() for region in spec.regions],
        "metadata": deepcopy(dict(metadata or {})),
    }
    scene_graph = {
        "scene_id": spec.scene_id,
        "support_uid": support_uid,
        "nodes": nodes,
        "edges": edges,
    }
    (root / "scene_config.json").write_text(
        json.dumps(scene_config, indent=2) + "\n", encoding="utf-8"
    )
    (root / "scene_graph.json").write_text(
        json.dumps(scene_graph, indent=2) + "\n", encoding="utf-8"
    )
    return root
