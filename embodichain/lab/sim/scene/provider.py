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

from embodichain.scene_registry import SceneAnchorSpec, SceneRegionSpec, SceneSpec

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
    anchors: Mapping[str, SceneAnchorSpec] = field(default_factory=dict)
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
    from dataclasses import fields as _dc_fields

    from embodichain.lab.sim.cfg import (
        ArticulationRootPropertiesCfg,
        JointDrivePropertiesCfg,
        RigidBodyPhysicsCfg,
    )
    from embodichain.lab.sim.cfg.articulation import (
        NewtonJointDrivePropertiesCfg,
        link_attrs_from_dict,
    )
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

    valid_drive_keys = {f.name for f in _dc_fields(NewtonJointDrivePropertiesCfg)} | {
        "backend"
    }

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
                elif (
                    key == "root_props"
                    and isinstance(val, Mapping)
                    and hasattr(cloned, "root_props")
                ):
                    base_rp = (
                        cloned.root_props.to_dict()
                        if cloned.root_props is not None
                        and hasattr(cloned.root_props, "to_dict")
                        else (
                            dict(cloned.root_props)
                            if isinstance(cloned.root_props, Mapping)
                            else {}
                        )
                    )
                    merged_rp = deepcopy(base_rp)
                    merged_rp.update(deepcopy(dict(val)))
                    try:
                        cloned.root_props = ArticulationRootPropertiesCfg.from_dict(
                            merged_rp
                        )
                    except TypeError as exc:
                        raise ValueError(
                            f"Unsupported root_props override for {cfg.uid!r}: {exc}"
                        ) from exc
                elif (
                    key == "joint_drive_props"
                    and isinstance(val, Mapping)
                    and hasattr(cloned, "joint_drive_props")
                ):
                    unknown_drive = sorted(set(val) - valid_drive_keys)
                    if unknown_drive:
                        raise ValueError(
                            f"Unsupported joint_drive_props fields {unknown_drive} "
                            f"for entity {cfg.uid!r}."
                        )
                    defaults = (
                        cloned.joint_drive_props
                        if isinstance(cloned.joint_drive_props, JointDrivePropertiesCfg)
                        else (
                            JointDrivePropertiesCfg.from_dict(
                                dict(cloned.joint_drive_props)
                            )
                            if isinstance(cloned.joint_drive_props, Mapping)
                            else None
                        )
                    )
                    cloned.joint_drive_props = JointDrivePropertiesCfg.from_dict(
                        deepcopy(dict(val)),
                        defaults=defaults,
                    )
                elif (
                    key == "link_attrs"
                    and isinstance(val, Mapping)
                    and hasattr(cloned, "link_attrs")
                ):
                    merged_la = (
                        dict(cloned.link_attrs)
                        if isinstance(cloned.link_attrs, Mapping)
                        else {}
                    )
                    merged_la.update(link_attrs_from_dict(deepcopy(dict(val))))
                    cloned.link_attrs = merged_la
                elif key in {"init_pos", "init_rot"}:
                    setattr(cloned, key, tuple(float(v) for v in val))
                    if hasattr(cloned, "init_local_pose"):
                        cloned.init_local_pose = None
                elif key == "init_local_pose":
                    if val is None:
                        cloned.init_local_pose = None
                    else:
                        import numpy as np
                        from scipy.spatial.transform import Rotation

                        pose = np.asarray(val, dtype=np.float64).reshape(4, 4).copy()
                        cloned.init_local_pose = pose
                        cloned.init_pos = tuple(float(v) for v in pose[:3, 3])
                        cloned.init_rot = tuple(
                            float(v)
                            for v in Rotation.from_matrix(pose[:3, :3]).as_euler(
                                "XYZ", degrees=True
                            )
                        )
                elif key == "body_scale":
                    setattr(
                        cloned,
                        key,
                        None if val is None else tuple(float(v) for v in val),
                    )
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


def _bundle_articulation_asset(src_path: Path, *, export_root: Path, uid: str) -> Path:
    """Copy an articulation asset (and relative URDF meshes) into ``articulated_assets/<uid>/``."""
    import shutil
    import xml.etree.ElementTree as ET

    art_dir = export_root / "articulated_assets" / uid
    art_dir.mkdir(parents=True, exist_ok=True)
    suffix = src_path.suffix.lower()
    if suffix == ".usdc":
        dst = art_dir / f"{uid}.usdc"
        shutil.copy2(src_path, dst)
        return Path("articulated_assets") / uid / f"{uid}.usdc"
    if suffix != ".urdf":
        dst = art_dir / src_path.name
        shutil.copy2(src_path, dst)
        return Path("articulated_assets") / uid / src_path.name

    src_dir = src_path.parent.resolve()
    tree = ET.parse(src_path)
    root_elem = tree.getroot()
    copied_idx = 0
    for mesh_elem in root_elem.iter("mesh"):
        filename = mesh_elem.get("filename")
        if not filename or filename.startswith("package://") or "://" in filename:
            continue
        mesh_ref = Path(filename)
        src_mesh = (
            mesh_ref.expanduser().resolve()
            if mesh_ref.is_absolute()
            else (src_dir / mesh_ref).resolve()
        )
        if not src_mesh.is_file():
            continue
        if not mesh_ref.is_absolute() and src_mesh.is_relative_to(src_dir):
            rel_inside = src_mesh.relative_to(src_dir)
            dst_mesh = art_dir / rel_inside
            dst_mesh.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_mesh, dst_mesh)
            mesh_elem.set("filename", rel_inside.as_posix())
        else:
            rel_inside = Path("meshes") / f"{copied_idx}_{src_mesh.name}"
            copied_idx += 1
            dst_mesh = art_dir / rel_inside
            dst_mesh.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_mesh, dst_mesh)
            mesh_elem.set("filename", rel_inside.as_posix())

    dst_urdf = art_dir / src_path.name
    tree.write(dst_urdf, encoding="utf-8", xml_declaration=True)
    return Path("articulated_assets") / uid / src_path.name


def _effective_pose_pos_rot(cfg: Any) -> tuple[list[float], list[float]]:
    """Resolve effective ``(init_pos, init_rot_xyz_deg)`` matching Spawn precedence."""
    local_pose = getattr(cfg, "init_local_pose", None)
    if local_pose is not None:
        import numpy as np
        from scipy.spatial.transform import Rotation

        pose = np.asarray(local_pose, dtype=np.float64).reshape(4, 4)
        pos = [float(v) for v in pose[:3, 3]]
        rot = [
            float(v)
            for v in Rotation.from_matrix(pose[:3, :3]).as_euler("XYZ", degrees=True)
        ]
        return pos, rot
    return (
        [float(v) for v in getattr(cfg, "init_pos", (0.0, 0.0, 0.0))],
        [float(v) for v in getattr(cfg, "init_rot", (0.0, 0.0, 0.0))],
    )


def export_fragment_to_gensim(
    spec: SceneSpec,
    fragment: SceneFragment,
    *,
    output_dir: Path,
    support_uid: str | None = None,
    parent_by_uid: Mapping[str, str] | None = None,
    metadata: Mapping[str, Any] | None = None,
    enable_ground_plane: bool | None = None,
    anchors: Mapping[str, SceneAnchorSpec] | Sequence[SceneAnchorSpec] | None = None,
    regions: Mapping[str, SceneRegionSpec] | Sequence[SceneRegionSpec] | None = None,
) -> Path:
    """Export a :class:`SceneFragment` into a portable GenSim ``scene_export/`` directory.

    Meshes are written as editable Y-up GLBs under ``mesh_assets/<uid>/<uid>.glb``
    alongside ``scene_config.json`` and ``scene_graph.json`` matching the GenSim
    portable scene contract so :class:`GenSimSceneProvider` (and, for tabletop
    layouts with a ``table`` support and USDC articulations, ``gensim scene edit``)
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
    extents_zup_by_uid: dict[str, list[float]] = {}

    for cfg in fragment.entities:
        uid = str(cfg.uid)
        pos, rot = _effective_pose_pos_rot(cfg)
        parent_id = parents.get(uid)

        if isinstance(cfg, ArticulationCfg):
            raw_fpath = str(cfg.fpath) if cfg.fpath is not None else ""
            src_path = Path(raw_fpath).expanduser()
            if src_path.is_file():
                rel_artic = _bundle_articulation_asset(
                    src_path.resolve(), export_root=root, uid=uid
                )
                exported_fpath = rel_artic.as_posix()
            else:
                exported_fpath = raw_fpath

            raw_attrs_obj = getattr(cfg, "attrs", None)
            attrs_dict = (
                raw_attrs_obj.to_dict()
                if raw_attrs_obj is not None and hasattr(raw_attrs_obj, "to_dict")
                else (
                    deepcopy(dict(raw_attrs_obj))
                    if isinstance(raw_attrs_obj, Mapping)
                    else {}
                )
            )
            rp_obj = getattr(cfg, "root_props", None)
            rp_dict = (
                rp_obj.to_dict()
                if rp_obj is not None and hasattr(rp_obj, "to_dict")
                else (deepcopy(dict(rp_obj)) if isinstance(rp_obj, Mapping) else None)
            )
            fixed_base_val = (
                bool(rp_dict.get("fixed_base", True))
                if rp_dict is not None
                else bool(getattr(rp_obj, "fixed_base", True))
            )
            artic_entry: dict[str, Any] = {
                "uid": uid,
                "fpath": exported_fpath,
                "init_pos": pos,
                "init_rot": rot,
                "body_scale": [
                    float(v)
                    for v in (
                        cfg.body_scale
                        if getattr(cfg, "body_scale", None) is not None
                        else (1.0, 1.0, 1.0)
                    )
                ],
                "is_articulated": True,
                "asset_physics_mode": str(
                    getattr(cfg, "asset_physics_mode", "overlay")
                ),
                "fixed_base": fixed_base_val,
            }
            if rp_dict is not None:
                artic_entry["root_props"] = rp_dict
            if getattr(cfg, "init_qpos", None) is not None:
                artic_entry["init_qpos"] = [float(v) for v in cfg.init_qpos]
            if getattr(cfg, "init_qpos_joint_names", None) is not None:
                artic_entry["init_qpos_joint_names"] = [
                    str(name) for name in cfg.init_qpos_joint_names
                ]
            jdp_obj = getattr(cfg, "joint_drive_props", None)
            jdp_dict = (
                jdp_obj.to_dict()
                if jdp_obj is not None and hasattr(jdp_obj, "to_dict")
                else (deepcopy(dict(jdp_obj)) if isinstance(jdp_obj, Mapping) else None)
            )
            if jdp_dict is not None:
                artic_entry["joint_drive_props"] = jdp_dict
            if attrs_dict:
                artic_entry["attrs"] = attrs_dict
            articulation_entries.append(artic_entry)
            nodes.append(
                {
                    "object_id": uid,
                    "parent_id": parent_id,
                    "parent_relation": "on" if parent_id is not None else None,
                    "table_region": None,
                    "pose_description": None,
                }
            )
            continue

        if not isinstance(cfg, RigidObjectCfg):
            continue

        mesh_zup = _entity_trimesh_zup(cfg)
        if mesh_zup is None:
            continue
        # Apply body_scale exactly once in Z-up space before baking editable Y-up GLB.
        scale_zup = np.asarray(
            cfg.body_scale if cfg.body_scale is not None else (1.0, 1.0, 1.0),
            dtype=np.float64,
        )
        verts_zup = np.asarray(mesh_zup.vertices, dtype=np.float64) * scale_zup
        # Convert Z-up vertices to editable glTF Y-up: (x, y, z)_zup -> (x, z, -y)_yup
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
        extents_zup = [float(v) for v in (bmax - bmin)]
        extents_zup_by_uid[uid] = extents_zup
        raw_attrs = (
            cfg.attrs.to_dict()
            if getattr(cfg, "attrs", None) is not None and hasattr(cfg.attrs, "to_dict")
            else {}
        )
        attrs_dict = {k: v for k, v in raw_attrs.items() if v is not None}
        if not attrs_dict:
            attrs_dict = {"mass_props": {"mass": 1.0}}
        is_bg = cfg.body_type == "static" or uid == support_uid
        exported_body_type = str(cfg.body_type or "dynamic")
        if uid == "table" and exported_body_type == "static":
            # GenSim ObjectPhysics uses "kinematic" for fixed table supports.
            exported_body_type = "kinematic"
        entry: dict[str, Any] = {
            "uid": uid,
            "body_type": exported_body_type,
            "body_scale": [1.0, 1.0, 1.0],
            "is_articulated": False,
            "init_pos": pos,
            "init_rot": rot,
            "extents_zup": extents_zup,
            "shape": {"shape_type": "Mesh", "fpath": rel_mesh.as_posix()},
            "attrs": attrs_dict,
        }
        if is_bg:
            background_entries.append(entry)
        else:
            rigid_entries.append(entry)

        nodes.append(
            {
                "object_id": uid,
                "parent_id": parent_id,
                "parent_relation": "on" if parent_id is not None else None,
                "table_region": None,
                "pose_description": None,
            }
        )

    effective_ground_plane = (
        bool(spec.runtime.enable_ground_plane)
        if enable_ground_plane is None
        else bool(enable_ground_plane)
    )
    merged_metadata = deepcopy(dict(metadata or {}))
    merged_metadata["enable_ground_plane"] = effective_ground_plane
    merged_metadata["extents_zup_by_uid"] = extents_zup_by_uid

    if anchors is None:
        resolved_anchors = list(spec.anchors)
    elif isinstance(anchors, Mapping):
        spec_anchor_names = {anchor.name for anchor in spec.anchors}
        resolved_anchors = [anchors.get(anchor.name, anchor) for anchor in spec.anchors]
        resolved_anchors.extend(
            anchor for name, anchor in anchors.items() if name not in spec_anchor_names
        )
    else:
        resolved_anchors = list(anchors)

    if regions is None:
        resolved_regions = list(spec.regions)
    elif isinstance(regions, Mapping):
        spec_region_names = {region.name for region in spec.regions}
        resolved_regions = [regions.get(region.name, region) for region in spec.regions]
        resolved_regions.extend(
            region for name, region in regions.items() if name not in spec_region_names
        )
    else:
        resolved_regions = list(regions)

    scene_config = {
        "schema": "embodichain.gensim-scene-export/v1",
        "source_scene_id": spec.scene_id,
        "support_uid": support_uid,
        "enable_ground_plane": effective_ground_plane,
        "background": background_entries,
        "rigid_object": rigid_entries,
        "articulation": articulation_entries,
        "anchors": [anchor.to_dict() for anchor in resolved_anchors],
        "regions": [region.to_dict() for region in resolved_regions],
        "metadata": merged_metadata,
    }
    scene_graph = {
        "nodes": nodes,
        "relations": [],
    }
    (root / "scene_config.json").write_text(
        json.dumps(scene_config, indent=2) + "\n", encoding="utf-8"
    )
    (root / "scene_graph.json").write_text(
        json.dumps(scene_graph, indent=2) + "\n", encoding="utf-8"
    )
    return root
