# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Generic core scene providers for local/data USD packages and GenSim outputs."""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from embodichain.scene_registry import (
    SceneAnchorSpec,
    SceneArtifactSpec,
    SceneEntityDecl,
    SceneEvidenceSpec,
    SceneExpansionPresetSpec,
    SceneRegionSpec,
    SceneRuntimeSpec,
    SceneSpec,
)

from .provider import (
    PreparedSceneArtifacts,
    SceneArtifactStatus,
    SceneBuildOptions,
    SceneBuildResult,
    apply_scene_entity_filters,
    export_fragment_to_gensim,
)

__all__ = [
    "GenSimSceneProvider",
    "UsdSceneProvider",
    "default_scene_lights",
    "load_gensim_scene_spec",
]


def _default_data_root(data_root: Path | None) -> Path:
    from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT

    if data_root is not None:
        return Path(data_root).expanduser().resolve()
    return Path(EMBODICHAIN_DEFAULT_DATA_ROOT).expanduser().resolve()


def _resolve_subpath(subpath: str, *, data_root: Path, prepare: bool) -> Path:
    from embodichain.data.dataset import _resolve_data_subpath

    return _resolve_data_subpath(subpath, data_root=data_root, download=prepare)


def default_scene_lights() -> tuple[Any, ...]:
    """Return balanced studio key + fill lights shared by core and extension scenes."""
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


def _camera_pair(
    spec: SceneSpec,
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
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


class UsdSceneProvider:
    """Generic provider for local or data-backed USD scene bundles."""

    def _entry_key_map(self, spec: SceneSpec) -> dict[str, str]:
        cfg = spec.provider_config
        if "usd_file" in cfg:
            return {"usd": str(cfg["usd_file"])}
        if "entry_subpath" in cfg:
            return {"usd": str(cfg["entry_subpath"])}
        if spec.artifacts.entry_path is not None:
            return {"usd": spec.artifacts.entry_path}
        if "data_asset" in cfg:
            return {"asset_dir": str(cfg["data_asset"])}
        raise ValueError(
            f"Scene {spec.scene_id!r} must declare usd_file, entry_subpath, "
            "artifacts.entry_path, or data_asset."
        )

    def artifact_status(
        self, spec: SceneSpec, *, data_root: Path | None = None
    ) -> SceneArtifactStatus:
        root = _default_data_root(data_root)
        missing: list[str] = []
        paths: dict[str, Path] = {}
        for key, subpath in self._entry_key_map(spec).items():
            try:
                paths[key] = _resolve_subpath(subpath, data_root=root, prepare=False)
            except FileNotFoundError:
                missing.append(subpath)
        return SceneArtifactStatus(
            ready=not missing, data_root=root, missing=tuple(missing), paths=paths
        )

    def prepare(
        self,
        spec: SceneSpec,
        *,
        data_root: Path | None = None,
        offline: bool = False,
        **_kwargs: Any,
    ) -> PreparedSceneArtifacts:
        root = _default_data_root(data_root)
        paths = {
            key: _resolve_subpath(subpath, data_root=root, prepare=not offline)
            for key, subpath in self._entry_key_map(spec).items()
        }
        if "usd" not in paths and "asset_dir" in paths:
            asset_dir = paths["asset_dir"]
            discovered = sorted(
                list(asset_dir.rglob("*.usda"))
                + list(asset_dir.rglob("*.usdc"))
                + list(asset_dir.rglob("*.usd"))
                + list(asset_dir.rglob("*.usdz"))
            )
            if not discovered:
                raise FileNotFoundError(f"No USD entry file found under {asset_dir}.")
            paths["usd"] = discovered[0].resolve()
        return PreparedSceneArtifacts(
            data_root=root, paths=paths, metadata={"scene_id": spec.scene_id}
        )

    def build_scene(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: Any,
    ) -> SceneBuildResult:
        from embodichain.lab.sim.cfg import UsdImportCfg, UsdSourceCfg

        usd_path = artifacts.paths["usd"]
        backend = getattr(options, "physics_backend", None)
        return SceneBuildResult(
            usd_cfg=UsdImportCfg(
                name=spec.scene_id.replace("-", "_"),
                source=UsdSourceCfg(file_path=str(usd_path)),
            ),
            lights=default_scene_lights(),
            camera_eye_target=_camera_pair(spec),
            regions=spec.region_map(),
            fingerprint=spec.fingerprint(physics_backend=backend),
            metadata={"usd_path": str(usd_path)},
        )


def _resolve_asset_json_usd_entrypoint(root: Path) -> Path | None:
    """Resolve a declared AssetRevision USD entrypoint from ``asset.json``."""
    asset_json = root / "asset.json"
    if not asset_json.is_file():
        return None
    metadata = json.loads(asset_json.read_text(encoding="utf-8"))
    entries = {
        item["entrypoint"]
        for item in metadata.get("representations", ())
        if isinstance(item, Mapping)
        and item.get("entrypoint")
        and Path(str(item["entrypoint"])).suffix.lower()
        in {".usd", ".usda", ".usdc", ".usdz"}
    }
    if len(entries) != 1:
        raise ValueError("USD scene package requires one declared USD entrypoint.")
    entrypoint = (root / entries.pop()).resolve(strict=True)
    if not entrypoint.is_relative_to(root.resolve()):
        raise ValueError("USD scene entrypoint must remain inside its package.")
    return entrypoint


def _verify_gensim_editor_import(export_root: Path) -> tuple[bool, str | None]:
    """Return whether GenSim's ``SceneExportImporter`` accepts ``export_root``."""
    try:
        from embodichain.gen_sim.scene_engine.pipeline.utils.scene_importer import (
            SceneExportImporter,
        )
    except Exception as exc:
        return False, f"SceneExportImporter unavailable: {exc}"
    resolved = export_root.expanduser().resolve()
    try:
        SceneExportImporter(
            output_root=resolved.parent,
            scene_export_root=resolved,
        ).read_scene_and_graph()
    except Exception as exc:
        return False, str(exc)
    return True, None


def _detect_gensim_layout(source: Path) -> tuple[str, Path]:
    """Identify whether ``source`` is ``scene_export``, ``scene_usd``, or ``scene_package``."""
    resolved = source.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"GenSim scene path does not exist: {resolved}")
    if resolved.is_file():
        suffix = resolved.suffix.lower()
        if suffix == ".zip":
            return "scene_package_zip", resolved
        if suffix in {".usda", ".usdc", ".usd", ".usdz"}:
            return "scene_usd", resolved
        if resolved.name == "scene_config.json":
            return "scene_export", resolved.parent
        raise ValueError(f"Unsupported GenSim scene file: {resolved}")
    if (resolved / "scene_config.json").is_file():
        return "scene_export", resolved
    if (resolved / "scene_export" / "scene_config.json").is_file():
        return "scene_export", resolved / "scene_export"
    declared_entry = _resolve_asset_json_usd_entrypoint(resolved)
    if declared_entry is not None:
        return "scene_usd", declared_entry
    for usd_candidate in (
        resolved / "scene.usda",
        resolved / "scene.usdc",
        resolved / "scene.usdz",
        resolved / "scene_usd" / "scene.usda",
        resolved / "scene_usd" / "scene.usdc",
        resolved / "scene_usd" / "scene.usdz",
    ):
        if usd_candidate.is_file():
            return "scene_usd", usd_candidate
    if (resolved / "scene_package.zip").is_file():
        return "scene_package_zip", resolved / "scene_package.zip"
    if (resolved / "scene_usd" / "scene_package.zip").is_file():
        return "scene_package_zip", resolved / "scene_usd" / "scene_package.zip"
    raise FileNotFoundError(
        f"No GenSim scene_export/scene_config.json, scene_usd/scene.usd*, "
        f"asset.json USD entrypoint, or scene_package.zip found under {resolved}."
    )


def load_gensim_scene_spec(
    path: str | Path, *, scene_id: str | None = None
) -> SceneSpec:
    """Inspect a GenSim export directory or package and return a :class:`SceneSpec`.

    All five capability-evidence axes remain honestly ``unverified`` until
    measured by :func:`embodichain.lab.policy.validate_scene_spec`.
    """
    mode, target = _detect_gensim_layout(Path(path))
    resolved_id = (
        scene_id
        if scene_id is not None
        else f"gensim-{target.stem if target.is_file() else target.name}"
    ).replace(" ", "-")

    entities: list[SceneEntityDecl] = []
    anchors: list[SceneAnchorSpec] = []
    regions: list[SceneRegionSpec] = []
    expansion_presets: list[SceneExpansionPresetSpec] = []
    support_uid: str | None = None
    parent_by_uid: dict[str, str] = {}
    enable_ground_plane = mode == "scene_export"

    if mode == "scene_export":
        cfg = json.loads((target / "scene_config.json").read_text(encoding="utf-8"))
        if "enable_ground_plane" in cfg and cfg["enable_ground_plane"] is not None:
            enable_ground_plane = bool(cfg["enable_ground_plane"])
        elif isinstance(cfg.get("metadata"), Mapping) and (
            "enable_ground_plane" in cfg["metadata"]
        ):
            enable_ground_plane = bool(cfg["metadata"]["enable_ground_plane"])
        graph_file = target / "scene_graph.json"
        graph = (
            json.loads(graph_file.read_text(encoding="utf-8"))
            if graph_file.is_file()
            else {}
        )
        support_uid = cfg.get("support_uid") or graph.get("support_uid")
        for node in graph.get("nodes", ()):
            oid = str(node.get("object_id", ""))
            pid = node.get("parent_id")
            if oid and pid is not None:
                parent_by_uid[oid] = str(pid)
                if support_uid is None:
                    support_uid = str(pid)

        for section, default_body in (
            ("background", "static"),
            ("rigid_object", "dynamic"),
        ):
            for entry in cfg.get(section, ()):
                uid = str(entry["uid"])
                body_type = str(entry.get("body_type", default_body))
                attrs_raw = (
                    entry.get("attrs")
                    if isinstance(entry.get("attrs"), Mapping)
                    else {}
                )
                mass_props = attrs_raw.get("mass_props")
                mass = (
                    mass_props.get("mass") if isinstance(mass_props, Mapping) else None
                )
                entities.append(
                    SceneEntityDecl(
                        uid=uid,
                        kind="rigid",
                        body_type=body_type,
                        has_collider=True,
                        mass_kg=(
                            float(mass)
                            if isinstance(mass, (int, float)) and mass > 0
                            else None
                        ),
                        role=(
                            "support_surface"
                            if uid == support_uid
                            else "manipulable_object"
                        ),
                        source_asset=str(entry.get("shape", {}).get("fpath", ""))
                        or None,
                    )
                )
        for entry in cfg.get("articulation", ()):
            uid = str(entry["uid"])
            entities.append(
                SceneEntityDecl(
                    uid=uid,
                    kind="articulation",
                    has_collider=True,
                    role="articulated_object",
                    source_asset=str(entry.get("fpath", "")) or None,
                )
            )
        for raw_anchor in cfg.get("anchors", ()):
            if isinstance(raw_anchor, Mapping) and raw_anchor.get("name"):
                anchors.append(
                    SceneAnchorSpec(
                        name=str(raw_anchor["name"]),
                        pos=tuple(float(v) for v in raw_anchor.get("pos", (0.0, 0.0, 0.0))),  # type: ignore[arg-type]
                        quat_xyzw=tuple(float(v) for v in raw_anchor.get("quat_xyzw", (0.0, 0.0, 0.0, 1.0))),  # type: ignore[arg-type]
                        role=str(raw_anchor.get("role", "generic")),
                        description=str(raw_anchor.get("description", "")),
                    )
                )
        for raw_region in cfg.get("regions", ()):
            if isinstance(raw_region, Mapping) and raw_region.get("name"):
                regions.append(
                    SceneRegionSpec(
                        name=str(raw_region["name"]),
                        bounds_min=tuple(float(v) for v in raw_region["bounds_min"]),  # type: ignore[arg-type]
                        bounds_max=tuple(float(v) for v in raw_region["bounds_max"]),  # type: ignore[arg-type]
                        role=str(raw_region.get("role", "workspace")),
                        support_uid=raw_region.get("support_uid"),
                        description=str(raw_region.get("description", "")),
                    )
                )
        if not anchors:
            anchors.append(
                SceneAnchorSpec(
                    name="robot_mount_front",
                    pos=(0.0, -0.85, 0.0),
                    quat_xyzw=(0.0, 0.0, 0.7071067811865475, 0.7071067811865476),
                    role="robot_mount",
                    description="Default front manipulator mount inferred for GenSim export.",
                )
            )
        movable = tuple(
            e.uid for e in entities if e.kind == "rigid" and e.body_type == "dynamic"
        )
        fixed = tuple(e.uid for e in entities if e.uid not in movable)
        if support_uid and movable:
            expansion_presets.append(
                SceneExpansionPresetSpec(
                    preset_id="gensim_layout",
                    description="Randomize dynamic GenSim export objects over the declared support tree.",
                    support_uid=support_uid,
                    parent_by_uid=parent_by_uid,
                    movable_entity_ids=movable,
                    fixed_entity_ids=fixed,
                )
            )
        entry_path = str((target / "scene_config.json").resolve())
        supports_editable, _ = _verify_gensim_editor_import(target)
    else:
        anchors.append(
            SceneAnchorSpec(
                name="origin",
                pos=(0.0, 0.0, 0.0),
                quat_xyzw=(0.0, 0.0, 0.0, 1.0),
                role="generic",
                description="GenSim packaged USD origin in Z-up metres.",
            )
        )
        entities.append(
            SceneEntityDecl(
                uid="gensim_usd_stage",
                kind="rigid",
                body_type="static",
                has_collider=True,
                role="usd_stage",
                source_asset=str(target),
            )
        )
        entry_path = str(target.resolve())
        supports_editable = False

    return SceneSpec(
        scene_id=resolved_id,
        title=f"GenSim Scene ({resolved_id})",
        description=f"Imported GenSim {mode} artifact from {target}.",
        kind="generated",
        provider_path="embodichain.lab.sim.scene.providers:GenSimSceneProvider",
        runtime=SceneRuntimeSpec(
            physics_backends=("default", "newton"),
            default_physics_backend="newton",
            enable_ground_plane=enable_ground_plane,
            default_seed=0,
        ),
        anchors=tuple(anchors),
        regions=tuple(regions),
        entities=tuple(entities),
        expansion_presets=tuple(expansion_presets),
        artifacts=SceneArtifactSpec(
            requires_prepare=False,
            entry_path=entry_path,
            source=f"gensim:{mode}",
            license=None,
            attribution=f"Imported locally from GenSim {mode} at {target}.",
        ),
        evidence=SceneEvidenceSpec(
            notes={"provenance": "Packaging or import alone grants no qualification."}
        ),
        tags=("gensim", mode),
        source="local",
        status="example",
        supports_editable_gensim=supports_editable,
        provider_config={
            "gensim_mode": mode,
            "gensim_path": str(target.resolve()),
            "support_uid": support_uid,
            "parent_by_uid": parent_by_uid,
        },
    )


class GenSimSceneProvider:
    """Bidirectional core provider for GenSim ``scene_export/``, ``scene_usd/``, and ZIPs."""

    def artifact_status(
        self, spec: SceneSpec, *, data_root: Path | None = None
    ) -> SceneArtifactStatus:
        root = _default_data_root(data_root)
        raw_path = spec.provider_config.get("gensim_path") or spec.artifacts.entry_path
        if not raw_path:
            return SceneArtifactStatus(
                ready=False, data_root=root, missing=("gensim_path",)
            )
        target = Path(str(raw_path)).expanduser().resolve()
        if not target.exists():
            return SceneArtifactStatus(
                ready=False, data_root=root, missing=(str(target),)
            )
        mode = str(spec.provider_config.get("gensim_mode", "scene_export"))
        if mode == "scene_export":
            cfg_file = target / "scene_config.json"
            paths = {"scene_config": cfg_file}
            if (target / "scene_graph.json").is_file():
                paths["scene_graph"] = target / "scene_graph.json"
            return SceneArtifactStatus(
                ready=cfg_file.is_file(), data_root=root, paths=paths
            )
        return SceneArtifactStatus(ready=True, data_root=root, paths={"usd": target})

    def prepare(
        self,
        spec: SceneSpec,
        *,
        data_root: Path | None = None,
        offline: bool = False,
        **_kwargs: Any,
    ) -> PreparedSceneArtifacts:
        del offline
        root = _default_data_root(data_root)
        raw_path = spec.provider_config.get("gensim_path") or spec.artifacts.entry_path
        if not raw_path:
            raise ValueError(f"GenSim scene {spec.scene_id!r} missing gensim_path.")
        mode, target = _detect_gensim_layout(Path(str(raw_path)))
        if mode == "scene_package_zip":
            with zipfile.ZipFile(target, "r") as zf:
                names = set(zf.namelist())
            has_asset_json = "asset.json" in names
            has_scene_config = any(
                name == "scene_config.json" or name.endswith("/scene_config.json")
                for name in names
            )
            if has_asset_json:
                # Validate via the SDK's standard AssetRevision reader and keep
                # the .zip itself as the USD source so SimulationManager.add_usd()
                # keeps the extracted package alive through import and cleans up.
                from embodichain.lab.sim.cfg import UsdImportCfg, UsdSourceCfg
                from embodichain.lab.sim.spawn._usd_scene import _open_usd_scene_source

                probe = UsdImportCfg(
                    name=spec.scene_id.replace("-", "_"),
                    source=UsdSourceCfg(file_path=str(target)),
                )
                with _open_usd_scene_source(probe) as resolved_usd:
                    entrypoint_name = Path(resolved_usd.source.file_path).name
                return PreparedSceneArtifacts(
                    data_root=root,
                    paths={"usd": target},
                    metadata={
                        "gensim_mode": mode,
                        "package_entrypoint": entrypoint_name,
                    },
                )
            if has_scene_config:
                extract_dir = Path(tempfile.mkdtemp(prefix="embodichain_gensim_pkg_"))
                with zipfile.ZipFile(target, "r") as zf:
                    zf.extractall(extract_dir)
                mode, target = _detect_gensim_layout(extract_dir)
            else:
                raise FileNotFoundError(
                    f"GenSim scene package {target} contains neither an AssetRevision "
                    "asset.json nor a portable scene_config.json."
                )
        if mode == "scene_export":
            paths = {"scene_config": target / "scene_config.json"}
            if (target / "scene_graph.json").is_file():
                paths["scene_graph"] = target / "scene_graph.json"
            return PreparedSceneArtifacts(
                data_root=root,
                paths=paths,
                metadata={"gensim_mode": mode, "export_root": str(target)},
            )
        return PreparedSceneArtifacts(
            data_root=root,
            paths={"usd": target},
            metadata={"gensim_mode": mode},
        )

    def _build_export_entities(
        self,
        spec: SceneSpec,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
    ) -> tuple[
        dict[str, Any],
        list[str],
        dict[str, tuple[float, float]],
        dict[str, Any],
        dict[str, str],
    ]:
        import numpy as np
        import trimesh

        from embodichain.lab.sim.cfg import (
            ArticulationCfg,
            ArticulationRootPropertiesCfg,
            JointDrivePropertiesCfg,
            RigidBodyPhysicsCfg,
            RigidObjectCfg,
            VisualElementCfg,
        )
        from embodichain.lab.sim.shapes import MeshCfg, MeshCollisionCfg

        config_path = artifacts.paths["scene_config"]
        export_root = config_path.parent
        scene_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        graph = (
            json.loads(artifacts.paths["scene_graph"].read_text(encoding="utf-8"))
            if "scene_graph" in artifacts.paths
            else {}
        )
        parent_by_uid: dict[str, str] = {}
        for node in graph.get("nodes", ()):
            pid = node.get("parent_id")
            if pid is not None and node.get("object_id"):
                parent_by_uid[str(node["object_id"])] = str(pid)

        entities_by_uid: dict[str, Any] = {}
        ordered_uids: list[str] = []
        zup_half_extents: dict[str, tuple[float, float]] = {}

        for section, default_body in (
            ("background", "static"),
            ("rigid_object", "dynamic"),
        ):
            for entry in scene_cfg.get(section, ()):
                uid = str(entry["uid"])
                rel_mesh = str(entry["shape"]["fpath"])
                mesh_path = (export_root / rel_mesh).resolve()
                if not mesh_path.is_file():
                    raise FileNotFoundError(
                        f"Missing GenSim mesh {rel_mesh!r} for {uid!r} under {export_root}."
                    )
                loaded = trimesh.load(mesh_path, force="mesh")
                scale = np.asarray(
                    entry.get("body_scale", (1.0, 1.0, 1.0)), dtype=np.float64
                )
                verts_yup = np.asarray(loaded.vertices, dtype=np.float64)
                verts_zup = verts_yup[:, [0, 2, 1]] * np.array([1.0, -1.0, 1.0]) * scale
                faces = np.asarray(loaded.faces, dtype=np.int32)
                bmin, bmax = verts_zup.min(axis=0), verts_zup.max(axis=0)
                zup_half_extents[uid] = (
                    float(bmax[0] - bmin[0]) * 0.5,
                    float(bmax[1] - bmin[1]) * 0.5,
                )
                body_type = str(entry.get("body_type", default_body))
                is_static = body_type == "static"
                coll = MeshCollisionCfg(
                    approximation="triangle_mesh" if is_static else "convex_hull"
                )
                attrs = (
                    RigidBodyPhysicsCfg.from_dict(entry["attrs"])
                    if isinstance(entry.get("attrs"), Mapping) and entry["attrs"]
                    else RigidBodyPhysicsCfg()
                )
                visuals = (
                    [
                        VisualElementCfg(
                            representation=MeshCfg(fpath=str(mesh_path)),
                            scale=float(scale[0]),
                        )
                    ]
                    if options.needs_rendering
                    else None
                )
                entities_by_uid[uid] = RigidObjectCfg(
                    uid=uid,
                    shape=MeshCfg(
                        vertices=verts_zup.astype(np.float32),
                        triangles=faces,
                        collision=coll,
                    ),
                    visuals=visuals,
                    body_type=body_type,
                    init_pos=tuple(float(v) for v in entry["init_pos"]),
                    init_rot=tuple(float(v) for v in entry["init_rot"]),
                    attrs=attrs,
                )
                ordered_uids.append(uid)

        for entry in scene_cfg.get("articulation", ()):
            uid = str(entry["uid"])
            raw_fpath = str(entry["fpath"])
            artic_path = Path(raw_fpath).expanduser()
            if not artic_path.is_absolute():
                artic_path = (export_root / artic_path).resolve()
            else:
                artic_path = artic_path.resolve()
            if not artic_path.is_file():
                raise FileNotFoundError(
                    f"Missing GenSim articulation asset {raw_fpath!r} for {uid!r} "
                    f"under {export_root}."
                )
            root_props = (
                ArticulationRootPropertiesCfg.from_dict(entry["root_props"])
                if isinstance(entry.get("root_props"), Mapping)
                else ArticulationRootPropertiesCfg(
                    fixed_base=bool(entry.get("fixed_base", True))
                )
            )
            joint_drive_props = (
                JointDrivePropertiesCfg.from_dict(entry["joint_drive_props"])
                if isinstance(entry.get("joint_drive_props"), Mapping)
                else None
            )
            attrs = (
                RigidBodyPhysicsCfg.from_dict(entry["attrs"])
                if isinstance(entry.get("attrs"), Mapping) and entry["attrs"]
                else RigidBodyPhysicsCfg()
            )
            init_qpos = (
                [float(v) for v in entry["init_qpos"]]
                if entry.get("init_qpos") is not None
                else None
            )
            init_qpos_joint_names = (
                tuple(str(name) for name in entry["init_qpos_joint_names"])
                if entry.get("init_qpos_joint_names") is not None
                else None
            )
            body_scale = (
                tuple(float(v) for v in entry["body_scale"])
                if entry.get("body_scale") is not None
                else (1.0, 1.0, 1.0)
            )
            entities_by_uid[uid] = ArticulationCfg(
                uid=uid,
                fpath=str(artic_path),
                asset_physics_mode=str(entry.get("asset_physics_mode", "overlay")),
                body_scale=body_scale,
                root_props=root_props,
                joint_drive_props=joint_drive_props,
                attrs=attrs,
                init_pos=tuple(float(v) for v in entry["init_pos"]),
                init_rot=tuple(float(v) for v in entry["init_rot"]),
                init_qpos=init_qpos,
                init_qpos_joint_names=init_qpos_joint_names,
            )
            ordered_uids.append(uid)

        return entities_by_uid, ordered_uids, zup_half_extents, scene_cfg, parent_by_uid

    def build_recipe(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
    ) -> Any | None:
        if artifacts.metadata.get("gensim_mode") != "scene_export":
            return None
        from embodichain.lab.sim.scene import LayoutProblem, SceneFragment, SceneRecipe

        entities_by_uid, ordered_uids, half_extents, scene_cfg, parent_by_uid = (
            self._build_export_entities(spec, artifacts, options)
        )
        support_uid = scene_cfg.get("support_uid") or spec.provider_config.get(
            "support_uid"
        )
        if not support_uid or support_uid not in entities_by_uid:
            return None
        movable = [
            uid
            for uid in ordered_uids
            if uid != support_uid
            and parent_by_uid.get(uid) == support_uid
            and getattr(entities_by_uid[uid], "body_type", None) == "dynamic"
        ]
        if not movable:
            return None
        shx, shy = half_extents.get(support_uid, (0.5, 0.4))
        spos = entities_by_uid[support_uid].init_pos
        seed_xy: dict[str, tuple[float, float]] = {}
        extents_xy: dict[str, tuple[float, float]] = {}
        bounds_xy: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        for uid in movable:
            cfg = entities_by_uid[uid]
            seed_xy[uid] = (float(cfg.init_pos[0]), float(cfg.init_pos[1]))
            hx, hy = half_extents.get(uid, (0.04, 0.04))
            half = (hx + 0.01, hy + 0.01)
            extents_xy[uid] = half
            bounds_xy[uid] = (
                (
                    spos[0] - max(shx - 0.02, 0.02),
                    spos[1] - max(shy - 0.02, 0.02),
                ),
                (
                    spos[0] + max(shx - 0.02, 0.02),
                    spos[1] + max(shy - 0.02, 0.02),
                ),
            )
        anchors = {a.name: a.to_matrix() for a in spec.anchors}
        return SceneRecipe(
            f"{spec.scene_id}/v1",
            SceneFragment([entities_by_uid[u] for u in ordered_uids], anchors=anchors),
            LayoutProblem(
                support_uid=support_uid,
                seed_xy_by_uid=seed_xy,
                half_extents_xy_by_uid=extents_xy,
                bounds_xy_by_uid=bounds_xy,
            ),
        )

    def build_scene(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: Any,
    ) -> SceneBuildResult:
        opts = (
            options
            if isinstance(options, SceneBuildOptions)
            else SceneBuildOptions(
                physics_backend=getattr(options, "physics_backend", None),
                seed=getattr(options, "seed", None),
                params=getattr(options, "scene_overrides", {}) or {},
                include_presentation=bool(getattr(options, "use_presentation", False)),
                needs_rendering=bool(getattr(options, "needs_rendering", False)),
            )
        )
        if artifacts.metadata.get("gensim_mode") != "scene_export":
            return UsdSceneProvider().build_scene(
                spec, artifacts=artifacts, options=opts
            )

        from embodichain.lab.sim.scene import SceneFragment

        entities_by_uid, ordered_uids, _, _, _ = self._build_export_entities(
            spec, artifacts, opts
        )
        anchors = {a.name: a.to_matrix() for a in spec.anchors}
        fragment = SceneFragment(
            [entities_by_uid[u] for u in ordered_uids], anchors=anchors
        )
        if opts.exclude_uids or opts.entity_overrides:
            fragment = apply_scene_entity_filters(
                fragment,
                exclude_uids=opts.exclude_uids,
                entity_overrides=opts.entity_overrides,
            )
        recipe = self.build_recipe(spec, artifacts=artifacts, options=opts)
        return SceneBuildResult(
            fragment=fragment,
            recipe=recipe,
            lights=default_scene_lights(),
            camera_eye_target=_camera_pair(spec),
            regions=spec.region_map(),
            fingerprint=spec.fingerprint(
                params=opts.params,
                seed=opts.seed,
                physics_backend=opts.physics_backend,
            ),
            metadata={"gensim_mode": "scene_export"},
        )

    def export_layout_input(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
        preset_id: str | None = None,
    ) -> tuple[Any, Any]:
        del preset_id
        from embodichain.lab.sim.scene.expansion import (
            SceneLayoutInput,
            SceneRandomizationPolicyCfg,
        )
        from scipy.spatial.transform import Rotation
        import numpy as np

        entities_by_uid, ordered_uids, _, scene_cfg, parent_by_uid = (
            self._build_export_entities(spec, artifacts, options)
        )
        support_uid = scene_cfg.get("support_uid") or spec.provider_config.get(
            "support_uid"
        )
        if not support_uid or support_uid not in entities_by_uid:
            raise ValueError(
                f"GenSim scene {spec.scene_id!r} has no support_uid for layout export."
            )
        poses: dict[str, np.ndarray] = {}
        vertices: dict[str, np.ndarray] = {}
        faces: dict[str, np.ndarray] = {}
        movable: list[str] = []
        for uid in ordered_uids:
            cfg = entities_by_uid[uid]
            shape = getattr(cfg, "shape", None)
            if shape is None or getattr(shape, "vertices", None) is None:
                continue
            mat = np.eye(4, dtype=np.float64)
            mat[:3, :3] = Rotation.from_euler(
                "XYZ", cfg.init_rot, degrees=True
            ).as_matrix()
            mat[:3, 3] = np.asarray(cfg.init_pos, dtype=np.float64)
            poses[uid] = mat
            vertices[uid] = np.asarray(shape.vertices, dtype=np.float64)
            faces[uid] = np.asarray(shape.triangles, dtype=np.int64)
            if uid != support_uid and getattr(cfg, "body_type", None) == "dynamic":
                movable.append(uid)
        layout_input = SceneLayoutInput(
            scene_id=spec.scene_id,
            support_uid=support_uid,
            poses=poses,
            vertices=vertices,
            faces=faces,
            parent_by_uid={
                uid: parent_by_uid.get(uid, support_uid)
                for uid in poses
                if uid != support_uid
            },
            movable_entity_ids=tuple(movable),
        )
        policy = SceneRandomizationPolicyCfg(
            backend="batched", device="cpu", collision_margin_m=0.01
        )
        return layout_input, policy

    def build_expansion_source(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
        preset_id: str | None = None,
        seed: int = 0,
        candidate_count: int = 16,
    ) -> Any:
        from embodichain.lab.sim.scene.expansion import (
            FixedSceneCandidateSource,
            SceneExpansionCfg,
            generate_scene_variants,
            prepare_scene_randomization,
        )

        layout_input, policy = self.export_layout_input(
            spec, artifacts=artifacts, options=options, preset_id=preset_id
        )
        prepared = prepare_scene_randomization(layout_input, policy)
        batch = generate_scene_variants(
            prepared,
            seed=int(seed),
            candidate_count=int(candidate_count),
            max_attempts=max(int(candidate_count) * 8, 32),
        )
        exp_cfg = SceneExpansionCfg(
            seed=int(seed),
            max_candidates=max(1, len(batch.variants)),
            movable_entity_ids=tuple(layout_input.movable_entity_ids),
        )
        return FixedSceneCandidateSource(
            exp_cfg,
            spec.scene_id,
            [variant.pose_changes for variant in batch.variants],
            metadata=(("preset_id", preset_id or "gensim_layout"),),
        )

    def export_editable_gensim(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
        output_dir: Path,
    ) -> Path:
        if artifacts.metadata.get("gensim_mode") == "scene_export":
            src = Path(str(artifacts.metadata["export_root"]))
            dst = Path(output_dir).expanduser().resolve()
            if src != dst:
                shutil.copytree(src, dst, dirs_exist_ok=True)
            return dst
        build = self.build_scene(spec, artifacts=artifacts, options=options)
        if build.fragment is None:
            raise ValueError(
                f"Scene {spec.scene_id!r} cannot export editable GenSim bundle."
            )
        return export_fragment_to_gensim(
            spec,
            build.fragment,
            output_dir=output_dir,
            anchors=build.anchors or None,
            regions=build.regions or None,
        )
