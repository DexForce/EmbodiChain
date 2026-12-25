# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Lazy runtime providers for official reusable scenes in ``extensions.scenes``."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from embodichain.lab.policy.scene_session import (
    PreparedSceneArtifacts,
    SceneArtifactStatus,
    SceneBuildResult,
    SceneRunOptions,
)
from embodichain.scene_registry import SceneSpec

__all__: list[str] = []


def _data_root(options_root: Path | None) -> Path:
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


def _extract_dir(asset_name: str, data_root: Path) -> Path:
    return data_root / "extract" / _asset_cache_prefix(asset_name)


def _resolve_asset_subpath(subpath: str, *, data_root: Path, prepare: bool) -> Path:
    candidate = Path(subpath).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    parts = Path(subpath).parts
    if not parts:
        raise ValueError("Asset subpath cannot be empty.")
    asset_name = parts[0]
    rel = Path(*parts[1:]) if len(parts) > 1 else Path()
    expected = _extract_dir(asset_name, data_root) / rel
    if expected.exists():
        return expected.resolve()
    if not prepare:
        raise FileNotFoundError(
            f"Scene asset {subpath!r} is not cached under {data_root}. "
            "Run 'embodichain playground scene prepare <scene_id>' or omit --offline."
        )
    from embodichain.data import get_data_class

    asset_cls = get_data_class(asset_name)
    if asset_cls is None:
        raise FileNotFoundError(
            f"Unknown data asset {asset_name!r} while resolving {subpath!r}."
        )
    dataset = asset_cls(data_root=str(data_root))
    resolved = Path(dataset.extract_dir) / rel
    if not resolved.exists():
        raise FileNotFoundError(
            f"Prepared data asset {asset_name!r} did not contain {rel.as_posix()!r} "
            f"(checked {resolved})."
        )
    return resolved.resolve()


def _status_for_data_assets(
    spec: SceneSpec, *, data_root: Path, required_subpaths: Mapping[str, str]
) -> SceneArtifactStatus:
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
            _extract_dir(parts[0], data_root) / Path(*parts[1:])
            if len(parts) > 1
            else _extract_dir(parts[0], data_root)
        )
        if expected.exists():
            paths[key] = expected.resolve()
        else:
            missing.append(subpath)
    return SceneArtifactStatus(
        ready=not missing,
        data_root=data_root,
        missing=tuple(missing),
        paths=paths,
    )


def _prepare_data_assets(
    spec: SceneSpec,
    *,
    data_root: Path,
    required_subpaths: Mapping[str, str],
    offline: bool,
) -> PreparedSceneArtifacts:
    resolved: dict[str, Path] = {}
    for key, subpath in required_subpaths.items():
        resolved[key] = _resolve_asset_subpath(
            subpath, data_root=data_root, prepare=not offline
        )
    return PreparedSceneArtifacts(
        data_root=data_root,
        paths=resolved,
        metadata={"scene_id": spec.scene_id},
    )


def _default_studio_lights() -> tuple[Any, ...]:
    from embodichain.lab.sim.cfg import LightCfg

    return (
        LightCfg(
            uid="scene_key_light",
            light_type="sun",
            color=(0.95, 0.95, 0.95),
            intensity=2.0,
            direction=(-0.35, 0.45, -1.0),
        ),
        LightCfg(
            uid="scene_fill_light",
            light_type="point",
            color=(0.88, 0.92, 1.0),
            intensity=6.0,
            radius=12.0,
            init_pos=(1.6, -1.8, 2.2),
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


class UsdDataSceneProvider:
    """Resolve and load a registered data-backed or local USD scene."""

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
        root = _data_root(data_root)
        return _status_for_data_assets(
            spec, data_root=root, required_subpaths=self._entry_key_map(spec)
        )

    def prepare(
        self,
        spec: SceneSpec,
        *,
        data_root: Path | None = None,
        offline: bool = False,
    ) -> PreparedSceneArtifacts:
        root = _data_root(data_root)
        prepared = _prepare_data_assets(
            spec,
            data_root=root,
            required_subpaths=self._entry_key_map(spec),
            offline=offline,
        )
        paths = dict(prepared.paths)
        if "usd" not in paths and "asset_dir" in paths:
            asset_dir = paths["asset_dir"]
            discovered = sorted(
                list(asset_dir.rglob("*.usda"))
                + list(asset_dir.rglob("*.usdc"))
                + list(asset_dir.rglob("*.usd"))
                + list(asset_dir.rglob("*.usdz"))
            )
            if not discovered:
                raise FileNotFoundError(
                    f"No USD entry file found under prepared asset directory {asset_dir}."
                )
            paths["usd"] = discovered[0].resolve()
        return PreparedSceneArtifacts(
            data_root=root, paths=paths, metadata=prepared.metadata
        )

    def build_scene(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneRunOptions,
    ) -> SceneBuildResult:
        del options
        from embodichain.lab.sim.cfg import UsdImportCfg, UsdSourceCfg

        usd_path = artifacts.paths["usd"]
        return SceneBuildResult(
            usd_cfg=UsdImportCfg(
                name=spec.scene_id.replace("-", "_"),
                source=UsdSourceCfg(file_path=str(usd_path)),
            ),
            lights=_default_studio_lights(),
            camera_eye_target=_camera_pair(spec),
            metadata={"usd_path": str(usd_path)},
        )


class KitchenWorkcellSceneProvider:
    """Build the interactive SimReady kitchen appliance workcell."""

    def _required_subpaths(self, *, include_presentation: bool) -> dict[str, str]:
        required = {
            "microwave": "Microwave/microwave.urdf",
            "cabinet": "BedsideCabinet/bedside_cabinet.urdf",
            "coffee_cup": "CoffeeCup/cup.ply",
        }
        if include_presentation:
            required["room_shell"] = "DemoStudio/demo_studio/visual/room.glb"
        return required

    def artifact_status(
        self, spec: SceneSpec, *, data_root: Path | None = None
    ) -> SceneArtifactStatus:
        root = _data_root(data_root)
        return _status_for_data_assets(
            spec,
            data_root=root,
            required_subpaths=self._required_subpaths(include_presentation=False),
        )

    def prepare(
        self,
        spec: SceneSpec,
        *,
        data_root: Path | None = None,
        offline: bool = False,
        include_presentation: bool = False,
    ) -> PreparedSceneArtifacts:
        root = _data_root(data_root)
        return _prepare_data_assets(
            spec,
            data_root=root,
            required_subpaths=self._required_subpaths(
                include_presentation=include_presentation
            ),
            offline=offline,
        )

    def build_scene(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneRunOptions,
    ) -> SceneBuildResult:
        from embodichain.lab.sim.cfg import (
            ArticulationCfg,
            ArticulationRootPropertiesCfg,
            JointDrivePropertiesCfg,
            RigidBodyPhysicsCfg,
            RigidObjectCfg,
            VisualObjectCfg,
        )
        from embodichain.lab.sim.scene import SceneFragment
        from embodichain.lab.sim.shapes import CubeCfg, MeshCfg

        high_friction = RigidBodyPhysicsCfg.from_dict(
            {
                "material_props": {
                    "static_friction": 0.9,
                    "dynamic_friction": 0.8,
                    "restitution": 0.0,
                }
            }
        )
        entities = [
            RigidObjectCfg(
                uid="floor",
                shape=CubeCfg(size=[6.0, 6.0, 0.06]),
                body_type="static",
                init_pos=(0.0, 0.0, -0.03),
                attrs=high_friction,
            ),
            RigidObjectCfg(
                uid="work_counter",
                shape=CubeCfg(size=[1.40, 0.72, 0.40]),
                body_type="static",
                init_pos=(0.0, 0.36, 0.20),
                attrs=high_friction,
            ),
            RigidObjectCfg(
                uid="robot_pedestal",
                shape=CubeCfg(size=[0.36, 0.36, 0.40]),
                body_type="static",
                init_pos=(0.0, -0.45, 0.20),
                attrs=high_friction,
            ),
            ArticulationCfg(
                uid="microwave",
                fpath=str(artifacts.paths["microwave"]),
                asset_physics_mode="overlay",
                root_props=ArticulationRootPropertiesCfg(fixed_base=True),
                init_pos=(-0.34, 0.44, 0.40),
                init_rot=(0.0, 0.0, 0.0),
                joint_drive_props=JointDrivePropertiesCfg(drive_type="none"),
                attrs=RigidBodyPhysicsCfg.from_dict(
                    {
                        "material_props": {
                            "static_friction": 1.0,
                            "dynamic_friction": 1.0,
                        }
                    }
                ),
            ),
            ArticulationCfg(
                uid="cabinet_drawer",
                fpath=str(artifacts.paths["cabinet"]),
                asset_physics_mode="overlay",
                root_props=ArticulationRootPropertiesCfg(fixed_base=True),
                init_pos=(0.98, 0.36, 0.0),
                init_rot=(0.0, 0.0, 0.0),
                joint_drive_props=JointDrivePropertiesCfg(
                    drive_type="none",
                    friction=0.1,
                ),
                attrs=RigidBodyPhysicsCfg.from_dict(
                    {
                        "material_props": {
                            "static_friction": 1.0,
                            "dynamic_friction": 1.0,
                        }
                    }
                ),
            ),
            RigidObjectCfg(
                uid="coffee_cup",
                shape=MeshCfg(fpath=str(artifacts.paths["coffee_cup"])),
                body_type="dynamic",
                init_pos=(0.42, 0.26, 0.401),
                attrs=RigidBodyPhysicsCfg.from_dict(
                    {
                        "mass_props": {"mass": 0.18},
                        "material_props": {
                            "static_friction": 0.8,
                            "dynamic_friction": 0.7,
                            "restitution": 0.0,
                        },
                    }
                ),
            ),
            RigidObjectCfg(
                uid="prep_block",
                shape=CubeCfg(size=[0.05, 0.05, 0.05]),
                body_type="dynamic",
                init_pos=(0.22, 0.28, 0.426),
                attrs=RigidBodyPhysicsCfg.from_dict(
                    {
                        "mass_props": {"mass": 0.08},
                        "material_props": {
                            "static_friction": 0.8,
                            "dynamic_friction": 0.8,
                            "restitution": 0.0,
                        },
                    }
                ),
            ),
            RigidObjectCfg(
                uid="condiment_box",
                shape=CubeCfg(size=[0.06, 0.04, 0.08]),
                body_type="dynamic",
                init_pos=(0.34, 0.46, 0.441),
                attrs=RigidBodyPhysicsCfg.from_dict(
                    {
                        "mass_props": {"mass": 0.12},
                        "material_props": {
                            "static_friction": 0.8,
                            "dynamic_friction": 0.7,
                            "restitution": 0.0,
                        },
                    }
                ),
            ),
        ]
        anchors = {anchor.name: anchor.to_matrix() for anchor in spec.anchors}
        fragment = SceneFragment(entities, anchors=anchors)

        presentation_fragment = None
        if options.presentation and "room_shell" in artifacts.paths:
            presentation_fragment = SceneFragment(
                [
                    VisualObjectCfg(
                        uid="studio_room_shell",
                        shape=MeshCfg(fpath=str(artifacts.paths["room_shell"])),
                        init_pos=(0.0, 0.0, 0.0),
                    )
                ]
            )

        return SceneBuildResult(
            fragment=fragment,
            presentation_fragment=presentation_fragment,
            lights=_default_studio_lights(),
            camera_eye_target=_camera_pair(spec),
            metadata={"workcell": "kitchen-appliance-workcell"},
        )


class CabinetStorageWorkcellSceneProvider:
    """Build the reusable articulated drawer-storage workcell."""

    def artifact_status(
        self, spec: SceneSpec, *, data_root: Path | None = None
    ) -> SceneArtifactStatus:
        root = _data_root(data_root)
        return _status_for_data_assets(
            spec,
            data_root=root,
            required_subpaths={
                "drawer": "Drawer/model_split_links_with_inertials.urdf"
            },
        )

    def prepare(
        self,
        spec: SceneSpec,
        *,
        data_root: Path | None = None,
        offline: bool = False,
    ) -> PreparedSceneArtifacts:
        root = _data_root(data_root)
        return _prepare_data_assets(
            spec,
            data_root=root,
            required_subpaths={
                "drawer": "Drawer/model_split_links_with_inertials.urdf"
            },
            offline=offline,
        )

    def build_scene(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneRunOptions,
    ) -> SceneBuildResult:
        del options
        from embodichain.lab.sim.cfg import (
            ArticulationCfg,
            ArticulationRootPropertiesCfg,
            JointDrivePropertiesCfg,
            RigidBodyPhysicsCfg,
            RigidObjectCfg,
        )
        from embodichain.lab.sim.scene import SceneFragment
        from embodichain.lab.sim.shapes import CubeCfg

        entities = [
            RigidObjectCfg(
                uid="pickup_table",
                shape=CubeCfg(size=[0.25, 0.25, 0.40]),
                body_type="static",
                init_pos=(-0.35, 0.45, 0.20),
            ),
            RigidObjectCfg(
                uid="robot_pedestal",
                shape=CubeCfg(size=[0.25, 0.25, 0.20]),
                body_type="static",
                init_pos=(-0.10, 0.0, 0.10),
            ),
            RigidObjectCfg(
                uid="cube",
                shape=CubeCfg(size=[0.05, 0.05, 0.05]),
                body_type="dynamic",
                init_pos=(-0.35, 0.45, 0.427),
                attrs=RigidBodyPhysicsCfg.from_dict(
                    {
                        "mass_props": {"mass": 0.05},
                        "material_props": {
                            "static_friction": 0.8,
                            "dynamic_friction": 0.8,
                            "restitution": 0.0,
                        },
                    }
                ),
            ),
            ArticulationCfg(
                uid="drawer",
                fpath=str(artifacts.paths["drawer"]),
                asset_physics_mode="overlay",
                root_props=ArticulationRootPropertiesCfg(fixed_base=True),
                init_pos=(-1.10, 0.0, 0.0),
                init_rot=(0.0, 0.0, 90.0),
                joint_drive_props=JointDrivePropertiesCfg(
                    drive_type="none",
                    friction=0.1,
                ),
                attrs=RigidBodyPhysicsCfg.from_dict(
                    {
                        "material_props": {
                            "static_friction": 1.0,
                            "dynamic_friction": 1.0,
                        }
                    }
                ),
            ),
        ]
        anchors = {anchor.name: anchor.to_matrix() for anchor in spec.anchors}
        return SceneBuildResult(
            fragment=SceneFragment(entities, anchors=anchors),
            lights=_default_studio_lights(),
            camera_eye_target=_camera_pair(spec),
            metadata={"workcell": "cabinet-storage-workcell"},
        )


class TabletopFourBasesSceneProvider:
    """Build seeded procedural tabletop layouts from ``TabletopFourBases``."""

    def artifact_status(
        self, spec: SceneSpec, *, data_root: Path | None = None
    ) -> SceneArtifactStatus:
        root = _data_root(data_root)
        return _status_for_data_assets(
            spec,
            data_root=root,
            required_subpaths={
                "scene_config": "TabletopFourBases/scene_export/scene_config.json",
                "scene_graph": "TabletopFourBases/scene_export/scene_graph.json",
            },
        )

    def prepare(
        self,
        spec: SceneSpec,
        *,
        data_root: Path | None = None,
        offline: bool = False,
    ) -> PreparedSceneArtifacts:
        root = _data_root(data_root)
        return _prepare_data_assets(
            spec,
            data_root=root,
            required_subpaths={
                "scene_config": "TabletopFourBases/scene_export/scene_config.json",
                "scene_graph": "TabletopFourBases/scene_export/scene_graph.json",
            },
            offline=offline,
        )

    def build_scene(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneRunOptions,
    ) -> SceneBuildResult:
        import numpy as np
        import trimesh

        from embodichain.lab.sim.cfg import (
            RigidBodyPhysicsCfg,
            RigidObjectCfg,
            VisualElementCfg,
        )
        from embodichain.lab.sim.scene import (
            LayoutProblem,
            SceneFragment,
            SceneRecipe,
            generate,
        )
        from embodichain.lab.sim.shapes import MeshCfg, MeshCollisionCfg

        config_path = artifacts.paths["scene_config"]
        graph_path = artifacts.paths["scene_graph"]
        export_root = config_path.parent
        scene_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        scene_graph = json.loads(graph_path.read_text(encoding="utf-8"))

        children_by_parent: dict[str, list[str]] = {}
        for node in scene_graph.get("nodes", ()):
            parent = node.get("parent_id")
            if parent is not None:
                children_by_parent.setdefault(str(parent), []).append(
                    str(node["object_id"])
                )

        base_uids_set = set(children_by_parent.get("table", ()))
        entities_by_uid: dict[str, RigidObjectCfg] = {}
        zup_extents_by_uid: dict[str, tuple[float, float]] = {}
        ordered_uids: list[str] = []
        for section in ("background", "rigid_object"):
            for entry in scene_cfg.get(section, ()):
                uid = str(entry["uid"])
                rel_mesh = str(entry["shape"]["fpath"])
                mesh_path = (export_root / rel_mesh).resolve()
                if not mesh_path.is_file():
                    raise FileNotFoundError(
                        f"Missing mesh asset {rel_mesh!r} for {uid!r} in {export_root}."
                    )
                # TabletopFourBases/scene_export stores editable Y-up GLBs.
                # Convert vertices to Z-up explicitly so physics geometry is
                # identical across NoRender and native renderers.
                loaded_mesh = trimesh.load(mesh_path, force="mesh")
                scale = np.asarray(
                    entry.get("body_scale", (1.0, 1.0, 1.0)), dtype=np.float64
                )
                verts_yup = np.asarray(loaded_mesh.vertices, dtype=np.float64) * scale
                verts_zup = verts_yup[:, [0, 2, 1]] * np.array([1.0, -1.0, 1.0])
                faces = np.asarray(loaded_mesh.faces, dtype=np.int32)
                bmin, bmax = verts_zup.min(axis=0), verts_zup.max(axis=0)
                zup_extents_by_uid[uid] = (
                    float(bmax[0] - bmin[0]) * 0.5,
                    float(bmax[1] - bmin[1]) * 0.5,
                )

                is_static_support = uid == "table" or uid in base_uids_set
                collision_cfg = (
                    MeshCollisionCfg(approximation="triangle_mesh")
                    if is_static_support
                    else MeshCollisionCfg(approximation="convex_hull")
                )
                attrs = (
                    RigidBodyPhysicsCfg.from_dict(entry["attrs"])
                    if isinstance(entry.get("attrs"), Mapping)
                    else RigidBodyPhysicsCfg()
                )
                # Use explicit Z-up triangle geometry for physics so NoRender and
                # native renderers share identical collision geometry. When native
                # rendering is enabled, attach the textured GLB as visual appearance.
                shape = MeshCfg(
                    vertices=verts_zup.astype(np.float32),
                    triangles=faces,
                    collision=collision_cfg,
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
                    shape=shape,
                    visuals=visuals,
                    body_type="static" if is_static_support else "dynamic",
                    init_pos=tuple(float(v) for v in entry["init_pos"]),
                    init_rot=tuple(float(v) for v in entry["init_rot"]),
                    attrs=attrs,
                )
                ordered_uids.append(uid)

        base_uids = [
            uid for uid in children_by_parent.get("table", ()) if uid in entities_by_uid
        ]
        # Build a SceneRecipe over the four support-base roots using their
        # measured Z-up footprints, then propagate each base's solved XY
        # displacement to its supported children.
        seed_xy: dict[str, tuple[float, float]] = {}
        half_extents_xy: dict[str, tuple[float, float]] = {}
        bounds_xy: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        fixed_xy: dict[str, tuple[float, float]] = {}
        recipe_entities = [entities_by_uid["table"]]
        for uid in base_uids:
            cfg = entities_by_uid[uid]
            recipe_entities.append(cfg)
            seed_xy[uid] = (float(cfg.init_pos[0]), float(cfg.init_pos[1]))
            hx, hy = zup_extents_by_uid[uid]
            half = (hx + 0.015, hy + 0.015)
            half_extents_xy[uid] = half
            bounds_xy[uid] = (
                (-0.92 + half[0], -0.56 + half[1]),
                (0.92 - half[0], 0.56 - half[1]),
            )

        anchors = {anchor.name: anchor.to_matrix() for anchor in spec.anchors}
        recipe = SceneRecipe(
            "tabletop-four-bases/v1",
            SceneFragment(recipe_entities, anchors=anchors),
            LayoutProblem(
                support_uid="table",
                seed_xy_by_uid=seed_xy,
                half_extents_xy_by_uid=half_extents_xy,
                bounds_xy_by_uid=bounds_xy,
                fixed_xy_by_uid=fixed_xy,
            ),
        )

        effective_seed = (
            options.seed if options.seed is not None else spec.runtime.default_seed
        )
        metadata: dict[str, Any] = {"recipe_id": recipe.recipe_id}
        if effective_seed is not None:
            generated = generate(recipe, seed=effective_seed)
            if generated.fragment is None or generated.variant is None:
                raise RuntimeError(
                    f"Failed to generate procedural tabletop layout for seed={effective_seed}: "
                    f"{generated.layout.message}"
                )
            solved_by_uid = {cfg.uid: cfg for cfg in generated.fragment.entities}
            for base_uid in base_uids:
                old_pos = entities_by_uid[base_uid].init_pos
                new_pos = solved_by_uid[base_uid].init_pos
                dx = float(new_pos[0]) - float(old_pos[0])
                dy = float(new_pos[1]) - float(old_pos[1])
                entities_by_uid[base_uid].init_pos = tuple(float(v) for v in new_pos)
                entities_by_uid[base_uid].init_local_pose = None
                for child_uid in children_by_parent.get(base_uid, ()):
                    if child_uid in entities_by_uid:
                        cpos = entities_by_uid[child_uid].init_pos
                        entities_by_uid[child_uid].init_pos = (
                            float(cpos[0]) + dx,
                            float(cpos[1]) + dy,
                            float(cpos[2]),
                        )
                        entities_by_uid[child_uid].init_local_pose = None
            metadata.update(
                {
                    "seed": effective_seed,
                    "variant_id": generated.variant.variant_id,
                    "layout_status": generated.layout.status,
                }
            )

        fragment = SceneFragment(
            [entities_by_uid[uid] for uid in ordered_uids],
            anchors=anchors,
        )
        return SceneBuildResult(
            fragment=fragment,
            recipe=recipe,
            lights=_default_studio_lights(),
            camera_eye_target=_camera_pair(spec),
            metadata=metadata,
        )
