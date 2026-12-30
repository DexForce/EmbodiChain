# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Household and mobile-manipulation kitchen scene providers."""

from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path
from typing import Any

from embodichain.lab.sim.scene.provider import (
    PreparedSceneArtifacts,
    SceneArtifactStatus,
    SceneBuildOptions,
    SceneBuildResult,
    apply_scene_entity_filters,
    export_fragment_to_gensim,
)
from embodichain.scene_registry import SceneAnchorSpec, SceneRegionSpec, SceneSpec

from ..prefabs._assets import (
    camera_pair,
    data_root as resolve_data_root,
    prepare_data_assets,
    status_for_data_assets,
)
from ..prefabs._furniture import (
    make_bedside_cabinet_articulation,
    make_counter_cfg,
    make_drawer_articulation,
    make_floor_cfg,
    make_microwave_articulation,
    make_pedestal_cfg,
    make_static_box_cfg,
)
from ..prefabs._object_pools import build_assembly_tray_cfg, build_kitchen_prop_pool
from ..prefabs._presentations import build_presentation_bundle, presentation_subpaths
from ._robocasa_convert import (
    ROBOCASA_PRESET_TO_TASK,
    prepare_robocasa_robot_free_scene,
)

__all__: list[str] = []


def _coerce_build_options(options: Any) -> SceneBuildOptions:
    if isinstance(options, SceneBuildOptions):
        return options
    return SceneBuildOptions(
        physics_backend=getattr(options, "physics_backend", None),
        seed=getattr(options, "seed", None),
        params=dict(getattr(options, "scene_overrides", {}) or {}),
        include_presentation=bool(getattr(options, "use_presentation", False)),
        presentation_pack=getattr(options, "presentation_pack", None),
        needs_rendering=bool(getattr(options, "needs_rendering", False)),
        num_envs=int(getattr(options, "num_envs", 1)),
    )


class RobocasaKitchenSceneProvider:
    """Canonical Domain-1 Household & Mobile-Manipulation kitchen scene provider.

    Supports both:
    - ``task_preset="modular_kitchen"`` (default): offline-ready, multi-env
      L-shaped mobile-manipulation kitchen with articulated microwave,
      under-counter cabinet drawer, side storage drawer, prep island, serving
      tray, and configurable prop clutter.
    - RoboCasa365 robot-free USD presets (``open_microwave``,
      ``collect_washing``, ``set_bowls``, ``load_fridge``) converted cleanly
      from pinned public RoboCasa365 MJCF episodes with CC BY 4.0 provenance.
    """

    def _resolve_params(
        self, spec: SceneSpec, params: Mapping[str, Any] | None
    ) -> dict[str, Any]:
        return spec.resolve_params(params) if spec.params else dict(params or {})

    def _modular_subpaths(
        self,
        *,
        clutter_level: str,
        include_presentation: bool,
        presentation_pack: str | None,
    ) -> dict[str, str]:
        required = {
            "microwave": "Microwave/microwave.urdf",
            "cabinet": "BedsideCabinet/bedside_cabinet.urdf",
            "drawer": "Drawer/model_split_links_with_inertials.urdf",
            "coffee_cup": "CoffeeCup/cup.ply",
            "kitchen_tray": "PlasticTray/plastic_tray.glb",
        }
        if clutter_level in {"standard", "dense"}:
            required["paper_cup"] = "PaperCup/paper_cup.ply"
        if clutter_level == "dense":
            required["bottle"] = "ScannedBottle/moliwulong_processed.ply"
        if include_presentation:
            pack = presentation_pack or "demo-studio"
            required.update(presentation_subpaths(pack))
        return required

    def artifact_status(
        self, spec: SceneSpec, *, data_root: Path | None = None
    ) -> SceneArtifactStatus:
        root = resolve_data_root(data_root)
        defaults = self._resolve_params(spec, None)
        return status_for_data_assets(
            spec,
            root=root,
            required_subpaths=self._modular_subpaths(
                clutter_level=str(defaults.get("clutter_level", "standard")),
                include_presentation=False,
                presentation_pack=None,
            ),
        )

    def prepare(
        self,
        spec: SceneSpec,
        *,
        data_root: Path | None = None,
        offline: bool = False,
        include_presentation: bool = False,
        presentation_pack: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> PreparedSceneArtifacts:
        root = resolve_data_root(data_root)
        resolved = self._resolve_params(spec, params)
        preset = str(resolved.get("task_preset", "modular_kitchen"))
        if preset in ROBOCASA_PRESET_TO_TASK:
            converted = prepare_robocasa_robot_free_scene(
                preset, data_root=root, offline=offline
            )
            return PreparedSceneArtifacts(
                data_root=root,
                paths={
                    "usd": converted["usd_path"],
                    "scene_meta": converted["meta_path"],
                    "attribution": converted["attribution_path"],
                },
                metadata={
                    "scene_id": spec.scene_id,
                    "task_preset": preset,
                    "robocasa_meta": converted["meta"],
                },
            )
        clutter_level = str(resolved.get("clutter_level", "standard"))
        return prepare_data_assets(
            spec,
            root=root,
            required_subpaths=self._modular_subpaths(
                clutter_level=clutter_level,
                include_presentation=include_presentation,
                presentation_pack=presentation_pack,
            ),
            offline=offline,
            extra_metadata={"task_preset": "modular_kitchen"},
        )

    _COUNTER_HEIGHT_ANCHORS = frozenset(
        {
            "robot_mount_tabletop",
            "microwave_front",
            "countertop_prep_center",
            "island_center",
        }
    )

    @classmethod
    def _modular_anchors(
        cls, spec: SceneSpec, counter_h: float
    ) -> dict[str, SceneAnchorSpec]:
        anchors = dict(spec.anchor_map())
        for name in cls._COUNTER_HEIGHT_ANCHORS:
            base = anchors.get(name)
            if base is not None:
                anchors[name] = SceneAnchorSpec(
                    name=base.name,
                    pos=(base.pos[0], base.pos[1], float(counter_h)),
                    quat_xyzw=base.quat_xyzw,
                    role=base.role,
                    description=base.description,
                )
        return anchors

    def _build_modular_core(
        self,
        spec: SceneSpec,
        artifacts: PreparedSceneArtifacts,
        opts: SceneBuildOptions,
    ) -> tuple[
        list[Any],
        dict[str, tuple[float, float]],
        dict[str, SceneRegionSpec],
        dict[str, Any],
    ]:
        resolved = self._resolve_params(spec, opts.params)
        counter_h = float(resolved.get("counter_height_m", 0.82))
        clutter_level = str(resolved.get("clutter_level", "standard"))
        door_deg = float(resolved.get("door_initial_open_deg", 0.0))

        # L-shaped RoboCasa-style kitchen layout with a central navigation corridor.
        entities: list[Any] = [
            make_floor_cfg(
                "floor", size_xy=(7.0, 7.0), base_color=[0.52, 0.50, 0.47, 1.0]
            ),
            make_counter_cfg(
                "main_counter",
                size=(1.96, 0.72, counter_h),
                center_xy=(0.0, 0.40),
                base_color=[0.74, 0.62, 0.48, 1.0],
            ),
            make_counter_cfg(
                "side_counter",
                size=(0.68, 1.18, counter_h),
                center_xy=(-1.32, -0.25),
                base_color=[0.70, 0.58, 0.45, 1.0],
            ),
            make_counter_cfg(
                "island_counter",
                size=(1.16, 0.56, counter_h),
                center_xy=(0.25, -1.45),
                base_color=[0.46, 0.52, 0.58, 1.0],
            ),
            make_static_box_cfg(
                "backsplash_wall",
                size=(2.66, 0.08, 1.15),
                init_pos=(-0.34, 0.80, counter_h + 0.575),
                base_color=[0.90, 0.89, 0.86, 1.0],
                roughness=0.72,
            ),
            make_microwave_articulation(
                artifacts.paths["microwave"],
                uid="microwave",
                init_pos=(-0.54, 0.48, counter_h),
                door_open_rad=math.radians(door_deg),
            ),
            make_bedside_cabinet_articulation(
                artifacts.paths["cabinet"],
                uid="cabinet_drawer",
                init_pos=(1.22, 0.40, 0.0),
            ),
            make_drawer_articulation(
                artifacts.paths["drawer"],
                uid="storage_drawer",
                init_pos=(-1.32, -1.25, 0.0),
                init_rot=(0.0, 0.0, 0.0),
            ),
        ]

        tray_cfg, _tbmin, _tbmax = build_assembly_tray_cfg(
            artifacts.paths["kitchen_tray"],
            uid="kitchen_tray",
            init_pos=(-1.30, -0.22, counter_h),
            scale=0.85,
            needs_rendering=opts.needs_rendering,
        )
        entities.append(tray_cfg)

        props, prop_half_extents = build_kitchen_prop_pool(
            artifacts.paths, surface_z=counter_h, clutter_level=clutter_level
        )
        entities.extend(props)

        regions = {
            "countertop_prep_zone": SceneRegionSpec(
                name="countertop_prep_zone",
                bounds_min=(0.02, 0.12, counter_h),
                bounds_max=(0.90, 0.68, counter_h + 0.40),
                role="workspace",
                support_uid="main_counter",
                description="Right-hand main counter prep area clear of microwave door sweep.",
            ),
            "door_sweep_clearance": SceneRegionSpec(
                name="door_sweep_clearance",
                bounds_min=(-0.82, 0.04, counter_h),
                bounds_max=(-0.08, 0.46, counter_h + 0.40),
                role="exclusion",
                support_uid="main_counter",
                description="Exclusion zone kept clear so microwave door swings freely.",
            ),
            "navigation_corridor": SceneRegionSpec(
                name="navigation_corridor",
                bounds_min=(-0.85, -1.08, 0.0),
                bounds_max=(1.10, -0.04, 1.80),
                role="navigation",
                support_uid="floor",
                description="Obstacle-free mobile-manipulator base corridor between main counter and island.",
            ),
            "island_drop_zone": SceneRegionSpec(
                name="island_drop_zone",
                bounds_min=(-0.28, -1.68, counter_h),
                bounds_max=(0.78, -1.22, counter_h + 0.35),
                role="storage",
                support_uid="island_counter",
                description="Center island staging surface for mobile pick-and-place.",
            ),
        }
        return entities, prop_half_extents, regions, resolved

    def build_recipe(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
    ) -> Any | None:
        if artifacts.metadata.get("task_preset") != "modular_kitchen":
            return None
        from embodichain.lab.sim.scene import LayoutProblem, SceneFragment, SceneRecipe

        entities, prop_half_extents, regions, resolved = self._build_modular_core(
            spec, artifacts, options
        )
        counter_h = float(resolved.get("counter_height_m", 0.82))
        prep = regions["countertop_prep_zone"]
        by_uid = {cfg.uid: cfg for cfg in entities}
        seed_xy: dict[str, tuple[float, float]] = {}
        half_xy: dict[str, tuple[float, float]] = {}
        bounds_xy: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        recipe_entities = [by_uid["main_counter"]]
        for uid, (hx, hy) in prop_half_extents.items():
            cfg = by_uid[uid]
            recipe_entities.append(cfg)
            seed_xy[uid] = (float(cfg.init_pos[0]), float(cfg.init_pos[1]))
            pad = (hx + 0.015, hy + 0.015)
            half_xy[uid] = pad
            bounds_xy[uid] = (
                (prep.bounds_min[0], prep.bounds_min[1]),
                (prep.bounds_max[0], prep.bounds_max[1]),
            )
        dynamic_anchors = self._modular_anchors(spec, counter_h)
        anchors = {name: anchor.to_matrix() for name, anchor in dynamic_anchors.items()}
        return SceneRecipe(
            f"{spec.scene_id}/modular_kitchen/v1",
            SceneFragment(recipe_entities, anchors=anchors),
            LayoutProblem(
                support_uid="main_counter",
                seed_xy_by_uid=seed_xy,
                half_extents_xy_by_uid=half_xy,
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
        opts = _coerce_build_options(options)
        resolved = self._resolve_params(spec, opts.params)
        preset = str(resolved.get("task_preset", "modular_kitchen"))

        if preset in ROBOCASA_PRESET_TO_TASK:
            from embodichain.lab.sim.cfg import UsdImportCfg, UsdSourceCfg

            usd_path = artifacts.paths["usd"]
            meta = dict(artifacts.metadata.get("robocasa_meta", {}))
            cam_eye = meta.get("camera_eye")
            cam_target = meta.get("camera_target")
            cam = (
                (
                    (float(cam_eye[0]), float(cam_eye[1]), float(cam_eye[2])),
                    (float(cam_target[0]), float(cam_target[1]), float(cam_target[2])),
                )
                if cam_eye and cam_target
                else camera_pair(spec)
            )
            dynamic_anchors = dict(spec.anchor_map())
            raw_anchors = meta.get("anchors")
            if isinstance(raw_anchors, Mapping):
                for anchor_name, raw_anchor in raw_anchors.items():
                    if not isinstance(raw_anchor, Mapping) or "pos" not in raw_anchor:
                        continue
                    pos = tuple(float(v) for v in raw_anchor["pos"])
                    quat = tuple(
                        float(v)
                        for v in raw_anchor.get("quat_xyzw", (0.0, 0.0, 0.0, 1.0))
                    )
                    dynamic_anchors[str(anchor_name)] = SceneAnchorSpec(
                        name=str(anchor_name),
                        pos=pos,  # type: ignore[arg-type]
                        quat_xyzw=quat,  # type: ignore[arg-type]
                        role=str(raw_anchor.get("role", "generic")),
                        description=f"Measured in-room anchor from RoboCasa365 preset {preset!r}.",
                    )
            _, lights = build_presentation_bundle("clean-lab", artifact_paths={})
            return SceneBuildResult(
                usd_cfg=UsdImportCfg(
                    name=f"robocasa_{preset}",
                    source=UsdSourceCfg(file_path=str(usd_path)),
                ),
                lights=lights,
                camera_eye_target=cam,
                anchors=dynamic_anchors,
                regions=spec.region_map(),
                fingerprint=spec.fingerprint(
                    params=resolved,
                    seed=opts.seed,
                    presentation_pack=opts.presentation_pack,
                    physics_backend=opts.physics_backend,
                ),
                metadata={
                    "task_preset": preset,
                    "robocasa_task": ROBOCASA_PRESET_TO_TASK[preset],
                    "usd_path": str(usd_path),
                    "robot_stripped": True,
                    "license": "CC-BY-4.0",
                },
            )

        from embodichain.lab.sim.scene import SceneFragment, generate

        entities, prop_half_extents, regions, _ = self._build_modular_core(
            spec, artifacts, opts
        )
        recipe = self.build_recipe(spec, artifacts=artifacts, options=opts)
        layout_seed = (
            opts.seed
            if opts.seed is not None
            else int(resolved.get("layout_seed", spec.runtime.default_seed or 0))
        )
        by_uid = {cfg.uid: cfg for cfg in entities}
        metadata: dict[str, Any] = {
            "task_preset": "modular_kitchen",
            "clutter_level": resolved.get("clutter_level", "standard"),
            "counter_height_m": float(resolved.get("counter_height_m", 0.82)),
            "layout_seed": int(layout_seed),
        }
        if recipe is not None and layout_seed != 0:
            generated = generate(recipe, seed=int(layout_seed))
            if generated.fragment is not None:
                for solved in generated.fragment.entities:
                    if solved.uid in prop_half_extents:
                        by_uid[solved.uid].init_pos = tuple(
                            float(v) for v in solved.init_pos
                        )
                        by_uid[solved.uid].init_local_pose = None
                metadata["layout_status"] = generated.layout.status

        counter_h = float(resolved.get("counter_height_m", 0.82))
        dynamic_anchors = self._modular_anchors(spec, counter_h)
        anchors = {name: anchor.to_matrix() for name, anchor in dynamic_anchors.items()}
        fragment = SceneFragment(list(by_uid.values()), anchors=anchors)
        if opts.exclude_uids or opts.entity_overrides:
            fragment = apply_scene_entity_filters(
                fragment,
                exclude_uids=opts.exclude_uids,
                entity_overrides=opts.entity_overrides,
            )

        pack_id = opts.presentation_pack or "demo-studio"
        pres_fragment, lights = build_presentation_bundle(
            pack_id if opts.include_presentation else None,
            artifact_paths=artifacts.paths if opts.include_presentation else {},
        )
        return SceneBuildResult(
            fragment=fragment,
            presentation_fragment=pres_fragment,
            recipe=recipe,
            lights=lights,
            camera_eye_target=camera_pair(spec),
            anchors=dynamic_anchors,
            regions=regions,
            fingerprint=spec.fingerprint(
                params=resolved,
                seed=layout_seed,
                presentation_pack=pack_id if opts.include_presentation else None,
                physics_backend=opts.physics_backend,
            ),
            metadata=metadata,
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
        import numpy as np
        import trimesh
        from scipy.spatial.transform import Rotation

        from embodichain.lab.sim.scene.expansion import (
            SceneLayoutInput,
            SceneRandomizationPolicyCfg,
        )
        from embodichain.lab.sim.shapes import CubeCfg, CylinderCfg, MeshCfg

        if artifacts.metadata.get("task_preset") != "modular_kitchen":
            # Build proxy layout input from extracted RoboCasa free bodies on a virtual counter.
            meta = dict(artifacts.metadata.get("robocasa_meta", {}))
            free_bodies = meta.get("free_bodies") or [
                {
                    "uid": "kitchen_prop_0",
                    "pos": [0.2, 0.2, 0.94],
                    "quat_xyzw": [0, 0, 0, 1],
                }
            ]
            box = trimesh.creation.box(extents=[1.6, 0.7, 0.04])
            prop_box = trimesh.creation.box(extents=[0.07, 0.07, 0.09])
            z_support = min(float(b["pos"][2]) for b in free_bodies) - 0.06
            cx = float(np.mean([float(b["pos"][0]) for b in free_bodies]))
            cy = float(np.mean([float(b["pos"][1]) for b in free_bodies]))
            support_pose = np.eye(4, dtype=np.float64)
            support_pose[:3, 3] = [cx, cy, z_support]
            poses = {"counter_surface": support_pose}
            vertices = {"counter_surface": np.asarray(box.vertices, dtype=np.float64)}
            faces = {"counter_surface": np.asarray(box.faces, dtype=np.int64)}
            parents: dict[str, str] = {}
            movable: list[str] = []
            for item in free_bodies:
                uid = str(item["uid"])
                mat = np.eye(4, dtype=np.float64)
                mat[:3, 3] = [float(v) for v in item["pos"]]
                poses[uid] = mat
                vertices[uid] = np.asarray(prop_box.vertices, dtype=np.float64)
                faces[uid] = np.asarray(prop_box.faces, dtype=np.int64)
                parents[uid] = "counter_surface"
                movable.append(uid)
            layout_input = SceneLayoutInput(
                scene_id=spec.scene_id,
                support_uid="counter_surface",
                poses=poses,
                vertices=vertices,
                faces=faces,
                parent_by_uid=parents,
                movable_entity_ids=tuple(movable),
            )
            return layout_input, SceneRandomizationPolicyCfg(
                backend="batched", device="cpu", collision_margin_m=0.015
            )

        entities, prop_half_extents, regions, _ = self._build_modular_core(
            spec, artifacts, options
        )
        prep = regions["countertop_prep_zone"]
        poses: dict[str, np.ndarray] = {}
        vertices: dict[str, np.ndarray] = {}
        faces: dict[str, np.ndarray] = {}
        parent_by_uid: dict[str, str] = {}
        movable: list[str] = []

        for cfg in entities:
            uid = str(cfg.uid)
            if uid != "main_counter" and uid not in prop_half_extents:
                continue
            shape = getattr(cfg, "shape", None)
            if isinstance(shape, CubeCfg):
                mesh = trimesh.creation.box(extents=[float(v) for v in shape.size])
                v_arr = np.asarray(mesh.vertices, dtype=np.float64)
                f_arr = np.asarray(mesh.faces, dtype=np.int64)
            elif isinstance(shape, CylinderCfg):
                mesh = trimesh.creation.cylinder(
                    radius=float(shape.radius),
                    height=2.0 * float(shape.half_height),
                    sections=20,
                )
                v_arr = np.asarray(mesh.vertices, dtype=np.float64)
                f_arr = np.asarray(mesh.faces, dtype=np.int64)
            elif isinstance(shape, MeshCfg) and shape.vertices is not None:
                v_arr = np.asarray(shape.vertices, dtype=np.float64)
                f_arr = np.asarray(shape.triangles, dtype=np.int64)
            else:
                continue
            mat = np.eye(4, dtype=np.float64)
            mat[:3, :3] = Rotation.from_euler(
                "XYZ", cfg.init_rot, degrees=True
            ).as_matrix()
            mat[:3, 3] = np.asarray(cfg.init_pos, dtype=np.float64)
            poses[uid] = mat
            vertices[uid] = v_arr
            faces[uid] = f_arr
            if uid != "main_counter":
                parent_by_uid[uid] = "main_counter"
                movable.append(uid)

        layout_input = SceneLayoutInput(
            scene_id=spec.scene_id,
            support_uid="main_counter",
            poses=poses,
            vertices=vertices,
            faces=faces,
            parent_by_uid=parent_by_uid,
            movable_entity_ids=tuple(movable),
            main_support_bounds=[
                [prep.bounds_min[0], prep.bounds_min[1], prep.bounds_min[2]],
                [prep.bounds_max[0], prep.bounds_max[1], prep.bounds_min[2]],
            ],
        )
        policy = SceneRandomizationPolicyCfg(
            backend="batched",
            device="cpu",
            collision_margin_m=0.015,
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
            ConstrainedExpansionSpec,
            EntityPlacementSpec,
            MinPairwiseClearance,
            PlanarBoxExclusion,
            PlanarRegionConstraint,
            sample_constrained_variants,
        )

        preset_name = preset_id or "counter_clutter"
        preset = spec.expansion_preset_map().get(preset_name)
        if artifacts.metadata.get("task_preset") != "modular_kitchen":
            meta = dict(artifacts.metadata.get("robocasa_meta", {}))
            free_bodies = meta.get("free_bodies") or []
            placements: list[EntityPlacementSpec] = []
            seen_uids: set[str] = set()
            for item in free_bodies[:6]:
                uid = str(item["uid"])
                if uid in seen_uids:
                    continue
                seen_uids.add(uid)
                px, py, pz = (
                    float(item["pos"][0]),
                    float(item["pos"][1]),
                    float(item["pos"][2]),
                )
                placements.append(
                    EntityPlacementSpec(
                        entity_uid=uid,
                        nominal_pos=(px, py, pz),
                        region=PlanarRegionConstraint(
                            bounds_min_xy=(px - 0.08, py - 0.06),
                            bounds_max_xy=(px + 0.08, py + 0.06),
                        ),
                    )
                )
            exp_spec = ConstrainedExpansionSpec(
                scene_id=spec.scene_id,
                placements=tuple(placements),
                metadata=(("preset_id", preset_name), ("robocasa_usd", "true")),
            )
            return sample_constrained_variants(
                exp_spec, seed=int(seed), candidate_count=max(1, int(candidate_count))
            )

        entities, prop_half_extents, regions, _ = self._build_modular_core(
            spec, artifacts, options
        )
        by_uid = {cfg.uid: cfg for cfg in entities}
        prep = regions["countertop_prep_zone"]
        excl = regions["door_sweep_clearance"]

        placements = [
            EntityPlacementSpec(
                entity_uid=uid,
                nominal_pos=tuple(float(v) for v in by_uid[uid].init_pos),
                half_extents_xy=(float(hx), float(hy)),
            )
            for uid, (hx, hy) in prop_half_extents.items()
        ]
        physics_ranges = (
            {
                uid: dict(ranges)
                for uid, ranges in preset.physics_ranges.items()
                if uid in by_uid
            }
            if preset is not None
            else {}
        )
        joint_init_ranges = (
            {
                uid: dict(ranges)
                for uid, ranges in preset.joint_init_ranges.items()
                if uid in by_uid
            }
            if preset is not None
            else {}
        )
        asset_swap_slots = (
            {
                uid: tuple(choices)
                for uid, choices in preset.asset_swap_slots.items()
                if uid in by_uid
            }
            if preset is not None
            else {}
        )
        exp_spec = ConstrainedExpansionSpec(
            scene_id=spec.scene_id,
            placements=tuple(placements),
            default_region=PlanarRegionConstraint(
                bounds_min_xy=(prep.bounds_min[0], prep.bounds_min[1]),
                bounds_max_xy=(prep.bounds_max[0], prep.bounds_max[1]),
                margin_m=0.02,
            ),
            exclusions=(
                PlanarBoxExclusion(
                    bounds_min_xy=(excl.bounds_min[0], excl.bounds_min[1]),
                    bounds_max_xy=(excl.bounds_max[0], excl.bounds_max[1]),
                    margin_m=0.01,
                ),
            ),
            pairwise_clearance=MinPairwiseClearance(0.025, metric="aabb"),
            physics_ranges=physics_ranges,
            joint_init_ranges=joint_init_ranges,
            asset_swap_slots=asset_swap_slots,
            metadata=(
                ("preset_id", preset_name),
                ("door_sweep_clearance_enforced", "true"),
            ),
        )
        return sample_constrained_variants(
            exp_spec, seed=int(seed), candidate_count=max(1, int(candidate_count))
        )

    def export_editable_gensim(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
        output_dir: Path,
    ) -> Path:
        task_preset = str(artifacts.metadata.get("task_preset", "modular_kitchen"))
        if task_preset != "modular_kitchen":
            raise ValueError(
                f"Converted RoboCasa365 USD preset {task_preset!r} cannot be exported "
                "as a portable or editable GenSim scene_export/ bundle; load the "
                "converted USD directly or select task_preset='modular_kitchen'."
            )

        build = self.build_scene(spec, artifacts=artifacts, options=options)
        assert build.fragment is not None
        parents = {
            cfg.uid: "main_counter"
            for cfg in build.fragment.entities
            if getattr(cfg, "body_type", None) == "dynamic"
        }
        return export_fragment_to_gensim(
            spec,
            build.fragment,
            output_dir=output_dir,
            support_uid="main_counter",
            parent_by_uid=parents,
            metadata=build.metadata,
            anchors=build.anchors or None,
            regions=build.regions or None,
        )


class KitchenWorkcellSceneProvider:
    """Interactive SimReady kitchen appliance workcell (preserved & upgraded)."""

    def _required_subpaths(
        self, *, include_presentation: bool, presentation_pack: str | None = None
    ) -> dict[str, str]:
        required = {
            "microwave": "Microwave/microwave.urdf",
            "cabinet": "BedsideCabinet/bedside_cabinet.urdf",
            "coffee_cup": "CoffeeCup/cup.ply",
        }
        if include_presentation:
            pack = presentation_pack or "demo-studio"
            required.update(presentation_subpaths(pack))
        return required

    def artifact_status(
        self, spec: SceneSpec, *, data_root: Path | None = None
    ) -> SceneArtifactStatus:
        root = resolve_data_root(data_root)
        return status_for_data_assets(
            spec,
            root=root,
            required_subpaths=self._required_subpaths(include_presentation=False),
        )

    def prepare(
        self,
        spec: SceneSpec,
        *,
        data_root: Path | None = None,
        offline: bool = False,
        include_presentation: bool = False,
        presentation_pack: str | None = None,
        **_kwargs: Any,
    ) -> PreparedSceneArtifacts:
        root = resolve_data_root(data_root)
        return prepare_data_assets(
            spec,
            root=root,
            required_subpaths=self._required_subpaths(
                include_presentation=include_presentation,
                presentation_pack=presentation_pack,
            ),
            offline=offline,
        )

    def _build_entities(self, artifacts: PreparedSceneArtifacts) -> list[Any]:
        from embodichain.lab.sim.cfg import RigidBodyPhysicsCfg, RigidObjectCfg
        from embodichain.lab.sim.material import VisualMaterialCfg
        from embodichain.lab.sim.shapes import CubeCfg, MeshCfg

        return [
            make_floor_cfg("floor", size_xy=(6.0, 6.0)),
            make_counter_cfg(
                "work_counter",
                size=(1.40, 0.72, 0.40),
                center_xy=(0.0, 0.36),
            ),
            make_pedestal_cfg(
                "robot_pedestal",
                size=(0.36, 0.36, 0.40),
                center_xy=(0.0, -0.45),
            ),
            make_microwave_articulation(
                artifacts.paths["microwave"],
                uid="microwave",
                init_pos=(-0.34, 0.44, 0.40),
            ),
            make_bedside_cabinet_articulation(
                artifacts.paths["cabinet"],
                uid="cabinet_drawer",
                init_pos=(0.98, 0.36, 0.0),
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
                shape=CubeCfg(
                    size=[0.05, 0.05, 0.05],
                    visual_material=VisualMaterialCfg(
                        base_color=[0.84, 0.36, 0.22, 1.0], roughness=0.5
                    ),
                ),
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
                shape=CubeCfg(
                    size=[0.06, 0.04, 0.08],
                    visual_material=VisualMaterialCfg(
                        base_color=[0.24, 0.56, 0.42, 1.0], roughness=0.48
                    ),
                ),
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

    def build_recipe(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
    ) -> Any:
        del options
        from embodichain.lab.sim.scene import LayoutProblem, SceneFragment, SceneRecipe

        entities = self._build_entities(artifacts)
        by_uid = {cfg.uid: cfg for cfg in entities}
        movable = ("coffee_cup", "prep_block", "condiment_box")
        anchors = {anchor.name: anchor.to_matrix() for anchor in spec.anchors}
        return SceneRecipe(
            "kitchen-appliance-workcell/v1",
            SceneFragment(
                [by_uid["work_counter"], *(by_uid[u] for u in movable)],
                anchors=anchors,
            ),
            LayoutProblem(
                support_uid="work_counter",
                seed_xy_by_uid={
                    u: (float(by_uid[u].init_pos[0]), float(by_uid[u].init_pos[1]))
                    for u in movable
                },
                half_extents_xy_by_uid={
                    "coffee_cup": (0.045, 0.045),
                    "prep_block": (0.04, 0.04),
                    "condiment_box": (0.045, 0.035),
                },
                bounds_xy_by_uid={u: ((0.06, 0.14), (0.62, 0.62)) for u in movable},
            ),
        )

    def build_scene(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: Any,
    ) -> SceneBuildResult:
        from embodichain.lab.sim.scene import SceneFragment

        opts = _coerce_build_options(options)
        entities = self._build_entities(artifacts)
        anchors = {anchor.name: anchor.to_matrix() for anchor in spec.anchors}
        fragment = SceneFragment(entities, anchors=anchors)
        if opts.exclude_uids or opts.entity_overrides:
            fragment = apply_scene_entity_filters(
                fragment,
                exclude_uids=opts.exclude_uids,
                entity_overrides=opts.entity_overrides,
            )
        pack_id = opts.presentation_pack or "demo-studio"
        pres_fragment, lights = build_presentation_bundle(
            pack_id if opts.include_presentation else None,
            artifact_paths=artifacts.paths if opts.include_presentation else {},
        )
        return SceneBuildResult(
            fragment=fragment,
            presentation_fragment=pres_fragment,
            recipe=self.build_recipe(spec, artifacts=artifacts, options=opts),
            lights=lights,
            camera_eye_target=camera_pair(spec),
            regions=spec.region_map(),
            fingerprint=spec.fingerprint(
                seed=opts.seed,
                presentation_pack=pack_id if opts.include_presentation else None,
                physics_backend=opts.physics_backend,
            ),
            metadata={"workcell": "kitchen-appliance-workcell"},
        )

    def export_editable_gensim(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
        output_dir: Path,
    ) -> Path:
        build = self.build_scene(spec, artifacts=artifacts, options=options)
        assert build.fragment is not None
        parents = {
            "coffee_cup": "work_counter",
            "prep_block": "work_counter",
            "condiment_box": "work_counter",
        }
        return export_fragment_to_gensim(
            spec,
            build.fragment,
            output_dir=output_dir,
            support_uid="work_counter",
            parent_by_uid=parents,
            metadata=build.metadata,
            anchors=build.anchors or None,
            regions=build.regions or None,
        )
