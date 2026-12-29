# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Tabletop precision, industrial assembly, and storage workcell scene providers."""

from __future__ import annotations

from collections.abc import Mapping
import json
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
from embodichain.scene_registry import SceneRegionSpec, SceneSpec

from ..prefabs._assets import (
    camera_pair,
    data_root as resolve_data_root,
    load_zup_mesh,
    prepare_data_assets,
    status_for_data_assets,
)
from ..prefabs._furniture import (
    make_drawer_articulation,
    make_floor_cfg,
    make_pedestal_cfg,
    make_static_box_cfg,
    make_workbench_cfg,
)
from ..prefabs._object_pools import build_assembly_bin_cfg, build_assembly_tray_cfg
from ..prefabs._presentations import build_presentation_bundle, presentation_subpaths
from ._parts import (
    build_fixture_plate_mesh,
    build_hex_block_mesh,
    build_locator_pin_mesh,
    build_peg_mesh,
    build_sleeve_mesh,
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


class IndustrialAssemblyWorkbenchSceneProvider:
    """Canonical Domain-2 Tabletop Precision & Industrial Assembly scene provider.

    Combines a heavy steel workbench, a procedural parametric precision socket
    fixture plate (configurable ``hole_shape`` & ``clearance_mm``), matching
    peg and assembly parts, static ``PlasticTray`` & ``ContainerMetal`` bins,
    an optional articulated side ``Drawer``, and render-only workshop/clean-lab
    presentation packs.
    """

    def _resolve_params(
        self, spec: SceneSpec, params: Mapping[str, Any] | None
    ) -> dict[str, Any]:
        return spec.resolve_params(params) if spec.params else dict(params or {})

    def _required_subpaths(
        self,
        *,
        include_drawer: bool,
        include_presentation: bool,
        presentation_pack: str | None,
    ) -> dict[str, str]:
        required = {
            "parts_tray": "PlasticTray/plastic_tray.glb",
            "metal_bin": "ContainerMetal/container_metal.obj",
        }
        if include_drawer:
            required["tool_drawer"] = "Drawer/model_split_links_with_inertials.urdf"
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
            required_subpaths=self._required_subpaths(
                include_drawer=bool(defaults.get("include_drawer", True)),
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
        return prepare_data_assets(
            spec,
            root=root,
            required_subpaths=self._required_subpaths(
                include_drawer=bool(resolved.get("include_drawer", True)),
                include_presentation=include_presentation,
                presentation_pack=presentation_pack,
            ),
            offline=offline,
        )

    def _build_core(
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
        from embodichain.lab.sim.cfg import RigidBodyPhysicsCfg, RigidObjectCfg
        from embodichain.lab.sim.material import VisualMaterialCfg
        from embodichain.lab.sim.shapes import MeshCfg, MeshCollisionCfg

        resolved = self._resolve_params(spec, opts.params)
        hole_shape = str(resolved.get("hole_shape", "round"))
        clearance_mm = float(resolved.get("clearance_mm", 2.0))
        part_count = int(resolved.get("part_count", 4))
        include_drawer = bool(resolved.get("include_drawer", True))

        bench_z = 0.75
        peg_radius_m = 0.015

        fixture_verts, fixture_faces = build_fixture_plate_mesh(
            hole_shape=hole_shape,
            peg_radius_m=peg_radius_m,
            clearance_mm=clearance_mm,
        )
        peg_verts, peg_faces = build_peg_mesh(
            hole_shape=hole_shape,
            peg_radius_m=peg_radius_m,
            peg_height_m=0.072,
        )

        entities: list[Any] = [
            make_floor_cfg(
                "floor", size_xy=(6.5, 6.5), base_color=[0.36, 0.38, 0.41, 1.0]
            ),
            make_workbench_cfg(
                "assembly_workbench",
                size=(1.44, 0.80, bench_z),
                center_xy=(0.0, 0.30),
            ),
            RigidObjectCfg(
                uid="fixture_plate",
                shape=MeshCfg(
                    vertices=fixture_verts,
                    triangles=fixture_faces,
                    collision=MeshCollisionCfg(approximation="triangle_mesh"),
                    visual_material=VisualMaterialCfg(
                        base_color=[0.20, 0.46, 0.76, 1.0],
                        metallic=0.65,
                        roughness=0.32,
                    ),
                ),
                body_type="static",
                init_pos=(0.0, 0.28, bench_z),
                init_rot=(0.0, 0.0, 0.0),
                attrs=RigidBodyPhysicsCfg.from_dict(
                    {
                        "material_props": {
                            "static_friction": 0.65,
                            "dynamic_friction": 0.55,
                            "restitution": 0.0,
                        }
                    }
                ),
            ),
        ]

        tray_cfg, _tbmin, _tbmax = build_assembly_tray_cfg(
            artifacts.paths["parts_tray"],
            uid="parts_tray",
            init_pos=(-0.48, 0.34, bench_z),
            scale=0.85,
            needs_rendering=opts.needs_rendering,
        )
        bin_cfg, _bbmin, _bbmax = build_assembly_bin_cfg(
            artifacts.paths["metal_bin"],
            uid="metal_bin",
            init_pos=(0.48, 0.34, bench_z),
            scale=0.82,
            needs_rendering=opts.needs_rendering,
        )
        entities.extend([tray_cfg, bin_cfg])

        if include_drawer and "tool_drawer" in artifacts.paths:
            entities.append(
                make_drawer_articulation(
                    artifacts.paths["tool_drawer"],
                    uid="tool_drawer",
                    init_pos=(1.08, 0.30, 0.0),
                    init_rot=(0.0, 0.0, 0.0),
                )
            )

        part_physics = lambda mass: RigidBodyPhysicsCfg.from_dict(
            {
                "mass_props": {"mass": float(mass)},
                "material_props": {
                    "static_friction": 0.75,
                    "dynamic_friction": 0.65,
                    "restitution": 0.0,
                },
            }
        )

        # Build deterministic dynamic industrial assembly parts resting cleanly
        # in the front precision staging zone (reachable by single or dual arms).
        pin_verts, pin_faces = build_locator_pin_mesh()
        hex_verts, hex_faces = build_hex_block_mesh()
        sleeve_verts, sleeve_faces = build_sleeve_mesh()

        part_specs: list[
            tuple[
                str,
                Any,
                Any,
                list[float],
                tuple[float, float],
                float,
                tuple[float, float],
            ]
        ] = [
            (
                "target_peg",
                peg_verts,
                peg_faces,
                [0.92, 0.48, 0.14, 1.0],
                (-0.22, 0.12),
                0.08,
                (0.022, 0.022),
            ),
            (
                "locator_pin_1",
                pin_verts,
                pin_faces,
                [0.86, 0.72, 0.24, 1.0],
                (-0.14, 0.06),
                0.05,
                (0.018, 0.018),
            ),
            (
                "hex_block_1",
                hex_verts,
                hex_faces,
                [0.16, 0.68, 0.58, 1.0],
                (0.22, 0.12),
                0.09,
                (0.026, 0.026),
            ),
            (
                "sleeve_1",
                sleeve_verts,
                sleeve_faces,
                [0.74, 0.77, 0.80, 1.0],
                (0.16, 0.05),
                0.07,
                (0.024, 0.024),
            ),
            (
                "locator_pin_2",
                pin_verts,
                pin_faces,
                [0.82, 0.30, 0.34, 1.0],
                (-0.26, 0.04),
                0.05,
                (0.018, 0.018),
            ),
            (
                "hex_block_2",
                hex_verts,
                hex_faces,
                [0.34, 0.54, 0.86, 1.0],
                (0.28, 0.05),
                0.09,
                (0.026, 0.026),
            ),
        ]

        part_half_extents: dict[str, tuple[float, float]] = {}
        for uid, verts, faces, color, (px, py), mass, half_xy in part_specs[
            :part_count
        ]:
            entities.append(
                RigidObjectCfg(
                    uid=uid,
                    shape=MeshCfg(
                        vertices=verts,
                        triangles=faces,
                        collision=MeshCollisionCfg(approximation="convex_hull"),
                        visual_material=VisualMaterialCfg(
                            base_color=color, metallic=0.55, roughness=0.35
                        ),
                    ),
                    body_type="dynamic",
                    init_pos=(px, py, bench_z + 0.001),
                    init_rot=(0.0, 0.0, 0.0),
                    attrs=part_physics(mass),
                )
            )
            part_half_extents[uid] = half_xy

        regions = {
            "assembly_zone": SceneRegionSpec(
                name="assembly_zone",
                bounds_min=(-0.34, -0.02, bench_z),
                bounds_max=(0.34, 0.56, bench_z + 0.35),
                role="workspace",
                support_uid="assembly_workbench",
                description="Central precision peg-in-hole assembly workspace around fixture_plate.",
            ),
            "parts_staging_zone": SceneRegionSpec(
                name="parts_staging_zone",
                bounds_min=(-0.32, 0.00, bench_z),
                bounds_max=(0.32, 0.16, bench_z + 0.20),
                role="workspace",
                support_uid="assembly_workbench",
                description="Front staging strip for precision pegs, pins, and blocks.",
            ),
            "parts_pickup_tray": SceneRegionSpec(
                name="parts_pickup_tray",
                bounds_min=(-0.62, 0.24, bench_z),
                bounds_max=(-0.34, 0.44, bench_z + 0.15),
                role="storage",
                support_uid="parts_tray",
                description="Incoming component tray on left wing of workbench.",
            ),
            "output_bin_zone": SceneRegionSpec(
                name="output_bin_zone",
                bounds_min=(0.36, 0.22, bench_z),
                bounds_max=(0.60, 0.46, bench_z + 0.15),
                role="storage",
                support_uid="metal_bin",
                description="Finished assembly output bin on right wing of workbench.",
            ),
            "fixture_mount_pad": SceneRegionSpec(
                name="fixture_mount_pad",
                bounds_min=(-0.10, 0.18, bench_z),
                bounds_max=(0.10, 0.38, bench_z + 0.08),
                role="exclusion",
                support_uid="assembly_workbench",
                description="Occupied footprint of fixture_plate kept clear by parts randomization.",
            ),
        }
        return entities, part_half_extents, regions, resolved

    def build_recipe(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
    ) -> Any:
        from embodichain.lab.sim.scene import LayoutProblem, SceneFragment, SceneRecipe

        entities, part_half_extents, regions, _ = self._build_core(
            spec, artifacts, options
        )
        staging = regions["parts_staging_zone"]
        by_uid = {cfg.uid: cfg for cfg in entities}
        seed_xy: dict[str, tuple[float, float]] = {}
        half_xy: dict[str, tuple[float, float]] = {}
        bounds_xy: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        recipe_entities = [by_uid["assembly_workbench"]]
        for uid, (hx, hy) in part_half_extents.items():
            cfg = by_uid[uid]
            recipe_entities.append(cfg)
            seed_xy[uid] = (float(cfg.init_pos[0]), float(cfg.init_pos[1]))
            pad = (hx + 0.015, hy + 0.015)
            half_xy[uid] = pad
            bounds_xy[uid] = (
                (staging.bounds_min[0], staging.bounds_min[1]),
                (staging.bounds_max[0], staging.bounds_max[1]),
            )
        anchors = {anchor.name: anchor.to_matrix() for anchor in spec.anchors}
        return SceneRecipe(
            f"{spec.scene_id}/v1",
            SceneFragment(recipe_entities, anchors=anchors),
            LayoutProblem(
                support_uid="assembly_workbench",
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
        from embodichain.lab.sim.scene import SceneFragment, generate

        opts = _coerce_build_options(options)
        entities, part_half_extents, regions, resolved = self._build_core(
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
            "hole_shape": str(resolved.get("hole_shape", "round")),
            "clearance_mm": float(resolved.get("clearance_mm", 2.0)),
            "part_count": int(resolved.get("part_count", 4)),
            "include_drawer": bool(resolved.get("include_drawer", True)),
            "layout_seed": int(layout_seed),
        }
        if layout_seed != 0:
            generated = generate(recipe, seed=int(layout_seed))
            if generated.fragment is not None:
                for solved in generated.fragment.entities:
                    if solved.uid in part_half_extents:
                        by_uid[solved.uid].init_pos = tuple(
                            float(v) for v in solved.init_pos
                        )
                        by_uid[solved.uid].init_local_pose = None
                metadata["layout_status"] = generated.layout.status

        anchors = {anchor.name: anchor.to_matrix() for anchor in spec.anchors}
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
        import numpy as np
        import trimesh
        from scipy.spatial.transform import Rotation

        from embodichain.lab.sim.scene.expansion import (
            SceneLayoutInput,
            SceneRandomizationPolicyCfg,
        )
        from embodichain.lab.sim.shapes import CubeCfg, MeshCfg

        entities, part_half_extents, regions, _ = self._build_core(
            spec, artifacts, options
        )
        staging = regions["parts_staging_zone"]
        include_fixture = preset_id == "fixture_and_parts"
        poses: dict[str, np.ndarray] = {}
        vertices: dict[str, np.ndarray] = {}
        faces: dict[str, np.ndarray] = {}
        parent_by_uid: dict[str, str] = {}
        movable: list[str] = []

        for cfg in entities:
            uid = str(cfg.uid)
            if (
                uid != "assembly_workbench"
                and uid != "fixture_plate"
                and uid not in part_half_extents
            ):
                continue
            shape = getattr(cfg, "shape", None)
            if isinstance(shape, CubeCfg):
                mesh = trimesh.creation.box(extents=[float(v) for v in shape.size])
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
            if uid != "assembly_workbench":
                parent_by_uid[uid] = "assembly_workbench"
                if uid in part_half_extents or include_fixture:
                    movable.append(uid)

        layout_input = SceneLayoutInput(
            scene_id=spec.scene_id,
            support_uid="assembly_workbench",
            poses=poses,
            vertices=vertices,
            faces=faces,
            parent_by_uid=parent_by_uid,
            movable_entity_ids=tuple(movable),
            main_support_bounds=[
                [staging.bounds_min[0], staging.bounds_min[1], staging.bounds_min[2]],
                [staging.bounds_max[0], staging.bounds_max[1], staging.bounds_min[2]],
            ],
        )
        policy = SceneRandomizationPolicyCfg(
            backend="batched",
            device="cpu",
            collision_margin_m=0.02,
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

        preset_name = preset_id or "parts_tray_randomization"
        preset = spec.expansion_preset_map().get(preset_name)
        entities, part_half_extents, regions, _ = self._build_core(
            spec, artifacts, options
        )
        by_uid = {cfg.uid: cfg for cfg in entities}
        staging = regions["parts_staging_zone"]
        fixture_pad = regions["fixture_mount_pad"]

        # Minimum gripper approach clearance around every part (3.5 cm).
        gripper_margin = 0.035
        placements: list[EntityPlacementSpec] = []
        static_exclusions: tuple[PlanarBoxExclusion, ...] = ()

        if preset_name == "fixture_and_parts":
            placements.append(
                EntityPlacementSpec(
                    entity_uid="fixture_plate",
                    nominal_pos=tuple(
                        float(v) for v in by_uid["fixture_plate"].init_pos
                    ),
                    region=PlanarRegionConstraint(
                        bounds_min_xy=(-0.06, 0.24),
                        bounds_max_xy=(0.06, 0.34),
                    ),
                    yaw_range_rad=(-math.radians(20.0), math.radians(20.0)),
                    ignore_global_exclusions=True,
                    dynamic_exclusion_half_extents_xy=(0.11, 0.11),
                    participates_in_pairwise_clearance=False,
                )
            )
        else:
            static_exclusions = (
                PlanarBoxExclusion(
                    bounds_min_xy=(
                        fixture_pad.bounds_min[0],
                        fixture_pad.bounds_min[1],
                    ),
                    bounds_max_xy=(
                        fixture_pad.bounds_max[0],
                        fixture_pad.bounds_max[1],
                    ),
                ),
            )

        for uid, (hx, hy) in part_half_extents.items():
            placements.append(
                EntityPlacementSpec(
                    entity_uid=uid,
                    nominal_pos=tuple(float(v) for v in by_uid[uid].init_pos),
                    half_extents_xy=(float(hx), float(hy)),
                )
            )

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
                bounds_min_xy=(staging.bounds_min[0], staging.bounds_min[1]),
                bounds_max_xy=(staging.bounds_max[0], staging.bounds_max[1]),
                margin_m=0.015,
            ),
            exclusions=static_exclusions,
            pairwise_clearance=MinPairwiseClearance(gripper_margin, metric="euclidean"),
            physics_ranges=physics_ranges,
            joint_init_ranges=joint_init_ranges,
            asset_swap_slots=asset_swap_slots,
            metadata=(
                ("preset_id", preset_name),
                ("gripper_clearance_m", f"{gripper_margin:.3f}"),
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
        build = self.build_scene(spec, artifacts=artifacts, options=options)
        assert build.fragment is not None
        parents = {
            cfg.uid: "assembly_workbench"
            for cfg in build.fragment.entities
            if cfg.uid not in {"floor", "assembly_workbench", "tool_drawer"}
        }
        return export_fragment_to_gensim(
            spec,
            build.fragment,
            output_dir=output_dir,
            support_uid="assembly_workbench",
            parent_by_uid=parents,
            metadata=build.metadata,
            anchors=build.anchors or None,
            regions=build.regions or None,
        )


class CabinetStorageWorkcellSceneProvider:
    """Reusable articulated drawer-storage physical workcell (preserved & upgraded)."""

    def artifact_status(
        self, spec: SceneSpec, *, data_root: Path | None = None
    ) -> SceneArtifactStatus:
        root = resolve_data_root(data_root)
        return status_for_data_assets(
            spec,
            root=root,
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
        **_kwargs: Any,
    ) -> PreparedSceneArtifacts:
        root = resolve_data_root(data_root)
        return prepare_data_assets(
            spec,
            root=root,
            required_subpaths={
                "drawer": "Drawer/model_split_links_with_inertials.urdf"
            },
            offline=offline,
        )

    def _build_entities(self, artifacts: PreparedSceneArtifacts) -> list[Any]:
        from embodichain.lab.sim.cfg import RigidBodyPhysicsCfg, RigidObjectCfg
        from embodichain.lab.sim.material import VisualMaterialCfg
        from embodichain.lab.sim.shapes import CubeCfg

        return [
            make_static_box_cfg(
                "pickup_table",
                size=(0.25, 0.25, 0.40),
                init_pos=(-0.35, 0.45, 0.20),
                base_color=[0.66, 0.62, 0.56, 1.0],
            ),
            make_pedestal_cfg(
                "robot_pedestal",
                size=(0.25, 0.25, 0.20),
                center_xy=(-0.10, 0.0),
            ),
            RigidObjectCfg(
                uid="cube",
                shape=CubeCfg(
                    size=[0.05, 0.05, 0.05],
                    visual_material=VisualMaterialCfg(
                        base_color=[0.88, 0.34, 0.22, 1.0], roughness=0.45
                    ),
                ),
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
            make_drawer_articulation(
                artifacts.paths["drawer"],
                uid="drawer",
                init_pos=(-1.10, 0.0, 0.0),
                init_rot=(0.0, 0.0, 90.0),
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
        anchors = {anchor.name: anchor.to_matrix() for anchor in spec.anchors}
        return SceneRecipe(
            "cabinet-storage-workcell/v1",
            SceneFragment([by_uid["pickup_table"], by_uid["cube"]], anchors=anchors),
            LayoutProblem(
                support_uid="pickup_table",
                seed_xy_by_uid={"cube": (-0.35, 0.45)},
                half_extents_xy_by_uid={"cube": (0.035, 0.035)},
                bounds_xy_by_uid={"cube": ((-0.43, 0.37), (-0.27, 0.53))},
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
        _, lights = build_presentation_bundle(None, artifact_paths={})
        return SceneBuildResult(
            fragment=fragment,
            recipe=self.build_recipe(spec, artifacts=artifacts, options=opts),
            lights=lights,
            camera_eye_target=camera_pair(spec),
            regions=spec.region_map(),
            fingerprint=spec.fingerprint(
                seed=opts.seed, physics_backend=opts.physics_backend
            ),
            metadata={"workcell": "cabinet-storage-workcell"},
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
        return export_fragment_to_gensim(
            spec,
            build.fragment,
            output_dir=output_dir,
            support_uid="pickup_table",
            parent_by_uid={"cube": "pickup_table"},
            metadata=build.metadata,
            anchors=build.anchors or None,
            regions=build.regions or None,
        )


class TabletopFourBasesSceneProvider:
    """Seeded procedural tabletop layout built from ``TabletopFourBases``."""

    def artifact_status(
        self, spec: SceneSpec, *, data_root: Path | None = None
    ) -> SceneArtifactStatus:
        root = resolve_data_root(data_root)
        return status_for_data_assets(
            spec,
            root=root,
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
        **_kwargs: Any,
    ) -> PreparedSceneArtifacts:
        root = resolve_data_root(data_root)
        return prepare_data_assets(
            spec,
            root=root,
            required_subpaths={
                "scene_config": "TabletopFourBases/scene_export/scene_config.json",
                "scene_graph": "TabletopFourBases/scene_export/scene_graph.json",
            },
            offline=offline,
        )

    def _load_tabletop_entities(
        self, artifacts: PreparedSceneArtifacts, *, needs_rendering: bool
    ) -> tuple[
        dict[str, Any], list[str], dict[str, tuple[float, float]], dict[str, list[str]]
    ]:
        from embodichain.lab.sim.cfg import (
            RigidBodyPhysicsCfg,
            RigidObjectCfg,
            VisualElementCfg,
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
                scale = tuple(
                    float(v) for v in entry.get("body_scale", (1.0, 1.0, 1.0))
                )
                verts_zup, faces, bmin, bmax = load_zup_mesh(
                    mesh_path, scale=scale, source_up="Y"
                )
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
                shape = MeshCfg(
                    vertices=verts_zup,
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
                    if needs_rendering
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
        return entities_by_uid, ordered_uids, zup_extents_by_uid, children_by_parent

    def build_recipe(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
    ) -> Any:
        from embodichain.lab.sim.scene import LayoutProblem, SceneFragment, SceneRecipe

        entities_by_uid, _, zup_extents_by_uid, children_by_parent = (
            self._load_tabletop_entities(
                artifacts, needs_rendering=options.needs_rendering
            )
        )
        base_uids = [
            uid for uid in children_by_parent.get("table", ()) if uid in entities_by_uid
        ]
        seed_xy: dict[str, tuple[float, float]] = {}
        half_extents_xy: dict[str, tuple[float, float]] = {}
        bounds_xy: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        recipe_entities = [entities_by_uid["table"]]
        for uid in base_uids:
            cfg = entities_by_uid[uid]
            recipe_entities.append(cfg)
            seed_xy[uid] = (float(cfg.init_pos[0]), float(cfg.init_pos[1]))
            hx, hy = zup_extents_by_uid[uid]
            half = (hx + 0.015, hy + 0.015)
            half_extents_xy[uid] = half
            bounds_xy[uid] = (
                (-0.92, -0.56),
                (0.92, 0.56),
            )
        anchors = {anchor.name: anchor.to_matrix() for anchor in spec.anchors}
        return SceneRecipe(
            "tabletop-four-bases/v1",
            SceneFragment(recipe_entities, anchors=anchors),
            LayoutProblem(
                support_uid="table",
                seed_xy_by_uid=seed_xy,
                half_extents_xy_by_uid=half_extents_xy,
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
        from embodichain.lab.sim.scene import SceneFragment, generate

        opts = _coerce_build_options(options)
        entities_by_uid, ordered_uids, _, children_by_parent = (
            self._load_tabletop_entities(
                artifacts, needs_rendering=opts.needs_rendering
            )
        )
        base_uids = [
            uid for uid in children_by_parent.get("table", ()) if uid in entities_by_uid
        ]
        recipe = self.build_recipe(spec, artifacts=artifacts, options=opts)
        effective_seed = (
            opts.seed if opts.seed is not None else spec.runtime.default_seed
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

        anchors = {anchor.name: anchor.to_matrix() for anchor in spec.anchors}
        fragment = SceneFragment(
            [entities_by_uid[uid] for uid in ordered_uids],
            anchors=anchors,
        )
        if opts.exclude_uids or opts.entity_overrides:
            fragment = apply_scene_entity_filters(
                fragment,
                exclude_uids=opts.exclude_uids,
                entity_overrides=opts.entity_overrides,
            )
        _, lights = build_presentation_bundle(None, artifact_paths={})
        return SceneBuildResult(
            fragment=fragment,
            recipe=recipe,
            lights=lights,
            camera_eye_target=camera_pair(spec),
            regions=spec.region_map(),
            fingerprint=spec.fingerprint(
                seed=effective_seed, physics_backend=opts.physics_backend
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
        del options, preset_id
        import numpy as np
        from scipy.spatial.transform import Rotation

        from embodichain.lab.sim.scene.expansion import (
            SceneLayoutInput,
            SceneRandomizationPolicyCfg,
        )

        entities_by_uid, ordered_uids, _, children_by_parent = (
            self._load_tabletop_entities(artifacts, needs_rendering=False)
        )
        parent_by_uid: dict[str, str] = {}
        for parent_uid, children in children_by_parent.items():
            for child_uid in children:
                parent_by_uid[child_uid] = parent_uid
        poses: dict[str, np.ndarray] = {}
        vertices: dict[str, np.ndarray] = {}
        faces: dict[str, np.ndarray] = {}
        for uid in ordered_uids:
            cfg = entities_by_uid[uid]
            mat = np.eye(4, dtype=np.float64)
            mat[:3, :3] = Rotation.from_euler(
                "XYZ", cfg.init_rot, degrees=True
            ).as_matrix()
            mat[:3, 3] = np.asarray(cfg.init_pos, dtype=np.float64)
            poses[uid] = mat
            vertices[uid] = np.asarray(cfg.shape.vertices, dtype=np.float64)
            faces[uid] = np.asarray(cfg.shape.triangles, dtype=np.int64)
        movable = tuple(uid for uid in ordered_uids if uid != "table")
        layout_input = SceneLayoutInput(
            scene_id=spec.scene_id,
            support_uid="table",
            poses=poses,
            vertices=vertices,
            faces=faces,
            parent_by_uid=parent_by_uid,
            movable_entity_ids=movable,
        )
        policy = SceneRandomizationPolicyCfg(
            backend="batched", device="cpu", collision_margin_m=0.015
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
        import numpy as np
        from scipy.spatial.transform import Rotation

        from embodichain.lab.sim.scene import generate
        from embodichain.lab.sim.scene.expansion import (
            FixedSceneCandidateSource,
            SceneExpansionCfg,
            ScenePoseChange,
        )

        entities_by_uid, _, _, children_by_parent = self._load_tabletop_entities(
            artifacts, needs_rendering=False
        )
        base_uids = [
            uid for uid in children_by_parent.get("table", ()) if uid in entities_by_uid
        ]
        recipe = self.build_recipe(spec, artifacts=artifacts, options=options)

        def _pose_mat(
            pos: tuple[float, float, float], rot: tuple[float, float, float]
        ) -> np.ndarray:
            mat = np.eye(4, dtype=np.float64)
            mat[:3, :3] = Rotation.from_euler("XYZ", rot, degrees=True).as_matrix()
            mat[:3, 3] = np.asarray(pos, dtype=np.float64)
            return mat

        candidate_lists: list[tuple[ScenePoseChange, ...]] = []
        observed_movable: set[str] = set()
        for idx in range(max(1, int(candidate_count))):
            gen = generate(recipe, seed=int(seed) + idx)
            if gen.fragment is None:
                continue
            solved_by_uid = {cfg.uid: cfg for cfg in gen.fragment.entities}
            changes: list[ScenePoseChange] = []
            for base_uid in base_uids:
                old_base = entities_by_uid[base_uid]
                new_base = solved_by_uid[base_uid]
                dx = float(new_base.init_pos[0]) - float(old_base.init_pos[0])
                dy = float(new_base.init_pos[1]) - float(old_base.init_pos[1])
                changes.append(
                    ScenePoseChange(
                        entity_uid=base_uid,
                        arena_pose=_pose_mat(
                            tuple(float(v) for v in new_base.init_pos),
                            tuple(float(v) for v in old_base.init_rot),
                        ),
                    )
                )
                observed_movable.add(base_uid)
                for child_uid in children_by_parent.get(base_uid, ()):
                    if child_uid not in entities_by_uid:
                        continue
                    child_cfg = entities_by_uid[child_uid]
                    cpos = (
                        float(child_cfg.init_pos[0]) + dx,
                        float(child_cfg.init_pos[1]) + dy,
                        float(child_cfg.init_pos[2]),
                    )
                    changes.append(
                        ScenePoseChange(
                            entity_uid=child_uid,
                            arena_pose=_pose_mat(
                                cpos,
                                tuple(float(v) for v in child_cfg.init_rot),
                            ),
                        )
                    )
                    observed_movable.add(child_uid)
            if changes:
                candidate_lists.append(tuple(changes))

        if not candidate_lists:
            raise RuntimeError(
                f"Scene {spec.scene_id!r} produced no valid four_bases_layout variants."
            )
        exp_cfg = SceneExpansionCfg(
            seed=int(seed),
            max_candidates=len(candidate_lists),
            movable_entity_ids=tuple(sorted(observed_movable)),
        )
        return FixedSceneCandidateSource(
            exp_cfg,
            spec.scene_id,
            candidate_lists,
            metadata=(
                ("preset_id", preset_id or "four_bases_layout"),
                ("recipe_id", str(recipe.recipe_id)),
            ),
        )

    def export_editable_gensim(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
        output_dir: Path,
    ) -> Path:
        import shutil

        src = artifacts.paths["scene_config"].parent.resolve()
        dst = Path(output_dir).expanduser().resolve()
        if src != dst:
            shutil.copytree(src, dst, dirs_exist_ok=True)
        build = self.build_scene(spec, artifacts=artifacts, options=options)
        if build.fragment is not None:
            pose_by_uid = {
                str(cfg.uid): (
                    [float(v) for v in cfg.init_pos],
                    [float(v) for v in cfg.init_rot],
                )
                for cfg in build.fragment.entities
            }
            cfg_path = dst / "scene_config.json"
            payload = json.loads(cfg_path.read_text(encoding="utf-8"))
            for section in ("background", "rigid_object"):
                for entry in payload.get(section, ()):
                    uid = str(entry.get("uid", ""))
                    if uid in pose_by_uid:
                        pos, rot = pose_by_uid[uid]
                        entry["init_pos"] = pos
                        entry["init_rot"] = rot
            cfg_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return dst
