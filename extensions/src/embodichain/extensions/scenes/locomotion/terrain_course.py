# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Canonical Domain-3 Locomotion procedural terrain course scene provider."""

from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path
from typing import Any

import numpy as np

from embodichain.lab.sim.scene.provider import (
    PreparedSceneArtifacts,
    SceneArtifactStatus,
    SceneBuildOptions,
    SceneBuildResult,
    SceneTerrainData,
    apply_scene_entity_filters,
    export_fragment_to_gensim,
)
from embodichain.scene_registry import SceneAnchorSpec, SceneRegionSpec, SceneSpec

from ..prefabs._assets import (
    data_root as resolve_data_root,
    prepare_data_assets,
    status_for_data_assets,
)
from ..prefabs._furniture import make_static_box_cfg
from ..prefabs._presentations import build_presentation_bundle, presentation_subpaths
from ._terrain_gen import (
    GeneratedTerrain,
    generate_locomotion_terrain,
    sample_heightfield_elevation,
    save_terrain_bundle,
)

__all__: list[str] = []

_SPAWN_PAD_CLEARANCE_M = 1.25
_OBSTACLE_SIZE_XYZ = (0.36, 0.36, 0.42)
_OBSTACLE_HALF_EXTENTS_XY = (
    _OBSTACLE_SIZE_XYZ[0] * 0.5,
    _OBSTACLE_SIZE_XYZ[1] * 0.5,
)
_OBSTACLE_CIRCUMRADIUS_M = math.hypot(*_OBSTACLE_HALF_EXTENTS_XY)
_ROBOT_SPAWN_CLEARANCE_Z_M = 0.85
_GOAL_TARGET_CLEARANCE_Z_M = 0.50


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


def _sample_height(terrain: GeneratedTerrain, x: float, y: float) -> float:
    return sample_heightfield_elevation(
        terrain.heightfield,
        x=x,
        y=y,
        x_origin=terrain.bounds_min[0],
        y_origin=terrain.bounds_min[1],
        horizontal_scale=terrain.horizontal_scale,
    )


class LocomotionTerrainCourseSceneProvider:
    """Canonical Domain-3 Locomotion terrain and curriculum course provider.

    Procedurally generates deterministic Z-up collision terrains (`flat`,
    `slope`, `stairs_up`, `stairs_down`, `stepping_stones`, `narrow_bridge`,
    `rough_heightfield`, and `curriculum_grid`) compatible directly with
    :class:`HeightScanner` and :class:`TerrainCurriculum`, plus optional
    corridor obstacles respecting obstacle-free spawn pads.
    """

    def _resolve_params(
        self, spec: SceneSpec, params: Mapping[str, Any] | None
    ) -> dict[str, Any]:
        return spec.resolve_params(params) if spec.params else dict(params or {})

    def artifact_status(
        self, spec: SceneSpec, *, data_root: Path | None = None
    ) -> SceneArtifactStatus:
        root = resolve_data_root(data_root)
        return SceneArtifactStatus(ready=True, data_root=root, missing=(), paths={})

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
        subpaths = (
            presentation_subpaths(presentation_pack)
            if include_presentation and presentation_pack
            else {}
        )
        if subpaths:
            return prepare_data_assets(
                spec, root=root, required_subpaths=subpaths, offline=offline
            )
        return PreparedSceneArtifacts(
            data_root=root,
            paths={},
            metadata={"scene_id": spec.scene_id, "procedural_offline": True},
        )

    def _generate_core(
        self,
        spec: SceneSpec,
        opts: SceneBuildOptions,
    ) -> tuple[
        GeneratedTerrain,
        list[Any],
        list[str],
        dict[str, SceneAnchorSpec],
        dict[str, SceneRegionSpec],
        dict[str, Any],
    ]:
        from embodichain.lab.sim.cfg import RigidBodyPhysicsCfg, RigidObjectCfg
        from embodichain.lab.sim.material import VisualMaterialCfg
        from embodichain.lab.sim.shapes import MeshCfg, MeshCollisionCfg

        resolved = self._resolve_params(spec, opts.params)
        effective_seed = (
            opts.seed
            if opts.seed is not None
            else int(resolved.get("seed", spec.runtime.default_seed or 0))
        )
        terrain = generate_locomotion_terrain(
            terrain_type=str(resolved.get("terrain_type", "curriculum_grid")),
            difficulty=float(resolved.get("difficulty", 0.6)),
            tile_size_m=float(resolved.get("tile_size_m", 6.0)),
            num_rows=int(resolved.get("num_rows", 3)),
            num_cols=int(resolved.get("num_cols", 4)),
            horizontal_scale=float(resolved.get("horizontal_scale", 0.25)),
            seed=int(effective_seed),
        )

        terrain_cfg = RigidObjectCfg(
            uid="terrain_mesh",
            shape=MeshCfg(
                vertices=terrain.vertices,
                triangles=terrain.triangles,
                collision=MeshCollisionCfg(approximation="triangle_mesh"),
                visual_material=VisualMaterialCfg(
                    base_color=[0.48, 0.52, 0.56, 1.0],
                    metallic=0.05,
                    roughness=0.80,
                ),
            ),
            body_type="static",
            init_pos=(0.0, 0.0, 0.0),
            init_rot=(0.0, 0.0, 0.0),
            attrs=RigidBodyPhysicsCfg.from_dict(
                {
                    "material_props": {
                        "static_friction": 1.0,
                        "dynamic_friction": 0.9,
                        "restitution": 0.0,
                    }
                }
            ),
        )
        entities: list[Any] = [terrain_cfg]
        obstacle_uids: list[str] = []

        density = float(resolved.get("obstacle_density", 0.35))
        obstacle_count = int(round(density * 8))
        rng = np.random.default_rng(int(effective_seed) + 1009)
        flat_origins = terrain.origins.reshape(-1, 3)

        margin = 1.0
        xmin = terrain.bounds_min[0] + margin
        xmax = terrain.bounds_max[0] - margin
        ymin = terrain.bounds_min[1] + margin
        ymax = terrain.bounds_max[1] - margin

        placed_obs: list[tuple[float, float]] = []
        min_center_pad_dist = _SPAWN_PAD_CLEARANCE_M + _OBSTACLE_CIRCUMRADIUS_M
        min_center_obs_dist = 0.95 + 2.0 * max(_OBSTACLE_HALF_EXTENTS_XY)
        for idx in range(obstacle_count):
            chosen: tuple[float, float] | None = None
            for _attempt in range(64):
                ox = float(rng.uniform(xmin, xmax))
                oy = float(rng.uniform(ymin, ymax))
                if any(
                    math.hypot(ox - float(orig[0]), oy - float(orig[1]))
                    < min_center_pad_dist
                    for orig in flat_origins
                ):
                    continue
                if any(
                    math.hypot(ox - px, oy - py) < min_center_obs_dist
                    for px, py in placed_obs
                ):
                    continue
                chosen = (ox, oy)
                break
            if chosen is None:
                continue
            placed_obs.append(chosen)
            oz = _sample_height(terrain, chosen[0], chosen[1])
            uid = f"corridor_obstacle_{idx}"
            obstacle_uids.append(uid)
            entities.append(
                make_static_box_cfg(
                    uid,
                    size=_OBSTACLE_SIZE_XYZ,
                    init_pos=(
                        chosen[0],
                        chosen[1],
                        oz + _OBSTACLE_SIZE_XYZ[2] * 0.5,
                    ),
                    base_color=[0.86, 0.42, 0.16, 1.0],
                    roughness=0.55,
                )
            )

        o0 = terrain.origins[0, 0]
        o_last = terrain.origins[-1, -1]
        start_ground_z = _sample_height(terrain, float(o0[0]), float(o0[1]))
        goal_ground_z = _sample_height(terrain, float(o_last[0]), float(o_last[1]))
        dynamic_anchors = dict(spec.anchor_map())
        dynamic_anchors["robot_spawn_origin"] = SceneAnchorSpec(
            name="robot_spawn_origin",
            pos=(
                float(o0[0]),
                float(o0[1]),
                float(start_ground_z + _ROBOT_SPAWN_CLEARANCE_Z_M),
            ),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            role="robot_mount",
            description="Obstacle-free spawn origin centered on tile (0, 0) at sampled terrain height + 0.85 m.",
        )
        dynamic_anchors["goal_target"] = SceneAnchorSpec(
            name="goal_target",
            pos=(
                float(o_last[0]),
                float(o_last[1]),
                float(goal_ground_z + _GOAL_TARGET_CLEARANCE_Z_M),
            ),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            role="navigation",
            description="High-difficulty target tile center at grid corner (-1, -1).",
        )
        regions = {
            "start_pad": SceneRegionSpec(
                name="start_pad",
                bounds_min=(
                    float(o0[0]) - _SPAWN_PAD_CLEARANCE_M,
                    float(o0[1]) - _SPAWN_PAD_CLEARANCE_M,
                    float(o0[2]),
                ),
                bounds_max=(
                    float(o0[0]) + _SPAWN_PAD_CLEARANCE_M,
                    float(o0[1]) + _SPAWN_PAD_CLEARANCE_M,
                    float(o0[2]) + 2.0,
                ),
                role="spawn",
                support_uid="terrain_mesh",
                description="Obstacle-free initial robot spawn pad on tile (0, 0).",
            ),
            "goal_zone": SceneRegionSpec(
                name="goal_zone",
                bounds_min=(
                    float(o_last[0]) - 1.2,
                    float(o_last[1]) - 1.2,
                    float(o_last[2]),
                ),
                bounds_max=(
                    float(o_last[0]) + 1.2,
                    float(o_last[1]) + 1.2,
                    float(o_last[2]) + 2.0,
                ),
                role="navigation",
                support_uid="terrain_mesh",
                description="High-difficulty target tile region at grid corner (-1, -1).",
            ),
            "curriculum_grid_bounds": SceneRegionSpec(
                name="curriculum_grid_bounds",
                bounds_min=terrain.bounds_min,
                bounds_max=(
                    terrain.bounds_max[0],
                    terrain.bounds_max[1],
                    terrain.bounds_max[2] + 2.5,
                ),
                role="navigation",
                support_uid="terrain_mesh",
                description="Complete traversable bounds of the procedural terrain grid.",
            ),
        }
        return terrain, entities, obstacle_uids, dynamic_anchors, regions, resolved

    def build_recipe(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
    ) -> Any | None:
        del artifacts
        from embodichain.lab.sim.scene import LayoutProblem, SceneFragment, SceneRecipe

        terrain, entities, obstacle_uids, dynamic_anchors, _, _ = self._generate_core(
            spec, options
        )
        if not obstacle_uids:
            return None
        by_uid = {cfg.uid: cfg for cfg in entities}
        anchors = {name: anchor.to_matrix() for name, anchor in dynamic_anchors.items()}
        return SceneRecipe(
            f"{spec.scene_id}/obstacles/v1",
            SceneFragment(
                [by_uid["terrain_mesh"], *(by_uid[u] for u in obstacle_uids)],
                anchors=anchors,
            ),
            LayoutProblem(
                support_uid="terrain_mesh",
                seed_xy_by_uid={
                    u: (float(by_uid[u].init_pos[0]), float(by_uid[u].init_pos[1]))
                    for u in obstacle_uids
                },
                half_extents_xy_by_uid={u: (0.28, 0.28) for u in obstacle_uids},
                bounds_xy_by_uid={
                    u: (
                        (terrain.bounds_min[0] + 1.0, terrain.bounds_min[1] + 1.0),
                        (terrain.bounds_max[0] - 1.0, terrain.bounds_max[1] - 1.0),
                    )
                    for u in obstacle_uids
                },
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
        terrain, entities, obstacle_uids, dynamic_anchors, regions, resolved = (
            self._generate_core(spec, opts)
        )
        anchors = {name: anchor.to_matrix() for name, anchor in dynamic_anchors.items()}
        fragment = SceneFragment(entities, anchors=anchors)
        if opts.exclude_uids or opts.entity_overrides:
            fragment = apply_scene_entity_filters(
                fragment,
                exclude_uids=opts.exclude_uids,
                entity_overrides=opts.entity_overrides,
            )

        pack_id = opts.presentation_pack or "outdoor-studio"
        pres_fragment, lights = build_presentation_bundle(
            pack_id if opts.include_presentation else "outdoor-studio",
            artifact_paths=artifacts.paths if opts.include_presentation else {},
        )

        span_x = terrain.bounds_max[0] - terrain.bounds_min[0]
        span_y = terrain.bounds_max[1] - terrain.bounds_min[1]
        span = max(span_x, span_y, 6.0)
        cam_eye = (span * 0.72, -span * 0.78, span * 0.55)
        cam_target = (0.0, 0.0, 0.25)

        terrain_data = SceneTerrainData(
            vertices=terrain.vertices,
            triangles=terrain.triangles,
            origins=terrain.origins,
            terrain_types=terrain.terrain_types,
            tile_size_m=terrain.tile_size_m,
            heightfield=terrain.heightfield,
        )
        effective_seed = (
            opts.seed
            if opts.seed is not None
            else int(resolved.get("seed", spec.runtime.default_seed or 0))
        )
        return SceneBuildResult(
            fragment=fragment,
            presentation_fragment=pres_fragment,
            recipe=self.build_recipe(spec, artifacts=artifacts, options=opts),
            lights=lights,
            camera_eye_target=(cam_eye, cam_target),
            terrain_data=terrain_data,
            anchors=dynamic_anchors,
            regions=regions,
            fingerprint=spec.fingerprint(
                params=resolved,
                seed=effective_seed,
                presentation_pack=pack_id if opts.include_presentation else None,
                physics_backend=opts.physics_backend,
            ),
            metadata={
                "terrain_type": str(resolved.get("terrain_type", "curriculum_grid")),
                "difficulty": float(resolved.get("difficulty", 0.6)),
                "grid_shape": [
                    int(terrain.origins.shape[0]),
                    int(terrain.origins.shape[1]),
                ],
                "terrain_types": list(terrain.terrain_types),
                "obstacle_count": len(obstacle_uids),
                "seed": int(effective_seed),
            },
        )

    def export_layout_input(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneBuildOptions,
        preset_id: str | None = None,
    ) -> tuple[Any, Any]:
        del artifacts, preset_id
        import trimesh
        from scipy.spatial.transform import Rotation

        from embodichain.lab.sim.scene.expansion import (
            SceneLayoutInput,
            SceneRandomizationPolicyCfg,
        )

        terrain, entities, obstacle_uids, _, _, _ = self._generate_core(spec, options)
        if not obstacle_uids:
            raise ValueError(
                f"Scene {spec.scene_id!r} has zero movable corridor obstacles for the "
                "selected parameters (obstacle_density <= 0); set obstacle_density > 0 "
                "to export obstacle layout inputs."
            )
        by_uid = {cfg.uid: cfg for cfg in entities}
        poses: dict[str, np.ndarray] = {"terrain_mesh": np.eye(4, dtype=np.float64)}
        vertices: dict[str, np.ndarray] = {
            "terrain_mesh": np.asarray(terrain.vertices, dtype=np.float64)
        }
        faces: dict[str, np.ndarray] = {
            "terrain_mesh": np.asarray(terrain.triangles, dtype=np.int64)
        }
        parent_by_uid: dict[str, str] = {}
        box = trimesh.creation.box(extents=[0.36, 0.36, 0.42])
        box_v = np.asarray(box.vertices, dtype=np.float64)
        box_f = np.asarray(box.faces, dtype=np.int64)
        for uid in obstacle_uids:
            cfg = by_uid[uid]
            mat = np.eye(4, dtype=np.float64)
            mat[:3, :3] = Rotation.from_euler(
                "XYZ", cfg.init_rot, degrees=True
            ).as_matrix()
            mat[:3, 3] = np.asarray(cfg.init_pos, dtype=np.float64)
            poses[uid] = mat
            vertices[uid] = box_v
            faces[uid] = box_f
            parent_by_uid[uid] = "terrain_mesh"

        layout_input = SceneLayoutInput(
            scene_id=spec.scene_id,
            support_uid="terrain_mesh",
            poses=poses,
            vertices=vertices,
            faces=faces,
            parent_by_uid=parent_by_uid,
            movable_entity_ids=tuple(obstacle_uids),
        )
        policy = SceneRandomizationPolicyCfg(
            backend="batched", device="cpu", collision_margin_m=0.05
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
        del artifacts
        from embodichain.lab.sim.scene.expansion import (
            ConstrainedExpansionSpec,
            EntityPlacementSpec,
            MinPairwiseClearance,
            PlanarCircleExclusion,
            PlanarRegionConstraint,
            sample_constrained_variants,
        )

        preset_name = preset_id or "obstacle_corridor"
        preset = spec.expansion_preset_map().get(preset_name)
        terrain, entities, obstacle_uids, _, _, _ = self._generate_core(spec, options)
        if not obstacle_uids:
            raise ValueError(
                f"Scene {spec.scene_id!r} preset {preset_name!r} has zero movable "
                "corridor obstacles for the selected parameters (obstacle_density <= 0); "
                "set obstacle_density > 0 to expand obstacle placements."
            )
        by_uid = {cfg.uid: cfg for cfg in entities}
        flat_origins = terrain.origins.reshape(-1, 3)

        def _obstacle_z(x: float, y: float) -> float:
            return _sample_height(terrain, x, y) + _OBSTACLE_SIZE_XYZ[2] * 0.5

        placements = tuple(
            EntityPlacementSpec(
                entity_uid=uid,
                nominal_pos=tuple(float(v) for v in by_uid[uid].init_pos),
                half_extents_xy=_OBSTACLE_HALF_EXTENTS_XY,
                fallback_pos=tuple(float(v) for v in by_uid[uid].init_pos),
                height_fn=_obstacle_z,
            )
            for uid in obstacle_uids
        )
        spawn_exclusions = tuple(
            PlanarCircleExclusion(
                center_xy=(float(orig[0]), float(orig[1])),
                radius_m=_SPAWN_PAD_CLEARANCE_M,
            )
            for orig in flat_origins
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
        exp_spec = ConstrainedExpansionSpec(
            scene_id=spec.scene_id,
            placements=placements,
            default_region=PlanarRegionConstraint(
                bounds_min_xy=(terrain.bounds_min[0], terrain.bounds_min[1]),
                bounds_max_xy=(terrain.bounds_max[0], terrain.bounds_max[1]),
                margin_m=1.0,
            ),
            exclusions=spawn_exclusions,
            pairwise_clearance=MinPairwiseClearance(0.95, metric="euclidean"),
            physics_ranges=physics_ranges,
            metadata=(
                ("preset_id", preset_name),
                ("spawn_pad_clearance_m", f"{_SPAWN_PAD_CLEARANCE_M:.2f}"),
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
        terrain, _, obstacle_uids, _, _, _ = self._generate_core(spec, options)
        parents = {uid: "terrain_mesh" for uid in obstacle_uids}
        out = export_fragment_to_gensim(
            spec,
            build.fragment,
            output_dir=output_dir,
            support_uid="terrain_mesh",
            parent_by_uid=parents,
            metadata=build.metadata,
            enable_ground_plane=spec.runtime.enable_ground_plane,
            anchors=build.anchors or None,
            regions=build.regions or None,
        )
        save_terrain_bundle(terrain, out)
        return out
