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


from __future__ import annotations

__all__: list[str] = []

from copy import deepcopy
from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from embodichain.gen_sim.asset_engine.parser._physics_inference import infer_physics
from embodichain.gen_sim.scene_engine.core.scene import Scene
from embodichain.gen_sim.scene_engine.core.scene_object import (
    ObjectPhysics,
    SceneObject,
)
from embodichain.gen_sim.scene_engine.pipeline.utils._asset_posture import (
    review_asset_posture,
)
from embodichain.gen_sim.scene_engine.pipeline.utils._degraded_table_fit import (
    tabletop_level_rotation,
)
from embodichain.gen_sim.scene_engine.pipeline.utils.scene_generation_utils import (
    layout_object_to_transform_matrix,
    load_glb_mesh,
    transform_matrix_to_layout_object,
)
from embodichain.gen_sim.scene_engine.pipeline.utils.scene_layout_utils import (
    y_up_to_z_up_matrix,
)
from embodichain.gen_sim.services.compat import VisionClient
from embodichain.gen_sim.services.errors import ServiceError

if TYPE_CHECKING:
    from embodichain.gen_sim.services.runtime import GenSimServices
from embodichain.gen_sim.scene_engine.pipeline.utils.simready_processor_utils import (
    DEFAULT_NEEDED_LAYOUT,
    compute_uniform_xy_scale_for_target,
    query_vlm_pose_switch_candidate,
    query_vlm_object_pose_and_target_size,
    render_object_front_top_views,
    render_object_pose_switch_candidates,
    rotate_glb_about_x_axis,
)
from embodichain.gen_sim.scene_engine.pipeline.utils.table_support_surface import (
    TableSupportSurfaceDetector,
    store_table_support,
)
from embodichain.utils.logger import log_info

_TABLE_PHYSICS_ATTRS = {
    "mass_props": {
        "mass": 10.0,  # Keep the table heavy if a simulator treats it as movable.
    },
    "material_props": {
        "static_friction": 0.95,  # Resist lateral sliding at table contacts.
        "dynamic_friction": 0.9,  # Maintain high friction during sliding contacts.
        "restitution": 0.01,  # Prevent a table contact from producing visible bounce.
    },
}
_ASSET_PHYSICS_ATTRS = {
    "mass_props": {
        "mass": 0.01,  # Use a lightweight default for unconstrained generated assets.
    },
    "collision_props": {
        "contact_offset": 0.003,  # Start contact detection slightly before mesh contact.
        "rest_offset": 0.001,  # Keep a small stable separation after contact resolution.
    },
    "material_props": {
        "restitution": 0.01,  # Prevent generated assets from bouncing on the table.
    },
    "rigid_props": {
        "backend": "default",
        "max_depenetration_velocity": 10.0,  # Cap corrective separation speed.
        "min_position_iters": 32,  # Use extra position iterations for stable contacts.
        "min_velocity_iters": 8,  # Use extra velocity iterations for stable contacts.
    },
}
_FIXED_MAX_CONVEX_HULL_NUM = 16  # Shared decomposition hull budget for settling/export.


@dataclass(frozen=True)
class SimReadyProcessorConfig:
    """SceneGraph-conditioned policy for SimReady mesh canonicalization."""

    use_vlm_scale: bool = False  # Use the VLM-selected asset scale.
    use_vlm_rotation: bool = False  # Use the VLM-selected asset rotation.
    # Explicit graph pose descriptions override the default stable tabletop pose.
    pose_descriptions_by_id: dict[str, str | None] = field(default_factory=dict)
    use_vlm_rest_pose: bool = False  # Bake a reviewed rest pose for a new edit asset.


def _bounding_size(glb_path: str | None) -> list[float] | None:
    """Return a SimReady mesh's bounding-box sides in metres, largest first."""
    if glb_path is None:
        return None
    try:
        extents = load_glb_mesh(glb_path).extents
    except (OSError, ValueError):
        return None
    return [round(float(side), 4) for side in sorted(extents, reverse=True)]


def _finite_float(value: object) -> float | None:
    """Return a finite number from a model answer, or None."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class SimReadyProcessor:
    """Create SimReady GLBs and layouts for scene objects.

    ``vlm_client`` answers the scale and pose questions of VLM transforms.
    ``services`` resolves the ``asset_physics`` role that estimates each rigid
    asset's mass and friction; without it, assets keep the default physics.
    """

    def __init__(
        self,
        *,
        scene: Scene,
        coarse_layout_by_id: dict[str, dict[str, object]],
        coarse_geometry_root: str | Path,
        simready_geometry_root: str | Path,
        debug_output_root: str | Path | None = None,
        config: SimReadyProcessorConfig | None = None,
        vlm_client: VisionClient | None = None,
        services: GenSimServices | None = None,
    ) -> None:
        self.scene = scene
        self.coarse_layout_by_id = coarse_layout_by_id
        self.coarse_geometry_root = Path(coarse_geometry_root).expanduser().resolve()
        self.simready_geometry_root = (
            Path(simready_geometry_root).expanduser().resolve()
        )
        # Save rendered debug images.
        self.debug_output_root = (
            Path(debug_output_root).expanduser().resolve()
            if debug_output_root is not None
            else None
        )
        self.simready_table_layout: dict[str, object] | None = None
        self.simready_assets_layout: list[dict[str, object]] | None = None
        self.config = config if config is not None else SimReadyProcessorConfig()
        self.vlm_client = vlm_client
        self.services = services
        if (
            self.config.use_vlm_scale
            or self.config.use_vlm_rotation
            or self.config.use_vlm_rest_pose
            or self.config.pose_descriptions_by_id
        ) and vlm_client is None:
            raise ValueError("vlm_client is required when VLM transforms are enabled.")

    def process_table(self, *, reference_plane: bool = False) -> dict[str, object]:
        """Process the required scene table and return its SimReady layout."""
        if self.scene.table is None:
            raise ValueError("Cannot SimReady a scene without a table.")
        self.simready_table_layout = self._process_object(
            self.scene.table, reference_plane=reference_plane
        )
        return self.simready_table_layout

    def process_assets(self) -> list[dict[str, object]]:
        """Process every scene asset and return SimReady layouts in scene order."""
        asset_ids: set[str] = set()
        processed_assets: list[dict[str, object]] = []
        for asset in self.scene.assets:
            if asset.id in asset_ids:
                raise ValueError(f"Scene assets contain duplicate id {asset.id!r}.")
            asset_ids.add(asset.id)
            processed_assets.append(self._process_object(asset))
        self._estimate_asset_physics()
        self.simready_assets_layout = processed_assets
        return self.simready_assets_layout

    def _estimate_asset_physics(self) -> None:
        """Give each rigid asset the mass and friction its description implies.

        The Asset Engine's ``asset_physics`` annotation reads the description
        and the measured size; its mass, and its friction when it gives one,
        replace the light default.
        Contact offsets, restitution and solver iterations keep the values set
        for settling. An asset without a usable mass keeps the default, and
        every outcome is recorded in ``asset_physics.json`` beside the other
        SimReady debug data.
        """
        services = self.services
        records: dict[str, dict[str, object]] = {}
        for asset in self.scene.assets:
            physics = asset.physics
            if (
                physics is None
                or physics.body_type != "dynamic"
                or asset.is_articulated
            ):
                continue
            record: dict[str, object] = {
                "description": asset.description,
                "source": "default",
            }
            records[asset.id] = record
            if services is None:
                record["reason"] = "no model services"
                continue
            # The model estimates mass from size and material; the description
            # alone has no size, so the generated geometry's extents join it.
            description = asset.description
            size = _bounding_size(asset.simready_glb_path)
            if size is not None:
                record["size_m"] = size
                description += (
                    "\nMeasured size (bounding box, largest side first): about "
                    + " x ".join(f"{side:.2f}" for side in size)
                    + " m."
                )
            try:
                estimate = infer_physics(description, services=services)
            except (ServiceError, ValueError, KeyError, TypeError) as error:
                record["reason"] = f"{type(error).__name__}: {error}"[:300]
                continue
            # The asset is simulated as a rigid body whatever mode the model
            # chose; a soft loaf or a lidded box still has a usable mass.
            properties = estimate["properties"]
            mass = _finite_float(properties.get("mass"))
            frictions = {
                name: _finite_float(properties.get(name))
                for name in ("static_friction", "dynamic_friction")
            }
            if mass is None or mass <= 0.0:
                record["reason"] = f"no usable mass in the {estimate['mode']} estimate"
                continue
            attrs = deepcopy(physics.attrs)
            attrs["mass_props"] = {**attrs.get("mass_props", {}), "mass": mass}
            record.update(
                source="estimated",
                mode=estimate["mode"],
                confidence=estimate["confidence"],
                mass=mass,
            )
            if all(value is not None and value >= 0.0 for value in frictions.values()):
                attrs["material_props"] = {
                    **attrs.get("material_props", {}),
                    **frictions,
                }
                record.update(frictions)
            asset.physics = replace(physics, attrs=attrs)
        if not records:
            return
        debug_root = (
            self.debug_output_root or self.simready_geometry_root.parent / "debug"
        )
        debug_root.mkdir(parents=True, exist_ok=True)
        (debug_root / "asset_physics.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    def _process_object(
        self,
        scene_object: SceneObject,
        *,
        scale: object | None = None,
        rot: object | None = None,
        reference_plane: bool = False,
    ) -> dict[str, object]:
        """Canonicalize one coarse object and write its SimReady GLB."""
        object_id = scene_object.id
        object_role = scene_object.kind
        if object_role not in {"table", "asset"}:
            raise ValueError(f"Unsupported SimReady object role {object_role!r}.")
        coarse_layout = self.coarse_layout_by_id.get(object_id)
        if coarse_layout is None:
            raise ValueError(f"Coarse layout does not contain object {object_id!r}.")
        prepared_glb_path, vlm_scale = self._prepare_vlm_rotated_glb(scene_object)
        selected_scale = scale
        if selected_scale is None:
            selected_scale = vlm_scale or coarse_layout.get("scale")
        simready_mesh, simready_transform = self._canonicalize_object_mesh(
            coarse_glb_path=prepared_glb_path,
            object_id=object_id,
            # An enabled external rotation replaces the coarse-layout rotation.
            rot=coarse_layout.get("rot") if rot is None else rot,
            pos=coarse_layout.get("pos"),
            # An enabled VLM scale replaces the coarse-layout scale.
            scale=selected_scale,
        )
        if reference_plane:
            basis = y_up_to_z_up_matrix()
            mesh_z_up = self._z_up_table_mesh(simready_mesh)
            level = np.eye(4)
            level[:3, :3] = tabletop_level_rotation(mesh_z_up, complete=False)
            level[2, 3] = -(mesh_z_up.vertices @ level[2, :3]).min()
            local_change = np.linalg.inv(basis) @ level @ basis
            simready_mesh.apply_transform(local_change)
            # Preserve the original scene mapping until it is expressed in
            # the new, level table frame by layout refinement.
            world = layout_object_to_transform_matrix(
                {"id": object_id, **simready_transform}
            )
            simready_transform = transform_matrix_to_layout_object(
                object_id, world @ np.linalg.inv(local_change)
            )
        output_path = self.simready_geometry_root / f"{object_id}.glb"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        simready_mesh.export(output_path, file_type="glb")
        if not output_path.is_file():
            raise FileNotFoundError(
                f"SimReady {object_role} geometry was not written: {output_path}"
            )
        if object_role == "table":
            # Select and persist the tabletop geometry used by layout refinement.
            mesh_z_up = self._z_up_table_mesh(simready_mesh)
            if reference_plane and not mesh_z_up.is_watertight:
                # An observed thin surface can have either winding. Make its
                # reference footprint independent of that reconstruction detail.
                faces = mesh_z_up.faces.copy()
                downward = mesh_z_up.face_normals[:, 2] < 0.0
                faces[downward] = faces[downward, ::-1]
                mesh_z_up.faces = faces
            support_detector = TableSupportSurfaceDetector(
                table_world_mesh=mesh_z_up,
                debug_output_root=(
                    self.debug_output_root
                    or self.simready_geometry_root.parent / "debug"
                ),
            )
            if reference_plane:
                support_region = support_detector.detect(degraded_reference=True)
            elif self.vlm_client is None:
                support_region = support_detector.detect()
            else:
                support_region = support_detector.select_with_vision(
                    vlm_client=self.vlm_client, table_state=scene_object.table_state
                )
            store_table_support(scene_object, support_region)
            if self.debug_output_root is not None:
                # Keep the 3D selected surface and 2D contour diagnostics beside SimReady output.
                support_detector.save_support_surface_debug_images()
        scene_object.simready_glb_path = str(output_path)
        scene_object.physics = self._fixed_physics_for_kind(object_role)
        log_info(f"Created SimReady {object_role}: {object_id!r}.")
        return {"id": object_id, **simready_transform}

    @staticmethod
    def _z_up_table_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        """Convert one canonical y-up GLB mesh into the detector's z-up frame."""
        y_up_to_z_up = np.eye(4)
        y_up_to_z_up[:3, :3] = Rotation.from_euler("x", 90.0, degrees=True).as_matrix()
        z_up_mesh = mesh.copy()
        z_up_mesh.apply_transform(y_up_to_z_up)
        return z_up_mesh

    def _prepare_vlm_rotated_glb(
        self, scene_object: SceneObject
    ) -> tuple[Path, list[float] | None]:
        """Prepare geometry in the pose used for canonicalization and scaling."""
        coarse_path = self.coarse_geometry_root / f"{scene_object.id}.glb"
        if self.config.use_vlm_rest_pose and scene_object.kind == "asset":
            return self._prepare_reviewed_rest_pose_glb(scene_object, coarse_path)
        # Only an explicit graph pose description requests a VLM pose check.
        pose_description_required = (
            scene_object.id in self.config.pose_descriptions_by_id
        )
        if not (
            self.config.use_vlm_scale
            or self.config.use_vlm_rotation
            or pose_description_required
        ):
            return coarse_path, None
        decision = self._vlm_transform_for_object(
            scene_object,
            needed_layout=self._needed_layout_for_object(scene_object.id),
        )
        pose_action = decision["pose_action"]
        if pose_action not in {"keep_current", "rotate_to_required_pose"}:
            raise ValueError("VLM pose_action is not a supported semantic action.")
        selected_x_rotation_degrees = 0.0
        if pose_action == "rotate_to_required_pose":
            # The temporary A/B renders resolve the otherwise ambiguous flip direction.
            assert self.vlm_client is not None
            candidate_views_path = render_object_pose_switch_candidates(
                glb_path=coarse_path,
                output_path=(
                    self.debug_output_root
                    or self.simready_geometry_root.parent / "debug"
                )
                / "vlm_pose_candidates"
                / f"{scene_object.id}.png",
            )
            selected_x_rotation_degrees, _ = query_vlm_pose_switch_candidate(
                scene_object_description=scene_object.description,
                needed_layout=self._needed_layout_for_object(scene_object.id),
                rendered_candidates_path=candidate_views_path,
                vlm_client=self.vlm_client,
                debug_output_path=(
                    self.debug_output_root
                    or self.simready_geometry_root.parent / "debug"
                )
                / "vlm_pose_candidates"
                / f"{scene_object.id}.json",
            )
        rotated_path = rotate_glb_about_x_axis(
            input_path=coarse_path,
            output_path=self.simready_geometry_root
            / "vlm_rotated"
            / f"{scene_object.id}.glb",
            rotation_degrees=selected_x_rotation_degrees,
        )
        vlm_scale = None
        if self.config.use_vlm_scale:
            # Measure the selected pose because the VLM target is its final XY footprint.
            vlm_scale = compute_uniform_xy_scale_for_target(
                glb_path=rotated_path,
                target_xy_size_cm=decision["target_xy_size_cm"],
                rotate_about_x=False,
            )
        # The scale flag controls whether this VLM-derived isotropic scale is used.
        # Apply the same factor on x, y, and z to preserve the asset's proportions.
        return (
            rotated_path,
            [vlm_scale, vlm_scale, vlm_scale] if self.config.use_vlm_scale else None,
        )

    def _prepare_reviewed_rest_pose_glb(
        self, scene_object: SceneObject, coarse_path: Path
    ) -> tuple[Path, list[float] | None]:
        """Bake the accepted local rotation around the edit asset's mesh center."""
        assert self.vlm_client is not None
        debug_root = (
            self.debug_output_root or self.simready_geometry_root.parent / "debug"
        )
        rotation = review_asset_posture(
            glb_path=coarse_path,
            description=scene_object.description,
            pose_description=self.config.pose_descriptions_by_id.get(scene_object.id),
            vlm_client=self.vlm_client,
            debug_output_root=debug_root / "asset_posture" / scene_object.id,
        )
        prepared_path = coarse_path
        if rotation is not None and not np.allclose(rotation, np.eye(3)):
            mesh = load_glb_mesh(coarse_path)
            center = mesh.bounds.mean(axis=0)
            transform = np.eye(4)
            transform[:3, :3] = rotation
            transform[:3, 3] = center - rotation @ center
            mesh.apply_transform(transform)
            prepared_path = (
                self.simready_geometry_root / "vlm_rotated" / f"{scene_object.id}.glb"
            )
            prepared_path.parent.mkdir(parents=True, exist_ok=True)
            mesh.export(prepared_path, file_type="glb")

        if not self.config.use_vlm_scale:
            return prepared_path, None
        size_estimate = self._vlm_transform_for_object(
            scene_object,
            needed_layout=self._needed_layout_for_object(scene_object.id),
            glb_path=prepared_path,
        )
        scale = compute_uniform_xy_scale_for_target(
            glb_path=prepared_path,
            target_xy_size_cm=size_estimate["target_xy_size_cm"],
            rotate_about_x=False,
        )
        return prepared_path, [scale, scale, scale]

    def _needed_layout_for_object(self, object_id: str) -> str:
        """Return the VLM layout instruction for one object's graph semantics."""
        return (
            self.config.pose_descriptions_by_id.get(object_id) or DEFAULT_NEEDED_LAYOUT
        )

    def _vlm_transform_for_object(
        self,
        scene_object: SceneObject,
        *,
        needed_layout: str,
        glb_path: Path | None = None,
    ) -> dict[str, object]:
        """Render the object and return the validated VLM pose decision."""
        assert self.vlm_client is not None
        if glb_path is None:
            glb_path = self.coarse_geometry_root / f"{scene_object.id}.glb"
        debug_root = (
            self.debug_output_root or self.simready_geometry_root.parent / "debug"
        )
        rendered_path = render_object_front_top_views(
            glb_path=glb_path,
            output_path=debug_root / "vlm_views" / f"{scene_object.id}.png",
        )
        # Both semantic questions are always answered in one multimodal call.
        return query_vlm_object_pose_and_target_size(
            scene_object_description=scene_object.description,
            needed_layout=needed_layout,
            rendered_views_path=rendered_path,
            vlm_client=self.vlm_client,
            debug_output_path=debug_root / "vlm_outputs" / f"{scene_object.id}.json",
        )

    @staticmethod
    def _fixed_physics_for_kind(kind: str) -> ObjectPhysics:
        """Create the fixed initial physics profile for one SimReady object."""
        if kind == "table":
            return ObjectPhysics(
                body_type="kinematic",
                attrs=dict(_TABLE_PHYSICS_ATTRS),
                max_convex_hull_num=_FIXED_MAX_CONVEX_HULL_NUM,
            )
        if kind == "asset":
            return ObjectPhysics(
                body_type="dynamic",
                attrs=dict(_ASSET_PHYSICS_ATTRS),
                max_convex_hull_num=_FIXED_MAX_CONVEX_HULL_NUM,
            )
        raise ValueError(f"Unsupported SceneObject kind {kind!r} for physics.")

    def _canonicalize_object_mesh(
        self,
        *,
        coarse_glb_path: str | Path,
        object_id: str,
        rot: object,
        pos: object,
        scale: object,
    ) -> tuple[trimesh.Trimesh, dict[str, list[float]]]:
        """Bake coarse scale and canonicalize one mesh's AABB bottom centre.

        Return the processed mesh and its updated layout transform without writing
        a GLB file. The caller owns the output path and export.
        """
        resolved_coarse_glb_path = Path(coarse_glb_path).expanduser().resolve()
        if not resolved_coarse_glb_path.is_file():
            raise FileNotFoundError(
                f"Coarse object geometry not found: {resolved_coarse_glb_path}"
            )
        loaded_mesh = trimesh.load(resolved_coarse_glb_path, process=False)
        if isinstance(loaded_mesh, trimesh.Scene):
            mesh = loaded_mesh.dump(concatenate=True)
        elif isinstance(loaded_mesh, trimesh.Trimesh):
            mesh = loaded_mesh
        else:
            raise ValueError(
                f"Coarse object geometry is not a mesh: {resolved_coarse_glb_path}"
            )

        coarse_rot = self._three_floats(rot, field_name="rot")
        coarse_pos = np.asarray(self._three_floats(pos, field_name="pos"), dtype=float)
        coarse_scale = np.asarray(
            self._three_floats(scale, field_name="scale"), dtype=float
        )
        if np.any(coarse_scale <= 0):
            raise ValueError("Coarse object scale values must be positive.")
        if not isinstance(object_id, str) or not object_id:
            raise ValueError("Scene object id must be a non-empty string.")

        # GLB uses y-up. Convert its vertices to z-up while processing the geometry.
        y_up_to_z_up_rotation = Rotation.from_euler("x", 90.0, degrees=True)
        y_up_to_z_up_matrix = y_up_to_z_up_rotation.as_matrix()
        y_up_to_z_up_transform = np.eye(4)
        y_up_to_z_up_transform[:3, :3] = y_up_to_z_up_matrix
        mesh.apply_transform(y_up_to_z_up_transform)

        # First make the object's AABB center at the origin.
        original_aabb_center = mesh.bounds.mean(axis=0)
        mesh.apply_translation(-original_aabb_center)

        # Scale the object with the value in the coarse layout.
        scale_transform = np.eye(4)
        scale_transform[:3, :3] = (
            y_up_to_z_up_matrix @ np.diag(coarse_scale) @ y_up_to_z_up_matrix.T
        )
        mesh.apply_transform(scale_transform)

        # Move the scaled object's AABB bottom center to the world's x-y plane (z=0).
        scaled_bounds = mesh.bounds
        scaled_aabb_bottom_center = np.array(
            [
                (scaled_bounds[0, 0] + scaled_bounds[1, 0]) / 2,
                (scaled_bounds[0, 1] + scaled_bounds[1, 1]) / 2,
                scaled_bounds[0, 2],
            ]
        )
        mesh.apply_translation(-scaled_aabb_bottom_center)

        # Convert the processed GLB back to its standard y-up coordinate system.
        z_up_to_y_up_transform = np.eye(4)
        z_up_to_y_up_transform[:3, :3] = y_up_to_z_up_matrix.T
        mesh.apply_transform(z_up_to_y_up_transform)

        rotation = Rotation.from_euler("xyz", coarse_rot, degrees=True)
        # Update the pos.
        position_offset = y_up_to_z_up_matrix.T @ (
            scale_transform[:3, :3] @ original_aabb_center + scaled_aabb_bottom_center
        )
        return mesh, {
            "rot": rotation.as_euler("xyz", degrees=True).tolist(),
            "pos": (coarse_pos + rotation.apply(position_offset)).tolist(),
            "scale": [1.0, 1.0, 1.0],
        }

    @staticmethod
    def _three_floats(value: object, *, field_name: str) -> list[float]:
        """Validate and convert a three-value layout field to floats."""
        if not isinstance(value, list) or len(value) != 3:
            raise ValueError(
                f"Coarse layout field {field_name} must contain three values."
            )
        try:
            return [float(item) for item in value]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Coarse layout field {field_name} must contain numeric values."
            ) from exc
