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
"""Translate EmbodiChain asset configurations into DexSim Spawn descriptors.

This module translates one EmbodiChain configuration into a canonical
descriptor carrying both the common physics values and the optional backend
extension blocks. The selected :mod:`dexsim.spawn` adapter remains the only
component that chooses between the Default and Newton backends. When supplied,
the active Newton solver type gates imported contact defaults and prevents
common contact values from being authored to a solver that cannot consume them.

Articulation source names come from the handles produced by normal backend
materialization. EmbodiChain owns regex/group selection, applies exact-name
typed properties, and explicitly rebuilds Newton once when those post-load
properties must be committed to its immutable model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields, replace
import math
import hashlib
import numbers
import os
import warnings
from typing import TYPE_CHECKING, Any

from embodichain.lab.sim.cfg.source import _asset_file_path

import numpy as np
from dexsim.spawn import (
    ArticulationDesc,
    TriangleSurfaceBodyDesc,
    TriangleSurfaceBodyPhysicsDesc,
    ClothPlasticityDesc,
    SoftBodyPlasticityDesc,
    CollisionApproximation,
    CollisionDesc,
    DexsimCollisionDesc,
    DexsimJointDesc,
    DexsimPhysicsDesc,
    GeometryDesc,
    MaterialDesc,
    NewtonCollisionDesc,
    NewtonJointDesc,
    ObjectDesc,
    RenderDesc,
    RigidBodyPhysicsDesc,
    TetrahedralBodyDesc,
    TetrahedralMeshingDesc,
    TetrahedralBodyPhysicsDesc,
)
from dexsim.spawn.descs import NEWTON_CONTACT_SOLVER_FIELDS
from dexsim.types import ActorType, DriveType, LoadOption as DexsimLoadOption

from embodichain.lab.sim._inertia import _principal_inertia_matrix
from embodichain.lab.sim.cfg import (
    _normalize_joint_target_mode,
    ArticulationCfg,
    CableObjectCfg,
    CablePhysicsCfg,
    CollisionPropertiesCfg,
    DefaultCollisionPropertiesCfg,
    DefaultRigidBodyPropertiesCfg,
    MassPropertiesCfg,
    NewtonCollisionPropertiesCfg,
    NewtonJointDrivePropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    MaterialPointModelCfg,
    SurfaceDeformableObjectCfg,
    TetrahedralModelCfg,
    VolumeDeformableObjectCfg,
)
from embodichain.lab.sim.shapes import (
    CompoundShapeCfg,
    CubeCfg,
    CylinderCfg,
    MeshCfg,
    MeshCollisionCfg,
    PlaneCfg,
    ShapeCfg,
    ShapePartCfg,
    SphereCfg,
)
from embodichain.utils import logger
from embodichain.utils.string import (
    resolve_matching_names,
    resolve_matching_names_values,
)

if TYPE_CHECKING:
    from dexsim.spawn import (
        CableAttachmentDesc,
        CableDesc,
        CablePhysicsDesc,
        MaterialPointSetDesc,
    )
    from embodichain.lab.sim.material import VisualMaterialCfg
    from embodichain.lab.sim.cfg import VisualObjectCfg

__all__ = [
    "articulation_desc_from_cfg",
    "configure_articulation_desc",
    "rigid_desc_from_cfg",
    "visual_desc_from_cfg",
    "cable_desc_from_cfg",
    "surface_deformable_desc_from_cfg",
    "volume_deformable_desc_from_cfg",
]


@dataclass
class _RigidPhysicsSpec:
    """Canonical, backend-partitioned rigid-physics values."""

    mass_props: dict[str, object] = field(default_factory=dict)
    recompute_inertia: bool | None = None
    default_rigid_props: dict[str, object] = field(default_factory=dict)
    collision_enabled: bool | None = None
    contact_offset: float | None = None
    rest_offset: float | None = None
    default_collision_props: dict[str, object] = field(default_factory=dict)
    newton_collision_props: dict[str, object] = field(default_factory=dict)
    material_props: dict[str, object] = field(default_factory=dict)
    newton_material_props: dict[str, object] = field(default_factory=dict)

    def merged(self, override: _RigidPhysicsSpec) -> _RigidPhysicsSpec:
        """Return ``override`` layered onto this spec using non-None values."""
        result = _RigidPhysicsSpec(
            mass_props=dict(self.mass_props),
            recompute_inertia=self.recompute_inertia,
            default_rigid_props=dict(self.default_rigid_props),
            collision_enabled=self.collision_enabled,
            contact_offset=self.contact_offset,
            rest_offset=self.rest_offset,
            default_collision_props=dict(self.default_collision_props),
            newton_collision_props=dict(self.newton_collision_props),
            material_props=dict(self.material_props),
            newton_material_props=dict(self.newton_material_props),
        )
        for name in (
            "mass_props",
            "default_rigid_props",
            "default_collision_props",
            "newton_collision_props",
            "material_props",
            "newton_material_props",
        ):
            getattr(result, name).update(getattr(override, name))
        if "mass" in override.mass_props:
            mass = float(override.mass_props["mass"])
            if mass > 0.0:
                result.mass_props.pop("density", None)
            elif mass == 0.0 and "density" in result.mass_props:
                result.mass_props.pop("mass", None)
        elif "density" in override.mass_props:
            result.mass_props.pop("mass", None)
        if override.recompute_inertia is not None:
            result.recompute_inertia = override.recompute_inertia
        if override.collision_enabled is not None:
            result.collision_enabled = override.collision_enabled
        if override.contact_offset is not None:
            result.contact_offset = override.contact_offset
        if override.rest_offset is not None:
            result.rest_offset = override.rest_offset
        return result


def _configured_values(cfg: object | None) -> dict[str, object]:
    """Return non-None configclass fields without backend metadata."""
    if cfg is None:
        return {}
    return {
        item.name: value
        for item in fields(cfg)
        if (value := getattr(cfg, item.name)) is not None
    }


def _resolve_rigid_physics(
    cfg: RigidBodyPhysicsCfg,
    *,
    newton_solver_type: str | None = None,
) -> _RigidPhysicsSpec:
    """Normalize grouped rigid-body configuration into one internal spec."""
    if isinstance(cfg, RigidBodyPhysicsCfg):
        mass_props = _configured_values(cfg.mass_props)
        recompute_inertia = mass_props.pop("recompute_inertia", None)
        if recompute_inertia is not None and not isinstance(
            recompute_inertia, (bool, np.bool_)
        ):
            raise TypeError("recompute_inertia must be a boolean or None.")
        spec = _RigidPhysicsSpec(
            mass_props=mass_props,
            recompute_inertia=(
                None if recompute_inertia is None else bool(recompute_inertia)
            ),
            collision_enabled=(
                None
                if cfg.collision_props is None
                else cfg.collision_props.collision_enabled
            ),
            contact_offset=(
                None
                if cfg.collision_props is None
                else cfg.collision_props.contact_offset
            ),
            rest_offset=(
                None if cfg.collision_props is None else cfg.collision_props.rest_offset
            ),
            material_props={
                name: getattr(cfg.material_props, name)
                for name in ("static_friction", "dynamic_friction", "restitution")
                if cfg.material_props is not None
                and getattr(cfg.material_props, name) is not None
            },
        )

        rigid_props = cfg.rigid_props
        if isinstance(rigid_props, DefaultRigidBodyPropertiesCfg):
            spec.default_rigid_props = _configured_values(rigid_props)
        elif rigid_props is not None:
            raise TypeError(
                f"Unsupported rigid_props type {type(rigid_props).__name__!r}."
            )

        collision_props = cfg.collision_props
        if isinstance(collision_props, DefaultCollisionPropertiesCfg):
            spec.default_collision_props = _configured_values(collision_props)
            for name in ("collision_enabled", "contact_offset", "rest_offset"):
                spec.default_collision_props.pop(name, None)
        elif isinstance(collision_props, NewtonCollisionPropertiesCfg):
            values = _configured_values(collision_props)
            for name in ("collision_enabled", "contact_offset", "rest_offset"):
                values.pop(name, None)
            spec.newton_collision_props = values
        elif (
            collision_props is not None
            and type(collision_props) is not CollisionPropertiesCfg
        ):
            raise TypeError(
                f"Unsupported collision_props type {type(collision_props).__name__!r}."
            )

        material_props = cfg.material_props
        if isinstance(material_props, NewtonRigidBodyMaterialCfg):
            material_props.__post_init__()
            values = _configured_values(material_props)
            for name in ("static_friction", "dynamic_friction", "restitution"):
                values.pop(name, None)
            if "torsional_friction" in values:
                values["mu_torsional"] = values.pop("torsional_friction")
            if "rolling_friction" in values:
                values["mu_rolling"] = values.pop("rolling_friction")
            spec.newton_material_props.update(values)
        elif (
            material_props is not None
            and type(material_props) is not RigidBodyMaterialCfg
        ):
            raise TypeError(
                f"Unsupported material_props type {type(material_props).__name__!r}."
            )

        return spec

    raise AssertionError("Unhandled grouped rigid-body physics configuration.")


def _with_procedural_collision_defaults(
    physics: _RigidPhysicsSpec,
) -> _RigidPhysicsSpec:
    """Apply the shared envelope to a newly authored shape when needed.

    Source USD/URDF descriptors retain sparse-overlay semantics. A procedural
    shape with no portable or native envelope has no authored value to inherit,
    so it receives the common portable defaults instead. Any explicit portable
    offset or Newton ``margin``/``gap`` deliberately owns that envelope and is
    left unchanged.
    """
    if (
        physics.contact_offset is not None
        or physics.rest_offset is not None
        or physics.newton_collision_props.get("margin") is not None
        or physics.newton_collision_props.get("gap") is not None
    ):
        return physics
    defaults = CollisionPropertiesCfg()
    return _RigidPhysicsSpec(
        contact_offset=defaults.contact_offset,
        rest_offset=defaults.rest_offset,
    ).merged(physics)


def visual_desc_from_cfg(
    cfg: VisualObjectCfg, *, per_env: bool = True
) -> tuple[ObjectDesc, dict[str, MaterialDesc]]:
    """Compile visual geometry without creating physics or collision descriptors.

    Args:
        cfg: Appearance and initial transform.
        per_env: Replicate the visual in each environment.

    Returns:
        Render-only descriptor and referenced material templates.
    """
    cfg.validate()
    uid = _required_uid(cfg.uid, "Visual object")
    if _is_usd_path(_asset_file_path(cfg)):
        raise NotImplementedError(
            "USD files describe typed scenes; use visual_desc_from_usd() to "
            "select a visual object's appearance."
        )
    if cfg.visuals is not None:
        return (
            ObjectDesc(
                name=uid,
                pose=_pose_from_cfg(cfg),
                renders=[],
                physics=None,
                collisions=[],
                per_env=per_env,
            ),
            {},
        )
    if cfg.body_scale is None:
        cfg.body_scale = (1.0, 1.0, 1.0)
    renders, materials = _compile_shape_renders(uid, cfg.shape)
    scale = _vector3(cfg.body_scale, field_name="body_scale")
    return (
        ObjectDesc(
            name=uid,
            pose=_pose_from_cfg(cfg),
            renders=renders,
            physics=None,
            collisions=[],
            per_env=per_env,
            body_scale=scale,
        ),
        materials,
    )


def rigid_desc_from_cfg(
    cfg: RigidObjectCfg,
    *,
    per_env: bool = True,
    newton_solver_type: str | None = None,
) -> tuple[ObjectDesc, dict[str, MaterialDesc]]:
    """Translate a rigid-object config into a DexSim Spawn descriptor."""
    cfg._normalize_visuals()
    cfg._validate_env_variants()
    from ..cfg.visuals import _file_visual_binding_elements

    if cfg.env_variants and any(
        _file_visual_binding_elements(item) is not None
        for item in (cfg, *cfg.env_variants.values())
    ):
        raise NotImplementedError(
            "Multi-segment file appearance with env_variants requires SDK support "
            "for file renders in one actor; use array geometry or separate objects."
        )
    uid = _required_uid(cfg.uid, "Rigid object")
    if _is_usd_path(_asset_file_path(cfg)):
        raise NotImplementedError(
            "USD files describe typed scenes; use rigid_desc_from_usd() to "
            "select one rigid object."
        )

    if cfg.shape is None:
        raise ValueError(
            "Rigid objects require a physical shape or USD source independently of visuals."
        )

    if cfg.body_type is None:
        cfg.body_type = "dynamic"
    if cfg.body_scale is None:
        cfg.body_scale = (1.0, 1.0, 1.0)

    physics = _with_procedural_collision_defaults(
        _resolve_rigid_physics(
            cfg.attrs,
            newton_solver_type=newton_solver_type,
        )
    )
    shape = cfg.shape
    if isinstance(shape, CompoundShapeCfg):
        shape.validate()
        shape.__post_init__()
        parts = shape.parts
    else:
        parts = [None]
    renders, materials = (
        _compile_rigid_renders(uid, cfg) if cfg.render_enabled else ([], {})
    )
    collisions = []
    for index, part in enumerate(parts):
        part_shape = shape if part is None else part.shape
        geometry, approximation, max_hulls, acd_method = _compile_shape_geometry(
            part_shape,
            segment_name=f"{uid}_part_{index}",
            body_type=cfg.body_type,
            newton_solver_type=newton_solver_type,
        )
        if isinstance(shape, CompoundShapeCfg):
            geometry.segment_name = f"{uid}_part_{index}"
        if part is not None:
            geometry.local_transform = _part_transform(part)
        if (
            isinstance(part_shape, MeshCfg)
            and part_shape.collision is not None
            and part_shape.collision.approximation == "heightfield"
            and (newton_solver_type is None or cfg.body_type != "static")
        ):
            raise ValueError(
                "Heightfield collision requires a static Newton rigid body."
            )
        collision = CollisionDesc.from_geometry(geometry, approximation=approximation)
        if approximation == CollisionApproximation.CONVEX_DECOMPOSITION:
            collision = replace(collision, decomp_algorithm=acd_method)
        part_physics = physics
        if part is not None and part.contact is not None:
            if set(part.contact) - {"collision_props", "material_props"}:
                raise ValueError("Shape part contact owns only surface properties.")
            part_physics = physics.merged(
                _resolve_rigid_physics(
                    RigidBodyPhysicsCfg.from_dict(part.contact),
                    newton_solver_type=newton_solver_type,
                )
            )
        collision.enable_collision = part_physics.collision_enabled
        collision.decomp_max_hulls = max_hulls
        collision.dexsim = _compile_default_collision(part_physics)
        collision.newton = _compile_newton_collision(
            part_physics,
            newton_solver_type=newton_solver_type,
            author_shape_defaults=True,
            mesh_collision=(
                part_shape.collision if isinstance(part_shape, MeshCfg) else None
            ),
        )
        collision.render_source_index = (
            None if cfg.visuals is not None or not renders else index
        )
        collisions.append(collision)

    if cfg.particle_collision_shape is not None:
        boundary_shape = cfg.particle_collision_shape
        if newton_solver_type is None:
            raise ValueError("particle_collision_shape requires Newton physics.")
        if (
            not isinstance(boundary_shape, MeshCfg)
            or boundary_shape.collision is None
            or boundary_shape.collision.approximation != "sdf"
        ):
            raise ValueError(
                "particle_collision_shape requires a MeshCfg with sdf collision."
            )
        boundary_geometry = _compile_shape_geometry(
            boundary_shape,
            segment_name=f"{uid}_particle_boundary",
            body_type=cfg.body_type,
        )[0]
        boundary = CollisionDesc.from_geometry(
            boundary_geometry, approximation=CollisionApproximation.SDF
        )
        boundary.enable_collision = False
        boundary_newton = _compile_newton_collision(
            physics,
            newton_solver_type=newton_solver_type,
            author_shape_defaults=True,
            mesh_collision=boundary_shape.collision,
        )
        boundary_options = {"has_particle_collision": True}
        if "contributes_to_mass" in getattr(
            type(boundary_newton), "__dataclass_fields__", {}
        ):
            boundary_options["contributes_to_mass"] = False
        elif cfg.body_type == "dynamic" and physics.mass_props.get("inertia") is None:
            raise NotImplementedError(
                "A dynamic particle-only collision shape requires either a DexSim "
                "build supporting contributes_to_mass or explicit mass and inertia."
            )
        boundary.newton = replace(boundary_newton, **boundary_options)
        for collision in collisions:
            collision.newton = replace(collision.newton, has_particle_collision=False)
        collisions.append(boundary)

    descriptor = ObjectDesc(
        name=uid,
        pose=_pose_from_cfg(cfg),
        renders=renders,
        collisions=collisions,
        physics=_compile_rigid_physics(physics, cfg.body_type),
        per_env=per_env,
        body_scale=_vector3(cfg.body_scale, field_name="body_scale"),
    )
    if cfg.env_variants:
        if "env_variants" not in {item.name for item in fields(ObjectDesc)}:
            raise NotImplementedError(
                "This DexSim build cannot prepare per-environment rigid variants. "
                "Install a DexSim build exposing ObjectDesc.env_variants."
            )
        if not per_env:
            raise ValueError("env_variants requires per_env=True.")
        variants = {}
        for env_id, variant in cfg.env_variants.items():
            if isinstance(env_id, bool) or not isinstance(env_id, int) or env_id < 0:
                raise ValueError(
                    "env_variants keys must be non-negative environment indices."
                )
            if not isinstance(variant, RigidObjectCfg) or variant.env_variants:
                raise ValueError(
                    "env_variants requires flat RigidObjectCfg replacements."
                )
            if variant.body_type != cfg.body_type:
                raise ValueError("env_variants must preserve the parent's body_type.")
            member = variant.copy()
            member.uid = uid
            variant_desc, variant_materials = rigid_desc_from_cfg(
                member, per_env=True, newton_solver_type=newton_solver_type
            )
            for key, material in variant_materials.items():
                if key in materials and materials[key] != material:
                    raise ValueError(f"Conflicting variant material {key!r}.")
                materials[key] = material
            variants[env_id] = variant_desc
        descriptor.env_variants = variants
    return descriptor, materials


def _part_transform(part: ShapePartCfg) -> np.ndarray:
    """Convert one body-local xyzw pose at the Spawn boundary."""
    from scipy.spatial.transform import Rotation

    part.__post_init__()
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = Rotation.from_quat(part.quaternion).as_matrix()
    transform[:3, 3] = part.position
    return transform


def _compile_rigid_renders(
    uid: str, cfg: RigidObjectCfg
) -> tuple[list[RenderDesc], dict[str, MaterialDesc]]:
    """Compile canonical mesh visuals directly on their physical owner."""
    from embodichain.lab.sim.cfg.visuals import (
        _file_visual_binding_elements,
        _resolve_visual_path,
        _uses_descriptor_visuals,
    )

    if _file_visual_binding_elements(cfg) is not None:
        return [], {}
    if not _uses_descriptor_visuals(cfg):
        return _compile_shape_renders(uid, cfg.shape)
    renders = []
    materials = {}
    for element in cfg.visuals:
        if not element.visible:
            raise NotImplementedError(
                "Descriptor mesh visuals require visible=True; hide all visuals with visuals=[]."
            )
        representation = element.representation.copy()
        leaves = (
            [part.shape for part in representation.parts]
            if isinstance(representation, CompoundShapeCfg)
            else [representation]
        )
        for leaf in leaves:
            if isinstance(leaf, MeshCfg) and not _is_missing(leaf.fpath) and leaf.fpath:
                leaf.fpath = _resolve_visual_path(leaf.fpath)
        current, definitions = _compile_shape_renders(
            f"{uid}__{element.id}", representation
        )
        transform = element.local_pose.copy()
        transform[:3, :3] *= element.scale
        for render in current:
            render.local_transform = transform @ render.local_transform
        for key, material in definitions.items():
            if key in materials and materials[key] != material:
                raise ValueError(f"Conflicting visual material {key!r}.")
            materials[key] = material
        renders.extend(current)
    return renders, materials


def _compile_shape_renders(
    uid: str, shape: ShapeCfg
) -> tuple[list[RenderDesc], dict[str, MaterialDesc]]:
    """Compile optional independent visuals, keeping all part transforms."""
    if isinstance(shape, CompoundShapeCfg):
        shape.validate()
        shape.__post_init__()
        if shape.visual_parts is not None:
            raise ValueError(
                "Compound visual_parts requires a RigidObjectCfg owner; use owner.visuals."
            )
        parts = shape.parts
    else:
        parts = [None]
    renders = []
    materials = {}
    for index, part in enumerate(parts):
        part_shape = shape if part is None else part.shape
        geometry, _, _, _ = _compile_shape_geometry(
            part_shape,
            segment_name=uid if len(parts) == 1 else f"{uid}_part_{index}",
            body_type="static",
        )
        if isinstance(shape, CompoundShapeCfg):
            geometry.segment_name = f"{uid}_part_{index}"
        if part is not None:
            geometry.local_transform = _part_transform(part)
        material_ref, material_entry = _compile_visual_material(
            uid,
            part_shape.visual_material or shape.visual_material,
        )
        if material_entry is not None:
            key, material = material_entry
            if key in materials and materials[key] != material:
                raise ValueError(f"Conflicting compound visual material {key!r}.")
            materials[key] = material
        renders.append(
            RenderDesc.from_geometry(
                geometry,
                load_option=_compile_load_option(part_shape),
                material_ref=material_ref,
            )
        )
    return renders, materials


def _particle_flags_from_cfg(
    flags: int | Sequence[int] | np.ndarray | None,
) -> int | np.ndarray | None:
    """Validate and copy optional Newton particle flags."""
    max_flag = int(np.iinfo(np.int32).max)
    if flags is None:
        return None
    if np.isscalar(flags):
        if isinstance(flags, (bool, np.bool_)) or not isinstance(
            flags, numbers.Integral
        ):
            raise TypeError("particle_flags scalar must be an integer bitmask.")
        value = int(flags)
        if value < 0 or value > max_flag:
            raise ValueError(f"particle_flags values must lie in [0, {max_flag}].")
        return value

    values = np.asarray(flags)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("particle_flags must be a non-empty one-dimensional array.")
    if values.dtype.kind not in "iu":
        raise TypeError("particle_flags array must contain integer bitmasks.")
    if np.any(values < 0) or np.any(values > max_flag):
        raise ValueError(f"particle_flags values must lie in [0, {max_flag}].")
    return values.astype(np.int32, copy=True)


def _mesh_geometry_from_cfg(shape: MeshCfg, *, segment_name: str) -> GeometryDesc:
    """Compile one file-backed or array-backed mesh configuration."""
    has_file = (
        not _is_missing(shape.fpath)
        and shape.fpath is not None
        and bool(str(shape.fpath).strip())
    )
    has_vertices = shape.vertices is not None
    has_triangles = shape.triangles is not None

    if has_vertices != has_triangles:
        raise ValueError(
            "MeshCfg.vertices and MeshCfg.triangles must be provided together."
        )
    if has_file and has_vertices:
        raise ValueError(
            "MeshCfg must provide either fpath or vertices/triangles, not both."
        )
    if not has_file and not has_vertices:
        raise ValueError(
            "MeshCfg must provide a non-empty fpath or vertices/triangles."
        )
    if has_file:
        if shape.normals is not None or shape.uv_coords is not None:
            raise ValueError(
                "MeshCfg.normals and uv_coords require an array-backed mesh."
            )
        return GeometryDesc.mesh(file_path=str(shape.fpath), segment_name=segment_name)

    vertices = np.asarray(shape.vertices, dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) == 0:
        raise ValueError("MeshCfg.vertices must have non-empty shape (N, 3).")
    if not np.isfinite(vertices).all():
        raise ValueError("MeshCfg.vertices must contain only finite values.")

    raw_triangles = np.asarray(shape.triangles)
    if raw_triangles.dtype.kind not in "iu":
        raise TypeError("MeshCfg.triangles must contain integer indices.")
    if (
        raw_triangles.ndim != 2
        or raw_triangles.shape[1:] != (3,)
        or len(raw_triangles) == 0
    ):
        raise ValueError("MeshCfg.triangles must have non-empty shape (M, 3).")
    if np.any(raw_triangles < 0) or np.any(raw_triangles >= len(vertices)):
        raise ValueError("MeshCfg.triangles contain an out-of-range vertex index.")
    triangles = raw_triangles.astype(np.int32, copy=True)

    normals = None
    if shape.normals is not None:
        normals = np.asarray(shape.normals, dtype=np.float32)
        if normals.shape != vertices.shape or not np.isfinite(normals).all():
            raise ValueError(
                f"MeshCfg.normals must have finite shape {vertices.shape}."
            )
        normals = normals.copy()

    uv_coords = None
    if shape.uv_coords is not None:
        uv_coords = np.asarray(shape.uv_coords, dtype=np.float32)
        if uv_coords.shape != (len(vertices), 2) or not np.isfinite(uv_coords).all():
            raise ValueError(
                f"MeshCfg.uv_coords must have finite shape ({len(vertices)}, 2)."
            )
        uv_coords = uv_coords.copy()

    return GeometryDesc.mesh(
        vertices=vertices.copy(),
        triangles=triangles,
        normals=normals,
        uv_coords=uv_coords,
        segment_name=segment_name,
    )


def _particle_contact_material_options(
    value: Mapping[str, float] | None,
) -> dict[str, Any]:
    """Lower optional object materials without requiring the new API on old wheels."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("Deformable contact_material must be a mapping.")
    import dexsim.spawn as spawn

    material_type = getattr(spawn, "NewtonParticleContactMaterialDesc", None)
    if material_type is None:
        raise RuntimeError(
            "Deformable contact_material requires DexSim per-object particle materials."
        )
    return {"contact_material": material_type(**dict(value))}


def _explicit_tet_mesh_from_cfg(
    model: TetrahedralModelCfg | VolumeDeformableObjectCfg, uid: str
) -> dict[str, Any]:
    """Validate an explicit tetrahedral mesh and build its render surface.

    Mirrors DexSim ``SceneBuilder.create_soft_mesh``: particles keep the
    order of ``shape.vertices`` and the render mesh holds only surface nodes.
    """
    from dexsim.spawn.soft_body_meshing import (
        TetrahedralMeshingStats,
        extract_tet_surface_triangles,
    )

    shape = model.shape
    if shape.vertices is None or (
        not _is_missing(shape.fpath)
        and shape.fpath is not None
        and bool(str(shape.fpath).strip())
    ):
        raise ValueError(
            "Volume deformable tetrahedra require an array-backed shape with "
            "vertices and no fpath."
        )
    positions = np.asarray(shape.vertices, dtype=np.float32)
    if positions.ndim != 2 or positions.shape[1:] != (3,) or len(positions) == 0:
        raise ValueError("Volume deformable vertices must have shape (N, 3).")
    if not np.isfinite(positions).all():
        raise ValueError("Volume deformable vertices must be finite.")
    tetrahedra = np.asarray(model.tetrahedra)
    if tetrahedra.dtype.kind not in "iu":
        raise TypeError("Volume deformable tetrahedra must be integer indices.")
    tetrahedra = tetrahedra.reshape(-1, 4)
    if tetrahedra.min() < 0 or tetrahedra.max() >= len(positions):
        raise ValueError("Volume deformable tetrahedra index outside the vertices.")
    tetrahedra = tetrahedra.astype(np.int32)
    if shape.triangles is None:
        surface_triangles = extract_tet_surface_triangles(tetrahedra)
    else:
        surface_triangles = np.asarray(shape.triangles)
        if surface_triangles.dtype.kind not in "iu":
            raise TypeError("Volume deformable triangles must be integer indices.")
        surface_triangles = surface_triangles.reshape(-1, 3)
        if surface_triangles.min() < 0 or surface_triangles.max() >= len(positions):
            raise ValueError("Volume deformable triangles index outside the vertices.")
        surface_triangles = surface_triangles.astype(np.int32)
    if shape.normals is not None or shape.uv_coords is not None:
        raise ValueError(
            "Volume deformable tetrahedra do not support shape normals or uv_coords."
        )
    surface_ids = np.unique(surface_triangles)
    render_geometry = GeometryDesc.mesh(
        vertices=positions[surface_ids],
        triangles=np.searchsorted(surface_ids, surface_triangles).astype(np.int32),
        segment_name=uid,
    )
    return {
        "positions": positions,
        "tetrahedra": tetrahedra,
        "surface_triangles": surface_triangles,
        "render_geometry": render_geometry,
        "meshing_stats": TetrahedralMeshingStats(
            source_kind="tet_mesh",
            source_vertex_count=len(positions),
            source_triangle_count=len(surface_triangles),
            proxy_vertex_count=0,
            proxy_triangle_count=0,
            particle_count=len(positions),
            tetrahedron_count=len(tetrahedra),
            surface_triangle_count=len(surface_triangles),
        ),
    }


def _cable_contact_spec(attrs: CablePhysicsCfg) -> _RigidPhysicsSpec:
    if not isinstance(attrs, CablePhysicsCfg):
        raise TypeError("Cable attrs must be CablePhysicsCfg.")
    if isinstance(attrs.collision_props, DefaultCollisionPropertiesCfg):
        raise NotImplementedError(
            "Cable contact properties require common or Newton configuration."
        )
    return _resolve_rigid_physics(
        RigidBodyPhysicsCfg(
            collision_props=attrs.collision_props,
            material_props=attrs.material_props,
        ),
        newton_solver_type="dexuni",
    )


def _cable_physics_desc(attrs: CablePhysicsCfg) -> CablePhysicsDesc:
    """Translate authored cable fields independently of extra SDK defaults."""
    from dexsim.spawn import CablePhysicsDesc, CablePlasticityDesc

    return CablePhysicsDesc(
        density=attrs.density,
        stretch_stiffness=attrs.stretch_stiffness,
        stretch_damping=attrs.stretch_damping,
        shear_stiffness=attrs.shear_stiffness,
        shear_damping=attrs.shear_damping,
        bend_stiffness=attrs.bend_stiffness,
        bend_damping=attrs.bend_damping,
        twist_stiffness=attrs.twist_stiffness,
        twist_damping=attrs.twist_damping,
        wall_thickness=attrs.wall_thickness,
        plasticity=(
            CablePlasticityDesc(**attrs.plasticity.to_dict())
            if attrs.plasticity is not None
            else None
        ),
    )


def cable_desc_from_cfg(
    cfg: CableObjectCfg,
    *,
    per_env: bool = True,
) -> tuple[CableDesc, dict[str, MaterialDesc]]:
    """Lower cable authoring through existing pose/material/contact compilers.

    Args:
        cfg: Cable configuration in EmbodiChain's xyzw convention.
        per_env: Whether Spawn replicates this asset per environment.

    Returns:
        The typed descriptor and material entries for the shared Spawn builder.

    Raises:
        NotImplementedError: The installed DexSim build lacks cable descriptors.
    """
    try:
        from dexsim.spawn import CableAttachmentDesc, CableDesc
    except ImportError as exc:
        raise NotImplementedError(
            "Cable creation requires a DexSim build exposing CableDesc, "
            "CablePhysicsDesc and CableAttachmentDesc."
        ) from exc
    cfg.validate()
    uid = _required_uid(cfg.uid, "Cable object")
    contact = _cable_contact_spec(cfg.attrs)
    collision = _compile_newton_collision(
        contact, newton_solver_type="dexuni", author_shape_defaults=True
    )
    quaternions = None
    if cfg.segment_quaternions is not None:
        values = np.asarray(cfg.segment_quaternions)
        if values.ndim != 2 or values.shape[1] != 4:
            raise ValueError("segment_quaternions must have shape (N - 1, 4).")
        quaternions = values[:, [3, 0, 1, 2]].copy()  # xyzw -> DexSim authoring wxyz
    if cfg.visual_shape is not None and cfg.visual_material is not None:
        raise ValueError("A custom visual_shape owns its visual_material.")
    visual = cfg.visual_shape
    if visual is not None and not isinstance(visual, MeshCfg):
        raise TypeError("Cable visual_shape must be MeshCfg.")
    if visual is not None and visual.compute_uv:
        raise NotImplementedError(
            "Cable handles do not expose projective UV writes; provide authored UVs."
        )
    material_ref, material_entry = _compile_visual_material(
        uid, cfg.visual_material if visual is None else visual.visual_material
    )
    renders = []
    if visual is not None:
        renders.append(
            RenderDesc.from_geometry(
                _mesh_geometry_from_cfg(visual, segment_name=uid),
                load_option=_compile_load_option(visual),
                material_ref=material_ref,
            )
        )
    attachments = {}
    for name in ("start_attachment", "end_attachment"):
        value = getattr(cfg, name)
        attachments[name] = (
            None
            if value is None
            else CableAttachmentDesc(
                target=value.target,
                position=np.asarray(value.position).copy(),
                link_name=value.link_name,
            )
        )
    descriptor = CableDesc(
        name=uid,
        points=np.asarray(cfg.points).copy(),
        radius=cfg.radius,
        pose=_pose_from_cfg(cfg),
        segment_quaternions=quaternions,
        closed=cfg.closed,
        enable_collision=(
            True if contact.collision_enabled is None else contact.collision_enabled
        ),
        fixed_segments=tuple(cfg.fixed_segments),
        physics=_cable_physics_desc(cfg.attrs),
        collision=collision,
        collision_filter_span=cfg.collision_filter_span,
        renders=renders,
        render_mode=cfg.render_mode,
        render_material=(
            None if material_entry is None or renders else material_entry[1]
        ),
        per_env=per_env,
        **attachments,
    )
    materials = {} if material_entry is None else {material_entry[0]: material_entry[1]}
    return descriptor, materials


def material_point_desc_from_cfg(
    cfg: VolumeDeformableObjectCfg, *, per_env: bool = True
) -> tuple[MaterialPointSetDesc, dict[str, MaterialDesc]]:
    """Lower a volume's local lattice or explicit point sample exactly once."""
    from dexsim.spawn import (
        MaterialPointSetDesc,
        MaterialPointMeshSurfaceRenderDesc,
        MaterialPointPhysicsDesc,
    )

    model = cfg.model
    if not isinstance(model, MaterialPointModelCfg):
        raise TypeError("Material-point descriptors require MaterialPointModelCfg.")
    cfg._require_exclusive_model()
    sampling = dict(model.sampling)
    kind = sampling.pop("kind")
    if kind == "lattice":
        dims = np.asarray(sampling.pop("dims"))
        if dims.shape != (3,) or dims.dtype.kind not in "iu" or (dims < 1).any():
            raise ValueError("dims requires three positive integer counts.")
        spacing = np.broadcast_to(
            np.asarray(sampling.pop("spacing"), dtype=np.float32), (3,)
        )
        if not np.isfinite(spacing).all() or (spacing <= 0).any():
            raise ValueError("Lattice spacing must be positive and finite.")
        origin = np.asarray(
            sampling.pop("origin", (0.0, 0.0, 0.0)), dtype=np.float32
        ).reshape(3)
        axes = [np.arange(n, dtype=np.float32) * step for n, step in zip(dims, spacing)]
        points = np.stack(np.meshgrid(*axes)).reshape(3, -1).T
        points += origin
        jitter = float(sampling.pop("jitter", 0.0))
        seed = int(sampling.pop("seed", 42))
        if not np.isfinite(jitter) or jitter < 0:
            raise ValueError("Invalid jitter amplitude.")
        if jitter:
            points += (np.random.default_rng(seed).random(points.shape) - 0.5) * jitter
    elif kind == "points":
        points = np.asarray(sampling.pop("points"), dtype=np.float32)
    elif kind == "asset":
        from embodichain.data import get_data_path

        with np.load(
            get_data_path(sampling.pop("file_path")), allow_pickle=False
        ) as data:
            points = np.asarray(
                data[sampling.pop("array", "positions")], dtype=np.float32
            )
    else:
        raise ValueError(f"Unsupported material-point sample {kind!r}")
    if (
        sampling
        or points.ndim != 2
        or points.shape[1:] != (3,)
        or not len(points)
        or not np.isfinite(points).all()
    ):
        raise ValueError(
            "Expected finite local (N,3) points and known sampling fields."
        )
    params = dict(model.physics)
    masses = np.asarray(params.pop("particle_masses"), dtype=np.float32)
    if (
        masses.shape not in ((), (len(points),))
        or not np.isfinite(masses).all()
        or (masses <= 0).any()
    ):
        raise ValueError("Expected positive scalar or per-point masses.")
    jp = params.pop("particle_Jp", None)
    if (
        cfg.particle_radius is None
        or not np.isfinite(cfg.particle_radius)
        or cfg.particle_radius <= 0
    ):
        raise ValueError("Material points require a positive radius.")
    uid = _required_uid(cfg.uid, "Material point volume")
    render = dict(model.render or {})
    if set(render) - {"material", "radius", "mode", "mesh_surface"}:
        raise ValueError(f"Unknown material-point render settings for {uid!r}.")
    return (
        MaterialPointSetDesc(
            name=uid,
            pose=_pose_from_cfg(cfg),
            positions=np.ascontiguousarray(points),
            particle_masses=float(masses) if masses.ndim == 0 else masses,
            particle_radius=cfg.particle_radius,
            particle_flags=cfg.particle_flags,
            particle_Jp=jp,
            physics=MaterialPointPhysicsDesc(**params),
            render_radius=render.get("radius"),
            render_mode=render.get("mode", "particles"),
            mesh_surface=MaterialPointMeshSurfaceRenderDesc(
                **render.get("mesh_surface", {})
            ),
            per_env=per_env,
        ),
        {},
    )


def _mesh_particle_options(
    model: object, vertices: np.ndarray | None
) -> dict[str, Any]:
    """Preserve local node order and validate against explicit simulation topology."""
    count = len(vertices) if vertices is not None else None
    limit = np.iinfo(np.int32).max if count is None else count - 1
    groups = getattr(model, "particle_selections", {})
    if not isinstance(groups, Mapping):
        raise TypeError("particle_selections must map names to ordered node indices.")
    options = {}
    selections = {}
    for name, values in groups.items():
        indices = np.asarray(values)
        if not isinstance(name, str) or not name:
            raise ValueError("Particle selections require a nonempty name.")
        if (
            indices.ndim != 1
            or not indices.size
            or indices.dtype.kind not in "iu"
            or np.any(indices < 0)
            or np.any(indices > limit)
            or np.unique(indices).size != indices.size
        ):
            raise ValueError(
                f"Invalid local node indices for particle selection {name!r}."
            )
        selections[name] = indices.astype(np.int32, copy=True)
    if selections:
        options["particle_selections"] = selections
    values = getattr(model, "particle_masses", None)
    if values is not None:
        masses = np.asarray(values, dtype=np.float32)
        if (
            masses.ndim > 1
            or not masses.size
            or not np.isfinite(masses).all()
            or (masses < 0).any()
            or (count is not None and masses.size not in (1, count))
        ):
            raise ValueError(
                "Particle masses require a finite nonnegative broadcast value or one value per node."
            )
        options["particle_masses"] = (
            float(masses) if masses.ndim == 0 else masses.copy()
        )
    return options


def volume_deformable_desc_from_cfg(
    cfg: VolumeDeformableObjectCfg,
    *,
    per_env: bool = True,
) -> tuple[TetrahedralBodyDesc, dict[str, MaterialDesc]]:
    """Translate a volume deformable into a Newton particle-set descriptor."""
    model = cfg.model if cfg.model is not None else cfg
    if isinstance(model, MaterialPointModelCfg):
        raise TypeError("Soft-body descriptors require a tetrahedral model.")
    if cfg.model is not None:
        cfg._require_exclusive_model()
    uid = _required_uid(cfg.uid, "Volume deformable")
    explicit_tets = (
        None if model.tetrahedra is None else _explicit_tet_mesh_from_cfg(model, uid)
    )
    geometry = (
        _mesh_geometry_from_cfg(model.shape, segment_name=uid)
        if explicit_tets is None
        else explicit_tets["render_geometry"]
    )
    material_ref, material_entry = _compile_visual_material(
        uid, model.shape.visual_material
    )
    attrs = model.attrs
    surface_props = attrs.surface_props
    youngs = float(attrs.youngs)
    poissons = float(attrs.poissons)
    density = float(attrs.density)
    particle_radius = (
        None if cfg.particle_radius is None else float(cfg.particle_radius)
    )
    if not math.isfinite(youngs) or youngs < 0.0:
        raise ValueError("Soft-body youngs must be a finite non-negative value.")
    if not math.isfinite(poissons) or not -1.0 < poissons < 0.5:
        raise ValueError("Soft-body poissons must be finite and lie in (-1, 0.5).")
    if not math.isfinite(density) or density <= 0.0:
        raise ValueError("Soft-body density must be a finite positive value.")
    if particle_radius is not None and (
        not math.isfinite(particle_radius) or particle_radius <= 0.0
    ):
        raise ValueError(
            "Soft-body particle_radius must be finite and positive when set."
        )

    descriptor = TetrahedralBodyDesc(
        name=uid,
        pose=_pose_from_cfg(cfg),
        mesh=RenderDesc.from_geometry(
            geometry,
            load_option=_compile_load_option(model.shape),
            material_ref=material_ref,
        ),
        physics=TetrahedralBodyPhysicsDesc(
            plasticity=(
                SoftBodyPlasticityDesc(**attrs.plasticity.to_dict())
                if attrs.plasticity is not None
                else None
            ),
            volume_density=density,
            **_particle_contact_material_options(attrs.contact_material),
            k_mu=youngs / (2.0 * (1.0 + poissons)),
            k_lambda=(youngs * poissons / ((1.0 + poissons) * (1.0 - 2.0 * poissons))),
            k_damp=float(attrs.elasticity_damping),
            add_surface_edges=bool(attrs.add_surface_edges),
            **{
                f"surface_{item.name}": (
                    0.0
                    if (value := getattr(surface_props, item.name)) is None
                    else float(value)
                )
                for item in fields(surface_props)
            },
        ),
        meshing=(
            None
            if explicit_tets is not None
            else TetrahedralMeshingDesc(
                triangle_simplify_target=model.meshing.triangle_simplify_target,
                triangle_remesh_resolution=model.meshing.triangle_remesh_resolution,
                simulation_mesh_resolution=model.meshing.simulation_mesh_resolution,
                voxel_num_relaxation_iters=model.meshing.voxel_num_relaxation_iters,
                voxel_rel_min_tet_volume=model.meshing.voxel_rel_min_tet_volume,
                voxel_surface_dist_ratio=model.meshing.voxel_surface_dist_ratio,
                embedding_impl=model.meshing.embedding_impl,
            )
        ),
        **(
            {}
            if explicit_tets is None
            else {
                "positions": explicit_tets["positions"],
                "tetrahedra": explicit_tets["tetrahedra"],
                "surface_triangles": explicit_tets["surface_triangles"],
                "meshing_stats": explicit_tets["meshing_stats"],
            }
        ),
        **_mesh_particle_options(
            model, None if explicit_tets is None else explicit_tets["positions"]
        ),
        particle_flags=_particle_flags_from_cfg(cfg.particle_flags),
        particle_radius=particle_radius,
        validate_mesh=cfg.validate_mesh,
        per_env=per_env,
    )
    materials = {} if material_entry is None else {material_entry[0]: material_entry[1]}
    return descriptor, materials


def _pneumatic_cloth_options(
    values: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Lower an optional cavity without importing unsupported wheel symbols."""
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise TypeError("Cloth pneumatic must be a mapping when configured.")
    from dexsim import spawn

    native_type = getattr(spawn, "PneumaticPhysicsDesc", None)
    if native_type is None or "pneumatic" not in {
        item.name for item in fields(TriangleSurfaceBodyPhysicsDesc)
    }:
        raise NotImplementedError(
            "Cloth pneumatic requires a DexSim build with PneumaticPhysicsDesc "
            "and TriangleSurfaceBodyPhysicsDesc.pneumatic support."
        )
    return {"pneumatic": native_type(**dict(values))}


def _configure_cha_cloth(
    desc: TriangleSurfaceBodyDesc,
    material: Mapping[str, Any] | None,
    solver_type: str | None,
    *,
    from_usd: bool = False,
) -> None:
    """Install an explicit panel material on a CHA cloth description."""
    physics = desc.physics
    if material is None and getattr(physics, "newton_cha", None) is None:
        if solver_type == "dexunicha":
            raise ValueError(
                f"CHA cloth {desc.name!r} requires an explicit attrs.newton_cha panel material."
            )
        return
    if solver_type != "dexunicha":
        raise ValueError(f"Cloth {desc.name!r} attrs.newton_cha requires DexUniCHA.")

    from dexsim import spawn

    native_material_type = getattr(spawn, "NewtonCHAClothMaterialDesc", None)
    if native_material_type is None or "newton_cha" not in {
        item.name for item in fields(physics)
    }:
        raise NotImplementedError("CHA cloth requires DexSim panel material support.")
    if material is not None and not isinstance(material, Mapping):
        raise TypeError("Cloth attrs.newton_cha must be a mapping.")
    panel = (
        physics.newton_cha
        if material is None
        else native_material_type(**dict(material))
    )
    faces = desc.mesh.triangles
    if faces is not None and panel.panel_triangles.shape != faces.shape:
        raise ValueError(
            f"CHA cloth {desc.name!r} requires one developed panel triangle per simulation face."
        )
    for name in ("tri_ka", "tri_kd", "tri_lift"):
        value = getattr(physics, name)
        if value is not None and (np.ndim(value) != 0 or value != 0):
            raise ValueError(f"CHA cloth {desc.name!r} requires {name} unset or zero.")
    if from_usd and getattr(physics, "edge_rest_angle", None) is not None:
        raise ValueError(
            f"CHA cloth {desc.name!r} requires USD restBendAnglesDefault='restShape' "
            "for panel-based bending."
        )
    conflicts = [
        name
        for name in ("edge_rest_angle", "pneumatic")
        if getattr(physics, name, None) is not None
    ]
    if (
        physics.add_springs
        or physics.spring_ke is not None
        or physics.spring_kd is not None
    ):
        conflicts.append("mesh-edge springs")
    if not from_usd:
        conflicts.extend(
            name for name in ("tri_ke", "edge_ke") if getattr(physics, name) is not None
        )
    if conflicts:
        raise ValueError(
            f"CHA cloth {desc.name!r} panel material is incompatible with {', '.join(conflicts)}."
        )
    # The explicit panel stiffness replaces the USD scalar stretch and bend.
    desc.physics = replace(physics, newton_cha=panel, tri_ke=None, edge_ke=None)


def surface_deformable_desc_from_cfg(
    cfg: SurfaceDeformableObjectCfg,
    *,
    per_env: bool = True,
    newton_solver_type: str | None = None,
) -> tuple[TriangleSurfaceBodyDesc, dict[str, MaterialDesc]]:
    """Translate a surface deformable into a Newton particle-set descriptor."""
    if cfg.model is not None:
        cfg._require_exclusive_model()
    model = cfg.model if cfg.model is not None else cfg
    uid = _required_uid(cfg.uid, "Surface deformable")
    geometry = _mesh_geometry_from_cfg(model.shape, segment_name=uid)
    if model.visual_binding_mode not in {"auto", "nearest_vertex"}:
        raise ValueError(
            "Surface deformable visual_binding_mode must be 'auto' or "
            f"'nearest_vertex'; got {model.visual_binding_mode!r}."
        )
    render_shape = model.shape if model.visual_shape is None else model.visual_shape
    visual_geometry = (
        None
        if model.visual_shape is None
        else _mesh_geometry_from_cfg(
            model.visual_shape,
            segment_name=f"{uid}_visual",
        )
    )
    material_ref, material_entry = _compile_visual_material(
        uid, render_shape.visual_material
    )
    attrs = model.attrs
    surface_props = attrs.surface_props
    density = float(attrs.density)
    rest_angle = None if attrs.edge_rest_angle is None else float(attrs.edge_rest_angle)
    if rest_angle is not None and not math.isfinite(rest_angle):
        raise ValueError("Cloth edge_rest_angle must be finite when set.")
    particle_radius = (
        None if cfg.particle_radius is None else float(cfg.particle_radius)
    )
    if not math.isfinite(density) or density <= 0.0:
        raise ValueError("Cloth density must be a finite positive value.")
    if particle_radius is not None and (
        not math.isfinite(particle_radius) or particle_radius <= 0.0
    ):
        raise ValueError("Cloth particle_radius must be finite and positive when set.")
    descriptor = TriangleSurfaceBodyDesc(
        name=uid,
        pose=_pose_from_cfg(cfg),
        mesh=(
            RenderDesc.from_geometry(
                geometry,
                load_option=_compile_load_option(model.shape),
                material_ref=material_ref,
            )
            if visual_geometry is None
            else geometry
        ),
        visual_mesh=(
            None
            if visual_geometry is None
            else RenderDesc.from_geometry(
                visual_geometry,
                load_option=_compile_load_option(render_shape),
                material_ref=material_ref,
            )
        ),
        visual_binding_mode=model.visual_binding_mode,
        physics=TriangleSurfaceBodyPhysicsDesc(
            plasticity=(
                ClothPlasticityDesc(**attrs.plasticity.to_dict())
                if attrs.plasticity is not None
                else None
            ),
            surface_density=density,
            **({"edge_rest_angle": rest_angle} if rest_angle is not None else {}),
            **_pneumatic_cloth_options(attrs.pneumatic),
            **_particle_contact_material_options(attrs.contact_material),
            add_springs=bool(attrs.add_springs),
            spring_ke=attrs.spring_ke,
            spring_kd=attrs.spring_kd,
            **_configured_values(surface_props),
        ),
        **_mesh_particle_options(model, geometry.vertices),
        particle_flags=_particle_flags_from_cfg(cfg.particle_flags),
        particle_radius=particle_radius,
        validate_mesh=cfg.validate_mesh,
        per_env=per_env,
    )
    _configure_cha_cloth(descriptor, attrs.newton_cha, newton_solver_type)
    materials = {} if material_entry is None else {material_entry[0]: material_entry[1]}
    return descriptor, materials


def articulation_desc_from_cfg(
    cfg: ArticulationCfg,
    *,
    per_env: bool = True,
    source_path: str | None = None,
    newton_solver_type: str | None = None,
) -> ArticulationDesc:
    """Translate an articulation config into a DexSim Spawn descriptor."""
    configured_path = _asset_file_path(cfg)
    path = source_path if source_path is not None else configured_path
    if path is None or not str(path).strip():
        raise ValueError(
            "No articulation source path is available. Assemble the robot URDF "
            "before converting its configuration."
        )
    if _is_usd_path(path):
        raise NotImplementedError(
            "USD files describe typed scenes; use articulation_desc_from_usd() "
            "to select one articulation."
        )
    if cfg.body_scale is None:
        cfg.body_scale = (1.0, 1.0, 1.0)
    if cfg.resolve_asset_physics_mode() == "overlay":
        _validate_articulation_rigid_physics(
            cfg,
            newton_solver_type=newton_solver_type,
        )
    fixed_base, self_collision_enabled = _articulation_root_values(cfg)
    options = _newton_articulation_options(cfg, newton_solver_type)
    return ArticulationDesc(
        name=_articulation_uid(cfg.uid, str(path)),
        pose=_pose_from_cfg(cfg),
        path=str(path),
        urdf_path=str(path),
        fixed_base=fixed_base,
        enable_self_collision=self_collision_enabled,
        urdf_fix_root_link=fixed_base,
        # EmbodiChain's preserve/overlay policy starts from source-authored
        # inertia. MassPropertiesCfg can request geometry-based recomputation
        # after exact source names are available.
        urdf_read_inertia=cfg.urdf_read_inertia,
        per_env=per_env,
        body_scale=_vector3(cfg.body_scale, field_name="body_scale"),
        **options,
    )


def _newton_articulation_options(
    cfg: ArticulationCfg, newton_solver_type: str | None
) -> dict[str, Any]:
    """Resolve creation-time options for both URDF and USD sources."""
    options = {}
    compensation = _articulation_gravity_compensation(cfg, newton_solver_type)
    if compensation is not None:
        options["newton_gravity_compensation"] = compensation
    policy = cfg.root_props.newton_sleep_policy
    if policy is not None:
        from dexsim.spawn import NewtonSleepPolicy

        if newton_solver_type is None:
            raise ValueError("newton_sleep_policy requires the Newton backend.")
        options["newton_sleep_policy"] = NewtonSleepPolicy(policy)
    return options


def _articulation_gravity_compensation(
    cfg: ArticulationCfg, newton_solver_type: str | None
) -> float | None:
    """Validate explicit Newton articulation creation intent."""
    value = cfg.root_props.newton_gravity_compensation
    if value is None:
        return None
    if (
        not isinstance(value, numbers.Real)
        or not np.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError("newton_gravity_compensation must be finite and in [0, 1].")
    if newton_solver_type is None:
        raise ValueError("newton_gravity_compensation requires the Newton backend.")
    if not hasattr(ArticulationDesc, "newton_gravity_compensation"):
        raise RuntimeError(
            "newton_gravity_compensation requires DexSim dev f32785317 or newer."
        )
    return float(value)


def _validate_articulation_rigid_physics(
    cfg: ArticulationCfg,
    *,
    newton_solver_type: str | None,
) -> None:
    """Validate global and per-link physics before source materialization."""
    _resolve_rigid_physics(
        cfg.attrs,
        newton_solver_type=newton_solver_type,
    )
    for group in (cfg.link_attrs or {}).values():
        _resolve_rigid_physics(
            group.attrs,
            newton_solver_type=newton_solver_type,
        )


def _articulation_root_values(
    cfg: ArticulationCfg,
    *,
    fixed_base_default: bool = True,
    self_collision_default: bool = False,
) -> tuple[bool, bool]:
    """Resolve articulation-root values over source/import defaults."""
    props = cfg.root_props
    fixed_base = (
        fixed_base_default if props.fixed_base is None else bool(props.fixed_base)
    )
    self_collision_enabled = (
        self_collision_default
        if props.self_collision_enabled is None
        else bool(props.self_collision_enabled)
    )
    return fixed_base, self_collision_enabled


def _configured_articulation_overlay_fields(cfg: ArticulationCfg) -> list[str]:
    """Return physics overlay fields that preserve mode would ignore."""
    configured: list[str] = []
    if any(
        _configured_values(group)
        for group in (
            cfg.attrs.mass_props,
            cfg.attrs.rigid_props,
            cfg.attrs.collision_props,
            cfg.attrs.material_props,
        )
    ):
        configured.append("attrs")
    if cfg.link_attrs:
        configured.append("link_attrs")
    if _configured_values(cfg.joint_drive_props):
        configured.append("joint_drive_props")
    if cfg.qpos_limits is not None:
        configured.append("qpos_limits")
    return configured


def _compile_link_properties(
    physics: _RigidPhysicsSpec,
    *,
    newton_solver_type: str | None,
    author_newton_shape_defaults: bool,
) -> tuple[RigidBodyPhysicsDesc, CollisionDesc, bool]:
    collision = CollisionDesc(
        enable_collision=physics.collision_enabled,
        dexsim=_compile_default_collision(physics),
        newton=_compile_newton_collision(
            physics,
            newton_solver_type=newton_solver_type,
            author_shape_defaults=author_newton_shape_defaults,
        ),
    )
    return (
        _compile_rigid_physics(physics, "dynamic"),
        collision,
        bool(physics.recompute_inertia),
    )


def configure_articulation_desc(
    desc: ArticulationDesc,
    cfg: ArticulationCfg,
    *,
    newton_solver_type: str | None = None,
) -> ArticulationDesc:
    """Apply one EmbodiChain config to exact source-resolved names.

    Regex/default/group semantics remain private to EmbodiChain. The DexSim
    descriptor receives only concrete link and joint properties.
    """
    if not desc.links:
        raise RuntimeError(
            f"Articulation source {desc.name!r} must be resolved before "
            "configuration."
        )
    for key, value in _newton_articulation_options(cfg, newton_solver_type).items():
        setattr(desc, key, value)
    preserve_source_physics = cfg.resolve_asset_physics_mode() == "preserve"
    setattr(desc, "_embodichain_preserve_source_physics", preserve_source_physics)
    for link in desc.links:
        # The Default adapter receives a source snapshot for descriptor/query
        # parity, but it must only call its native physical-attribute setter
        # for an actual user overlay. Keep that decision attached to the exact
        # resolved link so both backends share the same ownership boundary.
        setattr(link, "_embodichain_apply_physics", False)
        setattr(link, "_embodichain_mass_override", False)
    if preserve_source_physics:
        configured_fields = _configured_articulation_overlay_fields(cfg)
        if configured_fields:
            warnings.warn(
                "asset_physics_mode='preserve' ignores configured articulation "
                f"physics overlays: {', '.join(configured_fields)}. Set "
                "asset_physics_mode='overlay' to apply them.",
                UserWarning,
                stacklevel=2,
            )
        _apply_articulation_newton_gap_default(desc, newton_solver_type)
        return desc
    default_physics = _resolve_rigid_physics(
        cfg.attrs,
        newton_solver_type=newton_solver_type,
    )
    author_newton_shape_defaults = not _is_usd_path(_asset_file_path(cfg))
    default_link_properties = _compile_link_properties(
        default_physics,
        newton_solver_type=newton_solver_type,
        author_newton_shape_defaults=author_newton_shape_defaults,
    )
    link_properties = {link.name: default_link_properties for link in desc.links}

    claimed_links: dict[str, str] = {}
    link_names = [link.name for link in desc.links]
    for group_name, group in (cfg.link_attrs or {}).items():
        _, matched_names = resolve_matching_names(
            group.link_names_expr,
            link_names,
        )
        group_properties = _compile_link_properties(
            default_physics.merged(
                _resolve_rigid_physics(
                    group.attrs,
                    newton_solver_type=newton_solver_type,
                )
            ),
            newton_solver_type=newton_solver_type,
            author_newton_shape_defaults=author_newton_shape_defaults,
        )
        for link_name in matched_names:
            previous = claimed_links.get(link_name)
            if previous is not None:
                raise ValueError(
                    f"Link {link_name!r} matches both {previous!r} and "
                    f"{group_name!r}."
                )
            claimed_links[link_name] = group_name
            link_properties[link_name] = group_properties

    (
        joint_properties,
        joint_common,
        joint_limits,
        joint_target_modes,
    ) = _compile_joint_properties(
        desc,
        cfg,
        newton_solver_type=newton_solver_type,
    )

    # Commit only after every regex, value, and limit has been validated. Each
    # source-resolved item receives one exact-name update.
    for link_name, (
        rigid_body,
        collision,
        recompute_inertia,
    ) in link_properties.items():
        link = desc.get_link_desc(link_name)
        source_inertia_invalid = (
            getattr(link, "_embodichain_source_inertia_valid", None) is False
        )
        source_has_collision_geometry = (
            getattr(link, "_embodichain_has_collision_geometry", None) is True
        )
        # An all-zero/invalid source tensor is not an asset value that either
        # backend can safely preserve. Newton already derives its fallback
        # from shapes; make that fallback explicit in the shared descriptor so
        # Default does the same instead of retaining its native epsilon tensor.
        source_geometry_fallback = (
            source_inertia_invalid and source_has_collision_geometry
        )
        # A source link without collision geometry has no quantity from which
        # to recompute inertia. Keep its source/fallback tensor instead of
        # asking Newton to apply a mass override to an empty shape set. The
        # marker is attached by the URDF source resolver; explicit descriptors
        # without the marker retain the historical, caller-controlled behavior.
        effective_recompute = recompute_inertia or source_geometry_fallback
        if (
            effective_recompute
            and getattr(link, "_embodichain_has_collision_geometry", None) is False
        ):
            effective_recompute = False
        has_overlay = _has_articulation_link_physics_overlay(
            rigid_body,
            collision,
            recompute_inertia=effective_recompute,
        )
        # The descriptor is backend-neutral and should retain Newton blocks
        # even while a Default scene is being configured.  The marker is a
        # narrower policy used only by the Default post-load adapter: a
        # Newton-only overlay must not make it call the native setter.
        apply_physics = has_overlay and (
            newton_solver_type is not None
            or _has_default_articulation_link_physics_overlay(
                rigid_body,
                collision,
                recompute_inertia=effective_recompute,
            )
        )
        setattr(link, "_embodichain_apply_physics", apply_physics)
        setattr(link, "_embodichain_mass_override", rigid_body.mass is not None)
        if not has_overlay:
            continue
        if (
            rigid_body.density is not None
            and not effective_recompute
            and getattr(link, "_embodichain_source_inertia_valid", None) is True
        ):
            raise ValueError(
                f"Density override for source-backed link {link_name!r} requires "
                "mass_props.recompute_inertia=True. Density derives mass "
                "properties and cannot preserve the source inertia."
            )
        desc.set_link_properties(
            link_name,
            rigid_body=rigid_body,
            # The URDF resolver intentionally keeps source-owned collision
            # geometry outside LinkDesc.  An attribute-only CollisionDesc is
            # still required so the adapters can overlay properties onto the
            # native source shapes; it does not synthesize geometry.  Explicit
            # descriptors, including collisionless links, remain unchanged.
            collision=(
                collision if link.collisions or desc.urdf_path is not None else None
            ),
            replace_inertial=effective_recompute,
        )
    for joint_name, (default_desc, newton_desc) in joint_properties.items():
        lower_limit, upper_limit = joint_limits.get(joint_name, (None, None))
        common = joint_common[joint_name]
        desc.set_joint_properties(
            joint_name,
            lower_limit=lower_limit,
            upper_limit=upper_limit,
            effort_limit=common.get("effort_limit"),
            velocity_limit=common.get("velocity_limit"),
            armature=common.get("armature"),
            dexsim=default_desc,
            newton=newton_desc,
            newton_target_mode=joint_target_modes.get(joint_name),
        )
        if (
            newton_desc.damping is not None
            and desc.get_joint_desc(joint_name).newton.damping != newton_desc.damping
        ):
            raise RuntimeError(
                "DexSim did not retain passive_damping; install DexSim dev "
                "f32785317 or newer."
            )
        actuator_forcerange = getattr(newton_desc, "actuator_forcerange", None)
        if actuator_forcerange is not None:
            # Older DexSim descriptor merges kept only scalar drive fields, so
            # verify support and ensure the resolved joint carries the range.
            resolved = desc.get_joint_desc(joint_name).newton
            if not hasattr(resolved, "actuator_forcerange") or not hasattr(
                resolved, "actuator_forcelimited"
            ):
                raise RuntimeError(
                    "DexSim did not expose actuator_forcerange / "
                    "actuator_forcelimited on NewtonJointDesc; upgrade DexSim."
                )
            resolved.actuator_forcerange = actuator_forcerange
            resolved.actuator_forcelimited = newton_desc.actuator_forcelimited
    _apply_articulation_newton_gap_default(desc, newton_solver_type)
    return desc


def _apply_newton_gap_default(
    collisions: Sequence[CollisionDesc],
    newton_solver_type: str | None,
) -> None:
    """Fill missing imported-shape gaps with EmbodiChain's 1 mm default.

    Run after source properties and user overlays are merged. Author only the
    missing gap so source contact parameters, including an explicit zero gap,
    remain intact. The Default backend does not receive this Newton policy.
    """
    if newton_solver_type is None:
        return
    for collision in collisions:
        if collision.newton is None:
            values = {item.name: None for item in fields(NewtonCollisionDesc)}
            values["gap"] = 0.001
            collision.newton = NewtonCollisionDesc(**values)
        elif collision.newton.gap is None:
            collision.newton = replace(collision.newton, gap=0.001)


def _apply_articulation_newton_gap_default(
    desc: ArticulationDesc,
    newton_solver_type: str | None,
) -> None:
    """Carry imported contact defaults through the public Spawn descriptor."""
    if newton_solver_type is None:
        return
    for link in desc.links:
        if (
            not link.collisions
            and desc.urdf_path is not None
            and getattr(link, "_embodichain_has_collision_geometry", None) is not False
        ):
            # URDF geometry stays in the native importer. This descriptor only
            # overlays attributes onto its shapes; it creates no geometry.
            link.collisions.append(CollisionDesc())
        _apply_newton_gap_default(link.collisions, newton_solver_type)


def _has_articulation_link_physics_overlay(
    rigid_body: RigidBodyPhysicsDesc,
    collision: CollisionDesc,
    *,
    recompute_inertia: bool,
) -> bool:
    """Return whether an exact link has any authored physics overlay.

    ``RigidBodyPhysicsDesc.dynamic()`` is the compilation container for a
    sparse configuration; its actor type alone is not an authored override.
    Newton-only blocks are retained on the shared descriptor even when the
    active backend is Default; a separate predicate decides whether that
    backend should issue a native write.
    """
    if recompute_inertia:
        return True
    if any(
        getattr(rigid_body, name) is not None
        for name in (
            "mass",
            "density",
            "inertia",
            "com_position",
            "collision_filter_data",
            "dexsim",
        )
    ):
        return True
    if getattr(rigid_body, "newton", None) is not None:
        return True
    return any(
        getattr(collision, name) is not None
        for name in ("enable_collision", "dexsim", "newton")
    )


def _has_default_articulation_link_physics_overlay(
    rigid_body: RigidBodyPhysicsDesc,
    collision: CollisionDesc,
    *,
    recompute_inertia: bool,
) -> bool:
    """Return whether the Default adapter should write one link natively."""
    if recompute_inertia:
        return True
    if any(
        getattr(rigid_body, name) is not None
        for name in (
            "mass",
            "density",
            "inertia",
            "com_position",
            "collision_filter_data",
            "dexsim",
        )
    ):
        return True
    return any(
        getattr(collision, name) is not None for name in ("enable_collision", "dexsim")
    )


def _compile_joint_properties(
    desc: ArticulationDesc,
    cfg: ArticulationCfg,
    *,
    newton_solver_type: str | None,
) -> tuple[
    dict[str, tuple[DexsimJointDesc, NewtonJointDesc]],
    dict[str, dict[str, float]],
    dict[str, tuple[object, object]],
    dict[str, int],
]:
    joint_names = [joint.name for joint in desc.joints]
    control_parts = getattr(cfg, "control_parts", None)
    target_mode_cfg: object = None
    drive_type: str | None = None
    if cfg.joint_drive_props is not None:
        target_mode_cfg, drive_type = cfg.joint_drive_props._resolve_modes()

    joint_target_modes: dict[str, int] = {}
    if target_mode_cfg is not None:
        matches = _joint_property_matches(
            target_mode_cfg,
            joint_names,
            property_name="target_mode",
            numeric_only=False,
            control_parts=control_parts,
        )
        for joint_name, value in matches:
            joint_target_modes[joint_name] = _normalize_joint_target_mode(value)

    # A scalar drive type remains the fallback for joints not selected by an
    # explicit target-mode rule. The established force drive activates both
    # position and velocity targets.
    if drive_type is not None:
        fallback_target_mode = 0 if drive_type == "none" else 3
        for joint_name in joint_names:
            joint_target_modes.setdefault(joint_name, fallback_target_mode)

    active_joints = [
        name for name, mode in joint_target_modes.items() if mode in {1, 2, 3}
    ]
    if drive_type == "none" and active_joints:
        raise ValueError(
            "drive_type='none' conflicts with an active joint target_mode; "
            "use target_mode='none' or 'effort'."
        )
    if newton_solver_type is not None and drive_type == "acceleration":
        if active_joints:
            raise NotImplementedError(
                "Newton Spawn does not have an exact acceleration-drive "
                "equivalent; use drive_type='force' or disable the drive."
            )

    default_drive_mode = {
        None: None,
        "force": DriveType.FORCE,
        "acceleration": DriveType.ACCELERATION,
        "none": DriveType.NONE,
    }[drive_type]
    joint_properties = {
        joint_name: (
            DexsimJointDesc(
                drive_mode=(
                    DriveType.NONE
                    if joint_target_modes.get(joint_name) in {0, 4}
                    else (
                        (
                            default_drive_mode
                            if default_drive_mode is not None
                            else DriveType.FORCE
                        )
                        if joint_target_modes.get(joint_name) in {1, 2, 3}
                        else None
                    )
                )
            ),
            NewtonJointDesc(),
        )
        for joint_name in joint_names
    }
    joint_common: dict[str, dict[str, float]] = {
        joint_name: {} for joint_name in joint_names
    }
    property_fields = {
        "stiffness": ("stiffness", "target_ke"),
        "damping": ("damping", "target_kd"),
        "friction": ("joint_friction", "friction"),
    }
    for property_name in ("stiffness", "damping"):
        if cfg.joint_drive_props is None:
            continue
        configured = getattr(cfg.joint_drive_props, property_name)
        if configured is None:
            continue
        matches = _joint_property_matches(
            configured,
            joint_names,
            property_name=property_name,
            control_parts=control_parts,
        )
        for joint_name, value in matches:
            if not isinstance(value, numbers.Number):
                raise TypeError(
                    f"Articulation drive rule for {joint_name!r} and "
                    f"{property_name!r} must contain a numeric value."
                )
            scalar = float(value)
            default_desc, newton_desc = joint_properties[joint_name]
            default_field, newton_field = property_fields[property_name]
            setattr(default_desc, default_field, scalar)
            setattr(newton_desc, newton_field, scalar)

    if cfg.joint_drive_props is not None:
        source = cfg.joint_drive_props
        for property_name in (
            "max_effort",
            "max_velocity",
            "friction",
            "armature",
            "limit_stiffness",
            "limit_damping",
        ):
            configured = getattr(source, property_name)
            if configured is None:
                continue
            matches = _joint_property_matches(
                configured,
                joint_names,
                property_name=property_name,
                control_parts=control_parts,
            )
            for joint_name, value in matches:
                if not isinstance(value, numbers.Number):
                    raise TypeError(
                        f"Articulation joint rule for {joint_name!r} and "
                        f"{property_name!r} must contain a numeric value."
                    )
                scalar = float(value)
                default_desc, newton_desc = joint_properties[joint_name]
                if property_name == "armature":
                    joint_common[joint_name]["armature"] = scalar
                elif property_name == "limit_stiffness":
                    newton_desc.limit_ke = scalar
                elif property_name == "limit_damping":
                    newton_desc.limit_kd = scalar
                elif property_name == "max_effort":
                    default_desc.max_force = scalar
                    joint_common[joint_name]["effort_limit"] = scalar
                    if (
                        newton_solver_type in {"dexuni", "dexunicha"}
                        and source.has_explicit_max_effort
                    ):
                        # A source USD can carry a solver-specific limit that
                        # takes precedence over the shared joint descriptor.
                        newton_desc.effort_limit = scalar
                elif property_name == "max_velocity":
                    default_desc.max_velocity = scalar
                    joint_common[joint_name]["velocity_limit"] = scalar
                else:
                    default_field, newton_field = property_fields[property_name]
                    setattr(default_desc, default_field, scalar)
                    setattr(newton_desc, newton_field, scalar)

    if (
        isinstance(cfg.joint_drive_props, NewtonJointDrivePropertiesCfg)
        and cfg.joint_drive_props.passive_damping is not None
    ):
        if newton_solver_type is None:
            raise ValueError("passive_damping requires the Newton backend.")
        matches = _joint_property_matches(
            cfg.joint_drive_props.passive_damping,
            joint_names,
            property_name="passive_damping",
            control_parts=control_parts,
        )
        for joint_name, value in matches:
            if (
                not isinstance(value, numbers.Real)
                or not np.isfinite(value)
                or value < 0
            ):
                raise ValueError("passive_damping must be finite and nonnegative.")
            joint_properties[joint_name][1].damping = float(value)

    normalized_solver = (
        None
        if newton_solver_type is None
        else newton_solver_type.replace("-", "_").lower()
    )
    mujoco_newton_solvers = {"mujoco_warp", "mjwarp", "dexuni"}

    if (
        isinstance(cfg.joint_drive_props, NewtonJointDrivePropertiesCfg)
        and cfg.joint_drive_props.actuator_effort_limit
    ):
        if newton_solver_type is None:
            raise ValueError("actuator_effort_limit requires the Newton backend.")
        if normalized_solver not in mujoco_newton_solvers:
            raise ValueError(
                "actuator_effort_limit requires a MuJoCo-backed Newton solver "
                f"({sorted(mujoco_newton_solvers)}), got {newton_solver_type!r}."
            )
        if not cfg.joint_drive_props.has_explicit_max_effort:
            raise ValueError(
                "actuator_effort_limit requires max_effort to be explicitly "
                "configured for at least one driven joint."
            )
        limited = False
        for joint_name, (_, newton_desc) in joint_properties.items():
            limit = joint_common[joint_name].get("effort_limit")
            # Fixed joints and joints without an authored limit keep no range.
            if limit is None or joint_target_modes.get(joint_name) not in {1, 2, 3}:
                continue
            if not np.isfinite(limit) or limit < 0:
                raise ValueError(
                    "actuator_effort_limit requires finite nonnegative max_effort."
                )
            if not hasattr(newton_desc, "actuator_forcerange") or not hasattr(
                newton_desc, "actuator_forcelimited"
            ):
                raise RuntimeError(
                    "DexSim did not expose actuator_forcerange / "
                    "actuator_forcelimited on NewtonJointDesc; upgrade DexSim."
                )
            newton_desc.actuator_forcerange = (-limit, limit)
            newton_desc.actuator_forcelimited = True
            limited = True
        if not limited:
            raise ValueError(
                "actuator_effort_limit requires max_effort for at least one "
                "driven joint."
            )

    # Solvers that ignore Newton's target-mode enum still consume drive gains.
    # Masking inactive components makes NONE, EFFORT, and VELOCITY deterministic
    # across the currently supported solver set.
    for joint_name, target_mode in joint_target_modes.items():
        default_desc, newton_desc = joint_properties[joint_name]
        if target_mode in {0, 4}:
            default_desc.stiffness = 0.0
            default_desc.damping = 0.0
            newton_desc.target_ke = 0.0
            newton_desc.target_kd = 0.0
        elif target_mode == 2:
            default_desc.stiffness = 0.0
            newton_desc.target_ke = 0.0

    if (
        normalized_solver is not None
        and normalized_solver not in mujoco_newton_solvers
        and any(mode == 1 for mode in joint_target_modes.values())
    ):
        warnings.warn(
            f"Newton solver {newton_solver_type!r} does not consume "
            "joint_target_mode. POSITION is emulated with its configured "
            "gains and assumes the velocity target remains zero.",
            UserWarning,
            stacklevel=3,
        )

    joint_limits = _compile_joint_limits(desc, cfg)

    return joint_properties, joint_common, joint_limits, joint_target_modes


def _joint_limit_array(value: object) -> np.ndarray:
    """Convert a tensor/array/sequence limit value to a CPU NumPy array."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def _compile_joint_limits(
    desc: ArticulationDesc,
    cfg: ArticulationCfg,
) -> dict[str, tuple[object, object]]:
    """Compile regex or flattened-DOF joint limits before backend build."""
    joint_limits: dict[str, tuple[object, object]] = {}
    if cfg.qpos_limits is None:
        return joint_limits

    joint_names = [joint.name for joint in desc.joints]
    if isinstance(cfg.qpos_limits, dict):
        indices, _, values = resolve_matching_names_values(
            cfg.qpos_limits,
            joint_names,
        )
        for index, limits in zip(indices, values):
            limit_values = _joint_limit_array(limits).reshape(-1)
            if limit_values.size != 2:
                raise ValueError(
                    f"qpos_limits for {joint_names[index]!r} must contain "
                    "[lower, upper]."
                )
            lower_limit, upper_limit = map(float, limit_values)
            if not math.isfinite(lower_limit) or not math.isfinite(upper_limit):
                raise ValueError(
                    f"qpos_limits for {joint_names[index]!r} must be finite."
                )
            if lower_limit > upper_limit:
                raise ValueError(
                    f"qpos_limits for {joint_names[index]!r} has lower limit "
                    f"{lower_limit} greater than upper limit {upper_limit}."
                )
            joint_limits[joint_names[index]] = (lower_limit, upper_limit)
        return joint_limits

    dof_joints = [joint for joint in desc.joints if joint.dof_count > 0]
    dof_count = sum(joint.dof_count for joint in dof_joints)
    limit_values = _joint_limit_array(cfg.qpos_limits)
    expected_shape = (dof_count, 2)
    if tuple(limit_values.shape) != expected_shape:
        raise ValueError(
            "Array qpos_limits must have flattened source-resolved DOF shape "
            f"{expected_shape}, got {tuple(limit_values.shape)}."
        )
    if not np.isfinite(limit_values).all():
        raise ValueError("Array qpos_limits must contain only finite values.")
    if np.any(limit_values[:, 0] > limit_values[:, 1]):
        raise ValueError(
            "Array qpos_limits contains a lower limit greater than its upper limit."
        )

    dof_start = 0
    for joint in dof_joints:
        dof_stop = dof_start + joint.dof_count
        joint_values = limit_values[dof_start:dof_stop]
        if joint.dof_count == 1:
            lower_limit: object = float(joint_values[0, 0])
            upper_limit: object = float(joint_values[0, 1])
        else:
            lower_limit = joint_values[:, 0].copy()
            upper_limit = joint_values[:, 1].copy()
        joint_limits[joint.name] = (lower_limit, upper_limit)
        dof_start = dof_stop
    return joint_limits


def _joint_property_matches(
    configured: object,
    joint_names: list[str],
    *,
    property_name: str,
    numeric_only: bool = True,
    control_parts: dict[str, Sequence[str]] | None = None,
) -> list[tuple[str, object]]:
    """Resolve scalar, regex, and robot control-part drive rules."""
    scalar_types = (numbers.Number,) if numeric_only else (numbers.Number, str)
    if isinstance(configured, scalar_types):
        return [(name, configured) for name in joint_names]
    if isinstance(configured, dict):
        control_parts = control_parts or {}
        part_rules = {
            name: value for name, value in configured.items() if name in control_parts
        }
        direct_rules = {
            name: value
            for name, value in configured.items()
            if name not in control_parts
        }

        resolved: dict[str, object] = {}
        owners: dict[str, str] = {}
        for part_name, value in part_rules.items():
            expressions = list(control_parts[part_name])
            if not expressions:
                raise ValueError(f"Robot control part {part_name!r} has no joints.")
            indices, _, _ = resolve_matching_names_values(
                {expression: value for expression in expressions},
                joint_names,
            )
            for index in indices:
                joint_name = joint_names[index]
                previous = owners.get(joint_name)
                if previous is not None:
                    raise ValueError(
                        f"Joint {joint_name!r} is selected by both control "
                        f"parts {previous!r} and {part_name!r} for drive "
                        f"property {property_name!r}."
                    )
                resolved[joint_name] = value
                owners[joint_name] = part_name

        if direct_rules:
            indices, _, values = resolve_matching_names_values(
                direct_rules,
                joint_names,
            )
            # Exact/regex joint rules intentionally override a broader control
            # part rule, matching RobotCfg's public configuration contract.
            for index, value in zip(indices, values):
                resolved[joint_names[index]] = value
        return [(name, resolved[name]) for name in joint_names if name in resolved]
    expected = "number" if numeric_only else "string/integer"
    raise TypeError(
        f"Articulation drive property {property_name!r} must be a {expected} "
        f"or regex-to-{expected} mapping."
    )


def _compile_rigid_physics(
    physics: _RigidPhysicsSpec,
    body_type: str,
) -> RigidBodyPhysicsDesc:
    actor_types = {
        "dynamic": ActorType.DYNAMIC,
        "kinematic": ActorType.KINEMATIC,
        "static": ActorType.STATIC,
    }
    try:
        actor_type = actor_types[body_type]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported rigid body_type {body_type!r}; expected one of "
            f"{tuple(actor_types)}."
        ) from exc

    mass_value = physics.mass_props.get("mass")
    density_value = physics.mass_props.get("density")
    if mass_value is not None and float(mass_value) < 0:
        raise ValueError("Rigid-body mass cannot be negative.")
    if density_value is not None and float(density_value) <= 0:
        raise ValueError("Rigid-body density must be positive.")
    if mass_value == 0 and density_value is None:
        raise ValueError("Rigid-body density is required when mass is zero.")

    inertia = _rigid_array(
        physics.mass_props.get("inertia"),
        field_name="inertia",
        allowed_sizes=(3, 9),
    )
    if inertia is not None and physics.recompute_inertia:
        raise ValueError(
            "Rigid-body inertia cannot be explicit when recompute_inertia is true."
        )
    com_position = _rigid_array(
        physics.mass_props.get("com_position"),
        field_name="com_position",
        allowed_sizes=(3,),
    )
    com_quaternion = _rigid_array(
        physics.mass_props.get("com_quaternion"),
        field_name="com_quaternion",
        allowed_sizes=(4,),
    )
    if inertia is not None:
        if mass_value is None or float(mass_value) <= 0:
            raise ValueError("Explicit rigid-body inertia requires a positive mass.")
        if inertia.size == 3 and (np.any(inertia <= 0.0) or np.allclose(inertia, 0.0)):
            raise ValueError(
                "Rigid-body inertia must contain positive principal moments."
            )
        if inertia.size == 9:
            inertia_matrix = inertia.reshape(3, 3)
            if not np.allclose(inertia_matrix, inertia_matrix.T, atol=1.0e-6):
                raise ValueError("Rigid-body inertia matrix must be symmetric.")
            if np.any(np.linalg.eigvalsh(inertia_matrix) <= 0.0):
                raise ValueError("Rigid-body inertia matrix must be positive definite.")
    if com_quaternion is not None:
        quaternion_norm = float(np.linalg.norm(com_quaternion))
        if quaternion_norm <= 1.0e-8:
            raise ValueError("Rigid-body com_quaternion cannot be zero.")
        com_quaternion = com_quaternion / quaternion_norm

    if body_type != "static":
        mass = (
            float(mass_value)
            if mass_value is not None and float(mass_value) > 0
            else None
        )
        density = (
            float(density_value)
            if mass is None and density_value is not None and float(density_value) > 0
            else None
        )
    else:
        # Both backends ignore mass properties on static actors. Omitting them
        # also avoids a Newton build warning for the common default cfg.
        mass = None
        density = None
        inertia = None
        com_position = None
        com_quaternion = None

    if inertia is not None:
        if inertia.size == 3:
            inertia = _principal_inertia_matrix(
                inertia,
                (
                    com_quaternion
                    if com_quaternion is not None
                    else np.array([0, 0, 0, 1])
                ),
            )
        else:
            inertia = inertia.reshape(3, 3)
            if com_quaternion is not None:
                warnings.warn(
                    "com_quaternion is ignored for a body-frame inertia matrix.",
                    UserWarning,
                    stacklevel=3,
                )
    elif com_quaternion is not None:
        raise ValueError(
            "Rigid-body com_quaternion requires explicit principal inertia."
        )

    if physics.default_rigid_props:
        default_values = {item.name: None for item in fields(DexsimPhysicsDesc)}
        default_values.update(physics.default_rigid_props)
        default_desc = DexsimPhysicsDesc(**default_values)
    else:
        default_desc = None
    return RigidBodyPhysicsDesc(
        actor_type=actor_type,
        mass=mass,
        density=density,
        inertia=inertia,
        com_position=com_position,
        dexsim=default_desc,
        newton=None,
    )


def _rigid_array(
    value: object | None,
    *,
    field_name: str,
    allowed_sizes: tuple[int, ...],
) -> np.ndarray | None:
    """Validate and copy a rigid-body mass-property array."""
    if value is None:
        return None
    result = np.asarray(value, dtype=np.float32).reshape(-1)
    if result.size not in allowed_sizes or not np.all(np.isfinite(result)):
        expected = " or ".join(str(size) for size in allowed_sizes)
        raise ValueError(
            f"Rigid-body {field_name} must contain {expected} finite values."
        )
    return result.copy()


def _common_collision_envelope(
    physics: _RigidPhysicsSpec,
) -> tuple[float | None, float | None]:
    """Validate and return the portable contact/rest envelope."""

    def optional_float(value: object | None, field_name: str) -> float | None:
        if value is None:
            return None
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{field_name} must be a finite number.") from exc
        if not math.isfinite(result):
            raise ValueError(f"{field_name} must be finite.")
        return result

    contact_offset = optional_float(physics.contact_offset, "contact_offset")
    rest_offset = optional_float(physics.rest_offset, "rest_offset")
    if contact_offset is not None and contact_offset < 0.0:
        raise ValueError("contact_offset must be non-negative.")
    if (
        contact_offset is not None
        and rest_offset is not None
        and contact_offset < rest_offset
    ):
        raise ValueError("contact_offset must be no smaller than rest_offset.")
    return contact_offset, rest_offset


def _compile_default_collision(
    physics: _RigidPhysicsSpec,
) -> DexsimCollisionDesc | None:
    values = dict(physics.material_props)
    contact_offset, rest_offset = _common_collision_envelope(physics)
    if contact_offset is not None:
        values["contact_offset"] = contact_offset
    if rest_offset is not None:
        values["rest_offset"] = rest_offset
    values.update(physics.default_collision_props)
    if not values:
        return None
    configured = {item.name: None for item in fields(DexsimCollisionDesc)}
    configured.update(values)
    return DexsimCollisionDesc(**configured)


def _compile_newton_collision(
    physics: _RigidPhysicsSpec,
    *,
    mesh_collision: MeshCollisionCfg | None = None,
    newton_solver_type: str | None = None,
    author_shape_defaults: bool = False,
) -> NewtonCollisionDesc | None:
    # Keep partial descriptors sparse for source overlays. Once a newly authored
    # shape has a Newton override, fill the Spawn margin/gap defaults because a
    # non-None descriptor suppresses DexSim's descriptor factory defaults.
    values = {field.name: None for field in fields(NewtonCollisionDesc)}
    raw_contact_fields = {"solref", "solimp", "solmix"}.intersection(
        physics.newton_collision_props.keys() | physics.newton_material_props.keys()
    )
    unsupported_fields = raw_contact_fields.difference(values)
    if unsupported_fields:
        raise NotImplementedError(
            "This DexSim build cannot preserve raw MuJoCo contact parameters "
            f"{sorted(unsupported_fields)}. Install a DexSim build exposing these "
            "NewtonCollisionDesc fields; "
            "ke/kd are not an equivalent replacement for authored solimp."
        )
    contact_offset, rest_offset = _common_collision_envelope(physics)
    native_margin = physics.newton_collision_props.get("margin")
    native_gap = physics.newton_collision_props.get("gap")
    if rest_offset is not None:
        values["margin"] = rest_offset
    if contact_offset is not None and native_gap is None:
        effective_margin = native_margin if native_margin is not None else rest_offset
        if effective_margin is None:
            if newton_solver_type is not None:
                raise ValueError(
                    "Newton requires rest_offset (or a native margin) when a "
                    "portable contact_offset is configured."
                )
        else:
            try:
                gap = contact_offset - float(effective_margin)
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    "Newton collision margin must be a finite number."
                ) from exc
            if not math.isfinite(gap):
                raise ValueError("Newton collision margin must be finite.")
            if gap < 0.0:
                raise ValueError(
                    "Newton collision margin must be no larger than contact_offset."
                )
            values["gap"] = gap
    values.update(physics.newton_collision_props)
    if mesh_collision is not None and mesh_collision.max_hull_vertices is not None:
        if not hasattr(NewtonCollisionDesc(), "max_hull_vertices"):
            raise RuntimeError(
                "Setting max_hull_vertices requires a DexSim build with "
                "NewtonCollisionDesc.max_hull_vertices."
            )
        values["max_hull_vertices"] = mesh_collision.max_hull_vertices
    if mesh_collision is not None and mesh_collision.approximation == "heightfield":
        values["convert_to_heightfield"] = True
        values["heightfield_resolution"] = mesh_collision.heightfield_resolution
    if mesh_collision is not None and mesh_collision.approximation == "sdf":
        values["force_sdf"] = (
            True if mesh_collision.force_sdf is None else mesh_collision.force_sdf
        )
        for field_name in (
            "is_hydroelastic",
            "sdf_narrow_band_range",
            "sdf_target_voxel_size",
            "sdf_texture_format",
            "sdf_padding",
        ):
            value = getattr(mesh_collision, field_name)
            if value is not None:
                values[field_name] = value
        if mesh_collision.sdf_resolution is not None:
            values["sdf_max_resolution"] = int(mesh_collision.sdf_resolution)
    values.update(physics.newton_material_props)
    dynamic_friction = physics.material_props.get("dynamic_friction")
    if dynamic_friction is not None:
        values["mu"] = float(dynamic_friction)
    solver_contact_fields = NEWTON_CONTACT_SOLVER_FIELDS.get(newton_solver_type)
    restitution = physics.material_props.get("restitution")
    if restitution is not None and (
        solver_contact_fields is None or "restitution" in solver_contact_fields
    ):
        values["restitution"] = float(restitution)
    if all(value is None for value in values.values()):
        return None
    if author_shape_defaults:
        defaults = NewtonCollisionDesc()
        if values["margin"] is None:
            values["margin"] = defaults.margin
        if values["gap"] is None:
            values["gap"] = defaults.gap
    return NewtonCollisionDesc(**values)


def _compile_shape_geometry(
    shape: ShapeCfg,
    *,
    segment_name: str,
    body_type: str,
    newton_solver_type: str | None = None,
) -> tuple[GeometryDesc, CollisionApproximation, int, str]:
    """Compile one primitive or mesh, never an entire compound convex hull."""
    if isinstance(shape, MeshCfg):
        geometry = _mesh_geometry_from_cfg(shape, segment_name=segment_name)
        collision_cfg = shape.collision or MeshCollisionCfg()
        approximation = {
            "convex_hull": CollisionApproximation.CONVEX_HULL,
            "convex_decomposition": CollisionApproximation.CONVEX_DECOMPOSITION,
            "triangle_mesh": CollisionApproximation.NONE,
            "heightfield": CollisionApproximation.NONE,
            "sdf": CollisionApproximation.SDF,
        }[collision_cfg.approximation]
        max_hulls = collision_cfg.max_hulls or 1
        acd_method = collision_cfg.acd_method or "visacd"

        if (
            collision_cfg.approximation == "triangle_mesh"
            and body_type != "static"
            and not (
                collision_cfg.allow_moving_triangle_mesh
                and newton_solver_type is not None
            )
        ):
            raise ValueError(
                "triangle_mesh collision is supported only for static rigid objects."
            )

        # Projective UV mapping is applied to the materialized RenderBody by
        # RigidObject after Spawn has created the file-backed mesh.
        if (
            collision_cfg.approximation == "convex_decomposition"
            and acd_method not in ("visacd", "coacd", "vhacd")
        ):
            raise ValueError(
                "Spawn supports only acd_method='visacd', 'coacd', or 'vhacd' "
                "for convex_decomposition."
            )
        if collision_cfg.sdf_resolution is not None:
            logger.log_warning(
                "CollisionApproximation.SDF is preserved and Newton receives "
                "sdf_max_resolution, but the DexSim descriptor does not expose "
                "its cooking resolution."
            )
        return (
            geometry,
            approximation,
            max(1, max_hulls),
            acd_method,
        )

    if isinstance(shape, CubeCfg):
        size = tuple(float(value) for value in shape.size)
        if len(size) != 3 or any(value <= 0 for value in size):
            raise ValueError("CubeCfg.size must contain three positive values.")
        return GeometryDesc.cube(size), CollisionApproximation.NONE, 1, "coacd"

    if isinstance(shape, PlaneCfg):
        if body_type != "static":
            raise ValueError("PlaneCfg collision requires body_type='static'.")
        size = tuple(float(value) for value in shape.size)
        if len(size) != 2 or any(
            not math.isfinite(value) or value <= 0 for value in size
        ):
            raise ValueError("PlaneCfg.size must contain two finite positive values.")
        return GeometryDesc.plane(size), CollisionApproximation.NONE, 1, "coacd"

    if isinstance(shape, SphereCfg):
        if shape.radius <= 0:
            raise ValueError("SphereCfg.radius must be positive.")
        return (
            GeometryDesc.sphere(float(shape.radius)),
            CollisionApproximation.NONE,
            1,
            "coacd",
        )

    if isinstance(shape, CylinderCfg):
        shape.__post_init__()
        return (
            GeometryDesc.cylinder(
                shape.radius, shape.half_height, axis=shape.axis.lower()
            ),
            CollisionApproximation.NONE,
            1,
            "coacd",
        )

    raise NotImplementedError(
        f"RigidObjectCfg shape {type(shape).__name__!r} is not supported by "
        "the Spawn converter; supported leaf shapes are MeshCfg, CubeCfg, "
        "PlaneCfg, SphereCfg, and CylinderCfg."
    )


def _compile_load_option(shape: object) -> DexsimLoadOption | None:
    """Translate mesh import options without leaking EmbodiChain config types."""
    if not isinstance(shape, MeshCfg):
        return None
    source = shape.load_option
    option = DexsimLoadOption()
    option.rebuild_normals = bool(source.rebuild_normals)
    option.rebuild_tangent = bool(source.rebuild_tangent)
    option.rebuild_3rdnormal = bool(source.rebuild_3rdnormal)
    option.rebuild_3rdtangent = bool(source.rebuild_3rdtangent)
    option.smooth = float(source.smooth)
    return option


def _compile_visual_material(
    object_uid: str,
    cfg: VisualMaterialCfg | None,
) -> tuple[str | None, tuple[str, MaterialDesc] | None]:
    if cfg is None:
        return None, None
    from embodichain.lab.sim.material import _material_desc_from_cfg

    key = cfg.uid or f"{object_uid}_material"
    desc = _material_desc_from_cfg(cfg, key)
    if not cfg.uid:
        # Replacements may keep the object UID while changing appearance. Reuse
        # an implicit template only for the same normalized material definition.
        digest = hashlib.sha256(repr(desc).encode("utf-8")).hexdigest()[:16]
        key = f"{key}_{digest}"
        desc.name = key
    return key, (key, desc)


def _pose_from_cfg(cfg: object) -> np.ndarray:
    local_pose = getattr(cfg, "init_local_pose", None)
    if local_pose is not None:
        pose = np.asarray(local_pose, dtype=np.float32).reshape(4, 4).copy()
    else:
        position = _vector3(getattr(cfg, "init_pos"), field_name="init_pos")
        rotation_deg = _vector3(getattr(cfg, "init_rot"), field_name="init_rot")
        rx, ry, rz = np.deg2rad(rotation_deg)
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)
        rot_x = np.array(
            ((1.0, 0.0, 0.0), (0.0, cx, -sx), (0.0, sx, cx)),
            dtype=np.float32,
        )
        rot_y = np.array(
            ((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy)),
            dtype=np.float32,
        )
        rot_z = np.array(
            ((cz, -sz, 0.0), (sz, cz, 0.0), (0.0, 0.0, 1.0)),
            dtype=np.float32,
        )
        pose = np.eye(4, dtype=np.float32)
        # Match EmbodiChain's shared matrix_from_euler(..., "XYZ") contract
        # used by the legacy RigidObject reset path.
        pose[:3, :3] = rot_x @ rot_y @ rot_z
        pose[:3, 3] = position

    if not np.isfinite(pose).all():
        raise ValueError("init_local_pose must contain finite values.")
    if not np.allclose(pose[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6):
        raise ValueError("init_local_pose must be a homogeneous 4x4 transform.")
    return pose


def _vector3(value: object, *, field_name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32).reshape(-1)
    if result.size != 3 or not np.isfinite(result).all():
        raise ValueError(f"{field_name} must contain three finite values.")
    if field_name == "body_scale" and np.any(result <= 0):
        raise ValueError("body_scale values must be positive.")
    return result.copy()


def _required_uid(value: str | None, label: str) -> str:
    if value is None or not str(value).strip():
        raise ValueError(f"{label} uid must be specified before Spawn conversion.")
    uid = str(value)
    if "/" in uid:
        raise ValueError(f"{label} uid cannot contain '/': {uid!r}.")
    return uid


def _articulation_uid(value: str | None, path: str | None) -> str:
    if value is not None and str(value).strip():
        return _required_uid(str(value), "Articulation")
    if path is None or not str(path).strip():
        raise ValueError(
            "Articulation uid is required when its source path is unresolved."
        )
    inferred = os.path.splitext(os.path.basename(str(path)))[0]
    return _required_uid(inferred, "Articulation")


def _is_usd_path(path: object) -> bool:
    return str(path).lower().endswith((".usd", ".usda", ".usdc", ".usdz"))


def _is_missing(value: object) -> bool:
    # ``@configclass`` deepcopy can create a distinct _MISSING_TYPE instance.
    return value is MISSING or isinstance(value, type(MISSING))
