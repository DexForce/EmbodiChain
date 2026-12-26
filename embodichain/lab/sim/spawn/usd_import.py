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

"""Compile a USD import completely before native scene declaration."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from dexsim.spawn import (
    ArticulationDesc,
    CableDesc,
    TriangleSurfaceBodyDesc,
    LinkDesc,
    MeshObjectDesc,
    SceneDesc,
    TetrahedralBodyDesc,
)
from dexsim.types import ActorType

from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    ArticulationRootPropertiesCfg,
    CableAttachmentCfg,
    CableObjectCfg,
    CablePhysicsCfg,
    RigidObjectCfg,
    RobotCfg,
    VisualObjectCfg,
    UsdSourceCfg,
    UsdImportCfg,
    VolumeDeformableObjectCfg,
    SurfaceDeformableObjectCfg,
)
from embodichain.lab.sim.cfg.attachments import _require_attachment_solver
from embodichain.lab.sim.cfg.physics import (
    NewtonPhysicsCfg,
    _effective_newton_solver_type,
    _require_cha_runtime,
)
from embodichain.lab.sim.objects import (
    Articulation,
    CableObject,
    RigidObject,
    Robot,
    VisualObject,
    VolumeDeformableObject,
    SurfaceDeformableObject,
)
from embodichain.lab.sim.sensors import Camera, CameraCfg, StereoCamera, StereoCameraCfg
from embodichain.lab.sim.sensors.registry import _resolve_sensor_factory
from .descriptors import (
    _cable_contact_spec,
    _cable_physics_desc,
    _compile_newton_collision,
    _pose_from_cfg,
    _required_uid,
    configure_articulation_desc,
)
from .usd import (
    _configure_articulation_usd,
    _configure_rigid_usd,
    _overlay_optional_properties,
    _parse_usd_source,
    _source_pose,
    _set_resolved_usd_pose,
    _has_native_gaussian_renders,
    _source_visual_elements,
)

if TYPE_CHECKING:
    from embodichain.lab.sim.cfg import PhysicsBackendCfg
    from embodichain.lab.sim.sim_manager import SimulationManager

__all__: list[str] = []


@dataclass
class _UsdImportPlan:
    source: SceneDesc
    declarations: list[tuple[str, str, Any, Any]]
    mounted_sensors: list[Any]
    resource_uids: dict[str, str]
    resource_types: dict[str, str]
    constraint_uids: dict[str, str]
    resource_source_paths: dict[str, str]
    native_gaussians: bool = False
    source_visual_elements: dict[str, tuple[dict[str, object], ...]] = field(
        default_factory=dict
    )


def _source_path(descriptor: Any) -> str:
    usd = getattr(descriptor, "usd", None)
    return usd.prim_path if usd is not None and usd.prim_path else descriptor.name


def _usd_cable_cfg(
    descriptor: CableDesc, overrides: Mapping[str, Any] | None
) -> CableObjectCfg:
    """Apply sparse cable properties before declaring the descriptor and its facade."""
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, Mapping):
        raise TypeError("USD cable overrides must be a sparse mapping.")
    unknown = overrides.keys() - {
        "uid",
        "attrs",
        "fixed_segments",
        "collision_filter_span",
    }
    if unknown:
        raise ValueError(f"Unknown USD cable override fields: {sorted(unknown)}.")
    attrs = overrides.get("attrs", {})
    if not isinstance(attrs, Mapping):
        raise TypeError("USD cable attrs must be a sparse mapping.")
    parsed_physics = asdict(descriptor.physics)
    if parsed_physics["plasticity"] is not None and isinstance(
        attrs.get("plasticity"), Mapping
    ):
        attrs = {
            **attrs,
            "plasticity": {**parsed_physics["plasticity"], **attrs["plasticity"]},
        }
    physics_cfg = CablePhysicsCfg(**{**parsed_physics, **attrs})
    if overrides:
        if "uid" in overrides:
            descriptor.name = _required_uid(overrides["uid"], "Cable object")
        # Preserve the difference between an omitted coefficient and an explicit zero/None.
        descriptor.physics = _cable_physics_desc(physics_cfg)
        contact = _cable_contact_spec(physics_cfg)
        descriptor.collision = _overlay_optional_properties(
            descriptor.collision,
            _compile_newton_collision(contact, newton_solver_type="dexuni"),
        )
        if contact.collision_enabled is not None:
            descriptor.enable_collision = contact.collision_enabled
        for name in ("fixed_segments", "collision_filter_span"):
            if name in overrides:
                setattr(descriptor, name, overrides[name])
        # Revalidate indices, attachments and thickness against the source
        # geometry before publishing any part of this freshly parsed scene.
        descriptor.__post_init__()

    frames = descriptor.segment_quaternions
    return CableObjectCfg(
        uid=descriptor.name,
        points=descriptor.points,
        radius=descriptor.radius,
        init_local_pose=descriptor.pose,
        segment_quaternions=None if frames is None else frames[:, [1, 2, 3, 0]],
        closed=descriptor.closed,
        fixed_segments=descriptor.fixed_segments,
        attrs=physics_cfg,
        collision_filter_span=descriptor.collision_filter_span,
        render_mode=descriptor.render_mode,
    )


def _require_collision_filter_solver(
    solver_type: str | None, solver_cfg: Mapping[str, Any] | object | None
) -> None:
    """Check native solver restrictions that can be resolved before declaration."""
    if solver_type != "dexuni":
        raise NotImplementedError(
            "USD deformable collision filters require DexUni composed (MJVBD)."
        )
    options = (
        solver_cfg
        if isinstance(solver_cfg, Mapping)
        else getattr(solver_cfg, "options", {})
    )
    collision = options.get(
        "collision_options", getattr(solver_cfg, "collision_options", {})
    )
    if (
        collision.get("enable_rigid_soft_full_surface_contact")
        or collision.get("rigid_soft_full_surface_shape_indices") is not None
        or options.get(
            "full_surface_contact_targets",
            getattr(solver_cfg, "full_surface_contact_targets", None),
        )
        is not None
        or options.get(
            "full_surface_immovable_particle_shapes_only",
            getattr(solver_cfg, "full_surface_immovable_particle_shapes_only", False),
        )
    ):
        raise NotImplementedError(
            "USD deformable collision filters require DexUni point contacts."
        )


def _rebind_deformable_relationships(
    source: SceneDesc, renamed: Mapping[str, str]
) -> None:
    """Resolve relationship endpoints against the final USD asset UIDs."""
    particles = {item.name for item in source.particle_sets}
    bodies = {item.name: item for item in (*source.mesh_objects, *source.articulations)}

    def particle_uid(name: str, relationship_name: str) -> str:
        uid = renamed.get(name)
        if uid is None or uid not in particles:
            raise ValueError(
                f"USD relationship {relationship_name!r} has missing particle endpoint {name!r}."
            )
        return uid

    def rigid_endpoint(
        name: str, link_name: str | None, relationship_name: str
    ) -> tuple[str, MeshObjectDesc | LinkDesc]:
        target = bodies.get(renamed.get(name))
        if isinstance(target, ArticulationDesc):
            if not link_name:
                raise ValueError(
                    f"USD relationship {relationship_name!r} requires a link on {name!r}."
                )
            try:
                return target.name, target.get_link_desc(link_name)
            except (KeyError, ValueError) as exc:
                raise ValueError(
                    f"USD relationship {relationship_name!r} cannot resolve link "
                    f"{link_name!r} on {name!r}: {exc}"
                ) from exc
        if target is None or target.physics is None or link_name is not None:
            raise ValueError(
                f"USD relationship {relationship_name!r} has invalid rigid endpoint {name!r}."
            )
        return target.name, target

    for cable in source.cables:
        for anchor in (cable.start_attachment, cable.end_attachment):
            if anchor is not None:
                anchor.target, _ = rigid_endpoint(
                    anchor.target, anchor.link_name, cable.name
                )
    for attachment in getattr(source, "attachments", ()):
        attachment.source = particle_uid(attachment.source, attachment.name)
        if attachment.target_particles is None:
            attachment.target, target = rigid_endpoint(
                attachment.target, attachment.link_name, attachment.name
            )
            if (
                isinstance(target, MeshObjectDesc)
                and target.physics.actor_type == ActorType.STATIC
            ):
                raise NotImplementedError(
                    f"USD attachment {attachment.name!r} requires a moving rigid body or articulation link."
                )
        else:
            attachment.target = particle_uid(attachment.target, attachment.name)
    for collision_filter in getattr(source, "deformable_collision_filters", ()):
        collision_filter.deformable = particle_uid(
            collision_filter.deformable, collision_filter.name
        )
        collision_filter.target, target = rigid_endpoint(
            collision_filter.target, collision_filter.link_name, collision_filter.name
        )
        collider_index = collision_filter.collider_index
        if collider_index is not None and collider_index >= len(target.collisions):
            raise ValueError(
                f"USD collision filter {collision_filter.name!r} has an out-of-range collider_index."
            )


def _compile_usd_import(
    manager: SimulationManager | None,
    recipe: UsdImportCfg,
    *,
    reserved_uids: tuple[str, ...] = (),
    physics_backend: str = "default",
    device_type: str = "cpu",
    physics_cfg: PhysicsBackendCfg | None = None,
) -> _UsdImportPlan:
    """Compile source identities and descriptors, optionally declaring facades.

    Without a manager, no World or facade is created and Gaussian appearance
    remains descriptive metadata. Identity, overrides and constraints use the
    same compiler; native admission belongs to the manager path.
    """
    recipe.validate_import()
    if manager is not None:
        physics_backend = manager.physics.name
        device_type = manager.device.type
        physics_cfg = getattr(manager.sim_config, "physics_cfg", None)
    solver_cfg = getattr(physics_cfg, "solver_cfg", None)
    requires_grad = getattr(physics_cfg, "requires_grad", False)
    solver_type = None
    if physics_backend == "newton":
        if manager is None and isinstance(physics_cfg, NewtonPhysicsCfg):
            # Validate the same native options during configured-scene preflight.
            native_cfg = replace(physics_cfg, device=device_type).to_dexsim_cfg(
                gpu_id=0
            )
            solver_cfg = native_cfg.solver_cfg
        solver_type = (
            _effective_newton_solver_type(solver_cfg)
            if manager is None
            else manager._active_newton_solver_type
        )
    if solver_type == "dexunicha":
        _require_cha_runtime(device_type, requires_grad)
    file_path = recipe.source.file_path
    source = _parse_usd_source(
        recipe.source, name=recipe.name, namespace=recipe.namespace
    )
    if source.gaussian_splats:
        raise NotImplementedError(
            "USD Gaussian-splat imports are not supported by the EmbodiChain USD entry point."
        )
    source_visuals = {
        id(item): _source_visual_elements(item) for item in source.mesh_objects
    }
    native_gaussians = any(
        _has_native_gaussian_renders(item) for item in source.mesh_objects
    )
    if native_gaussians and manager is not None:
        native_gaussians = manager._prepare_native_usd_gaussians(source.mesh_objects)
        if native_gaussians:
            for item in source.mesh_objects:
                if _has_native_gaussian_renders(item):
                    item.per_env = manager.num_envs > 1
    unsupported_particles = [
        type(item).__name__
        for item in source.particle_sets
        if not isinstance(item, (TetrahedralBodyDesc, TriangleSurfaceBodyDesc))
    ]
    if unsupported_particles:
        raise NotImplementedError(
            f"Unsupported USD particle-set types: {unsupported_particles}."
        )
    attachments = getattr(source, "attachments", ())
    rest_lengths = recipe.attachment_rest_lengths
    if rest_lengths:
        unresolved = rest_lengths.keys() - {item.name for item in attachments}
        if unresolved:
            raise ValueError(
                f"Unknown USD attachments for rest lengths: {sorted(unresolved)}."
            )
        source.attachments = attachments = [
            (
                replace(item, rest_length=rest_lengths[item.name])
                if item.name in rest_lengths
                else item
            )
            for item in attachments
        ]
    collision_filters = getattr(source, "deformable_collision_filters", ())
    if source.cables or attachments or collision_filters:
        if physics_backend != "newton" or device_type != "cuda" or requires_grad:
            raise NotImplementedError(
                "USD cables and deformable relationships require non-gradient Newton on CUDA."
            )
    if source.cables and solver_type != "dexuni":
        raise NotImplementedError("USD cables require DexUni composed.")
    if source.cables and source.particle_sets:
        raise NotImplementedError(
            "Cable episode reset does not support deformable particles in the same arena."
        )
    for attachment in attachments:
        _require_attachment_solver(solver_type, attachment)
    if collision_filters:
        _require_collision_filter_solver(solver_type, solver_cfg)
    if manager is not None:
        manager._spawn_scene._require_compatible_particles(
            cables=bool(source.cables), particles=bool(source.particle_sets)
        )
        if source.cables:
            manager._require_cable_declaration()
    resources = list(source.iter_entities())
    source_paths_by_id = {id(item): _source_path(item) for item in resources}
    counts = Counter(source_paths_by_id.values())
    occurrences: Counter[str] = Counter()
    resource_keys = {}
    for item in resources:
        path = source_paths_by_id[id(item)]
        resource_keys[id(item)] = (
            path if counts[path] == 1 else f"{path}#{occurrences[path]}"
        )
        occurrences[path] += 1
    deformable_relationships = (*attachments, *collision_filters)
    relationships = {
        id(item) for item in (*source.constraints, *deformable_relationships)
    }
    descriptors = [item for item in resources if id(item) not in relationships]
    robot_cfgs = recipe.robot_cfgs
    asset_cfgs = recipe.asset_cfgs
    source_paths = {
        _source_path(item)
        for item in (
            *source.mesh_objects,
            *source.articulations,
            *source.particle_sets,
            *source.cables,
        )
    }
    overlap = robot_cfgs.keys() & asset_cfgs.keys()
    missing = (robot_cfgs.keys() | asset_cfgs.keys()) - source_paths
    if overlap or missing:
        raise ValueError(
            f"Invalid USD configuration targets; duplicate={sorted(overlap)}, missing={sorted(missing)}."
        )
    root_pose = (
        None if recipe.pose is None else np.asarray(recipe.pose, dtype=np.float32)
    )
    if root_pose is not None and (
        root_pose.shape != (4, 4) or not np.isfinite(root_pose).all()
    ):
        raise ValueError("USD scene pose must be a finite (4, 4) transform.")

    occupied = set(reserved_uids if manager is None else manager.asset_uids)
    if manager is not None:
        occupied.update(getattr(manager._spawn_scene, "_reserved_visual_names", ()))
        native_scene = getattr(manager._spawn_scene.builder, "scene_desc", None)
        for collection in ("attachments", "deformable_collision_filters"):
            occupied.update(item.name for item in getattr(native_scene, collection, ()))
    for collection in (
        "mesh_objects",
        "articulations",
        "particle_sets",
        "constraints",
        "cameras",
        "lights",
        "records",
        "cables",
        "scene_entities",
    ):
        builder = None if manager is None else manager._spawn_scene.builder
        for item in getattr(builder, collection, ()):
            occupied.add(item.name)
    declarations = []
    mounted_sensors = []
    sensor_uids = set() if manager is None else set(manager._sensors)
    if manager is not None:
        sensor_uids.update(getattr(manager, "_pending_mounted_sensors", {}))
    robot_paths: set[str] = set()
    renamed = {}
    rigid_renames = {}
    for descriptor in descriptors:
        original_name = descriptor.name
        source_path = source_paths_by_id[id(descriptor)]
        configured = asset_cfgs.get(source_path)
        legacy_robot = robot_cfgs.get(source_path)
        is_articulation = isinstance(descriptor, ArticulationDesc)
        is_soft = isinstance(descriptor, TetrahedralBodyDesc)
        is_cloth = isinstance(descriptor, TriangleSurfaceBodyDesc)
        is_deformable = is_soft or is_cloth
        if is_deformable and (physics_backend != "newton" or device_type != "cuda"):
            raise NotImplementedError(
                "USD soft bodies and cloth require the Newton backend on CUDA."
            )
        if is_deformable and solver_type not in (
            None,
            "dexuni",
            "dexunicha",
            "xpbd",
            "semi_implicit",
            "vbd",
        ):
            raise NotImplementedError(
                "The active Newton solver does not support USD soft bodies or cloth."
            )
        if is_deformable and requires_grad:
            raise NotImplementedError(
                "USD deformable facades do not support Newton gradient mode."
            )
        if legacy_robot is not None and not is_articulation:
            raise ValueError(
                f"USD robot target must be an articulation: {source_path}."
            )
        selected_path = getattr(getattr(descriptor, "usd", None), "prim_path", None)
        is_visual = (
            type(descriptor) is MeshObjectDesc
            and descriptor.physics is None
            and not descriptor.collisions
        )
        if isinstance(descriptor, CableDesc):
            if root_pose is not None:
                descriptor.pose = root_pose @ descriptor.pose
            cfg = _usd_cable_cfg(descriptor, configured)
            if descriptor.name in occupied:
                raise ValueError(f"USD asset UID already exists: {descriptor.name!r}.")
            occupied.add(descriptor.name)
            renamed[original_name] = descriptor.name
            facade = (
                None if manager is None else CableObject(cfg, device=manager.device)
            )
            declarations.append(
                (resource_keys[id(descriptor)], "cable_object", descriptor, facade)
            )
            continue
        if configured is not None and not isinstance(
            descriptor,
            (
                MeshObjectDesc,
                ArticulationDesc,
                TetrahedralBodyDesc,
                TriangleSurfaceBodyDesc,
            ),
        ):
            raise ValueError(
                f"USD configuration type does not match source entity {source_path}."
            )
        if isinstance(configured, dict):
            data = deepcopy(configured)
            source_options = data.pop("source", None)
            if source_options is not None:
                if not isinstance(source_options, dict) or set(source_options) != {
                    "pose_mode"
                }:
                    raise ValueError(
                        f"Per-asset source selection is not supported: {source_path}."
                    )
            if "shape" in data or "fpath" in data:
                raise ValueError(
                    f"USD source selection belongs to add_usd(), not asset_cfgs: {source_path}."
                )
            config_type = (
                VolumeDeformableObjectCfg
                if is_soft
                else (
                    SurfaceDeformableObjectCfg
                    if is_cloth
                    else (
                        ArticulationCfg
                        if is_articulation
                        else VisualObjectCfg if is_visual else RigidObjectCfg
                    )
                )
            )
            if is_deformable:
                deformable_fields = {
                    "uid",
                    "init_pos",
                    "init_rot",
                    "init_local_pose",
                    "source_pose_mode",
                    "particle_flags",
                    "particle_radius",
                }
                if is_cloth and "attrs" in data:
                    attrs = data["attrs"]
                    if not isinstance(attrs, Mapping) or attrs.keys() - {"newton_cha"}:
                        raise ValueError(
                            f"USD cloth {source_path!r} supports only attrs.newton_cha."
                        )
                    deformable_fields.add("attrs")
                if data.keys() - deformable_fields:
                    raise ValueError(
                        "USD deformable overrides support identity, placement and particle "
                        "flags/radius, plus attrs.newton_cha for cloth."
                    )
            unknown = data.keys() - {item.name for item in fields(config_type)}
            if unknown:
                raise ValueError(
                    f"Unknown USD override fields at {source_path}: {sorted(unknown)}."
                )
            cfg = config_type.from_dict(data)
            if data.get("init_local_pose") is None:
                cfg.init_local_pose = None
                if {"init_pos", "init_rot"}.intersection(data):
                    cfg.init_local_pose = _pose_from_cfg(cfg)
            if not is_deformable and "body_scale" not in data:
                cfg.body_scale = None
            if (
                not is_articulation
                and not is_deformable
                and not is_visual
                and "body_type" not in data
            ):
                cfg.body_type = None
            pose_mode = (
                "auto" if source_options is None else source_options["pose_mode"]
            )
        elif configured is not None:
            expected_type = (
                VolumeDeformableObjectCfg
                if is_soft
                else (
                    SurfaceDeformableObjectCfg
                    if is_cloth
                    else (
                        ArticulationCfg
                        if is_articulation
                        else VisualObjectCfg if is_visual else RigidObjectCfg
                    )
                )
            )
            if not isinstance(configured, expected_type):
                raise ValueError(
                    f"USD configuration type does not match source entity {source_path}."
                )
            cfg = deepcopy(configured)
            if (is_articulation and cfg.fpath is not None) or (
                not is_articulation and not is_deformable and cfg.shape is not None
            ):
                raise ValueError(
                    f"Per-asset source selection is not supported: {source_path}."
                )
            if cfg.source is not None and (
                isinstance(cfg.source.file_path, str)
                or cfg.source.source_prim_path is not None
                or cfg.source.prim_path is not None
                or cfg.source.root_prim_path is not None
                or cfg.source.variants is not None
                or cfg.source.namespace is not None
            ):
                raise ValueError(
                    f"Per-asset source selection is not supported: {source_path}."
                )
            pose_mode = "auto" if cfg.source is None else cfg.source.pose_mode
        elif legacy_robot is not None:
            cfg = deepcopy(legacy_robot)
            cfg.uid = descriptor.name
            cfg.asset_physics_mode = "preserve"
            cfg.init_local_pose = None
            cfg.root_props.fixed_base = descriptor.fixed_base
            cfg.root_props.self_collision_enabled = descriptor.enable_self_collision
            pose_mode = "preserve"
        elif is_articulation:
            cfg = ArticulationCfg(build_pk_chain=False)
            cfg.init_local_pose = None
            cfg.body_scale = None
            pose_mode = "preserve"
        elif is_deformable:
            cfg = (
                VolumeDeformableObjectCfg() if is_soft else SurfaceDeformableObjectCfg()
            )
            pose_mode = "preserve"
        elif is_visual:
            cfg = VisualObjectCfg()
            cfg.body_scale = tuple(float(value) for value in descriptor.body_scale)
            pose_mode = "preserve"
        elif type(descriptor) is MeshObjectDesc:
            cfg = RigidObjectCfg()
            cfg.init_local_pose = None
            cfg.body_type = None
            cfg.body_scale = None
            pose_mode = "preserve"
        else:
            if descriptor.name in occupied:
                raise ValueError(f"USD asset UID already exists: {descriptor.name!r}.")
            occupied.add(descriptor.name)
            if root_pose is not None and hasattr(descriptor, "pose"):
                descriptor.pose = root_pose @ descriptor.pose
            continue

        uid = cfg.uid or descriptor.name
        if getattr(cfg, "visuals", None) is not None or getattr(
            cfg, "link_visuals", {}
        ):
            raise NotImplementedError(
                "Whole-scene visual overrides are not supported; use a selected "
                "UsdSourceCfg object with visuals or link_visuals."
            )
        # Gym reserves UIDs for entities (e.g. cameras) that may only be
        # declared after the USD import. Renaming here would diverge at runtime.
        if is_visual and uid in occupied and uid not in reserved_uids:
            uid = f"{recipe.name}_{uid}"
        if uid in occupied:
            raise ValueError(f"USD asset UID already exists: {uid!r}.")
        occupied.add(uid)
        cfg.uid = uid
        cfg.source = deepcopy(recipe.source)
        cfg.source.source_prim_path = selected_path
        if cfg.source_pose_mode == "auto":
            cfg.source_pose_mode = pose_mode
        if is_deformable:
            from .usd import _configure_deformable_usd

            _configure_deformable_usd(cfg, descriptor, newton_solver_type=solver_type)
            kind = "soft_object" if is_soft else "cloth_object"
            facade_type = VolumeDeformableObject if is_soft else SurfaceDeformableObject
            materials = {}
        elif is_articulation:
            cfg.fpath = None
            cfg.source.parse_kwargs()
            if configured is None and legacy_robot is None:
                cfg.root_props = ArticulationRootPropertiesCfg()
            descriptor, materials = _configure_articulation_usd(
                cfg,
                source,
                descriptor,
                source_path=file_path,
                newton_solver_type=solver_type,
            )
            configure_articulation_desc(descriptor, cfg, newton_solver_type=solver_type)
            kind = "articulation"
            facade_type = Robot if isinstance(cfg, RobotCfg) else Articulation
            cfg.root_props.fixed_base = bool(descriptor.fixed_base)
            cfg.root_props.self_collision_enabled = descriptor.enable_self_collision
        elif is_visual:
            descriptor.name = uid
            descriptor.pose = _source_pose(cfg, descriptor.pose)
            if cfg.body_scale is not None:
                from .descriptors import _vector3

                descriptor.body_scale = _vector3(
                    cfg.body_scale, field_name="body_scale"
                )
            cfg.body_scale = tuple(float(value) for value in descriptor.body_scale)
            kind = "visual_object"
            facade_type = VisualObject
            materials = {}
        else:
            cfg.shape = None
            cfg.source.parse_kwargs()
            if (
                descriptor.physics is None
                and cfg.resolve_asset_physics_mode() == "preserve"
            ):
                descriptor.name = uid
                descriptor.pose = _source_pose(cfg, descriptor.pose)
                cfg.body_type = "static"
                cfg.body_scale = tuple(float(value) for value in descriptor.body_scale)
                materials = {}
            else:
                descriptor, materials = _configure_rigid_usd(
                    cfg,
                    source,
                    descriptor,
                    newton_solver_type=solver_type,
                )
            kind = "rigid_object"
            facade_type = RigidObject
        if root_pose is not None:
            descriptor.pose = root_pose @ descriptor.pose
        _set_resolved_usd_pose(cfg, descriptor.pose)
        if (
            native_gaussians
            and manager is not None
            and _has_native_gaussian_renders(descriptor)
        ):
            # Preserve singleton placement while allowing qualified native
            # companion replication in multi-Arena imports.
            descriptor.per_env = manager.num_envs > 1
        source.materials.update(materials)
        if isinstance(cfg, RobotCfg) and cfg.enable_sensor:
            if manager is None and cfg.sensors:
                raise ValueError("Static environment imports do not bind USD robots.")
            for sensor_cfg in cfg.sensors:
                from embodichain.lab.sim.sim_manager import SimulationManager
                from embodichain.lab.sim.sensors.attachment import _qualify_robot_mount

                factories = (
                    SimulationManager.SUPPORTED_SENSOR_TYPES
                    if manager is None
                    else manager.SUPPORTED_SENSOR_TYPES
                )
                _, sensor_factory, legacy = _resolve_sensor_factory(
                    sensor_cfg.sensor_type, factories
                )
                if isinstance(sensor_cfg, CameraCfg):
                    if isinstance(sensor_factory, type) and not issubclass(
                        sensor_factory, Camera
                    ):
                        raise ValueError(
                            f"Unsupported mounted camera type {sensor_cfg.sensor_type!r}."
                        )
                    if (
                        isinstance(sensor_factory, type)
                        and issubclass(sensor_factory, StereoCamera)
                        and not isinstance(sensor_cfg, StereoCameraCfg)
                    ):
                        raise TypeError(
                            "StereoCamera requires a StereoCameraCfg configuration."
                        )
                    if manager is not None:
                        manager._require_native_renderer("Mounted cameras")
                elif legacy:
                    raise TypeError(
                        "Nonvisual mounted sensors require a context-backed registration."
                    )
                bound_cfg = _qualify_robot_mount(sensor_cfg, uid, sensor_uids)
                offset = (
                    bound_cfg.extrinsics
                    if isinstance(bound_cfg, CameraCfg)
                    else bound_cfg.mount
                )
                link_name = offset.parent.removeprefix(f"{uid}/")
                if link_name not in {link.name for link in descriptor.links}:
                    raise ValueError(
                        f"Mounted sensor {sensor_cfg.uid!r} refers to unknown link {link_name!r} on robot {uid!r}."
                    )
                mounted_sensors.append(bound_cfg)
        facade = (
            None if manager is None else facade_type(cfg=cfg, device=manager.device)
        )
        if isinstance(cfg, RobotCfg):
            robot_paths.add(resource_keys[id(descriptor)])
        declarations.append((resource_keys[id(descriptor)], kind, descriptor, facade))
        renamed[original_name] = descriptor.name
        if isinstance(descriptor, MeshObjectDesc) and descriptor.physics is not None:
            rigid_renames[original_name] = descriptor.name

    def renamed_endpoint(endpoint: str) -> str:
        owner, separator, suffix = endpoint.partition("/")
        return renamed.get(owner, owner) + separator + suffix

    for relationship in (*source.constraints, *deformable_relationships):
        if relationship.name in occupied:
            raise ValueError(
                f"USD relationship UID {relationship.name!r} is already in use."
            )
        occupied.add(relationship.name)

    for sensor_cfg in mounted_sensors:
        if sensor_cfg.uid in occupied:
            raise ValueError(
                f"Mounted sensor UID {sensor_cfg.uid!r} already exists in the scene."
            )

    if deformable_relationships or source.cables:
        _rebind_deformable_relationships(source, renamed)
    for _, kind, descriptor, facade in declarations:
        if kind == "cable_object" and facade is not None:
            for name in ("start_attachment", "end_attachment"):
                anchor = getattr(descriptor, name)
                if anchor is not None:
                    setattr(
                        facade.cfg,
                        name,
                        CableAttachmentCfg(
                            target=anchor.target,
                            position=anchor.position.copy(),
                            link_name=anchor.link_name,
                        ),
                    )

    for constraint in source.constraints:
        if constraint.body0 is not None:
            constraint.body0 = renamed_endpoint(constraint.body0)
        elif root_pose is not None:
            constraint.origin_pose = root_pose @ constraint.origin_pose
        if constraint.body1 is not None:
            constraint.body1 = renamed_endpoint(constraint.body1)
        elif root_pose is not None:
            constraint.target_pose = root_pose @ constraint.target_pose
    if source.newton is not None:
        if source.newton.body_order is not None:
            source.newton.body_order = [
                rigid_renames.get(name, name) for name in source.newton.body_order
            ]
        for equality in source.newton.equalities:
            if equality.equality_type in (0, 1):
                equality.object1 = rigid_renames.get(equality.object1, equality.object1)
                equality.object2 = rigid_renames.get(equality.object2, equality.object2)
    source.rigid_collision_filter_pairs = [
        (renamed_endpoint(first), renamed_endpoint(second))
        for first, second in source.rigid_collision_filter_pairs
    ]

    resource_uids = {resource_keys[id(item)]: item.name for item in resources}
    resource_source_paths = {
        resource_keys[id(item)]: source_paths_by_id[id(item)] for item in resources
    }
    public_kinds = {
        "soft_object": "volume_deformable",
        "cloth_object": "surface_deformable",
        "cable_object": "cable",
    }
    resource_types = {
        path: "robot" if path in robot_paths else public_kinds.get(kind, kind)
        for path, kind, _, facade in declarations
    }
    for collection, kind in (
        ("cameras", "camera"),
        ("lights", "light"),
        ("records", "record"),
        ("constraints", "constraint"),
        ("attachments", "deformable_attachment"),
        ("deformable_collision_filters", "deformable_collision_filter"),
    ):
        resource_types.update(
            {resource_keys[id(item)]: kind for item in getattr(source, collection, ())}
        )
    constraint_uids = {
        resource_keys[id(item)]: item.name for item in source.constraints
    }
    return _UsdImportPlan(
        source,
        declarations,
        mounted_sensors,
        resource_uids,
        resource_types,
        constraint_uids,
        resource_source_paths,
        native_gaussians=native_gaussians,
        source_visual_elements={
            resource_keys[id(item)]: source_visuals[id(item)]
            for item in source.mesh_objects
        },
    )
