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

import torch
import numpy as np

from copy import deepcopy
from contextlib import contextmanager
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Sequence
from functools import cached_property

from dexsim.scene import Scene
from dexsim.engine import MaterialInst
from dexsim.types import Renderer, RigidBodyShape
from embodichain.lab.sim.cfg import RigidBodyPhysicsCfg, RigidObjectCfg
from embodichain.lab.sim.objects.backends import (
    SceneRigidBodyView,
    collision_shapes_from_entity,
    is_newton_scene,
)
from embodichain.lab.sim.objects.backends.base import RigidBodyViewBase
from embodichain.lab.sim.objects.backends._numeric_observations import (
    _ACTIVE as _NUMERIC_READS,
    shared_pose,
)
from embodichain.lab.sim.objects.backends.rigid_physics import (
    _set_default_spawn_friction,
    apply_legacy_physical_attr,
    can_use_newton_entity_dynamics_fallback,
    get_legacy_damping,
    get_legacy_friction,
    get_legacy_inertia,
    get_legacy_mass,
    get_newton_physical_attr,
    get_newton_physical_attr_or_none,
    mirror_newton_physical_attr,
    newton_lifecycle_state,
    set_legacy_collision_filter,
    set_legacy_damping,
    set_legacy_friction,
    set_legacy_inertia,
    set_legacy_mass,
)
from embodichain.lab.sim.objects.backends.lifecycle import (
    apply_rigid_initial_state,
    destroy_rigid_entities,
)
from embodichain.lab.sim.objects.backends.controls import (
    get_body_scale,
    set_body_scale,
    set_collision_enabled,
    create_physical_visible_node,
    set_physical_visible,
    set_visible,
)
from embodichain.lab.sim.shapes import MeshCfg
from embodichain.lab.sim import (
    VisualMaterial,
    VisualMaterialInst,
    ReuseSegmentState,
    BatchEntity,
)
from embodichain.lab.sim.material import (
    _capture_render_materials,
    _is_same_material_inst,
    _restore_render_materials,
    _set_render_material,
    _wrap_first_render_material,
)
from ._mesh_utils import (
    get_combined_triangles,
    get_combined_vertices,
)
from embodichain.utils.math import matrix_from_quat, quat_from_matrix, matrix_from_euler
from embodichain.utils import logger

if TYPE_CHECKING:
    from dexsim.scene import SpawnedRigidBody

__all__ = ["CollisionShapeDesc", "RigidBodyData", "RigidObject", "RigidObjectCfg"]


@dataclass
class CollisionShapeDesc:
    """Planner-independent description of one owner-local collision shape.

    ``RigidObject`` snapshots copy values from DexSim's runtime collision
    descriptor, including geometry scale. Explicit planning providers may also
    construct input envelopes; their provenance belongs to that provider and
    must not be confused with native cooked geometry. Consumers must not apply
    :attr:`RigidObjectCfg.body_scale` again to either already-scaled description.
    Capsule snapshots use local Z as the longitudinal axis.
    Cylinder descriptors use a circumscribed 128-sided convex proxy for
    planning. Newton cylinder snapshots also retain the analytic radius
    and half-height along local Z.

    Attributes:
        name: Stable shape name within the owning rigid object.
        shape_type: DexSim collision-shape type.
        local_pose: Shape pose relative to the rigid object's frame, as ``(4, 4)``.
        half_extents: Box half-extents, when applicable.
        radius: Sphere, capsule or native Newton cylinder radius.
        half_height: Half-length of a capsule's cylindrical section or a
            native Newton cylinder.
        vertices: Scaled collision-mesh vertices, when applicable.
        triangles: Collision-mesh triangle indices, when applicable.
    """

    name: str
    shape_type: RigidBodyShape
    local_pose: torch.Tensor
    half_extents: torch.Tensor | None = None
    radius: float | None = None
    half_height: float | None = None
    vertices: torch.Tensor | None = None
    triangles: torch.Tensor | None = None


def _apply_entity_visual_uv(cfg: RigidObjectCfg, entity: object) -> None:
    """Apply UV projection only when this row's effective appearance requests it."""
    shape = getattr(cfg, "visual_shape", None) or cfg.shape
    visuals = cfg.visuals
    if visuals is not None:
        shape = visuals[0].representation if len(visuals) == 1 else None
    if not isinstance(shape, MeshCfg) or not shape.compute_uv:
        return
    render_body = entity.get_render_body()
    if render_body is None:
        return
    project_uv = getattr(render_body, "set_projective_uv", None)
    if project_uv is None:
        raise NotImplementedError(
            "compute_uv requires a render body with set_projective_uv()."
        )
    project_uv(np.asarray(shape.project_direction, dtype=np.float32))


def _build_cfg_init_pose(
    cfg: RigidObjectCfg, env_ids: Sequence[int] | torch.Tensor, device: torch.device
) -> torch.Tensor:
    """Build initial root poses from cfg as ``(N, 4, 4)`` matrices."""
    if cfg.env_variants:
        if len(env_ids) == 0:
            return torch.empty((0, 4, 4), dtype=torch.float32, device=device)
        from scipy.spatial.transform import Rotation

        # Config lookup is host-side; transfer batched IDs once rather than
        # synchronizing each CUDA scalar during a vectorized environment reset.
        ids = (
            env_ids.detach().cpu().tolist()
            if isinstance(env_ids, torch.Tensor)
            else env_ids
        )
        configs = [cfg.env_variants.get(int(env_id), cfg) for env_id in ids]
        poses = np.repeat(np.eye(4)[None], len(configs), axis=0)
        positions = np.asarray([cfg.init_pos for cfg in configs])
        rotations = Rotation.from_euler(
            "XYZ", [cfg.init_rot for cfg in configs], degrees=True
        ).as_matrix()
        poses[:, :3, 3] = positions
        poses[:, :3, :3] = rotations
        for index, cfg in enumerate(configs):
            if cfg.init_local_pose is not None:
                poses[index] = np.asarray(cfg.init_local_pose).reshape(4, 4)
        return torch.as_tensor(poses, dtype=torch.float32, device=device)
    num_instances = len(env_ids)
    if cfg.init_local_pose is not None:
        return (
            torch.as_tensor(
                cfg.init_local_pose,
                dtype=torch.float32,
                device=device,
            )
            .reshape(1, 4, 4)
            .repeat(num_instances, 1, 1)
        )
    pos = torch.as_tensor(cfg.init_pos, dtype=torch.float32, device=device)
    rot = (
        torch.as_tensor(cfg.init_rot, dtype=torch.float32, device=device)
        * torch.pi
        / 180.0
    )
    pose = torch.eye(4, dtype=torch.float32, device=device)
    pose[:3, 3] = pos
    pose[:3, :3] = matrix_from_euler(rot.reshape(1, 3), "XYZ")[0]
    return pose.unsqueeze(0).repeat(num_instances, 1, 1)


@dataclass
class RigidBodyData:
    """Scene-batch data manager for dynamic or kinematic rigid bodies.

    All pose/velocity/acceleration data uses EmbodiChain convention:
    ``(x, y, z, qx, qy, qz, qw)``.
    """

    def __init__(
        self,
        entities: Sequence[SpawnedRigidBody],
        scene: Scene,
        device: torch.device,
    ) -> None:
        """Initialize the RigidBodyData.

        Args:
            entities: Rigid-body handles owned by ``scene``.
            scene: Finalized DexSim Scene.
            device: Device to use for the rigid-body data.
        """
        if not isinstance(scene, Scene):
            raise TypeError("RigidBodyData requires a finalized DexSim Scene.")
        self.entities = entities
        self.scene = scene
        self.num_instances = len(entities)
        self.device = device
        self.body_view: RigidBodyViewBase = SceneRigidBodyView.from_entities(
            scene, entities, device
        )

        # Kept for backward compatibility with callers that index gpu_indices directly.
        # Scene-backed views expose logical batch rows until backend IDs become available.
        # Use the ``gpu_indices`` property instead of caching here.

        # Initialize rigid body data.
        self._pose = torch.zeros(
            (self.num_instances, 7), dtype=torch.float32, device=self.device
        )
        self._lin_vel = torch.zeros(
            (self.num_instances, 3), dtype=torch.float32, device=self.device
        )
        self._ang_vel = torch.zeros(
            (self.num_instances, 3), dtype=torch.float32, device=self.device
        )
        self._lin_acc = torch.zeros(
            (self.num_instances, 3), dtype=torch.float32, device=self.device
        )
        self._ang_acc = torch.zeros(
            (self.num_instances, 3), dtype=torch.float32, device=self.device
        )
        # Initialization-time physical-property snapshots. These are captured
        # after backend materialization and remain unchanged by runtime writes.
        self._default_mass: torch.Tensor | None = None
        self._default_inertia: torch.Tensor | None = None
        self._default_com_pose: torch.Tensor | None = None

        # center of mass pose in format (x, y, z, qx, qy, qz, qw)
        self._com_pose = torch.zeros(
            (self.num_instances, 7), dtype=torch.float32, device=self.device
        )
        # Physical property buffers
        self._mass = torch.zeros(
            (self.num_instances, 1), dtype=torch.float32, device=self.device
        )
        self._inertia = torch.zeros(
            (self.num_instances, 3), dtype=torch.float32, device=self.device
        )
        self._friction = torch.zeros(
            (self.num_instances, 1), dtype=torch.float32, device=self.device
        )

    @property
    def default_physical_properties_initialized(self) -> bool:
        """Whether the backend-resolved physical-property defaults are available."""
        return (
            self._default_mass is not None
            and self._default_inertia is not None
            and self._default_com_pose is not None
        )

    @property
    def default_mass(self) -> torch.Tensor:
        """Initialization-time mass with shape ``(N,)``."""
        if self._default_mass is None:
            raise RuntimeError("Default rigid-body mass has not been captured yet.")
        return self._default_mass

    @property
    def default_inertia(self) -> torch.Tensor:
        """Initialization-time inertia diagonal with shape ``(N, 3)``."""
        if self._default_inertia is None:
            raise RuntimeError("Default rigid-body inertia has not been captured yet.")
        return self._default_inertia

    @property
    def default_com_pose(self) -> torch.Tensor:
        """Initialization-time local COM pose as an ``xyz + xyzw`` tensor."""
        if self._default_com_pose is None:
            raise RuntimeError("Default rigid-body COM pose has not been captured yet.")
        return self._default_com_pose

    def capture_default_physical_properties(
        self,
        *,
        mass: torch.Tensor,
        inertia: torch.Tensor,
        com_pose: torch.Tensor,
    ) -> None:
        """Capture backend-resolved physical properties exactly once."""
        expected_shapes = {
            "mass": (self.num_instances,),
            "inertia": (self.num_instances, 3),
            "com_pose": (self.num_instances, 7),
        }
        values = {"mass": mass, "inertia": inertia, "com_pose": com_pose}
        for name, value in values.items():
            if tuple(value.shape) != expected_shapes[name]:
                raise ValueError(
                    f"Expected {name} shape {expected_shapes[name]}, got {tuple(value.shape)}."
                )

        if self.default_physical_properties_initialized:
            raise RuntimeError(
                "Default rigid-body physical properties are already captured."
            )

        self._default_mass = mass.to(self.device, dtype=torch.float32).clone()
        self._default_inertia = inertia.to(self.device, dtype=torch.float32).clone()
        self._default_com_pose = com_pose.to(self.device, dtype=torch.float32).clone()

    @property
    def is_newton_backend(self) -> bool:
        return self.body_view.is_newton_backend

    @property
    def gpu_indices(self) -> torch.Tensor:
        """Body ID tensor (backward-compatible alias for ``body_view.body_ids_tensor``)."""
        return self.body_view.body_ids_tensor

    def body_ids_for(self, env_ids: Sequence[int]) -> torch.Tensor:
        return self.body_view.select_body_ids(env_ids)

    @property
    def pose(self) -> torch.Tensor:
        if self.body_view.can_fetch_pose:
            self.body_view.fetch_pose(self._pose)
            return self._pose

        logger.log_error(f"RigidBodyData pose requested but body view is not ready.")

    @property
    def lin_vel(self) -> torch.Tensor:
        if self.body_view.is_ready:
            self.body_view.fetch_linear_velocity(self._lin_vel)
            return self._lin_vel

        logger.log_error("RigidBodyData lin_vel requested but body view is not ready.")

    @property
    def ang_vel(self) -> torch.Tensor:
        if self.body_view.is_ready:
            self.body_view.fetch_angular_velocity(self._ang_vel)
            return self._ang_vel

        logger.log_error("RigidBodyData ang_vel requested but body view is not ready.")

    @property
    def vel(self) -> torch.Tensor:
        """Get the linear and angular velocities of the rigid bodies.

        Returns:
            torch.Tensor: The linear and angular velocities concatenated, with shape (N, 6).
        """
        return torch.cat((self.lin_vel, self.ang_vel), dim=-1)

    @property
    def lin_acc(self) -> torch.Tensor:
        if self.body_view.is_ready:
            self.body_view.fetch_linear_acceleration(self._lin_acc)
            return self._lin_acc

        logger.log_error("RigidBodyData lin_acc requested but body view is not ready.")

    @property
    def ang_acc(self) -> torch.Tensor:
        if self.body_view.is_ready:
            self.body_view.fetch_angular_acceleration(self._ang_acc)
            return self._ang_acc

        logger.log_error("RigidBodyData ang_acc requested but body view is not ready.")

    @property
    def acc(self) -> torch.Tensor:
        """Get the linear and angular accelerations of the rigid bodies.

        Returns:
            torch.Tensor: The linear and angular accelerations concatenated, with shape (N, 6).
        """
        return torch.cat((self.lin_acc, self.ang_acc), dim=-1)

    @property
    def mass(self) -> torch.Tensor:
        """Get current masses with shape ``(N,)``."""
        if not self.body_view.is_ready:
            logger.log_error("RigidBodyData mass requested but body view is not ready.")
        self.body_view.fetch_mass(self._mass)
        return self._mass.squeeze(-1)

    @property
    def inertia(self) -> torch.Tensor:
        """Get current inertia diagonals with shape ``(N, 3)``."""
        if not self.body_view.is_ready:
            logger.log_error(
                "RigidBodyData inertia requested but body view is not ready."
            )
        self.body_view.fetch_inertia_diagonal(self._inertia)
        return self._inertia

    @property
    def com_pose(self) -> torch.Tensor:
        """Get the center of mass pose of the rigid bodies.

        Returns:
            torch.Tensor: The center-of-mass pose with shape ``(N, 7)`` in
            ``(x, y, z, qx, qy, qz, qw)`` order.
        """
        self.body_view.fetch_com_local_pose(self._com_pose)
        return self._com_pose


class RigidObject(BatchEntity):
    """RigidObject represents a batch of rigid body in the simulation.

    There are three types of rigid body:
        - Static: Actors that do not move and are used as the environment.
        - Dynamic: Actors that can move and are affected by physics.
        - Kinematic: Actors that can move but are not affected by physics.

    Args:
        cfg: Configuration for the rigid object.
        device: Device to use (CPU or CUDA).

    """

    def __init__(
        self,
        cfg: RigidObjectCfg,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        """Create an unregistered rigid-object facade.

        ``SpawnScene`` supplies the replicated instance count when it registers
        the facade and supplies the finalized ``Scene`` only when binding it.
        This keeps construction independent of a process-global manager.
        """
        self.cfg = deepcopy(cfg)
        self.uid = self.cfg.uid
        self.device = device
        self.body_type = self.cfg.body_type
        self._entities: list[SpawnedRigidBody] = []
        self._declared_num_instances: int | None = None
        self._spawn_result: Scene | None = None
        self._ps = None
        self._world = None
        self._data: RigidBodyData | None = None
        self._all_indices: list[int] = []
        self._visual_material: List[VisualMaterialInst] = []
        self.is_shared_visual_material = False
        self._has_collision_visible_node = False

    def _initialize_spawn_declaration(self, num_instances: int) -> None:
        """Initialize instance-dependent declaration state from ``SpawnScene``."""
        if num_instances <= 0:
            raise ValueError("A declared RigidObject requires num_instances > 0.")
        if self._declared_num_instances is not None:
            if self._declared_num_instances != num_instances:
                raise RuntimeError(
                    f"RigidObject {self.uid!r} is already declared for "
                    f"{self._declared_num_instances} instances."
                )
            return

        self._declared_num_instances = num_instances
        self._all_indices = list(range(num_instances))
        self._visual_material = [None] * num_instances

    def _require_declared_num_instances(self) -> int:
        """Return the Spawn-provided instance count or raise a lifecycle error."""
        if self._declared_num_instances is None:
            raise RuntimeError(
                f"RigidObject {self.uid!r} must be registered through SpawnScene "
                "before it can be used."
            )
        return self._declared_num_instances

    @property
    def is_spawn_bound(self) -> bool:
        """Whether this facade is bound to one finalized Scene."""
        return self._spawn_result is not None

    @property
    def is_declared(self) -> bool:
        """Whether this facade is waiting for its Scene binding."""
        return self._world is None

    @property
    def num_instances(self) -> int:
        if self._entities:
            return len(self._entities)
        return self._require_declared_num_instances()

    def attach_spawn_handles(
        self,
        entities: Sequence[SpawnedRigidBody],
    ) -> None:
        """Store materialized handles without initializing runtime Batch data.

        Default may call this before Spawn finalization so native metadata is
        available early. ``bind_spawn()`` remains responsible for creating
        result-dependent Batch/Data state after finalization.
        """
        handles = list(entities)
        expected = self._require_declared_num_instances()
        if len(handles) != expected:
            raise ValueError(
                f"RigidObject {self.uid!r} expected "
                f"{expected} Spawn handles, got {len(handles)}."
            )
        self._entities = handles

    def _initialize_spawn_bound(self, result: Scene) -> None:
        """Create result-dependent runtime state on this declared facade."""
        if not isinstance(result, Scene):
            raise TypeError(
                "RigidObject binding requires a finalized DexSim Scene; use "
                "SimulationManager.prepare()."
            )

        entities = list(self._entities)
        expected = self._require_declared_num_instances()
        if len(entities) != expected:
            raise ValueError(
                f"RigidObject {self.uid!r} expected {expected} Spawn handles, "
                f"got {len(entities)}."
            )

        cfg = deepcopy(self.cfg)
        self.__dict__.pop("user_ids", None)
        self.__dict__.pop("_static_friction_batch", None)
        self._spawn_result = result
        self.body_type = cfg.body_type
        self._world = result.world
        self._ps = None
        self._all_indices = torch.arange(len(entities), dtype=torch.int32).tolist()

        # Dynamic and kinematic bodies expose finalized Scene batch data.
        self._data = None
        if not self.is_static:
            self._data = RigidBodyData(
                entities=entities,
                scene=result,
                device=self.device,
            )

        # For rendering purposes, each instance can have its own material.
        self._visual_material = [None] * len(entities)
        self.is_shared_visual_material = False

        super().__init__(cfg, entities, self.device)
        if self._world.get_renderer_type() != Renderer.NORENDER:
            self._apply_spawn_visual_uv()
        self._initialize_existing_visual_material()
        self._apply_initial_state()
        if self._data is not None:
            self._capture_default_physical_properties()
        self._has_collision_visible_node = False

    def _apply_spawn_visual_uv(self) -> None:
        """Apply projection using each row's complete replacement configuration."""
        variants = self.cfg.env_variants or {}
        for env_id, entity in enumerate(self._entities):
            _apply_entity_visual_uv(variants.get(env_id, self.cfg), entity)

    def bind_spawn(
        self,
        result: Scene,
    ) -> None:
        """Atomically bind a declared facade to stable Spawn handles."""
        if self.is_spawn_bound:
            raise RuntimeError(f"RigidObject {self.uid!r} is already Spawn-bound.")
        if not self.is_declared:
            raise RuntimeError(
                f"RigidObject {self.uid!r} was not created as a Spawn declaration."
            )

        declared_state = self.__dict__.copy()
        try:
            self._initialize_spawn_bound(result)
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(declared_state)
            raise

    def __str__(self) -> str:
        if self.is_declared:
            parent_str = (
                f"{self.__class__}: declared {self.num_instances} Spawn objects "
                f"| uid: {self.uid} | device: {self.device}"
            )
        else:
            parent_str = super().__str__()
        max_hull = (
            self.cfg.shape.collision.max_hulls
            if isinstance(self.cfg.shape, MeshCfg)
            and self.cfg.shape.collision is not None
            and self.cfg.shape.collision.max_hulls is not None
            else 1
        )
        return (
            parent_str
            + f" | body type: {self.body_type} | collision max_hulls: {max_hull}"
        )

    @cached_property
    def user_ids(self) -> torch.Tensor:
        """Get the user ids of the rigid object.

        Returns:
            torch.Tensor: The user ids of the rigid object with shape (N,).
        """
        return torch.as_tensor(
            np.array([entity.get_user_id() for entity in self._entities]),
            dtype=torch.int32,
            device=self.device,
        )

    @property
    def body_data(self) -> RigidBodyData | None:
        """Get the rigid body data manager for this rigid object.

        Returns:
            RigidBodyData: The rigid body data manager.
        """
        if self.is_static:
            logger.log_warning("Static rigid object has no body data.")
            return None

        return self._data

    @property
    def default_mass(self) -> torch.Tensor:
        """Initialization-time mass retained for backward compatibility."""
        if self._data is None:
            raise RuntimeError(
                "Static rigid objects do not have a default mass buffer."
            )
        return self._data.default_mass

    def _capture_default_physical_properties(self) -> None:
        """Capture materialized mass properties as immutable reset defaults."""
        if self._data is None or self._data.default_physical_properties_initialized:
            return
        if not self._data.body_view.is_ready:
            logger.log_error(
                "Cannot capture default rigid-body physical properties before "
                "the backend view is ready."
            )
        self._data.capture_default_physical_properties(
            mass=self.get_mass(),
            inertia=self.get_inertia(),
            com_pose=self._data.com_pose,
        )

    def _restore_default_physical_properties(self, env_ids: Sequence[int]) -> None:
        """Restore initialization-time mass properties for selected rows."""
        if (
            self._data is None
            or not self._data.default_physical_properties_initialized
            or self.is_non_dynamic
            or len(env_ids) == 0
        ):
            return

        index = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        view = self._data.body_view
        if isinstance(view, SceneRigidBodyView) and view.is_newton_backend:
            view._restore_newton_properties(
                self._data.body_ids_for(index),
                self._data.default_mass,
                self._data.default_inertia,
                self._data.default_com_pose,
            )
            return
        self.set_mass(self._data.default_mass[index], env_ids=env_ids)
        self.set_inertia(self._data.default_inertia[index], env_ids=env_ids)
        self.set_com_pose(self._data.default_com_pose[index], env_ids=env_ids)

    def _get_newton_attr(self, env_idx: int):
        """Return DexSim Newton metadata physical attributes for an entity."""
        return get_newton_physical_attr(
            self._ps,
            self._entities[env_idx],
            env_idx,
            self.uid,
        )

    def _get_newton_attr_or_none(self, env_idx: int):
        """Return the Newton meta PhysicalAttr, or None when not present.

        Unlike :meth:`_get_newton_attr` this does not raise: objects created
        from grouped Spawn descriptors may not carry a legacy ``attr`` mirror.
        Used by not-ready setter paths to tolerate that representation.
        """
        return get_newton_physical_attr_or_none(
            self._ps,
            self._entities[env_idx],
        )

    def _set_newton_attr_meta(self, env_idx: int, physical_attr) -> None:
        """Mirror a :class:`dexsim.types.PhysicalAttr` onto the stored Newton meta.

        Newton only models a subset of physical attributes at runtime (mass,
        friction, restitution, contact_offset, COM, inertia); the remaining
        fields (damping, ccd, sleep thresholds, solver iters, ...) are carried
        as metadata for rebuild and for getter consistency. This helper keeps
        that mirror in sync so :meth:`get_damping` / :meth:`get_mass` and the
        next scene rebuild see the user's intent.
        """
        mirror_newton_physical_attr(
            self._ps,
            self._entities[env_idx],
            env_idx,
            self.uid,
            physical_attr,
        )

    def _warn_newton_unsupported(self, api_name: str) -> None:
        logger.log_warning(
            f"Newton backend does not support RigidObject.{api_name} runtime updates. "
            "Skipping this call."
        )

    def _newton_lifecycle_state(self) -> str:
        return newton_lifecycle_state(self._ps)

    def _can_use_newton_entity_dynamics_fallback(self) -> bool:
        """Return whether per-entity Newton patches are safe before GPU view is ready.

        DexSim Newton only supports MeshObject force/torque helpers in ``BUILDER``
        state. Calling them while the model is ``STALE`` can index stale body ids.
        """
        return can_use_newton_entity_dynamics_fallback(self._ps)

    @property
    def body_state(self) -> torch.Tensor:
        """Get the body state of the rigid object.

        The body state of a rigid object is represented as a tensor with the following format:
        [x, y, z, qx, qy, qz, qw, lin_x, lin_y, lin_z, ang_x, ang_y, ang_z]

        If the rigid object is static, linear and angular velocities will be zero.

        Returns:
            torch.Tensor: The body state of the rigid object with shape (N, 13), where N is the number of instances.
        """
        if self.is_static:
            # For static bodies, we return the state with zero velocities.
            zero_velocity = torch.zeros((self.num_instances, 6), device=self.device)
            return torch.cat((self.pose, zero_velocity), dim=-1)

        return torch.cat(
            (self.body_data.pose, self.body_data.lin_vel, self.body_data.ang_vel),
            dim=-1,
        )

    @property
    def is_static(self) -> bool:
        """Check if the rigid object is static.

        Returns:
            bool: True if the rigid object is static, False otherwise.
        """
        return self.body_type == "static"

    @property
    def is_non_dynamic(self) -> bool:
        """Check if the rigid object is non-dynamic (static or kinematic).

        Returns:
            bool: True if the rigid object is non-dynamic, False otherwise.
        """
        return self.body_type in ("static", "kinematic")

    def set_collision_filter(
        self, filter_data: torch.Tensor, env_ids: Sequence[int] | None = None
    ) -> None:
        """set collision filter data for the rigid object.

        Args:
            filter_data (torch.Tensor): [N, 4] of int.
                First element of each object is arena id.
                If 2nd element is 0, the object will collision with all other objects in world.
                3rd and 4th elements are not used currently.

            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used. Defaults to None.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids

        if len(local_env_ids) != len(filter_data):
            logger.log_error(
                f"Length of env_ids {len(local_env_ids)} does not match pose length {len(filter_data)}."
            )

        if self.is_spawn_bound:
            if self._data is None:
                raise NotImplementedError(
                    "Runtime collision-filter updates are unavailable for static "
                    "Spawn rigid objects."
                )
            body_ids = self._data.body_ids_for(local_env_ids)
            self._data.body_view.apply_collision_filter(filter_data, body_ids)
            return

        if is_newton_scene(self._ps):
            if self._data is None:
                raise NotImplementedError(
                    "Runtime collision-filter updates are unavailable for static "
                    "Newton rigid objects."
                )
            body_ids = self._data.body_ids_for(local_env_ids)
            self._data.body_view.apply_collision_filter(filter_data, body_ids)
            return

        filter_data_np = filter_data.cpu().numpy().astype(np.uint32)
        for i, env_idx in enumerate(local_env_ids):
            set_legacy_collision_filter(self._entities[env_idx], filter_data_np[i])

    def set_local_pose(
        self, pose: torch.Tensor, env_ids: Sequence[int] | None = None
    ) -> None:
        """Set local pose of the rigid object.

        Pose writes do not advance physics or move other scene objects.

        Args:
            pose (torch.Tensor): The local pose of the rigid object with shape (N, 7) or (N, 4, 4).
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids

        if len(local_env_ids) != len(pose):
            logger.log_error(
                f"Length of env_ids {len(local_env_ids)} does not match pose length {len(pose)}."
            )

        # Normalize pose to (N, 7) format in (x, y, z, qx, qy, qz, qw).
        if pose.dim() == 2 and pose.shape[1] == 7:
            target_pose = pose.to(device=self.device, dtype=torch.float32)
        elif pose.dim() == 3 and pose.shape[1:] == (4, 4):
            xyz = pose[:, :3, 3]
            quat = quat_from_matrix(pose[:, :3, :3])
            target_pose = torch.cat((xyz, quat), dim=-1).to(
                device=self.device, dtype=torch.float32
            )
        else:
            logger.log_error(
                f"Invalid pose shape {pose.shape}. Expected (N, 7) or (N, 4, 4)."
            )
            return

        # Use backend view when pose writes are supported (Newton BUILDER/READY).
        if (
            self._data is not None
            and self._data.body_view.can_apply_pose
            and not self.is_static
        ):
            body_ids = self._data.body_ids_for(local_env_ids)
            self._data.body_view.apply_pose(target_pose, body_ids)
            return

        # Static bodies and non-ready backends (notably Newton before finalize)
        # still accept direct entity pose updates.
        target_pose = target_pose.cpu()
        pose_matrix = torch.eye(4).unsqueeze(0).repeat(len(local_env_ids), 1, 1)
        pose_matrix[:, :3, 3] = target_pose[:, :3]
        pose_matrix[:, :3, :3] = matrix_from_quat(target_pose[:, 3:7])
        for i, env_idx in enumerate(local_env_ids):
            self._entities[env_idx].set_local_pose(pose_matrix[i])

    def get_local_pose(self, to_matrix: bool = False) -> torch.Tensor:
        """Get local pose of the rigid object.

        Args:
            to_matrix (bool, optional): If True, return the pose as a 4x4 matrix. If False, return as (x, y, z, qx, qy, qz, qw). Defaults to False.

        Returns:
            torch.Tensor: The local pose of the rigid object with shape (N, 7) or (N, 4, 4) depending on `to_matrix`.
        """

        def get_local_pose_cpu(
            entities: Sequence[SpawnedRigidBody], to_matrix: bool
        ) -> torch.Tensor:
            """Helper function to get local pose on CPU."""
            if to_matrix:
                pose = torch.as_tensor(
                    np.array([entity.get_local_pose() for entity in entities]),
                    dtype=torch.float32,
                )
            else:
                xyzs = torch.as_tensor(
                    np.array([entity.get_location() for entity in entities]),
                    dtype=torch.float32,
                )
                quats = torch.as_tensor(
                    np.array([entity.get_rotation_quat() for entity in entities]),
                    dtype=torch.float32,
                )
                pose = torch.cat((xyzs, quats), dim=-1)

            return pose

        if self.is_static:
            return get_local_pose_cpu(self._entities, to_matrix).to(self.device)

        if (
            type(self) is RigidObject
            and type(to_matrix) is bool
            and self._data is not None
            and _NUMERIC_READS.get() is not None
        ):
            return shared_pose(
                self._data.body_view.batch,
                to_matrix,
                lambda: RigidObject._read_dynamic_local_pose(self, to_matrix),
            )
        return RigidObject._read_dynamic_local_pose(self, to_matrix)

    def _read_dynamic_local_pose(self, to_matrix: bool) -> torch.Tensor:
        """Convert the current native pose without sharing caller-owned storage."""
        pose = self.body_data.pose.clone()
        if to_matrix:
            xyz = pose[:, :3]
            mat = matrix_from_quat(pose[:, 3:7])
            pose = (
                torch.eye(4, dtype=torch.float32, device=self.device)
                .unsqueeze(0)
                .repeat(pose.shape[0], 1, 1)
            )
            pose[:, :3, 3] = xyz
            pose[:, :3, :3] = mat
        return pose

    def add_force_torque(
        self,
        force: torch.Tensor | None = None,
        torque: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
        env_ids: Sequence[int] | None = None,
    ) -> None:
        """Add force and/or torque to the rigid object.

        TODO: Currently, apply force at position `pos` is not supported.

        Note: there are a few different ways to apply force and torque:
            - If `pos` is specified, the force is applied at that position.
            - if not `pos` is specified, the force and torque are applied at the center of mass of the rigid body.

        Args:
            force (torch.Tensor | None = None): The force to add with shape (N, 3). Defaults to None.
            torque (torch.Tensor | None, optional): The torque to add with shape (N, 3). Defaults to None.
            pos (torch.Tensor | None, optional): The position to apply the force at with shape (N, 3). Defaults to None.
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.
        """
        if force is None and torque is None:
            logger.log_warning(
                "Both force and torque are None. No force or torque will be applied."
            )
            return

        if self.is_non_dynamic:
            logger.log_warning(
                "Cannot apply force or torque to non-dynamic rigid body."
            )
            return

        local_env_ids = self._all_indices if env_ids is None else env_ids

        if force is not None and len(local_env_ids) != len(force):
            logger.log_error(
                f"Length of env_ids {len(local_env_ids)} does not match force length {len(force)}."
            )

        if torque is not None and len(local_env_ids) != len(torque):
            logger.log_error(
                f"Length of env_ids {len(local_env_ids)} does not match torque length {len(torque)}."
            )

        if pos is not None:
            logger.log_warning(
                "RigidObject.add_force_torque(pos=...) is not supported yet; "
                "applying wrench at center of mass."
            )

        if self._data is not None and self._data.body_view.is_ready:
            body_ids = self._data.body_ids_for(local_env_ids)
            if force is not None:
                self._data.body_view.apply_force(force, body_ids)
            if torque is not None:
                self._data.body_view.apply_torque(torque, body_ids)
        elif (
            self._data is not None
            and self._data.is_newton_backend
            and self._can_use_newton_entity_dynamics_fallback()
        ):
            force_np = force.detach().cpu().numpy() if force is not None else None
            torque_np = torque.detach().cpu().numpy() if torque is not None else None
            for i, env_idx in enumerate(local_env_ids):
                entity = self._entities[env_idx]
                if force_np is not None:
                    entity.add_force(force_np[i])
                if torque_np is not None:
                    entity.add_torque(torque_np[i])
        elif self._data is not None and self._data.is_newton_backend:
            logger.log_warning(
                "Cannot apply force or torque while Newton model is stale or "
                "unprepared; call SimulationManager.prepare() first."
            )
        else:
            logger.log_error("Cannot apply force or torque before body view is ready.")

    def set_velocity(
        self,
        lin_vel: torch.Tensor | None = None,
        ang_vel: torch.Tensor | None = None,
        env_ids: Sequence[int] | None = None,
    ) -> None:
        """Set linear and/or angular velocity for the rigid object.

        Args:
            lin_vel (torch.Tensor | None, optional): The linear velocity to set with shape (N, 3). Defaults to None.
            ang_vel (torch.Tensor | None, optional): The angular velocity to set with shape (N, 3). Defaults to None.
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.
        """
        if lin_vel is None and ang_vel is None:
            logger.log_warning(
                "Both lin_vel and ang_vel are None. No velocity will be set."
            )
            return

        if self.is_non_dynamic:
            logger.log_warning("Cannot set velocity for non-dynamic rigid body.")
            return

        local_env_ids = self._all_indices if env_ids is None else env_ids

        if lin_vel is not None and len(local_env_ids) != len(lin_vel):
            logger.log_error(
                f"Length of env_ids {len(local_env_ids)} does not match lin_vel length {len(lin_vel)}."
            )

        if ang_vel is not None and len(local_env_ids) != len(ang_vel):
            logger.log_error(
                f"Length of env_ids {len(local_env_ids)} does not match ang_vel length {len(ang_vel)}."
            )

        if self._data is not None and self._data.body_view.is_ready:
            body_ids = self._data.body_ids_for(local_env_ids)
            if lin_vel is not None:
                self._data.body_view.apply_linear_velocity(lin_vel, body_ids)
            if ang_vel is not None:
                self._data.body_view.apply_angular_velocity(ang_vel, body_ids)
        elif (
            self._data is not None
            and self._data.is_newton_backend
            and self._can_use_newton_entity_dynamics_fallback()
        ):
            lin_vel_np = lin_vel.detach().cpu().numpy() if lin_vel is not None else None
            ang_vel_np = ang_vel.detach().cpu().numpy() if ang_vel is not None else None
            for i, env_idx in enumerate(local_env_ids):
                entity = self._entities[env_idx]
                if lin_vel_np is not None:
                    entity.set_linear_velocity(lin_vel_np[i])
                if ang_vel_np is not None:
                    entity.set_angular_velocity(ang_vel_np[i])
        elif self._data is not None and self._data.is_newton_backend:
            logger.log_warning(
                "Cannot set velocity while Newton model is stale or unprepared; "
                "call SimulationManager.prepare() first."
            )
        else:
            logger.log_error("Cannot set velocity before body view is ready.")

    def set_attrs(
        self,
        attrs: RigidBodyPhysicsCfg | list[RigidBodyPhysicsCfg],
        env_ids: Sequence[int] | None = None,
    ) -> None:
        """Set physical attributes for the rigid object.

        Args:
            attrs: Grouped physical attributes, shared or one per environment.
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids

        if isinstance(attrs, list) and len(local_env_ids) != len(attrs):
            logger.log_error(
                f"Length of env_ids {len(local_env_ids)} does not match attrs length {len(attrs)}."
            )

        # Resolve per-env physical attrs into a flat list aligned with local_env_ids.
        if isinstance(attrs, RigidBodyPhysicsCfg):
            physical_attrs = [attrs.to_dexsim_physical_attr() for _ in local_env_ids]
        else:
            physical_attrs = [a.to_dexsim_physical_attr() for a in attrs]

        if self.is_spawn_bound:
            if self._data is None:
                raise NotImplementedError(
                    "Runtime physical attributes are unavailable for static "
                    "Spawn rigid objects."
                )
            body_ids = self._data.body_ids_for(local_env_ids)
            view = self._data.body_view

            def _stack(field: str) -> torch.Tensor:
                return torch.as_tensor(
                    [getattr(attr, field) for attr in physical_attrs],
                    dtype=torch.float32,
                    device=self.device,
                ).unsqueeze(-1)

            if any(
                attr.static_friction != attr.dynamic_friction for attr in physical_attrs
            ):
                logger.log_warning(
                    "DexSim Spawn exposes one backend-neutral friction value; "
                    "set_attrs() uses dynamic_friction for both coefficients."
                )
            view.apply_mass(_stack("mass"), body_ids)
            view.apply_friction(_stack("dynamic_friction"), body_ids)
            view.apply_restitution(_stack("restitution"), body_ids)
            view.apply_contact_offset(_stack("contact_offset"), body_ids)
            view.apply_damping(
                torch.cat(
                    (_stack("linear_damping"), _stack("angular_damping")),
                    dim=1,
                ),
                body_ids,
            )
            return

        if is_newton_scene(self._ps):
            self._set_newton_attrs(physical_attrs, local_env_ids)
            return

        # TODO: maybe need to improve the physical attributes setter efficiency.
        for i, env_idx in enumerate(local_env_ids):
            apply_legacy_physical_attr(self._entities[env_idx], physical_attrs[i])

    def _set_newton_attrs(
        self,
        physical_attrs: list,
        local_env_ids,
    ) -> None:
        """Apply physical attributes on the Newton backend.

        Newton models only a subset of physical attributes at runtime
        (mass, friction, restitution, contact_offset); the rest (damping, ccd,
        sleep thresholds, solver iters, rest_offset, static_friction) are
        metadata carried for rebuild and getter consistency. When the Newton
        model is finalized (READY/STALE) the supported subset is pushed live
        via the batch scene API; beforehand (BUILDER) the attributes are only
        mirrored onto the meta so the next finalize consumes them.
        """
        for i, env_idx in enumerate(local_env_ids):
            self._set_newton_attr_meta(env_idx, physical_attrs[i])

        if self._data is None or not self._data.body_view.is_ready:
            logger.log_debug(
                "Newton model is not prepared; physical attributes are mirrored "
                "to metadata and applied at the next prepare()."
            )
            return

        body_ids = self._data.body_ids_for(local_env_ids)
        view = self._data.body_view
        device = self.device

        def _stack(field: str) -> torch.Tensor:
            return torch.as_tensor(
                [getattr(a, field) for a in physical_attrs],
                dtype=torch.float32,
                device=device,
            ).unsqueeze(-1)

        # Newton-supported runtime subset.
        view.apply_mass(_stack("mass"), body_ids)
        view.apply_friction(_stack("dynamic_friction"), body_ids)
        view.apply_restitution(_stack("restitution"), body_ids)
        view.apply_contact_offset(_stack("contact_offset"), body_ids)

    def set_mass(
        self, mass: torch.Tensor, env_ids: Sequence[int] | None = None
    ) -> None:
        """Set mass for the rigid object.

        Args:
            mass (torch.Tensor): The mass to set with shape (N,).
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids

        if len(local_env_ids) != len(mass):
            logger.log_error(
                f"Length of env_ids {len(local_env_ids)} does not match mass length {len(mass)}."
            )

        if self._data is not None and self._data.body_view.is_ready:
            body_ids = self._data.body_ids_for(local_env_ids)
            self._data.body_view.apply_mass(
                mass.to(dtype=torch.float32, device=self.device).unsqueeze(-1),
                body_ids,
            )
            return

        mass_np = mass.cpu().numpy()
        for i, env_idx in enumerate(local_env_ids):
            if is_newton_scene(self._ps):
                # Not finalized: mirror to meta (consumed at next finalize). The
                # Default-backend set_mass is not patched for Newton entities.
                attr = self._get_newton_attr_or_none(env_idx)
                if attr is not None:
                    attr.mass = float(mass_np[i])
            else:
                set_legacy_mass(self._entities[env_idx], mass_np[i])

    def get_mass(self, env_ids: Sequence[int] | None = None) -> torch.Tensor:
        """Get mass for the rigid object.

        Args:
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.

        Returns:
            torch.Tensor: The mass of the rigid object with shape (N,).
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids

        if self.is_spawn_bound and self.is_static:
            # Static actors have no finite runtime mass (and Newton therefore
            # gives them no body id), but the legacy API exposed their authored
            # configuration. Preserve that readable metadata contract without
            # manufacturing a dynamic-body batch solely for property queries.
            configured_mass = self.cfg.attrs.to_dexsim_physical_attr().mass
            value = 0.0 if configured_mass is None else float(configured_mass)
            return torch.full(
                (len(local_env_ids),),
                value,
                dtype=torch.float32,
                device=self.device,
            )

        if self._data is not None and self._data.body_view.is_ready:
            if env_ids is None:
                return self._data.mass
            body_ids = self._data.body_ids_for(local_env_ids)
            buf = torch.empty(
                (len(local_env_ids), 1),
                dtype=torch.float32,
                device=self.device,
            )
            self._data.body_view.fetch_mass(buf, body_ids)
            return buf.squeeze(-1)

        masses = []
        for _, env_idx in enumerate(local_env_ids):
            if is_newton_scene(self._ps):
                mass = self._get_newton_attr(env_idx).mass
            else:
                mass = get_legacy_mass(self._entities[env_idx])
            masses.append(mass)

        return torch.as_tensor(masses, dtype=torch.float32, device=self.device)

    def _static_friction_view(self) -> SceneRigidBodyView:
        """Create a shape-property view for Spawn bodies without dynamic state."""
        if not hasattr(self, "_static_friction_batch"):
            self._static_friction_batch = SceneRigidBodyView.from_entities(
                self._spawn_result, self._entities, self.device
            )
        return self._static_friction_batch

    def set_friction(
        self, friction: torch.Tensor, env_ids: Sequence[int] | None = None
    ) -> None:
        """Set friction for the rigid object.

        Args:
            friction (torch.Tensor): The friction to set with shape (N,).
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids

        if len(local_env_ids) != len(friction):
            logger.log_error(
                f"Length of env_ids {len(local_env_ids)} does not match friction length {len(friction)}."
            )

        if self.is_spawn_bound and self._data is None:
            if self._spawn_result.backend != "newton":
                for env_id, value in zip(local_env_ids, friction.tolist()):
                    _set_default_spawn_friction(self._entities[env_id], float(value))
                return
            ids = torch.as_tensor(local_env_ids, dtype=torch.int32, device=self.device)
            self._static_friction_view().apply_friction(
                friction.to(dtype=torch.float32, device=self.device).unsqueeze(-1), ids
            )
            return

        if self._data is not None and self._data.body_view.is_ready:
            body_ids = self._data.body_ids_for(local_env_ids)
            self._data.body_view.apply_friction(
                friction.to(dtype=torch.float32, device=self.device).unsqueeze(-1),
                body_ids,
            )
            return

        friction_np = friction.cpu().numpy()
        for i, env_idx in enumerate(local_env_ids):
            if is_newton_scene(self._ps):
                # Not finalized: mirror to meta (Newton has a single mu; consumed
                # at next finalize). The Default-backend friction setters are not
                # patched for Newton entities.
                attr = self._get_newton_attr_or_none(env_idx)
                if attr is not None:
                    attr.dynamic_friction = float(friction_np[i])
            else:
                set_legacy_friction(self._entities[env_idx], friction_np[i])

    def get_friction(self, env_ids: Sequence[int] | None = None) -> torch.Tensor:
        """Get friction for the rigid object.

        Args:
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.

        Returns:
            torch.Tensor: The friction of the rigid object with shape (N,).
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids

        if self.is_spawn_bound and self._data is None:
            if self._spawn_result.backend != "newton":
                return torch.tensor(
                    [
                        self._entities[env_id].get_physical_attr().dynamic_friction
                        for env_id in local_env_ids
                    ],
                    dtype=torch.float32,
                    device=self.device,
                )
            ids = torch.as_tensor(local_env_ids, dtype=torch.int32, device=self.device)
            result = torch.empty((len(local_env_ids), 1), device=self.device)
            self._static_friction_view().fetch_friction(result, ids)
            return result.squeeze(-1)

        if self._data is not None and self._data.body_view.is_ready:
            body_ids = self._data.body_ids_for(local_env_ids)
            buf = self._data._friction[: len(local_env_ids)]
            self._data.body_view.fetch_friction(buf, body_ids)
            return buf.squeeze(-1)

        frictions = []
        for _, env_idx in enumerate(local_env_ids):
            if is_newton_scene(self._ps):
                friction = self._get_newton_attr(env_idx).dynamic_friction
            else:
                friction = get_legacy_friction(self._entities[env_idx])
            frictions.append(friction)

        return torch.as_tensor(frictions, dtype=torch.float32, device=self.device)

    def set_damping(
        self, damping: torch.Tensor, env_ids: Sequence[int] | None = None
    ) -> None:
        """Set linear and angular damping for the rigid object.

        Args:
            damping (torch.Tensor): The damping to set with shape (N, 2), where the first column is linear damping and the second column is angular damping.
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.

        .. attention::
            The Newton backend does not simulate per-body linear/angular damping
            (its damping is a global solver knob). On Newton this call mirrors
            the values onto the attribute metadata so :meth:`get_damping` and
            scene rebuilds stay consistent, but has no runtime effect.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids

        if len(local_env_ids) != len(damping):
            logger.log_error(
                f"Length of env_ids {len(local_env_ids)} does not match damping length {len(damping)}."
            )

        damping = damping.to(dtype=torch.float32, device=self.device)

        if self.is_spawn_bound:
            if self._data is None:
                raise NotImplementedError(
                    "Runtime damping is unavailable for static Spawn rigid objects."
                )
            body_ids = self._data.body_ids_for(local_env_ids)
            self._data.body_view.apply_damping(damping, body_ids)
            return

        if is_newton_scene(self._ps):
            for i, env_idx in enumerate(local_env_ids):
                attr = self._get_newton_attr(env_idx)
                attr.linear_damping = float(damping[i, 0].item())
                attr.angular_damping = float(damping[i, 1].item())
            return

        damping_np = damping.cpu().numpy()
        for i, env_idx in enumerate(local_env_ids):
            set_legacy_damping(
                self._entities[env_idx], damping_np[i, 0], damping_np[i, 1]
            )

    def get_damping(self, env_ids: Sequence[int] | None = None) -> torch.Tensor:
        """Get linear and angular damping for the rigid object.

        Args:
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.

        Returns:
            torch.Tensor: The damping of the rigid object with shape (N, 2), where the first column is linear damping and the second column is angular damping.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids

        if self.is_spawn_bound:
            if self._data is None:
                return torch.tensor(
                    [
                        self.cfg.attrs.to_dexsim_physical_attr().linear_damping,
                        self.cfg.attrs.to_dexsim_physical_attr().angular_damping,
                    ],
                    dtype=torch.float32,
                    device=self.device,
                ).repeat(len(local_env_ids), 1)
            body_ids = self._data.body_ids_for(local_env_ids)
            damping = torch.empty(
                (len(local_env_ids), 2),
                dtype=torch.float32,
                device=self.device,
            )
            self._data.body_view.fetch_damping(damping, body_ids)
            return damping

        dampings = []
        for _, env_idx in enumerate(local_env_ids):
            if is_newton_scene(self._ps):
                attr = self._get_newton_attr(env_idx)
                linear_damping = attr.linear_damping
                angular_damping = attr.angular_damping
            else:
                linear_damping, angular_damping = get_legacy_damping(
                    self._entities[env_idx]
                )
            dampings.append([linear_damping, angular_damping])

        return torch.as_tensor(dampings, dtype=torch.float32, device=self.device)

    def set_inertia(
        self, inertia: torch.Tensor, env_ids: Sequence[int] | None = None
    ) -> None:
        """Set inertia tensor for the rigid object.

        Args:
            inertia (torch.Tensor): The inertia tensor to set with shape (N, 3), where each row is the diagonal of the inertia tensor.
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids

        if len(local_env_ids) != len(inertia):
            logger.log_error(
                f"Length of env_ids {len(local_env_ids)} does not match inertia length {len(inertia)}."
            )

        if self._data is not None and self._data.body_view.is_ready:
            body_ids = self._data.body_ids_for(local_env_ids)
            self._data.body_view.apply_inertia_diagonal(
                inertia.to(dtype=torch.float32, device=self.device),
                body_ids,
            )
            return

        inertia_np = inertia.cpu().numpy()
        for i, env_idx in enumerate(local_env_ids):
            if is_newton_scene(self._ps):
                # Not finalized: mirror to meta (consumed at next finalize). The
                # Default-backend inertia setter is not patched for Newton entities.
                attr = self._get_newton_attr_or_none(env_idx)
                if attr is not None:
                    attr.inertia = np.asarray(inertia_np[i], dtype=np.float32)
            else:
                set_legacy_inertia(self._entities[env_idx], inertia_np[i])

    def get_inertia(self, env_ids: Sequence[int] | None = None) -> torch.Tensor:
        """Get inertia tensor for the rigid object.

        Args:
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.

        Returns:
            torch.Tensor: The inertia tensor of the rigid object with shape (N, 3), where each row is the diagonal of the inertia tensor.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids

        if self.is_spawn_bound and self.is_static:
            # Static actors have infinite mass, so no finite inertia tensor is
            # represented by either Spawn backend.
            return torch.zeros(
                (len(local_env_ids), 3),
                dtype=torch.float32,
                device=self.device,
            )

        if self._data is not None and self._data.body_view.is_ready:
            if env_ids is None:
                return self._data.inertia
            body_ids = self._data.body_ids_for(local_env_ids)
            buf = torch.empty(
                (len(local_env_ids), 3),
                dtype=torch.float32,
                device=self.device,
            )
            self._data.body_view.fetch_inertia_diagonal(buf, body_ids)
            return buf

        inertias = []
        for _, env_idx in enumerate(local_env_ids):
            if is_newton_scene(self._ps):
                inertia = self._get_newton_attr(env_idx).inertia
            else:
                inertia = get_legacy_inertia(self._entities[env_idx])
            inertias.append(inertia)

        return torch.as_tensor(
            np.array(inertias), dtype=torch.float32, device=self.device
        )

    def set_visual_material(
        self,
        mat: VisualMaterial,
        env_ids: Sequence[int] | None = None,
        shared: bool = False,
        update_default: bool = False,
    ) -> None:
        """Set visual material for the rigid object.

        Note:
            If `shared` is True, the same material instance will be used for all specified environment indices.
            If `shared` is False, a unique material instance will be created for each specified environment index.

        Args:
            mat (VisualMaterial): The material to set.
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.
            shared (bool, optional): Whether to share the material instance among all specified environment indices. Defaults to False.
            update_default: Whether the assigned material should become the baseline
                restored by :meth:`reset`. Defaults to False.
        """
        binding = getattr(self, "_visual_binding", None)
        if binding is not None:
            binding.set_material(
                mat, env_ids, shared=shared, update_default=update_default
            )
            return
        local_env_ids = self._all_indices if env_ids is None else env_ids

        if shared:
            if len(local_env_ids) != self.num_instances:
                logger.log_error(f"Cannot share material instance for partial env_ids.")

            mat_inst = mat.create_instance(f"{mat.uid}_{self.uid}")
            for env_idx in local_env_ids:
                self._entities[env_idx].set_material(mat_inst.mat)
                self._visual_material[env_idx] = mat_inst
                if update_default:
                    self._original_visual_material[env_idx] = _capture_render_materials(
                        self._entities[env_idx].get_render_body()
                    )
                    self._original_visual_material_inst[env_idx] = mat_inst
            self.is_shared_visual_material = True
        else:
            for i, env_idx in enumerate(local_env_ids):
                mat_inst = mat.create_instance(f"{mat.uid}_{self.uid}_{env_idx}")
                self._entities[env_idx].set_material(mat_inst.mat)
                self._visual_material[env_idx] = mat_inst
                if update_default:
                    self._original_visual_material[env_idx] = _capture_render_materials(
                        self._entities[env_idx].get_render_body()
                    )
                    self._original_visual_material_inst[env_idx] = mat_inst
            self.is_shared_visual_material = False

    def get_visual_material_inst(
        self, env_ids: Sequence[int] | None = None
    ) -> List[VisualMaterialInst]:
        """Get material instances for the rigid object.

        Args:
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.

        Returns:
            List[MaterialInst]: List of material instances.
        """
        binding = getattr(self, "_visual_binding", None)
        if binding is not None:
            return binding.material_instances(env_ids)
        ids = env_ids if env_ids is not None else range(self.num_instances)
        return [self._visual_material[i] for i in ids]

    def _initialize_existing_visual_material(self) -> None:
        """Wrap asset-parsed materials during rigid-object construction.

        The public material list stores one representative material per
        environment. For a multi-segment render body, the first segment with a
        valid material is registered. Segment-specific materials remain
        available through :meth:`get_existing_visual_material`.
        """
        self._original_visual_material = [[] for _ in self._entities]
        self._original_visual_material_inst = [None] * len(self._entities)
        for env_idx, entity in enumerate(self._entities):
            render_body = entity.get_render_body()
            if render_body is None:
                continue
            original_materials = _capture_render_materials(render_body)
            self._original_visual_material[env_idx] = original_materials
            wrapped = _wrap_first_render_material(original_materials)
            if wrapped is not None:
                self._visual_material[env_idx] = wrapped
                self._original_visual_material_inst[env_idx] = wrapped

    @contextmanager
    def preserve_visual_material(self) -> Iterator[None]:
        """Restore exact current segmented materials after temporary appearance edits.

        This preserves runtime appearance, including textures and transparency,
        rather than replacing it with configuration defaults. Native bindings
        must stay unchanged while the context is active.
        """
        entities = tuple(self._entities)
        originals = [
            _capture_render_materials(entity.get_render_body()) for entity in entities
        ]
        wrappers = list(self._visual_material)
        shared = self.is_shared_visual_material
        try:
            yield
        finally:
            if tuple(self._entities) != entities:
                raise RuntimeError(
                    "Cannot restore materials after native bindings changed"
                )
            for entity, materials in zip(entities, originals):
                _restore_render_materials(entity.get_render_body(), materials)
            self._visual_material[:] = wrappers
            self.is_shared_visual_material = shared

    def restore_visual_material(self, env_ids: Sequence[int] | None = None) -> None:
        """Restore the visual materials captured when the rigid object was created.

        Args:
            env_ids: Environment indices. If None, all instances are restored.
        """
        binding = getattr(self, "_visual_binding", None)
        if binding is not None:
            binding.restore_materials(env_ids)
            return
        if not hasattr(self, "_original_visual_material"):
            return
        local_env_ids = self._all_indices if env_ids is None else env_ids
        for env_idx in local_env_ids:
            render_body = self._entities[env_idx].get_render_body()
            if render_body is None:
                continue
            _restore_render_materials(
                render_body, self._original_visual_material[env_idx]
            )
            self._visual_material[env_idx] = self._original_visual_material_inst[
                env_idx
            ]
        self.is_shared_visual_material = False

    def get_existing_visual_material(
        self,
        env_ids: Sequence[int] | None = None,
        shared: bool = False,
    ) -> List[List[ReuseSegmentState]]:
        """Build reuse state from the material dexsim parsed onto each env's render body.

        For each env (first only if ``shared``), every render-body segment's existing
        ``MaterialInst`` is captured as an immutable original. One working instance is
        shared by all segments so randomized updates have constant material-update cost.

        Args:
            env_ids: Environment indices. If None, all instances are used.
            shared: If True, build state for the first env only (caller applies it to all).

        Returns:
            Per-env list of per-segment :obj:`ReuseSegmentState` (length 1 if ``shared``).

        Raises:
            ValueError: If a segment has no material or no retrievable template.
        """
        binding = getattr(self, "_visual_binding", None)
        if binding is not None:
            if not any(not element.gaussian for element in binding.elements):
                raise TypeError("Gaussian captured SH has no reusable mesh material.")
            ids = [0] if shared else binding.indices(env_ids)
            return [binding.reuse_materials(env) for env in ids]
        if shared:
            local_env_ids = [self._all_indices[0]]
        else:
            local_env_ids = self._all_indices if env_ids is None else list(env_ids)

        if not hasattr(self, "_original_visual_material"):
            self._original_visual_material = [None] * len(self._entities)
        for env_idx in local_env_ids:
            if self._original_visual_material[env_idx] is None:
                self._original_visual_material[env_idx] = _capture_render_materials(
                    self._entities[env_idx].get_render_body()
                )

        per_env: List[List[ReuseSegmentState]] = []
        for env_idx in local_env_ids:
            segments: List[ReuseSegmentState] = []
            working_inst = None
            for mesh_id, original_inst in enumerate(
                self._original_visual_material[env_idx]
            ):
                if original_inst is None:
                    raise ValueError(
                        f"RigidObject '{self.uid}' env {env_idx} segment {mesh_id} has no material."
                    )
                template = original_inst.get_template()
                if template is None:
                    raise ValueError(
                        f"RigidObject '{self.uid}' segment {mesh_id} material has no template."
                    )
                if working_inst is None:
                    working_name = f"{self.uid}_reuse_{env_idx}"
                    native_inst = template.create_inst(working_name)
                    working_inst = VisualMaterialInst(
                        working_name, template, mat_inst=native_inst
                    )
                segments.append(
                    ReuseSegmentState(
                        mesh_id=mesh_id,
                        original_inst=original_inst,
                        working_inst=working_inst,
                    )
                )
            per_env.append(segments)
        return per_env

    def apply_render_material_inst(
        self,
        env_idx: int,
        mat_inst: MaterialInst,
        mesh_id: int = 0,
    ) -> None:
        """Swap a dexsim MaterialInst onto a render-body segment for the given env.

        Args:
            env_idx: Environment index.
            mat_inst: dexsim ``MaterialInst`` to attach.
            mesh_id: Render-body segment index.
        """
        binding = getattr(self, "_visual_binding", None)
        if binding is not None:
            binding.apply_material_inst(env_idx, mat_inst, mesh_id)
            return
        _set_render_material(
            self._entities[env_idx].get_render_body(), mesh_id, mat_inst
        )
        if mesh_id == 0:
            current = self._visual_material[env_idx]
            if current is None or not _is_same_material_inst(current.mat, mat_inst):
                self._visual_material[env_idx] = _wrap_first_render_material([mat_inst])

    def share_visual_material_inst(self, mat_insts: List[VisualMaterialInst]) -> None:
        """Share material instances for the rigid object.

        Args:
            mat_insts (List[VisualMaterialInst]): List of material instances to share.
        """
        if len(self._entities) != len(mat_insts):
            logger.log_error(
                f"Length of entities {len(self._entities)} does not match length of material instances {len(mat_insts)}."
            )

        binding = getattr(self, "_visual_binding", None)
        if binding is not None:
            for env, instance in enumerate(mat_insts):
                if instance is not None:
                    binding.apply_material_inst(env, instance.mat)
            return
        for i, entity in enumerate(self._entities):
            if mat_insts[i] is None:
                continue
            entity.set_material(mat_insts[i].mat)
            self._visual_material[i] = mat_insts[i]

    def get_body_scale(self, env_ids: Sequence[int] | None = None) -> torch.Tensor:
        """
        Retrieve the body scale for specified environment instances.

        Args:
            env_ids (Sequence[int] | None): A sequence of environment instance IDs.
                If None, retrieves the body scale for all instances.

        Returns:
            torch.Tensor: A tensor containing the body scales of the specified instances,
            with shape (N, 3) dtype int32 and located on the specified device.
        """
        ids = env_ids if env_ids is not None else range(self.num_instances)
        return torch.as_tensor(
            np.array([get_body_scale(self._entities[id]) for id in ids]),
            dtype=torch.float32,
            device=self.device,
        )

    def set_body_scale(
        self, scale: torch.Tensor, env_ids: Sequence[int] | None = None
    ) -> None:
        """Set the scale of the rigid body.

        Args:
            scale (torch.Tensor): The scale to set with shape (N, 3).
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.
        """
        if getattr(self, "_visual_binding", None) is not None:
            raise NotImplementedError(
                "Explicit visual geometry scale is fixed during preparation; replace the asset to change it."
            )
        local_env_ids = self._all_indices if env_ids is None else env_ids

        if len(local_env_ids) != len(scale):
            logger.log_error(
                f"Length of env_ids {len(local_env_ids)} does not match scale length {len(scale)}."
            )

        for i, env_idx in enumerate(local_env_ids):
            scale_np = scale[i].cpu().numpy()
            set_body_scale(self._entities[env_idx], scale_np)

    def set_com_pose(
        self, com_pose: torch.Tensor, env_ids: Sequence[int] | None = None
    ) -> None:
        """Set the center of mass pose of the rigid body. The pose format is (x, y, z, qx, qy, qz, qw).

        Args:
            com_pose (torch.Tensor): The center of mass pose to set with shape (N, 7).
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.
        """
        if self.is_non_dynamic:
            logger.log_warning(
                "Cannot set center of mass pose for non-dynamic rigid body."
            )
            return

        local_env_ids = self._all_indices if env_ids is None else env_ids

        if len(local_env_ids) != len(com_pose):
            logger.log_error(
                f"Length of env_ids {len(local_env_ids)} does not match com_pose length {len(com_pose)}."
            )

        if self._data is not None:
            target_com_pose = com_pose.to(device=self.device, dtype=torch.float32)
            body_ids = self._data.body_ids_for(local_env_ids)
            self._data.body_view.apply_com_local_pose(target_com_pose, body_ids)
            return

        logger.log_error("Cannot set center of mass pose before body view is ready.")

    def set_body_type(self, body_type: str) -> None:
        """Set the body type of the rigid object.

        Note:
            Only 'dynamic' and 'kinematic' body types are supported and can be changed at runtime.

        Args:
            body_type (str): The body type to set. Must be one of 'dynamic', or 'kinematic'.

        .. attention::
            On the Newton backend, body type (dynamic/kinematic/static) is fixed
            at body registration and cannot be changed at runtime; switching it
            would require re-registering the body and rebuilding the model. This
            call is therefore a no-op on Newton.
        """
        from dexsim.types import ActorType

        if self.is_spawn_bound:
            raise NotImplementedError(
                "Changing actor topology after Spawn binding requires a public "
                "descriptor mutation transaction and is not implemented yet."
            )

        if is_newton_scene(self._ps):
            logger.log_warning(
                "Newton backend does not support changing RigidObject body type at "
                "runtime (it is fixed at registration). Skipping set_body_type call."
            )
            return

        if body_type not in ("dynamic", "kinematic"):
            logger.log_error(
                f"Invalid body type {body_type}. Must be one of 'dynamic', or 'kinematic'."
            )

        if body_type == "dynamic":
            actor_type = ActorType.DYNAMIC
        else:
            actor_type = ActorType.KINEMATIC

        for entity in self._entities:
            entity.set_actor_type(actor_type)

        self.body_type = body_type

    def get_vertices(
        self, env_ids: Sequence[int] | None = None, scale: bool = False
    ) -> torch.Tensor:
        """Retrieve the combined visual-mesh vertices of the rigid objects.

        Assets such as GLB files can contain multiple render meshes. Their
        vertices are concatenated in render-mesh order so the result represents
        the complete object instead of only the first mesh.

        Args:
            env_ids: Environment IDs for which to retrieve vertices. If ``None``,
                retrieves vertices for all instances.
            scale: Whether to multiply the vertices by the body scale.

        Returns:
            Combined vertices with shape ``(N, num_vertices, 3)``.
        """
        binding = getattr(self, "_visual_binding", None)
        if binding is not None:
            return binding.mesh(env_ids, scale=scale)[0]
        ids = env_ids if env_ids is not None else range(self.num_instances)
        verts = torch.as_tensor(
            np.array(
                [get_combined_vertices(self._entities[id]) for id in ids],
            ),
            dtype=torch.float32,
            device=self.device,
        )
        if scale:
            verts = verts * self.get_body_scale(env_ids).unsqueeze_(1)
        return verts

    def get_triangles(self, env_ids: Sequence[int] | None = None) -> torch.Tensor:
        """Retrieve triangle indices for the combined visual meshes.

        Face indices from each render mesh are offset to reference the
        concatenated vertex array returned by :meth:`get_vertices`.

        Args:
            env_ids: Environment IDs for which to retrieve triangle indices. If
                ``None``, retrieves triangle indices for all instances.

        Returns:
            Triangle indices with shape ``(N, num_triangles, 3)``.
        """
        binding = getattr(self, "_visual_binding", None)
        if binding is not None:
            return binding.mesh(env_ids)[1]
        ids = env_ids if env_ids is not None else range(self.num_instances)
        return torch.as_tensor(
            np.array(
                [get_combined_triangles(self._entities[id]) for id in ids],
            ),
            dtype=torch.int32,
            device=self.device,
        )

    def get_semantic_mesh(
        self, env_ids: Sequence[int] | torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return independent scaled semantic vertices and triangle indices.

        Appearance replacement preserves the original surface unless an explicit
        semantic_shape is supplied. Gaussian data never substitutes for a mesh.

        Args:
            env_ids: Environment indices, or None for all environments.

        Returns:
            Owner-local vertices of shape (B, V, 3) with body scaling applied,
            and triangle indices of shape (B, F, 3). Empty selections return
            typed ``(0, 0, 3)`` tensors without reading geometry or scales.

        Raises:
            IndexError: If an environment index is invalid.
            ValueError: If indices repeat, or no semantic surface is available.
        """
        from ..common import _validated_env_ids

        ids = _validated_env_ids(env_ids, self.num_instances)
        if not ids:
            return (
                torch.empty((0, 0, 3), dtype=torch.float32, device=self.device),
                torch.empty((0, 0, 3), dtype=torch.int32, device=self.device),
            )
        binding = getattr(self, "_visual_binding", None)
        if binding is None:
            from ..cfg.visuals import (
                _file_visual_binding_elements,
                _uses_descriptor_visuals,
            )

            if self.cfg.semantic_shape is None and (
                _uses_descriptor_visuals(self.cfg)
                or _file_visual_binding_elements(self.cfg) is not None
                or getattr(self.cfg, "env_variants", None)
            ):
                from ..spawn._visuals import _semantic_mesh_arrays

                meshes = [
                    _semantic_mesh_arrays(
                        (self.cfg.env_variants or {}).get(index, self.cfg).shape
                    )
                    for index in ids
                ]
                if (
                    len({(vertices.shape, faces.shape) for vertices, faces in meshes})
                    != 1
                ):
                    raise ValueError(
                        "Semantic meshes differ across environments; query one environment at a time."
                    )
                vertices = torch.as_tensor(
                    np.stack([mesh[0] for mesh in meshes]), device=self.device
                )
                faces = torch.as_tensor(
                    np.stack([mesh[1] for mesh in meshes]),
                    dtype=torch.int32,
                    device=self.device,
                )
                return vertices * self.get_body_scale(ids).unsqueeze(1), faces
            if self.cfg.semantic_shape is None:
                if getattr(self.cfg, "source", None) is not None:
                    elements = self.get_visual_elements()
                    if elements and all(
                        element["representation"] == "gaussian_splat"
                        for element in elements
                    ):
                        raise ValueError(
                            "Semantic mesh is unavailable for Gaussian-only USD appearance; configure semantic_shape."
                        )
                return self.get_vertices(ids, scale=True), self.get_triangles(ids)
            from ..spawn._visuals import _semantic_mesh_arrays

            vertices, faces = _semantic_mesh_arrays(self.cfg.semantic_shape)
            vertices = torch.as_tensor(vertices, device=self.device)
            faces = torch.as_tensor(faces, dtype=torch.int32, device=self.device)
            return (
                vertices.unsqueeze(0) * self.get_body_scale(ids).unsqueeze(1),
                faces.unsqueeze(0).expand(len(ids), -1, -1).clone(),
            )
        if binding.semantic is None or binding.semantic[0].shape[1] == 0:
            raise ValueError("Semantic mesh is unavailable; configure semantic_shape.")
        vertices, faces = binding.semantic
        return (
            vertices[ids].clone() * self.get_body_scale(ids).unsqueeze(1),
            faces[ids].clone(),
        )

    def get_collision_shapes(
        self, env_id: int = 0, *, allow_heterogeneous: bool = False
    ) -> list[CollisionShapeDesc]:
        """Snapshot the physical collision shapes used by DexSim.

        Unlike :meth:`get_vertices` and :meth:`get_triangles`, this method reads
        the physics body's collision descriptors rather than render meshes. For
        batched objects, every row is checked for identical shape topology before
        the requested row is returned.

        .. attention::
            The installed DexSim binding must populate ``ShapeGeometry.local_pose``
            and dispatch SDF geometry through ``get_shape_geometry``. This method
            preserves the values returned by DexSim and raises an actionable error
            when a descriptor cannot be retrieved.

        Args:
            env_id: Environment row whose collision geometry is returned.
            allow_heterogeneous: Return only the selected row without requiring
                identical topology in other environments. Useful for prepared
                asset variants; batched planner callers retain the default guard.

        Returns:
            Physical collision-shape descriptors in stable shape-index order.

        Raises:
            IndexError: If ``env_id`` is outside the object batch.
            RuntimeError: If DexSim cannot expose a collision descriptor.
            ValueError: If collision topology differs between environment rows.
        """
        if env_id < 0 or env_id >= self.num_instances:
            raise IndexError(
                f"env_id must be in [0, {self.num_instances}), got {env_id}."
            )

        requested = self._get_collision_shapes_for_entity(env_id)
        if allow_heterogeneous:
            return requested
        requested_topology = self._collision_shape_topology(requested)
        for other_env_id in range(self.num_instances):
            if other_env_id == env_id:
                continue
            other = self._get_collision_shapes_for_entity(other_env_id)
            if self._collision_shape_topology(other) != requested_topology:
                raise ValueError(
                    f"RigidObject {self.uid!r} has different collision-shape "
                    f"topology in environment rows {env_id} and {other_env_id}."
                )
        return requested

    def _get_collision_shapes_for_entity(self, env_id: int) -> list[CollisionShapeDesc]:
        """Return physical collision descriptors for one simulator entity."""
        return collision_shapes_from_entity(
            self._entities[env_id],
            object_uid=self.uid,
        )

    @staticmethod
    def _collision_shape_topology(
        shapes: list[CollisionShapeDesc],
    ) -> tuple[tuple[object, ...], ...]:
        """Return the topology-only signature used for batched validation."""
        return tuple(
            (
                shape.name,
                shape.shape_type.value,
                None if shape.vertices is None else tuple(shape.vertices.shape),
                None if shape.triangles is None else tuple(shape.triangles.shape),
                (
                    None
                    if shape.triangles is None
                    else shape.triangles.contiguous().numpy().tobytes()
                ),
            )
            for shape in shapes
        )

    def get_user_ids(self, env_ids: Sequence[int] | None = None) -> torch.Tensor:
        """Get the user ids of the rigid bodies.

        Args:
            env_ids (Sequence[int] | None): Environment indices. If None, then all indices are used.

        Returns:
            torch.Tensor: A tensor of shape (num_envs,) representing the user ids of the rigid bodies.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids
        return self.user_ids[local_env_ids]

    def get_render_ids(
        self, env_ids: Sequence[int] | torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return render instance IDs belonging to this logical rigid object.

        Camera segmentation can contain IDs from separate mesh or Gaussian
        companion actors as well as USD-native Gaussian visuals. These IDs
        supplement the owner ID here; :meth:`get_user_ids` continues to return
        only physical body IDs.

        Args:
            env_ids: Environment indices, or None for all environments.

        Returns:
            Int32 IDs of shape ``(B, K)``, with the physical owner in column zero.

        Raises:
            IndexError: If an environment index is invalid.
            ValueError: If environment indices repeat.
        """
        from ..common import _validated_env_ids

        def _handle_user_id(handle: Any) -> int | None:
            getter = getattr(handle, "get_user_id", None)
            if callable(getter):
                return int(getter())
            native = getattr(handle, "native", None)
            native_getter = getattr(native, "get_user_id", None)
            if callable(native_getter):
                return int(native_getter())
            return None

        ids = _validated_env_ids(env_ids, self.num_instances)
        owner_ids = self.get_user_ids(ids).unsqueeze(1)
        binding = getattr(self, "_visual_binding", None)
        if binding is not None:
            companion_groups = [
                handles
                for handles in binding.handles
                if handles and _handle_user_id(handles[0]) is not None
            ]
            if not companion_groups:
                return owner_ids
            companion_ids = torch.tensor(
                [
                    [_handle_user_id(handles[i]) for handles in companion_groups]
                    for i in ids
                ],
                dtype=owner_ids.dtype,
                device=self.device,
            ).reshape(len(ids), len(companion_groups))
            return torch.cat((owner_ids, companion_ids), dim=1)

        if not self._entities:
            return owner_ids
        first_visuals = getattr(self._entities[0], "_gaussian_visuals", ()) or ()
        if not first_visuals or not callable(
            getattr(first_visuals[0], "get_user_id", None)
        ):
            return owner_ids
        num_visuals = len(first_visuals)
        gaussian_ids = torch.tensor(
            [
                [
                    int(visual.get_user_id())
                    for visual in getattr(self._entities[i], "_gaussian_visuals", ())
                ]
                for i in ids
            ],
            dtype=owner_ids.dtype,
            device=self.device,
        ).reshape(len(ids), num_visuals)
        return torch.cat((owner_ids, gaussian_ids), dim=1)

    def enable_collision(
        self, enable: torch.Tensor, env_ids: Sequence[int] | None = None
    ) -> None:
        """Enable or disable collision for the rigid bodies.

        Args:
            enable (torch.Tensor): A tensor of shape (N,) representing whether to enable collision for each rigid body.
            env_ids (Sequence[int] | None): Environment indices. If None, then all indices are used.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids

        if len(local_env_ids) != len(enable):
            logger.log_error(
                f"Length of env_ids {len(local_env_ids)} does not match enable length {len(enable)}."
            )

        enable_list = enable.tolist()
        for i, env_idx in enumerate(local_env_ids):
            set_collision_enabled(self._entities[env_idx], enable_list[i])

    def clear_dynamics(self, env_ids: Sequence[int] | None = None) -> None:
        """Clear the dynamics of the rigid bodies by resetting velocities and applying zero forces and torques.

        Args:
            env_ids (Sequence[int] | None): Environment indices. If None, then all indices are used.
        """
        if self.is_non_dynamic:
            return

        local_env_ids = self._all_indices if env_ids is None else env_ids

        if self._data is not None and self._data.body_view.is_ready:
            zeros = torch.zeros(
                (len(local_env_ids), 3), dtype=torch.float32, device=self.device
            )
            body_ids = self._data.body_ids_for(local_env_ids)
            self._data.body_view.apply_linear_velocity(zeros, body_ids)
            self._data.body_view.apply_angular_velocity(zeros, body_ids)
            self._data.body_view.apply_force(zeros, body_ids)
            self._data.body_view.apply_torque(zeros, body_ids)
        elif (
            self._data is not None
            and self._data.is_newton_backend
            and self._can_use_newton_entity_dynamics_fallback()
        ):
            for env_idx in local_env_ids:
                self._entities[env_idx].clear_dynamics()
        elif self._data is not None and self._data.is_newton_backend:
            logger.log_warning(
                "Cannot clear dynamics while Newton model is stale or unprepared; "
                "call SimulationManager.prepare() first."
            )
        else:
            logger.log_error("Cannot clear dynamics before body view is ready.")

    def set_physical_visible(
        self,
        visible: bool = True,
        rgba: Sequence[float] | None = None,
    ):
        """set collion render visibility

        Args:
            visible (bool, optional): is collision body visible. Defaults to True.
            rgba (Sequence[float] | None, optional): collision body visible rgba. It will be defined at the first time the function is called. Defaults to None.
        """
        rgba = rgba if rgba is not None else (0.8, 0.2, 0.2, 0.7)
        if len(rgba) != 4:
            logger.log_error(f"Invalid rgba {rgba}, should be a sequence of 4 floats.")

        if self.is_spawn_bound:
            color = np.asarray(rgba, dtype=np.float32)
            for entity in self._entities:
                self._spawn_result.set_physical_visible(entity, color, visible)
            self._has_collision_visible_node = True
            return

        # create collision visible node if not exist
        if visible:
            if not self._has_collision_visible_node:
                for i, env_idx in enumerate(self._all_indices):
                    create_physical_visible_node(
                        self._entities[env_idx],
                        np.array(
                            [
                                rgba[0],
                                rgba[1],
                                rgba[2],
                                rgba[3],
                            ]
                        ),
                    )
                self._has_collision_visible_node = True

        # create collision visible node if not exist
        for i, env_idx in enumerate(self._all_indices):
            set_physical_visible(self._entities[env_idx], visible)

    def set_visible(
        self, visible: bool = True, env_ids: Sequence[int] | None = None
    ) -> None:
        """Set the visibility of the rigid object.

        Args:
            visible (bool, optional): Whether the rigid object is visible. Defaults to True.
        """
        binding = getattr(self, "_visual_binding", None)
        if binding is not None:
            binding.set_visible(visible, env_ids)
        for env_idx in (self._all_indices if env_ids is None else env_ids):
            set_visible(self._entities[env_idx], visible)

    def _build_cfg_init_pose(
        self, env_ids: Sequence[int] | torch.Tensor
    ) -> torch.Tensor:
        """Build initial root poses from cfg as ``(N, 4, 4)`` matrices."""
        return _build_cfg_init_pose(self.cfg, env_ids, self.device)

    def _apply_initial_state(self) -> None:
        """Apply cfg initial pose after construction.

        The Default backend runs a full reset. Newton applies init pose in
        ``BUILDER`` via the scene batch API; velocities are cleared after
        preparation through :meth:`SimulationManager.prepare`.
        """
        apply_rigid_initial_state(self)

    def _reset_appearance(self, env_ids: Sequence[int]) -> None:
        """Restore the authored visibility and materials for selected instances."""
        binding = getattr(self, "_visual_binding", None)
        if binding is not None:
            binding.reset(env_ids)
        else:
            from ..common import _validated_env_ids
            from ..cfg.visuals import _descriptor_visual_env_ids

            ids = _validated_env_ids(env_ids, self.num_instances)
            visual_ids = _descriptor_visual_env_ids(self.cfg, ids)
            if visual_ids:
                self.set_visible(True, env_ids=visual_ids)
            native_gaussian_ids = [
                index
                for index in ids
                if self.is_spawn_bound
                and getattr(self.cfg, "source", None) is not None
                and callable(
                    getter := getattr(
                        self._entities[index], "get_gaussian_resource_ids", None
                    )
                )
                and getter()
            ]
            if native_gaussian_ids:
                self.set_visible(self.cfg.render_enabled, env_ids=native_gaussian_ids)
        self.restore_visual_material(env_ids=env_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Restore selected instances' initial state without advancing physics.

        Args:
            env_ids: Environment indices to reset. None resets all instances.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids
        self._reset_appearance(local_env_ids)

        # Preserve the legacy Default-backend attribute reset before restoring
        # the backend-resolved mass-property snapshot below.
        if not self.is_spawn_bound and not is_newton_scene(self._ps):
            self.set_attrs(self.cfg.attrs, env_ids=local_env_ids)

        self._restore_default_physical_properties(local_env_ids)

        self.clear_dynamics(env_ids=local_env_ids)

        self.set_local_pose(
            self._build_cfg_init_pose(local_env_ids), env_ids=local_env_ids
        )

    def destroy(self) -> None:
        if self.is_declared or self.is_spawn_bound:
            # SimulationManager owns topology removal and Scene lifetime.
            # Direct facade destruction must never bypass that owner.
            return
        destroy_rigid_entities(self._world, self._ps, self._entities)
