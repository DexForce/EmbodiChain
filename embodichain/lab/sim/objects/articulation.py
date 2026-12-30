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

from collections.abc import Iterator
from contextlib import contextmanager
import math
from numbers import Integral

import torch
import dexsim
import numpy as np

from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, List, Sequence, Dict, Union, Tuple, Optional

from dexsim.scene import Scene
from dexsim.types import (
    ArticulationFlag,
    DriveType,
)

from dexsim.engine import MaterialInst

from embodichain.lab.sim import VisualMaterialInst, VisualMaterial, ReuseSegmentState
from embodichain.lab.sim.material import (
    _capture_render_materials,
    _is_same_material_inst,
    _restore_render_materials,
    _set_render_material,
    _wrap_first_render_material,
)
from embodichain.lab.sim.cfg import (
    _normalize_joint_target_mode,
    ArticulationCfg,
    JointDrivePropertiesCfg,
    MimicComplianceCfg,
    RigidBodyPhysicsCfg,
)
from embodichain.lab.sim.cfg.articulation import _mimic_compliance_from_dict
from dexsim.types import PhysicalAttr
from embodichain.utils.string import (
    resolve_matching_names,
)
from embodichain.lab.sim.common import BatchEntity
from embodichain.lab.sim.cfg.source import _asset_file_path
from embodichain.lab.sim.objects.backends import SceneArticulationView
from embodichain.lab.sim.objects.backends.articulation_drive import (
    _validate_newton_drive_selection,
    apply_joint_drive,
    read_drive_properties,
)
from embodichain.lab.sim.objects.backends.articulation_lifecycle import (
    prepare_default_spawn_runtime_config,
)
from embodichain.lab.sim.objects.backends._articulation_mimic import (
    apply_mimic_compliance,
    require_mimic_compliance_backend,
)
from embodichain.lab.sim.objects.backends.articulation_geometry import (
    get_link_vert_face,
)
from embodichain.lab.sim.objects.backends.articulation_physics import (
    apply_link_com_pose,
    apply_link_inertia,
    apply_link_mass,
    get_link_properties,
    set_link_physical_attr,
)
from embodichain.lab.sim.objects.backends.articulation_topology import (
    get_joint_descriptor,
)
from embodichain.lab.sim.objects.backends._kinematics import _build_pk_chain
from embodichain.lab.sim.objects.backends.articulation_state import (
    _project_mimic_positions,
    get_state_joint_names,
    map_source_qpos_to_state_order,
    read_state_mimic_info,
)
from embodichain.lab.sim.objects.backends.lifecycle import (
    destroy_articulation_entities,
    finalize_articulation_spawn,
)
from embodichain.lab.sim.objects.backends.controls import (
    create_physical_visible_node,
    set_articulation_flag,
    set_gravity_enabled,
    set_physical_visible,
)
from embodichain.lab.sim.objects.backends.base import ArticulationViewBase
from embodichain.lab.sim.objects.backends._numeric_observations import (
    scoped_link_matrices,
)
from embodichain.lab.sim.objects.backends.newton import (
    _configure_newton_mimic_compliance,
    _requires_mujoco_reset,
    _stabilize_newton_mimic_target_write,
    _supports_newton_position_targets,
)
from embodichain.utils.math import (
    matrix_from_euler,
    matrix_from_quat,
    quat_from_matrix,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
)
from embodichain.lab.sim.utility.solver_utils import (
    create_pk_chain,
    create_pk_serial_chain,
)
from embodichain.utils import logger

if TYPE_CHECKING:
    from dexsim.scene import SpawnedArticulation
    from .rigid_object import CollisionShapeDesc


@dataclass(frozen=True, slots=True)
class _MimicInfo:
    """Mimic metadata expressed in the backing state-buffer index domain."""

    mimic_id: np.ndarray
    mimic_parent: np.ndarray
    mimic_multiplier: np.ndarray
    mimic_offset: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class ArticulationJointKinematics:
    """Backend-neutral kinematic description of one articulation joint.

    The value contains only stable names and copied numeric geometry. It does
    not expose the simulator's native joint-info object.

    Args:
        name: Stable joint name.
        joint_type: Normalized lowercase joint type, such as ``fixed``,
            ``revolute``, or ``prismatic``.
        parent_link_name: Name of the joint's parent link.
        child_link_name: Name of the joint's child link.
        origin_pose: Joint-frame pose in the parent-link frame with shape
            ``(4, 4)``.
        axis: Joint axis in the joint frame with shape ``(3,)``.
        joint_limits: Optional lower and upper position limits.
    """

    name: str
    joint_type: str
    parent_link_name: str
    child_link_name: str
    origin_pose: torch.Tensor
    axis: torch.Tensor
    joint_limits: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        for value, field_name in (
            (self.name, "name"),
            (self.joint_type, "joint_type"),
            (self.parent_link_name, "parent_link_name"),
            (self.child_link_name, "child_link_name"),
        ):
            if type(value) is not str or not value or value != value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")
        origin_pose = torch.as_tensor(self.origin_pose, dtype=torch.float32)
        if origin_pose.shape != (4, 4) or not torch.isfinite(origin_pose).all():
            raise ValueError("origin_pose must be a finite tensor with shape (4, 4).")
        axis = torch.as_tensor(self.axis, dtype=torch.float32)
        if axis.shape != (3,) or not torch.isfinite(axis).all():
            raise ValueError("axis must be a finite tensor with shape (3,).")
        joint_limits = self.joint_limits
        if joint_limits is not None:
            if not isinstance(joint_limits, tuple) or len(joint_limits) != 2:
                raise TypeError("joint_limits must be a (lower, upper) tuple or None.")
            lower, upper = (float(value) for value in joint_limits)
            if math.isnan(lower) or math.isnan(upper) or lower > upper:
                raise ValueError("joint_limits must be ordered and cannot contain NaN.")
            joint_limits = lower, upper
        object.__setattr__(self, "joint_type", self.joint_type.lower())
        object.__setattr__(self, "origin_pose", origin_pose.clone())
        object.__setattr__(self, "axis", axis.clone())
        object.__setattr__(self, "joint_limits", joint_limits)


@dataclass
class ArticulationData:
    """Scene-batch data manager for articulations."""

    def __init__(
        self,
        entities: Sequence[SpawnedArticulation],
        scene: Scene,
        device: torch.device,
    ) -> None:
        """Initialize the ArticulationData.

        Args:
            entities: Articulation handles owned by ``scene``.
            scene: Finalized DexSim Scene.
            device: Device to use for the articulation data.
        """
        if not isinstance(scene, Scene):
            raise TypeError("ArticulationData requires a finalized DexSim Scene.")
        self.entities = entities
        self.scene = scene
        self.num_instances = len(entities)
        self.device = device
        self.articulation_view: ArticulationViewBase = (
            SceneArticulationView.from_entities(scene, entities, device)
        )

        # Backward-compatible alias for callers that use GPU/articulation ids.
        self.gpu_indices = self.articulation_view.articulation_ids_tensor

        self.dof = self.articulation_view.dof
        self.num_links = self.articulation_view.num_links
        self.link_names = self.articulation_view.link_names

        self._root_pose = torch.zeros(
            (self.num_instances, 7), dtype=torch.float32, device=self.device
        )
        self._root_lin_vel = torch.zeros(
            (self.num_instances, 3), dtype=torch.float32, device=self.device
        )
        self._root_ang_vel = torch.zeros(
            (self.num_instances, 3), dtype=torch.float32, device=self.device
        )

        self._body_link_pose = torch.zeros(
            (self.num_instances, self.num_links, 7),
            dtype=torch.float32,
            device=self.device,
        )
        self._body_link_vel = torch.zeros(
            (self.num_instances, self.num_links, 6),
            dtype=torch.float32,
            device=self.device,
        )

        self._body_link_lin_vel = torch.zeros(
            (self.num_instances, self.num_links, 3),
            dtype=torch.float32,
            device=self.device,
        )
        self._body_link_ang_vel = torch.zeros(
            (self.num_instances, self.num_links, 3),
            dtype=torch.float32,
            device=self.device,
        )

        # Current link mass-property buffers use the public articulation link
        # ordering. Initialization snapshots are captured after backend
        # materialization and remain unchanged by runtime writes.
        self._mass = torch.zeros(
            (self.num_instances, self.num_links),
            dtype=torch.float32,
            device=self.device,
        )
        self._inertia = torch.zeros(
            (self.num_instances, self.num_links, 3),
            dtype=torch.float32,
            device=self.device,
        )
        self._com_pose = torch.zeros(
            (self.num_instances, self.num_links, 7),
            dtype=torch.float32,
            device=self.device,
        )
        self._default_mass: torch.Tensor | None = None
        self._default_inertia: torch.Tensor | None = None
        self._default_com_pose: torch.Tensor | None = None

        self._target_qpos = torch.zeros(
            (self.num_instances, self.dof), dtype=torch.float32, device=self.device
        )
        self._qpos = torch.zeros(
            (self.num_instances, self.dof), dtype=torch.float32, device=self.device
        )
        self._target_qvel = torch.zeros(
            (self.num_instances, self.dof), dtype=torch.float32, device=self.device
        )
        self._qvel = torch.zeros(
            (self.num_instances, self.dof), dtype=torch.float32, device=self.device
        )
        self._qacc = torch.zeros(
            (self.num_instances, self.dof), dtype=torch.float32, device=self.device
        )
        self._qf = torch.zeros(
            (self.num_instances, self.dof), dtype=torch.float32, device=self.device
        )
        self._qpos_limits = torch.empty(
            (self.num_instances, self.dof, 2),
            dtype=torch.float32,
            device=self.device,
        )
        self._qvel_limits = torch.empty(
            (self.num_instances, self.dof),
            dtype=torch.float32,
            device=self.device,
        )
        self._qf_limits = torch.empty(
            (self.num_instances, self.dof),
            dtype=torch.float32,
            device=self.device,
        )
        self.articulation_view.fetch_joint_properties(
            position_limits=self._qpos_limits,
            velocity_limit=self._qvel_limits,
            effort_limit=self._qf_limits,
        )

    @property
    def is_newton_backend(self) -> bool:
        return self.articulation_view.is_newton_backend

    @property
    def is_ready(self) -> bool:
        return self.articulation_view.is_ready

    def fetch_state(self) -> dict[str, torch.Tensor]:
        """Read current joint and root state together into reusable buffers.

        Returns:
            A mapping with ``qpos``, ``qvel``, ``root_pose``, ``root_lin_vel``,
            and ``root_ang_vel``. Poses use ``xyz + xyzw`` and root velocities
            are in the world frame. Tensor storage belongs to this data object
            and is overwritten by subsequent reads of the same fields. Clone
            a returned tensor when retaining a historical snapshot.

        This call always fetches live data; it does not reuse a previous step's
        values. Scene views delegate to DexSim's batched state reader.
        """
        self.articulation_view.fetch_state(
            self._qpos,
            self._qvel,
            self._root_pose,
            self._root_lin_vel,
            self._root_ang_vel,
        )
        return {
            "qpos": self._qpos,
            "qvel": self._qvel,
            "root_pose": self._root_pose,
            "root_lin_vel": self._root_lin_vel,
            "root_ang_vel": self._root_ang_vel,
        }

    @property
    def root_pose(self) -> torch.Tensor:
        """Get the root pose of the articulation.

        Returns:
            torch.Tensor: Root poses with shape ``(num_instances, 7)`` in
            ``(x, y, z, qx, qy, qz, qw)`` order.
        """
        return self.articulation_view.fetch_root_pose(self._root_pose)

    @property
    def root_lin_vel(self) -> torch.Tensor:
        """Get the linear velocity of the root link of the articulation.

        Returns:
            torch.Tensor: The linear velocity of the root link with shape of (num_instances, 3).
        """
        return self.articulation_view.fetch_root_linear_velocity(self._root_lin_vel)

    @property
    def root_ang_vel(self) -> torch.Tensor:
        """Get the angular velocity of the root link of the articulation.

        Returns:
            torch.Tensor: The angular velocity of the root link with shape of (num_instances, 3).
        """
        return self.articulation_view.fetch_root_angular_velocity(self._root_ang_vel)

    @property
    def root_vel(self) -> torch.Tensor:
        """Get the velocity of the root link of the articulation.

        Returns:
            torch.Tensor: The velocity of the root link, concatenating linear and angular velocities.
        """
        return torch.cat((self.root_lin_vel, self.root_ang_vel), dim=-1)

    @property
    def qpos(self) -> torch.Tensor:
        """Get the current positions (qpos) of the articulation.

        Returns:
            torch.Tensor: The current positions of the articulation with shape of (num_instances, dof).
        """
        return self.articulation_view.fetch_qpos(self._qpos)

    @property
    def target_qpos(self) -> torch.Tensor:
        """Get the target positions (target_qpos) of the articulation.

        Returns:
            torch.Tensor: The target positions of the articulation with shape of (num_instances, dof).
        """
        return self.articulation_view.fetch_target_qpos(self._target_qpos)

    @property
    def qvel(self) -> torch.Tensor:
        """Get the current velocities (qvel) of the articulation.

        Returns:
            torch.Tensor: The current velocities of the articulation with shape of (num_instances, dof).
        """
        return self.articulation_view.fetch_qvel(self._qvel)

    @property
    def target_qvel(self) -> torch.Tensor:
        """Get the target velocities (target_qvel) of the articulation.
        Returns:
            torch.Tensor: The target velocities of the articulation with shape of (num_instances, dof).
        """
        return self.articulation_view.fetch_target_qvel(self._target_qvel)

    @property
    def qacc(self) -> torch.Tensor:
        """Get the current accelerations (qacc) of the articulation.

        Returns:
            torch.Tensor: The current accelerations of the articulation with shape of (num_instances, dof).
        """
        return self.articulation_view.fetch_qacc(self._qacc)

    @property
    def qf(self) -> torch.Tensor:
        """Get the current forces (qf) of the articulation.

        Returns:
            torch.Tensor: The current forces of the articulation with shape of (num_instances, dof).
        """
        return self.articulation_view.fetch_qf(self._qf)

    @property
    def body_link_pose(self) -> torch.Tensor:
        """Get the pose of all links in the articulation.

        Returns:
            torch.Tensor: Link poses with shape ``(N, num_links, 7)`` in
            ``(x, y, z, qx, qy, qz, qw)`` order.
        """
        return self.articulation_view.fetch_link_pose(self._body_link_pose)

    @property
    def body_link_lin_vel(self) -> torch.Tensor:
        """Read world linear velocities with shape (num_instances, num_links, 3)."""
        fetch = getattr(self.articulation_view, "fetch_link_linear_velocity", None)
        if fetch is None:
            return self.body_link_vel[..., :3]
        return fetch(self._body_link_lin_vel)

    @property
    def body_link_vel(self) -> torch.Tensor:
        """Get the velocities of all links in the articulation.

        Returns:
            torch.Tensor: The poses of the links in the articulation with shape (N, num_links, 6).
        """
        return self.articulation_view.fetch_link_velocity(
            self._body_link_vel,
            self._body_link_lin_vel,
            self._body_link_ang_vel,
        )

    def _entity_drive_properties(self, entity: object) -> tuple[object, ...]:
        """Read drive values without conflating backend target semantics."""
        return read_drive_properties(entity, is_newton=self.is_newton_backend)

    def _entity_link_properties(self, entity: object, link_name: str) -> object:
        """Read native mass properties through the active backend contract."""
        return get_link_properties(
            entity,
            link_name,
            is_newton=self.is_newton_backend,
        )

    def _read_link_com_position(self, link_index: int) -> torch.Tensor:
        """Read the current body-local COM position of one link across environments."""
        if self.is_newton_backend:
            return self.com_pose[:, link_index, :3]

        link_name = self.link_names[link_index]
        positions = np.asarray(
            [
                self._entity_link_properties(entity, link_name).com_position
                for entity in self.entities
            ],
            dtype=np.float32,
        )
        return torch.as_tensor(positions, device=self.device)

    def read_physical_properties(
        self,
        env_ids: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Refresh current mass, inertia diagonal, and local COM pose buffers.

        COM poses use the EmbodiChain convention ``xyz + xyzw`` and all
        tensors use the public link ordering. Legacy DexSim physical attributes
        use ``wxyz`` and are converted at this boundary. Newton
        reads use the Scene batch to avoid per-link device-to-host transfers.

        Args:
            env_ids: Environment rows to read, in the requested order. ``None``
                reads every environment. Default reads only selected entities;
                Newton retains its batched read before selecting rows.

        Returns:
            Mass, inertia, and COM pose tensors with shapes ``(N, L)``,
            ``(N, L, 3)``, and ``(N, L, 7)``. A selection returns owned tensors;
            ``None`` returns borrowed buffers refreshed by later reads. Selected
            reads refresh the corresponding buffer rows as well.
        """
        if env_ids is not None:
            env_ids = list(env_ids)
        if self.is_newton_backend:
            self.articulation_view.fetch_link_physical_properties(
                self._mass, self._inertia, self._com_pose
            )
            buffers = self._mass, self._inertia, self._com_pose
            if env_ids is None:
                return buffers
            return tuple(value[env_ids] for value in buffers)

        masses: list[list[float]] = []
        inertias: list[list[np.ndarray]] = []
        com_poses: list[list[np.ndarray]] = []
        entities = (
            self.entities
            if env_ids is None
            else [self.entities[index] for index in env_ids]
        )
        for entity in entities:
            mass_row: list[float] = []
            inertia_row: list[np.ndarray] = []
            com_row: list[np.ndarray] = []
            for link_name in self.link_names:
                attr = self._entity_link_properties(entity, link_name)
                mass_row.append(float(attr.mass))
                inertia_row.append(np.asarray(attr.inertia, dtype=np.float32))
                com_row.append(
                    np.concatenate(
                        (
                            np.asarray(attr.com_position, dtype=np.float32),
                            quat_wxyz_to_xyzw(
                                np.asarray(attr.com_quaternion, dtype=np.float32)
                            ),
                        )
                    )
                )
            masses.append(mass_row)
            inertias.append(inertia_row)
            com_poses.append(com_row)

        values = (
            torch.as_tensor(
                np.asarray(masses, dtype=np.float32).reshape(
                    len(entities), self.num_links
                ),
                dtype=torch.float32,
                device=self.device,
            ),
            torch.as_tensor(
                np.asarray(inertias, dtype=np.float32).reshape(
                    len(entities), self.num_links, 3
                ),
                dtype=torch.float32,
                device=self.device,
            ),
            torch.as_tensor(
                np.asarray(com_poses, dtype=np.float32).reshape(
                    len(entities), self.num_links, 7
                ),
                dtype=torch.float32,
                device=self.device,
            ),
        )
        buffers = self._mass, self._inertia, self._com_pose
        for buffer, value in zip(buffers, values):
            if env_ids is None:
                buffer.copy_(value)
            else:
                buffer[env_ids] = value
        return buffers if env_ids is None else values

    @property
    def mass(self) -> torch.Tensor:
        """Current link masses with shape ``(N, num_links)``."""
        return self.read_physical_properties()[0]

    @property
    def inertia(self) -> torch.Tensor:
        """Current link inertia diagonals with shape ``(N, num_links, 3)``."""
        return self.read_physical_properties()[1]

    @property
    def com_pose(self) -> torch.Tensor:
        """Current local link COM poses as ``xyz + xyzw`` tensors."""
        return self.read_physical_properties()[2]

    @property
    def default_physical_properties_initialized(self) -> bool:
        """Whether initialization-time link mass properties are available."""
        return (
            self._default_mass is not None
            and self._default_inertia is not None
            and self._default_com_pose is not None
        )

    @property
    def default_mass(self) -> torch.Tensor:
        """Initialization-time link masses with shape ``(N, num_links)``."""
        if self._default_mass is None:
            raise RuntimeError("Default articulation link masses are unavailable.")
        return self._default_mass

    @property
    def default_inertia(self) -> torch.Tensor:
        """Initialization-time link inertia diagonals."""
        if self._default_inertia is None:
            raise RuntimeError("Default articulation link inertias are unavailable.")
        return self._default_inertia

    @property
    def default_com_pose(self) -> torch.Tensor:
        """Initialization-time local link COM poses in ``xyz + xyzw`` order."""
        if self._default_com_pose is None:
            raise RuntimeError("Default articulation link COM poses are unavailable.")
        return self._default_com_pose

    def capture_default_physical_properties(
        self,
        *,
        mass: torch.Tensor,
        inertia: torch.Tensor,
        com_pose: torch.Tensor,
    ) -> None:
        """Capture backend-resolved link mass properties exactly once."""
        expected_shapes = {
            "mass": (self.num_instances, self.num_links),
            "inertia": (self.num_instances, self.num_links, 3),
            "com_pose": (self.num_instances, self.num_links, 7),
        }
        values = {"mass": mass, "inertia": inertia, "com_pose": com_pose}
        for name, value in values.items():
            if tuple(value.shape) != expected_shapes[name]:
                raise ValueError(
                    f"Expected {name} shape {expected_shapes[name]}, "
                    f"got {tuple(value.shape)}."
                )
        if self.default_physical_properties_initialized:
            raise RuntimeError(
                "Default articulation link mass properties are already captured."
            )

        self._default_mass = mass.to(self.device, dtype=torch.float32).clone()
        self._default_inertia = inertia.to(self.device, dtype=torch.float32).clone()
        self._default_com_pose = com_pose.to(self.device, dtype=torch.float32).clone()

    def _read_joint_property(self, field_name: str) -> torch.Tensor:
        values = torch.empty(
            (self.num_instances, self.dof),
            dtype=torch.float32,
            device=self.device,
        )
        self.articulation_view.fetch_joint_properties(**{field_name: values})
        return values

    @property
    def joint_stiffness(self) -> torch.Tensor:
        """Get the joint stiffness of the articulation.

        Returns:
            torch.Tensor: The joint stiffness of the articulation with shape (N, dof).
        """
        return self._read_joint_property("stiffness")

    @property
    def joint_damping(self) -> torch.Tensor:
        """Get the joint damping of the articulation.

        Returns:
            torch.Tensor: The joint damping of the articulation with shape (N, dof).
        """
        return self._read_joint_property("damping")

    @property
    def joint_friction(self) -> torch.Tensor:
        """Get the joint friction of the articulation.

        Returns:
            torch.Tensor: The joint friction of the articulation with shape (N, dof).
        """
        return self._read_joint_property("friction")

    @property
    def joint_armature(self) -> torch.Tensor:
        """Get the joint armature of the articulation.

        Returns:
            torch.Tensor: The joint armature of the articulation with shape (N, dof).
        """
        return self._read_joint_property("armature")

    @property
    def qpos_limits(self) -> torch.Tensor:
        """Get the joint position limits of the articulation.

        Returns:
            torch.Tensor: The joint position limits of the articulation with shape (N, dof, 2).
        """
        return self._qpos_limits

    @property
    def qvel_limits(self) -> torch.Tensor:
        """Get the joint velocity limits of the articulation.

        Returns:
            torch.Tensor: The joint velocity limits of the articulation with shape (N, dof).
        """
        return self._qvel_limits

    @property
    def qf_limits(self) -> torch.Tensor:
        """Get the joint effort limits of the articulation.

        Returns:
            torch.Tensor: The joint effort limits of the articulation with shape (N, dof).
        """
        return self._qf_limits

    @cached_property
    def link_vert_face(self) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """Get the vertices and faces of all links in the articulation.

        Returns:
            Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
                - key (str): The name of the link.
                - vertices (torch.Tensor): The vertices of the specified link with shape (V, 3).
                - faces (torch.Tensor): The faces of the specified link with shape (F, 3).
        """
        link_vert_face = dict()
        for link_name in self.link_names:
            verts, faces = self._entity_link_vert_face(self.entities[0], link_name)
            vertices_tensor = torch.as_tensor(
                verts, dtype=torch.float32, device=self.device
            )
            faces_tensor = torch.as_tensor(faces, dtype=torch.int32, device=self.device)
            link_vert_face[link_name] = (vertices_tensor, faces_tensor)
        return link_vert_face

    def _entity_link_vert_face(
        self,
        entity: object,
        link_name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read complete link geometry through the active backend boundary."""
        return get_link_vert_face(
            entity,
            link_name,
            is_newton=self.is_newton_backend,
        )


class Articulation(BatchEntity):
    """Articulation represents a batch of articulations in the simulation.

    An articulation is a collection of rigid bodies connected by joints. The joints can be either
    fixed or actuated. The joints can be of different types, such as revolute or prismatic.

    For fixed-base articulation, it can be a robot arm, door, etc.
    For floating-base articulation, it can be a humanoid, drawer, etc.

    Args:
        cfg: Configuration for the articulation.
        device: Device to use (CPU or CUDA).
    """

    def __init__(
        self,
        cfg: ArticulationCfg,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        """Create an unregistered articulation facade.

        ``SpawnScene`` owns the replicated instance count and the finalized
        ``Scene``. It injects them at declaration and binding time instead of
        exposing either lifecycle dependency through this constructor.
        """
        self._newton_mimic_compliance_configured = False
        self._prepared_default_root_topology_revision = -1
        self._prepared_mimic_compliance_topology_revision = -1
        self.cfg = deepcopy(cfg)
        self.uid = self.cfg.uid
        self.device = device
        self._entities: list[SpawnedArticulation] = []
        self._declared_num_instances: int | None = None
        self._spawn_result: Scene | None = None
        self._world = None
        self._ps = None
        self._data: ArticulationData | None = None
        self._all_indices = torch.empty(0, dtype=torch.int32)
        self._visual_material: List[Dict[str, VisualMaterialInst]] = []
        self.is_shared_visual_material = False
        self._has_collision_visible_node_dict: dict[str, bool] = {}

    def _initialize_spawn_declaration(self, num_instances: int) -> None:
        """Initialize instance-dependent declaration state from ``SpawnScene``."""
        if num_instances <= 0:
            raise ValueError("A declared Articulation requires num_instances > 0.")
        if self._declared_num_instances is not None:
            if self._declared_num_instances != num_instances:
                raise RuntimeError(
                    f"Articulation {self.uid!r} is already declared for "
                    f"{self._declared_num_instances} instances."
                )
            return

        self._declared_num_instances = num_instances
        self._all_indices = torch.arange(num_instances, dtype=torch.int32)
        self._visual_material = [{} for _ in range(num_instances)]

    def _require_declared_num_instances(self) -> int:
        """Return the Spawn-provided instance count or raise a lifecycle error."""
        if self._declared_num_instances is None:
            raise RuntimeError(
                f"Articulation {self.uid!r} must be registered through SpawnScene "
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
        entities: Sequence[SpawnedArticulation],
    ) -> None:
        """Store handles and expose metadata without initializing Batch data.

        This pre-finalize step supports eager Default loading and only reads
        articulation metadata. ``bind_spawn()`` performs result-dependent
        Batch/Data initialization after finalization.
        """
        handles = list(entities)
        expected = self._require_declared_num_instances()
        if len(handles) != expected:
            raise ValueError(
                f"Articulation {self.uid!r} expected "
                f"{expected} Spawn handles, got {len(handles)}."
            )
        self._entities = handles
        self._mimic_info = self._state_mimic_info()
        self.active_joint_ids = [
            index for index in range(self.dof) if index not in self.mimic_ids
        ]

    def _clear_spawn_cached_properties(self) -> None:
        """Drop metadata cached against declaration-time handles."""
        for name in (
            "dof",
            "active_dof",
            "num_links",
            "link_names",
            "user_ids",
            "root_link_name",
            "joint_names",
            "active_joint_names",
            "all_joint_names",
        ):
            self.__dict__.pop(name, None)

    def _initialize_spawn_bound(self, result: Scene) -> None:
        """Create result-dependent runtime state on this declared facade."""
        if not isinstance(result, Scene):
            raise TypeError(
                "Articulation binding requires a finalized DexSim Scene; use "
                "SimulationManager.prepare()."
            )

        entities = list(self._entities)
        expected = self._require_declared_num_instances()
        if len(entities) != expected:
            raise ValueError(
                f"Articulation {self.uid!r} expected {expected} Spawn handles, "
                f"got {len(entities)}."
            )

        cfg = deepcopy(self.cfg)
        self._clear_spawn_cached_properties()
        self._newton_mimic_compliance_configured = False
        self._spawn_result = result
        self._world = result.world
        self._ps = None
        self.cfg = cfg
        self._entities = entities
        self._all_indices = torch.arange(len(entities), dtype=torch.int32)
        self._data = ArticulationData(
            entities=entities,
            scene=result,
            device=self.device,
        )

        if self.cfg.init_qpos is None:
            self.cfg.init_qpos = torch.zeros(self.dof, dtype=torch.float32)
        if getattr(self.cfg, "init_qpos_joint_names", None) is not None:
            qpos = torch.as_tensor(self.cfg.init_qpos, dtype=torch.float32)
            self.cfg.init_qpos = self._source_qpos_to_state_order(qpos).tolist()
            self.cfg.init_qpos_joint_names = self.joint_names

        self._capture_default_physical_properties()
        self.default_joint_stiffness = self._data.joint_stiffness.clone()
        self.default_joint_damping = self._data.joint_damping.clone()
        self.default_joint_friction = self._data.joint_friction.clone()
        self.default_joint_armature = self._data.joint_armature.clone()
        self.default_joint_max_effort = self._data.qf_limits.clone()
        self.default_joint_max_velocity = self._data.qvel_limits.clone()

        source_path = _asset_file_path(self.cfg)
        is_usd_source = (
            str(source_path).lower().endswith((".usd", ".usda", ".usdc", ".usdz"))
        )
        self.pk_chain = None
        if self.cfg.build_pk_chain:
            if is_usd_source:
                self.pk_chain = _build_pk_chain(entities[0], device=self.device)
            else:
                self.pk_chain = create_pk_chain(
                    urdf_path=source_path, device=self.device
                )

        self._visual_material = [{} for _ in range(len(entities))]
        self.is_shared_visual_material = False
        self._mimic_info = self._state_mimic_info()
        self.active_joint_ids = [i for i in range(self.dof) if i not in self.mimic_ids]

        super().__init__(cfg, entities, self.device)
        self._initialize_existing_visual_material()
        self._has_collision_visible_node_dict = {
            link_name: False for link_name in self.link_names
        }
        self._initialize_spawn_bound_extension()

    def _initialize_spawn_bound_extension(self) -> None:
        """Initialize subclass state after the Scene batch becomes available."""

    def bind_existing(
        self,
        result: Scene,
        entities: Sequence[SpawnedArticulation],
    ) -> None:
        """Bind this facade to articulations another owner already finalized.

        Use it for a World that no ``SimulationManager`` owns, such as a DexSim
        Runtime session. Unlike :meth:`bind_spawn`, none of the configuration's
        spawn-time settings (drives, root properties, initial joint state,
        mimic compliance, materials) are applied: the articulations keep the
        state their owner gave them. ``cfg`` supplies control parts and
        solvers; when it names no asset file (configurations assembled at spawn
        time), the URDF the owner loaded is used for kinematics.

        Args:
            result: Finalized Scene that owns ``entities``.
            entities: Articulation handles, one per instance.
        """
        if _asset_file_path(self.cfg) is None:
            self.cfg.fpath = entities[0].desc.urdf_path
        self._initialize_spawn_declaration(len(entities))
        self.attach_spawn_handles(entities)
        self._initialize_spawn_bound(result)

    def bind_spawn(
        self,
        result: Scene,
    ) -> None:
        """Initialize this declared facade from Spawn articulation handles."""
        with self._spawn_binding(result):
            finalize_articulation_spawn(self, result)

    @contextmanager
    def _spawn_binding(self, result: Scene) -> Iterator[None]:
        """Keep declarations retryable until initial state publication succeeds."""
        if self.is_spawn_bound:
            raise RuntimeError(f"Articulation {self.uid!r} is already Spawn-bound.")
        if not self.is_declared:
            raise RuntimeError(
                f"Articulation {self.uid!r} was not created as a Spawn declaration."
            )

        declared_state = self.__dict__.copy()
        try:
            self._initialize_spawn_bound(result)
            self._apply_spawn_config()
            yield
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(declared_state)
            raise

    def _apply_spawn_config(self) -> None:
        """Apply configuration that requires finalized backend resources.

        Link physics and joint-drive regex selection is resolved by
        EmbodiChain against the source descriptor before finalization. Default
        articulation-root properties are normally handled by the pre-runtime
        hook; calling it here keeps direct facade binding safe. Render
        operations also require materialized native resources.
        """
        spawn_result = getattr(self, "_spawn_result", None)
        self._prepare_spawn_runtime_config(spawn_result)
        root_props = getattr(self.cfg, "root_props", None)
        stabilize = getattr(root_props, "newton_mimic_stabilizer", False)
        solref = getattr(root_props, "newton_mimic_solref", None)
        solimp = getattr(root_props, "newton_mimic_solimp", None)
        self._newton_mimic_compliance_configured = False
        if stabilize or solref is not None or solimp is not None:
            configured = _configure_newton_mimic_compliance(
                result=spawn_result,
                entities=self._entities,
                state_joint_names=self._state_joint_names(),
                mimic_ids=self.mimic_ids,
                mimic_parents=self.mimic_parents,
                stabilize=stabilize,
                solref=solref,
                solimp=solimp,
            )
            self._newton_mimic_compliance_configured = stabilize and configured

        if not self.cfg.compute_uv:
            return

        for entity in self._entities:
            for link_name in self.link_names:
                render_body = entity.get_render_body(link_name)
                if render_body is not None:
                    render_body.set_projective_uv()

    def _prepare_spawn_runtime_config(self, result: Scene | None) -> None:
        """Apply Default root properties and mimic compliance before runtime setup.

        The Default backend snapshots articulation solver iteration counts when
        its GPU runtime is initialized. Applying these values only during facade
        binding is too late because ``World.init_gpu_physics()`` has already
        performed its warm-up steps. CPU simulation accepts the late write,
        which otherwise makes identical hand mimic constraints substantially
        softer on CUDA.
        """
        root_props = getattr(self.cfg, "root_props", None)
        self._prepared_default_root_topology_revision = (
            prepare_default_spawn_runtime_config(
                result,
                self._entities,
                root_props,
                self._prepared_default_root_topology_revision,
            )
        )
        compliance = getattr(self.cfg, "mimic_compliance", None)
        if result is None or compliance is None:
            return

        revision = int(result.topology_revision)
        if self._prepared_mimic_compliance_topology_revision == revision:
            return

        settings = _mimic_compliance_from_dict(compliance)
        if not settings:
            return

        require_mimic_compliance_backend(result.backend)
        apply_mimic_compliance(self.uid, enumerate(self._entities), settings)
        self._prepared_mimic_compliance_topology_revision = revision

    def __str__(self) -> str:
        if self.is_declared:
            parent_str = (
                f"{self.__class__}: declared {self.num_instances} Spawn "
                f"articulations | uid: {self.uid} | device: {self.device}"
            )
            return parent_str
        parent_str = super().__str__()
        return parent_str + f" | dof: {self.dof} | num_links: {self.num_links}"

    @cached_property
    def dof(self) -> int:
        """Get the degree of freedom of the articulation.

        Returns:
            int: The degree of freedom of the articulation.
        """
        if self._data is not None:
            return self._data.dof
        return self._entities[0].get_dof()

    @cached_property
    def active_dof(self) -> int:
        """Get the number of active degrees of freedom of the articulation.

        Returns:
            int: The number of active degrees of freedom of the articulation.
        """
        return len(self.active_joint_ids)

    @cached_property
    def num_links(self) -> int:
        """Get the number of links in the articulation.

        Returns:
            int: The number of links in the articulation.
        """
        if self._data is not None:
            return self._data.num_links
        return len(self._entities[0].get_link_names())

    @cached_property
    def link_names(self) -> List[str]:
        """Get the names of the links in the articulation.

        Returns:
            List[str]: The names of the links in the articulation.
        """
        if self._data is not None:
            return self._data.link_names
        return self._entities[0].get_link_names()

    @cached_property
    def user_ids(self) -> torch.Tensor:
        """Get the user-defined IDs of the articulation.

        Note:
            The return tensor has shape (num_instances, num_links), where each column corresponds to a link in the articulation.

        Returns:
            torch.Tensor: The user-defined IDs of the articulation with shape (num_instances, num_links).
        """
        user_ids = torch.zeros(
            (self.num_instances, self.num_links), dtype=torch.int32, device=self.device
        )
        for i, entity in enumerate(self._entities):
            for j, link_name in enumerate(self.link_names):
                user_ids[i, j] = entity.get_user_ids(link_name)[0]
        return user_ids

    @cached_property
    def root_link_name(self) -> str:
        """Get the name of the root link of the articulation.

        Returns:
            str: The name of the root link.
        """
        return self._entities[0].get_root_link_name()

    @cached_property
    def joint_names(self) -> List[str]:
        """Get active joint names in public qpos-buffer order.

        Returns:
            List[str]: Active joint names aligned with qpos, qvel, and qf.
        """
        if getattr(self, "_data", None) is not None:
            return list(self._data.articulation_view.joint_names)
        return self._state_joint_names()

    def _state_joint_names(self) -> List[str]:
        """Return active joint names in the backing qpos-buffer order.

        The Scene's Newton batch layout may differ from its source articulation
        order.  Joint IDs sent to the batch must therefore use the layout
        order. :attr:`joint_names` exposes this same order; query the Spawn
        handle directly only for source-topology resolution.
        """
        if not self._entities:
            return []
        return get_state_joint_names(self._entities[0])

    def _source_qpos_to_state_order(self, qpos: torch.Tensor) -> torch.Tensor:
        """Map source-ordered or named initial qpos into runtime state order."""
        return map_source_qpos_to_state_order(
            self._entities[0],
            qpos,
            is_spawn_bound=self.is_spawn_bound,
            joint_names=getattr(self.cfg, "init_qpos_joint_names", None),
        )

    def _state_mimic_info(self) -> _MimicInfo:
        """Map source-articulation mimic indices to state-buffer indices."""
        mimic_ids, parent_ids, multipliers, offsets = read_state_mimic_info(
            self._entities[0]
        )
        return _MimicInfo(
            mimic_id=mimic_ids,
            mimic_parent=parent_ids,
            mimic_multiplier=multipliers,
            mimic_offset=offsets,
        )

    def _project_mimic_qpos(self, qpos: torch.Tensor) -> torch.Tensor:
        """Return qpos with every mimic child projected from its parent."""
        if not self.mimic_ids:
            return qpos
        return _project_mimic_positions(
            qpos,
            self.mimic_ids,
            self.mimic_parents,
            self.mimic_multipliers,
            self.mimic_offsets,
        )

    def _stabilize_newton_mimic_target_write(
        self,
        values: torch.Tensor,
        env_ids: torch.Tensor,
        joint_ids: torch.Tensor,
        *,
        velocity: bool,
        clamp_target_qpos: bool = True,
    ) -> None:
        """Update weak follower-drive targets for written mimic leaders.

        The native Newton equality remains the physical coupling. This only
        keeps its low-gain follower stabilizer pointed at the same commanded
        relation; it never copies measured qpos or qvel into follower state.
        """
        _stabilize_newton_mimic_target_write(
            configured=self._newton_mimic_compliance_configured,
            values=values,
            env_ids=env_ids,
            joint_ids=joint_ids,
            velocity=velocity,
            clamp_target_qpos=clamp_target_qpos,
            mimic_ids=self.mimic_ids,
            mimic_parents=self.mimic_parents,
            mimic_multipliers=self.mimic_multipliers,
            mimic_offsets=self.mimic_offsets,
            qpos_limits=self.body_data.qpos_limits,
            qvel_limits=self.body_data.qvel_limits,
            articulation_view=self._data.articulation_view,
            device=self.device,
        )

    @cached_property
    def active_joint_names(self) -> List[str]:
        """Get the names of the active joints in the articulation.

        Returns:
            List[str]: The names of the active joints in the articulation.
        """
        state_joint_names = self._state_joint_names()
        return [state_joint_names[i] for i in self.active_joint_ids]

    @cached_property
    def all_joint_names(self) -> List[str]:
        """Get the names of the joints in the articulation.

        Returns:
            List[str]: The names of the joints in the articulation.
        """
        return self._entities[0].get_joint_names()

    def get_joint_type(self, joint_name: str) -> str:
        """Return the normalized backend-neutral type of one joint.

        The native joint descriptor is resolved through the active backend
        adapter and is not exposed to callers.  Returned values are lowercase
        names such as ``"fixed"``, ``"revolute"``, or ``"prismatic"``.

        Args:
            joint_name: Name of the joint to query.

        Returns:
            The normalized lowercase joint type.

        Raises:
            TypeError: If ``joint_name`` is not a non-empty string.
            ValueError: If the joint is unknown or has no type descriptor.
        """
        if (
            type(joint_name) is not str
            or not joint_name
            or joint_name != joint_name.strip()
        ):
            raise TypeError("joint_name must be a non-empty joint name.")
        if joint_name not in self.all_joint_names:
            raise ValueError(
                f"Unknown articulation joint {joint_name!r}. Available joints: "
                f"{list(self.all_joint_names)!r}."
            )

        descriptor = get_joint_descriptor(
            self._entities[0],
            joint_name,
            is_newton=getattr(getattr(self, "_data", None), "is_newton_backend", False),
        )
        joint_type = getattr(descriptor, "joint_type", None)
        if joint_type is None:
            raise ValueError(f"Joint {joint_name!r} has no joint type descriptor.")
        return str(getattr(joint_type, "name", joint_type)).lower()

    def get_parent_joint_chain(
        self,
        link_name: str,
    ) -> tuple[ArticulationJointKinematics, ...]:
        """Return the joints from a link toward the articulation root.

        The immediate parent joint is first. Backend-native joint-info values
        or Newton's backend-neutral joint descriptors are copied into
        :class:`ArticulationJointKinematics`, keeping callers independent of
        DexSim objects and the private entity collection.

        Args:
            link_name: Link whose parent chain should be queried.

        Returns:
            Parent-joint chain ordered from the requested link toward the root.

        Raises:
            TypeError: If ``link_name`` is not a string.
            ValueError: If the link is unknown, native topology is incomplete,
                multiple joints own one child link, or the chain contains a
                cycle.
        """
        if type(link_name) is not str:
            raise TypeError("link_name must be a string.")
        if not link_name or link_name != link_name.strip():
            raise ValueError("link_name must be a non-empty link name.")
        if link_name not in self.link_names:
            raise ValueError(
                f"Unknown articulation link {link_name!r}. Available links: "
                f"{list(self.link_names)}."
            )

        entity = self._entities[0]
        joints_by_child: dict[str, ArticulationJointKinematics] = {}
        for joint_name in entity.get_joint_names():
            native = get_joint_descriptor(
                entity,
                joint_name,
                is_newton=getattr(self._data, "is_newton_backend", False),
            )
            native_joint_type = getattr(
                native.joint_type,
                "name",
                native.joint_type,
            )
            lower_limit = getattr(native, "lower_limit", None)
            upper_limit = getattr(native, "upper_limit", None)
            if lower_limit is None or upper_limit is None:
                joint_limits = None
            else:
                lower_values = np.asarray(lower_limit, dtype=np.float32).reshape(-1)
                upper_values = np.asarray(upper_limit, dtype=np.float32).reshape(-1)
                if lower_values.size != 1 or upper_values.size != 1:
                    raise ValueError(
                        "Articulation topology requires scalar limits for "
                        f"joint {joint_name!r}; got lower shape "
                        f"{tuple(lower_values.shape)} and upper shape "
                        f"{tuple(upper_values.shape)}."
                    )
                joint_limits = (float(lower_values[0]), float(upper_values[0]))
            joint = ArticulationJointKinematics(
                name=native.name,
                joint_type=str(native_joint_type),
                parent_link_name=native.parent_link_name,
                child_link_name=native.child_link_name,
                origin_pose=torch.as_tensor(native.origin_pose),
                axis=torch.as_tensor(native.axis),
                joint_limits=joint_limits,
            )
            if joint.child_link_name in joints_by_child:
                raise ValueError(
                    "Articulation topology contains multiple parent joints for "
                    f"child link {joint.child_link_name!r}."
                )
            joints_by_child[joint.child_link_name] = joint

        chain: list[ArticulationJointKinematics] = []
        current_link = link_name
        visited_links: set[str] = set()
        while current_link in joints_by_child:
            if current_link in visited_links:
                raise ValueError(
                    f"Articulation parent chain for {link_name!r} contains a cycle."
                )
            visited_links.add(current_link)
            joint = joints_by_child[current_link]
            chain.append(joint)
            current_link = joint.parent_link_name
        return tuple(chain)

    @property
    def body_data(self) -> ArticulationData:
        """Get the rigid body data manager for this rigid object.

        Returns:
            RigidBodyData: The rigid body data manager.
        """
        return self._data

    @property
    def default_link_masses(self) -> torch.Tensor:
        """Initialization-time link masses retained for compatibility."""
        return self.body_data.default_mass

    def _capture_default_physical_properties(self) -> None:
        """Capture materialized link mass properties as reset defaults."""
        if self._data.default_physical_properties_initialized:
            return
        mass, inertia, com_pose = self._data.read_physical_properties()
        self._data.capture_default_physical_properties(
            mass=mass,
            inertia=inertia,
            com_pose=com_pose,
        )

    def _resolve_link_names(
        self, link_names: str | Sequence[str] | None
    ) -> tuple[list[str], torch.Tensor]:
        """Validate link names and return their public data-column indices."""
        names = (
            list(self.link_names)
            if link_names is None
            else [link_names] if isinstance(link_names, str) else list(link_names)
        )
        unknown = [name for name in names if name not in self.link_names]
        if unknown:
            raise ValueError(
                f"Unknown articulation links {unknown}; available links: "
                f"{self.link_names}."
            )
        indices = torch.as_tensor(
            [self.link_names.index(name) for name in names],
            dtype=torch.long,
            device=self.device,
        )
        return names, indices

    def _restore_default_physical_properties(
        self, env_ids: Sequence[int] | torch.Tensor
    ) -> None:
        """Restore initialization-time link mass properties for selected rows."""
        if not self._data.default_physical_properties_initialized or len(env_ids) == 0:
            return

        env_index = self._resolve_env_ids(env_ids)
        env_list = env_index.detach().cpu().tolist()
        default_mass = self._data.default_mass[env_index]
        default_inertia = self._data.default_inertia[env_index]
        default_com_pose = self._data.default_com_pose[env_index]
        if self._data.is_newton_backend:
            current = (
                value[env_index] for value in self._data.read_physical_properties()
            )
        else:
            current = self._data.read_physical_properties(env_list)
        current_mass, current_inertia, current_com_pose = current

        mass_changed = not torch.allclose(current_mass, default_mass)
        inertia_changed = not torch.allclose(current_inertia, default_inertia)
        if mass_changed:
            self.set_mass(default_mass, link_names=self.link_names, env_ids=env_list)
        if (
            mass_changed
            or inertia_changed
            or not torch.allclose(current_com_pose, default_com_pose)
        ):
            # Restore the saved pair together: a matrix write can reorder its
            # principal axes, so an intervening read cannot supply the old frame.
            if not self.is_spawn_bound:
                self.set_inertia(
                    default_inertia, link_names=self.link_names, env_ids=env_list
                )
            self._apply_com_pose(
                default_com_pose, default_inertia, env_list, list(self.link_names)
            )

    @property
    def root_state(self) -> torch.Tensor:
        """Get the root state of the articulation.

        Returns:
            torch.Tensor: The root state of the articulation with shape (N, 13).
        """
        root_pose = self.body_data.root_pose
        root_lin_vel = self.body_data.root_lin_vel
        root_ang_vel = self.body_data.root_ang_vel
        return torch.cat((root_pose, root_lin_vel, root_ang_vel), dim=-1)

    @property
    def body_state(self) -> torch.Tensor:
        """Get the body state of the articulation.

        Returns:
            torch.Tensor: The body state of the articulation with shape (N, num_links, 13).
        """
        body_pose = self.body_data.body_link_pose
        body_vel = self.body_data.body_link_vel
        return torch.cat((body_pose, body_vel), dim=-1)

    @property
    def mimic_ids(self) -> List[int | None]:
        """Get the mimic joint ids for the articulation.

        Returns:
            List[int | None]: The mimic joint ids.
        """
        return self._mimic_info.mimic_id.tolist()

    @property
    def mimic_parents(self) -> List[int | None]:
        """Get the mimic joint parent ids for the articulation.

        Returns:
            List[int | None]: The mimic joint parent ids.
        """
        return self._mimic_info.mimic_parent.tolist()

    @property
    def mimic_multipliers(self) -> List[float]:
        """Get the mimic joint multipliers for the articulation.

        Returns:
            List[float]: The mimic joint multipliers.
        """
        return self._mimic_info.mimic_multiplier.tolist()

    @property
    def mimic_offsets(self) -> List[float]:
        """Get the mimic joint offsets for the articulation.

        Returns:
            List[float]: The mimic joint offsets.
        """
        return self._mimic_info.mimic_offset.tolist()

    def set_mimic_compliance(
        self,
        natural_frequency: float,
        damping_ratio: float,
        joint_names: str | Sequence[str],
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Set the compliance of the selected mimic masters on DexSim Default.

        Zero for both parameters requests hard coupling. Each master's authored
        follower multipliers and offsets are preserved. Call after scene
        preparation. Runtime writes are applied to the current native
        articulations. Declared :attr:`ArticulationCfg.mimic_compliance`
        settings are reapplied at the next topology revision.

        Args:
            natural_frequency: Finite, nonnegative native natural frequency.
            damping_ratio: Finite, nonnegative native damping ratio.
            joint_names: Exact name or names of active joints that drive mimic
                followers.
            env_ids: Environment indices. None selects all environments.

        Raises:
            NotImplementedError: If the backend does not support these parameters.
            ValueError: If a name does not identify a mimic master, a compliance
                parameter is outside its supported range, or env_ids is not flat.
            TypeError: If a parameter or environment index has an invalid type.
            IndexError: If an environment index is out of range.
            RuntimeError: If the articulation is unprepared or DexSim reports
                a write failure. Earlier successful writes may already be applied.
        """
        if self._spawn_result is None:
            raise RuntimeError("Prepare the scene before setting mimic compliance.")
        require_mimic_compliance_backend(self._spawn_result.backend)
        compliance = MimicComplianceCfg(natural_frequency, damping_ratio)
        names = [joint_names] if isinstance(joint_names, str) else list(joint_names)

        if env_ids is None:
            indices = range(self.num_instances)
        else:
            if isinstance(env_ids, torch.Tensor) and env_ids.ndim != 1:
                raise ValueError("env_ids must be one-dimensional.")
            indices = env_ids.tolist() if isinstance(env_ids, torch.Tensor) else env_ids
            for index in indices:
                if isinstance(index, bool) or not isinstance(index, Integral):
                    raise TypeError("env_ids must contain integer indices.")
                if not 0 <= index < self.num_instances:
                    raise IndexError(
                        f"Articulation environment index {index} is out of range."
                    )

        apply_mimic_compliance(
            self.uid,
            ((index, self._entities[index]) for index in dict.fromkeys(indices)),
            dict.fromkeys(names, compliance),
        )

    def _set_default_collision_filter(self) -> None:
        collision_filter_data = torch.zeros(
            size=(self.num_instances, 4), dtype=torch.int32
        )
        for i in range(self.num_instances):
            collision_filter_data[i, 0] = i
            collision_filter_data[i, 1] = 1
        self.set_collision_filter(collision_filter_data)

    def _resolve_env_ids(
        self, env_ids: Sequence[int] | torch.Tensor | None
    ) -> torch.Tensor:
        """Resolve environment ids to a device tensor."""
        if env_ids is None:
            return torch.arange(
                self.num_instances, dtype=torch.long, device=self.device
            )
        if isinstance(env_ids, torch.Tensor):
            return env_ids.to(device=self.device, dtype=torch.long)
        return torch.as_tensor(env_ids, dtype=torch.long, device=self.device)

    def _resolve_joint_ids(
        self, joint_ids: Sequence[int] | torch.Tensor | None
    ) -> torch.Tensor:
        """Resolve joint ids to a device tensor."""
        if joint_ids is None:
            return torch.arange(self.dof, dtype=torch.long, device=self.device)
        if isinstance(joint_ids, torch.Tensor):
            return joint_ids.to(device=self.device, dtype=torch.long)
        return torch.as_tensor(joint_ids, dtype=torch.long, device=self.device)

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

        filter_data_np = filter_data.cpu().numpy().astype(np.uint32)
        for i, env_idx in enumerate(local_env_ids):
            self._entities[env_idx].set_collision_filter_data(filter_data_np[i])

    def set_local_pose(
        self, pose: torch.Tensor, env_ids: Sequence[int] | None = None
    ) -> None:
        """Set local pose of the articulation.

        The pose write does not advance physics or move other scene objects.

        Args:
            pose (torch.Tensor): The local pose of the articulation with shape (N, 7) or (N, 4, 4).
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids

        if len(local_env_ids) != len(pose):
            logger.log_error(
                f"Length of env_ids {len(local_env_ids)} does not match pose length {len(pose)}."
            )

        if pose.dim() == 2 and pose.shape[1] == 7:
            target_pose = pose.to(device=self.device, dtype=torch.float32)
        elif pose.dim() == 3 and pose.shape[1:] == (4, 4):
            target_pose = self._pose_vector(pose).to(
                device=self.device, dtype=torch.float32
            )
        else:
            logger.log_error(
                f"Invalid pose shape {pose.shape}. Expected (N, 7) or (N, 4, 4)."
            )
            return

        self._data.articulation_view.apply_root_pose(target_pose, local_env_ids)
        if self.device.type == "cpu" and not self._data.is_newton_backend:
            # Native CPU link-pose reads consume published render transforms.
            # A zero-duration update publishes them without stepping physics.
            self._world.update(0.0)

    def get_local_pose(self, to_matrix=False) -> torch.Tensor:
        """Get local pose (root link pose) of the articulation.

        Args:
            to_matrix (bool, optional): If True, return the pose as a 4x4 matrix. If False, return as (x, y, z, qx, qy, qz, qw). Defaults to False.

        Returns:
            torch.Tensor: The local pose of the articulation with shape (N, 7) or (N, 4, 4) depending on `to_matrix`.
        """
        pose = self.body_data.root_pose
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

    def get_link_collision_shapes(
        self, link_name: str, env_id: int = 0
    ) -> list[CollisionShapeDesc]:
        """Read actual physical collision geometry for one articulation link.

        Args:
            link_name: Asset-defined link identity.
            env_id: Physical environment row whose cooked shapes are requested.
        Returns:
            Owned link-local descriptors with native scale/approximation applied.
            Links without physical collision geometry return an empty list.
        Raises:
            ValueError: For an unknown link.
            IndexError: For an invalid environment row.
            RuntimeError: When the active backend cannot expose physical shapes.
        """
        from .backends import collision_shapes_from_articulation_link

        if link_name not in self.link_names:
            raise ValueError(f"Unknown articulation link {link_name!r}")
        if not 0 <= env_id < len(self._entities):
            raise IndexError("Articulation environment row is out of range")
        return collision_shapes_from_articulation_link(
            self._entities[env_id], link_name, object_uid=self.uid
        )

    def get_link_vert_face(self, link_name: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the vertices and faces of a specific link in the articulation.

        Args:
            link_name (str): The name of the link.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - vertices (torch.Tensor): The vertices of the specified link with shape (V, 3).
                - faces (torch.Tensor): The faces of the specified link with shape (F, 3).
        """
        if link_name not in self.link_names:
            logger.log_error(
                f"Link name {link_name} not found in {self.__class__.__name__}. Available links: {self.link_names}"
            )

        verts, faces = self.body_data.link_vert_face[link_name]
        return verts, faces

    def get_link_render_nodes(self, link_name: str) -> list[dexsim.engine.Node]:
        """Get a link's native render node for every articulation instance.

        This is the render-attachment boundary for cameras and other scene
        integrations. Returned nodes belong to this articulation and must not
        be used after the owning asset is destroyed.

        Args:
            link_name: Canonical link name, without backend clone suffixes.

        Returns:
            Render nodes ordered by environment index.

        Raises:
            ValueError: If the link is not part of this articulation.
            RuntimeError: If any instance is missing the link or its render node.
        """
        if link_name not in self.link_names:
            raise ValueError(f"Articulation {self.uid!r} has no link {link_name!r}.")

        nodes: list[dexsim.engine.Node] = []
        for env_idx, entity in enumerate(self._entities):
            if link_name not in entity.get_link_names():
                raise RuntimeError(
                    f"Articulation {self.uid!r} is missing link "
                    f"{link_name!r} in arena {env_idx}."
                )
            render_body = entity.get_render_body(link_name)
            node = None if render_body is None else render_body.render_node()
            if node is None:
                raise RuntimeError(
                    f"Articulation {self.uid!r} link {link_name!r} has "
                    f"no render node in arena {env_idx}."
                )
            nodes.append(node)
        return nodes

    def get_link_pose(
        self, link_name: str, env_ids: Sequence[int] | None = None, to_matrix=False
    ) -> torch.Tensor:
        """Get the pose of a specific link in the articulation.

        Args:
            link_name (str): The name of the link.
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.
            to_matrix (bool, optional): If True, return the pose as a 4x4 matrix. If False, return as (x, y, z, qx, qy, qz, qw). Defaults to False.

        Returns:
            torch.Tensor: The pose of the specified link with shape (N, 7) or (N, 4, 4) depending on `to_matrix`.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids

        if link_name not in self.link_names:
            logger.log_error(
                f"Link name {link_name} not found in {self.__class__.__name__}. Available links: {self.link_names}"
            )

        link_idx = self.link_names.index(link_name)
        if to_matrix:
            selected = scoped_link_matrices(self, link_name, local_env_ids)
            if selected is not None:
                return selected
        link_pose = self.body_data.body_link_pose[local_env_ids, link_idx, :]

        if to_matrix:
            xyz = link_pose[:, :3]
            mat = matrix_from_quat(link_pose[:, 3:7])
            link_pose = (
                torch.eye(4, dtype=torch.float32, device=self.device)
                .unsqueeze(0)
                .repeat(link_pose.shape[0], 1, 1)
            )
            link_pose[:, :3, 3] = xyz
            link_pose[:, :3, :3] = mat
        return link_pose

    def _sleep_snapshot(
        self,
        field: str,
        env_ids: Sequence[int] | torch.Tensor | None,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        from embodichain.lab.sim.common import _validated_env_ids

        data = self.body_data
        if data is None or not data.is_ready:
            raise RuntimeError("Prepare the articulation before querying sleeping.")
        view = data.articulation_view
        if not isinstance(view, SceneArticulationView):
            raise NotImplementedError(
                "Sleep queries require a Scene-backed articulation."
            )
        batch = view.batch
        if env_ids is not None:
            rows = _validated_env_ids(env_ids, self.num_instances)
            if not rows:
                return torch.empty(0, dtype=dtype, device=self.device)
            batch = batch.select(rows)
        result = torch.empty(len(batch), dtype=dtype, device=self.device)
        if getattr(batch, field)(result) < 0:
            raise RuntimeError(f"Articulation batch {field} failed.")
        return result

    def is_sleeping(
        self, env_ids: Sequence[int] | torch.Tensor | None = None
    ) -> torch.Tensor:
        """Query current sleep state in environment order.

        Args:
            env_ids: Unique environment indices, or all instances.

        Returns:
            A boolean per selected instance. On Newton, all movable trees must
            sleep. Static articulations and disabled sleeping return false.
        """
        return self._sleep_snapshot("fetch_sleeping", env_ids, torch.bool)

    def get_constraint_island(
        self, env_ids: Sequence[int] | torch.Tensor | None = None
    ) -> torch.Tensor:
        """Read current Newton MuJoCo constraint islands with sleeping enabled.

        Args:
            env_ids: Unique environment indices, or all instances.

        Returns:
            One int64 key per instance, valid only for this step and scene.
            A fully sleeping or static instance yields -1.

        Raises:
            RuntimeError: Sleeping is disabled or awake trees span multiple islands.
        """
        return self._sleep_snapshot("fetch_constraint_island", env_ids, torch.int64)

    def get_qpos(self, target: bool = False) -> torch.Tensor:
        """Get the current positions (qpos) or target positions (target_qpos) of the articulation.

        Args:
            target (bool): If True, gets target positions for simulation. If False, gets current positions.

        Returns:
            torch.Tensor: Joint positions with shape (N, dof), where N is the number of environments.
        """
        return self.body_data.qpos if not target else self.body_data.target_qpos

    def get_qpos_limits(
        self,
        joint_ids: Sequence[int] | torch.Tensor | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Get joint position limits for selected environments and joints.

        Args:
            joint_ids: Joint indices to query. If None, all joints are queried.
            env_ids: Environment indices to query. If None, all environments are
                queried.

        Returns:
            torch.Tensor: Joint position limits with shape (num_envs, num_joints, 2).
        """
        local_env_ids = self._resolve_env_ids(env_ids)
        local_joint_ids = self._resolve_joint_ids(joint_ids)
        return self.body_data.qpos_limits[local_env_ids][:, local_joint_ids, :]

    def _coerce_pair_limit_batch(
        self,
        values: torch.Tensor | np.ndarray,
        local_env_ids: torch.Tensor,
        local_joint_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize batched pair-valued limits to ``(num_envs, num_joints, 2)``."""
        values = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        if values.dim() == 2 and len(local_env_ids) == 1:
            values = values.unsqueeze(0)
        expected_shape = (len(local_env_ids), len(local_joint_ids), 2)
        if tuple(values.shape) != expected_shape:
            logger.log_error(
                f"Expected qpos limit shape {expected_shape}, got {tuple(values.shape)}."
            )
        return values

    def _coerce_scalar_limit_batch(
        self,
        values: torch.Tensor | np.ndarray,
        local_env_ids: torch.Tensor,
        local_joint_ids: torch.Tensor,
        limit_name: str,
    ) -> torch.Tensor:
        """Normalize batched scalar limits to ``(num_envs, num_joints)``."""
        values = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        if values.dim() == 1 and len(local_env_ids) == 1:
            values = values.unsqueeze(0)
        expected_shape = (len(local_env_ids), len(local_joint_ids))
        if tuple(values.shape) != expected_shape:
            logger.log_error(
                f"Expected {limit_name} shape {expected_shape}, got {tuple(values.shape)}."
            )
        return values

    def set_qpos_limits(
        self,
        qpos_limits: torch.Tensor,
        joint_ids: Sequence[int] | torch.Tensor | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Set joint position limits for selected environments and joints.

        Args:
            qpos_limits: Joint position limits with shape (num_envs, num_joints, 2).
                When a single environment is selected, a (num_joints, 2) tensor is also accepted.
            joint_ids: Joint indices to update. If None, all joints are updated.
            env_ids: Environment indices to update. If None, all environments are updated.
        """
        local_env_ids = self._resolve_env_ids(env_ids)
        local_joint_ids = self._resolve_joint_ids(joint_ids)
        qpos_limits = self._coerce_pair_limit_batch(
            qpos_limits, local_env_ids, local_joint_ids
        )
        joint_ids_np = (
            local_joint_ids.detach().cpu().numpy().astype(np.int32, copy=False)
        )

        failed_envs = []
        for i, env_idx in enumerate(local_env_ids.detach().cpu().tolist()):
            result = self._entities[env_idx].set_joint_position_limits(
                qpos_limits[i].detach().cpu().numpy(),
                joint_ids_np,
            )
            if result == -1:
                failed_envs.append(env_idx)
                continue
            self.body_data.qpos_limits[env_idx, local_joint_ids, :] = qpos_limits[i]

        if failed_envs:
            logger.log_error(
                f"set_joint_position_limits failed for envs {failed_envs} and joint_ids {joint_ids_np.tolist()}."
            )

    def set_qvel_limits(
        self,
        qvel_limits: torch.Tensor,
        joint_ids: Sequence[int] | torch.Tensor | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Set joint velocity limits for selected environments and joints.

        Live velocity limits require support from the active solver. Current
        DexSim MuJoCo solvers reject these edits.

        Args:
            qvel_limits: Joint velocity limits with shape (num_envs, num_joints).
                When a single environment is selected, a (num_joints,) tensor is also accepted.
            joint_ids: Joint indices to update. If None, all joints are updated.
            env_ids: Environment indices to update. If None, all environments are updated.
        """
        local_env_ids = self._resolve_env_ids(env_ids)
        local_joint_ids = self._resolve_joint_ids(joint_ids)
        qvel_limits = self._coerce_scalar_limit_batch(
            qvel_limits, local_env_ids, local_joint_ids, "qvel limit"
        )
        joint_ids_np = (
            local_joint_ids.detach().cpu().numpy().astype(np.int32, copy=False)
        )

        failed_envs = []
        for i, env_idx in enumerate(local_env_ids.detach().cpu().tolist()):
            result = self._entities[env_idx].set_joint_velocity_limit(
                qvel_limits[i].detach().cpu().numpy(),
                joint_ids_np,
            )
            if result == -1:
                failed_envs.append(env_idx)
                continue
            self.body_data.qvel_limits[env_idx, local_joint_ids] = qvel_limits[i]

        if failed_envs:
            logger.log_error(
                f"set_joint_velocity_limit failed for envs {failed_envs} and joint_ids {joint_ids_np.tolist()}."
            )

    def set_qf_limits(
        self,
        qf_limits: torch.Tensor,
        joint_ids: Sequence[int] | torch.Tensor | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Set joint effort limits for selected environments and joints.

        Args:
            qf_limits: Joint effort limits with shape (num_envs, num_joints).
                When a single environment is selected, a (num_joints,) tensor is also accepted.
            joint_ids: Joint indices to update. If None, all joints are updated.
            env_ids: Environment indices to update. If None, all environments are updated.
        """
        local_env_ids = self._resolve_env_ids(env_ids)
        local_joint_ids = self._resolve_joint_ids(joint_ids)
        qf_limits = self._coerce_scalar_limit_batch(
            qf_limits, local_env_ids, local_joint_ids, "qf limit"
        )
        joint_ids_np = (
            local_joint_ids.detach().cpu().numpy().astype(np.int32, copy=False)
        )

        failed_envs = []
        for i, env_idx in enumerate(local_env_ids.detach().cpu().tolist()):
            result = self._entities[env_idx].set_joint_effort_limit(
                qf_limits[i].detach().cpu().numpy(),
                joint_ids_np,
            )
            if result == -1:
                failed_envs.append(env_idx)
                continue
            self.body_data.qf_limits[env_idx, local_joint_ids] = qf_limits[i]

        if failed_envs:
            logger.log_error(
                f"set_joint_effort_limit failed for envs {failed_envs} and joint_ids {joint_ids_np.tolist()}."
            )

    def set_state(
        self,
        *,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        joint_ids: Sequence[int] | torch.Tensor | None = None,
        root_pose: torch.Tensor | None = None,
        qpos: torch.Tensor | None = None,
        target_qpos: torch.Tensor | None = None,
        qvel: torch.Tensor | None = None,
        target_qvel: torch.Tensor | None = None,
        qf: torch.Tensor | None = None,
        root_velocity: torch.Tensor | None = None,
        clear_dynamics: bool = False,
        clamp_target_qpos: bool = True,
        clamp_qpos: bool = True,
    ) -> None:
        """Write selected physical state in one backend operation.

        Args:
            env_ids: Environment rows; None selects all environments.
            joint_ids: Joint columns for all supplied joint tensors.
            root_pose: Environment-local xyz + xyzw, shape (N, 7).
            qpos: Current joint positions, shape (N, J).
            target_qpos: Position targets, shape (N, J).
            qvel: Current joint velocities, shape (N, J).
            target_qvel: Velocity targets, shape (N, J).
            qf: Generalized joint efforts, shape (N, J).
            root_velocity: Root world linear + angular velocity, shape (N, 6).
            clear_dynamics: Clear velocities, forces and solver history for
                selected environments and hold their final joint positions.
                Explicit fields override these defaults.
            clamp_target_qpos: Clip position targets to joint limits. Set False
                to preserve PD targets outside the joint range. Physical limits
                stay enabled.
            clamp_qpos: Clip current joint positions to joint limits. Set False
                to restore exact cached states, including compliant limit
                excursions. Physical limits stay enabled.

        Unspecified positions and unselected environments retain their values.
        Scene backends validate all field shapes before changing physics state.
        Joint/root positions are propagated after the final fields are written.

        Raises:
            ValueError: A supplied field has an incompatible shape.
            RuntimeError: The backend cannot write the selected state.
        """
        local_env_ids = self._resolve_env_ids(env_ids)
        local_joint_ids = self._resolve_joint_ids(joint_ids)
        fields: dict[str, torch.Tensor] = {}
        limits = None
        for name, value in (
            ("qpos", qpos),
            ("target_qpos", target_qpos),
            ("qvel", qvel),
            ("target_qvel", target_qvel),
            ("qf", qf),
        ):
            if value is None:
                continue
            value = torch.as_tensor(value, dtype=torch.float32, device=self.device)
            if value.ndim == 1:
                value = value.unsqueeze(0)
            expected = (len(local_env_ids), len(local_joint_ids))
            if tuple(value.shape) != expected:
                raise ValueError(
                    f"Expected {name} shape {expected}, got {tuple(value.shape)}."
                )
            if (name == "qpos" and clamp_qpos) or (
                name == "target_qpos" and clamp_target_qpos
            ):
                if limits is None:
                    limits = self.body_data.qpos_limits[local_env_ids][
                        :, local_joint_ids
                    ]
                value = value.clamp(limits[..., 0], limits[..., 1])
            fields[name] = value
        for name, value, width in (
            ("root_pose", root_pose, 7),
            ("root_velocity", root_velocity, 6),
        ):
            if value is not None:
                value = torch.as_tensor(value, device=self.device, dtype=torch.float32)
                expected = (len(local_env_ids), width)
                if tuple(value.shape) != expected:
                    raise ValueError(
                        f"Expected {name} shape {expected}, got {tuple(value.shape)}."
                    )
                fields[name] = value
        self._data.articulation_view.apply_state(
            env_ids,
            joint_ids,
            clear_dynamics=clear_dynamics,
            **fields,
        )
        self._record_written_targets(
            fields, local_env_ids, local_joint_ids, clamp_target_qpos=clamp_target_qpos
        )
        if (
            (root_pose is not None or qpos is not None)
            and not self._data.is_newton_backend
            and not self._world.get_physics_scene().is_direct_gpu()
        ):
            # Direct root/joint writes update native kinematics, but CPU link
            # transforms are published by World.update. Do not advance physics
            # or publish target-only control commands here.
            self._world.update(0.0)

    def _record_written_targets(
        self,
        fields: dict[str, torch.Tensor],
        local_env_ids: torch.Tensor,
        local_joint_ids: torch.Tensor,
        *,
        clamp_target_qpos: bool,
    ) -> None:
        """Refresh interpolation and mimic bookkeeping after a successful write."""
        interpolated_targets = getattr(self, "_interpolated_targets", None)
        if interpolated_targets is not None and "target_qpos" in fields:
            interpolated_targets.set(
                local_env_ids,
                [self.joint_names[index] for index in local_joint_ids],
                fields["target_qpos"],
            )
        for name, velocity in (("target_qpos", False), ("target_qvel", True)):
            if name in fields:
                self._stabilize_newton_mimic_target_write(
                    fields[name],
                    local_env_ids,
                    local_joint_ids,
                    velocity=velocity,
                    clamp_target_qpos=clamp_target_qpos,
                )

    def set_qpos(
        self,
        qpos: torch.Tensor,
        joint_ids: Sequence[int] | None = None,
        env_ids: Sequence[int] | None = None,
        target: bool = True,
        *,
        clamp_target_qpos: bool = True,
    ) -> None:
        """Set the joint positions (qpos) or target positions for the articulation.

        Args:
            qpos (torch.Tensor): Joint positions with shape (N, dof), where N is the number of environments.
            joint_ids (Sequence[int] | None, optional): Joint indices to apply the positions. If None, applies to all joints.
            env_ids (Sequence[int] | None): Environment indices to apply the positions. Defaults to all environments.
            target (bool): If True, sets target positions for simulation. If False, updates current positions directly.
            clamp_target_qpos: Clip position targets to joint limits. False
                preserves out-of-range PD targets. Direct position writes
                (target=False) are always clipped to joint limits.

        Raises:
            ValueError: If the length of `env_ids` does not match the length of `qpos`.
        """
        self.set_state(
            env_ids=env_ids,
            joint_ids=joint_ids,
            clamp_target_qpos=clamp_target_qpos,
            **{"target_qpos" if target else "qpos": qpos},
        )

    def get_qvel(self, target: bool = False) -> torch.Tensor:
        """Get the current velocities (qvel) or target velocities (target_qvel) of the articulation.

        Args:
            target (bool): If True, gets target velocities for simulation. If False, gets current velocities. The default is False.

        Returns:
            torch.Tensor: The current velocities of the articulation.
        """
        return self.body_data.qvel if not target else self.body_data.target_qvel

    def get_qvel_limits(
        self,
        joint_ids: Sequence[int] | torch.Tensor | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Get joint velocity limits for selected environments and joints.

        Args:
            joint_ids: Joint indices to query. If None, all joints are queried.
            env_ids: Environment indices to query. If None, all environments are
                queried.

        Returns:
            torch.Tensor: Joint velocity limits with shape (num_envs, num_joints).
        """
        local_env_ids = self._resolve_env_ids(env_ids)
        local_joint_ids = self._resolve_joint_ids(joint_ids)
        return self.body_data.qvel_limits[local_env_ids][:, local_joint_ids]

    def set_qvel(
        self,
        qvel: torch.Tensor,
        joint_ids: Sequence[int] | None = None,
        env_ids: Sequence[int] | None = None,
        target: bool = True,
    ) -> None:
        """Set the velocities (qvel) or target velocities of the articulation.

        Args:
            qvel (torch.Tensor): The velocities with shape (N, dof).
            joint_ids (Sequence[int] | None, optional): Joint indices to apply the velocities. If None, applies to all joints.
            env_ids (Sequence[int] | None, optional): Environment indices. Defaults to all indices.
            If True, sets target positions for simulation. If False, updates current positions directly.

        Raises:
            ValueError: If the length of `env_ids` does not match the length of `qvel`.
        """
        self.set_state(
            env_ids=env_ids,
            joint_ids=joint_ids,
            **{"target_qvel" if target else "qvel": qvel},
        )

    def set_qf(
        self,
        qf: torch.Tensor,
        joint_ids: Sequence[int] | None = None,
        env_ids: Sequence[int] | None = None,
    ) -> None:
        """Set the generalized efforts (qf) of the articulation.

        Args:
            qf (torch.Tensor): The generalized efforts with shape (N, dof).
            joint_ids (Sequence[int] | None, optional): Joint indices to apply the efforts. If None, applies to all joints.
            env_ids (Sequence[int] | None, optional): Environment indices. Defaults to all indices.
        """
        self.set_state(env_ids=env_ids, joint_ids=joint_ids, qf=qf)

    def get_qf(self) -> torch.Tensor:
        """Get the current generalized efforts (qf) of the articulation.

        Returns:
            torch.Tensor: Joint efforts with shape (N, dof), where N is the
                number of environments.
        """
        return self.body_data.qf

    def get_qf_limits(
        self,
        joint_ids: Sequence[int] | torch.Tensor | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Get joint effort limits for selected environments and joints.

        Args:
            joint_ids: Joint indices to query. If None, all joints are queried.
            env_ids: Environment indices to query. If None, all environments are
                queried.

        Returns:
            torch.Tensor: Joint effort limits with shape (num_envs, num_joints).
        """
        local_env_ids = self._resolve_env_ids(env_ids)
        local_joint_ids = self._resolve_joint_ids(joint_ids)
        return self.body_data.qf_limits[local_env_ids][:, local_joint_ids]

    def set_mass(
        self,
        mass: torch.Tensor,
        link_names: str | Sequence[str] | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Set the mass of specific links in the articulation.

        Args:
            mass: Mass values with shape ``(num_envs, num_links)``.
            link_names: Link names to update. If None, all links are updated.
            env_ids: Environment indices. If None, all rows are updated.
        """
        env_index = self._resolve_env_ids(env_ids)
        env_list = env_index.detach().cpu().tolist()
        names, link_index = self._resolve_link_names(link_names)
        mass = torch.as_tensor(mass, dtype=torch.float32, device=self.device)
        expected_shape = (len(env_list), len(names))
        if tuple(mass.shape) != expected_shape:
            raise ValueError(
                f"Expected mass shape {expected_shape}, got {tuple(mass.shape)}."
            )

        if (
            self.is_spawn_bound
            and self._data.is_newton_backend
            and len(set(env_list)) == len(env_list)
            and len(set(names)) == len(names)
        ):
            self._data.articulation_view.apply_link_mass(mass, env_index, link_index)
            return

        for i, env_idx in enumerate(env_list):
            entity = self._entities[env_idx]
            for j, name in enumerate(names):
                apply_link_mass(
                    entity,
                    name,
                    mass[i, j].item(),
                    is_spawn_bound=self.is_spawn_bound,
                    is_newton=self._data.is_newton_backend,
                )

    def get_mass(
        self,
        link_names: str | Sequence[str] | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Get the mass of specific links in the articulation.

        Args:
            link_names: Link names to query. If None, all links are returned.
            env_ids: Environment indices. If None, all rows are returned.

        Returns:
            Selected link masses with shape ``(num_envs, num_links)``.
        """
        env_index = self._resolve_env_ids(env_ids)
        _, link_index = self._resolve_link_names(link_names)
        return self.body_data.mass[
            env_index[:, None],
            link_index[None, :],
        ]

    def set_inertia(
        self,
        inertia: torch.Tensor,
        link_names: str | Sequence[str] | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Set principal moments of inertia for selected links."""
        env_index = self._resolve_env_ids(env_ids)
        env_list = env_index.detach().cpu().tolist()
        names, link_index = self._resolve_link_names(link_names)
        inertia = torch.as_tensor(inertia, dtype=torch.float32, device=self.device)
        expected_shape = (len(env_list), len(names), 3)
        if tuple(inertia.shape) != expected_shape:
            raise ValueError(
                f"Expected inertia shape {expected_shape}, "
                f"got {tuple(inertia.shape)}."
            )

        if (
            self.is_spawn_bound
            and self._data.is_newton_backend
            and len(set(env_list)) == len(env_list)
            and len(set(names)) == len(names)
        ):
            self._data.articulation_view.apply_link_inertia(
                inertia, env_index, link_index
            )
            return

        frames = (
            self.body_data.com_pose[env_index[:, None], link_index[None, :], 3:7]
            .detach()
            .cpu()
            .numpy()
            if self.is_spawn_bound
            else None
        )
        values = inertia.detach().cpu().numpy()
        for i, env_idx in enumerate(env_list):
            entity = self._entities[env_idx]
            for j, name in enumerate(names):
                value = np.asarray(values[i, j], dtype=np.float32)
                status = apply_link_inertia(
                    entity,
                    name,
                    value,
                    quaternion_xyzw=frames[i, j] if frames is not None else None,
                    is_spawn_bound=self.is_spawn_bound,
                    is_newton=self._data.is_newton_backend,
                )
                if status is not None and status < 0:
                    raise RuntimeError(
                        f"set_link_inertia failed for env {env_idx}, "
                        f"link {name!r}, with status {status}."
                    )

    def get_inertia(
        self,
        link_names: str | Sequence[str] | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Get principal moments of inertia for selected links."""
        env_index = self._resolve_env_ids(env_ids)
        _, link_index = self._resolve_link_names(link_names)
        return self.body_data.inertia[
            env_index[:, None],
            link_index[None, :],
        ]

    def set_com_pose(
        self,
        com_pose: torch.Tensor,
        link_names: str | Sequence[str] | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Set local COM poses in EmbodiChain ``xyz + xyzw`` convention."""
        env_index = self._resolve_env_ids(env_ids)
        env_list = env_index.detach().cpu().tolist()
        names, link_index = self._resolve_link_names(link_names)
        com_pose = torch.as_tensor(com_pose, dtype=torch.float32, device=self.device)
        expected_shape = (len(env_list), len(names), 7)
        if tuple(com_pose.shape) != expected_shape:
            raise ValueError(
                f"Expected COM pose shape {expected_shape}, "
                f"got {tuple(com_pose.shape)}."
            )

        if (
            self.is_spawn_bound
            and self._data.is_newton_backend
            and len(set(env_list)) == len(env_list)
            and len(set(names)) == len(names)
        ):
            self._data.articulation_view.apply_link_com_pose(
                com_pose, env_index, link_index
            )
            return

        inertia = (
            self.body_data.inertia[env_index[:, None], link_index[None, :]]
            if self.is_spawn_bound
            else None
        )
        self._apply_com_pose(com_pose, inertia, env_list, names)

    def _apply_com_pose(
        self,
        com_pose: torch.Tensor,
        inertia: torch.Tensor | None,
        env_list: list[int],
        names: list[str],
    ) -> None:
        """Write a coherent pair of principal moments and local COM frames."""
        moments = inertia.detach().cpu().numpy() if inertia is not None else None
        values = com_pose.detach().cpu().numpy()
        for i, env_idx in enumerate(env_list):
            entity = self._entities[env_idx]
            for j, name in enumerate(names):
                position = np.asarray(values[i, j, :3], dtype=np.float32)
                quaternion = np.asarray(
                    quat_xyzw_to_wxyz(values[i, j, 3:7]),
                    dtype=np.float32,
                )
                status = apply_link_com_pose(
                    entity,
                    name,
                    position,
                    quaternion,
                    inertia=moments[i, j] if moments is not None else None,
                    is_spawn_bound=self.is_spawn_bound,
                    is_newton=self._data.is_newton_backend,
                )
                if status is not None and status < 0:
                    raise RuntimeError(
                        f"set_link_com_pose failed for env {env_idx}, "
                        f"link {name!r}, with status {status}."
                    )

    def get_com_pose(
        self,
        link_names: str | Sequence[str] | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Get local COM poses in EmbodiChain ``xyz + xyzw`` convention."""
        env_index = self._resolve_env_ids(env_ids)
        _, link_index = self._resolve_link_names(link_names)
        return self.body_data.com_pose[
            env_index[:, None],
            link_index[None, :],
        ]

    def get_link_physical_attr(
        self,
        link_names: str | Sequence[str] | None = None,
        env_ids: Sequence[int] | None = None,
    ) -> list[PhysicalAttr]:
        """Get DexSim-native physical attributes for articulation links.

        Args:
            link_names: Link names or regex patterns. If None, all links are returned.
            env_ids: Environment indices. If None, only env 0 is queried.

        Returns:
            List of :class:`~dexsim.types.PhysicalAttr`, one per (env, link) pair in
            row-major order (env-major).

        .. attention::
            ``PhysicalAttr.com_quaternion`` uses DexSim's native ``wxyz`` order.
            Use :meth:`get_com_pose` when an EmbodiChain ``xyz + xyzw`` tensor is
            required.
        """
        if self._data is not None and self._data.is_newton_backend:
            raise RuntimeError(
                "get_link_physical_attr() exposes DexSim PhysicalAttr semantics; "
                "use get_newton_link_properties() for Newton."
            )
        if link_names is None:
            matched_link_names = self.link_names
        elif isinstance(link_names, str):
            _, matched_link_names = resolve_matching_names(
                keys=link_names, list_of_strings=self.link_names
            )
        else:
            _, matched_link_names = resolve_matching_names(
                keys=link_names, list_of_strings=self.link_names
            )

        local_env_ids = [0] if env_ids is None else list(env_ids)
        attrs: list[PhysicalAttr] = []
        for env_idx in local_env_ids:
            entity = self._entities[env_idx]
            for name in matched_link_names:
                attrs.append(get_link_properties(entity, name, is_newton=False))
        return attrs

    def get_newton_link_properties(
        self,
        link_names: str | Sequence[str] | None = None,
        env_ids: Sequence[int] | None = None,
    ) -> list[dexsim.spawn.RigidBodyPhysicsDesc]:
        """Get Newton model mass properties as typed Spawn descriptors.

        Args:
            link_names: Link names or regex patterns. If None, all links are
                returned.
            env_ids: Environment indices. If None, only environment 0 is
                queried.

        Returns:
            One typed descriptor per selected ``(environment, link)`` pair in
            environment-major order.

        .. attention::
            The returned Spawn descriptor stores a body-frame ``(3, 3)`` inertia
            tensor and COM position, with no separate quaternion. Use
            :meth:`get_com_pose` for the EmbodiChain ``xyz + xyzw`` view.
        """
        if not (
            self.is_spawn_bound
            and self._data is not None
            and self._data.is_newton_backend
        ):
            raise RuntimeError(
                "get_newton_link_properties() requires a Spawn-bound Newton "
                "articulation."
            )
        if link_names is None:
            matched_link_names = self.link_names
        else:
            _, matched_link_names = resolve_matching_names(
                keys=link_names,
                list_of_strings=self.link_names,
            )

        local_env_ids = [0] if env_ids is None else list(env_ids)
        properties = []
        for env_idx in local_env_ids:
            entity = self._entities[env_idx]
            for name in matched_link_names:
                properties.append(get_link_properties(entity, name, is_newton=True))
        return properties

    def set_link_physical_attr(
        self,
        attrs: RigidBodyPhysicsCfg | PhysicalAttr,
        link_names: str | Sequence[str] | None = None,
        env_ids: Sequence[int] | None = None,
        *,
        base_attrs: RigidBodyPhysicsCfg | None = None,
        replace_inertial: bool = False,
    ) -> None:
        """Set physical attributes for selected articulation links.

        Args:
            attrs: Grouped or DexSim physical attributes to apply.
            link_names: Link names or regex patterns. If None, all links are updated.
            env_ids: Environment indices. If None, all environments are updated.
            base_attrs: Base config used when ``attrs`` is a partial override.
            replace_inertial: Recompute inertia when mass changes.

        .. attention::
            This compatibility API exposes DexSim ``PhysicalAttr`` semantics.
            Pass a :class:`RigidBodyPhysicsCfg` for EmbodiChain ``xyz + xyzw``
            COM values; a supplied :class:`~dexsim.types.PhysicalAttr` must keep
            DexSim's native ``wxyz`` quaternion order.
            Newton properties must use typed Spawn descriptors.
        """
        is_newton = self._data is not None and self._data.is_newton_backend
        if is_newton:
            raise TypeError(
                "set_link_physical_attr() is DexSim-only; use typed Newton "
                "link properties or set_mass()/set_inertia()/set_com_pose()."
            )

        if link_names is None:
            matched_link_names = self.link_names
        elif isinstance(link_names, str):
            _, matched_link_names = resolve_matching_names(
                keys=link_names, list_of_strings=self.link_names
            )
        else:
            _, matched_link_names = resolve_matching_names(
                keys=link_names, list_of_strings=self.link_names
            )

        if isinstance(attrs, RigidBodyPhysicsCfg):
            if base_attrs is None:
                base_attrs = self.cfg.attrs
            physical_attr = attrs.to_dexsim_physical_attr(
                base=base_attrs.to_dexsim_physical_attr()
            )
            mass_props = attrs.mass_props
            if mass_props is not None and mass_props.recompute_inertia is not None:
                replace_inertial = bool(mass_props.recompute_inertia)
        else:
            physical_attr = attrs

        local_env_ids = self._all_indices if env_ids is None else env_ids
        for env_idx in local_env_ids:
            entity = self._entities[env_idx]
            for name in matched_link_names:
                set_link_physical_attr(
                    entity,
                    physical_attr,
                    name,
                    replace_inertial=replace_inertial,
                )

    def set_joint_drive(
        self,
        stiffness: torch.Tensor | None = None,
        damping: torch.Tensor | None = None,
        max_effort: torch.Tensor | None = None,
        max_velocity: torch.Tensor | None = None,
        friction: torch.Tensor | None = None,
        armature: torch.Tensor | None = None,
        drive_type: str | None = None,
        joint_ids: Sequence[int] | None = None,
        env_ids: Sequence[int] | None = None,
        *,
        target_mode: str | int | None = None,
    ) -> None:
        """Set the drive properties for the articulation.

        Args:
            stiffness (torch.Tensor): The stiffness of the joint drive with shape (len(env_ids), len(joint_ids)).
            damping (torch.Tensor): The damping of the joint drive with shape (len(env_ids), len(joint_ids)).
            max_effort (torch.Tensor): The maximum effort of the joint drive with shape (len(env_ids), len(joint_ids)).
            max_velocity (torch.Tensor): The maximum velocity of the joint drive with shape (len(env_ids), len(joint_ids)).
            friction (torch.Tensor): The joint friction coefficient with shape (len(env_ids), len(joint_ids)).
            armature (torch.Tensor): The joint armature with shape (len(env_ids), len(joint_ids)).
            drive_type: ``force``, ``acceleration``, or ``none``. ``None``
                preserves the current mode unless a target mode activates a
                force drive.
            joint_ids (Sequence[int] | None, optional): The joint indices to apply the drive to. If None, applies to all joints. Defaults to None.
            env_ids (Sequence[int] | None, optional): The environment indices to apply the drive to. If None, applies to all environments. Defaults to None.
            target_mode: Portable target mode: ``none``, ``position``,
                ``velocity``, ``position_velocity``, ``effort``, or integer
                value 0 through 4.

        Raises:
            NotImplementedError: The active solver rejects a live drive edit.
                For MuJoCo actuator layout changes, set the target mode in
                :class:`JointDrivePropertiesCfg` before building the scene.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids
        local_joint_ids = np.arange(self.dof) if joint_ids is None else joint_ids
        cache_env_ids = self._resolve_env_ids(env_ids)
        cache_joint_ids = self._resolve_joint_ids(joint_ids)

        mode_cfg = JointDrivePropertiesCfg(
            target_mode=target_mode,
            drive_type=drive_type,
        )
        resolved_target_mode, resolved_drive_type = mode_cfg._resolve_modes()
        if isinstance(resolved_target_mode, dict):
            raise TypeError(
                "set_joint_drive() accepts one scalar target_mode; configure "
                "per-joint mappings through JointDrivePropertiesCfg."
            )
        target_mode_value = (
            None
            if resolved_target_mode is None
            else _normalize_joint_target_mode(resolved_target_mode)
        )
        if target_mode_value in {1, 2, 3} and resolved_drive_type == "none":
            raise ValueError(
                "drive_type='none' conflicts with an active target_mode; use "
                "target_mode='none' or 'effort'."
            )

        is_newton = self.is_spawn_bound and self.body_data.is_newton_backend
        if is_newton and len(local_env_ids) > 1:
            _validate_newton_drive_selection(
                (self._entities[env_idx] for env_idx in local_env_ids),
                local_joint_ids,
                target_mode_value,
                effort_limit=max_effort,
                velocity_limit=max_velocity,
                friction=friction,
                armature=armature,
            )
        for i, env_idx in enumerate(local_env_ids):
            apply_joint_drive(
                self._entities[env_idx],
                is_newton=is_newton,
                joint_ids=local_joint_ids,
                row_index=i,
                resolved_drive_type=resolved_drive_type,
                target_mode_value=target_mode_value,
                stiffness=stiffness,
                damping=damping,
                max_effort=max_effort,
                max_velocity=max_velocity,
                friction=friction,
                armature=armature,
            )

        if max_velocity is not None:
            max_velocity = torch.as_tensor(
                max_velocity, dtype=torch.float32, device=self.device
            )
            self._data._qvel_limits[cache_env_ids[:, None], cache_joint_ids] = (
                max_velocity
            )
        if max_effort is not None:
            max_effort = torch.as_tensor(
                max_effort, dtype=torch.float32, device=self.device
            )
            self._data._qf_limits[cache_env_ids[:, None], cache_joint_ids] = max_effort

    def get_joint_drive(
        self,
        joint_ids: Sequence[int] | None = None,
        env_ids: Sequence[int] | None = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Get the drive properties for the articulation.

        Args:
            joint_ids (Sequence[int] | None, optional): The joint indices to get the drive properties for.
                If None, gets for all joints. Defaults to None.
            env_ids (Sequence[int] | None, optional): The environment indices to get the drive properties for.
                If None, gets for all environments. Defaults to None.

        Returns:
            Tuple[torch.Tensor, ...]: A tuple containing the stiffness, damping, max_effort,
                max_velocity, friction, and armature tensors with shape (N, len(joint_ids))
                for the specified environments.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids
        if joint_ids is None:
            local_joint_ids = np.arange(self.dof, dtype=np.int32)
        elif isinstance(joint_ids, torch.Tensor):
            local_joint_ids = (
                joint_ids.detach().cpu().numpy().astype(np.int32, copy=False)
            )
        else:
            local_joint_ids = np.asarray(joint_ids, dtype=np.int32)

        local_joint_ids_tensor = torch.as_tensor(
            local_joint_ids, dtype=torch.long, device=self.device
        )
        stiffness = torch.zeros(
            (len(local_env_ids), len(local_joint_ids)),
            dtype=torch.float32,
            device=self.device,
        )
        damping = torch.zeros(
            (len(local_env_ids), len(local_joint_ids)),
            dtype=torch.float32,
            device=self.device,
        )
        max_effort = torch.zeros(
            (len(local_env_ids), len(local_joint_ids)),
            dtype=torch.float32,
            device=self.device,
        )
        max_velocity = torch.zeros(
            (len(local_env_ids), len(local_joint_ids)),
            dtype=torch.float32,
            device=self.device,
        )
        friction = torch.zeros(
            (len(local_env_ids), len(local_joint_ids)),
            dtype=torch.float32,
            device=self.device,
        )
        armature = torch.zeros(
            (len(local_env_ids), len(local_joint_ids)),
            dtype=torch.float32,
            device=self.device,
        )
        for i, env_idx in enumerate(local_env_ids):
            (
                stiffness_i,
                damping_i,
                max_effort_i,
                max_velocity_i,
                friction_i,
                armature_i,
                *_,
            ) = self._data._entity_drive_properties(self._entities[env_idx])
            stiffness[i] = torch.as_tensor(
                stiffness_i, dtype=torch.float32, device=self.device
            )[local_joint_ids_tensor]
            damping[i] = torch.as_tensor(
                damping_i, dtype=torch.float32, device=self.device
            )[local_joint_ids_tensor]
            max_effort[i] = torch.as_tensor(
                max_effort_i, dtype=torch.float32, device=self.device
            )[local_joint_ids_tensor]
            max_velocity[i] = torch.as_tensor(
                max_velocity_i, dtype=torch.float32, device=self.device
            )[local_joint_ids_tensor]
            friction[i] = torch.as_tensor(
                friction_i, dtype=torch.float32, device=self.device
            )[local_joint_ids_tensor]
            armature[i] = torch.as_tensor(
                armature_i, dtype=torch.float32, device=self.device
            )[local_joint_ids_tensor]
        return stiffness, damping, max_effort, max_velocity, friction, armature

    def get_joint_drive_type(
        self,
        joint_ids: Sequence[int] | None = None,
        env_ids: Sequence[int] | None = None,
    ) -> list[list[DriveType]]:
        """Get the portable drive type for the selected joints.

        Args:
            joint_ids: Joint indices to query. If None, queries all joints.
            env_ids: Environment indices to query. If None, queries all environments.

        Returns:
            Drive types grouped by environment, with one
            :class:`~dexsim.types.DriveType` per selected joint.

            Newton has no acceleration-drive equivalent. Its passive and
            direct-effort target modes map to :attr:`DriveType.NONE` because
            neither installs a PD drive; position and velocity target modes
            map to :attr:`DriveType.FORCE`.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids
        if joint_ids is None:
            local_joint_ids = np.arange(self.dof, dtype=np.int32)
        elif isinstance(joint_ids, torch.Tensor):
            local_joint_ids = (
                joint_ids.detach().cpu().numpy().astype(np.int32, copy=False)
            )
        else:
            local_joint_ids = np.asarray(joint_ids, dtype=np.int32)

        drive_types: list[list[DriveType]] = []
        for env_idx in local_env_ids:
            entity = self._entities[int(env_idx)]
            if self._data is not None and self._data.is_newton_backend:
                target_modes = np.asarray(
                    read_drive_properties(entity, is_newton=True)[-1]
                )[local_joint_ids]
                drive_types.append(
                    [
                        (DriveType.NONE if int(mode) in {0, 4} else DriveType.FORCE)
                        for mode in target_modes
                    ]
                )
            else:
                entity_drive_types = np.asarray(entity.get_drive()[-1])[local_joint_ids]
                drive_types.append(list(entity_drive_types))
        return drive_types

    def get_joint_target_mode(
        self,
        joint_ids: Sequence[int] | None = None,
        env_ids: Sequence[int] | None = None,
    ) -> list[list[int]]:
        """Get Newton ``JointTargetMode`` integer values by environment.

        Args:
            joint_ids: Flattened DOF indices. If None, all DOFs are queried.
            env_ids: Environment indices. If None, all environments are
                queried.

        Returns:
            Integer target modes grouped by selected environment.
        """
        if not (
            self.is_spawn_bound
            and self._data is not None
            and self._data.is_newton_backend
        ):
            raise RuntimeError(
                "get_joint_target_mode() requires a Spawn-bound Newton " "articulation."
            )
        local_env_ids = self._all_indices if env_ids is None else env_ids
        if joint_ids is None:
            local_joint_ids = np.arange(self.dof, dtype=np.int32)
        elif isinstance(joint_ids, torch.Tensor):
            local_joint_ids = (
                joint_ids.detach().cpu().numpy().astype(np.int32, copy=False)
            )
        else:
            local_joint_ids = np.asarray(joint_ids, dtype=np.int32)

        target_modes = []
        for env_idx in local_env_ids:
            modes = read_drive_properties(self._entities[int(env_idx)], is_newton=True)[
                -1
            ]
            target_modes.append(
                [int(value) for value in np.asarray(modes)[local_joint_ids]]
            )
        return target_modes

    def get_user_ids(
        self, link_name: str | None = None, env_ids: Sequence[int] | None = None
    ) -> torch.Tensor:
        """Get the user ids of the articulation.

        Args:
            link_name: (str | None): The name of the link. If None, returns user ids for all links.
            env_ids: (Sequence[int] | None): Environment indices. If None, then all indices are used.

        Returns:
            torch.Tensor: The user ids of the articulation with shape (N, 1) for given link_name or (N, num_links) if link_name is None.
        """
        if link_name is not None and link_name not in self.link_names:
            logger.log_error(
                f"Link name {link_name} not found in {self.__class__.__name__}. Available links: {self.link_names}"
            )

        local_env_ids = self._all_indices if env_ids is None else env_ids

        if link_name is None:
            return self.user_ids[local_env_ids]
        else:
            link_idx = self.link_names.index(link_name)
            return self.user_ids[local_env_ids, link_idx]

    def set_root_velocity(
        self,
        velocity: torch.Tensor,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Set root-link linear and angular velocity in world coordinates.

        Default snapshots both components and attempts to restore them if a
        native write fails. A failed restoration raises a rollback error
        chained from the original write error. Newton validates both components
        before writing through the batch API; execution failures do not roll
        back state.

        Args:
            velocity: Selected root velocities with shape ``(N, 6)``; linear
                velocity precedes angular velocity.
            env_ids: Selected environment rows, or all rows when omitted.

        Raises:
            ValueError: The input shape does not match the selected rows.
        """
        ids = self._resolve_env_ids(env_ids)
        velocity = torch.as_tensor(velocity, dtype=torch.float32, device=self.device)
        if velocity.ndim == 1:
            velocity = velocity.unsqueeze(0)
        expected = (len(ids), 6)
        if tuple(velocity.shape) != expected:
            raise ValueError(
                f"Root velocity must have shape {expected}, got {tuple(velocity.shape)}."
            )
        self._data.articulation_view.apply_root_velocity(velocity, ids)

    def clear_dynamics(self, env_ids: Sequence[int] | None = None) -> None:
        """Clear the dynamics of the articulation.

        Args:
            env_ids (Sequence[int] | None): Environment indices. If None, then all indices are used.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids
        self._data.articulation_view.clear_dynamics(local_env_ids)

    def reallocate_body_data(self) -> None:
        """Reallocate body data tensors to match the current articulation state in the GPU physics scene."""
        if self.device.type == "cpu":
            logger.log_warning(f"Reallocating body data on CPU is not supported.")
            return

        max_dof = self._ps.gpu_get_articulation_max_dof()
        max_num_links = self._ps.gpu_get_articulation_max_link_count()
        self._data._qpos = torch.zeros(
            (self.num_instances, max_dof), dtype=torch.float32, device=self.device
        )
        self._data._target_qpos = torch.zeros(
            (self.num_instances, max_dof), dtype=torch.float32, device=self.device
        )
        self._data._qvel = torch.zeros(
            (self.num_instances, max_dof), dtype=torch.float32, device=self.device
        )
        self._data._target_qvel = torch.zeros(
            (self.num_instances, max_dof), dtype=torch.float32, device=self.device
        )
        self._data._qacc = torch.zeros(
            (self.num_instances, max_dof), dtype=torch.float32, device=self.device
        )
        self._data._qf = torch.zeros(
            (self.num_instances, max_dof), dtype=torch.float32, device=self.device
        )
        self._data._body_link_pose = torch.zeros(
            (self.num_instances, max_num_links, 7),
            dtype=torch.float32,
            device=self.device,
        )
        self._data._body_link_vel = torch.zeros(
            (self.num_instances, max_num_links, 6),
            dtype=torch.float32,
            device=self.device,
        )

        self._data._body_link_lin_vel = torch.zeros(
            (self.num_instances, max_num_links, 3),
            dtype=torch.float32,
            device=self.device,
        )
        self._data._body_link_ang_vel = torch.zeros(
            (self.num_instances, max_num_links, 3),
            dtype=torch.float32,
            device=self.device,
        )
        self.reset()

    def reset(
        self,
        env_ids: Sequence[int] | None = None,
        *,
        clear_dynamics: bool = True,
    ) -> None:
        """Restore configured state for selected articulation instances.

        State writes and Scene kinematics publish the restored state without
        advancing physics, preserving motion in unselected instances and
        other scene objects.

        Args:
            env_ids: Environment indices to reset. Defaults to all instances.
            clear_dynamics: Whether to clear native dynamics immediately. The
                simulation manager disables this only while coordinating one
                Newton clear across every articulation in selected worlds.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids
        pose, qpos = self._reset_values(local_env_ids)
        write_hold_targets = (
            not self.body_data.is_newton_backend
            or _supports_newton_position_targets(self._spawn_result)
        )
        if (
            clear_dynamics
            and self.body_data.is_newton_backend
            and _requires_mujoco_reset(self._spawn_result)
        ):
            self.set_state(
                env_ids=local_env_ids,
                root_pose=self._pose_vector(pose),
                qpos=qpos,
                target_qpos=qpos if write_hold_targets else None,
                clear_dynamics=True,
            )
            return
        self.set_local_pose(pose, env_ids=local_env_ids)
        self.set_qpos(qpos, target=False, env_ids=local_env_ids)
        # Keep hold targets and mimic propagation for position-capable solvers;
        # effort-only solvers use native reset bookkeeping without a command.
        # Default clearing already writes hold targets and publishes kinematics.
        default_clear = clear_dynamics and not self.body_data.is_newton_backend
        if write_hold_targets and not default_clear:
            self.set_qpos(qpos, target=True, env_ids=local_env_ids)

        if clear_dynamics:
            self.clear_dynamics(env_ids=local_env_ids)

    @staticmethod
    def _pose_vector(pose: torch.Tensor) -> torch.Tensor:
        return torch.cat((pose[:, :3, 3], quat_from_matrix(pose[:, :3, :3])), dim=-1)

    def _initial_joint_positions(self) -> torch.Tensor:
        """Return initial positions in state order without resetting any properties."""
        source = torch.as_tensor(
            self.cfg.init_qpos, dtype=torch.float32, device=self.device
        )
        return self._project_reset_positions(self._source_qpos_to_state_order(source))

    def _project_reset_positions(self, qpos: torch.Tensor) -> torch.Tensor:
        """Keep rigid Newton followers on their constraint after any parent offset."""
        if (
            self.body_data.is_newton_backend
            and not self._newton_mimic_compliance_configured
        ):
            return self._project_mimic_qpos(qpos)
        return qpos

    def _reset_values(
        self, local_env_ids: Sequence[int] | torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Restore properties and prepare root and joint positions before a state write."""
        num_instances = len(local_env_ids)
        self.cfg: ArticulationCfg

        binding = getattr(self, "_visual_binding", None)
        if binding is not None:
            binding.reset(local_env_ids)

        self.restore_visual_material(env_ids=local_env_ids)
        self._restore_default_physical_properties(local_env_ids)

        if self.cfg.init_local_pose is not None:
            pose = (
                torch.as_tensor(
                    self.cfg.init_local_pose,
                    dtype=torch.float32,
                    device=self.device,
                )
                .reshape(1, 4, 4)
                .repeat(num_instances, 1, 1)
            )
        else:
            pos = torch.as_tensor(
                self.cfg.init_pos, dtype=torch.float32, device=self.device
            )
            rot = (
                torch.as_tensor(
                    self.cfg.init_rot, dtype=torch.float32, device=self.device
                )
                * torch.pi
                / 180.0
            )
            pos = pos.unsqueeze(0).repeat(num_instances, 1)
            rot = rot.unsqueeze(0).repeat(num_instances, 1)
            pose = (
                torch.eye(4, dtype=torch.float32, device=self.device)
                .unsqueeze(0)
                .repeat(num_instances, 1, 1)
            )
            pose[:, :3, 3] = pos
            pose[:, :3, :3] = matrix_from_euler(rot, "XYZ")

        qpos = self._initial_joint_positions().unsqueeze(0).repeat(num_instances, 1)
        return pose, qpos

        if not default_clear:
            self._data.articulation_view.compute_kinematics(local_env_ids)
        if self.device.type == "cpu" and not self._data.is_newton_backend:
            self._world.update(0.0)

    def compute_fk(
        self,
        qpos: torch.Tensor | np.ndarray | None,
        link_names: str | list[str] | tuple[str, ...] | None = None,
        end_link_name: str | None = None,
        root_link_name: str | None = None,
        to_dict: bool = False,
        *,
        qpos_joint_names: Sequence[str] | None = None,
        **kwargs,
    ) -> Union[torch.Tensor, dict[str, "pk.Transform3d"]]:
        """Compute the forward kinematics (FK) for the given joint positions.

        Args:
            qpos (torch.Tensor): Joint positions. Shape can be (dof,) for a single configuration or
                                (batch_size, dof) for batched configurations.
            link_names (Union[str, list[str], tuple[str]], optional): Names of the links for which FK is computed.
                                                                    If None, all links are considered.
            end_link_name (str, optional): Name of the end link for which FK is computed. If None, all links are considered.
            root_link_name (str, optional): Name of the root link for which FK is computed. Defaults to None.
            to_dict (bool, optional): If True, returns the FK result as a dictionary of Transform3d objects. Defaults to False.
            qpos_joint_names: Optional names corresponding to the last dimension
                of ``qpos``. When supplied, the values are reordered into the
                kinematic chain's parameter order before FK.
            **kwargs: Additional keyword arguments for customization.

        Raises:
            RuntimeError: If the pk_chain is not initialized.
            TypeError: If an invalid type is provided for `link_names`.
            ValueError: If the shape of the resulting matrices is unexpected.

        Returns:
            torch.Tensor: The homogeneous transformation matrix/matrices for the specified links.
                        Shape is (batch_size, 4, 4) for batched input or (4, 4) for single input.
                        If `to_dict` is True, returns a dictionary of Transform3d objects instead.
        """
        frame_indices = None
        if self.pk_chain is None:
            logger.log_error("pk_chain is not initialized for this articulation.")

        if qpos_joint_names is not None:
            if end_link_name is not None or root_link_name is not None:
                raise ValueError(
                    "qpos_joint_names cannot be combined with serial-chain FK."
                )
            if isinstance(qpos_joint_names, (str, bytes)) or not isinstance(
                qpos_joint_names,
                Sequence,
            ):
                raise TypeError("qpos_joint_names must be a sequence of names.")
            supplied_joint_names = tuple(qpos_joint_names)
            if any(
                type(name) is not str or not name or name != name.strip()
                for name in supplied_joint_names
            ):
                raise ValueError(
                    "qpos_joint_names must contain non-empty string names."
                )
            if len(set(supplied_joint_names)) != len(supplied_joint_names):
                raise ValueError("qpos_joint_names must not contain duplicates.")
            if qpos is None:
                raise ValueError("qpos is required when qpos_joint_names is supplied.")
            qpos_tensor = torch.as_tensor(qpos, device=self.device)
            if qpos_tensor.dim() not in (1, 2) or qpos_tensor.shape[-1] != len(
                supplied_joint_names
            ):
                raise ValueError("qpos last dimension must match qpos_joint_names.")
            kinematic_joint_names = tuple(self.pk_chain.get_joint_parameter_names())
            if len(supplied_joint_names) != len(kinematic_joint_names) or set(
                supplied_joint_names
            ) != set(kinematic_joint_names):
                raise ValueError(
                    "qpos_joint_names must match the kinematic-chain joint names."
                )
            if kinematic_joint_names:
                qpos_by_name = {
                    name: qpos_tensor[..., index]
                    for index, name in enumerate(supplied_joint_names)
                }
                qpos = torch.stack(
                    [qpos_by_name[name] for name in kinematic_joint_names],
                    dim=-1,
                )
            else:
                qpos = qpos_tensor[..., :0].clone()

        # Adapt link_names to work with get_frame_indices
        if link_names is not None:
            if isinstance(link_names, str):
                # Single link name
                frame_indices = self.pk_chain.get_frame_indices(link_names)
            elif isinstance(link_names, (list, tuple)):
                # Multiple link names
                frame_indices = self.pk_chain.get_frame_indices(*link_names)
            else:
                raise TypeError(
                    f"Invalid type for link_names: {type(link_names)}. Expected str, list, or tuple."
                )

        if end_link_name is None and root_link_name is None:
            result = self.pk_chain.forward_kinematics(
                th=qpos, frame_indices=frame_indices
            )
        else:
            pk_serial_chain = create_pk_serial_chain(
                chain=self.pk_chain,
                root_link_name=root_link_name,
                end_link_name=end_link_name,
                device=self.device,
            )
            result = pk_serial_chain.forward_kinematics(th=qpos, end_only=True)

        if to_dict:
            return result

        # Extract transformation matrices
        if isinstance(result, dict):
            if link_names:
                matrices = torch.stack(
                    [result[name].get_matrix() for name in link_names], dim=0
                )
            else:
                link_name = end_link_name if end_link_name else list(result.keys())[-1]
                matrices = result[link_name].get_matrix()
        elif isinstance(result, list):
            matrices = torch.stack(
                [xpos.get_matrix().squeeze() for xpos in result], dim=0
            )
        else:
            matrices = result.get_matrix()

        # Ensure batch format
        if matrices.dim() == 2:
            matrices = matrices.unsqueeze(0)

        # Create result tensor with proper homogeneous coordinates
        if matrices.dim() == 4:  # Multiple links
            num_links, batch_size, _, _ = matrices.shape
            result = (
                torch.eye(4, device=self.device)
                .expand(num_links, batch_size, 4, 4)
                .clone()
            )
            result[:, :, :3, :] = matrices[:, :, :3, :]
            result = result.permute(1, 0, 2, 3)  # (batch_size, num_links, 4, 4)
        elif matrices.dim() == 3:  # Single link
            batch_size, _, _ = matrices.shape
            result = torch.eye(4, device=self.device).expand(batch_size, 4, 4).clone()
            result[:, :3, :] = matrices[:, :3, :]
        else:
            raise ValueError(f"Unexpected matrices shape: {matrices.shape}")

        return result

    def compute_jacobian(
        self,
        qpos: torch.Tensor | np.ndarray | None,
        end_link_name: str = None,
        root_link_name: str = None,
        locations: torch.Tensor | np.ndarray | None = None,
        jac_type: str = "full",
    ) -> torch.Tensor:
        """Compute the Jacobian matrix for the given joint positions using the pk_serial_chain.

        Args:
            qpos: Joint positions with shape ``(dof,)`` or ``(batch_size, dof)``
                in public :attr:`joint_names` order. The selected chain's joint
                values are extracted and reordered by name. A narrower vector
                containing exactly the serial chain's joints is also accepted
                in serial-chain parameter order. When both widths match, public
                state order takes precedence. None evaluates the zero state.
            end_link_name (str, optional): The name of the end link for which the Jacobian is computed.
                                           Defaults to the last link in the chain.
            root_link_name (str, optional): The name of the root link for which the Jacobian is computed.
                                            Defaults to the first link in the chain.
            locations (torch.Tensor | np.ndarray, optional): Offset points relative to the end-effector
                                                                   frame for which the Jacobian is computed.
                                                                   Shape can be (batch_size, 3) or (3,) for a single offset.
                                                                   Defaults to None (origin of the end-effector frame).
            jac_type: ``full`` returns all six rows; ``trans`` returns the
                translational rows and ``rot`` the rotational rows. Defaults to
                ``full``.

        Raises:
            RuntimeError: If the pk_chain is not initialized.
            ValueError: If ``jac_type`` is invalid, the joint-state shape does
                not match the articulation or selected chain, or the chain
                contains joint names absent from the public state.

        Returns:
            Jacobian with shape ``(batch_size, 6, chain_dof)`` for ``full`` or
            ``(batch_size, 3, chain_dof)`` for ``trans``/``rot``. A one-dimensional
            input has batch size one. Columns follow the selected serial chain's
            ``get_joint_parameter_names()`` order, not the public state order;
            sibling joints outside the selected chain have no columns.
        """
        if self.pk_chain is None:
            logger.log_error("pk_chain is not initialized for this articulation.")

        state_joint_names = tuple(self.joint_names)
        if qpos is None:
            qpos = torch.zeros(len(state_joint_names), device=self.device)

        # Ensure qpos is a tensor on the correct device
        qpos = torch.as_tensor(qpos, dtype=torch.float32, device=self.device)
        if qpos.ndim not in (1, 2):
            raise ValueError("qpos must have shape (joints,) or (batch_size, joints).")

        # Default root and end link names if not provided
        frame_names = self.pk_chain.get_frame_names(exclude_fixed=False)
        if root_link_name is None:
            root_link_name = frame_names[0]  # Default to the first frame
        if end_link_name is None:
            end_link_name = frame_names[-1]  # Default to the last frame

        # Create pk_serial_chain
        pk_serial_chain = create_pk_serial_chain(
            chain=self.pk_chain,
            root_link_name=root_link_name,
            end_link_name=end_link_name,
            device=self.device,
        )

        serial_joint_names = tuple(pk_serial_chain.get_joint_parameter_names())
        state_joint_ids = {name: index for index, name in enumerate(state_joint_names)}
        missing_joint_names = set(serial_joint_names) - state_joint_ids.keys()
        if missing_joint_names:
            raise ValueError(
                "Serial-chain joints are absent from public joint_names: "
                f"{sorted(missing_joint_names)}."
            )
        if qpos.shape[-1] == len(state_joint_names):
            joint_ids = torch.tensor(
                [state_joint_ids[name] for name in serial_joint_names],
                dtype=torch.long,
                device=self.device,
            )
            qpos = qpos.index_select(-1, joint_ids)
        elif qpos.shape[-1] != len(serial_joint_names):
            raise ValueError(
                f"qpos has {qpos.shape[-1]} joints; expected {len(state_joint_names)} "
                "in public joint_names order or "
                f"{len(serial_joint_names)} in serial-chain parameter order."
            )

        # Compute the Jacobian using the kinematics chain
        J = pk_serial_chain.jacobian(th=qpos, locations=locations)

        # Handle jac_type to return the desired part of the Jacobian
        if jac_type == "trans":
            return J[:, :3, :] if J.dim() == 3 else J[:3, :]
        elif jac_type == "rot":
            return J[:, 3:, :] if J.dim() == 3 else J[3:, :]
        elif jac_type == "full":
            return J
        else:
            raise ValueError(
                f"Invalid jac_type '{jac_type}'. Must be 'full', 'trans', or 'rot'."
            )

    def set_visual_material(
        self,
        mat: VisualMaterial,
        env_ids: Sequence[int] | None = None,
        link_names: List[str] | None = None,
        shared: bool = False,
        update_default: bool = False,
    ) -> None:
        """Set visual material for the rigid object.

        Args:
            mat (VisualMaterial): The material to set.
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.
            link_names (List[str] | None, optional): List of link names to apply the material to. If None, applies to all links.
            shared (bool, optional): Whether to share the material instance across links and environments. Defaults to False.
            update_default: Whether the assigned material should become the baseline
                restored by :meth:`reset`. Defaults to False.
        """
        binding = getattr(self, "_visual_binding", None)
        if binding is not None:
            requested = self.link_names if link_names is None else link_names
            replaced = [name for name in requested if name in binding.groups]
            if replaced:
                binding.set_material(
                    mat,
                    env_ids,
                    link_names=replaced,
                    shared=shared,
                    update_default=update_default,
                )
            link_names = [name for name in requested if name not in binding.groups]
            if not link_names:
                return
        local_env_ids = self._all_indices if env_ids is None else env_ids
        link_names = self.link_names if link_names is None else link_names

        if shared:
            if len(local_env_ids) != self.num_instances:
                logger.log_error(f"Cannot share material instance for partial env_ids.")

            for link_name in link_names:
                mat_inst = mat.create_instance(f"{mat.uid}_{self.uid}_{link_name}")
                for i, env_idx in enumerate(local_env_ids):
                    if self.is_spawn_bound:
                        self._entities[env_idx].set_material_inst(
                            link_name, mat_inst.mat
                        )
                    else:
                        self._entities[env_idx].set_material(link_name, mat_inst.mat)
                    self._visual_material[env_idx][link_name] = mat_inst
                    if update_default:
                        self._original_visual_material[env_idx][link_name] = (
                            _capture_render_materials(
                                self._entities[env_idx].get_render_body(link_name)
                            )
                        )
                        self._original_visual_material_inst[env_idx][
                            link_name
                        ] = mat_inst
            self.is_shared_visual_material = True
        else:
            for i, env_idx in enumerate(local_env_ids):
                for link_name in link_names:
                    mat_inst = mat.create_instance(
                        f"{mat.uid}_{self.uid}_{link_name}_{env_idx}"
                    )
                    if self.is_spawn_bound:
                        self._entities[env_idx].set_material_inst(
                            link_name, mat_inst.mat
                        )
                    else:
                        self._entities[env_idx].set_material(link_name, mat_inst.mat)
                    self._visual_material[env_idx][link_name] = mat_inst
                    if update_default:
                        self._original_visual_material[env_idx][link_name] = (
                            _capture_render_materials(
                                self._entities[env_idx].get_render_body(link_name)
                            )
                        )
                        self._original_visual_material_inst[env_idx][
                            link_name
                        ] = mat_inst
            self.is_shared_visual_material = False

    def get_visual_material_inst(
        self,
        env_ids: Sequence[int] | None = None,
        link_names: List[str] | None = None,
    ) -> List[Dict[str, VisualMaterialInst]]:
        """Get visual material instances for the rigid object.

        Args:
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.
            link_names (List[str] | None, optional): List of link names to filter materials. If None, returns materials for all links.
        Returns:
            List[Dict[str, VisualMaterialInst]]: A list where each element corresponds to an environment and contains a dictionary mapping link names to their VisualMaterialInst.
        """
        binding = getattr(self, "_visual_binding", None)
        if binding is not None:
            ids = binding.indices(env_ids)
            names = self.link_names if link_names is None else link_names
            overrides = {
                name: binding.material_instances(ids, name)
                for name in names
                if name in binding.groups
            }
            return [
                {
                    name: (
                        overrides[name][row]
                        if name in overrides
                        else self._visual_material[env].get(name)
                    )
                    for name in names
                }
                for row, env in enumerate(ids)
            ]
        if env_ids is None and link_names is None:
            return self._visual_material

        local_env_ids = self._all_indices if env_ids is None else env_ids
        link_names = self.link_names if link_names is None else link_names

        result = []
        for i, env_idx in enumerate(local_env_ids):
            if link_names is None:
                result.append(self._visual_material[env_idx])
            else:
                mat_dict = {
                    link_name: self._visual_material[env_idx][link_name]
                    for link_name in link_names
                    if link_name in self._visual_material[env_idx]
                }
                result.append(mat_dict)
        return result

    def _initialize_existing_visual_material(self) -> None:
        """Wrap asset-parsed materials during articulation construction.

        The public material mapping stores one representative material per link.
        For links with multiple mesh segments, the first segment with a valid
        material is registered. Segment-specific materials remain available
        through :meth:`get_existing_visual_material`.
        """
        self._original_visual_material = [{} for _ in self._entities]
        self._original_visual_material_inst = [{} for _ in self._entities]
        for env_idx, entity in enumerate(self._entities):
            for link_name in self.link_names:
                render_body = entity.get_render_body(link_name)
                if render_body is None:
                    continue
                original_materials = _capture_render_materials(render_body)
                self._original_visual_material[env_idx][link_name] = original_materials
                wrapped = _wrap_first_render_material(original_materials)
                if wrapped is not None:
                    self._visual_material[env_idx][link_name] = wrapped
                    self._original_visual_material_inst[env_idx][link_name] = wrapped

    def restore_visual_material(
        self,
        env_ids: Sequence[int] | None = None,
        link_names: List[str] | None = None,
    ) -> None:
        """Restore visual materials captured when the articulation was created.

        Args:
            env_ids: Environment indices. If None, all instances are restored.
            link_names: Links to restore. If None, all links are restored.
        """
        binding = getattr(self, "_visual_binding", None)
        if binding is not None:
            binding.restore_materials(env_ids, link_names)
        if not hasattr(self, "_original_visual_material"):
            return
        local_env_ids = self._all_indices if env_ids is None else env_ids
        local_link_names = self.link_names if link_names is None else link_names
        for env_idx in local_env_ids:
            for link_name in local_link_names:
                original_materials = self._original_visual_material[env_idx].get(
                    link_name
                )
                if original_materials is None:
                    continue
                render_body = self._entities[env_idx].get_render_body(link_name)
                if render_body is None:
                    continue
                _restore_render_materials(render_body, original_materials)
                original_inst = self._original_visual_material_inst[env_idx].get(
                    link_name
                )
                if original_inst is None:
                    self._visual_material[env_idx].pop(link_name, None)
                else:
                    self._visual_material[env_idx][link_name] = original_inst
        self.is_shared_visual_material = False

    def get_existing_visual_material(
        self,
        env_ids: Sequence[int] | None = None,
        link_names: List[str] | None = None,
        shared: bool = False,
    ) -> List[Dict[str, List[ReuseSegmentState]]]:
        """Build reuse state from materials dexsim parsed onto each link's render body.

        Each segment keeps its original material for restoration. Segments on the
        same link share one working material so randomized property updates happen
        once per link instead of once per mesh segment.

        Args:
            env_ids: Environment indices. If None, all instances are used.
            link_names: Links to include. If None, all links are used.
            shared: If True, build state for the first env only.

        Returns:
            Per-env dict mapping link name to per-segment :obj:`ReuseSegmentState`.

        Raises:
            ValueError: If a link/segment has no material or no retrievable template.
        """
        if shared:
            local_env_ids = [self._all_indices[0]]
        else:
            local_env_ids = self._all_indices if env_ids is None else list(env_ids)
        link_names = self.link_names if link_names is None else list(link_names)

        if not hasattr(self, "_original_visual_material"):
            self._original_visual_material = [{} for _ in self._entities]
        for env_idx in local_env_ids:
            for link_name in link_names:
                if link_name in self._original_visual_material[env_idx]:
                    continue
                render_body = self._entities[env_idx].get_render_body(link_name)
                if render_body is not None:
                    self._original_visual_material[env_idx][link_name] = (
                        _capture_render_materials(render_body)
                    )

        per_env: List[Dict[str, List[ReuseSegmentState]]] = []
        for env_idx in local_env_ids:
            link_map: Dict[str, List[ReuseSegmentState]] = {}
            for link_name in link_names:
                if self._entities[env_idx].get_render_body(link_name) is None:
                    raise ValueError(
                        f"Articulation '{self.uid}' link '{link_name}' has no render body."
                    )
                segments: List[ReuseSegmentState] = []
                working_inst = None
                for mesh_id, original_inst in enumerate(
                    self._original_visual_material[env_idx][link_name]
                ):
                    if original_inst is None:
                        raise ValueError(
                            f"Articulation '{self.uid}' link '{link_name}' segment {mesh_id} has no material."
                        )
                    template = original_inst.get_template()
                    if template is None:
                        raise ValueError(
                            f"Articulation '{self.uid}' link '{link_name}' material has no template."
                        )
                    if working_inst is None:
                        working_name = f"{self.uid}_reuse_{env_idx}_{link_name}"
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
                link_map[link_name] = segments
            per_env.append(link_map)
        binding = getattr(self, "_visual_binding", None)
        if binding is not None:
            for row, env in enumerate(local_env_ids):
                for name in link_names:
                    if name in binding.groups:
                        per_env[row][name] = binding.reuse_materials(int(env), name)
            if not any(segments for row in per_env for segments in row.values()):
                raise TypeError("Selected visuals have no reusable mesh materials.")
        return per_env

    def apply_render_material_inst(
        self,
        env_idx: int,
        mat_inst: MaterialInst,
        link_name: str,
        mesh_id: int = 0,
    ) -> None:
        """Swap a dexsim MaterialInst onto a link's render-body segment for the given env.

        Args:
            env_idx: Environment index.
            mat_inst: dexsim ``MaterialInst`` to attach.
            link_name: Link whose render body receives the material.
            mesh_id: Render-body segment index.
        """
        binding = getattr(self, "_visual_binding", None)
        if binding is not None and link_name in binding.groups:
            binding.apply_material_inst(env_idx, mat_inst, mesh_id, link_name)
            return
        _set_render_material(
            self._entities[env_idx].get_render_body(link_name), mesh_id, mat_inst
        )
        if mesh_id == 0:
            current = self._visual_material[env_idx].get(link_name)
            if current is None or not _is_same_material_inst(current.mat, mat_inst):
                wrapped = _wrap_first_render_material([mat_inst])
                if wrapped is None:
                    self._visual_material[env_idx].pop(link_name, None)
                else:
                    self._visual_material[env_idx][link_name] = wrapped

    def set_physical_visible(
        self,
        visible: bool = True,
        link_names: List[str] | None = None,
        rgba: Sequence[float] | None = None,
    ):
        """set collision

        Args:
            visible (bool, optional): is collision body visible. Defaults to True.
            link_names (List[str] | None, optional): links to set visibility. Defaults to None.
            rgba (Sequence[float] | None, optional): collision body visible rgba. It will be defined at the first time the function is called. Defaults to None.
        """
        rgba = rgba if rgba is not None else (0.8, 0.2, 0.2, 0.7)
        if len(rgba) != 4:
            logger.log_error(f"Invalid rgba {rgba}, should be a sequence of 4 floats.")
        rgba = np.array(
            [
                rgba[0],
                rgba[1],
                rgba[2],
                rgba[3],
            ]
        )
        link_names = self.link_names if link_names is None else link_names

        if self.is_spawn_bound:
            for env_idx in self._all_indices:
                entity = self._entities[env_idx]
                for link_name in link_names:
                    self._spawn_result.set_physical_visible(
                        (entity, link_name), rgba, visible
                    )
            for link_name in link_names:
                self._has_collision_visible_node_dict[link_name] = True
            return

        # create collision visible node if not exist
        if visible:
            for i, env_idx in enumerate(self._all_indices):
                for link_name in link_names:
                    if self._has_collision_visible_node_dict[link_name] is False:
                        create_physical_visible_node(
                            self._entities[env_idx], rgba, link_name
                        )
                        self._has_collision_visible_node_dict[link_name] = True

        # set visibility
        for i, env_idx in enumerate(self._all_indices):
            for link_name in link_names:
                set_physical_visible(self._entities[env_idx], visible, link_name)

    def set_fix_base(
        self,
        fix: bool = True,
        env_ids: Sequence[int] | None = None,
    ) -> None:
        """Set whether the base of the articulation is fixed.

        Args:
            fix (bool, optional): Whether to fix the base. Defaults to True.
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids
        for i, env_idx in enumerate(local_env_ids):
            set_articulation_flag(
                self._entities[env_idx], ArticulationFlag.FIX_BASE, fix
            )

    def set_self_collision(
        self,
        enable: bool = False,
        env_ids: Sequence[int] | None = None,
    ) -> None:
        """Set whether self-collision is enabled for the articulation.

        Args:
            enable (bool, optional): Whether to enable self-collision. Defaults to True.
            env_ids (Sequence[int] | None, optional): Environment indices. If None, then all indices are used.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids
        for i, env_idx in enumerate(local_env_ids):
            set_articulation_flag(
                self._entities[env_idx],
                ArticulationFlag.DISABLE_SELF_COLLISION,
                not enable,
            )

    def set_gravity(
        self,
        enable: bool = True,
        env_ids: Sequence[int] | None = None,
    ) -> None:
        """Set whether gravity is enabled for the articulation.

        Args:
            enable: Whether to enable gravity. Defaults to True.
            env_ids: Environment indices. If None, all environments are used.
        """
        local_env_ids = self._all_indices if env_ids is None else env_ids
        for env_idx in local_env_ids:
            set_gravity_enabled(self._entities[env_idx], enable)

    def destroy(self) -> None:
        if self.is_declared or self.is_spawn_bound:
            # The finalized Scene is the sole owner of native lifetime.
            return
        destroy_articulation_entities(
            self._world,
            self._ps,
            self._entities,
            is_newton=self._data.is_newton_backend,
        )


__all__ = ["ArticulationData", "Articulation", "ArticulationJointKinematics"]
