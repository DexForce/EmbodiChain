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

"""Production simulation assembly for Gym-backed Task Programs.

This module owns the reusable live wiring between declarative simulation
bindings and :class:`TaskProgramEnvironmentAdapter`.  A task supplies one
immutable registration; this factory constructs the motion generator,
atomic-skill engine, planning observation port, effect-evidence providers,
and segment-policy port without task-local motion code.

The resulting runtime is intentionally Gym-only.  Its buffered command sink
must remain attached to :class:`TaskProgramDemoBridge`, which advances the shared
clock only after an ordinary ``env.step()`` consumes a yielded command.  It is
therefore an internal Task Program executor, not a third user-facing action
entry point.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, MutableMapping
from copy import deepcopy
from dataclasses import dataclass, fields
import math
from weakref import ReferenceType, ref, proxy
from types import MappingProxyType
from typing import Literal, Protocol, TYPE_CHECKING

import torch

from embodichain.lab.sim.evidence import PhysicalEvidenceRequest, PhysicalEvidenceBatch
from embodichain.lab.sim.atomic_skills.grip_evidence import GripEvidenceObservationPort

from embodichain.lab.gym.envs.expert_trajectory import JointCommandMode
from embodichain.lab.sim.atomic_skills import (
    AtomicSkillEngine,
    EntityState,
    ObservedArticulationJointState,
    PlanningContext,
    RobotObservation,
    SceneProvider,
    SceneSnapshot,
    TaskState,
)
from embodichain.lab.sim.motion.motion_generator import MotionGenCfg, MotionGenerator
from embodichain.planner_registry import resolve_planner_type
from embodichain.lab.sim.motion.planners import (
    BasePlannerCfg,
    CuroboAutoGenCfg,
    CuroboPlannerCfg,
    CuroboWorldCfg,
    ToppraPlannerCfg,
)
from embodichain.lab.task_program.compiler.lowering import (
    RegisteredSemanticLowerer,
)
from embodichain.lab.task_program.semantics.evidence import (
    ControlPartRobotEvidenceSource,
    ControlPartSimulationEvidenceProvider,
    EffectEvidenceProvider,
    EffectEvidenceCollectionContext,
    EffectEvidenceQueryValue,
    EffectEvidenceBatch,
    SceneArticulationEvidenceProvider,
)
from embodichain.lab.task_program.runtime.parallel_executor import (
    ParallelCommandSafetyValidator,
)
from embodichain.lab.task_program.semantics.profiles import (
    ControlPartEndpoint,
    RobotSkillProfile,
)
from embodichain.lab.task_program.semantics.scene import (
    SceneCollisionRole,
    SceneCollisionWorldMode,
    RegistrySceneProvider,
    SceneRegistry,
)

from embodichain.lab.gym.envs.task_program.bridge import (
    EnvironmentStepClock,
    TaskProgramDemoBridge,
    GymPlanningObservationProvider,
)
from ..catalog import SimulationTaskProgramRegistration
from ..environment import (
    TaskProgramEnvironmentAdapter,
    TaskProgramEnvironmentFactory,
    PlanningObservationPort,
)
from ._calibrated import _CalibratedCommands, _PlanningRobot
from .policies import SimulationSegmentPolicyPort
from .stability import SimulationStabilityConditionCfg

if TYPE_CHECKING:
    from embodichain.lab.sim.objects import Robot
    from embodichain.lab.sim.sim_manager import SimulationManager
    from embodichain.lab.sim.utility.grasp_geometry import RobotHandGeometryCfg
    from embodichain.toolkits.graspkit import GraspPoseGenerator


MotionGeneratorFactory = Callable[[], MotionGenerator]
"""Zero-argument factory that must return one fresh motion generator."""


@dataclass
class _RuntimeOwner:
    closed: bool = False

    def require_open(self) -> None:
        if self.closed:
            raise RuntimeError("Simulation Task Program runtime resources are closed.")


def _runtime_scope_validator(
    require_open: Callable[[], None] | None,
    runtime_scope_guard: Callable[[], None] | None,
) -> Callable[[], None]:
    """Bind lifetime and optional host authority into one read-only check."""
    if runtime_scope_guard is not None and not callable(runtime_scope_guard):
        raise TypeError("runtime_scope_guard must be callable or None.")

    def validate() -> None:
        if require_open is not None:
            require_open()
        if runtime_scope_guard is not None:
            runtime_scope_guard()

    return validate


class _OwnedEffectEvidenceProvider(EffectEvidenceProvider):
    """Keep factory-provided live evidence inside the factory lifetime."""

    def __init__(self, provider: EffectEvidenceProvider, owner: _RuntimeOwner) -> None:
        self._provider = provider
        self._owner = owner
        self.provider_id = provider.provider_id
        self.revision = provider.revision

    def collect(
        self,
        queries: tuple[EffectEvidenceQueryValue, ...],
        context: EffectEvidenceCollectionContext,
    ) -> Mapping[str, EffectEvidenceBatch]:
        self._owner.require_open()
        return self._provider.collect(queries, context)


class _OwnedGripEvidenceProvider(_OwnedEffectEvidenceProvider):
    """Forward only an explicitly declared physical observation capability."""

    def __init__(
        self,
        provider: EffectEvidenceProvider,
        owner: _RuntimeOwner,
        scope_guard: Callable[[], None],
    ) -> None:
        if not isinstance(provider, GripEvidenceObservationPort):
            raise TypeError("Grip observation forwarding requires its explicit port.")
        super().__init__(provider, owner)
        self._grip_port = provider
        self._scope_guard = scope_guard

    def capture_grip_observation(
        self, request: PhysicalEvidenceRequest, *, object_id: str, control_part: str
    ) -> tuple[PhysicalEvidenceBatch, dict[str, object]]:
        self._owner.require_open()
        self._scope_guard()
        try:
            return self._grip_port.capture_grip_observation(
                request, object_id=object_id, control_part=control_part
            )
        finally:
            self._owner.require_open()
            self._scope_guard()


def _planner_cfg_from_config(
    value: Mapping[str, object] | None,
    *,
    robot_uid: str,
) -> BasePlannerCfg | None:
    """Build one typed planner config from an execution-policy declaration.

    The robot UID and simulation-manager instance are runtime-owned values and
    are deliberately excluded from the serialized policy.  cuRobo's live
    collision objects are likewise attached by the simulation factory after
    the selected environment has been initialized.
    """
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("planner_config must be a mapping or None.")
    unknown = sorted(set(value).difference({"type", "config"}))
    if unknown:
        raise ValueError(f"planner_config contains unsupported fields: {unknown}.")
    planner_type = value.get("type")
    if type(planner_type) is not str or not planner_type:
        raise ValueError("planner_config.type must be a non-empty string.")
    _, cfg_type = resolve_planner_type(planner_type)
    options = value.get("config", {})
    if not isinstance(options, Mapping):
        raise TypeError("planner_config.config must be a mapping.")
    options = deepcopy(dict(options))
    reserved = sorted(
        {"planner_type", "robot_uid", "sim_instance_id"}.intersection(options)
    )
    if reserved:
        raise ValueError(
            "planner_config.config cannot override runtime-owned fields: "
            f"{reserved}."
        )

    if planner_type == "curobo":
        if "world" in options:
            world = options["world"]
            if not isinstance(world, Mapping):
                raise TypeError("planner_config.config.world must be a mapping.")
            world = deepcopy(dict(world))
            if "rigid_objects" in world:
                raise ValueError(
                    "planner_config.config.world.rigid_objects is runtime-owned; "
                    "declare scene collision roles instead."
                )
            if "dynamic_obstacle_names" in world:
                raise ValueError(
                    "planner_config.config.world.dynamic_obstacle_names is "
                    "runtime-owned; declare dynamic scene collision roles instead."
                )
            options["world"] = CuroboWorldCfg(**world)
        if "auto_gen" in options:
            auto_gen = options["auto_gen"]
            if not isinstance(auto_gen, Mapping):
                raise TypeError("planner_config.config.auto_gen must be a mapping.")
            options["auto_gen"] = CuroboAutoGenCfg(**deepcopy(dict(auto_gen)))

    try:
        planner_cfg = cfg_type(robot_uid=robot_uid, **options)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid planner_config for planner type {planner_type!r}: {exc}"
        ) from exc
    planner_cfg.validate()
    return planner_cfg


class SimulationTaskProgramEnvironment(Protocol):
    """Minimal Gym environment surface used by the simulation factory."""

    sim: SimulationManager
    robot: Robot

    @property
    def step_dt(self) -> float:
        """Return the authoritative Gym control cadence in seconds."""


def _positive_finite(value: float, *, field_name: str) -> float:
    """Validate one positive finite real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number.")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise ValueError(f"{field_name} must be finite and positive.")
    return normalized


def _non_negative_finite(value: float, *, field_name: str) -> float:
    """Validate one non-negative finite real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number.")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized < 0.0:
        raise ValueError(f"{field_name} must be finite and non-negative.")
    return normalized


def _robot_uid(robot: Robot) -> str:
    """Return one strict live robot UID."""
    uid = getattr(robot, "uid", None)
    if type(uid) is not str or not uid or uid != uid.strip():
        raise ValueError(
            "robot.uid must be a non-empty string without outer whitespace."
        )
    return uid


def _full_robot_tensor(
    robot: Robot,
    getter_name: str,
    *,
    required: bool,
    reference: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Read and validate one full-robot floating state tensor."""
    getter = getattr(robot, getter_name, None)
    if not callable(getter):
        if required:
            raise TypeError(f"robot must provide {getter_name}().")
        return None
    value = getter()
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"robot.{getter_name}() must return a torch.Tensor.")
    if not value.is_floating_point() or value.dim() != 2:
        raise ValueError(
            f"robot.{getter_name}() must return floating shape (B, robot_dof)."
        )
    if value.shape[0] == 0 or value.shape[1] == 0:
        raise ValueError(f"robot.{getter_name}() dimensions must be non-zero.")
    if reference is not None and (
        value.shape != reference.shape or value.device != reference.device
    ):
        raise ValueError(
            f"robot.{getter_name}() must match robot.get_qpos() shape and device."
        )
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"robot.{getter_name}() must contain only finite values.")
    return value.clone()


class SharedTickSceneProvider(SceneProvider):
    """Share one immutable scene snapshot across consumers in the same tick.

    ``RegistrySceneProvider`` is stateful: every call observes native entities
    and updates material-change baselines.  Planning observations and multiple
    evidence providers can legitimately request the same timestamp.  This
    wrapper always delegates one full-batch request per tick, then returns the
    exact snapshot or an owned ordered-row projection to later consumers.

    Args:
        delegate: Authoritative native scene observer.
        full_env_ids: Complete ordered environment identity selection.
        require_open: Optional host-lifetime check, called before cached or live reads.
        runtime_scope_guard: Optional host epoch validator, checked around cached
            or live reads without acquiring additional physical data.
    """

    def __init__(
        self,
        delegate: RegistrySceneProvider,
        full_env_ids: torch.Tensor,
        *,
        require_open: Callable[[], None] | None = None,
        runtime_scope_guard: Callable[[], None] | None = None,
    ) -> None:
        if type(delegate) is not RegistrySceneProvider:
            raise TypeError("delegate must be exactly RegistrySceneProvider.")
        if (
            not isinstance(full_env_ids, torch.Tensor)
            or full_env_ids.dtype != torch.long
            or full_env_ids.dim() != 1
            or full_env_ids.numel() == 0
        ):
            raise ValueError("full_env_ids must be a non-empty 1D int64 tensor.")
        if torch.unique(full_env_ids).numel() != full_env_ids.numel():
            raise ValueError("full_env_ids must be unique.")
        self._validate_scope = _runtime_scope_validator(
            require_open, runtime_scope_guard
        )
        self._delegate = delegate
        self._full_env_ids = full_env_ids.clone()
        self._row_by_env_id = {
            int(env_id): row
            for row, env_id in enumerate(full_env_ids.detach().cpu().tolist())
        }
        self._timestamp: float | None = None
        self._snapshot: SceneSnapshot | None = None

    @property
    def collision_entity_ids(self) -> tuple[str, ...]:
        """Return canonical dynamic collision IDs from the delegate."""
        return self._delegate.collision_entity_ids

    def snapshot(
        self,
        *,
        timestamp: float,
        env_ids: torch.Tensor,
    ) -> SceneSnapshot:
        """Return the single shared snapshot for ``timestamp`` and ``env_ids``."""
        self._validate_scope()
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
            raise TypeError("timestamp must be a real number.")
        normalized_timestamp = float(timestamp)
        if not math.isfinite(normalized_timestamp) or normalized_timestamp < 0.0:
            raise ValueError("timestamp must be finite and non-negative.")
        if (
            not isinstance(env_ids, torch.Tensor)
            or env_ids.dtype != torch.long
            or env_ids.dim() != 1
            or env_ids.numel() == 0
        ):
            raise ValueError("env_ids must be a non-empty 1D int64 tensor.")
        if torch.unique(env_ids).numel() != env_ids.numel():
            raise ValueError("env_ids must be unique.")
        if env_ids.device != self._full_env_ids.device:
            raise ValueError("env_ids must share the full simulation batch device.")
        try:
            rows = tuple(
                self._row_by_env_id[int(env_id)]
                for env_id in env_ids.detach().cpu().tolist()
            )
        except KeyError as exc:
            raise ValueError(
                f"Environment ID {int(exc.args[0])} is absent from full_env_ids."
            ) from exc

        if self._timestamp is not None:
            if normalized_timestamp < self._timestamp:
                raise ValueError("Shared scene snapshot timestamps must be monotonic.")
            if normalized_timestamp == self._timestamp:
                assert self._snapshot is not None
                result = self._select_rows(self._snapshot, rows)
                self._validate_scope()
                return result

        snapshot = self._delegate.snapshot(
            timestamp=normalized_timestamp,
            env_ids=self._full_env_ids.clone(),
        )
        if not isinstance(snapshot, SceneSnapshot):
            raise TypeError(
                "RegistrySceneProvider.snapshot() must return SceneSnapshot."
            )
        if snapshot.timestamp != normalized_timestamp:
            raise ValueError("Scene snapshot timestamp must match the requested tick.")
        result = self._select_rows(snapshot, rows)
        self._validate_scope()
        self._timestamp = normalized_timestamp
        self._snapshot = snapshot
        return result

    def _select_rows(
        self,
        snapshot: SceneSnapshot,
        rows: tuple[int, ...],
    ) -> SceneSnapshot:
        """Project one cached full-batch snapshot to an ordered row subset."""
        full_size = int(self._full_env_ids.numel())
        if rows == tuple(range(full_size)):
            return snapshot
        entities: dict[str, EntityState] = {}
        for entity_id, state in snapshot.entities.items():
            pose = state.pose
            if pose.dim() == 3:
                if pose.shape[0] != full_size:
                    raise ValueError(
                        f"Scene entity {entity_id!r} batch does not match "
                        "full_env_ids."
                    )
                index = torch.tensor(rows, dtype=torch.long, device=pose.device)
                pose = pose.index_select(0, index)
            entities[entity_id] = EntityState(pose, confidence=state.confidence)

        articulation_joints: dict[tuple[str, str], ObservedArticulationJointState] = {}
        for address, state in snapshot.articulation_joints.items():
            position = state.position
            valid = state.valid_mask
            if position.dim() == 2:
                if position.shape[0] != full_size:
                    raise ValueError(
                        f"Scene articulation joint {address!r} batch does not "
                        "match full_env_ids."
                    )
                index = torch.tensor(rows, dtype=torch.long, device=position.device)
                position = position.index_select(0, index)
                if valid is not None:
                    valid = valid.index_select(0, index.to(valid.device))
            articulation_joints[address] = ObservedArticulationJointState(
                position,
                valid,
            )

        revisions = snapshot.collision_world_revisions(full_size)
        return SceneSnapshot(
            timestamp=snapshot.timestamp,
            version=snapshot.version,
            entities=entities,
            collision_world_revision=tuple(revisions[row] for row in rows),
            collision_entity_ids=snapshot.collision_entity_ids,
            articulation_joints=articulation_joints,
        )


class SimulationPlanningObservationProvider(GymPlanningObservationProvider):
    """Gym planning observations backed by live robot and shared scene state.

    Args:
        robot: Live robot supplying the synchronized observation.
        scene_provider: Provider sharing scene observations within a host tick.
        clock: Environment control clock.
        env_ids: Stable IDs in native robot row order.
        owner_token: Factory identity used to reject mixed runtime components.
        runtime_scope_guard: Optional host epoch/lifetime validator. It must read
            no robot/sensor state and must not advance simulation.
        capture_command_targets: Capture owned controller targets for profiles
            declaring reference-conditioned handoffs; otherwise avoid those reads.
        capture_root_pose: Capture the robot's arena-local root transform in
            each observation. The default leaves ``RobotObservation.root_pose``
            unset and performs no root-pose query.
        hold_qpos_source: Use the latest captured observation by default, or
            explicitly read live controller position targets for normal holds.
    """

    def __init__(
        self,
        robot: Robot,
        scene_provider: SharedTickSceneProvider,
        clock: EnvironmentStepClock,
        env_ids: torch.Tensor,
        *,
        owner_token: object,
        runtime_scope_guard: Callable[[], None] | None = None,
        capture_root_pose: bool = False,
        capture_command_targets: bool = False,
        hold_qpos_source: Literal["observed", "drive_target"] = "observed",
    ) -> None:
        if type(scene_provider) is not SharedTickSceneProvider:
            raise TypeError("scene_provider must be exactly SharedTickSceneProvider.")
        if type(clock) is not EnvironmentStepClock:
            raise TypeError("clock must be exactly EnvironmentStepClock.")
        if type(capture_command_targets) is not bool:
            raise TypeError("capture_command_targets must be a bool")
        if type(capture_root_pose) is not bool:
            raise TypeError("capture_root_pose must be a bool.")
        if hold_qpos_source not in ("observed", "drive_target"):
            raise ValueError("hold_qpos_source must be observed or drive_target.")
        validate_scope = _runtime_scope_validator(
            (
                owner_token.require_open
                if isinstance(owner_token, _RuntimeOwner)
                else None
            ),
            runtime_scope_guard,
        )
        validate_scope()
        qpos = _full_robot_tensor(robot, "get_qpos", required=True)
        assert qpos is not None
        if (
            not isinstance(env_ids, torch.Tensor)
            or env_ids.dtype != torch.long
            or env_ids.dim() != 1
            or env_ids.numel() == 0
            or bool((env_ids < 0).any())
            or bool((env_ids >= qpos.shape[0]).any())
        ):
            raise ValueError("env_ids must be nonempty int64 indices into robot rows.")
        if env_ids.device != qpos.device:
            raise ValueError("env_ids and robot qpos must share a device.")
        if torch.unique(env_ids).numel() != env_ids.numel():
            raise ValueError("env_ids must be unique.")
        self._robot = robot
        self.controller_action_factory: _CalibratedCommands | None = None
        self._world_batch_size = qpos.shape[0]
        self.joint_transition_check: (
            Callable[[torch.Tensor, torch.Tensor], None] | None
        ) = None
        self.parked_hold: (
            Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None
        ) = None
        self.controller_hold_check: (
            Callable[[torch.Tensor, torch.Tensor], None] | None
        ) = None
        self._scene_provider = scene_provider
        self._clock = clock
        self._env_ids = env_ids.clone()
        self._owner_token = owner_token
        self._validate_scope = validate_scope
        self._capture_root_pose = capture_root_pose
        self._capture_command_targets = capture_command_targets
        self._hold_qpos_source = hold_qpos_source
        super().__init__(self._capture)

    @property
    def scene_provider(self) -> SharedTickSceneProvider:
        """Return the snapshot-sharing scene provider used by evidence ports."""
        return self._scene_provider

    @property
    def env_ids(self) -> torch.Tensor:
        """Return stable ordered simulation row IDs."""
        return self._env_ids.clone()

    def is_owned_by(self, owner_token: object) -> bool:
        """Return whether this provider belongs to one factory instance."""
        return self._owner_token is owner_token

    def validate_runtime_scope(self) -> None:
        """Validate factory lifetime and the explicit host scope without data reads."""
        self._validate_scope()

    def current_qpos(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Return owned cached joints only while their runtime scope is current.

        Args:
            env_ids: Ordered subset of this provider's stable environment IDs.

        Returns:
            Owned cached positions without querying the robot.
        """
        self.validate_runtime_scope()
        result = super().current_qpos(env_ids)
        self.validate_runtime_scope()
        return result

    def hold_qpos(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Return the configured source for unaddressed robot joint holds.

        The default delegates to the latest captured observation without a new
        robot read. ``drive_target`` reads controller targets explicitly, keeping
        tracking error from changing an idle manipulator's commanded position.

        Args:
            env_ids: Ordered subset of this provider's stable environment IDs.

        Returns:
            Owned full hold positions in the requested order.
        """
        if self._hold_qpos_source == "observed":
            return self.current_qpos(env_ids)
        self.validate_runtime_scope()
        if (
            not isinstance(env_ids, torch.Tensor)
            or env_ids.dtype != torch.long
            or env_ids.dim() != 1
            or env_ids.numel() == 0
        ):
            raise ValueError("env_ids must be a non-empty one-dimensional long tensor.")
        if env_ids.device != self._env_ids.device:
            raise ValueError("env_ids must share the simulation environment device.")
        if torch.unique(env_ids).numel() != env_ids.numel():
            raise ValueError("env_ids must be unique.")
        row_by_id = {
            int(env_id): row
            for row, env_id in enumerate(self._env_ids.detach().cpu().tolist())
        }
        try:
            rows = [
                row_by_id[int(env_id)] for env_id in env_ids.detach().cpu().tolist()
            ]
        except KeyError as exc:
            raise ValueError(
                f"Environment ID {int(exc.args[0])} is absent from the simulation."
            ) from exc
        target_qpos = self._robot.get_qpos(target=True)
        if (
            not isinstance(target_qpos, torch.Tensor)
            or not target_qpos.is_floating_point()
            or target_qpos.shape
            != (self._world_batch_size, int(getattr(self._robot, "dof", 0)))
            or target_qpos.device != self._env_ids.device
            or not bool(torch.isfinite(target_qpos).all().item())
        ):
            raise ValueError(
                "robot.get_qpos(target=True) must return finite floating full-qpos "
                "shape (num_envs, robot_dof) on the simulation device."
            )
        index = self._env_ids.index_select(
            0, torch.tensor(rows, dtype=torch.long, device=self._env_ids.device)
        )
        result = target_qpos.index_select(0, index).clone()
        self.validate_runtime_scope()
        return result

    def _capture(self, task_state: TaskState) -> PlanningContext:
        """Capture one synchronized robot and scene observation."""
        self.validate_runtime_scope()
        qpos = _full_robot_tensor(self._robot, "get_qpos", required=True)
        assert qpos is not None
        if (
            qpos.shape[0] != self._world_batch_size
            or qpos.device != self._env_ids.device
        ):
            raise ValueError("Robot batch shape or device changed after assembly.")
        qvel = _full_robot_tensor(
            self._robot,
            "get_qvel",
            required=False,
            reference=qpos,
        )
        if qvel is None:
            qvel = torch.zeros_like(qpos)
        qeffort = _full_robot_tensor(
            self._robot,
            "get_qf",
            required=False,
            reference=qpos,
        )
        timestamp = self._clock.now()
        scene = self._scene_provider.snapshot(
            timestamp=timestamp,
            env_ids=self._env_ids.clone(),
        )
        root_pose = None
        if self._capture_root_pose:
            root_pose = self._robot.get_local_pose(to_matrix=True)
            if not isinstance(root_pose, torch.Tensor):
                raise TypeError("Robot root observation must be a tensor.")
            root_pose = root_pose.to(qpos)
        context = PlanningContext(
            robot=RobotObservation(
                timestamp=timestamp,
                command_qpos=(
                    self._robot.get_qpos(target=True).index_select(0, self._env_ids)
                    if self._capture_command_targets
                    else None
                ),
                command_qvel=(
                    self._robot.get_qvel(target=True).index_select(0, self._env_ids)
                    if self._capture_command_targets
                    else None
                ),
                qpos=qpos.index_select(0, self._env_ids),
                qvel=qvel.index_select(0, self._env_ids),
                qeffort=(
                    None if qeffort is None else qeffort.index_select(0, self._env_ids)
                ),
                root_pose=(
                    None
                    if root_pose is None
                    else root_pose.index_select(0, self._env_ids)
                ),
            ),
            task=task_state,
            scene=scene,
            env_ids=self._env_ids,
            control_dt=self._clock.step_dt,
        )
        self.validate_runtime_scope()
        return context


class SimulationTaskProgramFactory(TaskProgramEnvironmentFactory):
    """Build every live Task Program component from one task registration.

    Args:
        simulation: Exact live simulation that owns ``robot`` and scene UIDs.
        robot: Exact robot selected for planning and evidence acquisition.
        registration: Frozen scene, profile, and extension declarations.
        step_dt: Authoritative Gym control cadence.
        joint_command_mode: Environment-owned expert joint command mode.
        planner_cfg: Explicit planner configuration.  ``None`` selects TOPPRA
            for ``robot.uid``.
        planner_config: Optional executable-free planner declaration from an
            execution policy. It is converted to ``planner_cfg`` after the
            selected runtime robot is known.
        motion_generator_factory: Optional fresh-generator factory.  It is
            mutually exclusive with ``planner_cfg`` and intended for custom
            planners and isolated tests.
        grasp_pose_generators: Standalone grasp-pose services keyed by grasp
            endpoint target ID, normally a robot control-part name.
        hand_geometry_cfgs: Explicit hand calibration settings keyed by grasp target ID.
        translation_threshold: Material scene translation threshold.
        rotation_threshold: Material scene rotation threshold.
        sensor_suite: Environment-owned mapping used to drive declared support
            sensors through the normal physics-substep lifecycle.

        capture_root_pose: Capture an owned arena-local robot root transform in
            each planning observation. Disabled by default.
        hold_qpos_source: Source for normal controller holds. ``observed`` keeps
            the captured-qpos behavior; ``drive_target`` explicitly reads targets.

    The Gym cadence is attached to each live :class:`PlanningContext`.  Motion
    policy presets describe behavior; they do not own the environment's
    command period.
    """

    def __init__(
        self,
        simulation: SimulationManager,
        robot: Robot,
        registration: SimulationTaskProgramRegistration,
        *,
        step_dt: float,
        joint_command_mode: JointCommandMode = "position",
        planner_cfg: BasePlannerCfg | None = None,
        motion_generator_factory: MotionGeneratorFactory | None = None,
        grasp_pose_generators: Mapping[str, GraspPoseGenerator] | None = None,
        hand_geometry_cfgs: Mapping[str, RobotHandGeometryCfg] | None = None,
        translation_threshold: float = 1.0e-4,
        rotation_threshold: float = 1.0e-3,
        sensor_suite: MutableMapping[str, object] | None = None,
        capture_root_pose: bool = False,
        hold_qpos_source: Literal["observed", "drive_target"] = "observed",
    ) -> None:
        if type(registration) is not SimulationTaskProgramRegistration:
            raise TypeError(
                "registration must be exactly SimulationTaskProgramRegistration."
            )
        if type(capture_root_pose) is not bool:
            raise TypeError("capture_root_pose must be a bool.")
        if hold_qpos_source not in ("observed", "drive_target"):
            raise ValueError("hold_qpos_source must be observed or drive_target.")
        registration.assert_unchanged()
        selected_scene_binding = registration.scene_binding
        selected_profile_binding = registration.robot_profile_binding
        selected_endpoint_adapters = dict(registration.endpoint_adapter_map)
        selected_settle_presets = registration.settle_presets
        if planner_cfg is not None and motion_generator_factory is not None:
            raise ValueError(
                "planner_cfg and motion_generator_factory are mutually exclusive."
            )
        if planner_cfg is not None and not isinstance(planner_cfg, BasePlannerCfg):
            raise TypeError("planner_cfg must be a BasePlannerCfg or None.")
        if motion_generator_factory is not None and not callable(
            motion_generator_factory
        ):
            raise TypeError("motion_generator_factory must be callable or None.")
        if grasp_pose_generators is not None and not isinstance(
            grasp_pose_generators, Mapping
        ):
            raise TypeError("grasp_pose_generators must be a mapping or None.")
        if hand_geometry_cfgs is not None and not isinstance(
            hand_geometry_cfgs, Mapping
        ):
            raise TypeError("hand_geometry_cfgs must be a mapping or None.")
        if joint_command_mode not in ("position", "position_velocity"):
            raise ValueError(
                "joint_command_mode must be 'position' or 'position_velocity'."
            )

        self._environment_ref = None
        robot_uid = _robot_uid(robot)
        get_robot = getattr(simulation, "get_robot", None)
        if not callable(get_robot):
            raise TypeError("simulation must provide get_robot().")
        if isinstance(robot, _PlanningRobot):
            robot.validate_ownership(simulation)
            if joint_command_mode != "position" or capture_root_pose:
                raise ValueError(
                    "Independent arms require position commands and have no shared root pose"
                )
            if planner_cfg is not None and planner_cfg.planner_type not in (
                "toppra",
                "trapezoidal",
            ):
                raise ValueError(
                    "Independent arm planning supports TOPPRA or trapezoidal planners"
                )
        elif get_robot(robot_uid) is not robot:
            raise ValueError(
                f"simulation.get_robot({robot_uid!r}) must return the exact "
                "selected robot."
            )
        selected_planner_cfg = deepcopy(planner_cfg)
        if (
            selected_planner_cfg is not None
            and selected_planner_cfg.robot_uid != robot_uid
        ):
            raise ValueError(
                f"planner_cfg.robot_uid must equal selected robot UID {robot_uid!r}."
            )

        self._simulation = simulation
        self._robot = robot
        self._registration = registration
        self._scene_binding = selected_scene_binding
        self._robot_profile_binding = selected_profile_binding
        self._step_dt = _positive_finite(step_dt, field_name="step_dt")
        self._joint_command_mode = joint_command_mode
        self._planner_cfg = selected_planner_cfg
        self._motion_generator_factory = motion_generator_factory
        self._grasp_pose_generators = (
            {} if grasp_pose_generators is None else dict(grasp_pose_generators)
        )
        self._hand_geometry_cfgs = (
            {} if hand_geometry_cfgs is None else deepcopy(dict(hand_geometry_cfgs))
        )
        self._endpoint_adapters = selected_endpoint_adapters
        self._translation_threshold = _non_negative_finite(
            translation_threshold,
            field_name="translation_threshold",
        )
        self._rotation_threshold = _non_negative_finite(
            rotation_threshold,
            field_name="rotation_threshold",
        )
        self._owner_token = _RuntimeOwner()
        self._capture_root_pose = capture_root_pose
        self._hold_qpos_source = hold_qpos_source

        qpos = _full_robot_tensor(robot, "get_qpos", required=True)
        assert qpos is not None
        self._env_ids = torch.arange(
            qpos.shape[0],
            dtype=torch.long,
            device=qpos.device,
        )
        self._sensor_suite = sensor_suite
        self._support_registry = None
        self._runtime_bridge_ref: ReferenceType[TaskProgramDemoBridge] | None = None
        self._support_clock: EnvironmentStepClock | None = None
        conditions = [
            cfg
            for cfg in selected_settle_presets.values()
            if type(cfg) is SimulationStabilityConditionCfg
        ]
        if any(cfg.support_sensor is not None for cfg in conditions):
            if not isinstance(sensor_suite, MutableMapping):
                raise ValueError(
                    "Supported stability requires the environment sensor suite."
                )
            from embodichain.lab.sim.sensors.support_observation import (
                SupportObservationRegistry,
            )

            self._support_registry = SupportObservationRegistry(
                simulation, acquisition_clock=lambda: simulation.simulation_time
            )
        try:
            self._segment_policy_port = SimulationSegmentPolicyPort(
                simulation,
                robot,
                selected_scene_binding,
                settle_presets=selected_settle_presets,
                env_ids=self._env_ids,
                step_dt=self._step_dt,
                support_registry=self._support_registry,
                sensor_suite=sensor_suite,
            )
        except Exception:
            if self._support_registry is not None:
                self._support_registry.close()
            raise

    def validate_runtime_bridge_creation(self) -> None:
        """Reject an overlapping support bridge before replacing its clock.

        A completed or safely closed segment iterator releases its clock owner.
        Unacknowledged actions retain ownership until the normal abort handshake.
        Non-support factories retain their existing independent assembly behavior.
        """
        self._owner_token.require_open()
        has_cable = any(
            factory.call_id.startswith("simulation.cable_")
            for factory in self._registration.registered_semantic_lowerer_factories
        )
        if (
            self._support_registry is None and not has_cable
        ) or self._runtime_bridge_ref is None:
            return
        previous = self._runtime_bridge_ref()
        if previous is not None and not previous.execution_finished:
            raise RuntimeError(
                "An active support bridge still owns the execution clock; "
                "finish or safely close its segment iterator before creating another bridge."
            )

    def bind_runtime_bridge(self, bridge: TaskProgramDemoBridge) -> None:
        """Retain the successful bridge's support-clock ownership weakly.

        Args:
            bridge: Actual bridge returned by this factory's environment adapter.
        """
        self.validate_runtime_bridge_creation()
        if (
            type(bridge) is not TaskProgramDemoBridge
            or bridge.clock is not self._support_clock
        ):
            raise ValueError(
                "The runtime bridge must use this factory's assembled clock."
            )
        cable = getattr(self, "_pending_cable_runtime", None)
        if cable is not None:
            bridge.post_policy_port._cable_runtime = cable
        if self._support_registry is not None or cable is not None:
            self._runtime_bridge_ref = ref(bridge)

    def close_runtime_resources(self) -> None:
        """Close owned observation hooks without stepping or destroying resources."""
        if self._owner_token.closed:
            return
        self._owner_token.closed = True
        self._segment_policy_port.close_runtime_resources()
        if self._support_registry is not None:
            self._support_registry.close()

    def for_env_ids(self, env_ids: tuple[int, ...]) -> SimulationTaskProgramFactory:
        """Create independent runtime bindings for selected arenas in this world.

        Args:
            env_ids: Nonempty, unique physical indices in desired batch order.
        Returns:
            Fresh factory sharing native assets but owning policy and scene caches.
        """
        self._owner_token.require_open()
        if self._support_registry is not None:
            raise ValueError(
                "selected-row factories require an explicit support-sensor adapter"
            )
        count = self._robot.get_qpos().shape[0]
        if (
            not env_ids
            or any(type(i) is not int or not 0 <= i < count for i in env_ids)
            or len(set(env_ids)) != len(env_ids)
        ):
            raise ValueError("env_ids must be unique valid simulation rows")
        factory = type(self)(
            self._simulation,
            self._robot,
            self._registration,
            step_dt=self._step_dt,
            joint_command_mode=self._joint_command_mode,
            planner_cfg=self._planner_cfg,
            motion_generator_factory=self._motion_generator_factory,
            grasp_pose_generators=self._grasp_pose_generators,
            hand_geometry_cfgs=self._hand_geometry_cfgs,
            capture_root_pose=self._capture_root_pose,
            hold_qpos_source=self._hold_qpos_source,
            translation_threshold=self._translation_threshold,
            rotation_threshold=self._rotation_threshold,
            sensor_suite=self._sensor_suite,
        )
        factory._environment_ref = self._environment_ref
        factory._env_ids = torch.tensor(
            env_ids, dtype=torch.long, device=self._env_ids.device
        )
        factory._segment_policy_port.close_runtime_resources()
        factory._segment_policy_port = SimulationSegmentPolicyPort(
            self._simulation,
            self._robot,
            self._scene_binding,
            settle_presets=self._registration.settle_presets,
            env_ids=factory._env_ids,
            select_rows=True,
            step_dt=self._step_dt,
        )
        return factory

    def create_initial_task_state(self) -> TaskState:
        """Return empty symbolic state aligned with this factory's arena selection."""
        return TaskState.empty(
            batch_size=len(self._env_ids), device=self._env_ids.device
        )

    @classmethod
    def from_environment(
        cls,
        environment: SimulationTaskProgramEnvironment,
        *,
        registration: SimulationTaskProgramRegistration,
        planner_cfg: BasePlannerCfg | None = None,
        planner_config: Mapping[str, object] | None = None,
        motion_generator_factory: MotionGeneratorFactory | None = None,
        grasp_pose_generators: Mapping[str, GraspPoseGenerator] | None = None,
        hand_geometry_cfgs: Mapping[str, RobotHandGeometryCfg] | None = None,
        translation_threshold: float = 1.0e-4,
        rotation_threshold: float = 1.0e-3,
        capture_root_pose: bool = False,
        hold_qpos_source: Literal["observed", "drive_target"] = "observed",
    ) -> SimulationTaskProgramFactory:
        """Create a registered factory from the standard Gym environment surface."""
        simulation = getattr(environment, "sim", None)
        robot = getattr(environment, "robot", None)
        try:
            step_dt = environment.step_dt
        except AttributeError as exc:
            raise TypeError("environment must expose step_dt.") from exc
        if simulation is None or robot is None:
            raise TypeError("environment must expose non-None sim and robot values.")
        session = getattr(environment, "calibration", None)
        if session is not None:
            if getattr(robot, "session", None) is not session:
                raise ValueError(
                    "Environment robot does not match its calibration session"
                )
            robot = _PlanningRobot(session)
        if planner_cfg is not None and planner_config is not None:
            raise ValueError("planner_cfg and planner_config are mutually exclusive.")
        if planner_config is not None:
            planner_cfg = _planner_cfg_from_config(
                planner_config,
                robot_uid=_robot_uid(robot),
            )
        expert_trajectory_cfg = getattr(
            getattr(environment, "cfg", None),
            "expert_trajectory",
            None,
        )
        joint_command_mode = getattr(
            expert_trajectory_cfg,
            "joint_command_mode",
            "position",
        )
        factory = cls(
            simulation,
            robot,
            registration,
            step_dt=step_dt,
            joint_command_mode=joint_command_mode,
            planner_cfg=planner_cfg,
            motion_generator_factory=motion_generator_factory,
            grasp_pose_generators=grasp_pose_generators,
            hand_geometry_cfgs=hand_geometry_cfgs,
            translation_threshold=translation_threshold,
            rotation_threshold=rotation_threshold,
            sensor_suite=getattr(environment, "sensors", None),
            capture_root_pose=capture_root_pose,
            hold_qpos_source=hold_qpos_source,
        )
        factory._environment_ref = (
            ref(environment)
            if any(
                callable(getattr(item, "create_for_environment", None))
                for item in registration.registered_semantic_lowerer_factories
            )
            else None
        )
        return factory

    @property
    def scene_registry_id(self) -> str:
        """Return the exact configured scene-registry ID."""
        return self._scene_binding.registry_id

    @property
    def robot_profile_id(self) -> str:
        """Return the exact configured robot-profile ID."""
        return self._robot_profile_binding.profile_id

    @property
    def step_dt(self) -> float:
        """Return the authoritative Gym control cadence."""
        return self._step_dt

    @property
    def segment_policy_port(self) -> SimulationSegmentPolicyPort:
        """Return the shared simulation post-policy and validator port."""
        return self._segment_policy_port

    @property
    def task_program_registration(self) -> SimulationTaskProgramRegistration:
        """Return the exact standard registration owned by this factory."""
        return self._registration

    def registration_owned_segment_policy_ports(
        self,
    ) -> tuple[SimulationSegmentPolicyPort, SimulationSegmentPolicyPort]:
        """Return registration-owned post-policy and validator ports."""
        return self._segment_policy_port, self._segment_policy_port

    def create_registered_semantic_lowerers(
        self,
        *,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> tuple[RegisteredSemanticLowerer, ...]:
        """Create fresh registration-owned lowerers for this runtime assembly."""
        self.validate_runtime_bridge_creation()
        lowerers = self._registration.create_registered_semantic_lowerers(
            environment=(
                self._environment_ref() if self._environment_ref is not None else None
            ),
            simulation=self._simulation,
            robot=self._robot,
            scene_registry=scene_registry,
            engine=engine,
        )

        from .cable import _CableLowerer

        cable_lowerers = tuple(
            value for value in lowerers if isinstance(value, _CableLowerer)
        )
        self._pending_cable_runtime = None
        if cable_lowerers:
            cfg = cable_lowerers[0].cfg
            if any(value.cfg != cfg for value in cable_lowerers):
                raise ValueError(
                    "One bridge must use one consistent cable service declaration."
                )
            session = cable_lowerers[0].runtime
            if session is None or not torch.equal(session.env_ids, self._env_ids):
                raise ValueError(
                    "Cable service rows must match this factory's explicit selection."
                )
            for lowerer in cable_lowerers:
                # Registration remembers lowerer identities; it must not retain
                # every episode's live cable service through that history.
                lowerer.runtime = proxy(session)
            self._pending_cable_runtime = session
        return lowerers

    def create_scene_registry(self) -> SceneRegistry:
        """Build one fresh authoritative registry from the task registration."""
        self._owner_token.require_open()
        registry = self._scene_binding.build(self._simulation)
        self._registration.validate_scene_registry(registry)
        return registry

    def create_robot_skill_profile(self) -> RobotSkillProfile:
        """Build the robot profile used to lower calls to Atomic Skills."""
        self._owner_token.require_open()
        profile = self._robot_profile_binding.build(self._robot)
        self._registration.validate_robot_profile(profile)
        if isinstance(self._robot, _PlanningRobot):
            hands = self._robot.session.binding.end_effectors
            for resource in profile.resources.values():
                endpoints = [
                    e
                    for e in resource.endpoints.values()
                    if isinstance(e, ControlPartEndpoint)
                ]
                motions = {
                    e.control_part
                    for e in endpoints
                    if "motion.cartesian_pose" in e.capabilities
                }
                for e in endpoints:
                    if "interaction.grasp" in e.capabilities and (
                        e.control_part not in hands
                        or (motions and motions != {hands[e.control_part]})
                    ):
                        raise ValueError(
                            f"{resource.resource_id}: grasp and motion must belong to the same calibrated arm"
                        )
        return profile

    def create_atomic_skill_engine(
        self,
        profile: RobotSkillProfile,
    ) -> AtomicSkillEngine:
        """Create a fresh engine around the selected planner and exact profile."""
        self._owner_token.require_open()
        if not isinstance(profile, RobotSkillProfile):
            raise TypeError("profile must be a RobotSkillProfile.")
        if profile.profile_id != self.robot_profile_id:
            raise ValueError(
                f"profile ID must be {self.robot_profile_id!r}, got "
                f"{profile.profile_id!r}."
            )
        motion_generator = self._create_motion_generator()
        if motion_generator.robot is not self._robot:
            raise ValueError(
                "Motion generator must own the exact robot selected by the factory."
            )
        from embodichain.lab.sim.profiler import Profiler

        profiler = getattr(self._simulation, "profiler", None)
        profiling = {"profiler": profiler} if isinstance(profiler, Profiler) else {}
        engine = AtomicSkillEngine(
            motion_generator,
            env_ids=(
                tuple(self._env_ids.tolist())
                if tuple(self._env_ids.tolist())
                != tuple(range(self._robot.get_qpos().shape[0]))
                else None
            ),
            control_profiles=profile.skill_control_profiles(),
            grasp_pose_generators=self._grasp_pose_generators,
            **profiling,
            hand_geometry_cfgs=self._hand_geometry_cfgs,
        )
        team = self._registration._cooperative_skill_type()
        if team is not None:
            engine.register(team(), replace=True)
        self._registration.validate_engine(engine)
        return engine

    def create_planning_observation_provider(
        self,
        *,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
        clock: EnvironmentStepClock,
        runtime_scope_guard: Callable[[], None] | None = None,
    ) -> PlanningObservationPort:
        """Create one planning port and planner-validated shared scene provider."""
        self.validate_runtime_bridge_creation()
        _runtime_scope_validator(None, runtime_scope_guard)()
        if type(scene_registry) is not SceneRegistry:
            raise TypeError("scene_registry must be exactly SceneRegistry.")
        if not isinstance(engine, AtomicSkillEngine):
            raise TypeError("engine must be an AtomicSkillEngine.")
        if engine.robot is not self._robot:
            raise ValueError("engine must own the exact factory robot.")
        if type(clock) is not EnvironmentStepClock:
            raise TypeError("clock must be exactly EnvironmentStepClock.")
        if clock.step_dt != self._step_dt:
            raise ValueError("clock.step_dt must equal the factory Gym cadence.")
        commands = None
        if isinstance(self._robot, _PlanningRobot):
            commands = _CalibratedCommands(self._robot, self._env_ids)
            runtime_scope_guard = _runtime_scope_validator(
                commands.check, runtime_scope_guard
            )
        provider = scene_registry.make_planning_scene_provider(
            engine.motion_generator,
            batch_size=int(self._robot.get_qpos().shape[0]),
            translation_threshold=self._translation_threshold,
            rotation_threshold=self._rotation_threshold,
        )
        shared = SharedTickSceneProvider(
            provider,
            torch.arange(self._robot.get_qpos().shape[0], device=self._env_ids.device),
            require_open=self._owner_token.require_open,
            runtime_scope_guard=runtime_scope_guard,
        )
        cable = getattr(self, "_pending_cable_runtime", None)
        if cable is not None:
            cable._scope_guard = _runtime_scope_validator(
                self._owner_token.require_open, runtime_scope_guard
            )
        self._segment_policy_port.bind_clock(clock)
        self._support_clock = clock
        observation = SimulationPlanningObservationProvider(
            self._robot,
            shared,
            clock,
            self._env_ids,
            owner_token=self._owner_token,
            runtime_scope_guard=runtime_scope_guard,
            capture_root_pose=self._capture_root_pose,
            capture_command_targets=any(
                preset.tracking_policy.boundary_reference_bridge
                for preset in self._registration.catalog.robot_profile.presets.values()
            ),
            hold_qpos_source=(
                "drive_target"
                if cable is not None or commands is not None
                else self._hold_qpos_source
            ),
        )

        observation.controller_action_factory = commands
        return observation

    def create_effect_evidence_providers(
        self,
        *,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
        observation_provider: PlanningObservationPort,
    ) -> Iterable[EffectEvidenceProvider]:
        """Create built-in control-part and articulation evidence providers."""
        self._owner_token.require_open()
        if type(scene_registry) is not SceneRegistry:
            raise TypeError("scene_registry must be exactly SceneRegistry.")
        if not isinstance(engine, AtomicSkillEngine):
            raise TypeError("engine must be an AtomicSkillEngine.")
        if engine.robot is not self._robot:
            raise ValueError("engine must own the exact factory robot.")
        if type(observation_provider) is not SimulationPlanningObservationProvider:
            raise TypeError(
                "observation_provider must be exactly "
                "SimulationPlanningObservationProvider."
            )
        if not observation_provider.is_owned_by(self._owner_token):
            raise ValueError("observation_provider belongs to another factory.")
        scene_provider = observation_provider.scene_provider
        providers: list[EffectEvidenceProvider] = []
        if isinstance(self._robot, ControlPartRobotEvidenceSource):
            registered_provider = (
                self._registration.create_control_part_evidence_provider(
                    simulation=self._simulation,
                    robot=self._robot,
                    scene_registry=scene_registry,
                    engine=engine,
                    scene_provider=scene_provider,
                )
            )
            providers.append(
                registered_provider
                if registered_provider is not None
                else ControlPartSimulationEvidenceProvider(
                    self._robot,
                    scene_provider=scene_provider,
                )
            )
        providers.append(
            SceneArticulationEvidenceProvider(scene_provider=scene_provider)
        )

        def require_grip_scope() -> None:
            observation_provider.validate_runtime_scope()
            if isinstance(self._robot, _PlanningRobot):
                self._robot.validate_ownership(self._simulation)
            elif self._simulation.get_robot(self._robot.uid) is not self._robot:
                raise ValueError("Native grip runtime robot ownership changed.")

        return tuple(
            (
                _OwnedGripEvidenceProvider(
                    provider, self._owner_token, require_grip_scope
                )
                if isinstance(provider, GripEvidenceObservationPort)
                else _OwnedEffectEvidenceProvider(provider, self._owner_token)
            )
            for provider in providers
        )

    def create_parallel_command_safety_validator(
        self,
        *,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
        observation_provider: PlanningObservationPort,
    ) -> ParallelCommandSafetyValidator:
        """Create the registration-owned validator for this runtime assembly."""
        if type(scene_registry) is not SceneRegistry:
            raise TypeError("scene_registry must be exactly SceneRegistry.")
        if not isinstance(engine, AtomicSkillEngine) or engine.robot is not self._robot:
            raise ValueError("engine must own the exact factory robot.")
        if type(observation_provider) is not SimulationPlanningObservationProvider:
            raise TypeError(
                "observation_provider must be exactly "
                "SimulationPlanningObservationProvider."
            )
        if not observation_provider.is_owned_by(self._owner_token):
            raise ValueError("observation_provider belongs to another factory.")
        validator = self._registration.create_parallel_safety_validator(
            simulation=self._simulation,
            robot=self._robot,
            scene_registry=scene_registry,
            engine=engine,
        )
        from ._calibrated_safety import _WorkcellSafetyFactory

        if validator is not None and isinstance(
            self._registration.parallel_safety_factory, _WorkcellSafetyFactory
        ):
            commands = observation_provider.controller_action_factory
            if commands is None:
                raise ValueError(
                    "Workcell collision checks require calibrated commands"
                )
            commands.safety = validator
        if validator is None:
            raise RuntimeError(
                "The task registration does not declare a parallel safety factory."
            )
        from ._avoidance import _CommandGate

        if isinstance(validator, _CommandGate):
            observation_provider.joint_transition_check = validator.check
            observation_provider.controller_hold_check = validator.check_hold
            observation_provider.parked_hold = validator.parked_hold
        return validator

    def create_adapter(self) -> TaskProgramEnvironmentAdapter:
        """Create the exact Gym adapter with shared simulation policy ports."""
        self._owner_token.require_open()
        try:
            return TaskProgramEnvironmentAdapter(
                self,
                step_dt=self._step_dt,
                joint_command_mode=self._joint_command_mode,
                registration=self._registration,
            )
        except Exception:
            self.close_runtime_resources()
            raise

    def _create_motion_generator(self) -> MotionGenerator:
        """Create and validate one exact motion generator."""
        from ._avoidance import _AvoidanceFactory, _AvoidanceGenerator

        safety = self._registration.parallel_safety_factory
        avoidance = isinstance(safety, _AvoidanceFactory)
        if self._motion_generator_factory is not None:
            if avoidance:
                raise ValueError(
                    "rrt_connect cannot override a custom motion generator"
                )
            generator = self._motion_generator_factory()
            if tuple(self._env_ids.tolist()) != tuple(
                range(self._robot.get_qpos().shape[0])
            ) and getattr(generator, "_env_ids", None) != tuple(self._env_ids.tolist()):
                raise ValueError(
                    "custom motion generator does not bind selected physical rows"
                )
        else:
            planner_cfg = (
                ToppraPlannerCfg(robot_uid=_robot_uid(self._robot))
                if self._planner_cfg is None
                else deepcopy(self._planner_cfg)
            )
            planner_cfg.sim_instance_id = self._simulation.instance_id
            if isinstance(planner_cfg, CuroboPlannerCfg):
                self._bind_curobo_scene(planner_cfg)
            selection_kwargs = {}
            if isinstance(self._robot, _PlanningRobot):
                selection_kwargs["robot"] = self._robot
            selection_kwargs.update(
                {"env_ids": tuple(self._env_ids.tolist())}
                if tuple(self._env_ids.tolist())
                != tuple(range(self._robot.get_qpos().shape[0]))
                else {}
            )
            cfg = MotionGenCfg(planner_cfg=planner_cfg)
            if avoidance:
                generator = _AvoidanceGenerator(
                    cfg,
                    simulation=self._simulation,
                    settings=safety,
                    control_dt=self._step_dt,
                    **selection_kwargs,
                )
            else:
                generator = MotionGenerator(cfg, **selection_kwargs)
        if not isinstance(generator, MotionGenerator):
            raise TypeError(
                "motion_generator_factory must return a MotionGenerator instance."
            )
        return generator

    def _bind_curobo_scene(self, planner_cfg: CuroboPlannerCfg) -> None:
        """Attach live scene collision objects to a configured cuRobo planner."""
        if planner_cfg.world.rigid_objects is not None:
            return
        collision_bindings = tuple(
            binding
            for binding in self._scene_binding.rigid_objects
            if binding.collision_role is not SceneCollisionRole.NONE
        )
        unsupported_bindings = tuple(
            binding.entity_id
            for bindings in (
                self._scene_binding.rigidized_articulations,
                self._scene_binding.articulations,
                self._scene_binding.links,
            )
            for binding in bindings
            if binding.collision_role is not SceneCollisionRole.NONE
        )
        if unsupported_bindings:
            raise ValueError(
                "Configured cuRobo collision worlds support only rigid-object "
                "scene bindings; unsupported collision entities: "
                f"{sorted(unsupported_bindings)}."
            )

        objects: dict[str, object] = {}
        get_rigid_object = getattr(self._simulation, "get_rigid_object", None)
        if collision_bindings and not callable(get_rigid_object):
            raise TypeError("simulation must provide get_rigid_object().")
        for binding in collision_bindings:
            entity = get_rigid_object(binding.simulation_uid)
            if entity is None:
                raise KeyError(
                    f"Simulation UID {binding.simulation_uid!r} selected for "
                    f"collision entity {binding.entity_id!r} was not found."
                )
            objects[binding.entity_id] = entity

        world = planner_cfg.world
        dynamic_obstacle_names = [
            binding.entity_id
            for binding in collision_bindings
            if binding.collision_role is SceneCollisionRole.DYNAMIC
        ]
        world_values = {
            field.name: getattr(world, field.name) for field in fields(CuroboWorldCfg)
        }
        world_values["rigid_objects"] = objects or None
        world_values["dynamic_obstacle_names"] = dynamic_obstacle_names
        collision_mode = self._scene_binding.collision_world_mode
        if collision_mode is not None:
            world_values["multi_env"] = (
                collision_mode is SceneCollisionWorldMode.PER_ENV
            )
        planner_cfg.world = CuroboWorldCfg(**world_values)


@dataclass(frozen=True, slots=True, init=False)
class SimulationTaskProgramAdapterFactory:
    """Create one standard simulation adapter after an environment is initialized.

    Args:
        registration: Immutable provider-free task integration.
        grasp_pose_generator_factories: Zero-argument factories keyed by runtime
            grasp endpoint target ID. A factory implementing ``create_for_robot``
            receives the mounted robot when creating its environment-local service.
        hand_geometry_cfg_factories: Zero-argument factories for explicit hand
            calibration settings. No geometry is captured by these factories.
        planner_config: Optional execution-policy planner declaration. The live
            factory supplies the selected robot and simulation instance values.
    """

    _registration: SimulationTaskProgramRegistration
    _grasp_pose_generator_factories: Mapping[
        str,
        Callable[[], GraspPoseGenerator],
    ]
    _planner_config: Mapping[str, object] | None
    _hand_geometry_cfg_factories: Mapping[str, Callable[[], RobotHandGeometryCfg]]

    def __init__(
        self,
        registration: SimulationTaskProgramRegistration,
        *,
        grasp_pose_generator_factories: (
            Mapping[str, Callable[[], GraspPoseGenerator]] | None
        ) = None,
        hand_geometry_cfg_factories: (
            Mapping[str, Callable[[], RobotHandGeometryCfg]] | None
        ) = None,
        planner_config: Mapping[str, object] | None = None,
    ) -> None:
        if type(registration) is not SimulationTaskProgramRegistration:
            raise TypeError(
                "registration must be exactly SimulationTaskProgramRegistration."
            )
        if grasp_pose_generator_factories is not None and not isinstance(
            grasp_pose_generator_factories,
            Mapping,
        ):
            raise TypeError("grasp_pose_generator_factories must be a mapping or None.")
        if planner_config is not None and not isinstance(planner_config, Mapping):
            raise TypeError("planner_config must be a mapping or None.")
        factories: dict[str, Callable[[], GraspPoseGenerator]] = {}
        for target_id, factory in (grasp_pose_generator_factories or {}).items():
            if (
                type(target_id) is not str
                or not target_id
                or target_id != target_id.strip()
            ):
                raise ValueError(
                    "grasp_pose_generator_factories keys must be non-empty strings "
                    "without outer whitespace."
                )
            if not callable(factory):
                raise TypeError(
                    "grasp_pose_generator_factories values must be callable."
                )
            factories[target_id] = factory
        if hand_geometry_cfg_factories is not None and not isinstance(
            hand_geometry_cfg_factories, Mapping
        ):
            raise TypeError("hand_geometry_cfg_factories must be a mapping or None.")
        geometry_factories = {}
        for target_id, factory in (hand_geometry_cfg_factories or {}).items():
            if (
                type(target_id) is not str
                or not target_id
                or target_id != target_id.strip()
            ):
                raise ValueError(
                    "Hand geometry factory keys must be non-empty exact identifiers."
                )
            if not callable(factory):
                raise TypeError(
                    "Hand geometry configuration factories must be callable."
                )
            geometry_factories[target_id] = factory
        object.__setattr__(self, "_registration", registration)
        object.__setattr__(
            self, "_hand_geometry_cfg_factories", MappingProxyType(geometry_factories)
        )
        object.__setattr__(
            self,
            "_grasp_pose_generator_factories",
            MappingProxyType(factories),
        )
        object.__setattr__(
            self,
            "_planner_config",
            (
                None
                if planner_config is None
                else MappingProxyType(deepcopy(dict(planner_config)))
            ),
        )

    @property
    def registration(self) -> SimulationTaskProgramRegistration:
        """Return the exact static registration owned by this factory."""
        return self._registration

    def create_adapter(
        self,
        environment: object,
        *,
        grasp_contact_frames: Mapping[str, object] | None = None,
    ) -> TaskProgramEnvironmentAdapter:
        """Create fresh grasp services and bind the initialized environment.

        Args:
            environment: Sole owner of the actual robot and physical World.
            grasp_contact_frames: Explicit per-control-part sampling conventions
                matching this factory's declared grasp services. Only these
                contact frames may differ from the installed binding; TCP,
                physical meshes, joint commands and all other calibration stay
                strictly checked. The live robot configuration is never mutated.

        Returns:
            Fresh adapter with independent grasp and execution services.
        """
        from embodichain.toolkits.graspkit import GraspPoseGenerator

        self._registration.assert_unchanged()
        frames = dict(grasp_contact_frames or {})
        if set(frames) - self._grasp_pose_generator_factories.keys():
            raise ValueError("Contact frame overrides require declared grasp services.")
        session = getattr(environment, "calibration", None)
        if session is not None and self._hand_geometry_cfg_factories:
            raise ValueError(
                "Calibrated arms require per-robot geometry for articulated hands"
            )
        generators: dict[str, GraspPoseGenerator] = {}
        for target_id, factory in self._grasp_pose_generator_factories.items():
            owner = environment.robot
            native_part = target_id
            if session is not None:
                if target_id not in session.binding.end_effectors:
                    raise ValueError(f"Missing calibrated end effector for {target_id}")
                uid, native_part = session.binding.routes[target_id]
                owner = session.robots[uid]
                binding = (getattr(owner.cfg, "gripper_bindings", None) or {}).get(
                    target_id
                )
                if binding is not None:
                    arm = session.binding.end_effectors[target_id]
                    declaration = binding["declaration"]
                    if (
                        declaration["motion_part"] != session.binding.routes[arm][1]
                        or declaration["control_part"] != native_part
                    ):
                        raise ValueError(
                            f"{target_id}: gripper does not match calibrated motion and hand parts"
                        )
            validator = getattr(factory, "validate_binding", None)
            if validator is not None:
                if target_id in frames:
                    validator(
                        owner,
                        native_part,
                        contact_frame_override=frames[target_id],
                    )
                else:
                    validator(owner, native_part)
            elif target_id in frames:
                raise ValueError(
                    "Grasp service cannot validate a contact frame override."
                )
            create_for_robot = getattr(factory, "create_for_robot", None)
            generator = (
                factory() if create_for_robot is None else create_for_robot(owner)
            )
            if not isinstance(generator, GraspPoseGenerator):
                raise TypeError(
                    "A grasp-pose generator factory must return a "
                    "GraspPoseGenerator instance."
                )
            generators[target_id] = generator
        kwargs: dict[str, object] = {
            "registration": self._registration,
            "grasp_pose_generators": generators,
        }
        if self._hand_geometry_cfg_factories:
            from embodichain.lab.sim.utility.grasp_geometry import RobotHandGeometryCfg

            geometry_cfgs = {}
            for target_id, factory in self._hand_geometry_cfg_factories.items():
                cfg = factory()
                if not isinstance(cfg, RobotHandGeometryCfg):
                    raise TypeError(
                        "A hand geometry factory must return RobotHandGeometryCfg."
                    )
                cfg = deepcopy(cfg)
                cfg.validate_values()
                geometry_cfgs[target_id] = cfg
            kwargs["hand_geometry_cfgs"] = geometry_cfgs
        if self._planner_config is not None:
            kwargs["planner_config"] = self._planner_config
        return create_simulation_task_program_adapter(environment, **kwargs)


def create_simulation_task_program_adapter(
    environment: SimulationTaskProgramEnvironment,
    *,
    registration: SimulationTaskProgramRegistration,
    planner_cfg: BasePlannerCfg | None = None,
    planner_config: Mapping[str, object] | None = None,
    motion_generator_factory: MotionGeneratorFactory | None = None,
    grasp_pose_generators: Mapping[str, GraspPoseGenerator] | None = None,
    hand_geometry_cfgs: Mapping[str, RobotHandGeometryCfg] | None = None,
    translation_threshold: float = 1.0e-4,
    rotation_threshold: float = 1.0e-3,
) -> TaskProgramEnvironmentAdapter:
    """Create a complete production adapter from one standard Gym environment.

    This is the intended task-side one-line integration. Standard tasks pass
    one immutable ``registration`` that owns their pre-simulation catalog and
    every runtime extension.

    Args:
        environment: Standard Gym simulation environment exposing ``sim``,
            ``robot``, and ``step_dt``.
        registration: Required immutable task registration.
        planner_cfg: Optional planner configuration owned by the factory.
        planner_config: Optional executable-free planner declaration from an
            execution policy.
        motion_generator_factory: Optional factory for one fresh motion generator.
        grasp_pose_generators: Standalone grasp-pose services keyed by grasp
            endpoint target ID.
        hand_geometry_cfgs: Explicit hand calibrations keyed by grasp endpoint target ID.
        translation_threshold: Scene translation revision threshold.
        rotation_threshold: Scene rotation revision threshold.

    Returns:
        Complete production Task Program environment adapter.
    """
    factory = SimulationTaskProgramFactory.from_environment(
        environment,
        registration=registration,
        planner_cfg=planner_cfg,
        planner_config=planner_config,
        motion_generator_factory=motion_generator_factory,
        grasp_pose_generators=grasp_pose_generators,
        hand_geometry_cfgs=hand_geometry_cfgs,
        translation_threshold=translation_threshold,
        rotation_threshold=rotation_threshold,
    )
    return factory.create_adapter()


__all__: list[str] = []
