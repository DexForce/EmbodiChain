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

"""Optional NVIDIA cuRobo V2 collision-aware motion-planning backend.

This module is importable without cuRobo installed. Only constructing a
:class:`CuroboPlanner` triggers the lazy V2 import (and the actionable error
when cuRobo/CUDA are unavailable). cuRobo V2 is an optional runtime dependency;
EmbodiChain never imports it at module load time.

The backend converts EmbodiChain's env-batched ``PlanState`` waypoints into
cuRobo V2 ``JointState`` / ``GoalToolPose`` calls, plans collision-aware
trajectories, and maps the result back into the standard ``PlanResult`` shape.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import math
import os
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal

import torch

from embodichain.compute.trajectory import differentiate_positions
import yaml

from embodichain.utils import configclass, logger
from embodichain.utils.math import pose_inv, quat_from_matrix, quat_xyzw_to_wxyz

from embodichain.lab.sim.motion._left_out_obstacles import _note_left_out_obstacles
from embodichain.lab.sim.motion.planners.base_planner import (
    BasePlanner,
    BasePlannerCfg,
    CollisionWorldInfo,
    PlanOptions,
    validate_plan_options,
)
from embodichain.lab.sim.motion.planners.curobo.curobo_yaml import (
    _TCP_LINK,
    _curobo_joint_limits,
    _named_rigid_objects,
)
from embodichain.lab.sim.motion.planners.utils import MoveType, PlanResult, PlanState
from .payload import (
    CuroboHeldObject,
    CuroboPayload,
    CuroboQuerySnapshot,
    _PAYLOAD_LINK,
    _attachment_models,
    _query_robot_config,
)

if TYPE_CHECKING:
    from typing import Any

    from embodichain.lab.sim.objects import RigidObject
    from embodichain.lab.sim.scene.collision_sources import CollisionObjectSnapshot

__all__ = [
    "CuroboAutoGenCfg",
    "CuroboPoseConstraintCfg",
    "CuroboPlanOptions",
    "CuroboPlanner",
    "CuroboPlannerCfg",
    "CuroboWorldCfg",
]


# cuRobo V2 installation extras documented at NVIDIA's installation page.
_CUROBO_INSTALL_URL = (
    "https://nvlabs.github.io/curobo/latest/getting-started/installation.html"
)

# cuRobo does not expose PyTorch's CUDA stream-capture error mode. The
# temporary adapter below therefore replaces ``torch.cuda.graph`` only while
# cuRobo can lazily record graphs. Serialize that small process-wide patch.
# Runtime-mode and capture-error-mode scopes share this lock and may nest.
_TORCH_CUDA_GRAPH_PATCH_LOCK = threading.RLock()


@dataclass
class _CuroboProfile:
    """Auto-derived cuRobo robot profile for one control part (internal).

    Produced by :meth:`CuroboPlanner._materialize_profile` from the robot's URDF
    and IK solver - never user-configured. The cuRobo robot YAML is always
    auto-generated from the URDF (see :class:`CuroboAutoGenCfg`), so the simulator
    and cuRobo share the same joint names and the joint mapping is identity.
    """

    robot_config_path: str
    """Cached path of the auto-generated cuRobo robot YAML."""

    sim_to_curobo_joint_names: dict[str, str]
    """Simulator -> cuRobo joint-name mapping (identity for the auto-gen YAML)."""

    tool_frame_name: str | None = None
    """cuRobo tool frame (an original or generated fixed TCP link)."""

    tool_frame_to_tcp: list[list[float]] | None = None
    """Fixed transform from the cuRobo tool frame to the simulator TCP frame.

    ``None`` means the native tool frame is already the TCP. Generated profiles
    embed calibration in a fixed TCP link and leave this field unset.
    """

    base_link_name: str | None = None
    """cuRobo robot base link, validated against the loaded V2 model."""

    sim_base_link_name: str | None = None
    """Simulator link physically equivalent to the control-part base."""

    sim_base_to_curobo_base: list[list[float]] | None = None
    """Fixed transform from the simulator base to the cuRobo base (``None``=coincide)."""


class _RigidObjectRefList(list):
    """A list of live ``RigidObject`` handles that survives ``@configclass`` deepcopy.

    ``@configclass`` deepcopies every field on construction, but live dexsim
    objects hold non-pickleable C++ handles (e.g. ``dexsim.World``). This
    ``list`` subclass overrides ``__deepcopy__`` to share the object references
    instead of cloning them, so ``CuroboWorldCfg(rigid_objects=[...])`` works.
    """

    def __deepcopy__(self, memo: dict) -> "_RigidObjectRefList":  # noqa: ARG002
        return _RigidObjectRefList(self)


class _RigidObjectRefMapping(dict):
    """Registry IDs mapped to live objects without deepcopying their handles."""

    def __deepcopy__(self, memo: dict) -> "_RigidObjectRefMapping":  # noqa: ARG002
        return _RigidObjectRefMapping(self)


@configclass
class CuroboWorldCfg:
    """Static collision-world configuration for the cuRobo backend.

    The collision world is generated from live :class:`RigidObject` physical
    collision shapes (see :attr:`rigid_objects`); there is no external
    scene-YAML path.
    """

    rigid_objects: (
        list[RigidObject] | Mapping[str, RigidObject | CollisionObjectSnapshot] | None
    ) = None
    """Live objects or explicit snapshots defining the collision scene.

    The adapter reads :meth:`RigidObject.get_collision_shapes`, so planning uses
    supplied shape descriptors rather than combined visual meshes. Live rigid
    objects supply their runtime geometry; explicit snapshots retain their
    input provenance and may be conservative component envelopes.
    A mapping is the registry-backed form: each mapping key is the authoritative
    obstacle ID even when it differs from :attr:`RigidObject.uid`. The list form
    derives IDs from ``uid`` (or ``obstacle_<index>`` when absent). Poses are
    expressed in the cuRobo world/base frame. For obstacles that move or live in
    an offset base frame, also list their canonical IDs in
    :attr:`dynamic_obstacle_names`. ``None`` yields an empty collision world.
    """

    representation: str = "auto"
    """Collision representation policy: ``"auto"`` or forced ``"voxel"``."""

    overrides: dict[str, str] = {}
    """Per-object representation overrides keyed by canonical obstacle ID.

    Supported values are ``"auto"``, ``"voxel"``, ``"cuboid"``, ``"sphere"``,
    and ``"capsule"``. Mesh-backed collision shapes always become convex-hull
    ESDF voxels; direct cuRobo ``Mesh`` obstacles are not supported. A forced
    analytic representation must match the source physical shape.
    """

    mesh_triangle_threshold: int = 5_000
    """Deprecated compatibility setting; mesh-backed shapes always use ESDF."""

    max_voxel_count: int = 2_000_000
    """Maximum estimated voxel count allowed for one ESDF obstacle."""

    plane_dims: tuple[float, float, float] = (10.0, 10.0, 0.01)
    """Workspace-bounded dimensions used to represent an infinite plane."""

    voxel_size: float = 0.01
    """ESDF voxel edge length in meters for every world collision object."""

    voxel_padding: float = 0.005
    """Free-space padding around each object-local voxel grid in meters.

    The padding must cover the largest robot collision-sphere radius plus the
    planner's collision activation distance so queries do not leave the grid
    while the robot is still close enough to collide.
    """

    dynamic_obstacle_names: list[str] = []
    """Canonical obstacle IDs whose poses may be updated between plans."""

    multi_env: bool = False
    """Whether cuRobo allocates one collision-world instance per environment.

    Differing per-environment collider geometry is rejected because these worlds
    clone the geometry of environment zero. Only obstacle poses can vary.

    This setting concerns collision-world batching only; robot states and goals
    remain env-batched in either mode. The relevant comparison is between
    obstacle poses *after* each simulator-world pose has been rebased into that
    environment's robot-base frame:

    - ``False`` (default) shares one collision world across the batch. Use it
      when every environment has the same robot-relative obstacle layout. The
      raw simulator-world poses may still differ because replicated arenas have
      different world offsets; sharing remains valid when rebasing removes those
      offsets and produces equal poses.
    - ``True`` allocates one collision world per batch row. Use it when obstacle
      poses differ relative to their respective robot bases, such as with
      per-environment object-pose randomization.

    In multi-env mode the scene generated from ``rigid_objects`` (using env 0)
    is cloned for every row; enabling this option alone does not read a distinct
    initial pose from every simulator environment. Per-env pose differences must
    therefore be declared in :attr:`dynamic_obstacle_names` and supplied as
    batched ``(B, 4, 4)`` poses through
    :attr:`CuroboPlanOptions.dynamic_obstacle_poses`.

    Prefer the shared default when the rebased layouts are identical because
    independent worlds replicate scene data and collision caches across the
    batch.
    """

    def __post_init__(self) -> None:
        if isinstance(self.dynamic_obstacle_names, (str, bytes)):
            raise TypeError(
                "dynamic_obstacle_names must be an iterable of obstacle IDs, "
                "not a string."
            )
        try:
            dynamic_names = list(self.dynamic_obstacle_names)
        except TypeError as exc:
            raise TypeError(
                "dynamic_obstacle_names must be an iterable of obstacle IDs."
            ) from exc
        if not all(
            isinstance(name, str) and name and name == name.strip()
            for name in dynamic_names
        ):
            raise ValueError(
                "dynamic_obstacle_names must contain unique non-empty names "
                "without outer whitespace."
            )
        if len(set(dynamic_names)) != len(dynamic_names):
            raise ValueError(
                "dynamic_obstacle_names must contain unique non-empty names "
                "without outer whitespace."
            )

        if self.rigid_objects is not None and not isinstance(
            self.rigid_objects,
            (list, Mapping),
        ):
            raise TypeError("rigid_objects must be a list, mapping, or None.")
        named_rigid_objects = _named_rigid_objects(self.rigid_objects)
        rigid_names = [name for name, _ in named_rigid_objects]
        if not all(
            isinstance(name, str) and name and name == name.strip()
            for name in rigid_names
        ):
            raise ValueError(
                "CuroboWorldCfg.rigid_objects must have non-empty string obstacle "
                "IDs without outer whitespace."
            )
        if len(set(rigid_names)) != len(rigid_names):
            raise ValueError(
                "CuroboWorldCfg.rigid_objects must have unique obstacle names."
            )
        missing = set(dynamic_names).difference(rigid_names)
        if missing:
            raise ValueError(
                "dynamic_obstacle_names reference objects not present in "
                f"rigid_objects: {sorted(missing)}."
            )
        self.dynamic_obstacle_names = dynamic_names

        # Wrap live RigidObjects so the @configclass field-deepcopy (run right
        # after this by custom_post_init) shares references instead of trying to
        # pickle non-pickleable C++ dexsim handles held by each RigidObject.
        if isinstance(self.rigid_objects, Mapping):
            if not isinstance(self.rigid_objects, _RigidObjectRefMapping):
                self.rigid_objects = _RigidObjectRefMapping(self.rigid_objects)
        elif self.rigid_objects is not None and not isinstance(
            self.rigid_objects, _RigidObjectRefList
        ):
            self.rigid_objects = _RigidObjectRefList(self.rigid_objects)


@configclass
class CuroboAutoGenCfg:
    """Auto-generation of the cuRobo robot YAML from the robot's URDF.

    The adapter generates a cuRobo robot configuration YAML from the robot's URDF
    (fitting collision spheres to each link mesh) on the first plan and caches it
    on disk so subsequent inits skip regeneration. The TCP, tool frame, and base
    link are read from the robot's solver, so nothing robot-specific needs to be
    hardcoded.
    """

    cache_dir: str | None = None
    """Directory for cached robot YAMLs and voxel collision worlds.

    ``None`` (default) uses ``$XDG_CACHE_HOME/embodichain_curobo`` or
    ``~/.cache/embodichain_curobo``. The cache key hashes the generator version,
    URDF path, URDF content, control part, tool frame, and fit parameters, so
    editing the URDF, changing the fit settings, or a generator update
    regenerates automatically.
    """

    num_spheres: int | None = None
    """Per-link sphere count. ``None`` auto-estimates from bounding-box volume
    scaled by :attr:`sphere_density`."""

    sphere_density: float = 0.1
    """Multiplier on the auto-estimated per-link sphere count (ignored when
    :attr:`num_spheres` is set).

    The volume-based estimate over-fits at ``1.0`` (~668 spheres for a
    Franka Panda, making planning pathologically slow). ``0.1`` (default) yields
    ~50-100 spheres - enough coverage for collision-aware planning while keeping
    each plan fast. Increase for tighter coverage on complex robots.
    """

    surface_radius: float = 0.005
    """Fixed radius used if MorphIt falls back to surface sampling."""

    iterations: int = 200
    """Adam iterations for MorphIt."""

    collision_sphere_buffer: float = 0.0
    """Padding added to every fitted sphere's radius (m)."""

    force: bool = False
    """Regenerate the robot YAML and voxel world on the next plan."""


@configclass
class CuroboPlannerCfg(BasePlannerCfg):
    """Configuration for the cuRobo V2-Fast (0.9+) planner backend.

    cuRobo runs in the simulator process so it reuses the existing CUDA context
    instead of keeping a spawned Python process and a second CUDA context alive.
    CUDA graphs are enabled by default with renderer-compatible thread-local
    capture. The robot YAML and tensor-backed voxel world are auto-generated
    internally from the robot URDF and :attr:`world.rigid_objects`; no external
    collision-world YAML is used. The per-control-part profile is auto-derived
    from the robot's solver at plan time.
    """

    planner_type: str = "curobo"

    max_velocity: float | list[float] | None = field(default=None, kw_only=True)
    """Optional speed request intersected with effective Robot velocity caps.

    Lists follow ``robot.active_joint_ids`` order; ``None`` uses Robot caps.
    """

    max_acceleration: float | list[float] | None = field(default=None, kw_only=True)
    """Planning acceleration budget [rad/s^2 or m/s^2].

    Lists follow ``robot.active_joint_ids`` order. ``None`` preserves cuRobo's
    default budget of 15.0.
    """

    log_level: str = "error"
    """Log level for cuRobo's Python logger.

    Supported values are ``"debug"``, ``"info"``, ``"warning"`` (or
    ``"warn"``), and ``"error"``. The setting is applied before cuRobo is
    imported, so it also controls messages emitted during backend
    initialization. It does not change EmbodiChain's own log level.
    """

    world: CuroboWorldCfg = CuroboWorldCfg()
    """Collision-world configuration (auto-generated from ``RigidObject`` meshes)."""

    auto_gen: CuroboAutoGenCfg = CuroboAutoGenCfg()
    """Auto-generation settings for the cuRobo robot YAML from the robot's URDF."""

    sim_base_to_curobo_base: list[list[float]] | None = None
    """Fixed transform from the simulator control-part base to the cuRobo base.

    The adapter uses this together with the live simulator base pose to convert
    simulator-world Cartesian goals and dynamic obstacle poses into cuRobo's base
    frame. ``None`` (default) means the two base frames coincide - the common
    case, since the auto-generated robot YAML is rooted at the URDF base link the
    solver reports. Set this only when the simulator base and the URDF base use
    different fixed frame conventions.
    """

    collision_activation_distance: float = 0.01
    """cuRobo collision activation distance (optimizer setting)."""

    position_tolerance: float = field(default=0.005, kw_only=True)
    """Native tool-position convergence tolerance in meters.

    Passed to both IK and trajectory optimization. The default preserves
    cuRobo V2-Fast's 5 mm acceptance bound; external scoring is independent.
    """

    orientation_tolerance: float = field(default=0.05, kw_only=True)
    """Native quaternion-vector convergence tolerance.

    V2-Fast uses the residual norm ``2 * sin(theta / 2)`` for a full orientation
    goal, not the geodesic angle ``theta`` itself. For an angular bound of
    0.1 rad, use ``2 * sin(0.1 / 2)``. The default preserves native behavior.
    These tolerances also set the native default IK seed-ranking normalization.
    """

    use_runtime_tcp: bool = field(default=False, kw_only=True)
    """Evaluate native pose costs and convergence at the simulator TCP.

    When the solver TCP is offset from its URDF end link, add a massless fixed
    tool frame carrying that transform. This makes position tolerance refer to
    the requested TCP origin, including its coupling to orientation error.
    ``False`` preserves the historical end-link goal conversion and tolerances.
    """

    self_collision: bool = field(default=False, kw_only=True)
    """Whether cuRobo avoids robot self-collision while planning.

    Off by default, which keeps self-collision checking disabled. When enabled,
    the ignore list comes from cuRobo's ``RobotBuilder``: neighbouring links and
    links whose spheres overlap at the default configuration. Joints outside
    the planned control part are locked at their observed positions instead of
    the initial ones, so another arm is avoided where it currently is. A cached
    backend is rebuilt once those joints have moved by more than
    :attr:`self_collision_lock_tolerance`. Exact trajectory validation stays
    limited to world collision.
    """

    self_collision_lock_tolerance: float = field(default=0.05, kw_only=True)
    """Movement of a locked joint (rad or m) that rebuilds a cached backend.

    Only used with :attr:`self_collision`. The default ignores gripper finger
    travel and follows arm joints.
    """

    held_object_spheres: int = field(default=0, kw_only=True)
    """Collision spheres reserved for an object held by the planned arm.

    Zero, the default, plans as if the hand were empty. With a positive count
    every backend reserves that many spheres on a link at the tool frame. A plan
    whose options carry a held object for its control part fits them to the
    object's mesh, checks them against the world and against the planned arm's
    links other than its hand, and frees them when the plan ends. Robot
    self-collision otherwise stays as :attr:`self_collision` sets it.
    """

    held_object_sphere_radius: float = field(default=0.05, kw_only=True)
    """Largest held-object sphere radius (m) the world voxel grid is padded for."""

    world_change_at_collision_resolution: bool = field(default=False, kw_only=True)
    """Count a dynamic obstacle as moved only past this planner's collision resolution.

    By default the scene revises the collision world when an obstacle's pose
    changes by its material thresholds (0.1 mm), so an object settling after it
    was set down invalidates plans that kept clear of it. With ``True`` an
    obstacle counts as moved once some point of it may have moved farther than
    the larger of :attr:`collision_activation_distance` and the world voxel
    size, below which this planner does not resolve collision distances.
    """

    pose_goal_configuration: str = field(default="planner", kw_only=True)
    """How the arm configuration reaching an unconstrained pose goal is chosen.

    ``"planner"`` (default) optimizes toward the pose from every IK solution
    cuRobo finds and keeps the best trajectory, so near-equal configurations
    can swap between otherwise identical runs. ``"nearest"`` first solves IK,
    plans in joint space to the successful solution closest to the start
    joints, then to the next distinct ones, and falls back to the default when
    none is reachable. It applies to single-environment plans; constrained or
    position/orientation-only segments keep the default.
    """

    graph_planner_algorithm: str = field(default="rrt", kw_only=True)
    """Fallback route initializer: GPU ``"rrt"`` or legacy ``"prm"``.

    Planning first tries a direct trajectory seed. The selected graph planner
    supplies collision-free seeds on subsequent attempts.
    """

    enable_timeopt: bool = field(default=True, kw_only=True)
    """Optimize traversal timing along each candidate's fixed B-spline path.

    TimeOpt respects sampled velocity, acceleration, jerk and torque limits.
    It requires valid robot inertial data and effort limits in the source URDF;
    carried-object inertia is not inferred from collision geometry.
    Simulator gravity is expressed in the cuRobo base frame. Differently
    oriented batch rows requiring distinct gravity vectors must disable TimeOpt.
    """

    max_attempts: int = 5
    """Default per-plan cuRobo attempt count."""

    max_planning_time: float | None = None
    """Post-plan validation budget (seconds). ``None`` skips the timing check."""

    cuda_device: str | int | torch.device | None = None
    """CUDA device used exclusively by cuRobo.

    ``None`` uses the simulator GPU when physics runs on CUDA, otherwise the
    current PyTorch CUDA device. An integer selects ``cuda:<index>``. CPU
    physics is supported, but cuRobo itself always runs on CUDA.
    """

    use_cuda_graph: bool = True
    """Whether cuRobo may capture CUDA graphs in the simulator process.

    ``True`` enables the renderer-compatible fast path by default. Capture is
    serialized with DexSim Newton captures on the same CUDA device and fenced
    with device synchronizations. cuRobo's PyTorch graph captures use
    :attr:`cuda_graph_capture_error_mode`, whose ``"thread_local"`` default
    permits the DexSim render thread to continue submitting CUDA work. Set this
    to ``False`` to reduce one-time initialization and graph-resident memory.
    """

    cuda_graph_fallback: bool = True
    """Use non-graph mode if coordination times out during backend initialization.

    An error after capture starts is never downgraded in-process because CUDA
    may leave the context in an invalid state. Such errors are raised and the
    simulator process must be restarted.
    """

    cuda_graph_capture_error_mode: str = "thread_local"
    """PyTorch CUDA stream-capture error mode used by cuRobo.

    ``"thread_local"`` isolates capture from CUDA calls made by DexSim's render
    thread and is the recommended mode for the in-process planner. ``"global"``
    retains PyTorch's strict default and is expected to conflict with an active
    renderer. ``"relaxed"`` disables additional capture-safety checks and
    should only be used for diagnosis.
    """

    capture_acquire_timeout: float | None = 2.0
    """Seconds to wait for coordination during initialization or graph planning.

    ``None`` waits indefinitely. After a finite timeout, graph mode falls back
    to non-graph mode, then waits for the active capture to finish before
    launching planner initialization kernels.
    A cached graph-planning call instead raises on timeout before native execution.
    """

    capture_wait_log_interval: float | None = 10.0
    """Seconds between coordinator wait logs; ``None`` disables them."""

    interpolation_dt: float = 0.025
    """Interpolation step (seconds) used by cuRobo and as a dt fallback."""

    preserve_plan_samples: bool = False
    """Whether callers must retain cuRobo's raw collision-checked samples exactly.

    When ``False`` (default),
    :class:`~embodichain.lab.sim.motion.motion_generator.MotionGenerator`
    resamples the returned trajectory to ``MotionGenOptions.sample_count`` -
    matching the documented contract of
    :attr:`~embodichain.lab.sim.atomic_skills.MotionPolicy.sample_count`
    and the other planners. The resample is arc-length piecewise-linear along
    cuRobo's joint-space path, so the collision-free path is preserved; only the
    sample density changes (cuRobo's own count is derived from
    :attr:`interpolation_dt` and the trajectory duration, e.g. ~82 for a 2 s
    plan at 0.025 s).

    When ``True``, the generator returns cuRobo's own samples unchanged. Use this
    when you need cuRobo's exact time-parameterized, collision-checked samples
    rather than a fixed waypoint count.
    """

    warmup_iterations: int = 1
    """cuRobo warmup iterations run once per cached in-process planner.

    Set to ``0`` to skip warmup when CUDA graphs are disabled. Graph mode always
    runs at least one coordinated warmup because otherwise the first real plan
    would perform an uncoordinated lazy capture.
    """

    def __post_init__(self) -> None:
        if type(self.use_runtime_tcp) is not bool:
            raise TypeError("CuroboPlannerCfg.use_runtime_tcp must be a boolean.")
        for name in ("position_tolerance", "orientation_tolerance"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(
                    f"CuroboPlannerCfg.{name} must be positive and finite."
                )


def _pose_projector(value: object, name: str) -> tuple[tuple[float, float, float], ...]:
    """Validate and own a plain-data orthogonal 3D projector."""
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 3
        or any(not isinstance(row, (tuple, list)) or len(row) != 3 for row in value)
        or any(
            isinstance(x, bool)
            or not isinstance(x, (int, float))
            or not math.isfinite(x)
            for row in value
            for x in row
        )
    ):
        raise ValueError(f"{name} must be a finite 3x3 matrix.")
    matrix = tuple(tuple(float(x) for x in row) for row in value)
    if any(abs(matrix[i][j] - matrix[j][i]) > 1e-6 for i in range(3) for j in range(3)):
        raise ValueError(f"{name} must be symmetric.")
    if any(
        abs(sum(matrix[i][k] * matrix[k][j] for k in range(3)) - matrix[i][j]) > 1e-6
        for i in range(3)
        for j in range(3)
    ):
        raise ValueError(f"{name} must be idempotent.")
    return matrix


def _orthogonal_direction_projector(
    direction: tuple[float, float, float],
    name: str,
) -> tuple[tuple[float, float, float], ...]:
    """Construct the projector orthogonal to a nonzero configuration direction."""
    if (
        not isinstance(direction, (tuple, list))
        or len(direction) != 3
        or any(
            isinstance(x, bool)
            or not isinstance(x, (int, float))
            or not math.isfinite(x)
            for x in direction
        )
        or not 0 < math.hypot(*direction) < math.inf
    ):
        raise ValueError(f"{name} must contain three finite values with nonzero norm.")
    unit = [x / math.hypot(*direction) for x in direction]
    return tuple(
        tuple(float(i == j) - unit[i] * unit[j] for j in range(3)) for i in range(3)
    )


@configclass
class CuroboPoseConstraintCfg:
    """Data-only path fields adapted from cuRobo's ``ToolPoseCriteria``.

    Projectors select components of target-relative TCP displacement and the
    canonical error quaternion's vector part. A zero projector disables that
    component; identity constrains all three components. Terminal goals remain owned by
    the target waypoints. Native tensors are created lazily by the planner.

    Args:
        path_position_projector: Symmetric, idempotent 3x3 position projector.
        path_rotation_projector: Symmetric, idempotent 3x3 rotation projector.
        position_scale: Positive uniform native position residual scale;
            preserves the physical acceptance bound.
        rotation_scale: Positive uniform native rotation residual scale;
            preserves the physical acceptance bound.
        position_tolerance: Unscaled projected TCP distance bound in meters.
        orientation_tolerance: Projected angular bound in radians, measured as
            ``2 * asin(norm(P @ vec(q_error)))`` for a unit error quaternion.
            Identity projection gives the full shortest rotation angle.
        frame: ``goal`` uses the target TCP axes; ``base`` uses the native
            planning-base axes, independently in each environment.
    """

    path_position_projector: tuple[tuple[float, float, float], ...] = (
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    )
    path_rotation_projector: tuple[tuple[float, float, float], ...] = (
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    )
    position_scale: float = 1.0
    rotation_scale: float = 1.0
    position_tolerance: float = 0.005
    orientation_tolerance: float = 0.05
    frame: Literal["goal", "base"] = "goal"

    def __post_init__(self) -> None:
        """Normalize plain matrix data and validate geometric acceptance bounds."""
        for name in ("path_position_projector", "path_rotation_projector"):
            setattr(self, name, _pose_projector(getattr(self, name), name))
        if self.frame not in ("goal", "base"):
            raise ValueError("frame must be 'goal' or 'base'.")
        for name in (
            "position_scale",
            "rotation_scale",
            "position_tolerance",
            "orientation_tolerance",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive.")
        if self.orientation_tolerance > math.pi:
            raise ValueError("orientation_tolerance must not exceed pi.")

    @classmethod
    def linear_motion(
        cls,
        direction: tuple[float, float, float] = (0.0, 0.0, 1.0),
        *,
        rotation_axis: tuple[float, float, float] | None = None,
        non_terminal_scale: float = 1.0,
        position_tolerance: float = 0.005,
        orientation_tolerance: float = 0.05,
        frame: Literal["goal", "base"] = "goal",
    ) -> CuroboPoseConstraintCfg:
        """Build line/rotation projectors without importing cuRobo or allocating tensors.

        Args:
            direction: Line direction; magnitude and sign do not change the line.
            rotation_axis: Optional axis of free rotation. Omission holds the
                complete target orientation, matching the native factory.
            non_terminal_scale: Uniform scale for both native path residuals;
                does not change the physical acceptance bounds.
            position_tolerance: Unscaled perpendicular TCP bound in meters.
            orientation_tolerance: Unscaled projected rotation bound in radians.
            frame: Shared reference frame for both projectors.

        Returns:
            A normal pose-constraint configuration with explicit projector data.
        """
        return cls(
            path_position_projector=_orthogonal_direction_projector(
                direction, "direction"
            ),
            path_rotation_projector=(
                ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
                if rotation_axis is None
                else _orthogonal_direction_projector(rotation_axis, "rotation_axis")
            ),
            position_scale=non_terminal_scale,
            rotation_scale=non_terminal_scale,
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            frame=frame,
        )


@configclass
class CuroboPlanOptions(PlanOptions):
    """Per-plan options for :class:`CuroboPlanner`.

    ``start_qpos`` and ``control_part`` are populated from the
    :class:`~embodichain.lab.sim.motion.motion_generator.MotionGenOptions`
    runtime context via :meth:`CuroboPlanner.with_motion_context`.
    """

    start_qpos: torch.Tensor | None = None
    """Planning start joint configuration ``(B, controlled_dof)``."""

    control_part: str | None = None
    """EmbodiChain control-part name to plan for."""

    dynamic_obstacle_poses: dict[str, torch.Tensor] | None = None
    """World poses ``(B, 4, 4)`` keyed by canonical dynamic-obstacle ID."""

    disabled_obstacles: tuple[str, ...] = ()
    """Dynamic obstacles left out of this plan, such as the objects it touches.

    Every other configured dynamic obstacle is checked; a later plan without
    them checks them again.
    """

    dynamic_obstacle_fallback: bool = False
    """Plan once more without any dynamic obstacle when the plan fails.

    A mixed batch keeps its successful rows. A wholly failed batch retries
    and records every dynamic obstacle in
    :attr:`disabled_obstacles`, so later validation of its samples agrees.
    """

    max_attempts: int | None = None
    """Per-plan override of ``CuroboPlannerCfg.max_attempts``."""

    max_velocity: float | list[float] | None = None
    """Per-plan joint velocity budget, intersected by the motion facade."""

    max_acceleration: float | list[float] | None = None
    """Per-plan joint acceleration budget, intersected by the motion facade."""

    waypoint_modalities: list[str] | None = None
    """Optional per-waypoint joint/position/orientation/pose semantics.

    Omitted values retain full-pose Cartesian targets. Partial Cartesian goals
    change terminal costs and convergence tests only; they impose no additional
    path constraint. Position-only targets require the cuRobo tool and TCP
    origins to coincide.
    """

    held_objects: dict[str, CuroboHeldObject] | None = None
    """Objects held during this plan, keyed by the control part holding them."""

    held_object_segments: int | None = None
    """Leading segments planned with the held object; ``None`` means all.

    A placement ends in contact with its support, so only its transport is
    planned with the object's spheres.
    """

    path_constraints: list[CuroboPoseConstraintCfg | None] | None = None
    """Optional constraint for each segment arriving at the corresponding target.

    The list must match the target count. ``None`` entries retain unconstrained
    paths; configured entries require full-pose ``EEF_MOVE`` targets and
    ``CuroboPlannerCfg.preserve_plan_samples=True``. The optimizer's line costs
    are followed by independent TCP checks on every returned sample. Failure
    in one environment retains the ordinary failed-row start hold.
    """


# =============================================================================
# Pure conversion / validation helpers (no cuRobo import required)
# =============================================================================


def _matrix_to_position_quaternion(
    matrix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a batched homogeneous pose to cuRobo ``(position, quaternion)``.

    Args:
        matrix: Batched homogeneous transforms of shape ``(B, 4, 4)``.

    Returns:
        Tuple of ``(position (B, 3), quaternion (B, 4))`` where the quaternion
        is in cuRobo's ``(w, x, y, z)`` convention.

    Raises:
        ValueError: If ``matrix`` is not a ``(B, 4, 4)`` tensor.
    """
    if matrix.dim() != 3 or matrix.shape[-2:] != (4, 4):
        raise ValueError(
            f"Expected (B, 4, 4) pose matrices, got shape {tuple(matrix.shape)}."
        )
    matrix = matrix.to(dtype=torch.float32)
    # V2's Pose inverse/update kernels require contiguous float32 tensors.
    # Column/rotation slices of a homogeneous transform are views with strides,
    # so materialize them at the adapter boundary rather than relying on a
    # caller-specific layout.
    position = matrix[:, :3, 3].contiguous()
    quaternion = quat_xyzw_to_wxyz(quat_from_matrix(matrix[:, :3, :3])).contiguous()
    return position, quaternion


def _validate_dynamic_obstacles(
    poses: dict[str, torch.Tensor] | None,
    allowed_names: list[str],
) -> None:
    """Validate dynamic-obstacle pose names and shapes.

    Args:
        poses: Mapping of canonical obstacle ID -> pose tensor. ``None`` is a no-op.
        allowed_names: Canonical IDs declared in :class:`CuroboWorldCfg`.

    Raises:
        ValueError: If a name is not configured, or a pose is not ``(B, 4, 4)``.
    """
    if poses is None:
        return
    for name, pose in poses.items():
        if name not in allowed_names:
            raise ValueError(
                f"unknown obstacle '{name}'; configured dynamic obstacles: "
                f"{allowed_names}."
            )
        if (
            not isinstance(pose, torch.Tensor)
            or pose.dim() != 3
            or pose.shape[-2:] != (4, 4)
        ):
            got = tuple(pose.shape) if isinstance(pose, torch.Tensor) else type(pose)
            raise ValueError(
                f"dynamic obstacle '{name}' pose must be (B, 4, 4), got {got}."
            )


_WORLD_REPRESENTATIONS = frozenset({"auto", "voxel", "cuboid", "sphere", "capsule"})


def _validate_world_cfg(cfg: CuroboWorldCfg) -> None:
    """Validate collision-world representation policy settings."""
    if cfg.representation not in _WORLD_REPRESENTATIONS:
        raise ValueError(
            f"CuroboWorldCfg.representation must be one of "
            f"{sorted(_WORLD_REPRESENTATIONS)}, got {cfg.representation!r}."
        )
    invalid_overrides = {
        name: value
        for name, value in cfg.overrides.items()
        if value not in _WORLD_REPRESENTATIONS
    }
    if invalid_overrides:
        raise ValueError(
            f"CuroboWorldCfg.overrides contains unsupported representations: "
            f"{invalid_overrides}."
        )
    if cfg.mesh_triangle_threshold < 0:
        raise ValueError("CuroboWorldCfg.mesh_triangle_threshold must be non-negative.")
    if cfg.max_voxel_count <= 0:
        raise ValueError("CuroboWorldCfg.max_voxel_count must be positive.")
    if len(cfg.plane_dims) != 3 or any(value <= 0.0 for value in cfg.plane_dims):
        raise ValueError(
            "CuroboWorldCfg.plane_dims must contain three positive dimensions."
        )


# =============================================================================
# Lazy cuRobo V2 binding acquisition
# =============================================================================


class _LocalCaptureCoordinator:
    """Fallback per-device capture lock when DexSim's coordinator is unavailable."""

    _instance: "_LocalCaptureCoordinator | None" = None
    _instance_lock = threading.Lock()

    def __init__(self) -> None:
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    @classmethod
    def get(cls) -> "_LocalCaptureCoordinator":
        """Return the process-wide fallback coordinator."""
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def acquire_for_capture(
        self,
        device: str,
        owner: object,  # noqa: ARG002 - API-compatible with DexSim coordinator
        timeout: float | None = None,
        wait_log_interval: float | None = None,  # noqa: ARG002
    ) -> bool:
        """Acquire the lock for ``device`` within ``timeout``."""
        with self._locks_guard:
            lock = self._locks.setdefault(str(device), threading.Lock())
        if timeout is None:
            lock.acquire()
            return True
        return lock.acquire(timeout=max(0.0, float(timeout)))

    def release_for_capture(
        self,
        device: str,
        owner: object,  # noqa: ARG002 - API-compatible with DexSim coordinator
    ) -> None:
        """Release the lock for ``device`` when held."""
        with self._locks_guard:
            lock = self._locks.get(str(device))
        if lock is not None and lock.locked():
            lock.release()


class _CaptureOwner:
    """Weak-referenceable identity for one backend capture attempt."""


@contextmanager
def _torch_cuda_graph_capture_mode(mode: str) -> Iterator[None]:
    """Temporarily force a capture mode for cuRobo's PyTorch graph contexts.

    cuRobo graph executors use ``torch.cuda.graph`` but do not
    forward its ``capture_error_mode`` argument. The patch is deliberately
    scoped to planner warmup/planning and restored even when capture raises.
    """
    valid_modes = ("global", "thread_local", "relaxed")
    if mode not in valid_modes:
        raise ValueError(
            "CuroboPlannerCfg.cuda_graph_capture_error_mode must be one of "
            f"{valid_modes}, got {mode!r}."
        )

    with _TORCH_CUDA_GRAPH_PATCH_LOCK:
        original_graph = torch.cuda.graph

        def graph_with_capture_mode(*args: "Any", **kwargs: "Any") -> "Any":
            kwargs["capture_error_mode"] = mode
            return original_graph(*args, **kwargs)

        torch.cuda.graph = graph_with_capture_mode  # type: ignore[assignment]
        try:
            yield
        finally:
            torch.cuda.graph = original_graph  # type: ignore[assignment]


def _get_capture_coordinator() -> "Any":
    """Return DexSim Newton's shared capture coordinator when available."""
    try:
        coordinator_mod = importlib.import_module(
            "dexsim.engine.newton_physics.capture_coordinator"
        )
    except (ImportError, AttributeError):
        logger.log_warning(
            "DexSim CaptureCoordinator is unavailable; cuRobo CUDA graph "
            "capture will use a local per-device lock."
        )
        return _LocalCaptureCoordinator.get()
    return coordinator_mod.CaptureCoordinator.get()


def _configure_curobo_logging(log_level: str) -> None:
    """Set cuRobo's logger level without reconfiguring the root logger.

    Args:
        log_level: One of ``"debug"``, ``"info"``, ``"warning"``/``"warn"``,
            or ``"error"``. Matching is case-insensitive.

    Raises:
        ValueError: If ``log_level`` is unsupported.
    """
    levels = {
        "debug": logging.DEBUG,
        "info": logging.INFO,
        "warn": logging.WARNING,
        "warning": logging.WARNING,
        "error": logging.ERROR,
    }
    normalized = str(log_level).lower()
    if normalized not in levels:
        raise ValueError(
            "CuroboPlannerCfg.log_level must be one of "
            f"{tuple(levels)}, got {log_level!r}."
        )
    logging.getLogger("curobo").setLevel(levels[normalized])


def _require_curobo(log_level: str = "error") -> "Any":
    """Lazily import and bundle the cuRobo V2-Fast public facade types.

    Args:
        log_level: cuRobo logger level applied before importing the backend.

    Returns:
        A namespace exposing ``MotionPlanner``, ``MotionPlannerCfg``,
        ``BatchMotionPlanner``, ``JointState``, ``Pose``, and ``GoalToolPose``.

    Raises:
        ImportError: If cuRobo V2-Fast is not installed, with an actionable message
            naming NVIDIA's CUDA-matched source variants.
    """
    _configure_curobo_logging(log_level)
    matmul_precision = torch.get_float32_matmul_precision()
    matmul_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_allow_tf32 = torch.backends.cudnn.allow_tf32
    try:
        # This public module was introduced with V2-Fast. Fail with the same
        # installation guidance for legacy V2 instead of a factory TypeError.
        importlib.import_module("curobo.trajectory_timeopt")
        planner_mod = importlib.import_module("curobo.motion_planner")
        batch_mod = importlib.import_module("curobo.batch_motion_planner")
        collision_mod = importlib.import_module("curobo.collision_checking")
        scene_mod = importlib.import_module("curobo.scene")
        types_mod = importlib.import_module("curobo.types")
        runtime_mod = importlib.import_module("curobo._src.runtime")
    except ModuleNotFoundError as exc:
        raise ImportError(
            "cuRobo V2-Fast (0.9+) is required for the 'curobo' planner but was not found. "
            "Install NVIDIA's CUDA-matched source package separately, e.g. "
            "`pip install 'nvidia-curobo[cu12] @ "
            "git+https://github.com/NVlabs/curobo.git@v0.9.0'` for CUDA 12.x "
            "or replace `cu12` with `cu13` for CUDA 13.x. "
            f"See {_CUROBO_INSTALL_URL} for details."
        ) from exc
    finally:
        # cuRobo imports enable TF32 process-wide. Preserve the caller's
        # numerical policy so unrelated FK/IK retains its requested precision.
        torch.backends.cuda.matmul.allow_tf32 = matmul_allow_tf32
        torch.backends.cudnn.allow_tf32 = cudnn_allow_tf32
        # Restore this last: writing allow_tf32 also changes "medium" to "high".
        torch.set_float32_matmul_precision(matmul_precision)
    return SimpleNamespace(
        MotionPlanner=planner_mod.MotionPlanner,
        MotionPlannerCfg=planner_mod.MotionPlannerCfg,
        BatchMotionPlanner=batch_mod.BatchMotionPlanner,
        RobotCollisionChecker=collision_mod.RobotCollisionChecker,
        RobotCollisionCheckerCfg=collision_mod.RobotCollisionCheckerCfg,
        JointState=types_mod.JointState,
        Pose=types_mod.Pose,
        GoalToolPose=types_mod.GoalToolPose,
        DeviceCfg=types_mod.DeviceCfg,
        ToolPoseCriteria=types_mod.ToolPoseCriteria,
        Runtime=runtime_mod,
        Scene=scene_mod.Scene,
    )


def _resolve_curobo_device(
    configured_device: str | int | torch.device | None,
    simulation_device: torch.device,
) -> torch.device:
    """Resolve cuRobo's concrete CUDA device independently of physics."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "cuRobo V2 requires CUDA even when SimulationManager uses CPU "
            "physics, but torch.cuda.is_available() is False."
        )

    if configured_device is None:
        if simulation_device.type == "cuda" and simulation_device.index is not None:
            device = simulation_device
        else:
            device = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(configured_device, int):
        device = torch.device("cuda", configured_device)
    else:
        device = torch.device(configured_device)
        if device.type != "cuda":
            raise ValueError(
                "CuroboPlannerCfg.cuda_device must select a CUDA device, "
                f"got {configured_device!r}."
            )
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())

    assert device.index is not None
    device_count = torch.cuda.device_count()
    if device.index < 0 or device.index >= device_count:
        raise RuntimeError(
            f"cuRobo CUDA device index {device.index} is unavailable; "
            f"torch reports {device_count} CUDA device(s)."
        )
    return device


# =============================================================================
# CuroboPlanner
# =============================================================================


class CuroboPlanner(BasePlanner):
    r"""cuRobo V2 collision-aware motion-planning backend.

    The planner lazily imports cuRobo V2 at construction time and builds a
    ``MotionPlanner`` (single environment) or ``BatchMotionPlanner`` (batched
    environments) in the simulator process. Backends are cached per control
    part, batch size, collision-world mode, and goal type, so there is no helper
    process, IPC tensor copy, or second CUDA context.

    CUDA graphs are enabled by default. Initialization uses DexSim Newton's
    per-device capture coordinator, synchronizes the CUDA device before and
    after warmup, and records PyTorch graphs in
    ``"thread_local"`` capture mode so the DexSim renderer can continue issuing
    CUDA calls from its own thread. A coordinator timeout may safely downgrade
    before capture begins; a failure during capture is raised because the CUDA
    context may already be invalid.

    Cartesian (``EEF_MOVE``) targets are forwarded to cuRobo unchanged because
    the backend accepts them directly and performs its own collision-aware IK
    and trajectory optimization. Robot-to-world collision checking remains
    enabled. Robot self-collision checking is disabled unless
    :attr:`CuroboPlannerCfg.self_collision` is set.
    By default the returned collision-checked samples are arc-length resampled to
    the action's ``sample_interval`` waypoint count
    (``preserve_plan_samples=False``); set
    :attr:`CuroboPlannerCfg.preserve_plan_samples=True` to keep cuRobo's own
    samples unchanged.

    Args:
        cfg: Configuration for the cuRobo planner.
        query_snapshot: Optional owned environment-batched observation for a fresh static-world
            query. Its frame applies to world snapshots, goals and payload.

    Raises:
        ImportError: If cuRobo V2 is not installed.
        RuntimeError: If CUDA is unavailable for cuRobo.
        ValueError: If ``robot_uid`` is missing or the robot is not found.
    """

    supported_move_types = frozenset({MoveType.EEF_MOVE, MoveType.JOINT_MOVE})
    supports_heterogeneous_waypoints = True
    """Sequential segments retain their individual pose or joint backend."""
    supports_collision_world_updates = True
    supports_joint_trajectory_validation = True

    @property
    def preserve_plan_samples(self) -> bool:
        """Whether callers must retain this planner's raw samples exactly.

        Mirrors :attr:`CuroboPlannerCfg.preserve_plan_samples`; read by the
        atomic-skill motion adapter to decide whether to resample the returned
        trajectory to the action's ``sample_interval``.
        """
        return self.cfg.preserve_plan_samples

    @property
    def collision_world_info(self) -> CollisionWorldInfo:
        """Return the configured collision-world integration contract.

        With :attr:`CuroboPlannerCfg.world_change_at_collision_resolution` the
        contract reports the larger of the collision activation distance and
        the world voxel size as its change resolution.
        """
        return CollisionWorldInfo(
            entity_ids=tuple(
                name for name, _ in _named_rigid_objects(self.cfg.world.rigid_objects)
            ),
            dynamic_entity_ids=tuple(self.cfg.world.dynamic_obstacle_names),
            batch_mode="per_env" if self.cfg.world.multi_env else "shared",
            supports_updates=self.supports_collision_world_updates,
            change_resolution=(
                max(
                    float(self.cfg.collision_activation_distance),
                    float(self.cfg.world.voxel_size),
                )
                if self.cfg.world_change_at_collision_resolution
                else None
            ),
        )

    def validate_joint_trajectory(
        self,
        trajectory: torch.Tensor,
        *,
        control_part: str,
        obstacle_poses: Mapping[str, torch.Tensor] | None = None,
        disabled_obstacles: tuple[str, ...] = (),
    ) -> torch.Tensor:
        """Validate every supplied joint sample with cuRobo collision models.

        The samples are not replanned or replaced. They are mapped from the
        simulator's control-part order into the exact cuRobo model, then checked
        against joint bounds and the live world collision model. Self-collision
        is disabled consistently with motion planning. Each sample uses cuRobo's
        kinematics and public costs directly to accommodate its 0.8 state and
        buffer contracts while retaining batched environments.

        Args:
            trajectory: Joint positions with shape ``(B, T, D)``.
            control_part: Configured part whose joint order the samples use.
            obstacle_poses: Current world poses for configured dynamic obstacles.
            disabled_obstacles: Dynamic obstacles left out of the check.

        Returns:
            A boolean ``(B, T)`` mask on the trajectory device.
        """
        snapshot = getattr(self, "_query_snapshot", None)
        if snapshot is not None and snapshot.payload is not None:
            raise NotImplementedError(
                "Payload snapshots require untouched planner samples; arbitrary "
                "trajectory validation has no attached checker."
            )
        if (
            not isinstance(trajectory, torch.Tensor)
            or not trajectory.is_floating_point()
            or trajectory.dim() != 3
            or 0 in trajectory.shape
            or not bool(torch.isfinite(trajectory).all().item())
        ):
            raise ValueError("trajectory must be finite floating shape (B, T, D).")
        batch_size, horizon, dof = trajectory.shape
        self._validate_query_backend(control_part, batch_size)
        observed = self._observed_passive_locks(control_part)
        backend = next(
            (
                cached
                for (part, batch, _graph, _mode), cached in getattr(
                    self, "_backend_cache", {}
                ).items()
                if part == control_part
                and batch == batch_size
                and self._passive_locks_match(
                    getattr(cached, "passive_locks", None), observed
                )
            ),
            None,
        )
        if backend is None:
            backend = self._get_backend(control_part, batch_size, MoveType.JOINT_MOVE)
        else:
            self._place_static_obstacles(backend)
        if dof != len(backend.sim_joint_names):
            raise ValueError(
                f"Trajectory for {control_part!r} has {dof} joints, expected "
                f"{len(backend.sim_joint_names)}."
            )

        dynamic_ids = tuple(self.cfg.world.dynamic_obstacle_names)
        if dynamic_ids and obstacle_poses is None:
            raise ValueError(
                "Live dynamic-obstacle poses are required for exact trajectory "
                "validation."
            )
        poses = None if obstacle_poses is None else dict(obstacle_poses)
        if poses is not None:
            _validate_dynamic_obstacles(poses, list(dynamic_ids))
            missing = sorted(set(dynamic_ids).difference(poses))
            extra = sorted(set(poses).difference(dynamic_ids))
            if missing or extra:
                raise ValueError(
                    "Dynamic collision obstacle IDs do not match the planner "
                    f"configuration; missing={missing}, extra={extra}."
                )
            if poses:
                base_pose_inv = pose_inv(self._get_sim_base_pose(backend, batch_size))
                self.update_dynamic_obstacles(
                    poses,
                    backend,
                    base_pose_inv,
                )
        if dynamic_ids:
            self._switch_dynamic_obstacles(backend, disabled_obstacles)

        if backend.collision_checker is None:
            checker_cfg = self._bindings.RobotCollisionCheckerCfg.load_from_config(
                robot_config=self._query_runtime_robot_config(
                    backend.profile.robot_config_path,
                    getattr(backend, "passive_locks", None),
                ),
                scene_collision_checker=backend.planner.scene_collision_checker,
                device_cfg=self._bindings.DeviceCfg(device=self._curobo_device),
                num_envs=batch_size,
                collision_activation_distance=self.cfg.collision_activation_distance,
            )
            checker_cfg.self_collision_cost = None
            backend.collision_checker = self._bindings.RobotCollisionChecker(
                checker_cfg
            )

        self._to_curobo_joint_state(trajectory[:, 0], backend)
        assert backend.sim_to_curobo_col_idx is not None
        curobo_trajectory = trajectory.to(
            device=self._curobo_device,
            dtype=torch.float32,
        ).index_select(-1, backend.sim_to_curobo_col_idx)
        env_query_idx = (
            torch.arange(batch_size, device=self._curobo_device, dtype=torch.int32)
            if self.cfg.world.multi_env
            else None
        )
        samples: list[torch.Tensor] = []
        device_context = (
            torch.cuda.device(self._curobo_device)
            if self._curobo_device.type == "cuda"
            else nullcontext()
        )
        with device_context:
            for sample_index in range(horizon):
                sample = curobo_trajectory[
                    :, sample_index : sample_index + 1
                ].contiguous()
                checker = backend.collision_checker
                state = checker.get_kinematics(sample)
                valid = checker.get_bound(sample).sum(dim=-1) == 0.0
                # cuRobo 0.8's validate() passes raw sphere tensors to a cost
                # that now expects KinematicsState. Use its public costs with
                # that state and the same world/limits as the planner.
                if checker.collision_constraint is not None:
                    if sample_index == 0:
                        checker.collision_constraint.update_num_spheres(
                            state.robot_spheres.shape[-2],
                            batch_size=batch_size,
                            horizon=1,
                        )
                    world_cost = checker.collision_constraint.forward(
                        state, idxs_env_query=env_query_idx
                    )
                    valid &= (world_cost == 0.0).reshape(batch_size, 1, -1).all(dim=-1)
                samples.append(valid[:, 0].to(torch.bool))
        return torch.stack(samples, dim=1).to(trajectory.device)

    def __init__(
        self,
        cfg: CuroboPlannerCfg,
        *,
        query_snapshot: CuroboQuerySnapshot | None = None,
    ) -> None:
        if (
            query_snapshot is not None
            and type(query_snapshot) is not CuroboQuerySnapshot
        ):
            raise TypeError("query_snapshot must be CuroboQuerySnapshot or None.")
        self._query_snapshot = (
            None if query_snapshot is None else replace(query_snapshot)
        )
        self._query_control_part: str | None = None
        self._query_closed = False
        self._payload_managers: dict[int, list[Any]] = {}
        if query_snapshot is not None:
            self._validate_query_cfg(cfg)
            if (
                query_snapshot.payload is not None
                and query_snapshot.payload.object_id in (cfg.world.rigid_objects or {})
            ):
                raise ValueError(
                    "Exclude the attached payload from the world snapshot."
                )
            self.supports_collision_world_updates = False
            self.supports_joint_trajectory_validation = query_snapshot.payload is None
        super().__init__(cfg)
        self.cfg: CuroboPlannerCfg = cfg
        self._configured_max_velocity = cfg.max_velocity
        self._configured_max_acceleration = cfg.max_acceleration
        self.device = torch.device(self.robot.device)
        self._curobo_device = _resolve_curobo_device(
            cfg.cuda_device,
            self.device,
        )
        # cuRobo and Warp contain a few current-device-sensitive initialization
        # paths, so select the dedicated planning GPU before importing them.
        torch.cuda.set_device(self._curobo_device)
        self._bindings = _require_curobo(cfg.log_level)
        self._backend_cache: dict[tuple[str, int, bool, MoveType], "_CuroboBackend"] = (
            {}
        )
        self._dynamic_shape_cache: dict[str, list[tuple[str, torch.Tensor]]] = {}
        world_cfg = cfg.world
        _validate_world_cfg(world_cfg)
        if world_cfg.voxel_size <= 0.0:
            logger.log_error(
                f"CuroboWorldCfg.voxel_size must be positive, got "
                f"{world_cfg.voxel_size}.",
                ValueError,
            )
        if world_cfg.voxel_padding < 0.0:
            logger.log_error(
                f"CuroboWorldCfg.voxel_padding must be non-negative, got "
                f"{world_cfg.voxel_padding}.",
                ValueError,
            )
        if cfg.warmup_iterations < 0:
            logger.log_error(
                "CuroboPlannerCfg.warmup_iterations must be non-negative.",
                ValueError,
            )
        if (
            cfg.capture_acquire_timeout is not None
            and cfg.capture_acquire_timeout < 0.0
        ):
            logger.log_error(
                "CuroboPlannerCfg.capture_acquire_timeout must be non-negative "
                "or None.",
                ValueError,
            )
        if cfg.cuda_graph_capture_error_mode not in (
            "global",
            "thread_local",
            "relaxed",
        ):
            logger.log_error(
                "CuroboPlannerCfg.cuda_graph_capture_error_mode must be "
                "'global', 'thread_local', or 'relaxed'; got "
                f"{cfg.cuda_graph_capture_error_mode!r}.",
                ValueError,
            )

    def default_plan_options(self) -> CuroboPlanOptions:
        """Return backend-default planning options."""
        return CuroboPlanOptions()

    def with_motion_context(
        self,
        options: PlanOptions,
        *,
        start_qpos: torch.Tensor | None,
        control_part: str | None,
    ) -> CuroboPlanOptions:
        """Forward MotionGenerator context into :class:`CuroboPlanOptions`."""
        if not isinstance(options, CuroboPlanOptions):
            logger.log_error("CuroboPlanner requires CuroboPlanOptions", TypeError)
        if options.start_qpos is None:
            options.start_qpos = start_qpos
        if options.control_part is None:
            options.control_part = control_part
        return options

    def prepare_backend(
        self,
        *,
        control_part: str,
        batch_size: int,
        move_type: MoveType = MoveType.EEF_MOVE,
    ) -> dict[str, object]:
        """Materialize and warm one lazy cuRobo backend without planning a case.

        This explicit lifecycle hook lets deployment tooling and benchmarks
        separate one-time robot/voxel-world generation and collision setup,
        CUDA graph capture, and cuRobo warmup from the first real planning call.
        Repeated calls for the same backend key reuse the cached backend.

        Args:
            control_part: Robot control part to prepare.
            batch_size: Goal batch size used by the future planning calls.
            move_type: Goal type whose cuRobo buffers and graph are prepared.

        Returns:
            Metadata describing the resolved backend and actual CUDA graph mode.

        Raises:
            ValueError: If the batch size or move type is unsupported.
        """
        if batch_size < 1:
            logger.log_error("batch_size must be >= 1.", ValueError)
        if move_type not in self.supported_move_types:
            logger.log_error(
                f"cuRobo cannot prepare unsupported move type {move_type}.",
                ValueError,
            )
        robot_batch_size = int(getattr(self.robot, "num_instances", 1))
        if batch_size not in (1, robot_batch_size):
            logger.log_error(
                f"batch_size={batch_size} must be 1 or robot.num_instances="
                f"{robot_batch_size}.",
                ValueError,
            )
        backend = self._get_backend(control_part, batch_size, move_type)
        return {
            "control_part": backend.control_part,
            "batch_size": backend.batch_size,
            "move_type": backend.planning_mode.name,
            "multi_env": bool(self.cfg.world.multi_env),
            "use_cuda_graph": backend.use_cuda_graph,
            "graph_planner_algorithm": backend.graph_planner_algorithm,
            "enable_timeopt": self.cfg.enable_timeopt,
        }

    def with_collision_world(
        self,
        options: PlanOptions,
        *,
        obstacle_poses: Mapping[str, torch.Tensor],
    ) -> CuroboPlanOptions:
        """Bind snapshot obstacle poses to one cuRobo planning attempt.

        Args:
            options: Reusable caller options copied by the atomic-skill layer.
            obstacle_poses: Batched simulator-world poses keyed by configured
                dynamic obstacle name.

        Returns:
            cuRobo options containing an owned obstacle-pose mapping.
        """
        if not isinstance(options, CuroboPlanOptions):
            logger.log_error("CuroboPlanner requires CuroboPlanOptions", TypeError)
        merged = {
            name: pose.clone()
            for name, pose in (options.dynamic_obstacle_poses or {}).items()
        }
        merged.update({name: pose.clone() for name, pose in obstacle_poses.items()})
        options.dynamic_obstacle_poses = merged or None
        return options

    @validate_plan_options(options_cls=CuroboPlanOptions)
    def plan(
        self,
        target_states: list[PlanState],
        options: CuroboPlanOptions = CuroboPlanOptions(),
    ) -> PlanResult:
        r"""Plan a collision-aware trajectory through ``target_states``.

        ``EEF_MOVE`` waypoints are forwarded to cuRobo's ``plan_pose``;
        ``JOINT_MOVE`` waypoints use ``plan_cspace``. Multi-waypoint plans
        chain sequentially: each segment starts from the previous segment's
        final sample, and the returned collision-checked samples are
        concatenated without resampling.

        Args:
            target_states: List of :class:`PlanState` waypoints. ``EEF_MOVE``
                entries carry ``xpos`` ``(B, 4, 4)``; ``JOINT_MOVE`` entries
                carry ``qpos`` ``(B, controlled_dof)``.
            options: :class:`CuroboPlanOptions` carrying the runtime context.

        Returns:
            :class:`PlanResult` with env-batched tensors. ``success`` is
            ``(B,)`` bool; ``positions`` is ``(B, N, controlled_dof)``;
            ``dt`` is ``(B, N)``; ``duration`` is ``(B,)``. Failed environments
            (planning failure or ``total_time`` over budget) hold ``start_qpos``.
        """
        if not target_states:
            return PlanResult(
                success=torch.zeros(0, dtype=torch.bool, device=self.device),
                positions=None,
            )
        self._validate_path_constraints(target_states, options)
        # MotionGenOptions carries backend-neutral per-invocation limits. Keep
        # the planner-owned baseline so a later call without overrides does not
        # inherit a previous invocation's stricter budget. The backend cache key
        # includes these values and therefore rebuilds the CUDA planner/YAML when
        # the effective limits change.
        self.cfg.max_velocity = (
            self._configured_max_velocity
            if options.max_velocity is None
            else options.max_velocity
        )
        self.cfg.max_acceleration = (
            self._configured_max_acceleration
            if options.max_acceleration is None
            else options.max_acceleration
        )
        control_part = self._resolve_control_part(options)
        start = self._resolve_start_qpos(options.start_qpos, control_part)
        move_types = {target.move_type for target in target_states}
        unsupported = move_types.difference((MoveType.EEF_MOVE, MoveType.JOINT_MOVE))
        if unsupported:
            logger.log_error(
                f"cuRobo does not support move types {sorted(str(x) for x in unsupported)}.",
                ValueError,
            )
        goal_configuration = getattr(self.cfg, "pose_goal_configuration", "planner")
        if goal_configuration not in ("planner", "nearest"):
            logger.log_error(
                "CuroboPlannerCfg.pose_goal_configuration must be 'planner' or "
                f"'nearest', got {goal_configuration!r}.",
                ValueError,
            )
        if (
            goal_configuration == "nearest"
            and MoveType.EEF_MOVE in move_types
            and start.shape[0] == 1
        ):
            # Pose goals are reached through a joint goal chosen from IK.
            move_types.add(MoveType.JOINT_MOVE)
        backends = {
            move_type: self._get_backend(
                control_part,
                start.shape[0],
                move_type,
            )
            for move_type in move_types
        }
        transform_backend = backends.get(
            MoveType.EEF_MOVE, next(iter(backends.values()))
        )
        # Compute the live sim base pose + its inverse once per plan and reuse it
        # across every EEF segment and every dynamic-obstacle update (the robot
        # does not move during planning), instead of re-querying get_link_pose +
        # re-inverting per segment / obstacle. Skipped for pure
        # joint-move plans with no dynamic obstacles, which never need it.
        needs_base_pose = bool(options.dynamic_obstacle_poses) or any(
            t.move_type == MoveType.EEF_MOVE for t in target_states
        )
        sim_base_pose_inv = (
            pose_inv(self._get_sim_base_pose(transform_backend, start.shape[0]))
            if needs_base_pose
            else None
        )
        for backend in backends.values():
            self.update_dynamic_obstacles(
                options.dynamic_obstacle_poses, backend, sim_base_pose_inv
            )
            self._switch_dynamic_obstacles(backend, options.disabled_obstacles)
        held = self._held_object_payload(options, control_part, start)
        return self._plan_around_dynamic_obstacles(
            held,
            target_states,
            start,
            backends,
            options,
            sim_base_pose_inv,
            control_part=control_part,
        )

    def _plan_around_dynamic_obstacles(
        self,
        held: CuroboPayload | None,
        target_states: list[PlanState],
        start: torch.Tensor,
        backends: dict[MoveType, _CuroboBackend],
        options: CuroboPlanOptions,
        sim_base_pose_inv: torch.Tensor | None,
        *,
        control_part: str,
    ) -> PlanResult:
        """Plan around the dynamic obstacles, or without them when allowed.

        With :attr:`CuroboPlanOptions.dynamic_obstacle_fallback`, a motion the
        dynamic obstacles block is planned again without them. A fallback plan
        that succeeds notes the obstacles it left out, so the caller does not
        count their later motion as a change to this plan's collision world.
        """
        result = self._plan_carrying(
            held, target_states, start, backends, options, sim_base_pose_inv
        )
        dynamic_names = tuple(self.cfg.world.dynamic_obstacle_names)
        if (
            not options.dynamic_obstacle_fallback
            # Disabled obstacles and validation are shared by all rows.
            # Do not replace valid paths with a weaker whole-batch retry.
            or bool(torch.as_tensor(result.success).any())
            or set(dynamic_names) <= set(options.disabled_obstacles)
        ):
            return result
        logger.log_warning(
            f"cuRobo could not plan for '{control_part}' around the dynamic "
            "obstacles; planning without them."
        )
        left_out = set(dynamic_names).difference(options.disabled_obstacles)
        options.disabled_obstacles = tuple(sorted(dynamic_names))
        for backend in backends.values():
            self._switch_dynamic_obstacles(backend, options.disabled_obstacles)
        result = self._plan_carrying(
            held, target_states, start, backends, options, sim_base_pose_inv
        )
        if bool(torch.as_tensor(result.success).any()):
            _note_left_out_obstacles(left_out)
        return result

    def _plan_carrying(
        self,
        held: CuroboPayload | None,
        target_states: list[PlanState],
        start: torch.Tensor,
        backends: dict[MoveType, _CuroboBackend],
        options: CuroboPlanOptions,
        sim_base_pose_inv: torch.Tensor | None,
    ) -> PlanResult:
        """Plan with ``held`` attached, or as before when it blocks the motion.

        The held object's spheres only approximate it, so a motion they block
        is planned again without them.
        """
        if held is None:
            return self._plan_segments(
                target_states, start, backends, options, sim_base_pose_inv
            )
        carrying: list[_CuroboBackend] = []
        try:
            for backend in backends.values():
                carrying.append(backend)
                self._attach_payload(backend, held, start)
            result = self._plan_segments(
                target_states,
                start,
                backends,
                options,
                sim_base_pose_inv,
                carrying=carrying,
            )
        finally:
            self._release_held_object(carrying)
        if bool(torch.as_tensor(result.success).all()):
            return result
        logger.log_warning(
            f"cuRobo could not plan with held object {held.object_id!r}; "
            "planning without it."
        )
        return self._plan_segments(
            target_states, start, backends, options, sim_base_pose_inv
        )

    def _held_object_payload(
        self, options: CuroboPlanOptions, control_part: str, start: torch.Tensor
    ) -> CuroboPayload | None:
        """Fit spheres to the object held by ``control_part`` for this plan."""
        held = (options.held_objects or {}).get(control_part)
        if held is None or int(self.cfg.held_object_spheres) <= 0:
            return None
        if getattr(self, "_query_snapshot", None) is not None:
            raise ValueError("Observed queries carry their payload in the snapshot.")
        if start.shape[0] != 1:
            logger.log_warning(
                "cuRobo plans a held object for one environment only; planning "
                f"{start.shape[0]} environments as if the hand were empty."
            )
            return None
        cache = self.__dict__.setdefault("_held_object_spheres", {})
        key = (held.object_id, held.mesh_digest)
        if key not in cache:
            cache[key] = self._fit_held_object_spheres(held)
        return CuroboPayload(
            object_id=held.object_id,
            control_part=control_part,
            spheres=cache[key],
            object_pose=held.object_pose,
        )

    def _fit_held_object_spheres(self, held: CuroboHeldObject) -> torch.Tensor:
        """Fit at most the reserved number of spheres to a held object's mesh."""
        import trimesh
        from curobo._src.geom.sphere_fit.fit_spheres import fit_spheres_to_mesh

        mesh = trimesh.Trimesh(
            vertices=held.vertices.detach().cpu().double().numpy(),
            faces=held.triangles.detach().cpu().long().numpy(),
            process=False,
        )
        with torch.cuda.device(self._curobo_device):
            result = fit_spheres_to_mesh(
                mesh,
                num_spheres=int(self.cfg.held_object_spheres),
                device_cfg=self._bindings.DeviceCfg(device=self._curobo_device),
            )
        spheres = torch.cat([result.centers, result.radii.unsqueeze(-1)], dim=-1)
        spheres = spheres[: int(self.cfg.held_object_spheres)].float()
        limit = float(self.cfg.held_object_sphere_radius)
        if float(spheres[:, 3].max()) > limit:
            logger.log_warning(
                f"Held object {held.object_id!r} has spheres up to "
                f"{float(spheres[:, 3].max()):.3f} m, above the "
                f"{limit:.3f} m the world grid is padded for."
            )
        logger.log_info(
            f"cuRobo fitted {len(spheres)} spheres to held object {held.object_id!r}."
        )
        return spheres

    def _release_held_object(self, carrying: list[_CuroboBackend]) -> None:
        """Free the spheres of every backend still carrying a held object."""
        while carrying:
            error = self._detach_payload(carrying.pop())
            if error is not None:
                logger.log_warning(f"cuRobo held-object release failed: {error}")

    def _switch_dynamic_obstacles(
        self, backend: _CuroboBackend, disabled: tuple[str, ...]
    ) -> None:
        """Check every dynamic obstacle in ``backend`` except ``disabled`` ones.

        Nothing is switched while no plan on the backend has disabled any.
        """
        disabled_set = frozenset(disabled or ())
        unknown = disabled_set.difference(self.cfg.world.dynamic_obstacle_names)
        if unknown:
            logger.log_error(
                f"Disabled obstacles {sorted(unknown)} are not configured dynamic "
                "obstacles.",
                ValueError,
            )
        if backend.disabled_obstacles == disabled_set:
            return
        checker = backend.planner.scene_collision_checker
        envs = range(backend.batch_size) if self.cfg.world.multi_env else (0,)
        for name in self.cfg.world.dynamic_obstacle_names:
            enable = name not in disabled_set
            for shape_name, _ in self._dynamic_obstacle_shapes(name):
                for env_idx in envs:
                    checker.enable_obstacle(shape_name, enable=enable, env_idx=env_idx)
        backend.disabled_obstacles = disabled_set
        if disabled_set:
            logger.log_info(
                f"cuRobo plans without obstacles {sorted(disabled_set)} on "
                f"'{backend.control_part}'."
            )

    _NEAREST_IK_CANDIDATES = 3
    """Distinct IK solutions tried, nearest first, before the default pose plan."""

    def _plan_pose_to_nearest_ik(
        self,
        goal: "Any",
        current: torch.Tensor,
        pose_backend: _CuroboBackend,
        joint_backend: _CuroboBackend,
        max_attempts: int,
    ) -> tuple[Any, _CuroboBackend] | None:
        """Reach a pose goal through the IK solution nearest the start joints.

        Args:
            goal: Native pose goal of ``pose_backend``.
            current: Simulator-order start joints ``(1, dof)``.
            pose_backend: Backend whose tool frame the goal refers to.
            joint_backend: Joint-goal backend of the same control part.
            max_attempts: Native planning attempts per joint goal.

        Returns:
            The successful native result and the backend that produced it, or
            ``None`` when IK finds no solution or none of the nearest distinct
            solutions is reachable, leaving the pose plan to the caller.
        """
        planner = pose_backend.planner
        start = self._to_curobo_joint_state(current, pose_backend)
        dof = start.position.shape[-1]
        with (
            self._planning_capture_scope(pose_backend),
            torch.cuda.device(self._curobo_device),
        ):
            # One IK seed starts at the current joints, so the solution reached
            # continuously from the start is found in every run; the rest of
            # the seeds stay random.
            ik = planner.ik_solver.solve_pose(
                goal,
                return_seeds=int(planner.trajopt_solver.config.num_seeds),
                current_state=start,
                seed_config=start.position.reshape(1, 1, dof),
            )
        success = ik.success.reshape(-1)
        if not bool(success.any()):
            return None
        solutions = ik.solution.reshape(-1, dof)[success]
        distance = torch.linalg.vector_norm(
            solutions - start.position.reshape(1, dof), dim=-1
        )
        # cuRobo order back to simulator order, as _to_curobo_joint_state maps it.
        to_curobo = pose_backend.sim_to_curobo_col_idx
        tried: list[torch.Tensor] = []
        for index in torch.argsort(distance).tolist():
            solution = solutions[index]
            if any(torch.allclose(solution, other, atol=1e-2) for other in tried):
                continue
            tried.append(solution)
            sim_goal = current[0].to(solution.device, dtype=solution.dtype).clone()
            sim_goal[to_curobo] = solution
            goal_state = self._to_curobo_joint_goal(sim_goal[None], joint_backend)
            with (
                self._planning_capture_scope(joint_backend),
                torch.cuda.device(self._curobo_device),
            ):
                result = joint_backend.planner.plan_cspace(
                    goal_state,
                    self._to_curobo_joint_state(current, joint_backend),
                    max_attempts=max_attempts,
                    enable_graph_attempt=1,
                )
            if result is not None and bool(torch.as_tensor(result.success).any()):
                logger.log_info(
                    f"cuRobo reached the pose goal through IK solution "
                    f"{len(tried)} by distance ({float(distance[index]):.3f} rad "
                    f"from the start, {int(success.sum())} solutions)."
                )
                return result, joint_backend
            if len(tried) >= self._NEAREST_IK_CANDIDATES:
                break
        logger.log_info(
            "cuRobo found no reachable nearby IK solution; planning to the pose."
        )
        return None

    # ------------------------------------------------------------------
    # Profile / start resolution
    # ------------------------------------------------------------------

    def _resolve_control_part(self, options: CuroboPlanOptions) -> str:
        """Resolve and validate the requested control part against the robot."""
        control_part = options.control_part
        if control_part is None:
            logger.log_error("CuroboPlanOptions.control_part is required.", ValueError)
        control_parts = getattr(self.robot, "control_parts", None) or {}
        if control_part not in control_parts:
            logger.log_error(
                f"Robot '{self.cfg.robot_uid}' has no control part '{control_part}'. "
                f"Available control parts: {sorted(control_parts)}.",
                ValueError,
            )
        return control_part

    def _resolve_start_qpos(
        self, start_qpos: torch.Tensor | None, control_part: str
    ) -> torch.Tensor:
        """Resolve the planning start qpos into ``(B, controlled_dof)``."""
        if start_qpos is None:
            snapshot = getattr(self, "_query_snapshot", None)
            if snapshot is None:
                start_qpos = self.robot.get_qpos(name=control_part)
            else:
                if snapshot.full_qpos.shape[1] != len(self.robot.joint_names):
                    raise ValueError(
                        "Query full_qpos must match the full robot joint order."
                    )
                ids = [
                    self.robot.joint_names.index(name)
                    for name in self._resolve_sim_joint_names(control_part)
                ]
                start_qpos = snapshot.full_qpos[:, ids]
        start_qpos = torch.as_tensor(
            start_qpos, dtype=torch.float32, device=self._curobo_device
        )
        if start_qpos.dim() == 1:
            start_qpos = start_qpos.unsqueeze(0)
        return start_qpos

    # ------------------------------------------------------------------
    # Backend construction / caching
    # ------------------------------------------------------------------

    def _materialize_multi_env_scene_model(
        self, scene_model: "Any | None", batch_size: int
    ) -> list["Any"]:
        """Clone env 0's scene dictionary for each independent collision world.

        cuRobo 0.8 accepts one instantiated ``SceneCfg`` for a shared world, but
        its multi-environment list branch calls ``SceneCfg.create`` on every
        element. Keep the entries as dictionaries so both analytic and voxel
        obstacles follow that supported construction path.
        """
        if batch_size < 1:
            logger.log_error(
                f"multi-env cuRobo batch_size must be positive, got {batch_size}.",
                ValueError,
            )
        if scene_model is None:
            return [{} for _ in range(batch_size)]
        if not isinstance(scene_model, Mapping):
            raise TypeError(
                "multi-env cuRobo scene_model must be a scene dictionary, got "
                f"{type(scene_model).__name__}."
            )
        return [deepcopy(scene_model) for _ in range(batch_size)]

    def _get_backend(
        self,
        control_part: str,
        batch_size: int,
        planning_mode: MoveType = MoveType.EEF_MOVE,
    ) -> "_CuroboBackend":
        """Return a cached in-process backend for one goal-buffer shape."""
        self._validate_query_backend(control_part, batch_size)
        multi_env = bool(self.cfg.world.multi_env)
        key = (control_part, int(batch_size), multi_env, planning_mode)
        solver = (getattr(self.robot, "_solvers", None) or {}).get(control_part)
        tcp = getattr(solver, "tcp_xpos", None)
        limits_key = self._robot_yaml_cache_key(
            self.robot.cfg.fpath,
            control_part,
            None,
            self.cfg.auto_gen,
            None if tcp is None else tcp.tolist(),
        )
        cached = self._backend_cache.get(key)
        passive_locks = self._observed_passive_locks(control_part)
        if cached is not None:
            gravity = self._timeopt_gravity(cached) if self.cfg.enable_timeopt else None
            if (
                cached.motion_limits_key == limits_key
                and cached.gravity == gravity
                and self._passive_locks_match(
                    getattr(cached, "passive_locks", None), passive_locks
                )
            ):
                self._place_static_obstacles(cached)
                return cached
            if getattr(self, "_query_snapshot", None) is not None:
                detach_error = self._detach_payload(cached)
                try:
                    self._close_planner(cached.planner)
                except Exception as error:
                    if detach_error is None:
                        detach_error = error
                finally:
                    del self._backend_cache[key]
                if detach_error is not None:
                    raise detach_error
            else:
                self._close_planner(cached.planner)
                del self._backend_cache[key]

        profile = self._materialize_profile(control_part)
        sim_joint_names = self._resolve_sim_joint_names(control_part)
        world_cfg = self.cfg.world
        if world_cfg.rigid_objects:
            # A query whose sphere centre lies outside an obstacle's voxel
            # grid reads no collision, so the grid must reach past the surface
            # by the largest robot sphere plus the activation distance.
            required = self._required_voxel_padding(profile.robot_config_path)
            if int(self.cfg.held_object_spheres) > 0:
                required = max(
                    required,
                    float(self.cfg.held_object_sphere_radius)
                    + float(self.cfg.collision_activation_distance),
                )
            if required > world_cfg.voxel_padding:
                world_cfg = copy(world_cfg)
                world_cfg.voxel_padding = required
        scene_model = (
            self._auto_generate_world_scene(world_cfg)
            if world_cfg.rigid_objects
            else None
        )
        if multi_env:
            scene_model = self._materialize_multi_env_scene_model(
                scene_model, int(batch_size)
            )

        use_cuda_graph = bool(self.cfg.use_cuda_graph)
        coordinator = None
        capture_owner = _CaptureOwner()
        capture_acquired = False
        if use_cuda_graph:
            coordinator = _get_capture_coordinator()
            capture_acquired = coordinator.acquire_for_capture(
                str(self._curobo_device),
                capture_owner,
                timeout=self.cfg.capture_acquire_timeout,
                wait_log_interval=self.cfg.capture_wait_log_interval,
            )
            if not capture_acquired:
                if not self.cfg.cuda_graph_fallback:
                    raise RuntimeError(
                        "Timed out waiting for coordinated cuRobo CUDA graph "
                        f"capture on {self._curobo_device}."
                    )
                logger.log_warning(
                    "Timed out waiting for coordinated cuRobo CUDA graph capture "
                    f"on {self._curobo_device}; waiting for the active capture "
                    "to finish, then using non-graph mode."
                )
                use_cuda_graph = False
                # Non-graph initialization still launches CUDA kernels. Wait
                # for the active capture to finish so those launches cannot
                # invalidate a peer's stream capture.
                capture_acquired = coordinator.acquire_for_capture(
                    str(self._curobo_device),
                    capture_owner,
                    timeout=None,
                    wait_log_interval=self.cfg.capture_wait_log_interval,
                )
                if not capture_acquired:
                    raise RuntimeError(
                        "Unable to coordinate safe non-graph cuRobo "
                        f"initialization on {self._curobo_device}."
                    )

        backend: _CuroboBackend
        try:
            backend = self._build_backend(
                control_part=control_part,
                batch_size=int(batch_size),
                profile=profile,
                sim_joint_names=sim_joint_names,
                scene_model=scene_model,
                use_cuda_graph=use_cuda_graph,
                planning_mode=planning_mode,
                passive_locks=passive_locks,
            )
            try:
                self._warmup_backend(backend)
            except Exception as exc:
                self._close_planner(backend.planner)
                if not use_cuda_graph:
                    raise
                raise RuntimeError(
                    "cuRobo CUDA graph warmup failed after capture may have "
                    "started. The CUDA context may now be invalid, so an "
                    "in-process non-graph fallback is unsafe; restart the "
                    "simulator process. Original error: "
                    f"{exc}"
                ) from exc
        finally:
            if capture_acquired and coordinator is not None:
                try:
                    coordinator.release_for_capture(
                        str(self._curobo_device), capture_owner
                    )
                except Exception as exc:
                    logger.log_warning(
                        f"cuRobo capture coordinator release failed: {exc}"
                    )

        try:
            self._attach_payload(backend)
            self._place_static_obstacles(backend)
        except BaseException:
            try:
                self._close_planner(backend.planner)
            except Exception as error:
                logger.log_warning(f"cuRobo query cleanup failed: {error}")
            raise
        backend.motion_limits_key = limits_key
        self._backend_cache[key] = backend
        logger.log_info(
            f"cuRobo in-process backend ready for '{control_part}' "
            f"(batch={batch_size}, mode={planning_mode.name}, "
            f"cuda_graph={backend.use_cuda_graph})."
        )
        return backend

    def _build_backend(
        self,
        *,
        control_part: str,
        batch_size: int,
        profile: _CuroboProfile,
        sim_joint_names: list[str],
        scene_model: "Any | list[Any] | None",
        use_cuda_graph: bool,
        planning_mode: MoveType,
        passive_locks: Mapping[str, float] | None = None,
    ) -> "_CuroboBackend":
        """Construct and validate one cuRobo planner on the selected CUDA device."""
        algorithm = self.cfg.graph_planner_algorithm
        backend = _CuroboBackend(
            planner=None,
            control_part=control_part,
            sim_joint_names=sim_joint_names,
            tool_frame="",
            profile=profile,
            batch_size=batch_size,
            use_cuda_graph=use_cuda_graph,
            planning_mode=planning_mode,
            graph_planner_algorithm=algorithm,
        )
        if self.cfg.enable_timeopt:
            backend.gravity = self._timeopt_gravity(backend)
        robot_config = self._query_runtime_robot_config(
            profile.robot_config_path, passive_locks
        )
        if self.cfg.use_runtime_tcp and profile.tool_frame_to_tcp is not None:
            profile = self._configure_runtime_tcp(robot_config, profile)
            backend.profile = profile
        self_collision = bool(getattr(self.cfg, "self_collision", False))
        if self_collision:
            backend.passive_locks = dict(
                robot_config["robot_cfg"]["kinematics"].get("lock_joints") or {}
            )
        holds_objects = (
            int(self.cfg.held_object_spheres) > 0
            and getattr(self, "_query_snapshot", None) is None
        )
        if holds_objects:
            self._reserve_held_object_link(robot_config, control_part)
        if backend.gravity is not None:
            robot_config["robot_cfg"]["load_dynamics"] = True
        with (
            self._native_graph_mode(use_cuda_graph),
            torch.cuda.device(self._curobo_device),
        ):
            planner_cfg = self._bindings.MotionPlannerCfg.create(
                robot=robot_config,
                scene_model=scene_model,
                self_collision_check=self_collision or holds_objects,
                device_cfg=self._bindings.DeviceCfg(device=self._curobo_device),
                max_batch_size=batch_size,
                multi_env=bool(self.cfg.world.multi_env),
                optimizer_collision_activation_distance=(
                    self.cfg.collision_activation_distance
                ),
                use_cuda_graph=use_cuda_graph,
                graph_planner_algorithm=algorithm,
                enable_timeopt=self.cfg.enable_timeopt,
                interpolation_dt=float(self.cfg.interpolation_dt),
                position_tolerance=float(self.cfg.position_tolerance),
                orientation_tolerance=float(self.cfg.orientation_tolerance),
            )
            if backend.gravity is not None:
                # All rollout configurations share this native model. Bind its
                # dynamics before constructing any solver or TimeOpt buffers.
                planner_cfg.trajopt_solver_config.robot_config.dynamics.gravity = list(
                    backend.gravity
                )
            if algorithm == "rrt":
                # RRT reserves tree/search buffers per lane. Size its power-of-two
                # capacity for this cached backend's actual batch and seed count
                # rather than always allocating the upstream 128-lane default.
                lanes = batch_size * planner_cfg.trajopt_solver_config.num_seeds
                planner_cfg.rrt_graph_planner_config.planner_config.max_batched_lanes = (
                    1 << (lanes - 1).bit_length()
                )
            if not (self_collision or holds_objects):
                self._disable_curobo_self_collision_rollouts(planner_cfg)
            planner = (
                self._bindings.MotionPlanner(planner_cfg)
                if batch_size == 1
                else self._bindings.BatchMotionPlanner(planner_cfg)
            )

        try:
            self._validate_profile_joint_names(
                profile, sim_joint_names, list(planner.joint_names)
            )
            self._validate_base_link_name(profile, planner)
            tool_frame = self._resolve_tool_frame(profile, planner)
        except Exception:
            self._close_planner(planner)
            raise
        backend.planner = planner
        backend.tool_frame = tool_frame
        return backend

    @staticmethod
    def _configure_runtime_tcp(
        robot_config: dict, profile: _CuroboProfile
    ) -> _CuroboProfile:
        """Add the physical TCP as a fixed native goal frame, without extra mass."""
        if profile.tool_frame_name is None or profile.tool_frame_to_tcp is None:
            raise ValueError("Runtime TCP requires a parent tool frame and transform.")
        kinematics = robot_config["robot_cfg"]["kinematics"]
        parent = profile.tool_frame_name
        frame = f"__embodichain_tcp_{parent}"
        extra_links = kinematics.setdefault("extra_links", {})
        if frame in extra_links or frame in kinematics["tool_frames"]:
            raise ValueError(f"Reserved runtime TCP frame already exists: {frame}.")
        position, quaternion = _matrix_to_position_quaternion(
            torch.as_tensor(profile.tool_frame_to_tcp, dtype=torch.float32)[None]
        )
        extra_links[frame] = {
            "link_name": frame,
            "joint_name": f"{frame}_fixed",
            "joint_type": "FIXED",
            "parent_link_name": parent,
            "fixed_transform": torch.cat((position[0], quaternion[0])).tolist(),
            "link_mass": 0.0,
            "link_inertia": [0.0] * 6,
        }
        kinematics["tool_frames"] = [
            frame if name == parent else name for name in kinematics["tool_frames"]
        ]
        return replace(profile, tool_frame_name=frame, tool_frame_to_tcp=None)

    def _timeopt_gravity(self, backend: "_CuroboBackend") -> tuple[float, float, float]:
        """Resolve one gravity vector shared by every native planning row.

        cuRobo 0.9 accepts only one dynamics frame per solver. Reject missing
        physics state or differing per-row gravity rather than silently using
        its default Earth gravity. Rebuild cached solvers when this frame moves.
        """
        from embodichain.lab.sim import SimulationManager

        manager = SimulationManager.get_instance(self.cfg.sim_instance_id)
        world_gravity = torch.as_tensor(
            manager.sim_config.physics_cfg.gravity,
            dtype=torch.float32,
            device=self._curobo_device,
        )
        world_to_base = self._sim_base_to_curobo_matrix(backend)[None] @ pose_inv(
            self._get_sim_base_pose(backend, backend.batch_size)
        )
        gravity = world_to_base[:, :3, :3] @ world_gravity
        if not torch.isfinite(gravity).all() or not torch.allclose(
            gravity, gravity[:1].expand_as(gravity), atol=1e-5, rtol=0.0
        ):
            raise ValueError(
                "TimeOpt requires one known gravity vector in the cuRobo base "
                "frame for the entire batch; set enable_timeopt=False for "
                "differently oriented bases."
            )
        return tuple(round(value, 6) for value in gravity[0].tolist())

    @staticmethod
    def _validate_query_cfg(cfg: CuroboPlannerCfg) -> None:
        if (
            cfg.use_cuda_graph
            or not cfg.preserve_plan_samples
            or cfg.world.multi_env
            or cfg.world.dynamic_obstacle_names
        ):
            raise ValueError(
                "Query snapshots require CUDA graphs off, preserved planner samples "
                "and a single static collision world."
            )
        if cfg.world.rigid_objects:
            from embodichain.lab.sim.scene.collision_sources import (
                CollisionObjectSnapshot,
            )

            if not isinstance(cfg.world.rigid_objects, Mapping) or any(
                type(source) is not CollisionObjectSnapshot
                for source in cfg.world.rigid_objects.values()
            ):
                raise ValueError(
                    "Observed queries require explicit CollisionObjectSnapshot mappings; "
                    "live pose getters are not consumed."
                )

    def _validate_query_backend(self, control_part: str, batch_size: int) -> None:
        snapshot = getattr(self, "_query_snapshot", None)
        if snapshot is None:
            return
        if getattr(self, "_query_closed", False):
            raise RuntimeError("The observed cuRobo query lifetime is closed.")
        self._validate_query_cfg(self.cfg)
        if batch_size != snapshot.full_qpos.shape[0]:
            raise ValueError("Observed query batch must match its snapshot.")
        if batch_size > 1 and batch_size != self.robot.num_instances:
            raise ValueError("Observed batch must match robot.num_instances.")
        selected = getattr(self, "_query_control_part", None)
        if selected is not None and selected != control_part:
            raise ValueError("A query snapshot belongs to one control part.")
        if (
            snapshot.payload is not None
            and snapshot.payload.control_part != control_part
        ):
            raise ValueError("Payload control_part does not match the query.")
        self._query_control_part = control_part

    def _query_runtime_robot_config(
        self, path: str, passive_locks: Mapping[str, float] | None = None
    ) -> dict:
        config = self._load_runtime_robot_config(path)
        snapshot = getattr(self, "_query_snapshot", None)
        if snapshot is not None:
            config = _query_robot_config(config, snapshot, self.robot.joint_names)
        if getattr(self.cfg, "self_collision", False):
            kinematics = config["robot_cfg"]["kinematics"]
            kinematics["self_collision_ignore"] = self._self_collision_ignore(path)
            if snapshot is None and passive_locks is not None:
                # Lock the joints outside the control part where they are
                # observed, so other arms occupy their current place.
                kinematics["lock_joints"] = {
                    name: float(passive_locks[name])
                    for name in (kinematics.get("lock_joints") or {})
                } or None
        return config

    def _observed_passive_locks(self, control_part: str) -> dict[str, float] | None:
        """Return observed robot joint positions for self-collision locks.

        Self-collision pins the joints outside ``control_part`` where they are
        observed, so only those joints must agree across environment rows. The
        planned joints keep one start state per row.

        Args:
            control_part: Control part whose backend is built or reused.

        Returns:
            Joint positions of the first environment row keyed by name, or
            ``None`` when self-collision is off or an observed query snapshot
            owns the joint locks.

        Raises:
            ValueError: Environment rows disagree on a joint outside
                ``control_part`` by more than the lock tolerance; one cuRobo
                model cannot represent them.
        """
        if not getattr(self.cfg, "self_collision", False):
            return None
        if getattr(self, "_query_snapshot", None) is not None:
            return None
        qpos = self.robot.get_qpos().detach().cpu()
        planned = set(self._resolve_sim_joint_names(control_part))
        locked = [
            index
            for index, name in enumerate(self.robot.joint_names)
            if name not in planned
        ]
        tolerance = float(self.cfg.self_collision_lock_tolerance)
        if locked and bool(
            (qpos[:, locked] - qpos[:1, locked]).abs().max() > tolerance
        ):
            raise ValueError(
                "cuRobo self-collision requires the joints outside the planned "
                "control part to agree across environment rows within "
                "self_collision_lock_tolerance."
            )
        return dict(zip(self.robot.joint_names, qpos[0].tolist(), strict=True))

    def _passive_locks_match(
        self,
        built: Mapping[str, float] | None,
        observed: Mapping[str, float] | None,
    ) -> bool:
        """Return whether a backend's locked joints still match the observation."""
        if built is None or observed is None:
            return True
        tolerance = float(self.cfg.self_collision_lock_tolerance)
        return all(
            abs(float(observed[name]) - value) <= tolerance
            for name, value in built.items()
        )

    @staticmethod
    def _without_extra_tool_links(robot_config_path: str) -> str:
        """Return a robot YAML whose tool frames are links of the URDF itself.

        A generated YAML may add a massless TCP link through ``extra_links``.
        ``RobotBuilder`` reads links from the URDF alone, and that link carries
        no collision sphere, so the ignore list is computed with each such
        tool frame moved back to its parent link.
        """
        import yaml

        if not os.path.isfile(robot_config_path):
            return robot_config_path
        with open(robot_config_path, encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
        kinematics = data["robot_cfg"]["kinematics"]
        extra = kinematics.pop("extra_links", None)
        if not extra:
            return robot_config_path
        kinematics["tool_frames"] = [
            extra[frame]["parent_link_name"] if frame in extra else frame
            for frame in kinematics["tool_frames"]
        ]
        root, suffix = os.path.splitext(robot_config_path)
        path = f"{root}.urdf_links{suffix}"
        with open(path, "w", encoding="utf-8") as stream:
            yaml.dump(data, stream, default_flow_style=False, sort_keys=False)
        return path

    def _self_collision_ignore(self, robot_config_path: str) -> dict[str, list[str]]:
        """Return the self-collision ignore list of one generated robot YAML.

        cuRobo's ``RobotBuilder`` ignores neighbouring links and links whose
        spheres overlap at the default joint configuration. Pairs that random
        sampling never finds in collision stay checked, because a joint that is
        locked for one control part moves for another.
        """
        cache = self.__dict__.setdefault("_self_collision_ignore_cache", {})
        if robot_config_path not in cache:
            try:
                builder_mod = importlib.import_module(
                    "curobo._src.robot.builder.builder_robot"
                )
            except ModuleNotFoundError as exc:
                raise ImportError(
                    "CuroboPlannerCfg.self_collision needs cuRobo's RobotBuilder "
                    "(cuRobo V2-Fast 0.9+)."
                ) from exc
            with torch.cuda.device(self._curobo_device):
                builder = builder_mod.RobotBuilder.from_config(
                    self._without_extra_tool_links(robot_config_path),
                    device_cfg=self._bindings.DeviceCfg(device=self._curobo_device),
                )
                matrix = builder.compute_collision_matrix(prune_collisions=False)
            cache[robot_config_path] = {
                link: sorted(ignored) for link, ignored in matrix.items()
            }
            logger.log_info(
                "cuRobo self-collision ignore list computed for "
                f"{len(cache[robot_config_path])} links."
            )
        return deepcopy(cache[robot_config_path])

    def _reserve_held_object_link(self, robot_config: dict, control_part: str) -> None:
        """Reserve held-object spheres at the tool frame and their check pairs.

        The held object is checked against the planned arm's links other than
        its hand, which holds it: the links moved by the control part's joints
        and the link they start from, without the last joint's link and the
        links below it. Every other pair the robot model would check keeps its
        configured state; without :attr:`CuroboPlannerCfg.self_collision` the
        robot's own pairs all stay ignored.
        """
        import xml.etree.ElementTree as ET

        kinematics = robot_config["robot_cfg"]["kinematics"]
        if _PAYLOAD_LINK in (kinematics.get("extra_links") or {}):
            return
        links = list(kinematics["collision_link_names"])
        tree = ET.parse(kinematics["urdf_path"]).getroot()
        joints = {
            joint.get("name"): (
                joint.find("parent").get("link"),
                joint.find("child").get("link"),
            )
            for joint in tree.findall("joint")
        }
        children: dict[str, list[str]] = {}
        for parent, child in joints.values():
            children.setdefault(parent, []).append(child)
        arm = [joints[name] for name in self._resolve_sim_joint_names(control_part)]
        hand, pending = set(), [arm[-1][1]]
        while pending:
            link = pending.pop()
            hand.add(link)
            pending.extend(children.get(link, ()))
        checked = ({arm[0][0]} | {child for _, child in arm}) - hand
        checked &= set(links)
        ignore = kinematics.get("self_collision_ignore")
        if not getattr(self.cfg, "self_collision", False) or not ignore:
            ignore = {
                link: [other for other in links if other != link] for link in links
            }
        ignore = {link: list(others) for link, others in ignore.items()}
        for link in links:
            if link not in checked:
                ignore.setdefault(link, []).append(_PAYLOAD_LINK)
        ignore[_PAYLOAD_LINK] = [link for link in links if link not in checked]
        kinematics["self_collision_ignore"] = ignore
        kinematics.setdefault("self_collision_buffer", {})
        kinematics["extra_links"] = dict(kinematics.get("extra_links") or {})
        # Same placement as an observed query's payload, so attachment treats
        # both alike.
        kinematics["extra_links"][_PAYLOAD_LINK] = {
            "link_name": _PAYLOAD_LINK,
            "joint_name": f"{_PAYLOAD_LINK}_joint",
            "joint_type": "FIXED",
            "parent_link_name": kinematics["tool_frames"][0],
            "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
        }
        kinematics["extra_collision_spheres"] = dict(
            kinematics.get("extra_collision_spheres") or {}
        )
        kinematics["extra_collision_spheres"][_PAYLOAD_LINK] = int(
            self.cfg.held_object_spheres
        )
        kinematics["collision_link_names"] = [*links, _PAYLOAD_LINK]

    def _attach_payload(
        self,
        backend: _CuroboBackend,
        payload: CuroboPayload | None = None,
        start: torch.Tensor | None = None,
    ) -> None:
        """Attach a carried body's spheres to the reserved payload link.

        Without arguments the observed query snapshot's payload is attached at
        the snapshot's joint state. A runtime ``payload`` is attached at the
        plan's ``start`` joints of the backend's control part.
        """
        if payload is None:
            snapshot = getattr(self, "_query_snapshot", None)
            if snapshot is None or snapshot.payload is None:
                return
            payload = snapshot.payload
            ids = [
                self.robot.joint_names.index(name) for name in backend.sim_joint_names
            ]
            start = snapshot.full_qpos[:, ids]
        from curobo._src.collision.attachment_manager import AttachmentManager

        object_pose = payload.object_pose.to(
            device=self._curobo_device, dtype=torch.float32
        )
        base_pose = self._sim_world_to_curobo_base_pose(object_pose, backend)
        position, quaternion = _matrix_to_position_quaternion(base_pose)
        native_pose = self._bindings.Pose(position=position, quaternion=quaternion)
        state = self._to_curobo_joint_state(start, backend)
        spheres = payload.spheres.to(
            device=self._curobo_device, dtype=torch.float32
        ).clone()
        managers: list[Any] = []
        self._payload_managers[id(backend)] = managers
        try:
            models = _attachment_models(backend.planner)
            for model in models:
                managers.append(
                    AttachmentManager(
                        model,
                        device_cfg=self._bindings.DeviceCfg(device=self._curobo_device),
                    )
                )
            for model, manager in zip(models, managers, strict=True):
                local_spheres = spheres
                pose_offset = native_pose
                if len(spheres) == 1:
                    # cuRobo 0.8 squeezes a singleton point into shape (3,).
                    # Supply link-local spheres to its no-transform update path;
                    # keep the radius and the reserved link's capacity unchanged.
                    model_state = self._bindings.JointState.from_position(
                        state.position, joint_names=model.joint_names
                    )
                    fk = model.compute_kinematics(model_state)
                    if fk.tool_poses is None:
                        raise ValueError("Payload attachment requires tool poses.")
                    tool_pose = fk.tool_poses.get_link_pose(model.tool_frames[0])
                    offset = tool_pose.inverse().multiply(native_pose)
                    centers = offset.transform_points(spheres[:, :3].contiguous())
                    local_spheres = torch.cat(
                        (centers.reshape(1, 3), spheres[:, 3:]), dim=-1
                    )
                    pose_offset = None
                manager.update(
                    local_spheres,
                    state,
                    link_name=_PAYLOAD_LINK,
                    world_objects_pose_offset=pose_offset,
                )
        except BaseException:
            error = self._detach_payload(backend)
            if error is not None:
                logger.log_warning(f"cuRobo attachment cleanup failed: {error}")
            raise

    def _detach_payload_id(self, identity: int) -> Exception | None:
        first_error: Exception | None = None
        managers = getattr(self, "_payload_managers", {}).pop(identity, ())
        for manager in managers:
            try:
                manager.detach(link_name=_PAYLOAD_LINK)
            except Exception as error:
                if first_error is None:
                    first_error = error
        return first_error

    def _detach_payload(self, backend: _CuroboBackend) -> Exception | None:
        return self._detach_payload_id(id(backend))

    @staticmethod
    def _load_runtime_robot_config(robot_config_path: str) -> dict:
        """Load robot YAML with runtime-only self-collision placeholders.

        Self-collision metadata is intentionally absent from EmbodiChain's
        generated cache. cuRobo nevertheless builds internal sphere-pair
        bookkeeping while loading robot spheres, even when
        ``self_collision_check=False``, and assumes these two values are
        mappings. Supplying empty runtime-only mappings avoids its ``None``
        dereference without restoring self-collision checking or persisting
        self-collision configuration.
        """
        with open(robot_config_path, encoding="utf-8") as robot_config_file:
            robot_config = yaml.safe_load(robot_config_file)
        kinematics = robot_config["robot_cfg"]["kinematics"]
        kinematics["self_collision_buffer"] = {}
        kinematics["self_collision_ignore"] = {}
        return robot_config

    @staticmethod
    def _disable_curobo_self_collision_rollouts(planner_cfg: "Any") -> None:
        """Disable self-collision in optimizer, metrics and graph rollouts.

        The native factory's ``self_collision_check=False`` flag does not reach
        the RRT resource factory. Apply the same public cost-manager switch to
        every solver and graph rollout before the planner materializes them.
        """
        rollouts: list[Any] = []
        for solver_attr in ("ik_solver_config", "trajopt_solver_config"):
            solver_cfg = getattr(planner_cfg, solver_attr, None)
            core_cfg = getattr(solver_cfg, "core_cfg", None)
            metrics_rollout = getattr(core_cfg, "metrics_rollout_config", None)
            if metrics_rollout is not None:
                rollouts.append(metrics_rollout)
            rollouts.extend(getattr(core_cfg, "optimizer_rollout_configs", None) or [])

        for graph_attr in ("prm_graph_planner_config", "rrt_graph_planner_config"):
            graph_cfg = getattr(planner_cfg, graph_attr, None)
            resources = getattr(graph_cfg, "resources_config", None)
            graph_rollout = getattr(resources, "rollout_config", None)
            if graph_rollout is not None:
                rollouts.append(graph_rollout)

        visited: set[int] = set()
        for rollout in rollouts:
            if id(rollout) in visited:
                continue
            visited.add(id(rollout))
            for cost_cfg in rollout.get_cost_manager_configs():
                cost_cfg.disable_self_collision()

    def _warmup_backend(self, backend: "_CuroboBackend") -> None:
        """Warm one goal type without forcing cuRobo to reset captured graphs.

        cuRobo uses structurally different trajectory-optimizer goal buffers for
        pose and c-space solves. Its CUDA backend cannot reset captured graphs,
        so each cached backend is warmed only for its declared planning mode.
        """
        iterations = int(self.cfg.warmup_iterations)
        if not backend.use_cuda_graph and iterations == 0:
            return
        if backend.use_cuda_graph:
            iterations = max(iterations, 1)
        self._synchronize_device()
        capture_mode = (
            _torch_cuda_graph_capture_mode(self.cfg.cuda_graph_capture_error_mode)
            if backend.use_cuda_graph
            else nullcontext()
        )
        with (
            self._native_graph_mode(backend.use_cuda_graph),
            capture_mode,
            torch.cuda.device(self._curobo_device),
        ):
            planner = backend.planner
            default_position = planner.default_joint_state.position
            if default_position.dim() == 1:
                default_position = default_position.unsqueeze(0)
            if default_position.shape[0] == 1 and backend.batch_size > 1:
                default_position = default_position.expand(
                    backend.batch_size, -1
                ).clone()
            current_state = self._bindings.JointState.from_position(
                default_position,
                joint_names=list(planner.joint_names),
            )
            original_exit_early = planner.ik_solver.config.exit_early
            planner.ik_solver.config.exit_early = False
            try:
                for _ in range(iterations):
                    goal_state = current_state.clone()
                    goal_state.position[..., 0] += 0.2
                    if backend.planning_mode == MoveType.EEF_MOVE:
                        goal = planner.compute_kinematics(
                            goal_state
                        ).tool_poses.as_goal()
                        planner.plan_pose(
                            goal,
                            current_state,
                            max_attempts=1,
                            enable_graph_attempt=1,
                        )
                    elif backend.planning_mode == MoveType.JOINT_MOVE:
                        planner.plan_cspace(
                            goal_state,
                            current_state,
                            max_attempts=1,
                            enable_graph_attempt=1,
                        )
                    else:  # pragma: no cover - validated before backend creation
                        raise ValueError(
                            f"Unsupported cuRobo warmup mode {backend.planning_mode}."
                        )
                    planner.reset_seed()

                graph_planner = getattr(planner, "graph_planner", None)
                if backend.use_cuda_graph and graph_planner is not None:
                    warmup_kwargs = {"num_warmup_iterations": iterations}
                    if backend.graph_planner_algorithm == "rrt":
                        warmup_kwargs["max_batch_size"] = (
                            backend.batch_size * planner.trajopt_solver.config.num_seeds
                        )
                    graph_planner.warmup(**warmup_kwargs)
                seed_fitter = getattr(planner, "graph_seed_fitter", None)
                if backend.use_cuda_graph and seed_fitter is not None:
                    seed_fitter.warmup()
                if backend.use_cuda_graph and graph_planner is not None:
                    # Native graph-seed merging has a separate lazy executor.
                    # Exercise the full fallback while capture is coordinated.
                    if backend.planning_mode == MoveType.EEF_MOVE:
                        planner.plan_pose(
                            goal, current_state, max_attempts=1, enable_graph_attempt=0
                        )
                    else:
                        planner.plan_cspace(
                            goal_state,
                            current_state,
                            max_attempts=1,
                            enable_graph_attempt=0,
                        )
                    planner.reset_seed()
            finally:
                planner.ik_solver.config.exit_early = original_exit_early
        self._synchronize_device()

    def _synchronize_device(self) -> None:
        """Synchronize only the CUDA device used by this planner."""
        torch.cuda.synchronize(self._curobo_device)

    @contextmanager
    def _native_graph_mode(self, enabled: bool) -> Iterator[None]:
        """Scope cuRobo 0.9's effective graph switch, including lazy helpers.

        Some native executors ignore solver flags. The public runtime facade
        copies flag values, so update the module actually read by executors.
        Serialize with all adapter graph construction and restore on failure.
        """
        with _TORCH_CUDA_GRAPH_PATCH_LOCK:
            runtime = self._bindings.Runtime
            previous = runtime.cuda_graphs
            runtime.cuda_graphs = previous and enabled
            try:
                yield
            finally:
                runtime.cuda_graphs = previous

    @contextmanager
    def _planning_capture_scope(self, backend: "_CuroboBackend") -> Iterator[None]:
        """Coordinate native graph replay and any data-dependent lazy captures."""
        if not backend.use_cuda_graph:
            with self._native_graph_mode(False):
                yield
            return
        coordinator = _get_capture_coordinator()
        owner = _CaptureOwner()
        if not coordinator.acquire_for_capture(
            str(self._curobo_device),
            owner,
            timeout=self.cfg.capture_acquire_timeout,
            wait_log_interval=self.cfg.capture_wait_log_interval,
        ):
            raise RuntimeError(
                "Timed out waiting for coordinated cuRobo graph planning."
            )
        try:
            self._synchronize_device()
            with (
                self._native_graph_mode(True),
                _torch_cuda_graph_capture_mode(self.cfg.cuda_graph_capture_error_mode),
            ):
                yield
        finally:
            try:
                self._synchronize_device()
            finally:
                coordinator.release_for_capture(str(self._curobo_device), owner)

    @staticmethod
    def _close_planner(planner: "Any") -> None:
        """Best-effort release of a cuRobo planner's graph resources."""
        close_fn = getattr(planner, "close", None) or getattr(planner, "destroy", None)
        if close_fn is not None:
            try:
                close_fn()
            except Exception:
                pass

    def _validate_profile_joint_names(
        self,
        profile: _CuroboProfile,
        sim_joint_names: list[str],
        curobo_joint_names: list[str],
    ) -> None:
        """Validate the auto-derived joint mapping before a CUDA planning call."""
        sim_to_curobo = profile.sim_to_curobo_joint_names
        if set(sim_to_curobo) != set(sim_joint_names):
            logger.log_error(
                "sim_to_curobo_joint_names keys must exactly match the robot "
                f"control-part joints {sim_joint_names}; got {list(sim_to_curobo)}.",
                ValueError,
            )
        mapped_names = [sim_to_curobo[name] for name in sim_joint_names]
        if len(mapped_names) != len(set(mapped_names)):
            logger.log_error(
                "sim_to_curobo_joint_names maps multiple simulator joints to "
                f"the same cuRobo joint: {mapped_names}.",
                ValueError,
            )
        missing = [name for name in mapped_names if name not in curobo_joint_names]
        if missing:
            logger.log_error(
                "cuRobo profile is missing mapped active joints "
                f"{missing}; planner joints are {curobo_joint_names}.",
                ValueError,
            )
        mapped_set = set(mapped_names)
        unmapped = [name for name in curobo_joint_names if name not in mapped_set]
        if unmapped:
            logger.log_error(
                "cuRobo planner exposes joints outside the requested control "
                f"part: {unmapped}. Lock non-controlled joints in the V2 robot "
                "profile or select a control part that includes them.",
                ValueError,
            )

    def _resolve_tool_frame(self, profile: _CuroboProfile, planner: "Any") -> str:
        """Resolve and validate the V2 tool frame used for pose goals."""
        tool_frames = list(getattr(planner, "tool_frames", []))
        tool_frame = profile.tool_frame_name
        if tool_frame is None:
            if len(tool_frames) != 1:
                logger.log_error(
                    "tool_frame_name is required when the cuRobo profile exposes "
                    f"multiple tool frames: {tool_frames}.",
                    ValueError,
                )
            return tool_frames[0]
        if tool_frames and tool_frame not in tool_frames:
            logger.log_error(
                f"tool_frame_name '{tool_frame}' is not available in the cuRobo "
                f"profile tool frames {tool_frames}.",
                ValueError,
            )
        return tool_frame

    @staticmethod
    def _validate_base_link_name(profile: _CuroboProfile, planner: "Any") -> None:
        """Ensure the auto-derived base link matches the loaded V2 model."""
        expected = profile.base_link_name
        if expected is None:
            return
        actual = getattr(getattr(planner, "kinematics", None), "base_link", None)
        if actual is None:
            logger.log_error(
                "cuRobo planner did not expose kinematics.base_link, so "
                f"base_link_name={expected!r} cannot be validated.",
                ValueError,
            )
        if actual != expected:
            logger.log_error(
                f"Auto-derived base_link_name={expected!r} does not match the "
                f"loaded cuRobo V2 base link {actual!r}.",
                ValueError,
            )

    def _materialize_profile(self, control_part: str) -> _CuroboProfile:
        """Auto-derive the cuRobo profile for ``control_part`` from the robot.

        Reads the tool frame, TCP offset, and base link from the control part's
        IK solver, builds the identity simulator->cuRobo joint mapping (the
        auto-generated robot YAML reuses the URDF joint names), and generates
        the cuRobo robot YAML from the URDF. The solver's TCP calibration is
        embedded as a fixed native tool frame, including its positional lever
        arm. Nothing robot-specific is hardcoded.
        """
        robot = self.robot
        assert (
            robot is not None
        ), "cuRobo planner has no robot; cannot materialize the profile."
        solver = None
        solvers = getattr(robot, "_solvers", None) or {}
        if solvers and control_part in solvers:
            solver = solvers[control_part]

        # Tool frame: prefer the solver's end link (the TCP), else the control
        # part's last link. Auto-generation needs a concrete tool frame.
        tool_frame = (
            getattr(solver, "end_link_name", None) if solver is not None else None
        )
        if tool_frame is None:
            part_links = robot.get_control_part_link_names(control_part) or []
            if not part_links:
                logger.log_error(
                    f"Control part {control_part!r} has no solver end_link_name and "
                    "no links; cannot derive a cuRobo tool frame.",
                    ValueError,
                )
            tool_frame = part_links[-1]

        # Read the solver calibration for the generated fixed TCP tool frame.
        tool_frame_to_tcp = None
        if solver is not None:
            tcp_xpos = getattr(solver, "tcp_xpos", None)
            if tcp_xpos is not None:
                tool_frame_to_tcp = tcp_xpos.tolist()

        # cuRobo's base is the auto-generated YAML's ``base_link`` (the URDF root
        # link), NOT the solver's control-part root.  For robots whose control
        # part spans the whole arm (franka, ur) the two coincide, but for a
        # control part that is a sub-chain of a larger robot - e.g. w1
        # ``right_arm`` whose root ``right_arm_base`` hangs off a locked torso -
        # they differ.  Cartesian goals and dynamic obstacle poses are converted
        # into this base frame (see :meth:`_sim_world_to_curobo_base_pose`), so it
        # must match the frame cuRobo actually plans in; otherwise cuRobo receives
        # a goal expressed in the control-part base and interprets it in the URDF
        # root, planning to a wrong pose.
        solver_base_link = (
            getattr(solver, "root_link_name", None) if solver is not None else None
        )

        sim_joints = self._resolve_sim_joint_names(control_part)
        sim_to_curobo = {j: j for j in sim_joints}

        robot_config_path = self._auto_generate_robot_yaml(
            control_part, tool_frame, tool_frame_to_tcp
        )
        base_link = self._read_curobo_base_link(robot_config_path) or solver_base_link
        sim_base_link = base_link

        return _CuroboProfile(
            robot_config_path=robot_config_path,
            sim_to_curobo_joint_names=sim_to_curobo,
            tool_frame_name=_TCP_LINK if tool_frame_to_tcp is not None else tool_frame,
            base_link_name=base_link,
            sim_base_link_name=sim_base_link,
            sim_base_to_curobo_base=self.cfg.sim_base_to_curobo_base,
        )

    @staticmethod
    def _read_curobo_base_link(robot_yaml_path: str) -> str | None:
        """Return cuRobo's ``base_link`` from an auto-generated robot YAML.

        The YAML's ``robot_cfg.kinematics.base_link`` is the URDF root link cuRobo
        roots its kinematics at - the frame Cartesian goals must be expressed in.
        Reading it back (rather than assuming it equals the solver's control-part
        root) keeps the parent's frame conversion in sync with cuRobo's actual
        model for robots whose control part is a sub-chain of a larger URDF.

        Args:
            robot_yaml_path: Path to the cached cuRobo robot YAML.

        Returns:
            The base link name, or ``None`` if the YAML cannot be read.
        """
        try:
            import yaml

            with open(robot_yaml_path, "r") as fh:
                data = yaml.safe_load(fh)
            return data["robot_cfg"]["kinematics"]["base_link"]
        except Exception:  # noqa: BLE001 - fall back to the solver root upstream
            return None

    def _auto_generate_robot_yaml(
        self,
        control_part: str,
        tool_frame: str | None,
        tool_frame_to_tcp: list[list[float]] | None = None,
    ) -> str:
        """Return a cached cuRobo robot YAML path, generating it from the URDF if needed."""
        from .curobo_yaml import generate_curobo_robot_yaml

        robot = self.robot
        assert (
            robot is not None
        ), "cuRobo planner has no robot; cannot auto-generate its YAML."
        auto = self.cfg.auto_gen
        # cuRobo's robot YAML is generated from the *assembled* URDF
        # (robot.cfg.fpath), which includes every mounted component (arm +
        # gripper). A solver's ``urdf_path`` may be a sub-chain URDF (e.g. the
        # UR arm's bare UR10 URDF hardcoded in URSolverCfg) that omits the
        # gripper; keying the cache on it would reuse a stale, gripper-less YAML
        # even after the gripper is attached, and would not invalidate when the
        # gripper changes. Use robot.cfg.fpath for both the cache key and
        # generation so they stay consistent and the gripper links are included.
        urdf_path = robot.cfg.fpath
        cache_dir = auto.cache_dir or os.path.join(
            os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
            "embodichain_curobo",
        )
        cache_key = self._robot_yaml_cache_key(
            urdf_path, control_part, tool_frame, auto, tool_frame_to_tcp
        )
        cache_path = os.path.join(cache_dir, f"{cache_key}.yml")
        motion_urdf_path = os.path.splitext(cache_path)[0] + ".motion.urdf"
        if (
            not auto.force
            and os.path.exists(cache_path)
            and os.path.exists(motion_urdf_path)
        ):
            logger.log_info(f"cuRobo robot YAML cache hit: {cache_path}")
            return cache_path
        logger.log_info(
            f"Auto-generating cuRobo robot YAML from URDF ({urdf_path}) -> {cache_path}"
        )
        return generate_curobo_robot_yaml(
            robot,
            control_part,
            cache_path,
            tool_frame=tool_frame,
            tool_frame_to_tcp=tool_frame_to_tcp,
            urdf_path=urdf_path,
            num_spheres=auto.num_spheres,
            sphere_density=auto.sphere_density,
            surface_radius=auto.surface_radius,
            iterations=auto.iterations,
            collision_sphere_buffer=auto.collision_sphere_buffer,
            max_velocity=self.cfg.max_velocity,
            max_acceleration=self.cfg.max_acceleration,
            device=str(self._curobo_device),
        )

    def _robot_yaml_cache_key(
        self,
        urdf_path: str,
        control_part: str,
        tool_frame: str | None,
        auto: CuroboAutoGenCfg,
        tool_frame_to_tcp: list[list[float]] | None = None,
    ) -> str:
        """Hash URDF, limits, fit settings and fixed TCP calibration for the cache."""
        hasher = hashlib.md5()
        hasher.update(b"tcp-tool-frame-v3")
        hasher.update(urdf_path.encode("utf-8"))
        try:
            with open(urdf_path, "rb") as urdf_file:
                hasher.update(urdf_file.read())
        except OSError:
            pass
        hasher.update(control_part.encode("utf-8"))
        hasher.update((tool_frame or "").encode("utf-8"))
        hasher.update(repr(tool_frame_to_tcp).encode("utf-8"))
        hasher.update(str(auto.num_spheres).encode("utf-8"))
        hasher.update(str(auto.sphere_density).encode("utf-8"))
        hasher.update(str(auto.surface_radius).encode("utf-8"))
        hasher.update(str(auto.iterations).encode("utf-8"))
        hasher.update(str(auto.collision_sphere_buffer).encode("utf-8"))
        hasher.update(
            repr(
                _curobo_joint_limits(
                    self.robot,
                    max_velocity=self.cfg.max_velocity,
                    max_acceleration=self.cfg.max_acceleration,
                )
            ).encode("utf-8")
        )
        return hasher.hexdigest()

    def _required_voxel_padding(self, robot_config_path: str) -> float:
        """Return the voxel padding the robot's collision spheres need.

        This is the largest fitted sphere radius, with the configured sphere
        buffer, plus the collision activation distance. An unreadable robot
        YAML requires nothing beyond the configured padding.
        """
        import yaml

        if not os.path.isfile(robot_config_path):
            return 0.0
        with open(robot_config_path, encoding="utf-8") as stream:
            kinematics = yaml.safe_load(stream)["robot_cfg"]["kinematics"]
        spheres = kinematics.get("collision_spheres") or {}
        if not isinstance(spheres, dict):
            return 0.0
        radii = [
            float(sphere["radius"])
            for link in spheres.values()
            for sphere in link
            if float(sphere["radius"]) > 0.0
        ]
        if not radii:
            return 0.0
        return (
            max(radii)
            + float(kinematics.get("collision_sphere_buffer") or 0.0)
            + float(self.cfg.collision_activation_distance)
        )

    def _auto_generate_world_scene(self, world_cfg: CuroboWorldCfg) -> "Any":
        """Load or generate a tensor-backed mixed cuRobo collision scene."""
        from .curobo_yaml import generate_curobo_world_scene

        rigid_objects = world_cfg.rigid_objects
        if not rigid_objects:
            logger.log_error(
                "_auto_generate_world_scene requires non-empty rigid_objects.",
                ValueError,
            )
        assert rigid_objects is not None  # log_error raises above; narrows type
        auto = self.cfg.auto_gen
        cache_dir = auto.cache_dir or os.path.join(
            os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
            "embodichain_curobo",
        )
        cache_key = self._world_scene_cache_key(world_cfg)
        cache_path = os.path.join(cache_dir, f"world_{cache_key}.pt")
        if not auto.force and os.path.exists(cache_path):
            logger.log_info(f"cuRobo collision world cache hit: {cache_path}")
            scene_data = torch.load(cache_path, map_location="cpu", weights_only=True)
        else:
            logger.log_info(
                f"Generating physical-shape collision data from "
                f"{len(rigid_objects)} RigidObject(s) -> {cache_path}"
            )
            scene_data = generate_curobo_world_scene(
                rigid_objects,
                representation=world_cfg.representation,
                overrides=world_cfg.overrides,
                dynamic_obstacle_names=world_cfg.dynamic_obstacle_names,
                voxel_size=world_cfg.voxel_size,
                voxel_padding=world_cfg.voxel_padding,
                mesh_triangle_threshold=world_cfg.mesh_triangle_threshold,
                max_voxel_count=world_cfg.max_voxel_count,
                plane_dims=world_cfg.plane_dims,
            )
            os.makedirs(cache_dir, exist_ok=True)
            torch.save(scene_data, cache_path)

        runtime_data = deepcopy(scene_data)
        for voxel in runtime_data.get("voxel", {}).values():
            voxel["feature_tensor"] = voxel["feature_tensor"].to(
                device=self._curobo_device, dtype=torch.float16
            )
        # MotionPlannerCfg.create() accepts this dictionary directly. Keeping
        # the raw representation is required for multi_env, where cuRobo 0.8
        # applies SceneCfg.create() separately to every list element.
        return runtime_data

    def _world_scene_cache_key(self, world_cfg: CuroboWorldCfg) -> str:
        """Hash physical collision geometry, initial poses, and policy settings."""
        hasher = hashlib.md5()
        # V2 makes mesh-backed collision shapes convex-hull ESDF voxels and
        # intentionally invalidates caches that may contain direct Mesh entries.
        hasher.update(b"physical-shapes-v2")
        hasher.update(world_cfg.representation.encode("utf-8"))
        hasher.update(repr(sorted(world_cfg.overrides.items())).encode("utf-8"))
        hasher.update(repr(sorted(world_cfg.dynamic_obstacle_names)).encode("utf-8"))
        hasher.update(str(world_cfg.voxel_size).encode("utf-8"))
        hasher.update(str(world_cfg.voxel_padding).encode("utf-8"))
        hasher.update(str(world_cfg.mesh_triangle_threshold).encode("utf-8"))
        hasher.update(str(world_cfg.max_voxel_count).encode("utf-8"))
        hasher.update(repr(world_cfg.plane_dims).encode("utf-8"))
        for name, obj in _named_rigid_objects(world_cfg.rigid_objects):
            hasher.update(name.encode("utf-8"))
            shapes = obj.get_collision_shapes(env_id=0)
            self._validate_variant_collision_geometry(obj, shapes)
            for shape in shapes:
                hasher.update(shape.name.encode("utf-8"))
                hasher.update(str(shape.shape_type.value).encode("utf-8"))
                for value in (
                    shape.local_pose,
                    shape.half_extents,
                    shape.vertices,
                    shape.triangles,
                ):
                    if value is not None:
                        hasher.update(value.detach().cpu().numpy().tobytes())
                hasher.update(repr(shape.radius).encode("utf-8"))
                hasher.update(repr(shape.half_height).encode("utf-8"))
            pose = obj.get_local_pose(to_matrix=True)[0]
            hasher.update(pose.detach().to("cpu").to(torch.float32).numpy().tobytes())
        return hasher.hexdigest()

    @staticmethod
    def _validate_variant_collision_geometry(obj: object, reference: list) -> None:
        """Reject per-row physical geometry that a cloned cuRobo world would lose."""
        variants = getattr(getattr(obj, "cfg", None), "env_variants", None)
        if not variants:
            return
        count = int(obj.num_instances)
        indices = set(variants)
        if len(indices) < count:
            indices.add(next(index for index in range(count) if index not in indices))

        def same_tensor(left: torch.Tensor | None, right: torch.Tensor | None) -> bool:
            if left is None or right is None:
                return left is None and right is None
            return torch.equal(left, right)

        for env_id in sorted(indices - {0}):
            current = obj.get_collision_shapes(env_id=env_id, allow_heterogeneous=True)
            if len(current) != len(reference) or any(
                a.name != b.name
                or a.shape_type != b.shape_type
                or a.radius != b.radius
                or a.half_height != b.half_height
                or any(
                    not same_tensor(getattr(a, field), getattr(b, field))
                    for field in ("local_pose", "half_extents", "vertices", "triangles")
                )
                for a, b in zip(reference, current)
            ):
                raise ValueError(
                    f"RigidObject {obj.uid!r} has different collision geometry "
                    f"in environment rows 0 and {env_id}; cuRobo cannot clone "
                    "one collision world for these variants."
                )

    def visualize_robot_collision_models(
        self,
        control_part: str,
        env_id: int = 0,
    ) -> None:
        """Visualize cached robot spheres and world collision models.

        This materializes the same content-addressed caches used by the planner. The
        robot spheres are transformed by each link's live
        :meth:`~embodichain.lab.sim.objects.Articulation.get_link_pose`; obstacle
        samples retain the mixed physical-shape scene consumed by cuRobo.

        Args:
            control_part: Robot control part whose cuRobo profile/cache is used.
            env_id: Simulator environment instance to visualize.

        """
        from .curobo_yaml import visualize_curobo_collision_models

        profile = self._materialize_profile(control_part)
        world_cfg = self.cfg.world
        rigid_objects = world_cfg.rigid_objects
        world_scene = None
        if rigid_objects:
            world_scene = self._auto_generate_world_scene(world_cfg)
        from embodichain.lab.sim import SimulationManager

        manager = SimulationManager.get_instance(self.cfg.sim_instance_id)
        visualize_curobo_collision_models(
            self.robot,
            profile.robot_config_path,
            rigid_objects,
            world_scene,
            env_id,
            wait_for_input=manager.wait_for_input,
        )

    def _resolve_sim_joint_names(self, control_part: str) -> list[str]:
        """Return simulator control-part joints in the robot's canonical order."""
        control_parts = getattr(self.robot, "control_parts", None)
        if not control_parts or control_part not in control_parts:
            logger.log_error(
                f"Robot '{self.cfg.robot_uid}' has no control part '{control_part}'. "
                "cuRobo requires an explicit ordered control-part joint list.",
                ValueError,
            )
        return list(control_parts[control_part])

    # ------------------------------------------------------------------
    # Segment planning
    # ------------------------------------------------------------------

    def _validate_path_constraints(
        self, target_states: list[PlanState], options: CuroboPlanOptions
    ) -> None:
        """Reject unsupported constraints before constructing native backends."""
        constraints = options.path_constraints
        if constraints is None:
            return
        if len(constraints) != len(target_states):
            raise ValueError("path_constraints must match the target count.")
        if options.waypoint_modalities is not None and len(
            options.waypoint_modalities
        ) != len(target_states):
            raise ValueError("waypoint_modalities must match the target count.")
        for index, (target, constraint) in enumerate(zip(target_states, constraints)):
            if constraint is None:
                continue
            if not isinstance(constraint, CuroboPoseConstraintCfg):
                raise TypeError(
                    "path_constraints entries must be pose configs or None."
                )
            constraint.__post_init__()
            if target.move_type != MoveType.EEF_MOVE or (
                options.waypoint_modalities is not None
                and options.waypoint_modalities[index] != "pose"
            ):
                raise ValueError(
                    "Pose path constraints require full-pose EEF_MOVE targets."
                )
            if not self.cfg.preserve_plan_samples:
                raise ValueError(
                    "Pose path constraints require preserve_plan_samples=True."
                )

    @contextmanager
    def _pose_constraint_scope(
        self, backend: "_CuroboBackend", constraint: CuroboPoseConstraintCfg | None
    ) -> Iterator[None]:
        """Apply a segment-local native cost and restore it even on failure."""
        if constraint is None:
            yield
            return
        compiled = self._compile_pose_criteria(backend, constraint)
        try:
            backend.planner.update_tool_pose_criteria(
                {backend.tool_frame: compiled.criteria}
            )
            yield
        finally:
            backend.planner.update_tool_pose_criteria(
                {backend.tool_frame: compiled.baseline}
            )

    def _compile_pose_criteria(
        self, backend: "_CuroboBackend", constraint: CuroboPoseConstraintCfg
    ) -> "_CuroboPoseCriteria":
        """Compile one bounded cache entry shared by native solving and TCP checks."""
        key = (
            constraint.path_position_projector,
            constraint.path_rotation_projector,
            constraint.frame,
            constraint.position_scale,
            constraint.rotation_scale,
            constraint.position_tolerance,
            constraint.orientation_tolerance,
        )
        cached = getattr(backend, "pose_criteria_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        device_cfg = self._bindings.DeviceCfg(device=str(self._curobo_device))
        position = torch.tensor(
            constraint.path_position_projector,
            device=self._curobo_device,
            dtype=torch.float32,
        )
        rotation = position.new_tensor(constraint.path_rotation_projector)
        native_position, native_rotation = position, rotation
        tool_to_tcp = backend.profile.tool_frame_to_tcp
        if constraint.frame == "goal" and tool_to_tcp is not None:
            basis = position.new_tensor(tool_to_tcp)[:3, :3]
            native_position = basis @ position @ basis.T
            native_rotation = basis @ rotation @ basis.T
        # Native feasibility compares scaled residuals, including the chordal
        # quaternion rotation distance. Preserve the public meter/radian bounds.
        criteria = self._bindings.ToolPoseCriteria(
            path_position_projector=native_position,
            path_rotation_projector=native_rotation,
            path_position_axis_scale=[constraint.position_scale] * 3,
            path_rotation_axis_scale=[constraint.rotation_scale] * 3,
            path_tolerance=[
                constraint.position_tolerance * constraint.position_scale,
                2.0
                * math.sin(constraint.orientation_tolerance / 2.0)
                * constraint.rotation_scale,
            ],
            enforce_path_tolerance=True,
            project_distance_to_goal=constraint.frame == "goal",
            device_cfg=device_cfg,
        )
        baseline = self._bindings.ToolPoseCriteria(
            terminal_pose_axes_weight_factor=[1.0] * 6,
            non_terminal_pose_axes_weight_factor=[0.0] * 6,
            device_cfg=device_cfg,
        )
        compiled = _CuroboPoseCriteria(criteria, baseline, position, rotation)
        # Only the most recent specification is retained. No goal or observed
        # robot state is cached; native updates copy into fixed-address buffers.
        backend.pose_criteria_cache = (key, compiled)
        return compiled

    def _pose_path_validity(
        self,
        positions: torch.Tensor,
        target_xpos: torch.Tensor,
        backend: "_CuroboBackend",
        constraint: CuroboPoseConstraintCfg,
        sim_base_pose_inv: torch.Tensor | None,
    ) -> torch.Tensor:
        """Check actual TCP geometry in bounded device-resident FK batches."""
        batch, horizon, dof = positions.shape
        target_xpos = target_xpos.to(device=self._curobo_device, dtype=torch.float32)
        goal = self._sim_world_to_curobo_base_pose(
            target_xpos, backend, sim_base_pose_inv
        )
        compiled = self._compile_pose_criteria(backend, constraint)
        tool_to_tcp = backend.profile.tool_frame_to_tcp
        offset = None if tool_to_tcp is None else goal.new_tensor(tool_to_tcp)
        check_position = any(
            x != 0 for row in constraint.path_position_projector for x in row
        )
        check_rotation = any(
            x != 0 for row in constraint.path_rotation_projector for x in row
        )
        rotation_bound = math.sin(constraint.orientation_tolerance / 2.0)
        validity = []
        # Bound native FK storage independently of the trajectory batch/horizon.
        chunk_size = 1024
        for start in range(0, batch * horizon, chunk_size):
            joints = positions.reshape(-1, dof)[start : start + chunk_size]
            state = self._to_curobo_joint_state(joints, backend)
            tools = backend.planner.compute_kinematics(state).tool_poses
            tcp = tools.get_link_pose(backend.tool_frame).get_matrix()
            if offset is not None:
                tcp = tcp @ offset
            rows = (
                torch.arange(start, start + joints.shape[0], device=goal.device)
                // horizon
            )
            valid = torch.isfinite(tcp).all(dim=(-2, -1))
            goal_rotation = goal[rows, :3, :3]
            if check_position:
                delta = tcp[:, :3, 3] - goal[rows, :3, 3]
                if constraint.frame == "goal":
                    delta = (
                        goal_rotation.transpose(-1, -2) @ delta[..., None]
                    ).squeeze(-1)
                projected = delta @ compiled.position_projector.T
                valid &= (
                    torch.linalg.vector_norm(projected, dim=-1)
                    <= constraint.position_tolerance
                )
            if check_rotation:
                relative = (
                    goal_rotation.transpose(-1, -2) @ tcp[:, :3, :3]
                    if constraint.frame == "goal"
                    else tcp[:, :3, :3] @ goal_rotation.transpose(-1, -2)
                )
                quaternion = quat_from_matrix(relative)
                quaternion = quaternion / torch.linalg.vector_norm(
                    quaternion, dim=-1, keepdim=True
                ).clamp_min(1e-12)
                projected = quaternion[:, :3] @ compiled.rotation_projector.T
                # Equivalent to 2*asin(norm(P @ vec(q))) <= angular tolerance.
                # Comparing sine avoids a per-sample inverse trig operation.
                valid &= (
                    torch.linalg.vector_norm(projected, dim=-1).clamp_max(1.0)
                    <= rotation_bound
                )
            validity.append(valid)
        return torch.cat(validity).reshape(batch, horizon).all(dim=-1)

    def _plan_segments(
        self,
        target_states: list[PlanState],
        start: torch.Tensor,
        backends: dict[MoveType, "_CuroboBackend"],
        options: CuroboPlanOptions,
        sim_base_pose_inv: torch.Tensor | None = None,
        *,
        carrying: list[_CuroboBackend] | None = None,
    ) -> PlanResult:
        """Plan each waypoint segment sequentially and assemble a PlanResult.

        Each segment's goal is converted to the cuRobo base frame and solved by
        the cached in-process V2 planner. Segment extraction, planning-time
        budget checks, junction de-duplication, and rectangular assembly all
        stay on cuRobo's CUDA device. The assembled result is copied to the
        simulation device once at the API boundary.
        """
        B = start.shape[0]
        D = start.shape[1]
        max_attempts = (
            options.max_attempts
            if options.max_attempts is not None
            else self.cfg.max_attempts
        )
        per_env_samples: list[list[torch.Tensor]] = [[] for _ in range(B)]
        per_env_dt: list[list[torch.Tensor]] = [[] for _ in range(B)]
        per_env_velocities: list[list[torch.Tensor | None]] = [[] for _ in range(B)]
        per_env_accelerations: list[list[torch.Tensor | None]] = [[] for _ in range(B)]
        alive = torch.ones(B, dtype=torch.bool, device=self._curobo_device)
        current = start.clone()

        modalities = options.waypoint_modalities
        if modalities is not None:
            if len(modalities) != len(target_states):
                raise ValueError("waypoint_modalities must match the target count.")
            for target, modality in zip(target_states, modalities):
                expected = (
                    {"joint"}
                    if target.move_type == MoveType.JOINT_MOVE
                    else {"position", "orientation", "pose"}
                )
                if modality not in expected:
                    raise ValueError(
                        "Waypoint modality is incompatible with its move type."
                    )

        for seg_idx, target in enumerate(target_states):
            self._validate_segment_batch(target, B, seg_idx)
            if (
                carrying
                and options.held_object_segments is not None
                and seg_idx >= options.held_object_segments
            ):
                # The remaining segments reach the contact that ends the hold.
                self._release_held_object(carrying)
            backend = backends[target.move_type]
            result_backend = backend
            constraint = (
                None
                if options.path_constraints is None
                else options.path_constraints[seg_idx]
            )
            current_state = self._to_curobo_joint_state(current, backend)
            if target.move_type == MoveType.EEF_MOVE:
                if target.xpos is None:
                    logger.log_error(
                        f"Segment {seg_idx} EEF_MOVE target missing xpos.",
                        ValueError,
                    )
                modality = "pose" if modalities is None else modalities[seg_idx]
                self._set_pose_modality(backend, modality)
                # Never pass an unused component into frame conversion or the
                # native optimizer, even when its terminal cost is disabled.
                xpos = target.xpos
                if modality != "pose":
                    xpos = (
                        torch.eye(4, device=xpos.device, dtype=xpos.dtype)
                        .expand_as(xpos)
                        .clone()
                    )
                    if modality == "position":
                        xpos[:, :3, 3] = target.xpos[:, :3, 3]
                    else:
                        xpos[:, :3, :3] = target.xpos[:, :3, :3]
                goal = self._to_curobo_pose_goal(xpos, backend, sim_base_pose_inv)
                start_time = time.time()
                nearest = None
                if (
                    getattr(self.cfg, "pose_goal_configuration", "planner") == "nearest"
                    and constraint is None
                    and modality == "pose"
                    # A batched plan has a joint backend only for its own
                    # joint targets; its pose goals keep the default.
                    and current.shape[0] == 1
                    and MoveType.JOINT_MOVE in backends
                ):
                    nearest = self._plan_pose_to_nearest_ik(
                        goal,
                        current,
                        backend,
                        backends[MoveType.JOINT_MOVE],
                        max_attempts,
                    )
                if nearest is not None:
                    v2_result, result_backend = nearest
                else:
                    capture_mode = self._planning_capture_scope(backend)
                    with (
                        capture_mode,
                        torch.cuda.device(self._curobo_device),
                        self._pose_constraint_scope(backend, constraint),
                    ):
                        v2_result = backend.planner.plan_pose(
                            goal,
                            current_state,
                            max_attempts=max_attempts,
                            # Keep direct-first planning for scalar and batched
                            # calls, using graph routes only on subsequent attempts.
                            enable_graph_attempt=1,
                        )
                logger.log_info(
                    f"cuRobo plan_pose segment {seg_idx} cost time: "
                    f"{time.time() - start_time:.4f}s"
                )
            elif target.move_type == MoveType.JOINT_MOVE:
                if target.qpos is None:
                    logger.log_error(
                        f"Segment {seg_idx} JOINT_MOVE target missing qpos.",
                        ValueError,
                    )
                goal_state = self._to_curobo_joint_goal(target.qpos, backend)
                start_time = time.time()
                capture_mode = self._planning_capture_scope(backend)
                with capture_mode, torch.cuda.device(self._curobo_device):
                    # The native solver already constructs start-to-goal seeds.
                    # Keep the same direct-first policy as Cartesian planning.
                    v2_result = backend.planner.plan_cspace(
                        goal_state,
                        current_state,
                        max_attempts=max_attempts,
                        enable_graph_attempt=1,
                    )
                logger.log_info(
                    f"cuRobo plan_cspace segment {seg_idx} cost time: "
                    f"{time.time() - start_time:.4f}s"
                )
            else:
                logger.log_error(
                    f"cuRobo does not support move_type {target.move_type}.",
                    ValueError,
                )

            if v2_result is None:
                # V2 returns None when no seed reaches a valid solution. Keep
                # the standard EmbodiChain failure contract instead of
                # dereferencing a result that does not exist.
                seg_success = torch.zeros(
                    B, dtype=torch.bool, device=self._curobo_device
                )
                seg_positions = current.unsqueeze(1)
                seg_velocities = seg_accelerations = None
                seg_dt = torch.zeros(
                    B, 1, dtype=torch.float32, device=self._curobo_device
                )
            else:
                (
                    seg_success,
                    seg_positions,
                    seg_dt,
                    seg_velocities,
                    seg_accelerations,
                ) = self._extract_segment(v2_result, result_backend)
                if constraint is not None:
                    assert target.xpos is not None
                    with torch.cuda.device(self._curobo_device):
                        seg_success &= self._pose_path_validity(
                            seg_positions,
                            target.xpos,
                            backend,
                            constraint,
                            sim_base_pose_inv,
                        )
            seg_success = seg_success.to(self._curobo_device) & alive
            if bool((alive & ~seg_success).any()):
                logger.log_warning(
                    f"cuRobo segment {seg_idx} ({target.move_type.name}) failed for "
                    f"'{getattr(backend, 'control_part', '?')}': "
                    + self._failure_summary(v2_result)
                    + self._start_validity_note(current, backend)
                )
            if v2_result is not None and self.cfg.max_planning_time is not None:
                total_time = self._extract_total_time(v2_result, B)
                over = total_time > float(self.cfg.max_planning_time)
                seg_success = seg_success & (~over)

            for b in range(B):
                if seg_idx == 0:
                    per_env_samples[b].append(seg_positions[b])
                    per_env_dt[b].append(seg_dt[b])
                elif alive[b]:
                    # Drop the duplicate junction sample (== previous segment's
                    # final) so collision-checked samples are not duplicated.
                    per_env_samples[b].append(seg_positions[b, 1:])
                    per_env_dt[b].append(seg_dt[b, 1:])
                else:
                    per_env_samples[b].append(seg_positions[b, -1:])
                    per_env_dt[b].append(seg_dt[b, -1:])
                selected = (
                    slice(None)
                    if seg_idx == 0
                    else (slice(1, None) if alive[b] else slice(-1, None))
                )
                per_env_velocities[b].append(
                    None if seg_velocities is None else seg_velocities[b, selected]
                )
                per_env_accelerations[b].append(
                    None
                    if seg_accelerations is None
                    else seg_accelerations[b, selected]
                )
                if seg_success[b]:
                    current[b] = seg_positions[b, -1]
            alive = seg_success

        return self._assemble_result(
            per_env_samples,
            per_env_dt,
            start,
            alive,
            B,
            D,
            per_env_velocities=per_env_velocities,
            per_env_accelerations=per_env_accelerations,
        )

    def _validate_segment_batch(
        self, target: PlanState, start_batch_size: int, segment_index: int
    ) -> None:
        """Reject target batches that cannot pair with the planning start state."""
        if target.move_type == MoveType.EEF_MOVE:
            values = target.xpos
            expected_dims = (3,)
        elif target.move_type == MoveType.JOINT_MOVE:
            values = target.qpos
            expected_dims = (1, 2)
        else:
            return
        if values is None:
            return
        values = torch.as_tensor(values)
        if values.dim() not in expected_dims:
            # The type-specific conversion path will report the more useful
            # shape error below; only check valid target shapes here.
            return
        target_batch_size = 1 if values.dim() == 1 else values.shape[0]
        if target_batch_size != start_batch_size:
            logger.log_error(
                f"Segment {segment_index} target batch {target_batch_size} does "
                f"not match planning start batch {start_batch_size}.",
                ValueError,
            )

    def _start_validity_note(
        self, start: torch.Tensor, backend: "_CuroboBackend"
    ) -> str:
        """Say whether the segment's start joints pass the collision model."""
        control_part = getattr(backend, "control_part", None)
        if control_part is None or self.cfg.world.dynamic_obstacle_names:
            return ""
        try:
            valid = self.validate_joint_trajectory(
                start[:, None].float(), control_part=control_part
            )
        except (NotImplementedError, ValueError, RuntimeError):
            return ""
        return f" Start state collision-free: {valid[:, 0].tolist()}."

    @staticmethod
    def _failure_summary(v2_result: "Any") -> str:
        """Describe why the backend returned no usable trajectory."""
        if v2_result is None:
            return (
                "no seed reached a valid solution (unreachable goal, or the "
                "start or goal is in collision)."
            )
        parts = []
        for name in ("position_error", "rotation_error", "feasible"):
            value = getattr(v2_result, name, None)
            if isinstance(value, torch.Tensor) and value.numel():
                parts.append(
                    f"{name}={[round(float(v), 4) for v in value.flatten()[:4]]}"
                )
        return "; ".join(parts) or "the solver reported failure."

    def _extract_segment(self, v2_result: "Any", backend: "_CuroboBackend") -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Extract ``(success, positions, dt, velocities, accelerations)`` for one V2 planning result.

        ``positions`` is ``(B, T, controlled_dof)`` in simulator control-part
        order, trimmed to each env's last valid timestep and padded to a
        rectangular batch by repeating the last valid sample.
        """
        success = torch.as_tensor(v2_result.success)
        if success.dim() == 2:
            success = success.squeeze(-1)
        success = success.to(torch.bool).to(self._curobo_device)

        traj = v2_result.interpolated_trajectory
        position = torch.as_tensor(traj.position)
        if position.dim() == 4:
            position = position[:, 0, :, :]  # select seed 0: (B, T, D_full)

        last_tstep = torch.as_tensor(v2_result.interpolated_last_tstep)
        if last_tstep.dim() == 2:
            last_tstep = last_tstep.squeeze(-1)

        B, T, D = position.shape
        # Despite its name, cuRobo 0.8's ``interpolated_last_tstep`` is the
        # exclusive slice end (the number of valid samples), not the final
        # zero-based index.  Its own ``get_interpolated_plan`` passes the value
        # directly to ``trajectory[..., :end]``.  Adding one here used to pull
        # the first padding element into every segment; that padding can be NaN
        # for otherwise successful batch rows and made MotionGenerator reject
        # the complete batch as non-finite.
        #
        # Compute the per-env valid length once. This scalar extraction is the
        # only synchronization needed before rectangular trajectory assembly.
        lengths = last_tstep.to(device=self._curobo_device, dtype=torch.long).clamp(
            min=1, max=T
        )
        max_len = int(lengths.max().item())
        # A single gather both trims to each env's length and pads by repeating
        # the last valid sample: src[b, t] = t if t < length[b] else length[b] - 1.
        # max_len <= T guarantees src < T, so gather stays in bounds.
        position = position.float().to(self._curobo_device)
        arange = torch.arange(max_len, device=self._curobo_device)
        src = torch.where(
            arange[None, :] < lengths[:, None],
            arange[None, :],
            lengths[:, None] - 1,
        ).long()
        full = position.gather(1, src.unsqueeze(-1).expand(-1, -1, D))

        seg_positions = self._map_curobo_to_sim(full, traj.joint_names, backend)
        seg_dt = self._extract_dt(traj, lengths, max_len, B)

        def extract_derivative(name: str) -> torch.Tensor | None:
            value = getattr(traj, name, None)
            if value is None:
                return None
            value = torch.as_tensor(
                value, device=self._curobo_device, dtype=torch.float32
            )
            if value.dim() == 4:
                value = value[:, 0]
            if value.shape != position.shape:
                raise ValueError(f"cuRobo {name} must match position shape.")
            value = value.gather(1, src.unsqueeze(-1).expand(-1, -1, D))
            mapped = self._map_curobo_to_sim(value, traj.joint_names, backend)
            valid = (arange[None, :] < lengths[:, None]) & success[:, None]
            mapped = mapped.masked_fill(~valid.unsqueeze(-1), 0.0)
            if not torch.isfinite(mapped).all():
                raise ValueError(f"cuRobo {name} must be finite on successful samples.")
            return mapped

        return (
            success,
            seg_positions,
            seg_dt,
            extract_derivative("velocity"),
            extract_derivative("acceleration"),
        )

    def _map_curobo_to_sim(
        self,
        full_positions: torch.Tensor,
        curobo_joint_names: list[str],
        backend: "_CuroboBackend",
    ) -> torch.Tensor:
        """Map a full cuRobo trajectory to simulator control-part joint order.

        The cuRobo joint order is fixed for a planner's life, so the column
        gather index is built once (cached on ``backend``) and reused instead of
        recomputing O(D^2) ``.index()`` lookups on every segment.
        """
        sig = tuple(curobo_joint_names)
        if (
            backend.curobo_joint_names_sig != sig
            or backend.curobo_to_sim_col_idx is None
        ):
            sim_to_curobo = backend.profile.sim_to_curobo_joint_names
            cols: list[int] = []
            for sim_name in backend.sim_joint_names:
                cu_name = sim_to_curobo[sim_name]
                if cu_name not in curobo_joint_names:
                    logger.log_error(
                        f"cuRobo trajectory is missing active joint '{cu_name}' "
                        f"(mapped from sim joint '{sim_name}'); trajectory joints: "
                        f"{list(curobo_joint_names)}.",
                        ValueError,
                    )
                cols.append(curobo_joint_names.index(cu_name))
            backend.curobo_to_sim_col_idx = torch.as_tensor(
                cols, dtype=torch.long, device=self._curobo_device
            )
            backend.curobo_joint_names_sig = sig
        return full_positions[..., backend.curobo_to_sim_col_idx].to(
            dtype=torch.float32
        )

    def _extract_dt(
        self,
        traj: "Any",
        lengths: torch.Tensor,
        max_len: int,
        B: int,
    ) -> torch.Tensor:
        """Derive ``(B, max_len)`` per-point deltas from a V2 trajectory.

        cuRobo V2 uses a scalar ``dt`` per batch/seed for interpolated
        trajectories. EmbodiChain represents deltas at each trajectory point,
        with a zero first point and one interval per following point. ``lengths``
        is the per-env valid-length tensor (computed once in
        :meth:`_extract_segment` and reused here) so this is a vectorized mask
        instead of a per-env Python loop with ``.item()`` syncs.
        """
        raw_dt = getattr(traj, "dt", None)
        dt: torch.Tensor | None = None
        if isinstance(raw_dt, torch.Tensor):
            if raw_dt.dim() == 1:
                dt = raw_dt.unsqueeze(0).expand(B, -1)
            elif raw_dt.dim() == 2:
                dt = raw_dt
        if dt is None:
            dt = torch.full(
                (B, 1),
                float(self.cfg.interpolation_dt),
                device=self._curobo_device,
                dtype=torch.float32,
            )
        if dt.shape[0] == 1 and B > 1:
            dt = dt.expand(B, -1)
        if dt.shape[0] != B:
            logger.log_error(
                f"cuRobo trajectory dt batch {dt.shape[0]} does not match {B}.",
                ValueError,
            )

        out = torch.zeros(B, max_len, device=self._curobo_device, dtype=torch.float32)
        if dt.shape[-1] == 1:
            # Scalar dt per env: out[b, t] = interval[b] for 1 <= t < length[b],
            # else 0 - one vectorized mask multiply (was a per-env Python loop).
            interval = dt[:, 0].to(self._curobo_device, dtype=torch.float32)
            arange = torch.arange(max_len, device=self._curobo_device)
            mask = (arange[None, :] >= 1) & (arange[None, :] < lengths[:, None])
            return interval[:, None] * mask

        # Preserve an explicitly per-point delta sequence supplied by a V2
        # result or a compatible future API. It already includes the first
        # point's zero delta in EmbodiChain's convention.
        length = min(dt.shape[-1], max_len)
        out[:, :length] = dt[:, :length].to(self._curobo_device, dtype=torch.float32)
        return out

    def _extract_total_time(self, v2_result: "Any", B: int) -> torch.Tensor:
        """Return a ``(B,)`` total planning time tensor for budget validation."""
        tt = v2_result.total_time
        if isinstance(tt, torch.Tensor):
            if tt.dim() == 0:
                return tt.unsqueeze(0).expand(B).to(self._curobo_device)
            if tt.dim() == 2:
                tt = tt.squeeze(-1)
            return tt[:B].to(self._curobo_device)
        return torch.full((B,), float(tt), device=self._curobo_device)

    def _assemble_result(
        self,
        per_env_samples: list[list[torch.Tensor]],
        per_env_dt: list[list[torch.Tensor]],
        start: torch.Tensor,
        alive: torch.Tensor,
        B: int,
        D: int,
        *,
        per_env_velocities: list[list[torch.Tensor | None]] | None = None,
        per_env_accelerations: list[list[torch.Tensor | None]] | None = None,
    ) -> PlanResult:
        """Concatenate per-env segment samples into a rectangular PlanResult."""
        # One D2H sync for the whole batch (was B per-env `if alive[b]:` syncs,
        # each forcing the GPU pipeline to drain). The rest of the loop reads
        # Python bools and GPU tensors whose .shape / .cat do not sync.
        alive_list = alive.tolist()
        env_lengths: list[int] = []
        for b in range(B):
            if alive_list[b]:
                env_lengths.append(sum(s.shape[0] for s in per_env_samples[b]))
            else:
                env_lengths.append(1)
        max_len = max(env_lengths) if env_lengths else 1

        positions = torch.zeros(
            B, max_len, D, device=self._curobo_device, dtype=torch.float32
        )
        dt = torch.zeros(B, max_len, device=self._curobo_device, dtype=torch.float32)
        for b in range(B):
            if alive_list[b]:
                cat = torch.cat(per_env_samples[b], dim=0)
                cat_dt = torch.cat(per_env_dt[b], dim=0)
                length = cat.shape[0]
                positions[b, :length] = cat
                positions[b, length:] = cat[-1]
                dt[b, : min(cat_dt.shape[0], max_len)] = cat_dt[:max_len]
            else:
                positions[b, :1] = start[b]
                positions[b, 1:] = start[b]

        # cuRobo interpolation can round its first sample by a few float32
        # ulps. Preserve the requested boundary exactly at that precision:
        # Atomic Skill concatenation gives a repeated start zero arrival time,
        # so even one ulp otherwise appears to be an instantaneous joint jump.
        # Keep larger mismatches visible to callers and external validation.
        roundoff = 4 * torch.finfo(positions.dtype).eps * start.abs().clamp_min(1)
        same_start = ((positions[:, 0] - start).abs() <= roundoff).all(
            dim=-1, keepdim=True
        )
        positions[:, 0] = torch.where(same_start, start, positions[:, 0])

        def assemble_derivative(
            parts: list[list[torch.Tensor | None]] | None,
            fallback: torch.Tensor | None = None,
        ) -> torch.Tensor | None:
            if parts is None:
                return fallback
            value = (
                torch.zeros_like(positions) if fallback is None else fallback.clone()
            )
            for b in range(B):
                if not alive_list[b]:
                    continue
                offset = 0
                for samples, derivative in zip(per_env_samples[b], parts[b]):
                    length = samples.shape[0]
                    if derivative is None:
                        if fallback is None:
                            return None
                    else:
                        value[b, offset : offset + length] = derivative
                    offset += length
            return value

        velocities = assemble_derivative(
            per_env_velocities, differentiate_positions(positions, dt)
        )
        assert velocities is not None
        accelerations = assemble_derivative(per_env_accelerations)
        return PlanResult(
            success=alive.to(self.device),
            positions=positions.to(self.device),
            velocities=velocities.to(self.device),
            accelerations=(
                None if accelerations is None else accelerations.to(self.device)
            ),
            dt=dt.to(self.device),
        )

    # ------------------------------------------------------------------
    # cuRobo state / goal construction
    # ------------------------------------------------------------------

    def _to_curobo_joint_state(
        self, current: torch.Tensor, backend: "_CuroboBackend"
    ) -> "Any":
        """Build a cuRobo ``JointState`` from simulator-order joint positions."""
        if current.dim() != 2 or current.shape[1] != len(backend.sim_joint_names):
            logger.log_error(
                "cuRobo start/goal qpos must have shape "
                f"(B, {len(backend.sim_joint_names)}), got {tuple(current.shape)}.",
                ValueError,
            )
        curobo_names = list(backend.planner.joint_names)
        if backend.sim_to_curobo_col_idx is None:
            curobo_to_sim = {
                backend.profile.sim_to_curobo_joint_names[sim_name]: idx
                for idx, sim_name in enumerate(backend.sim_joint_names)
            }
            backend.sim_to_curobo_col_idx = torch.as_tensor(
                [curobo_to_sim[name] for name in curobo_names],
                dtype=torch.long,
                device=self._curobo_device,
            )
        position = current.to(self._curobo_device, dtype=torch.float32).index_select(
            -1, backend.sim_to_curobo_col_idx
        )
        return self._bindings.JointState.from_position(
            position, joint_names=curobo_names
        )

    def _set_pose_modality(self, backend: "_CuroboBackend", modality: str) -> None:
        """Update native terminal pose costs, including reset after partial goals."""
        if modality == "position":
            transform = self._tool_to_frame_matrix(backend)
            if transform is not None and bool((transform[:3, 3].abs() > 1.0e-8).any()):
                raise ValueError(
                    "cuRobo position-only goals require coincident tool/TCP origins."
                )
        if getattr(backend, "pose_modality", "pose") == modality:
            return
        weights = {
            "position": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            "pose": [1.0] * 6,
        }[modality]
        criteria = self._bindings.ToolPoseCriteria(
            terminal_pose_axes_weight_factor=weights,
            non_terminal_pose_axes_weight_factor=[0.0] * 6,
            device_cfg=self._bindings.DeviceCfg(device=str(self._curobo_device)),
        )
        backend.planner.update_tool_pose_criteria({backend.tool_frame: criteria})
        backend.pose_modality = modality

    def _to_curobo_pose_goal(
        self,
        xpos: torch.Tensor,
        backend: "_CuroboBackend",
        sim_base_pose_inv: torch.Tensor | None = None,
    ) -> "Any":
        """Build a cuRobo pose goal from a simulator-world TCP pose."""
        goal_matrix = self._to_curobo_base_tool_matrix(xpos, backend, sim_base_pose_inv)
        position, quaternion = _matrix_to_position_quaternion(goal_matrix)
        pose = self._bindings.Pose(position=position, quaternion=quaternion)
        return self._bindings.GoalToolPose.from_poses(
            {backend.tool_frame: pose},
            ordered_tool_frames=[backend.tool_frame],
            num_goalset=1,
        )

    def _to_curobo_joint_goal(
        self, qpos: torch.Tensor, backend: "_CuroboBackend"
    ) -> "Any":
        """Build a cuRobo c-space goal from simulator-order joint positions."""
        qpos = torch.as_tensor(qpos, dtype=torch.float32, device=self._curobo_device)
        if qpos.dim() == 1:
            qpos = qpos.unsqueeze(0)
        return self._to_curobo_joint_state(qpos, backend)

    def _tcp_to_tool_pose(
        self, tcp_pose: torch.Tensor, backend: "_CuroboBackend"
    ) -> torch.Tensor:
        """Convert a simulator TCP goal into the configured cuRobo tool frame."""
        if tcp_pose.dim() != 3 or tcp_pose.shape[-2:] != (4, 4):
            logger.log_error(
                f"Expected (B, 4, 4) TCP pose matrices, got {tuple(tcp_pose.shape)}.",
                ValueError,
            )
        tool_to_frame = self._tool_to_frame_matrix(backend)
        if tool_to_frame is None:
            return tcp_pose
        return tcp_pose @ tool_to_frame

    def _tool_to_frame_matrix(self, backend: "_CuroboBackend") -> torch.Tensor | None:
        """Cached inverse of the profile's fixed tool_frame->TCP transform.

        ``None`` means the tool frame is already the TCP (the common auto-derived
        case). Built once per backend and reused across plans instead of calling
        ``torch.linalg.inv`` on every EEF segment.
        """
        if backend.tool_to_frame_matrix is not None:
            return backend.tool_to_frame_matrix
        profile = backend.profile
        if profile.tool_frame_to_tcp is None:
            return None
        frame_to_tcp = torch.as_tensor(
            profile.tool_frame_to_tcp,
            dtype=torch.float32,
            device=self._curobo_device,
        )
        if frame_to_tcp.shape != (4, 4):
            logger.log_error(
                "tool_frame_to_tcp must be a homogeneous (4, 4) transform, "
                f"got {tuple(frame_to_tcp.shape)}.",
                ValueError,
            )
        backend.tool_to_frame_matrix = pose_inv(frame_to_tcp)
        return backend.tool_to_frame_matrix

    def _sim_world_to_curobo_base_pose(
        self,
        world_pose: torch.Tensor,
        backend: "_CuroboBackend",
        sim_base_pose_inv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Express simulator-world poses in the loaded cuRobo base frame.

        EmbodiChain pose targets and dynamic obstacle poses are world poses,
        while a cuRobo robot profile/world is rooted at the profile's base
        link. The live simulator base pose accounts for arena offsets and
        mobile bases; ``sim_base_to_curobo_base`` accounts for any fixed frame
        convention difference between the two robot descriptions.

        ``sim_base_pose_inv`` is the precomputed inverse of the live sim base
        pose; the :meth:`plan` hot path passes it so K segments and N dynamic
        obstacles reuse one inverse (the robot does not move during planning).
        The public path leaves it ``None`` and computes it here via
        :func:`pose_inv` (closed-form, cheaper and more stable than
        ``torch.linalg.inv``).
        """
        if world_pose.dim() != 3 or world_pose.shape[-2:] != (4, 4):
            logger.log_error(
                f"Expected (B, 4, 4) simulator-world pose matrices, got "
                f"{tuple(world_pose.shape)}.",
                ValueError,
            )
        batch_size = world_pose.shape[0]
        snapshot = getattr(self, "_query_snapshot", None)
        if snapshot is not None:
            if batch_size != snapshot.full_qpos.shape[0]:
                raise ValueError("Observed query batch must match its snapshot.")
            return snapshot.world_to_base.to(world_pose) @ world_pose
        if sim_base_pose_inv is None:
            sim_base_pose = self._get_sim_base_pose(backend, batch_size)
            sim_base_pose_inv = pose_inv(sim_base_pose)
        sim_base_to_curobo = self._sim_base_to_curobo_matrix(backend).expand(
            batch_size, -1, -1
        )
        return torch.bmm(
            sim_base_to_curobo,
            torch.bmm(sim_base_pose_inv, world_pose),
        )

    def _sim_base_to_curobo_matrix(self, backend: "_CuroboBackend") -> torch.Tensor:
        """Cached fixed sim-base -> cuRobo-base transform (eye when ``None``).

        Built once per backend and reused across plans instead of
        ``torch.as_tensor``-ing the profile list on every call.
        """
        if backend.sim_base_to_curobo_base_matrix is not None:
            return backend.sim_base_to_curobo_base_matrix
        profile_transform = backend.profile.sim_base_to_curobo_base
        if profile_transform is None:
            matrix = torch.eye(4, dtype=torch.float32, device=self._curobo_device)
        else:
            matrix = torch.as_tensor(
                profile_transform,
                dtype=torch.float32,
                device=self._curobo_device,
            )
            if matrix.shape != (4, 4):
                logger.log_error(
                    "sim_base_to_curobo_base must be a homogeneous (4, 4) "
                    f"transform, got {tuple(matrix.shape)}.",
                    ValueError,
                )
        backend.sim_base_to_curobo_base_matrix = matrix
        return matrix

    def _get_sim_base_pose(
        self, backend: "_CuroboBackend", batch_size: int
    ) -> torch.Tensor:
        """Return ``(B, 4, 4)`` world poses of a control part's solver base."""
        snapshot = getattr(self, "_query_snapshot", None)
        if snapshot is not None:
            if batch_size != snapshot.full_qpos.shape[0]:
                raise ValueError("Observed query batch must match its snapshot.")
            # Derive the legacy intermediate frame from the explicit observation.
            # Final goal/payload projection uses world_to_base directly, and no
            # live robot pose is reread during this query.
            fixed = self._sim_base_to_curobo_matrix(backend)[None]
            world_to_base = snapshot.world_to_base.to(fixed)
            return pose_inv(pose_inv(fixed) @ world_to_base)
        control_part = backend.control_part
        root_link_name = backend.profile.sim_base_link_name
        if root_link_name is None:
            solver = self.robot.get_solver(name=control_part)
            root_link_name = getattr(solver, "root_link_name", None)
        if root_link_name is None:
            logger.log_error(
                f"Control part '{control_part}' needs a solver with "
                "root_link_name for cuRobo world-frame conversion.",
                ValueError,
            )
        assert root_link_name is not None  # log_error raises above; narrows type
        base_pose = self.robot.get_link_pose(
            link_name=root_link_name,
            env_ids=list(range(batch_size)),
            to_matrix=True,
        )
        base_pose = torch.as_tensor(
            base_pose, dtype=torch.float32, device=self._curobo_device
        )
        if base_pose.dim() == 2:
            base_pose = base_pose.unsqueeze(0)
        if base_pose.shape != (batch_size, 4, 4):
            logger.log_error(
                f"Simulator base pose for '{control_part}' must have shape "
                f"({batch_size}, 4, 4), got {tuple(base_pose.shape)}.",
                ValueError,
            )
        return base_pose

    # ------------------------------------------------------------------
    # Collision world + lifecycle
    # ------------------------------------------------------------------

    def update_dynamic_obstacles(
        self,
        poses: dict[str, torch.Tensor] | None,
        backend: "_CuroboBackend | None" = None,
        sim_base_pose_inv: torch.Tensor | None = None,
    ) -> None:
        """Update named dynamic obstacle poses on cached cuRobo collision worlds.

        Args:
            poses: Mapping of canonical obstacle ID -> ``(B, 4, 4)`` world pose.
                ``None`` is a no-op.
            backend: Specific cached backend to update. If ``None``, updates all
                cached backends.
            sim_base_pose_inv: Precomputed inverse of the live sim base pose for
                ``backend``'s batch size, reused across all obstacles. Only
                consulted when its batch matches the obstacle pose batch.
        """
        if poses is None:
            return
        if getattr(self, "_query_snapshot", None) is not None and poses:
            raise NotImplementedError(
                "Observed cuRobo collision worlds are immutable; create a fresh query."
            )
        _validate_dynamic_obstacles(poses, list(self.cfg.world.dynamic_obstacle_names))
        backends = (
            [backend] if backend is not None else list(self._backend_cache.values())
        )
        if backend is None and self.cfg.world.multi_env:
            batch_sizes = {cached.batch_size for cached in backends}
            if len(batch_sizes) > 1:
                logger.log_error(
                    "Cannot update all cached multi-env cuRobo backends with "
                    "different batch sizes. Pass the intended backend explicitly.",
                    ValueError,
                )

        inv_cache: dict[int, torch.Tensor] = {}
        for name, pose_tensor in poses.items():
            pose_tensor = torch.as_tensor(
                pose_tensor, device=self._curobo_device, dtype=torch.float32
            )
            b = pose_tensor.shape[0]
            for obstacle_name, shape_local_pose in self._dynamic_obstacle_shapes(name):
                local_pose = shape_local_pose.to(
                    device=self._curobo_device, dtype=torch.float32
                ).expand(b, -1, -1)
                shape_pose_tensor = pose_tensor @ local_pose
                for cached_backend in backends:
                    key = id(cached_backend)
                    inv = inv_cache.get(key)
                    if inv is None or inv.shape[0] != b:
                        if (
                            backend is not None
                            and sim_base_pose_inv is not None
                            and sim_base_pose_inv.shape[0] == b
                        ):
                            inv = sim_base_pose_inv
                        else:
                            inv = pose_inv(self._get_sim_base_pose(cached_backend, b))
                        inv_cache[key] = inv
                    curobo_pose = self._sim_world_to_curobo_base_pose(
                        shape_pose_tensor, cached_backend, inv
                    )
                    self._update_backend_obstacle(
                        obstacle_name, curobo_pose, cached_backend
                    )

    def _place_static_obstacles(self, backend: "_CuroboBackend") -> None:
        """Express the static obstacles of the generated world in the base frame.

        The generated world stores every obstacle at its simulator-world pose,
        while cuRobo plans in the robot base frame. Dynamic obstacles are
        converted whenever their pose is updated; static ones were never
        converted, so a robot whose base is not at the world origin planned
        against obstacles in the wrong place. A base at the origin leaves the
        world as generated. Provided snapshots already carry a pose in the
        consumer's frame and are left alone.
        """
        from embodichain.lab.sim.scene.collision_sources import (
            CollisionObjectSnapshot,
        )

        rigid_objects = getattr(self.cfg.world, "rigid_objects", None)
        if not rigid_objects:
            return
        snapshot = getattr(self, "_query_snapshot", None)
        multi_env = bool(self.cfg.world.multi_env)
        if snapshot is not None:
            batch = int(snapshot.full_qpos.shape[0])
        else:
            batch = backend.batch_size if multi_env else 1
        base_inv = pose_inv(self._get_sim_base_pose(backend, batch)).to(
            device=self._curobo_device, dtype=torch.float32
        )
        identity = torch.eye(4, device=base_inv.device, dtype=base_inv.dtype)
        probe = self._sim_world_to_curobo_base_pose(
            identity.expand(batch, 4, 4).contiguous(), backend, base_inv
        )
        previous = getattr(backend, "static_world_transform", None)
        if previous is None:
            previous = identity.expand_as(probe)
        if previous.shape == probe.shape and torch.allclose(
            probe, previous, atol=1.0e-6, rtol=0
        ):
            return
        dynamic = set(self.cfg.world.dynamic_obstacle_names)
        placed = 0
        for name, rigid_object in _named_rigid_objects(rigid_objects):
            if name in dynamic or isinstance(rigid_object, CollisionObjectSnapshot):
                continue
            pose = torch.as_tensor(
                rigid_object.get_local_pose(to_matrix=True),
                device=self._curobo_device,
                dtype=torch.float32,
            )
            pose = (
                pose[:batch]
                if pose.shape[0] >= batch
                else pose[:1].expand(batch, -1, -1)
            )
            for obstacle_name, shape_local_pose in self._dynamic_obstacle_shapes(name):
                local_pose = shape_local_pose.to(
                    device=self._curobo_device, dtype=torch.float32
                ).expand(batch, -1, -1)
                converted = self._sim_world_to_curobo_base_pose(
                    torch.bmm(pose, local_pose), backend, base_inv
                )
                self._update_backend_obstacle(
                    obstacle_name, converted if multi_env else converted[:1], backend
                )
                placed += 1
        backend.static_world_transform = probe.detach().clone()
        if placed:
            logger.log_info(
                f"cuRobo expressed {placed} static obstacle shape(s) in the "
                f"robot base frame of {backend.control_part!r}."
            )

    def _dynamic_obstacle_shapes(
        self, object_name: str
    ) -> list[tuple[str, torch.Tensor]]:
        """Resolve one canonical object ID to shape names and local poses."""
        shape_cache = getattr(self, "_dynamic_shape_cache", None)
        if shape_cache is None:
            shape_cache = {}
            self._dynamic_shape_cache = shape_cache
        if object_name in shape_cache:
            return shape_cache[object_name]
        rigid_object = dict(_named_rigid_objects(self.cfg.world.rigid_objects)).get(
            object_name
        )
        if rigid_object is None:
            logger.log_error(
                f"Dynamic obstacle {object_name!r} has no matching RigidObject in "
                "CuroboWorldCfg.rigid_objects.",
                ValueError,
            )
        shapes = rigid_object.get_collision_shapes(env_id=0)
        results: list[tuple[str, torch.Tensor]] = []
        for shape_idx, shape in enumerate(shapes):
            obstacle_name = (
                object_name if len(shapes) == 1 else f"{object_name}__shape_{shape_idx}"
            )
            local_pose = shape.local_pose.clone()
            if shape.shape_type.name == "PLANE":
                local_offset = torch.eye(4, dtype=torch.float32)
                local_offset[2, 3] = -0.5 * self.cfg.world.plane_dims[2]
                local_pose = local_pose @ local_offset
            results.append((obstacle_name, local_pose))
        shape_cache[object_name] = results
        return results

    def _update_backend_obstacle(
        self, name: str, pose_tensor: torch.Tensor, backend: "_CuroboBackend"
    ) -> None:
        """Apply one obstacle pose tensor under the backend's world policy."""
        if self.cfg.world.multi_env:
            if pose_tensor.shape[0] != backend.batch_size:
                logger.log_error(
                    f"dynamic obstacle '{name}' has batch {pose_tensor.shape[0]}, "
                    f"but this multi-env backend expects {backend.batch_size}.",
                    ValueError,
                )
            positions, quaternions = _matrix_to_position_quaternion(pose_tensor)
            for env_idx in range(backend.batch_size):
                pose = self._bindings.Pose(
                    position=positions[env_idx], quaternion=quaternions[env_idx]
                )
                backend.planner.scene_collision_checker.update_obstacle_pose(
                    name, pose, env_idx=env_idx
                )
            return

        if pose_tensor.shape[0] > 1 and not torch.allclose(
            pose_tensor, pose_tensor[:1].expand_as(pose_tensor)
        ):
            logger.log_error(
                f"dynamic obstacle '{name}' has different poses across a shared "
                "cuRobo world. Enable world.multi_env for per-env worlds.",
                ValueError,
            )
        position, quaternion = _matrix_to_position_quaternion(pose_tensor[:1])
        pose = self._bindings.Pose(position=position[0], quaternion=quaternion[0])
        backend.planner.scene_collision_checker.update_obstacle_pose(
            name, pose, env_idx=0
        )

    # ------------------------------------------------------------------
    # In-process goal conversion and lifecycle
    # ------------------------------------------------------------------

    def _to_curobo_base_tool_matrix(
        self,
        xpos: torch.Tensor,
        backend: "_CuroboBackend",
        sim_base_pose_inv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Convert a batched sim-world TCP pose to a cuRobo-base tool-frame matrix.

        Pure-tensor composition of :meth:`_sim_world_to_curobo_base_pose` and
        :meth:`_tcp_to_tool_pose`.
        ``sim_base_pose_inv`` is the per-plan cached base-pose inverse (see
        :meth:`plan`).
        """
        xpos = torch.as_tensor(xpos, device=self._curobo_device, dtype=torch.float32)
        xpos = self._sim_world_to_curobo_base_pose(xpos, backend, sim_base_pose_inv)
        xpos = self._tcp_to_tool_pose(xpos, backend)
        return xpos

    def close(self) -> None:
        """Destroy every cached in-process cuRobo planner."""
        if getattr(self, "_query_snapshot", None) is not None:
            if getattr(self, "_query_closed", False):
                return
            self._query_closed = True
            first_error: Exception | None = None
            for identity in tuple(getattr(self, "_payload_managers", {})):
                error = self._detach_payload_id(identity)
                if first_error is None:
                    first_error = error
            for backend in list(getattr(self, "_backend_cache", {}).values()):
                try:
                    self._close_planner(backend.planner)
                except Exception as error:
                    if first_error is None:
                        first_error = error
            getattr(self, "_backend_cache", {}).clear()
            if first_error is not None:
                raise first_error
            return
        for backend in list(self._backend_cache.values()):
            self._close_planner(backend.planner)
        self._backend_cache.clear()

    def __del__(self) -> None:  # pragma: no cover - best-effort GC cleanup
        try:
            self.close()
        except Exception:
            pass


@dataclass
class _CuroboPoseCriteria:
    """Cached native criteria and unscaled TCP projectors owned by one backend."""

    criteria: Any
    baseline: Any
    position_projector: torch.Tensor
    rotation_projector: torch.Tensor


@dataclass
class _CuroboBackend:
    """Cached in-process V2 planner and its EmbodiChain-side metadata."""

    planner: "Any"
    control_part: str
    sim_joint_names: list[str]
    tool_frame: str
    profile: _CuroboProfile
    batch_size: int
    use_cuda_graph: bool
    planning_mode: MoveType
    graph_planner_algorithm: str = "prm"
    gravity: tuple[float, float, float] | None = None
    motion_limits_key: str | None = None
    passive_locks: dict[str, float] | None = None
    static_world_transform: torch.Tensor | None = None
    collision_checker: "Any | None" = None
    pose_criteria_cache: tuple[tuple[object, ...], _CuroboPoseCriteria] | None = None
    # Lazily-built device-tensor caches for the shared post-processing. The
    # cuRobo joint order and the profile's fixed transforms are stable for a
    # planner's life, so these are built once on first use and reused across
    # plans instead of recomputing per segment / per plan.
    sim_to_curobo_col_idx: torch.Tensor | None = None
    curobo_to_sim_col_idx: torch.Tensor | None = None
    curobo_joint_names_sig: tuple[str, ...] | None = None
    tool_to_frame_matrix: torch.Tensor | None = None
    sim_base_to_curobo_base_matrix: torch.Tensor | None = None
    disabled_obstacles: frozenset[str] = frozenset()
    """Dynamic obstacles this backend's collision world currently leaves out."""
