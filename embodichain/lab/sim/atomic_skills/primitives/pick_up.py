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

"""PickUp atomic skill implementation."""

from __future__ import annotations

from embodichain.lab.sim.atomic_skills._grasp_selection import (
    _PairedGraspSample,
    external_label_direction,
    pickup_adjustment,
    grasp_commands,
    merge_grasp_trajectories,
    motion_ranked_costs,
    select_ranked_grasp,
    plan_grasp_trajectory,
    pre_grasp_pose,
    tcp_approach_alignment,
)
from embodichain.lab.sim.atomic_skills.continuation import PlanContinuationResult
from embodichain.lab.sim.atomic_skills.primitives.contact import (
    ContactPickUpGoal,
    _plan_contact_phase,
    _continue_contact_phase,
    _begin_contact_phase,
)

from collections.abc import Callable
import math
from dataclasses import dataclass, field, replace
from typing import ClassVar

import torch

from embodichain.lab.sim.affordance.grasp.cache import validated_label_provider
from embodichain.lab.sim.affordance.grasp.config import (
    DEFAULT_TCP_APPROACH_TOLERANCE_DEG,
)

from embodichain.lab.sim.motion._left_out_obstacles import (
    _collect_candidate_left_out_obstacles,
    _left_out_rows,
    _merge_left_out_rows,
    _note_kept_left_out_obstacles,
)
from embodichain.lab.sim.motion.planners.utils import interpolate_xpos_batched
from embodichain.utils import logger
from embodichain.utils.math import (
    axis_angle_to_rotation_matrix,
    pose_inv,
    quat_error_magnitude,
    quat_from_matrix,
)

from embodichain.lab.sim.atomic_skills.primitives._helpers import (
    hand_motion_steps,
    arm_qpos_from_state,
    plan_named_arm_trajectory,
    require_shared_task_state_key,
    split_joint_trajectory_at_pose,
)
from embodichain.lab.sim.affordance.interactions import AntipodalAffordance
from embodichain.lab.sim.affordance.sampling import (
    AffordancePoseCandidates,
    AffordanceSample,
)
from embodichain.lab.sim.atomic_skills.bindings import JointPositionTarget
from embodichain.lab.sim.atomic_skills.control import (
    GRASP_COMMAND,
    OPEN_COMMAND,
    JointPositionCommand,
)
from embodichain.lab.sim.atomic_skills.core import AtomicSkill, ObjectSemantics
from embodichain.lab.sim.atomic_skills.effects import StateDelta
from embodichain.lab.sim.atomic_skills.goals import (
    ObjectSkillGoal,
    PoseGoalValue,
    SceneEntityPose,
    _resolve_object_pose,
    resolve_pose_goal,
    validate_pose_goal,
)
from embodichain.lab.sim.atomic_skills.invocation import (
    SkillOptions,
    ResolvedSkillRequest,
)
from embodichain.lab.sim.atomic_skills.nominal import NominalMotionSource
from embodichain.lab.sim.atomic_skills.plans import (
    SkillPlan,
    EffectVerificationRequirement,
    PlannerDiagnostics,
    TimedTrajectory,
    normalize_success_mask,
)
from embodichain.lab.sim.atomic_skills.policies import MotionPolicy
from embodichain.lab.sim.atomic_skills.requirements import (
    BATCH_INVERSE_KINEMATICS_CAPABILITY,
    CARTESIAN_POSE_CAPABILITY,
    FORWARD_KINEMATICS_CAPABILITY,
    SkillBindingContract,
)
from embodichain.lab.sim.atomic_skills.state import HeldObjectState, PlanningContext
from embodichain.lab.sim.atomic_skills.trajectory_ops import (
    axis_translation_keyframes,
    build_pose_plan_states,
    interpolate_hand_qpos,
    pose_line_keyframes,
    resolve_pose_target,
    split_three_segments,
    translate_pose_world,
    to_full_robot_trajectory,
)
from embodichain.lab.sim.atomic_skills.primitives._binding_contracts import (
    make_manipulation_slot,
)


@dataclass(frozen=True, slots=True, eq=False)
class GraspGoal(ObjectSkillGoal):
    """Pickup target with an affordance-selected or supplied grasp pose."""

    grasp_xpos: PoseGoalValue | None = None
    """Optional end-effector grasp pose.

    When omitted, :class:`PickUp` uses the configured fixed object-relative
    grasp when available, otherwise it selects one from the target affordance.
    An explicit tensor or late-bound
    :class:`~embodichain.lab.sim.atomic_skills.goals.SceneEntityPose` skips
    grasp sampling. Late-bound poses also declare the scene dependency used by
    closed-loop execution recovery.
    """

    object_pose: PoseGoalValue | None = None
    """Optional explicit object pose used for grasp planning.

    When omitted, :class:`PickUp` resolves the object's pose from the scene
    snapshot identified by :attr:`ObjectSemantics.entity_id`.  Supplying a
    tensor is useful for vectorized benchmark runs: use one ``(4, 4)`` pose
    for every environment or a ``(num_envs, 4, 4)`` tensor with one pose per
    environment.  No extra candidate dimension is introduced here; the
    environment batch itself represents the independent pose trials.

    A :class:`~embodichain.lab.sim.atomic_skills.goals.SceneEntityPose` can
    also be supplied when the pose should be resolved from another scene
    entity.  The explicit pose is only a planning input; it does not mutate
    the simulator object.
    """

    def __post_init__(self) -> None:
        ObjectSkillGoal.__post_init__(self)
        if self.object_pose is not None:
            validate_pose_goal(self.object_pose, "object_pose", allow_waypoints=False)
        if self.grasp_xpos is not None:
            validate_pose_goal(self.grasp_xpos, "grasp_xpos", allow_waypoints=False)


@dataclass(frozen=True, slots=True, eq=False)
class ContactGraspGoal:
    """Contact-only pickup at an observed TCP pose in the planning frame.

    Args:
        grasp_xpos: Explicit or late-bound grasp pose. The host supplies physical
            evidence that the target remains pinched during lift. The goal does
            not project a fixed object-to-tool relationship.
    """

    goal_kind: ClassVar[str] = "contact_grasp"
    grasp_xpos: PoseGoalValue

    def __post_init__(self) -> None:
        validate_pose_goal(self.grasp_xpos, "grasp_xpos", allow_waypoints=False)
        if isinstance(self.grasp_xpos, torch.Tensor) and not bool(
            torch.isfinite(self.grasp_xpos).all()
        ):
            raise ValueError("grasp_xpos must be finite.")


def _validate_single_se3(value: torch.Tensor, name: str) -> None:
    """Validate one finite, proper SE(3) transform."""
    validate_pose_goal(value, name, allow_waypoints=False)
    if value.shape != (4, 4) or not torch.isfinite(value).all():
        raise ValueError(f"{name} must be one finite 4x4 transform.")
    transform = value.to(dtype=torch.float64)
    if not torch.allclose(
        transform[3],
        transform.new_tensor((0.0, 0.0, 0.0, 1.0)),
        atol=1.0e-6,
        rtol=0.0,
    ):
        raise ValueError(f"{name} must have bottom row [0, 0, 0, 1].")
    rotation = transform[:3, :3]
    if not torch.allclose(
        rotation.T @ rotation,
        torch.eye(3, dtype=transform.dtype, device=transform.device),
        atol=1.0e-6,
        rtol=0.0,
    ) or not torch.isclose(
        torch.linalg.det(rotation),
        transform.new_tensor(1.0),
        atol=1.0e-6,
        rtol=0.0,
    ):
        raise ValueError(f"{name} must contain a proper SE(3) rotation.")


@dataclass(frozen=True, slots=True, eq=False)
class HandoverExchangeScreen:
    """A handover by the picking arm that follows the pickup.

    The handover moves the lifted object, in its current orientation, to the
    midpoint of the two arm roots, at least ``minimum_height`` high. After the
    release the source hand retraces its grasp approach by
    ``retreat_distance`` and then rises by ``lift_height``.

    Args:
        receiver_control_part: Arm control part that receives the object.
        minimum_height: Lowest exchange height of the object origin [m],
            shared or one per environment.
        retreat_distance: Distance the source hand retraces after release [m].
        lift_height: World-Z distance the source hand then rises [m].
        toward_arm_roots: The handover may move its exchange toward the arm
            roots (``HandOverOptions.exchange_toward_arm_roots``); a hold then
            needs to reach any of those exchanges.
    """

    receiver_control_part: str
    minimum_height: torch.Tensor
    retreat_distance: float
    lift_height: float
    toward_arm_roots: bool = False

    def __post_init__(self) -> None:
        if (
            type(self.receiver_control_part) is not str
            or not self.receiver_control_part
        ):
            raise ValueError("receiver_control_part must be a non-empty string.")
        height = torch.as_tensor(self.minimum_height, dtype=torch.float32)
        if height.ndim > 1 or not bool(torch.isfinite(height).all()):
            raise ValueError("minimum_height must be finite, shared or (B,).")
        object.__setattr__(self, "minimum_height", height.detach().clone())
        if not (
            isinstance(self.retreat_distance, (int, float))
            and not isinstance(self.retreat_distance, bool)
            and math.isfinite(self.retreat_distance)
            and self.retreat_distance >= 0.0
        ):
            raise ValueError("retreat_distance must be finite and non-negative.")
        if not (
            isinstance(self.lift_height, (int, float))
            and not isinstance(self.lift_height, bool)
            and math.isfinite(self.lift_height)
            and self.lift_height >= 0.0
        ):
            raise ValueError("lift_height must be finite and non-negative.")
        if type(self.toward_arm_roots) is not bool:
            raise TypeError("toward_arm_roots must be boolean.")


@dataclass(frozen=True, slots=True, eq=False)
class PickUpOptions(SkillOptions):
    """Per-invocation pickup behavior."""

    hand_interp_steps: int = 5
    """Number of waypoints for the gripper-close interpolation segment."""

    grasp_settle_steps: int = 0
    """Fully closed hold frames before lifting the end-effector."""

    pick_object_part: str = "center"
    """Name of the object part to pick up (used for grasp pose generation). Currently support [center | top | bottom]."""

    lift_height: float = 0.1
    """Height (m) to lift the end-effector after closing the gripper."""

    pre_grasp_distance: float = 0.15
    """Distance from pre-grasp to grasp along the final TCP +Z axis, in metres."""

    grasp_commit_fraction: float = 1.0
    """Approach fraction after which contact motion no longer invalidates grasp."""

    approach_direction: torch.Tensor = torch.tensor([0, 0, -1], dtype=torch.float32)
    """World direction requested for sampled TCP +Z, shared ``(3,)`` or per-row ``(B,3)``."""

    approach_alignment_max_angle: float | None = math.radians(
        DEFAULT_TCP_APPROACH_TOLERANCE_DEG
    )
    """Maximum sampled TCP +Z deviation in radians. Omission or None uses 20 degrees."""

    downstream_object_target_poses: tuple[PoseGoalValue, ...] = ()
    """Future object poses that must be reachable with the selected grasp."""

    obj_upright_direction: torch.Tensor | None = None
    """Optional object local direction used to choose the upright grasp rotation."""

    rotate_upright: float | None = None
    """Optional rotation (radians) about the grasp x-axis to apply after grasp selection."""

    grasp_frame_to_eef: torch.Tensor = torch.eye(4, dtype=torch.float32)
    """Canonical grasp-frame to robot end-effector SE(3) calibration."""

    fixed_object_to_eef: torch.Tensor | None = None
    """Optional object-frame to end-effector SE(3) grasp calibration.

    When no explicit goal grasp is supplied, this transform bypasses affordance
    sampling and the sampled-grasp orientation/calibration adjustments.
    """

    grasp_variant: str = "closest"
    """Symmetric TCP-roll variant to select after feasibility screening.

    With a paired physical label cache, ``"closest"`` selects a reachable,
    independently tested TCP within the grasp. The default preference is the
    smallest rotation from the current TCP, with joint travel breaking ties.
    Unpaired physical labels retain their tested TCP. Geometry-only services
    screen the original and mirrored candidates for kinematic feasibility.
    ``"original"`` and ``"mirrored"`` force one side and report an infeasible
    pickup when that side cannot pass the kinematic checks. Explicit goal
    grasps and ``fixed_object_to_eef`` bypass this sampled-grasp selection.
    """

    max_screened_labels: int | None = field(
        default=None, kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Limit screening to the first N ranked validated grasp labels per row.

    Each paired label counts once. Sampled candidates keep their full batch.
    """

    handover_exchange: HandoverExchangeScreen | None = field(
        default=None, kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Optional handover that follows; grasps it cannot complete are skipped.

    A grasp is kept only when the arm reaches the handover exchange holding
    the object with it and can then retrace its approach.
    """

    release_clearance: float | None = field(
        default=None, kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Optional gap [m] each pad of the fully open hand must leave the object.

    Validated labels whose contact width leaves less are skipped: opening the
    hand would not let go of the object, as when it is handed over.
    """

    approach_waypoints: int = field(
        default=0, kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Intermediate poses on the straight pre-grasp to grasp line.

    The motion policy plans through them in the same call, which keeps an
    open hand near that line instead of letting the approach sweep the target.
    ``0`` plans only the pre-grasp and grasp poses before closing. AxisAlign
    inherits the same approach.
    """

    reach_waypoints: int = field(
        default=0, kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Intermediate poses on the straight line from the start TCP pose to pre-grasp.

    The motion policy plans through them in the same call, which keeps an
    open hand near that line instead of letting a free-space reach sweep the
    target or its support. The line starts at the initial lift pose when
    ``initial_lift_height`` is set. ``0`` plans the pre-grasp pose directly.
    AxisAlign does not support it.
    """

    check_open_hand_reach: bool = field(
        default=False, kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Check the calibrated open hand against the target through pre-grasp.

    For native rigid-object pickup, a blocked reach fails that grasp and
    selection moves to the next label. After pre-grasp, the open hand must stay
    within one approach length plus pose tolerance of it. A hand that is not
    fully open finishes opening at its start pose, so it reaches with the
    checked shape. Insertion, closing and lift keep their normal contact
    semantics. Requires an object mesh and an open-hand model. The dynamic
    obstacle fallback is disabled.
    """

    lift_waypoints: int = field(
        default=0, kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Intermediate poses on the straight world +Z line from grasp to lift.

    The poses keep the grasp orientation and are planned in the same call as
    the lift, which keeps the closed hand rising vertically instead of letting
    a free-space lift drag the held object across the support. ``0`` plans only
    the grasp and lift poses. AxisAlign inherits the same lift. Grasp-candidate
    IK screening still checks only the endpoints, and an external nominal
    motion keeps its own path. ``cartesian_lift`` keyframes its own lift, so
    the two cannot be combined.
    """
    approach_along_grasp_axis: bool = True
    """Compatibility flag. The pre-grasp offset always follows the final TCP +Z."""

    cartesian_lift: bool = False
    """Preserve a straight world-Z lift with IK interpolation and native limits.

    Mutually exclusive with explicit ``MotionPolicy.phase_paths``.
    """

    initial_lift_height: float = field(default=0.0, kw_only=True)
    """Initial world-Z clearance (m) from the current TCP pose before approach."""

    prefer_least_joint_motion: bool = field(default=False, kw_only=True)
    """Rank the first ``least_motion_candidates`` reachable sampled grasps by the weighted
    joint travel of their pre-grasp and grasp IK solutions (sum of ``|dq| * w`` from the
    current arm configuration, or from the clearance waypoint after ``initial_lift_height``,
    to the pre-grasp and on to the grasp), ahead of the remaining reachable grasps, which
    keep the cache/cost order. By default, paired labels with a reachable side
    within 90 degrees of local-Z twist precede grasps requiring a larger twist.
    With ``grasp_variant="closest"`` the half-turn roll variant of each grasp is also chosen
    by this joint travel instead of the TCP rotation error. A ``fixed_object_to_eef`` grasp is
    replaced by its half-turn twin about the approach axis when that needs less joint travel and
    its pickup path is feasible; where the twin's full trajectory then fails to plan, the
    authored grasp is planned instead. Explicit goal grasps are unaffected."""

    prefer_least_joint_motion_within_pair: bool = field(default=False, kw_only=True)
    """Choose the side of a physically validated grasp pair by weighted joint travel.

    With ``grasp_variant="closest"``, compare the two reachable sides from
    the current arm posture through pre-grasp to grasp. The cache's grasp
    quality order is preserved unless ``prefer_least_joint_motion`` is enabled.
    """

    least_motion_candidates: int = field(default=32, kw_only=True)
    """Number of reachable grasp candidates compared by ``prefer_least_joint_motion``."""

    least_motion_tolerance: float = field(
        default=0.0, kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Weighted joint travel within which ``prefer_least_joint_motion`` counts candidate
    grasps as equal to the least, so the cache/cost order decides among them and only a
    grasp needing more travel ranks later. ``0`` ranks strictly by travel. A quarter
    turn (``pi / 2``) keeps the cache order unless a grasp needs another
    inverse-kinematics branch, which costs about half a turn."""

    least_motion_through_transport: bool = field(
        default=False, kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Measure the travel ranked by ``prefer_least_joint_motion`` on through the lift and
    each ``downstream_object_target_poses`` pose, solved as the pickup screen solves
    them. A grasp that swings the transport into another inverse-kinematics branch then
    ranks after the others, although its own approach is short."""

    joint_motion_weights: tuple[float, ...] = field(default=(), kw_only=True)
    """Per-arm-joint weights of the joint-travel cost; empty weighs every joint 1."""

    approach_tilts: tuple[float, ...] = field(
        default=(), kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Outward tilt angles (rad) of the approach direction to consider as well.

    A short arm cannot reach far objects with a vertical gripper. Each angle
    rotates the approach direction outward, toward the horizontal direction
    from the arm base to the object, and repeats grasp sampling and the
    reachability screen (pre-grasp, grasp, lift and downstream targets). Each
    row uses the direction that leaves the most reachable grasp candidates;
    ``approach_direction`` wins ties, then the smaller angle. Explicit goal
    grasps and ``fixed_object_to_eef`` bypass sampling and therefore this
    option.
    """

    approach_waypoint_spacing: float | None = field(
        default=None, kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Maximum spacing (m) on the final pre-grasp line. Combines with the minimum waypoint count."""

    screen_downstream_approach: bool = field(
        default=False, kw_only=True, metadata={"omit_default_from_provenance": True}
    )
    """Retry downstream IK from neighboring seeds for an approach and target pair.

    A fixed-orientation insertion must stay on a continuous joint branch.
    """

    @property
    def approach_intervals(self) -> int:
        """Number of intervals from pre-grasp to grasp for the configured distance."""
        count = self.approach_waypoints + 1
        if self.approach_waypoint_spacing is None:
            return count
        return max(
            count, math.ceil(self.pre_grasp_distance / self.approach_waypoint_spacing)
        )

    def __post_init__(self) -> None:
        for name in (
            "prefer_least_joint_motion",
            "prefer_least_joint_motion_within_pair",
            "least_motion_through_transport",
            "check_open_hand_reach",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean.")
        if (
            type(self.least_motion_candidates) is not int
            or self.least_motion_candidates < 1
        ):
            raise ValueError("least_motion_candidates must be a positive integer.")
        if (
            isinstance(self.least_motion_tolerance, bool)
            or not isinstance(self.least_motion_tolerance, (int, float))
            or not math.isfinite(self.least_motion_tolerance)
            or self.least_motion_tolerance < 0.0
        ):
            raise ValueError("least_motion_tolerance must be finite and non-negative.")
        object.__setattr__(
            self, "joint_motion_weights", tuple(self.joint_motion_weights)
        )
        if any(
            isinstance(w, bool)
            or not isinstance(w, (int, float))
            or not math.isfinite(w)
            or w < 0.0
            for w in self.joint_motion_weights
        ):
            raise ValueError("joint_motion_weights must be finite and non-negative.")
        if (
            isinstance(self.initial_lift_height, bool)
            or not isinstance(self.initial_lift_height, (int, float))
            or not math.isfinite(self.initial_lift_height)
            or self.initial_lift_height < 0.0
        ):
            raise ValueError("initial_lift_height must be finite and non-negative.")
        if self.hand_interp_steps < 1:
            raise ValueError("hand_interp_steps must be at least 1.")
        if type(self.grasp_settle_steps) is not int or self.grasp_settle_steps < 0:
            raise ValueError("grasp_settle_steps must be a non-negative integer.")
        if not isinstance(self.grasp_variant, str) or self.grasp_variant not in {
            "closest",
            "original",
            "mirrored",
        }:
            raise ValueError(
                "grasp_variant must be one of 'closest', 'original', or 'mirrored'."
            )
        if not isinstance(self.pick_object_part, str) or not self.pick_object_part:
            raise ValueError("pick_object_part must be a non-empty string.")
        if self.lift_height < 0.0:
            raise ValueError("lift_height must be non-negative.")
        if self.pre_grasp_distance < 0.0:
            raise ValueError("pre_grasp_distance must be non-negative.")
        if self.check_open_hand_reach and not 0 < self.pre_grasp_distance < math.inf:
            raise ValueError(
                "check_open_hand_reach requires a positive pre_grasp_distance."
            )
        if isinstance(self.grasp_commit_fraction, bool) or not isinstance(
            self.grasp_commit_fraction, (int, float)
        ):
            raise TypeError("grasp_commit_fraction must be a real number.")
        if not 0.0 < self.grasp_commit_fraction <= 1.0:
            raise ValueError("grasp_commit_fraction must be in (0, 1].")
        if (
            not isinstance(self.approach_direction, torch.Tensor)
            or self.approach_direction.ndim not in (1, 2)
            or self.approach_direction.shape[-1] != 3
            or not self.approach_direction.numel()
        ):
            raise ValueError("approach_direction must have shape (3,) or (B,3).")
        if not torch.isfinite(self.approach_direction).all():
            raise ValueError("approach_direction must contain finite values.")
        if (
            torch.linalg.vector_norm(self.approach_direction.float(), dim=-1) <= 1.0e-6
        ).any():
            raise ValueError("approach_direction rows must be non-zero.")
        if self.approach_waypoint_spacing is not None and not (
            isinstance(self.approach_waypoint_spacing, (int, float))
            and not isinstance(self.approach_waypoint_spacing, bool)
            and math.isfinite(self.approach_waypoint_spacing)
            and self.approach_waypoint_spacing > 0
        ):
            raise ValueError("approach_waypoint_spacing must be finite and positive.")
        if not isinstance(self.approach_tilts, tuple) or any(
            isinstance(angle, bool)
            or not isinstance(angle, (int, float))
            or not 0.0 < angle < math.pi / 2
            for angle in self.approach_tilts
        ):
            raise ValueError("approach_tilts must be a tuple of angles in (0, pi / 2).")
        if self.approach_alignment_max_angle is None:
            object.__setattr__(
                self,
                "approach_alignment_max_angle",
                math.radians(DEFAULT_TCP_APPROACH_TOLERANCE_DEG),
            )
        elif not 0.0 <= self.approach_alignment_max_angle <= math.pi / 2:
            raise ValueError("approach_alignment_max_angle must be in [0, pi / 2].")
        if self.obj_upright_direction is not None and (
            self.obj_upright_direction.shape != (3,)
            or not torch.isfinite(self.obj_upright_direction).all()
        ):
            raise ValueError("obj_upright_direction must be a finite (3,) tensor.")
        _validate_single_se3(self.grasp_frame_to_eef, "grasp_frame_to_eef")
        if type(self.cartesian_lift) is not bool:
            raise TypeError("cartesian_lift must be boolean.")
        if type(self.screen_downstream_approach) is not bool:
            raise TypeError("screen_downstream_approach must be boolean.")
        if type(self.approach_along_grasp_axis) is not bool:
            raise TypeError("approach_along_grasp_axis must be boolean.")
        if self.handover_exchange is not None and (
            type(self.handover_exchange) is not HandoverExchangeScreen
        ):
            raise TypeError("handover_exchange must be a HandoverExchangeScreen.")
        if self.release_clearance is not None and not (
            isinstance(self.release_clearance, (int, float))
            and not isinstance(self.release_clearance, bool)
            and math.isfinite(self.release_clearance)
            and self.release_clearance >= 0.0
        ):
            raise ValueError("release_clearance must be finite and non-negative.")
        if self.max_screened_labels is not None and (
            type(self.max_screened_labels) is not int or self.max_screened_labels < 1
        ):
            raise ValueError("max_screened_labels must be a positive integer or None.")
        if type(self.approach_waypoints) is not int or self.approach_waypoints < 0:
            raise ValueError("approach_waypoints must be a non-negative integer.")
        if type(self.reach_waypoints) is not int or self.reach_waypoints < 0:
            raise ValueError("reach_waypoints must be a non-negative integer.")
        if type(self.lift_waypoints) is not int or self.lift_waypoints < 0:
            raise ValueError("lift_waypoints must be a non-negative integer.")
        if self.cartesian_lift and self.lift_waypoints:
            raise ValueError("cartesian_lift already keyframes its own lift.")
        if self.fixed_object_to_eef is not None:
            _validate_single_se3(self.fixed_object_to_eef, "fixed_object_to_eef")
        object.__setattr__(self, "approach_direction", self.approach_direction.clone())
        object.__setattr__(
            self,
            "grasp_frame_to_eef",
            self.grasp_frame_to_eef.clone(),
        )
        if self.fixed_object_to_eef is not None:
            object.__setattr__(
                self,
                "fixed_object_to_eef",
                self.fixed_object_to_eef.clone(),
            )
        downstream_targets: list[PoseGoalValue] = []
        for index, value in enumerate(self.downstream_object_target_poses):
            validate_pose_goal(
                value,
                f"downstream_object_target_poses[{index}]",
                allow_waypoints=False,
            )
            downstream_targets.append(
                value.clone() if isinstance(value, torch.Tensor) else value.snapshot()
            )
        object.__setattr__(
            self,
            "downstream_object_target_poses",
            tuple(downstream_targets),
        )
        if self.obj_upright_direction is not None:
            object.__setattr__(
                self, "obj_upright_direction", self.obj_upright_direction.clone()
            )


class PickUp(
    AtomicSkill[GraspGoal | ContactGraspGoal | ContactPickUpGoal, PickUpOptions]
):
    """Approach a grasp pose, close the gripper, lift."""

    skill_id: ClassVar[str] = "pick_up"
    GoalType: ClassVar[tuple[type, ...]] = (
        GraspGoal,
        ContactGraspGoal,
        ContactPickUpGoal,
    )
    OptionsType: ClassVar[type] = PickUpOptions
    binding_contract: ClassVar[SkillBindingContract] = SkillBindingContract(
        slots=(
            make_manipulation_slot(
                "primary",
                motion_capabilities=frozenset(
                    {
                        BATCH_INVERSE_KINEMATICS_CAPABILITY,
                        CARTESIAN_POSE_CAPABILITY,
                        FORWARD_KINEMATICS_CAPABILITY,
                    }
                ),
                grasp_commands={
                    OPEN_COMMAND: JointPositionCommand,
                    GRASP_COMMAND: JointPositionCommand,
                },
            ),
        ),
    )

    def continue_plan(
        self,
        request: ResolvedSkillRequest,
        context: PlanningContext,
        plan: SkillPlan,
        active_mask: torch.Tensor,
    ) -> PlanContinuationResult:
        return _continue_contact_phase(self, request, context, plan, active_mask)

    def on_plan_installed(
        self, request: ResolvedSkillRequest, context: PlanningContext, plan: SkillPlan
    ) -> None:
        _begin_contact_phase(self, request, context, plan)

    def _scene_dependencies(
        self,
        request: ResolvedSkillRequest[
            GraspGoal | ContactGraspGoal | ContactPickUpGoal, PickUpOptions
        ],
    ) -> tuple[str, ...]:
        """Monitor the acquired object and late-bound downstream targets."""
        dependencies = set(super()._scene_dependencies(request))
        if isinstance(request.goal, (ContactGraspGoal, ContactPickUpGoal)):
            return tuple(sorted(dependencies))
        entity_id = request.goal.semantics.entity_id
        # An explicit object pose is a scene-independent planning input.  Do
        # not retain the semantic entity as a dynamic dependency in that
        # mode: callers may intentionally plan a synthetic/frozen object pose
        # (for example, a vectorized benchmark pose batch).  The semantic
        # object ID remains required for the held-object identity contract;
        # only its live pose is bypassed.  The legacy path
        # still tracks the semantic entity because its pose is read from the
        # live scene snapshot.
        if entity_id is not None and request.goal.object_pose is None:
            dependencies.add(entity_id)
        return tuple(sorted(dependencies))

    def _prepare_request(
        self,
        request: ResolvedSkillRequest,
        context: PlanningContext,
    ) -> ResolvedSkillRequest:
        if request.skill_options.check_open_hand_reach:
            request = replace(
                request,
                motion_policy=replace(
                    request.motion_policy, dynamic_obstacle_fallback=False
                ),
            )
        return super()._prepare_request(request, context)

    def _get_full_pickup_trajectory(
        self,
        grasp_xpos: torch.Tensor,
        start_arm_qpos: torch.Tensor,
        last_qpos: torch.Tensor,
        motion_policy: MotionPolicy,
        options: PickUpOptions,
        manipulator: JointPositionTarget,
        end_effector: JointPositionTarget,
        hand_open_qpos: torch.Tensor,
        hand_grasp_qpos: torch.Tensor,
        interpolation_dt: float,
        *,
        contact_grasp: bool = False,
        env_ids: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
        if options.cartesian_lift and motion_policy.phase_paths:
            raise ValueError("cartesian_lift and phase_paths are mutually exclusive.")
        pre_grasp_xpos = pre_grasp_pose(grasp_xpos, options.pre_grasp_distance)

        if contact_grasp and motion_policy.phase_paths:
            raise ValueError(
                "Contact pickup uses its fixed Cartesian grid, without phase_paths."
            )
        if contact_grasp and motion_policy.strategy == "ik_interp":

            def sampled_move(
                start_full: torch.Tensor, target_pose: torch.Tensor, sample_count: int
            ) -> tuple[torch.Tensor, torch.Tensor]:
                arm_ids = list(manipulator.joint_ids)
                start_pose = self.robot.compute_fk(
                    start_full[:, arm_ids],
                    name=manipulator.control_part,
                    to_matrix=True,
                    **(
                        {"env_ids": self.planning_services.env_ids}
                        if self.planning_services.env_ids is not None
                        else {}
                    ),
                )
                poses = interpolate_xpos_batched(start_pose, target_pose, sample_count)[
                    :, 1:
                ]
                if active_mask is not None:
                    mask, sampled = plan_named_arm_trajectory(
                        self.motion_generator,
                        manipulator.control_part,
                        start_full[:, arm_ids],
                        poses,
                        sample_count,
                        motion_policy,
                        interpolation_dt,
                        active_mask=active_mask,
                        cartesian_linear=True,
                    )
                    return mask, sampled
                result = self.motion_generator.generate(
                    build_pose_plan_states(poses),
                    options=replace(
                        motion_policy, sample_count=sample_count
                    ).to_motion_gen_options(
                        start_qpos=start_full[:, arm_ids],
                        control_part=manipulator.control_part,
                        interpolation_dt=interpolation_dt,
                        cartesian_linear=True,
                    ),
                )
                valid, trajectory = to_full_robot_trajectory(
                    result,
                    base_qpos=start_full,
                    joint_ids=arm_ids,
                    env_ids=env_ids,
                    control_dt=interpolation_dt,
                )
                return valid, trajectory.positions[:, :, arm_ids]

            approach_start = last_qpos
            prefix = None
            prefix_valid = torch.ones(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            if options.initial_lift_height > 0.0:
                start_xpos = self.robot.compute_fk(
                    qpos=start_arm_qpos,
                    name=manipulator.control_part,
                    to_matrix=True,
                    **(
                        {"env_ids": self.planning_services.env_ids}
                        if self.planning_services.env_ids is not None
                        else {}
                    ),
                )
                initial_lift = translate_pose_world(
                    start_xpos,
                    start_xpos.new_tensor([0.0, 0.0, options.initial_lift_height]),
                )
                prefix_valid, prefix = sampled_move(
                    approach_start, initial_lift, motion_policy.sample_count
                )
                approach_start = last_qpos.clone()
                approach_start[:, list(manipulator.joint_ids)] = prefix[:, -1]
            if options.pre_grasp_distance > 0:
                pre_grasp_valid, pre_grasp = sampled_move(
                    approach_start, pre_grasp_xpos, motion_policy.sample_count
                )
                prefix_valid &= pre_grasp_valid
                prefix = (
                    pre_grasp
                    if prefix is None
                    else torch.cat((prefix, pre_grasp), dim=1)
                )
                approach_start = last_qpos.clone()
                approach_start[:, list(manipulator.joint_ids)] = prefix[:, -1]
            is_success, approach_arm = sampled_move(
                approach_start, grasp_xpos, motion_policy.sample_count
            )
            if prefix is not None:
                approach_arm = torch.cat((prefix, approach_arm), dim=1)
            lift_start_qpos = last_qpos.clone()
            lift_start_qpos[:, list(manipulator.joint_ids)] = approach_arm[:, -1]
            lift_start_qpos[:, list(end_effector.joint_ids)] = hand_grasp_qpos
            lift_xpos = translate_pose_world(
                grasp_xpos, grasp_xpos.new_tensor([0, 0, options.lift_height])
            )
            lift_samples = max(
                2,
                math.ceil(options.lift_height / motion_policy.interpolate_position_step)
                + 1,
            )
            lift_success, lift_arm = sampled_move(
                lift_start_qpos, lift_xpos, lift_samples
            )
            is_success = prefix_valid & is_success & lift_success
            n_approach, n_close, n_lift = (
                approach_arm.shape[1],
                options.hand_interp_steps,
                lift_arm.shape[1],
            )
            grasp_arm_qpos = approach_arm[:, -1]
        else:
            n_approach, n_close, n_lift = split_three_segments(
                motion_policy.sample_count,
                options.hand_interp_steps,
                first_segment_name="approach",
                third_segment_name="lift",
            )

            lift_xpos = translate_pose_world(
                grasp_xpos,
                torch.tensor([0, 0, 1], device=self.device) * options.lift_height,
            )
            motion_options = motion_policy.to_motion_gen_options(
                start_qpos=start_arm_qpos,
                control_part=manipulator.control_part,
                sample_count=n_approach + n_lift,
                interpolation_dt=interpolation_dt,
            )
            if motion_policy.strategy == "motion_gen":
                # Keep the native combined path for the pose-based split. The
                # motion generator resolves backend defaults when no explicit
                # planner options were supplied.
                motion_options.sample_count = None
            waypoints = []
            phase_names = []
            if options.initial_lift_height > 0.0 or options.reach_waypoints:
                reach_start = self.robot.compute_fk(
                    qpos=start_arm_qpos,
                    name=manipulator.control_part,
                    to_matrix=True,
                    **(
                        {"env_ids": self.planning_services.env_ids}
                        if self.planning_services.env_ids is not None
                        else {}
                    ),
                ).to(pre_grasp_xpos)
                if options.initial_lift_height > 0.0:
                    reach_start = translate_pose_world(
                        reach_start,
                        reach_start.new_tensor([0.0, 0.0, options.initial_lift_height]),
                    )
                    waypoints.append(reach_start)
                    phase_names.append("initial_lift")
                if options.reach_waypoints:
                    waypoints.extend(
                        pose_line_keyframes(
                            reach_start,
                            pre_grasp_xpos,
                            n_waypoints=options.reach_waypoints + 1,
                        )[:, :-1].unbind(1)
                    )
                    phase_names.extend(["pre_grasp"] * options.reach_waypoints)
            waypoints.append(pre_grasp_xpos)
            phase_names.append("pre_grasp")
            if options.approach_intervals > 1:
                waypoints.extend(
                    axis_translation_keyframes(
                        pre_grasp_xpos,
                        grasp_xpos,
                        grasp_xpos[:, :3, 2],
                        n_waypoints=options.approach_intervals,
                    )[:, :-1].unbind(1)
                )
                phase_names.extend(["grasp"] * (options.approach_intervals - 1))
            waypoints.append(grasp_xpos)
            phase_names.append("grasp")
            grasp_index = len(waypoints) - 1
            if options.lift_waypoints:
                waypoints.extend(
                    axis_translation_keyframes(
                        grasp_xpos,
                        lift_xpos,
                        grasp_xpos.new_tensor([0.0, 0.0, 1.0]),
                        n_waypoints=options.lift_waypoints + 1,
                    )[:, :-1].unbind(1)
                )
                phase_names.extend(["lift"] * options.lift_waypoints)
            waypoints.append(lift_xpos)
            phase_names.append("lift")

            if any(name in motion_policy.phase_paths for name in phase_names):
                motion_options.waypoint_modes = tuple(
                    motion_policy.phase_paths.get(name, "joint") for name in phase_names
                )

            if options.cartesian_lift:
                if motion_policy.strategy != "ik_interp":
                    raise ValueError("cartesian_lift requires strategy='ik_interp'.")
                if motion_policy.interpolation_mode == "adaptive":
                    n_approach = max(n_approach, len(waypoints))
                approach_success, approach_arm = plan_named_arm_trajectory(
                    self.motion_generator,
                    manipulator.control_part,
                    start_arm_qpos,
                    torch.stack(waypoints[:-1], dim=1),
                    n_approach,
                    motion_policy,
                    interpolation_dt,
                )
                if n_lift < 2:
                    raise ValueError(
                        "cartesian_lift requires at least two lift samples."
                    )
                lift_targets = axis_translation_keyframes(
                    grasp_xpos,
                    lift_xpos,
                    grasp_xpos.new_tensor([0.0, 0.0, 1.0]),
                    n_waypoints=n_lift - 1,
                )
                if bool(approach_success.any()):
                    lift_success, lift_arm = plan_named_arm_trajectory(
                        self.motion_generator,
                        manipulator.control_part,
                        approach_arm[:, -1],
                        lift_targets,
                        n_lift,
                        motion_policy,
                        interpolation_dt,
                        active_mask=approach_success,
                        cartesian_linear=True,
                    )
                else:
                    lift_arm = approach_arm[:, -1:].expand(-1, n_lift, -1).clone()
                    lift_success = approach_success.clone()
                is_success = approach_success & lift_success
            else:
                motion_result = self.motion_generator.generate(
                    build_pose_plan_states(torch.stack(waypoints, dim=1)),
                    options=motion_options,
                )
                assert isinstance(motion_result.success, torch.Tensor)
                if options.check_open_hand_reach and not motion_result.success.any():
                    # Without the dynamic obstacle fallback a candidate may
                    # have no path. Keep a failed hold so the existing
                    # selection loop can try another label.
                    lengths = {
                        "approach": n_approach,
                        "close": n_close + options.grasp_settle_steps,
                        "lift": n_lift,
                    }
                    hold = last_qpos[:, None].expand(-1, sum(lengths.values()), -1)
                    return motion_result.success, hold.clone(), lengths
                assert motion_result.positions is not None
                assert motion_result.dt is not None
                approach_arm, lift_arm = split_joint_trajectory_at_pose(
                    motion_result.positions,
                    grasp_xpos,
                    robot=self.robot,
                    control_part=manipulator.control_part,
                    first_sample_count=n_approach,
                    second_sample_count=n_lift,
                    dt=motion_result.dt,
                    control_dt=interpolation_dt,
                    arrival_indices=motion_result.waypoint_indices,
                    split_target_index=grasp_index,
                    success=motion_result.success,
                    env_ids=self.planning_services.env_ids,
                )
                is_success = motion_result.success
            n_approach = approach_arm.shape[1]
            n_lift = lift_arm.shape[1]
            grasp_arm_qpos = approach_arm[:, -1, :]

        if contact_grasp:
            # Keep endpoint-weighted contact commands on their original grid.
            weights = (
                torch.linspace(
                    0, 1, n_close, device=self.device, dtype=hand_open_qpos.dtype
                )
                if n_close > 1
                else torch.ones(1, device=self.device, dtype=hand_open_qpos.dtype)
            )[None, :, None]
            hand_close_path = (
                hand_open_qpos[:, None] * (1 - weights)
                + hand_grasp_qpos[:, None] * weights
            )
        else:
            hand_close_path = interpolate_hand_qpos(
                hand_open_qpos, hand_grasp_qpos, n_waypoints=n_close
            )
        n_settle = options.grasp_settle_steps
        close_start = n_approach
        settle_start = close_start + n_close
        lift_start = settle_start + n_settle
        full = torch.empty(
            (
                self.num_envs,
                lift_start + n_lift,
                self.robot_dof,
            ),
            dtype=torch.float32,
            device=self.device,
        )
        full[:, :, :] = last_qpos.unsqueeze(1)
        arm_joint_ids = list(manipulator.joint_ids)
        hand_joint_ids = list(end_effector.joint_ids)
        approach_hand = interpolate_hand_qpos(
            last_qpos[:, hand_joint_ids],
            hand_open_qpos,
            n_waypoints=n_approach,
        )
        full[:, :n_approach, arm_joint_ids] = approach_arm
        full[:, :n_approach, hand_joint_ids] = (
            hand_open_qpos.unsqueeze(1) if contact_grasp else approach_hand
        )
        full[:, close_start:settle_start, arm_joint_ids] = grasp_arm_qpos.unsqueeze(1)
        full[:, close_start:settle_start, hand_joint_ids] = hand_close_path
        if n_settle:
            full[:, settle_start:lift_start, arm_joint_ids] = grasp_arm_qpos.unsqueeze(
                1
            )
            full[:, settle_start:lift_start, hand_joint_ids] = (
                hand_grasp_qpos.unsqueeze(1)
            )
        full[:, lift_start:, arm_joint_ids] = lift_arm
        full[:, lift_start:, hand_joint_ids] = hand_grasp_qpos.unsqueeze(1)
        if options.check_open_hand_reach:
            # Match the physical shape we checked. Finish any residual opening
            # at the current arm pose before moving into the target's vicinity.
            full[:, :n_approach, hand_joint_ids] = hand_open_qpos[:, None]
            hand_start = last_qpos[:, hand_joint_ids]
            if not torch.equal(hand_start, hand_open_qpos):
                count = hand_motion_steps(
                    self.robot,
                    hand_joint_ids,
                    hand_start,
                    hand_open_qpos,
                    2,
                    interpolation_dt,
                    sample_count=motion_policy.sample_count,
                )
                opening = last_qpos[:, None].expand(-1, count, -1).clone()
                opening[:, :, hand_joint_ids] = interpolate_hand_qpos(
                    hand_start, hand_open_qpos, n_waypoints=count
                )
                full = torch.cat((opening, full), dim=1)
                n_approach += count
        return (
            is_success,
            full,
            {
                "approach": n_approach,
                "close": n_close + n_settle,
                "lift": n_lift,
            },
        )

    def _plan(
        self,
        request: ResolvedSkillRequest[
            GraspGoal | ContactGraspGoal | ContactPickUpGoal, PickUpOptions
        ],
        context: PlanningContext,
    ) -> SkillPlan:
        """Plan approach, close, and lift segments without committing attachment."""
        target = self.require_goal(request)
        if request.skill_options.check_open_hand_reach and not isinstance(
            target, GraspGoal
        ):
            raise ValueError("check_open_hand_reach requires rigid-object pickup.")
        if isinstance(target, ContactPickUpGoal):
            self._validate_contact_options(request.skill_options)
            return _plan_contact_phase(self, request, context)
        if isinstance(target, ContactGraspGoal):
            self._validate_contact_goal(request, context)
        options = replace(
            request.skill_options,
            downstream_object_target_poses=tuple(
                resolve_pose_goal(
                    downstream_target,
                    context,
                    name=f"downstream_object_target_poses[{index}]",
                )
                for index, downstream_target in enumerate(
                    request.skill_options.downstream_object_target_poses
                )
            ),
        )
        approach_direction = options.approach_direction.to(
            device=self.device, dtype=torch.float32
        )
        if (
            approach_direction.ndim == 2
            and approach_direction.shape[0] != self.num_envs
        ):
            raise ValueError("approach_direction must match the planning batch.")
        approach_direction = approach_direction / torch.linalg.vector_norm(
            approach_direction, dim=-1, keepdim=True
        )
        binding = request.binding
        motion = binding.endpoint("primary", "motion")
        grasp = binding.endpoint("primary", "grasp")
        manipulator = motion.require_target(JointPositionTarget)
        end_effector = grasp.require_target(JointPositionTarget)
        require_shared_task_state_key(
            motion,
            grasp,
            participant="PickUp primary participant",
        )
        hand_open_qpos, hand_grasp_qpos = grasp_commands(
            grasp,
            num_envs=context.batch_size,
            device=self.device,
            dtype=context.robot.qpos.dtype,
        )
        # A hand slower than the requested close keeps moving into the lift.
        options = replace(
            options,
            hand_interp_steps=hand_motion_steps(
                self.robot,
                end_effector.joint_ids,
                hand_open_qpos,
                hand_grasp_qpos,
                options.hand_interp_steps,
                context.control_dt,
                sample_count=request.motion_policy.sample_count,
            ),
        )
        state = context
        start_arm_qpos = arm_qpos_from_state(state, list(manipulator.joint_ids))

        checked_trajectory = None
        checked_poses = None
        checked_direction = None
        # The obstacles each row of the checked trajectory was planned without.
        checked_left_out: dict[str, torch.Tensor] = {}
        reach = None
        if options.check_open_hand_reach:
            from ._pickup_reach import _OpenHandReach

            reach = _OpenHandReach(
                target.semantics.affordance,
                self.planning_services.grasp_pose_generator(end_effector.target_id),
                hand_open_qpos,
                hand_grasp_qpos,
            )

        def pickup_trajectory(
            poses: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
            success, full, lengths = self._get_full_pickup_trajectory(
                poses,
                start_arm_qpos,
                state.last_qpos,
                request.motion_policy,
                options,
                manipulator,
                end_effector,
                hand_open_qpos,
                hand_grasp_qpos,
                context.require_control_dt(),
                contact_grasp=isinstance(target, ContactGraspGoal),
                env_ids=context.env_ids,
            )
            if reach is None or not success.any():
                return success, full, lengths
            pre = pre_grasp_pose(poses, options.pre_grasp_distance)
            object_cpu = object_pose.detach().cpu().double().numpy()
            pre_cpu = pre.detach().cpu().double().numpy()

            # The open hand must clear the target until pre-grasp. A blocked
            # row fails here and selection moves to the next qualified label.
            arm = full[:, : lengths["approach"], list(manipulator.joint_ids)]
            tcp = (
                self.robot.compute_batch_fk(
                    qpos=arm,
                    name=manipulator.control_part,
                    to_matrix=True,
                    env_ids=context.env_ids,
                )
                .detach()
                .cpu()
                .double()
                .numpy()
            )
            clear = success.new_tensor(
                [
                    ok
                    and reach.clear(
                        tcp[i], object_cpu[i], pre_cpu[i], options.pre_grasp_distance
                    )
                    for i, ok in enumerate(success.tolist())
                ]
            )
            return clear, full, lengths

        sampling = context.affordance_sampling
        check_path = sampling.check_grasp_approach if sampling is not None else None

        def check_selection_along(
            direction: torch.Tensor,
        ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
            """Check selected grasps along one approach direction."""

            def check_selection(
                poses: torch.Tensor, active: torch.Tensor
            ) -> torch.Tensor:
                nonlocal checked_trajectory, checked_poses, checked_direction
                nonlocal checked_left_out
                # A retry for another row can produce a different IK solution.
                # Keep a row's accepted commands when its exact grasp is
                # selected again along the same approach direction.
                keep = torch.zeros_like(active)
                scope = context.planning_mask
                if checked_trajectory is not None and checked_direction is direction:
                    settled = checked_trajectory[0]
                    if scope is not None:
                        settled = settled | ~scope
                    keep = active & settled & (checked_poses == poses).all((-2, -1))
                    if torch.equal(keep, active):
                        return keep
                # A grasp the check rejects is discarded with its plan, so what
                # that plan left out stays with its rows.
                with _collect_candidate_left_out_obstacles() as planned_without:
                    success, full, lengths = pickup_trajectory(poses)
                selected = active & ~keep & success.reshape_as(active)
                clear = selected.clone()
                if scope is not None:
                    selected = selected & scope
                # Without an approach check the planned trajectory decides.
                if check_path is not None and selected.any():
                    clear[selected] = check_path(
                        context.env_ids[selected], full[selected, : lengths["approach"]]
                    )
                left_out = _left_out_rows(planned_without, clear)
                if checked_trajectory is not None and keep.any():
                    clear = torch.where(keep, checked_trajectory[0], clear)
                    full, lengths = merge_grasp_trajectories(
                        (full, lengths), checked_trajectory[1:], keep
                    )
                    left_out = _merge_left_out_rows(left_out, checked_left_out, keep)
                checked_left_out = left_out
                checked_poses = poses
                checked_direction = direction
                checked_trajectory = (clear, full, lengths)
                # The native result remains authoritative for every row. Only
                # in-scope failures may drive selection of another physical label.
                return clear if scope is None else clear | ~scope

            return check_selection

        # The fixed grasp a half-turn twin replaced, to plan where the twin fails.
        authored_grasp: torch.Tensor | None = None

        # The kinematic screen ignores the collision world, so the planner may
        # still reject the selected grasp. Plan the selection and let a grasp
        # the planner rejects give way to the next reachable label.

        if isinstance(target, ContactGraspGoal):
            object_pose = None
            affordance_sample = None
            grasp_xpos = resolve_pose_target(
                resolve_pose_goal(target.grasp_xpos, context, name="grasp_xpos"),
                num_envs=self.num_envs,
                device=self.device,
            )
            is_success = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            sem = target.semantics
            if target.object_pose is None:
                object_pose = _resolve_object_pose(
                    sem,
                    context,
                    name="pickup_object_pose",
                )
            else:
                object_pose = resolve_pose_target(
                    resolve_pose_goal(
                        target.object_pose,
                        context,
                        name="object_pose",
                    ),
                    num_envs=self.num_envs,
                    device=self.device,
                )
            if (
                target.grasp_xpos is None
                and options.fixed_object_to_eef is None
                and not isinstance(sem.affordance, AntipodalAffordance)
            ):
                raise ValueError(
                    "PickUp requires an AntipodalAffordance when neither grasp_xpos "
                    "nor fixed_object_to_eef is set."
                )
            affordance_sample: AffordanceSample | None = None
            if target.grasp_xpos is None:
                if options.fixed_object_to_eef is None:
                    (
                        affordance_sample,
                        approach_direction,
                    ) = self._resolve_grasp_pose_with_tilts(
                        sem,
                        object_pose,
                        start_arm_qpos,
                        manipulator,
                        end_effector.target_id,
                        options,
                        approach_direction,
                        context,
                        hand_commands=(hand_open_qpos, hand_grasp_qpos),
                        check_selection_along=check_selection_along,
                        sample_key=(request.invocation_id or self.skill_id) + ":grasp",
                        # A checked nominal selection screens a wider label
                        # pool than the single label it used to; tilts still
                        # replace only a direction without a grasp there.
                        compare_reachable_counts=(
                            check_path is not None
                            or (sampling is not None and sampling.enabled)
                        ),
                    )
                    if options.approach_tilts:
                        # The last selection check may belong to another
                        # direction; plan the chosen rows again.
                        checked_trajectory = None
                    is_success = affordance_sample.success
                    grasp_xpos = affordance_sample.poses
                else:
                    object_to_eef = options.fixed_object_to_eef.to(
                        device=self.device,
                        dtype=object_pose.dtype,
                    )
                    grasp_xpos = torch.matmul(object_pose, object_to_eef)
                    if options.prefer_least_joint_motion:
                        authored_grasp = grasp_xpos
                        grasp_xpos = self._least_motion_fixed_grasp(
                            grasp_xpos,
                            object_pose,
                            start_arm_qpos,
                            manipulator,
                            options,
                        )
                    is_success = torch.ones(
                        self.num_envs,
                        dtype=torch.bool,
                        device=self.device,
                    )
            else:
                grasp_xpos = resolve_pose_target(
                    resolve_pose_goal(target.grasp_xpos, context, name="grasp_xpos"),
                    num_envs=self.num_envs,
                    device=self.device,
                )
                if options.rotate_upright is not None:
                    grasp_xpos = self._upright_adjusted_grasp_poses(
                        grasp_xpos,
                        object_pose,
                        options,
                    )
                is_success = torch.ones(
                    self.num_envs, dtype=torch.bool, device=self.device
                )
        grasp_success = normalize_success_mask(
            is_success,
            num_envs=self.num_envs,
            device=self.device,
            name="Grasp-pose success",
        )
        if not grasp_success.any():
            logger.log_warning("PickUp failed to resolve a grasp pose.")
            return self.failed_plan(
                request, context, message="Failed to resolve a grasp pose."
            )

        # Only the plans kept for a row note what they were computed without.
        if checked_trajectory is not None:
            trajectory_success, full, segment_lengths = checked_trajectory
            planned_without = checked_left_out
        elif affordance_sample is not None:
            with _collect_candidate_left_out_obstacles() as planned_without:
                affordance_sample, trajectory_success, full, segment_lengths = (
                    plan_grasp_trajectory(
                        affordance_sample,
                        pickup_trajectory,
                        active=context.planning_mask,
                    )
                )
            grasp_xpos = affordance_sample.poses
            if options.approach_tilts and check_path is not None:
                # Tilted rows are planned again after their selection check, so
                # the trajectory to execute must pass the host check as well.
                trajectory_success = normalize_success_mask(
                    trajectory_success,
                    num_envs=self.num_envs,
                    device=self.device,
                    name="Pick-up trajectory success",
                ).clone()
                rows = trajectory_success.clone()
                if context.planning_mask is not None:
                    rows &= context.planning_mask
                if rows.any():
                    trajectory_success[rows] = check_path(
                        context.env_ids[rows],
                        full[rows, : segment_lengths["approach"]],
                    )
        else:
            with _collect_candidate_left_out_obstacles() as planned_without:
                trajectory_success, full, segment_lengths = pickup_trajectory(
                    grasp_xpos
                )
            if authored_grasp is not None:
                planned = normalize_success_mask(
                    trajectory_success,
                    num_envs=self.num_envs,
                    device=self.device,
                    name="Pick-up trajectory success",
                )
                with _collect_candidate_left_out_obstacles() as authored_without:
                    grasp_xpos, trajectory_success, full, segment_lengths = (
                        self._fall_back_to_authored_grasp(
                            authored_grasp,
                            grasp_xpos,
                            (trajectory_success, full, segment_lengths),
                            pickup_trajectory,
                        )
                    )
                restored = trajectory_success & ~planned
                planned_without = _merge_left_out_rows(
                    _left_out_rows(planned_without, planned),
                    _left_out_rows(authored_without, restored),
                    restored,
                )
        success_mask = grasp_success & normalize_success_mask(
            trajectory_success,
            num_envs=self.num_envs,
            device=self.device,
            name="Pick-up trajectory success",
        )
        _note_kept_left_out_obstacles(planned_without, success_mask)
        return self._assemble_pick_plan(
            request,
            context,
            success=success_mask,
            trajectory=TimedTrajectory.from_uniform_step(
                full,
                env_ids=context.env_ids,
                step_dt=context.require_control_dt(),
            ),
            grasp_xpos=grasp_xpos,
            object_pose=object_pose,
            segment_lengths=segment_lengths,
            affordance_sample=affordance_sample,
            replannable=True,
            provenance=None,
        )

    @staticmethod
    def _validate_contact_options(options: PickUpOptions) -> None:
        if (
            options.fixed_object_to_eef is not None
            or options.downstream_object_target_poses
            or options.rotate_upright is not None
            or options.obj_upright_direction is not None
        ):
            raise ValueError(
                "Contact pickup requires an explicit grasp pose without rigid-object options."
            )

    def _validate_contact_goal(
        self,
        request: ResolvedSkillRequest[
            GraspGoal | ContactGraspGoal | ContactPickUpGoal, PickUpOptions
        ],
        context: PlanningContext,
    ) -> None:
        self._validate_contact_options(request.skill_options)
        motion = request.binding.endpoint("primary", "motion")
        hand = request.binding.endpoint("primary", "grasp")
        key = require_shared_task_state_key(
            motion, hand, participant="PickUp primary participant"
        )
        held = context.task.get_held_object(key)
        occupied = held is not None and (
            held.env_mask is None or bool(held.env_mask.any())
        )
        coordinated = any(
            key in pair and (value.env_mask is None or bool(value.env_mask.any()))
            for pair, value in context.coordinated_held_objects.items()
        )
        if occupied or coordinated:
            raise ValueError(
                "Contact pickup requires an unoccupied task-state resource."
            )

    def _plan_from_nominal(
        self,
        request: ResolvedSkillRequest[
            GraspGoal | ContactGraspGoal | ContactPickUpGoal, PickUpOptions
        ],
        context: PlanningContext,
        nominal_source: NominalMotionSource,
    ) -> SkillPlan:
        """Assemble a Pick from an explicitly supplied external motion."""
        target = self.require_goal(request)
        if request.skill_options.check_open_hand_reach:
            raise ValueError("check_open_hand_reach requires native PickUp planning.")
        if isinstance(target, ContactPickUpGoal):
            raise ValueError("Observed contact paths cannot replay nominal motion.")
        if isinstance(target, ContactGraspGoal):
            self._validate_contact_goal(request, context)
        motion = self._validate_nominal_motion(
            request, context, nominal_source, segments=("approach", "close", "lift")
        )
        if not motion.success.any():
            return self.failed_plan(
                request, context, message="External Pick motion failed."
            )
        endpoint = request.binding.endpoint("primary", "motion").require_target(
            JointPositionTarget
        )
        grasp_index = (
            motion.segment_lengths["approach"] + motion.segment_lengths["close"]
        )
        hand = request.binding.endpoint("primary", "grasp")
        hand_target = hand.require_target(JointPositionTarget)
        closed = hand.joint_positions(
            GRASP_COMMAND,
            num_envs=context.batch_size,
            device=self.device,
            dtype=context.robot.qpos.dtype,
        )
        hand_path = motion.trajectory.positions[
            :, grasp_index - 1 :, list(hand_target.joint_ids)
        ]
        if not torch.allclose(
            hand_path, closed[:, None].expand_as(hand_path), atol=1e-5, rtol=0
        ):
            raise ValueError(
                "external Pick must close before lift and preserve the grasp command"
            )
        if motion.grasp_pose is None:
            # A qpos-only source supplies no independent pose observation. Its
            # candidate is derived from the robot's FK at the declared anchor.
            qpos = motion.trajectory.positions[:, grasp_index, list(endpoint.joint_ids)]
            grasp_xpos = self.robot.compute_fk(
                qpos=qpos,
                name=endpoint.control_part,
                to_matrix=True,
                **(
                    {"env_ids": self.planning_services.env_ids}
                    if self.planning_services.env_ids is not None
                    else {}
                ),
            )
            if (
                not isinstance(grasp_xpos, torch.Tensor)
                or grasp_xpos.shape != (context.batch_size, 4, 4)
                or not bool(torch.isfinite(grasp_xpos).all())
            ):
                raise ValueError("external Pick grasp FK is unavailable")
        else:
            grasp_xpos = motion.grasp_pose.to(context.robot.qpos)
        if isinstance(target, ContactGraspGoal):
            object_pose = None
            expected_grasp = resolve_pose_target(
                resolve_pose_goal(target.grasp_xpos, context, name="grasp_xpos"),
                num_envs=self.num_envs,
                device=self.device,
            )
        else:
            if target.object_pose is None:
                object_pose = _resolve_object_pose(
                    target.semantics, context, name="pickup_object_pose"
                )
            else:
                object_pose = resolve_pose_target(
                    resolve_pose_goal(target.object_pose, context, name="object_pose"),
                    num_envs=context.batch_size,
                    device=self.device,
                )
            expected_grasp = None
            if target.grasp_xpos is not None:
                expected_grasp = resolve_pose_target(
                    resolve_pose_goal(target.grasp_xpos, context, name="grasp_xpos"),
                    num_envs=context.batch_size,
                    device=self.device,
                )
            elif request.skill_options.fixed_object_to_eef is not None:
                expected_grasp = (
                    object_pose
                    @ request.skill_options.fixed_object_to_eef.to(object_pose)
                )
        if expected_grasp is not None and not torch.allclose(
            grasp_xpos, expected_grasp, atol=2e-3, rtol=0
        ):
            raise ValueError("external grasp conflicts with the requested grasp")
        self._validate_nominal_anchor(
            motion.trajectory, index=grasp_index, endpoint=endpoint, target=grasp_xpos
        )
        lift_xpos = translate_pose_world(
            grasp_xpos,
            grasp_xpos.new_tensor([0, 0, request.skill_options.lift_height]),
        )
        self._validate_nominal_anchor(
            motion.trajectory,
            index=motion.trajectory.waypoint_count - 1,
            endpoint=endpoint,
            target=lift_xpos,
        )
        return self._assemble_pick_plan(
            request,
            context,
            success=motion.success,
            trajectory=motion.trajectory,
            grasp_xpos=grasp_xpos,
            object_pose=object_pose,
            segment_lengths=dict(motion.segment_lengths),
            affordance_sample=None,
            replannable=False,
            provenance=motion.provenance(),
        )

    def _assemble_pick_plan(
        self,
        request: ResolvedSkillRequest[
            GraspGoal | ContactGraspGoal | ContactPickUpGoal, PickUpOptions
        ],
        context: PlanningContext,
        *,
        success: torch.Tensor,
        trajectory: TimedTrajectory,
        grasp_xpos: torch.Tensor,
        object_pose: torch.Tensor | None,
        segment_lengths: dict[str, int],
        affordance_sample: AffordanceSample | None,
        replannable: bool,
        provenance: dict[str, object] | None,
    ) -> SkillPlan:
        """Assemble Pick semantics shared by native and external motion."""
        if isinstance(request.goal, ContactPickUpGoal):
            raise ValueError("Observed contact paths cannot replay nominal motion.")
        target = request.goal
        options = request.skill_options
        motion = request.binding.endpoint("primary", "motion")
        grasp = request.binding.endpoint("primary", "grasp")
        task_state_key = require_shared_task_state_key(
            motion, grasp, participant="PickUp primary participant"
        )
        requirement = None
        if isinstance(target, ContactGraspGoal):
            effects = StateDelta()
            monitored_object_id = (
                target.grasp_xpos.entity_id
                if isinstance(target.grasp_xpos, SceneEntityPose)
                else None
            )
            requirement = EffectVerificationRequirement(kind="contact_grasp")
        else:
            sem = target.semantics
            state = context
            object_to_eef = torch.bmm(pose_inv(object_pose), grasp_xpos)
            held = HeldObjectState(
                semantics=sem, object_to_eef=object_to_eef, grasp_xpos=grasp_xpos
            )
            coordinated_updates = {
                key: None
                for key in state.coordinated_held_objects
                if task_state_key in key
            }
            if target.object_pose is None:
                monitored_object_id = sem.entity_id
            elif isinstance(target.object_pose, SceneEntityPose):
                monitored_object_id = target.object_pose.entity_id
            else:
                monitored_object_id = None
            effects = StateDelta(
                held_object_updates={task_state_key: held},
                coordinated_held_object_updates=coordinated_updates,
            )
        return self.build_plan(
            request,
            context,
            success=success,
            trajectory=trajectory,
            replannable=replannable,
            expected_effects=effects,
            effect_verification=requirement,
            diagnostics=PlannerDiagnostics(
                backend=(
                    self.planning_services.planner_name
                    if provenance is None
                    else "external_nominal"
                ),
                metadata=(
                    provenance
                    if provenance is not None
                    else (
                        {}
                        if affordance_sample is None
                        else {
                            "affordance_sample": {"grasp": affordance_sample.metadata}
                        }
                    )
                ),
            ),
            segment_lengths=segment_lengths,
            # Once the approach is dispatched, contact can move the acquired
            # object. Keep downstream late-bound targets monitored so a changed
            # destination is resolved again before the action continues.
            scene_dependency_monitor_until=(
                {}
                if monitored_object_id is None
                else {
                    monitored_object_id: max(
                        1,
                        math.ceil(
                            segment_lengths["approach"] * options.grasp_commit_fraction
                        ),
                    )
                }
            ),
        )

    def _resolve_grasp_pose_with_tilts(
        self,
        semantics: ObjectSemantics,
        object_pose: torch.Tensor,
        start_qpos: torch.Tensor,
        manipulator: JointPositionTarget,
        grasp_target_id: str,
        options: PickUpOptions,
        approach_direction: torch.Tensor,
        context: PlanningContext,
        *,
        hand_commands: tuple[torch.Tensor, torch.Tensor],
        sample_key: str,
        check_selection_along: (
            Callable[
                [torch.Tensor], Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
            ]
            | None
        ) = None,
        compare_reachable_counts: bool = True,
    ) -> tuple[AffordanceSample, torch.Tensor]:
        """Resolve a grasp along the most reachable configured approach.

        Args:
            check_selection_along: Returns the selection check of grasps that
                approach along a given direction.
            compare_reachable_counts: Prefer the direction with more reachable
                labels. Without it a tilt replaces only a direction that has
                no grasp.

        Returns:
            The grasp sample and the approach direction each row uses. Both are
            those of ``approach_direction`` unless a tilted approach leaves
            more reachable grasp candidates.
        """

        def resolve(direction: torch.Tensor) -> tuple[AffordanceSample, torch.Tensor]:
            sample = self._resolve_grasp_pose(
                semantics,
                object_pose,
                start_qpos,
                manipulator,
                grasp_target_id,
                options,
                direction,
                context,
                hand_commands=hand_commands,
                **(
                    {"check_selection": check_selection_along(direction)}
                    if check_selection_along is not None
                    else {}
                ),
                sample_key=sample_key,
            )
            reachable = sample.metadata.get(
                "reachable_group_counts", sample.metadata.get("valid_candidate_counts")
            )
            counts = (
                torch.as_tensor(reachable, device=self.device)
                if isinstance(reachable, list) and len(reachable) == self.num_envs
                else sample.success.to(torch.long)
            )
            if not compare_reachable_counts:
                counts = counts.clamp(max=1)
            return sample, torch.where(sample.success, counts, 0)

        sample, counts = resolve(approach_direction)
        if not options.approach_tilts:
            return sample, approach_direction

        directions = approach_direction.expand(self.num_envs, 3).clone()
        base_pose = self.robot.get_control_part_base_pose(
            name=manipulator.control_part,
            to_matrix=True,
            **(
                {"env_ids": self.planning_services.env_ids}
                if self.planning_services.env_ids is not None
                else {}
            ),
        ).to(device=self.device, dtype=directions.dtype)
        outward = object_pose[:, :3, 3].to(directions.dtype) - base_pose[:, :3, 3]
        outward = outward - (outward * directions).sum(-1, keepdim=True) * directions
        length = torch.linalg.vector_norm(outward, dim=-1, keepdim=True)
        tiltable = length.squeeze(-1) > 1.0e-6
        outward = outward / length.clamp_min(1.0e-6)

        configured = directions.clone()
        success = sample.success.clone()
        poses = sample.poses.clone()
        metadata = dict(sample.metadata)

        def alternates(
            chosen: AffordanceSample,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if isinstance(chosen, _PairedGraspSample):
                return chosen.alternate_ids.clone(), chosen.alternate_poses.clone()
            missing = torch.full(
                chosen.success.shape, -1, dtype=torch.long, device=self.device
            )
            return missing, chosen.poses.clone()

        # The other tested label of each row's grasp lets plan_grasp_trajectory
        # retry it along the direction that row uses.
        alternate_ids, alternate_poses = alternates(sample)
        tilts = torch.zeros(self.num_envs, device=self.device)
        for angle in sorted(set(options.approach_tilts)):
            if not tiltable.any() or (
                not compare_reachable_counts and bool(success.all())
            ):
                break
            tilted = torch.where(
                tiltable[:, None],
                math.cos(angle) * configured + math.sin(angle) * outward,
                configured,
            )
            attempt, attempt_counts = resolve(tilted)
            better = tiltable & (attempt_counts > counts)
            if not better.any():
                continue
            poses[better] = attempt.poses[better]
            attempt_ids, attempt_poses = alternates(attempt)
            alternate_ids[better] = attempt_ids[better]
            alternate_poses[better] = attempt_poses[better]
            directions[better] = tilted[better]
            tilts[better] = angle
            counts[better] = attempt_counts[better]
            success |= better
            selected_rows = better.tolist()
            for key, rows in attempt.metadata.items():
                current = metadata.get(key)
                if (
                    isinstance(rows, list)
                    and isinstance(current, list)
                    and len(rows) == len(current) == self.num_envs
                ):
                    metadata[key] = [
                        rows[row] if selected_rows[row] else current[row]
                        for row in range(self.num_envs)
                    ]
        metadata["approach_tilts"] = tilts.cpu().tolist()
        if bool((alternate_ids >= 0).any()):
            return (
                _PairedGraspSample(
                    success=success,
                    poses=poses,
                    metadata=metadata,
                    alternate_ids=alternate_ids,
                    alternate_poses=alternate_poses,
                ),
                directions,
            )
        return (
            AffordanceSample(success=success, poses=poses, metadata=metadata),
            directions,
        )

    def _resolve_grasp_pose(
        self,
        semantics: ObjectSemantics,
        object_pose: torch.Tensor,
        start_qpos: torch.Tensor,
        manipulator: JointPositionTarget,
        grasp_target_id: str,
        options: PickUpOptions,
        approach_direction: torch.Tensor,
        context: PlanningContext,
        *,
        hand_commands: tuple[torch.Tensor, torch.Tensor],
        sample_key: str,
        check_selection: (
            Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None
        ) = None,
    ) -> AffordanceSample:
        affordance = semantics.affordance
        if not isinstance(affordance, AntipodalAffordance):
            raise ValueError("PickUp grasp sampling requires AntipodalAffordance.")
        generator = self.planning_services.grasp_pose_generator(grasp_target_id)
        validated_labels = validated_label_provider(
            generator,
            hand_commands,
            group_variants=True,
            tcp_tolerance_deg=math.degrees(options.approach_alignment_max_angle),
        )
        if validated_labels is not None:
            local, order, cache_key = validated_labels(
                affordance.mesh_vertices,
                affordance.mesh_triangles,
                affordance.validation_attrs,
                object_pose,
                approach_direction,
                options.pick_object_part,
                on_support=affordance.mesh_scope == "object",
                pose_adjustment=pickup_adjustment(options),
                # An approach along the label axis was validated with the
                # support under the face the object rested on then.
                **(
                    {"prefer_validated_rest": True}
                    if options.approach_along_grasp_axis
                    and external_label_direction(validated_labels, approach_direction)
                    is None
                    else {}
                ),
                **(
                    {"release_clearance": options.release_clearance}
                    if options.release_clearance is not None
                    else {}
                ),
            )
            return self._select_validated_grasp(
                local,
                order,
                cache_key,
                object_pose,
                start_qpos,
                manipulator,
                options,
                external_label_direction(validated_labels, approach_direction),
                context,
                sample_key,
                check_selection=check_selection,
            )
        obj_longest_axis = None
        is_positive_part = True
        if options.pick_object_part != "center":
            obj_longest_axis = torch.tensor(
                [0.0, 0.0, 1.0], dtype=torch.float32, device=self.device
            )
            is_positive_part = options.pick_object_part == "top"
        candidates = affordance.get_grasp_candidates(
            generator,
            object_pose,
            approach_direction,
            obj_longest_axis=obj_longest_axis,
            is_positive_part=is_positive_part,
        )
        poses, ik_success, travel = self._select_feasible_grasp_variants(
            candidates.poses,
            start_qpos,
            object_pose,
            manipulator,
            options,
            approach_direction,
            candidate_valid=candidates.valid,
        )
        costs = candidates.costs
        valid = candidates.valid & ik_success
        if options.prefer_least_joint_motion and valid.any():
            # The screening's own IK solutions give the joint travel.
            costs = self._least_motion_costs(
                costs,
                valid,
                travel,
                options.least_motion_candidates,
                tolerance=options.least_motion_tolerance,
            )
        feasible = AffordancePoseCandidates(
            poses=poses,
            costs=costs,
            valid=valid,
        )
        return affordance.sample_candidates(
            feasible,
            sampling=context.affordance_sampling,
            env_ids=context.env_ids,
            key=sample_key,
            reference_poses=object_pose,
        )

    @staticmethod
    def _least_motion_costs(
        costs: torch.Tensor,
        valid: torch.Tensor,
        travel: torch.Tensor,
        limit: int,
        *,
        tolerance: float = 0.0,
    ) -> torch.Tensor:
        """Order reachable candidates: the first ``limit`` by joint travel, then the rest.

        The first ``limit`` reachable candidates in grasp cost order are ranked by
        their joint ``travel`` (grasp cost breaks ties; a non-finite travel goes
        last among them). Every other reachable candidate stays available after them,
        in grasp cost order, as on the validated-label path, so other sampling
        branches can still take it. Reachable candidates get their final position in
        this order as cost, so the order does not depend on the travel's scale.
        Unreachable candidates keep their cost.
        """
        ranked = costs.masked_fill(~valid, torch.inf).argsort(dim=1, stable=True)
        shortlist = torch.zeros_like(valid)
        shortlist.scatter_(1, ranked[:, :limit], True)
        return motion_ranked_costs(
            costs, valid, shortlist & valid, travel, tolerance=tolerance
        )

    def _motion_origin(
        self,
        start_qpos: torch.Tensor,
        manipulator: JointPositionTarget,
        options: PickUpOptions,
    ) -> torch.Tensor:
        """Arm joints where the approach to the pre-grasp begins.

        With ``initial_lift_height`` the pickup first lifts the TCP straight up from the
        start, so the approach begins at that clearance waypoint (IK seeded at the
        start, as the execution is); without it, at the start. Where the waypoint's IK
        fails, the start is used.
        """
        if options.initial_lift_height <= 0.0:
            return start_qpos
        start_xpos = self.robot.compute_fk(
            qpos=start_qpos,
            name=manipulator.control_part,
            to_matrix=True,
            **(
                {"env_ids": self.planning_services.env_ids}
                if self.planning_services.env_ids is not None
                else {}
            ),
        )
        lifted = translate_pose_world(
            start_xpos, start_xpos.new_tensor([0.0, 0.0, options.initial_lift_height])
        )
        ok, qpos = self._compute_batch_candidate_ik(
            lifted[:, None, None], start_qpos, manipulator
        )
        return torch.where(ok[:, 0, 0, None], qpos[:, 0, 0].to(start_qpos), start_qpos)

    def _select_feasible_grasp_variants(
        self,
        grasp_xpos: torch.Tensor,
        start_qpos: torch.Tensor,
        object_poses: torch.Tensor,
        manipulator: JointPositionTarget,
        options: PickUpOptions,
        approach_direction: torch.Tensor,
        *,
        candidate_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Choose a TCP-roll variant with a feasible pickup and transport path.

        Return the selected TCPs, feasibility and optional weighted
        joint travel. Each result retains the input candidate IDs.
        """
        num_envs, n_pose = grasp_xpos.shape[:2]
        mirrored_grasp_xpos = grasp_xpos.clone()
        mirrored_grasp_xpos[..., :3, 0] = -mirrored_grasp_xpos[..., :3, 0]
        mirrored_grasp_xpos[..., :3, 1] = -mirrored_grasp_xpos[..., :3, 1]
        selection_variants = torch.stack([grasp_xpos, mirrored_grasp_xpos], dim=2)
        grasp_variants = self._upright_adjusted_grasp_poses(
            selection_variants,
            object_poses,
            options,
        )
        grasp_frame_to_eef = options.grasp_frame_to_eef.to(
            device=self.device,
            dtype=grasp_variants.dtype,
        )
        grasp_variants = torch.matmul(grasp_variants, grasp_frame_to_eef)

        eligible = tcp_approach_alignment(
            grasp_variants, approach_direction
        ) >= math.cos(options.approach_alignment_max_angle)
        if candidate_valid is not None:
            eligible &= candidate_valid[:, :, None]
        by_travel = (
            options.prefer_least_joint_motion and options.grasp_variant == "closest"
        )
        measure = options.prefer_least_joint_motion
        pickup_success = self._grasp_path_feasibility(
            grasp_variants,
            object_poses,
            start_qpos,
            manipulator,
            options,
            eligible,
            return_travel=measure,
        )
        variant_travel = None
        if measure:
            pickup_success, variant_travel = pickup_success

        start_xpos = self.robot.compute_fk(
            qpos=start_qpos,
            name=manipulator.control_part,
            to_matrix=True,
            **(
                {"env_ids": self.planning_services.env_ids}
                if self.planning_services.env_ids is not None
                else {}
            ),
        )
        start_quat = quat_from_matrix(start_xpos[:, :3, :3])
        selection_eef_variants = torch.matmul(
            selection_variants,
            grasp_frame_to_eef,
        )
        variant_quat = quat_from_matrix(selection_eef_variants[..., :3, :3])
        start_quat = start_quat[:, None, None, :].expand_as(variant_quat)
        rotation_error = quat_error_magnitude(
            variant_quat.reshape(-1, 4),
            start_quat.reshape(-1, 4),
        ).reshape(num_envs, n_pose, 2)
        if options.grasp_variant == "closest":
            # With prefer_least_joint_motion the two roll variants (half a turn
            # apart about the approach axis) are compared by the joint travel of
            # their IK solutions: from an upright start both are often the same
            # rotation angle from the current TCP, so the rotation error cannot
            # tell them apart and the wrist could roll almost half a turn.
            if by_travel:
                preference = variant_travel.nan_to_num(nan=torch.inf)
            else:
                preference = rotation_error
            best_variant_idx = preference.masked_fill(
                ~pickup_success, torch.inf
            ).argmin(dim=2)
        else:
            # A forced variant keeps its own feasibility result instead of
            # falling back to the other side after screening.
            variant_index = 0 if options.grasp_variant == "original" else 1
            best_variant_idx = torch.full(
                (num_envs, n_pose),
                variant_index,
                dtype=torch.long,
                device=self.device,
            )

        env_idx = torch.arange(num_envs, device=self.device)[:, None]
        pose_idx = torch.arange(n_pose, device=self.device)[None, :]
        selected_grasp_xpos = grasp_variants[env_idx, pose_idx, best_variant_idx]
        ik_success = pickup_success[env_idx, pose_idx, best_variant_idx]
        selected_travel = None
        if variant_travel is not None:
            selected_travel = torch.where(
                ik_success,
                variant_travel[env_idx, pose_idx, best_variant_idx],
                torch.inf,
            )
        return selected_grasp_xpos, ik_success, selected_travel

    def _fall_back_to_authored_grasp(
        self,
        authored: torch.Tensor,
        selected: torch.Tensor,
        planned: tuple[torch.Tensor, torch.Tensor, dict[str, int]],
        plan: Callable[
            [torch.Tensor], tuple[torch.Tensor, torch.Tensor, dict[str, int]]
        ],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
        """Plan the authored fixed grasp where its half-turn twin's trajectory failed.

        The twin is chosen from waypoint IK only; the full pickup trajectory can still
        fail for it. Those rows are planned again with the authored ``fixed_object_to_eef``
        grasp, and keep it where that trajectory succeeds.

        Returns:
            The grasp poses, trajectory success, trajectory and phase lengths.
        """
        success, full, lengths = planned
        success = normalize_success_mask(
            success,
            num_envs=self.num_envs,
            device=self.device,
            name="Pick-up trajectory success",
        )
        retry = ~success & (selected != authored).flatten(1).any(1)
        if not retry.any():
            return selected, success, full, lengths
        retried, retried_full, retried_lengths = plan(authored)
        restored = retry & normalize_success_mask(
            retried,
            num_envs=self.num_envs,
            device=self.device,
            name="Pick-up trajectory success",
        )
        if not restored.any():
            return selected, success, full, lengths
        full, lengths = merge_grasp_trajectories(
            (full, lengths), (retried_full, retried_lengths), restored
        )
        grasp = torch.where(restored[:, None, None], authored, selected)
        return grasp, success | restored, full, lengths

    def _least_motion_fixed_grasp(
        self,
        grasp_xpos: torch.Tensor,
        object_pose: torch.Tensor,
        start_qpos: torch.Tensor,
        manipulator: JointPositionTarget,
        options: PickUpOptions,
    ) -> torch.Tensor:
        """Take a fixed grasp or its half-turn twin, whichever needs less joint travel.

        The twin is the same grasp turned half a turn about the approach (TCP z)
        axis. A parallel gripper closes the same way on the object in both (the
        fingers swap places), so which of the two a hand-written
        ``fixed_object_to_eef`` names is arbitrary, and the far one rolls the
        wrist up to half a turn on the way down. The twin is used only when its
        pickup path (pre-grasp, grasp, lift and any downstream targets) is
        feasible and its weighted joint travel is lower. The planner falls back to
        the authored grasp where the twin's trajectory fails
        (:meth:`_fall_back_to_authored_grasp`).
        """
        mirrored = grasp_xpos.clone()
        mirrored[..., :3, 0] = -mirrored[..., :3, 0]
        mirrored[..., :3, 1] = -mirrored[..., :3, 1]
        # (B, 1, 2, 4, 4): one candidate, two roll variants
        variants = torch.stack([grasp_xpos, mirrored], dim=1)[:, None]
        feasible, travel = self._grasp_path_feasibility(
            variants,
            object_pose,
            start_qpos,
            manipulator,
            options,
            eligible=None,  # An authored grasp explicitly fixes the TCP.
            return_travel=True,
        )
        travel = torch.where(feasible, travel.nan_to_num(nan=torch.inf), torch.inf)[
            :, 0
        ]
        use_twin = feasible[:, 0, 1] & (travel[:, 1] < travel[:, 0])
        return torch.where(use_twin[:, None, None], mirrored, grasp_xpos)

    def _select_validated_grasp(
        self,
        local: torch.Tensor,
        order: torch.Tensor,
        cache_key: str,
        object_pose: torch.Tensor,
        start_qpos: torch.Tensor,
        manipulator: JointPositionTarget,
        options: PickUpOptions,
        direction: torch.Tensor | None,
        context: PlanningContext,
        sample_key: str,
        *,
        check_selection: (
            Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None
        ) = None,
    ) -> AffordanceSample:
        """Select a reachable tested TCP using the configured grasp preference."""

        if options.max_screened_labels is not None:
            order = order[:, : options.max_screened_labels]

        def travel(poses: torch.Tensor) -> torch.Tensor:
            return self._joint_motion_cost(poses, start_qpos, manipulator, options)

        least_motion = (
            options.prefer_least_joint_motion
            or options.prefer_least_joint_motion_within_pair
        )

        def feasible(
            poses: torch.Tensor,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            # With a least-motion option the screening's IK solutions give the
            # joint travel, so the ranking does not solve them again.
            variants = poses.unsqueeze(2)
            if not least_motion:
                return self._grasp_path_feasibility(
                    variants, object_pose, start_qpos, manipulator, options, None
                ).squeeze(2)
            ok, screened = self._grasp_path_feasibility(
                variants,
                object_pose,
                start_qpos,
                manipulator,
                options,
                None,
                return_travel=True,
            )
            return ok.squeeze(2), screened.squeeze(2)

        return select_ranked_grasp(
            (local, order, cache_key),
            object_pose,
            context.env_ids,
            sample_key,
            feasible,
            sampling=context.affordance_sampling,
            approach_direction=direction,
            tcp_tolerance_deg=math.degrees(options.approach_alignment_max_angle),
            check_selection=check_selection,
            reference_pose=lambda: self.robot.compute_fk(
                qpos=start_qpos,
                name=manipulator.control_part,
                to_matrix=True,
                env_ids=context.env_ids,
            ),
            tie_break_cost=travel,
            side_motion_cost=(
                travel if options.prefer_least_joint_motion_within_pair else None
            ),
            motion_cost=travel if options.prefer_least_joint_motion else None,
            count_reachable=bool(options.approach_tilts),
            motion_candidates=options.least_motion_candidates,
            motion_tolerance=options.least_motion_tolerance,
        )

    def _joint_motion_cost(
        self,
        grasp_poses: torch.Tensor,
        start_qpos: torch.Tensor,
        manipulator: JointPositionTarget,
        options: PickUpOptions,
    ) -> torch.Tensor:
        """Weighted joint travel ``(B, N)`` from the start to each pre-grasp and grasp.

        IK is seeded as the pickup trajectory is (start -> [initial lift ->] pre-grasp
        -> grasp), so the cost measures the joint solutions the arm will actually move
        through. Unreachable candidates cost ``inf``.
        """
        variants = grasp_poses.unsqueeze(2)
        pre_grasp = pre_grasp_pose(variants, options.pre_grasp_distance)
        origin = self._motion_origin(start_qpos, manipulator, options)
        pre_ok, pre_qpos = self._compute_batch_candidate_ik(
            pre_grasp, origin, manipulator
        )
        grasp_ok, grasp_qpos = self._compute_batch_candidate_ik(
            variants, pre_qpos, manipulator
        )
        travel = self._weighted_travel(
            start_qpos, pre_qpos, grasp_qpos, options, origin=origin
        )
        travel = torch.where(
            pre_ok & grasp_ok, travel, torch.full_like(travel, torch.inf)
        )
        return travel.squeeze(2)

    def _grasp_path_feasibility(
        self,
        grasp_variants: torch.Tensor,
        object_poses: torch.Tensor,
        start_qpos: torch.Tensor,
        manipulator: JointPositionTarget,
        options: PickUpOptions,
        eligible: torch.Tensor | None,
        *,
        return_travel: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Check the approach, close, lift and any requested transport waypoints.

        With ``return_travel`` also return the weighted joint travel from the start to
        the pre-grasp and on to the grasp of every candidate (the cost of
        :meth:`_joint_motion_cost`, from the same IK solutions); the pre-grasp IK is
        then seeded where the approach begins (after an ``initial_lift_height``).
        """
        num_envs = len(object_poses)
        if eligible is None:
            eligible = torch.ones(
                grasp_variants.shape[:3], dtype=torch.bool, device=grasp_variants.device
            )
        pre_grasp_variants = pre_grasp_pose(grasp_variants, options.pre_grasp_distance)
        lift_variants = grasp_variants.clone()
        lift_variants[..., :3, 3] += torch.tensor(
            [0.0, 0.0, options.lift_height],
            dtype=grasp_variants.dtype,
            device=self.device,
        )

        origin = (
            self._motion_origin(start_qpos, manipulator, options)
            if return_travel
            else start_qpos
        )
        pre_grasp_success, pre_grasp_qpos = self._compute_batch_candidate_ik(
            pre_grasp_variants, origin, manipulator
        )
        grasp_success, grasp_qpos = self._compute_batch_candidate_ik(
            grasp_variants, pre_grasp_qpos, manipulator
        )
        lift_success, lift_qpos = self._compute_batch_candidate_ik(
            lift_variants, grasp_qpos, manipulator
        )
        pickup_success = eligible & pre_grasp_success & grasp_success & lift_success
        downstream_success_counts: list[list[int]] = []
        object_to_eef_variants = torch.matmul(
            pose_inv(object_poses)[:, None, None], grasp_variants
        )
        # MoveHeldObject begins after the lift, so screen its target from the
        # same joint state that the execution stream will use.
        downstream_seed = lift_qpos
        downstream_poses: list[torch.Tensor] = []
        downstream_results: list[tuple[torch.Tensor, torch.Tensor]] = []
        for object_target_pose in options.downstream_object_target_poses:
            object_target_pose = object_target_pose.to(
                device=self.device, dtype=torch.float32
            )
            if object_target_pose.shape == (4, 4):
                object_target_pose = object_target_pose.unsqueeze(0).repeat(
                    num_envs, 1, 1
                )
            if object_target_pose.shape != (num_envs, 4, 4):
                raise ValueError(
                    "downstream_object_target_poses entries must have shape "
                    f"(4, 4) or ({num_envs}, 4, 4), but got "
                    f"{object_target_pose.shape}."
                )
            downstream_eef_variants = torch.matmul(
                object_target_pose[:, None, None], object_to_eef_variants
            )
            downstream_success, downstream_seed = self._compute_batch_candidate_ik(
                downstream_eef_variants, downstream_seed, manipulator
            )
            if (
                options.screen_downstream_approach
                and downstream_results
                and not downstream_success.all()
            ):
                # The solver converges from a nearby seed only. A pose it
                # misses from the previous pose is tried from the lift pose.
                retried, retried_qpos = self._compute_batch_candidate_ik(
                    downstream_eef_variants, lift_qpos, manipulator
                )
                recovered = retried & ~downstream_success
                downstream_seed = torch.where(
                    recovered[..., None], retried_qpos, downstream_seed
                )
                downstream_success = downstream_success | retried
            downstream_poses.append(downstream_eef_variants)
            downstream_results.append((downstream_success, downstream_seed))
        if options.screen_downstream_approach:
            # ... and then from the pose that follows it, so an approach pose
            # can be reached by continuity from its target as well.
            for index in range(len(downstream_poses) - 2, -1, -1):
                success, qpos = downstream_results[index]
                following_success, following_qpos = downstream_results[index + 1]
                if not (~success & following_success).any():
                    continue
                retried, retried_qpos = self._compute_batch_candidate_ik(
                    downstream_poses[index], following_qpos, manipulator
                )
                recovered = retried & ~success & following_success
                downstream_results[index] = (
                    success | recovered,
                    torch.where(recovered[..., None], retried_qpos, qpos),
                )
        if options.screen_downstream_approach:
            # A downstream pose whose arm configuration meets the static
            # planning world, such as fingers set into the table by a low
            # side grasp, cannot be planned to when the object is placed.
            downstream_results = [
                (success & self._collision_free(qpos, manipulator), qpos)
                for success, qpos in downstream_results
            ]
            if len(downstream_results) == 2:
                # Both ends may be reachable separately yet straddle a wrist
                # limit. A half-turn jump cannot be used for a straight final
                # insertion. Apply this after the reverse IK recovery and
                # leave deliberate changes of orientation alone.
                approach, target = downstream_poses
                fixed = (approach[..., :3, :3] - target[..., :3, :3]).abs().amax(
                    dim=(-2, -1)
                ) <= 1e-5
                _, entry = downstream_results[0]
                valid, final = downstream_results[1]
                continuous = ((final - entry).abs() <= math.pi).all(-1)
                downstream_results[1] = (valid & (~fixed | continuous), final)
        for downstream_success, _ in downstream_results:
            pickup_success &= downstream_success
            downstream_success_counts.append(pickup_success.sum(dim=(1, 2)).tolist())
        if options.handover_exchange is not None:
            pickup_success &= self._handover_exchange_feasibility(
                options.handover_exchange,
                object_poses,
                object_to_eef_variants,
                lift_qpos,
                manipulator,
                options.lift_height,
            )
            downstream_success_counts.append(pickup_success.sum(dim=(1, 2)).tolist())
        if not pickup_success.any(dim=(1, 2)).all():
            logger.log_warning(
                "PickUp found no candidate with a feasible pickup path: "
                f"eligible={eligible.sum(dim=(1, 2)).tolist()}, "
                f"pre_grasp={pre_grasp_success.sum(dim=(1, 2)).tolist()}, "
                f"grasp={(pre_grasp_success & grasp_success).sum(dim=(1, 2)).tolist()}, "
                f"lift={(pre_grasp_success & grasp_success & lift_success).sum(dim=(1, 2)).tolist()}, "
                f"downstream={downstream_success_counts}."
            )

        if return_travel:
            travel = self._weighted_travel(
                start_qpos, pre_grasp_qpos, grasp_qpos, options, origin=origin
            )
            if options.least_motion_through_transport:
                # Continue through the lift and each transport pose as the
                # screen solved them, so a grasp that swings the transport
                # into another branch costs that swing.
                weights = self._joint_motion_weights(options, grasp_qpos)
                previous = grasp_qpos
                for qpos in (lift_qpos, *(qpos for _, qpos in downstream_results)):
                    travel = travel + ((qpos - previous).abs() * weights).sum(-1)
                    previous = qpos
            return pickup_success, travel
        return pickup_success

    @staticmethod
    def _joint_motion_weights(
        options: PickUpOptions, like: torch.Tensor
    ) -> torch.Tensor:
        """Per-joint weights of the joint-travel cost, ``(D,)`` like ``like``."""
        dof = like.shape[-1]
        weights = torch.ones(dof, dtype=like.dtype, device=like.device)
        if options.joint_motion_weights:
            given = torch.tensor(
                options.joint_motion_weights[:dof],
                dtype=like.dtype,
                device=like.device,
            )
            weights[: len(given)] = given
        return weights

    @staticmethod
    def _weighted_travel(
        start_qpos: torch.Tensor,
        pre_qpos: torch.Tensor,
        grasp_qpos: torch.Tensor,
        options: PickUpOptions,
        *,
        origin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Weighted joint travel start -> [origin ->] pre-grasp -> grasp, ``(B, N, V)``.

        ``origin`` is where the approach begins when it is not the start (the
        clearance waypoint of an initial lift); its own travel from the start is
        included.
        """
        weights = PickUp._joint_motion_weights(options, pre_qpos)
        start = start_qpos.to(pre_qpos)[:, None, None, :]
        lift = torch.zeros_like(start[..., 0])
        if origin is not None:
            origin = origin.to(pre_qpos)[:, None, None, :]
            lift = ((origin - start).abs() * weights).sum(-1)
            start = origin
        return (
            lift
            + ((pre_qpos - start).abs() * weights).sum(-1)
            + ((grasp_qpos - pre_qpos).abs() * weights).sum(-1)
        )

    def _collision_free(
        self, qpos: torch.Tensor, manipulator: JointPositionTarget
    ) -> torch.Tensor:
        """Check candidate arm configurations against the static planning world.

        Returns all-true when the planner cannot validate joint samples, or
        when its world contains obstacles that move with the scene.
        """
        checker = self.screening_checker
        free = torch.ones(qpos.shape[:-1], dtype=torch.bool, device=qpos.device)
        if getattr(
            checker, "supports_joint_trajectory_validation", False
        ) is not True or getattr(checker, "dynamic_collision_entity_ids", ()):
            return free
        flat = qpos.reshape(qpos.shape[0], -1, qpos.shape[-1]).float()
        valid = checker.validate_joint_trajectory(
            flat, control_part=manipulator.control_part
        )
        return valid.to(device=qpos.device, dtype=torch.bool).reshape(free.shape)

    def _handover_exchange_feasibility(
        self,
        exchange: HandoverExchangeScreen,
        object_poses: torch.Tensor,
        object_to_eef_variants: torch.Tensor,
        lift_qpos: torch.Tensor,
        manipulator: JointPositionTarget,
        lift_height: float,
    ) -> torch.Tensor:
        """Check the exchange and source retreat of a following handover.

        The source hand must reach the exchange and every pose of the retreat
        the handover plans after the release, including its final rise.
        """
        from .hand_over import HandOver, arm_root_link_pose

        num_envs = len(object_poses)
        env_ids = self.planning_services.env_ids
        if env_ids is None:
            env_ids = torch.arange(num_envs, device=self.device)
        roots = [
            arm_root_link_pose(
                self.robot, part, env_ids, num_envs=num_envs, device=self.device
            )
            for part in (manipulator.control_part, exchange.receiver_control_part)
        ]
        lifted = object_poses.to(device=self.device, dtype=torch.float32).clone()
        lifted[:, 2, 3] += lift_height
        height = exchange.minimum_height.to(lifted).expand(num_envs)
        lifted[:, 2, 3] = torch.maximum(lifted[:, 2, 3], height)
        exchange_object = HandOver._middle_object_pose(lifted, *roots)
        exchanges = (exchange_object,)
        if exchange.toward_arm_roots:
            exchanges += HandOver._exchange_candidates(exchange_object, *roots)
        feasible = None
        for exchange_object in exchanges:
            exchange_eef = torch.matmul(
                exchange_object[:, None, None], object_to_eef_variants
            )
            reaches, qpos = self._compute_batch_candidate_ik(
                exchange_eef, lift_qpos, manipulator
            )
            flat = exchange_eef.reshape(-1, 4, 4)
            # The TCP z-axis of a proper rotation never vanishes, so the
            # destination-based fallback direction of the retreat is never used.
            retreat = HandOver._source_retreat_waypoints(
                flat,
                flat,
                source_fallback=flat,
                destination_fallback=flat,
                retreat_distance=exchange.retreat_distance,
                lift_height=exchange.lift_height,
            ).reshape(*exchange_eef.shape[:3], -1, 4, 4)
            for index in range(retreat.shape[3]):
                reached, qpos = self._compute_batch_candidate_ik(
                    retreat[:, :, :, index], qpos, manipulator
                )
                reaches = reaches & reached
            feasible = reaches if feasible is None else feasible | reaches
        return feasible

    def _compute_batch_candidate_ik(
        self,
        poses: torch.Tensor,
        joint_seed: torch.Tensor,
        manipulator: JointPositionTarget,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Solve candidate IK poses while preserving the candidate dimensions."""
        num_envs, n_pose, n_variant = poses.shape[:3]
        flat_poses = poses.reshape(num_envs, n_pose * n_variant, 4, 4)
        if joint_seed.dim() == 2:
            joint_seed = joint_seed[:, None, None, :].expand(-1, n_pose, n_variant, -1)
        manipulator_dof = len(manipulator.joint_ids)
        flat_seed = joint_seed.reshape(num_envs, n_pose * n_variant, manipulator_dof)
        is_success, qpos = self.robot.compute_batch_ik(
            pose=flat_poses,
            name=manipulator.control_part,
            joint_seed=flat_seed,
            **(
                {"env_ids": self.planning_services.env_ids}
                if self.planning_services.env_ids is not None
                else {}
            ),
        )
        return (
            is_success.to(device=self.device, dtype=torch.bool).reshape(
                num_envs,
                n_pose,
                n_variant,
            ),
            qpos.reshape(num_envs, n_pose, n_variant, manipulator_dof),
        )

    def _upright_adjusted_grasp_poses(
        self,
        grasp_xpos: torch.Tensor,
        object_pose: torch.Tensor,
        options: PickUpOptions,
    ) -> torch.Tensor:
        """Return grasp poses after the optional upright-in-place roll adjustment."""
        if options.rotate_upright is None:
            return grasp_xpos

        if options.obj_upright_direction is None:
            upright_direction = torch.tensor(
                [0, 0, 1], dtype=torch.float32, device=self.device
            )
        else:
            upright_direction = options.obj_upright_direction.to(
                device=self.device, dtype=torch.float32
            )
        obj_upright = torch.matmul(object_pose[:, :3, :3], upright_direction)
        adjusted_grasp_xpos = grasp_xpos.clone()
        grasp_ry = adjusted_grasp_xpos[..., :3, 1]
        object_axes = obj_upright.reshape(
            obj_upright.shape[0], *([1] * (grasp_ry.ndim - 2)), 3
        )
        dot_result = (grasp_ry * object_axes).sum(dim=-1)
        revert_flag = torch.where(dot_result < 0, -1.0, 1.0)
        grasp_rx = adjusted_grasp_xpos[..., :3, 0]
        rota_axis_angle = options.rotate_upright * revert_flag[..., None] * grasp_rx
        rota_offset = axis_angle_to_rotation_matrix(
            rota_axis_angle.reshape(-1, 3)
        ).reshape(*rota_axis_angle.shape[:-1], 3, 3)
        adjusted_grasp_xpos[..., :3, :3] = torch.matmul(
            rota_offset, adjusted_grasp_xpos[..., :3, :3]
        )
        return adjusted_grasp_xpos


__all__ = [
    "GraspGoal",
    "ContactGraspGoal",
    "ContactPickUpGoal",
    "HandoverExchangeScreen",
    "PickUp",
    "PickUpOptions",
]
