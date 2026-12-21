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

"""Shared helpers for atomic-skill tutorial scripts."""

from __future__ import annotations

from embodichain.lab.sim.utility.gripper_geometry import grasp_generator_parameters

import argparse
import math
import pathlib
import re
import time
from collections.abc import Callable, Collection, Mapping, Sequence, Iterable
from typing import Any, TYPE_CHECKING, Literal

import numpy as np
import torch

from embodichain.data import get_data_path
from embodichain.cli.sim import _demo_device_kwargs, add_sim_args_to_parser
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.visualization import visualization_cfg_from_args
from embodichain.lab.sim.atomic_skills import (
    SkillPlan,
    AffordanceSamplingContext,
    AntipodalAffordance,
    CompiledTrajectory,
    ObjectSemantics,
    TimedTrajectory,
)
from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    CollisionPropertiesCfg,
    DefaultPhysicsCfg,
    DefaultRigidBodyPropertiesCfg,
    LightCfg,
    LinkPhysicsOverrideCfg,
    MassPropertiesCfg,
    MarkerCfg,
    MimicComplianceCfg,
    NewtonCollisionPropertiesCfg,
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
    PhysicsBackendCfg,
    RenderCfg,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RobotCfg,
    JointDrivePropertiesCfg,
    URDFCfg,
    physics_cfg_for_backend,
)
from embodichain.lab.sim.objects import Articulation, RigidObject, Robot
from embodichain.lab.sim.shapes import MeshCfg
from embodichain.lab.sim.motion.motion_generator import MotionGenCfg, MotionGenerator
from embodichain.lab.sim.motion.planners import (
    CuroboPlannerCfg,
    ToppraPlannerCfg,
    TrapezoidalPlannerCfg,
)
from embodichain.extensions.robots import URRobotCfg
from embodichain.toolkits.graspkit.pg_grasp import (
    AntipodalGraspPoseGenerator,
    AntipodalGraspPoseGeneratorCfg,
    GraspAnnotationCfg,
    ParallelJawGraspCollisionCfg,
    FixedGripperCollisionGeometry,
)

from embodichain.utils import configclass, logger
from embodichain.lab.sim.motion.solvers import FEPSolverCfg
from embodichain.lab.sim.utility.cfg_utils import merge_robot_cfg
from .defaults import DEFAULT_RECORD_SIZE
from .tcp_presets import (
    ToolPoint,
    UR10_ROBOTIQ_2F_140_TCP as ROBOTIQ_2F_140_TCP,
    sample_tool_tcp,
)

if TYPE_CHECKING:
    import pytorch_kinematics as pk
    from embodichain.lab.sim.motion.expansion import (
        TrajectoryVariant,
        TrajectoryVariantSet,
    )
    from embodichain.lab.sim.atomic_skills import (
        AtomicSkillEngine,
        ResolvedSkillRequest,
        SkillInvocation,
        PlanningContext,
    )

RECORD_WIDTH, RECORD_HEIGHT = DEFAULT_RECORD_SIZE
VIEWER_WIDTH = 1600
VIEWER_HEIGHT = 900
AUTO_PLAY_RECORD_FPS = 20
AUTO_PLAY_RECORD_MAX_MEMORY = 2048
DEFAULT_AUTO_PLAY_LOOK_AT = (
    (-1.25, -1.15, 0.95),
    (-0.25, -0.02, 0.25),
    (0.0, 0.0, 1.0),
)
DEFAULT_AXIS_LEN = 0.06
DEFAULT_AXIS_SIZE = 0.003

GRIPPER_URDF_PATH = "DH_PGI_140_80/DH_PGI_140_80.urdf"
GRIPPER_HAND_JOINT_PATTERN = "gripper_finger1_joint_1"
ROBOTIQ_2F_140_URDF_PATH = "Robotiq/robotiq_arg2f_140/robotiq_arg2f_140.urdf"
ROBOTIQ_HAND_JOINT_PATTERN = r".*(?:finger|knuckle)_joint"
# DexSim canonicalizes the UR source URDF's rounded +/-6.2832 limits to +/-2*pi.
# Configure the solver with that physical range up front to avoid a no-op limit-sync
# warning during tutorial robot construction.
_UR_TUTORIAL_QPOS_LIMITS: tuple[tuple[float, float], ...] = tuple(
    (-2.0 * math.pi, 2.0 * math.pi) for _ in range(6)
)
DEFAULT_GRIPPER_CLOSE_QPOS = 0.036
# UR5/DH-PGI calibration for the 5 cm cube with one-way DexUni contacts.
DEXUNI_CUBE_CLOSE_QPOS = 0.013
NEWTON_GRASP_CONTACT_STIFFNESS = 4.0e4
NEWTON_GRASP_CONTACT_DAMPING = 4.0e2
# MuJoCo-Warp's default contact dimension (3) has no torsional friction.  A
# parallel-jaw grasp needs spin resistance as well as normal stiffness. Values
# were selected from Newton's native-contact examples and a fixed-seed
# Default-backend cube pick/place comparison. ``rolling_friction`` is retained
# for solvers/condim=6 that consume it; MuJoCo-Warp condim=4 activates
# torsional friction only. Keep this tutorial-local candidate profile on
# manipulation contact surfaces rather than using it as a world-wide Newton
# material.
NEWTON_GRASP_TORSIONAL_FRICTION = 0.1
NEWTON_GRASP_ROLLING_FRICTION = 0.01
# The official Newton native-contact grasp example uses condim=4 to retain
# torsional friction. The tutorial profile applies it just before replay.
NEWTON_NATIVE_CONTACT_DIMENSION = 4
# Native MuJoCo contacts need a short hold after the gripper first reaches its
# commanded grasp position. Keep this as a duration rather than a raw number of
# updates so the helper remains correct if a tutorial changes its control rate.
NEWTON_NATIVE_CONTACT_SETTLE_DURATION = 0.24
DEFAULT_TUTORIAL_LIGHT_POS = (1.0, 0.0, 3.0)
DEFAULT_TUTORIAL_SUN_DIRECTION = (0.0, 0.0, -1.0)
DEFAULT_TUTORIAL_SUN_INTENSITY = 5.0
_FRANKA_TUTORIAL_BASE_ROTATION = (0.0, 0.0, 180.0)
_GRIPPER_CONTACT_LINK_PATTERN = (
    r"(?:.*_)?(?:gripper_finger[12]_link_1|finger[12]_link|"
    r"(?:left|right)_(?:outer|inner)_(?:finger(?:_pad)?|knuckle))"
)
TOP_DOWN_EEF_ROTATION = (
    (-0.0539, -0.9985, -0.0022),
    (-0.9977, 0.0540, -0.0401),
    (0.0401, 0.0000, -0.9992),
)

TutorialCliFeature = Literal[
    "affordance_sampling",
    "trajectory_variants",
    "debug_state",
    "diagnose_plan",
    "grasp_sampling",
    "headless_play",
    "visualize_axes",
]
TutorialRobot = Literal["ur5", "franka", "ur10"]
TUTORIAL_ROBOTS: tuple[TutorialRobot, ...] = (
    "ur5",
    "franka",
    "ur10",
)
TutorialPlanner = Literal["toppra", "trapezoidal", "curobo"]
TUTORIAL_PLANNERS: tuple[TutorialPlanner, ...] = (
    "toppra",
    "trapezoidal",
    "curobo",
)


def create_tutorial_argument_parser(
    description: str,
    *,
    features: Collection[TutorialCliFeature] = (),
    default_device: str | None = None,
    default_renderer: str | None = None,
    default_planner: TutorialPlanner = "trapezoidal",
    robot_choices: Collection[str] = TUTORIAL_ROBOTS,
    default_robot: str | None = "ur5",
) -> argparse.ArgumentParser:
    """Create a launcher parser with the shared atomic-tutorial switches.

    Args:
        description: Command-line program description.
        features: Optional groups of tutorial-specific shared arguments.
        default_device: Optional device override for the launcher arguments.
        default_renderer: Optional renderer override for the launcher arguments.
        default_planner: Planner selected when ``--planner`` is omitted. The
            shared default is deterministic ``trapezoidal`` timing.
        robot_choices: Robot selectors owned by the calling walkthrough.
        default_robot: Default selector; ``None`` lets the caller select by task.

    Returns:
        The configured argument parser.

    Raises:
        ValueError: If ``default_planner`` is not a supported tutorial backend.
    """
    if default_planner not in TUTORIAL_PLANNERS:
        raise ValueError(
            f"default_planner must be one of {TUTORIAL_PLANNERS}, "
            f"got {default_planner!r}."
        )
    parser = argparse.ArgumentParser(description=description)
    add_sim_args_to_parser(parser)
    defaults = {}
    if default_device is not None:
        defaults["device"] = default_device
    if default_renderer is not None:
        defaults["renderer"] = default_renderer
    if defaults:
        parser.set_defaults(**defaults)

    parser.add_argument(
        "--auto_play",
        action="store_true",
        help="Skip prompts and record video. Use --headless alone for playback without recording.",
    )
    parser.add_argument(
        "--auto_play_video_path",
        type=str,
        default=None,
        help="Optional explicit MP4 path for auto-play recording.",
    )
    parser.add_argument(
        "--robot",
        choices=robot_choices,
        default=default_robot,
        help=(
            "Robot construction to use (default: %(default)s)."
            if default_robot is not None
            else "Override the example's robot selection."
        ),
    )
    parser.add_argument(
        "--planner",
        choices=TUTORIAL_PLANNERS,
        default=default_planner,
        help=(
            "Motion-planner backend: toppra, trapezoidal, or curobo "
            f"(default: {default_planner}). NeuralPlanner is not exposed "
            "by this tutorial selector."
        ),
    )
    if "debug_state" in features:
        parser.add_argument(
            "--debug_state",
            action="store_true",
            help="Log robot and object state during execution.",
        )
    if "diagnose_plan" in features:
        parser.add_argument(
            "--diagnose_plan",
            action="store_true",
            help="Plan and print diagnostics without playing the trajectory.",
        )
    if "grasp_sampling" in features:
        parser.add_argument(
            "--tcp-symmetry",
            choices=("z_roll_180", "none"),
            default="z_roll_180",
            help="Select between validated jaw rolls or use only the original side.",
        )
        parser.add_argument("--n_sample", type=int, default=10000)
        from examples.sim.atomic_skill.defaults import _add_closing_args

        _add_closing_args(parser)
    if "affordance_sampling" in features:
        parser.add_argument(
            "--affordance_branches",
            type=int,
            default=None,
            help="Number of Affordance branches and simulation rows; defaults to --num_envs.",
        )
        parser.add_argument(
            "--sampling_seed",
            type=int,
            default=0,
            help="Base seed for Affordance sampling streams.",
        )
        parser.add_argument(
            "--sampling_attempt",
            type=int,
            default=0,
            help="Explicit resampling-attempt identity (not a retry count).",
        )
    if "trajectory_variants" in features:
        parser.add_argument(
            "--trajectory_variants",
            type=int,
            default=None,
            help=(
                "How many variants to generate; defaults to --num_envs. It may "
                "exceed --num_envs, in which case only the first ones replay."
            ),
        )
        parser.add_argument(
            "--trajectory_variant_mode",
            choices=("joint_space", "task_space"),
            default="joint_space",
            help=(
                "Generate the established joint-space variants or project "
                "endpoint-preserving task-space deformations through trajectory IK."
            ),
        )
        variants = parser.add_argument_group(
            "advanced variant options",
            "Override the default augmentation policy. Omit them all and the "
            "expansion helpers enable every implemented factor themselves.",
        )
        variants.add_argument("--variant_seed", type=int, default=None)
        variants.add_argument(
            "--spatial_methods",
            nargs="+",
            choices=("joint_residual", "via_points"),
            default=None,
        )
        variants.add_argument("--via_count", type=int, default=None)
        variants.add_argument("--joint_offset_scale", type=float, default=None)
        variants.add_argument("--duration_scales", type=float, nargs="+", default=None)
        variants.add_argument("--dedup_tolerance", type=float, default=None)
        variants.add_argument("--no_redundancy", action="store_true")
        variants.add_argument(
            "--task_space_translation_m",
            type=float,
            default=0.04,
            help="Maximum horizontal task-space path offset in metres.",
        )
        variants.add_argument(
            "--task_space_rotation_rad",
            type=float,
            default=0.0,
            help="Maximum root-frame task-space rotation-vector norm in radians.",
        )
        variants.add_argument(
            "--variant_plot_dir",
            type=str,
            default=None,
            help="Write a joint-trajectory plot and a replay filmstrip here.",
        )
    if "headless_play" in features:
        parser.add_argument(
            "--headless_play",
            action="store_true",
            help="Execute trajectories without opening the viewer window.",
        )
    if "visualize_axes" in features:
        parser.add_argument(
            "--no_vis_eef_axis",
            action="store_true",
            help="Skip drawing target coordinate-frame markers.",
        )
    return parser


def parse_affordance_sampling_arguments(
    parser: argparse.ArgumentParser,
) -> argparse.Namespace:
    """Parse a sampling tutorial's arguments and map branches to environments.

    Args:
        parser: Tutorial parser with the ``affordance_sampling`` feature enabled.

    Returns:
        Parsed arguments with matching branch and environment counts.
    """
    args = parser.parse_args()
    if args.affordance_branches is None:
        args.affordance_branches = args.num_envs
    if args.affordance_branches < 1:
        parser.error("--affordance_branches must be positive.")
    if args.sampling_seed < 0:
        parser.error("--sampling_seed must be non-negative.")
    if args.sampling_attempt < 0:
        parser.error("--sampling_attempt must be non-negative.")
    if args.num_envs not in (1, args.affordance_branches):
        parser.error("--num_envs must be omitted or match --affordance_branches.")
    args.num_envs = args.affordance_branches
    return args


def create_affordance_sampling_context(
    args: argparse.Namespace,
) -> AffordanceSamplingContext | None:
    """Create caller-owned sampling identity for a parallel tutorial.

    Args:
        args: Validated arguments from :func:`parse_affordance_sampling_arguments`.

    Returns:
        Sampling context, or ``None`` for the nominal single branch.
    """
    if getattr(args, "run", None) is not None:
        return AffordanceSamplingContext(
            count=args.affordance_branches,
            seed=args.sampling_seed,
            # Branch identity stays independent of the batch/physical slot.
            branch_overrides=tuple(
                row if args.run.cfg.affordance_enabled else 0
                for row in range(args.run.cfg.variants)
            ),
        )
    if getattr(args, "affordance_branches", 1) == 1:
        return None
    return AffordanceSamplingContext(
        count=args.affordance_branches,
        seed=args.sampling_seed,
        attempt_id=args.sampling_attempt,
    )


def log_affordance_branch_diagnostics(plan: SkillPlan) -> None:
    """Log each named candidate selection or contact roll before replay.

    Args:
        plan: Action plan containing Affordance sampling metadata.
    """
    metadata = plan.diagnostics.metadata.get("affordance_sample", {})
    if not isinstance(metadata, dict) or not metadata:
        return
    samples = {"contact": metadata} if "roll" in metadata else metadata
    for name, sample in samples.items():
        if not isinstance(sample, dict):
            continue
        candidate_ids = sample.get("candidate_ids")
        reused = sample.get("reused")
        rolls = sample.get("roll")
        for row, success in enumerate(plan.plan_success.tolist()):
            if isinstance(candidate_ids, list) and isinstance(reused, list):
                detail = f"candidate_id={candidate_ids[row]}, reused={reused[row]}"
            elif isinstance(rolls, list):
                detail = f"roll={rolls[row]:.6f} rad"
            else:
                continue
            control_parts = sample.get("control_parts")
            if isinstance(control_parts, list):
                detail += f", control_part={control_parts[row]}"
            logger.log_info(
                f"Affordance branch {row} ({sample.get('key', name)}): "
                f"success={success}, {detail}."
            )


_JUNCTION_DUPLICATE_TOLERANCE = 1.0e-5


def _drop_skill_junctions(
    positions: torch.Tensor, intervals: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Remove the zero-duration sample each compiled action repeats at a join.

    Concatenating actions leaves the previous action's final waypoint and the
    next action's first waypoint at the same instant. That duplicate is not a
    timed waypoint, and leaving it in would make the reference look
    non-uniformly timed. A join that is not a duplicate is real motion in zero
    time, so it is refused rather than discarded.

    Args:
        positions: Reference joint positions with shape ``(N, dof)``.
        intervals: Arrival intervals with shape ``(N,)`` and ``intervals[0] == 0``.

    Returns:
        The compacted positions and intervals, plus a map from an original
        sample index to its compacted index, with one extra trailing entry.

    Raises:
        ValueError: If a zero-duration sample moves the robot.
    """
    keep = torch.ones(positions.shape[0], dtype=torch.bool)
    for index in range(1, positions.shape[0]):
        if float(intervals[index]) != 0:
            continue
        drift = float((positions[index] - positions[index - 1]).abs().max())
        if drift > _JUNCTION_DUPLICATE_TOLERANCE:
            raise ValueError(
                f"Sample {index} advances {drift:.3e} rad in zero time; the "
                "reference cannot be placed on a command clock."
            )
        keep[index] = False
    counts = torch.cumsum(keep.long(), 0)
    remap = torch.cat((torch.zeros(1, dtype=torch.long), counts))
    return positions[keep], intervals[keep], remap


def parse_trajectory_variant_arguments(
    parser: argparse.ArgumentParser,
) -> argparse.Namespace:
    """Parse a variant tutorial's arguments and map variants to environments.

    Args:
        parser: Tutorial parser with the ``trajectory_variants`` feature enabled.

    Returns:
        Parsed arguments with matching variant and environment counts.
    """
    args = parser.parse_args()
    if args.trajectory_variants is None:
        args.trajectory_variants = args.num_envs
    if args.trajectory_variants < 1:
        parser.error("--trajectory_variants must be positive.")
    if args.variant_seed is not None and args.variant_seed < 0:
        parser.error("--variant_seed must be non-negative.")
    if args.via_count is not None and args.via_count < 1:
        parser.error("--via_count must be positive.")
    if args.joint_offset_scale is not None and not 0 < args.joint_offset_scale <= 1:
        parser.error("--joint_offset_scale must lie in (0, 1].")
    if args.dedup_tolerance is not None and not 0 < args.dedup_tolerance <= 1:
        parser.error("--dedup_tolerance must lie in (0, 1].")
    for name in ("task_space_translation_m", "task_space_rotation_rad"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name} must be finite and non-negative.")
    if (
        args.trajectory_variant_mode == "task_space"
        and args.task_space_translation_m == 0
        and args.task_space_rotation_rad == 0
    ):
        parser.error(
            "task-space variants require a positive translation or rotation bound."
        )
    # Variants are generated from one reference, so their count is independent
    # of how many of them a run replays in parallel. Only default the two to
    # each other; an explicit --trajectory_variants may exceed --num_envs, and
    # the extra variants are then plotted without being executed.
    return args


def create_trajectory_variant_cfg(
    args: argparse.Namespace,
) -> "TrajectoryAugmentationCfg | None":
    """Return a variant override configuration, or ``None`` for the default.

    Asking for a number of variants needs no configuration; the expansion
    helpers enable every implemented factor the inputs support. Only an
    advanced flag rebuilds the policy.

    Args:
        args: Validated arguments from :func:`parse_trajectory_variant_arguments`.

    Returns:
        A decoded configuration, or ``None`` when no override was requested.
    """
    from embodichain.lab.sim.motion.expansion import (
        TrajectoryAugmentationCfg,
        default_variant_factors,
    )

    overrides = (
        args.variant_seed,
        args.spatial_methods,
        args.via_count,
        args.joint_offset_scale,
        args.duration_scales,
        args.dedup_tolerance,
    )
    if not args.no_redundancy and all(value is None for value in overrides):
        return None
    policy = default_variant_factors(
        seed=args.variant_seed or 0, redundancy=not args.no_redundancy
    )
    settings = policy.to_dict()
    spatial = settings["factors"]["spatial"]
    if args.spatial_methods is not None:
        spatial["method"] = list(args.spatial_methods)
    if args.via_count is not None:
        spatial["via_count"] = args.via_count
    if args.joint_offset_scale is not None:
        spatial["joint_offset_scale"] = args.joint_offset_scale
    if args.duration_scales is not None:
        settings["factors"]["timing"]["duration_scales"] = list(args.duration_scales)
    if args.dedup_tolerance is not None:
        settings["coverage"]["joint_dedup_normalized_tol"] = args.dedup_tolerance
    return TrajectoryAugmentationCfg.from_mapping(settings)


def _variant_arm_columns(robot: Robot, control_part: str) -> tuple[int, ...]:
    """Return the arm's joint columns in solver-Jacobian order.

    Declaring the controlled joints in solver order means a supplied Jacobian's
    columns already line up, so no permutation is needed anywhere else.
    """
    solver = robot.get_solver(control_part)
    solver_names = list(getattr(solver, "joint_names", None) or ())
    if not solver_names:
        raise RuntimeError(
            f"Control part {control_part!r} needs a solver that declares its "
            "joint names before posture variants can be planned."
        )
    robot_names = list(robot.joint_names)
    return tuple(robot_names.index(name) for name in solver_names)


def _tutorial_trajectory_template(
    compiled: CompiledTrajectory,
    robot: Robot,
    *,
    phase_kinds: Sequence[Mapping[str, str]],
    path_operators: tuple[str, ...],
    retimable: Sequence[Collection[str]] = (),
    include_retime: bool = False,
    control_part: str = "arm",
) -> tuple["TrajectoryTemplate", float]:
    """Convert a compiled tutorial plan to the shared expansion contract."""
    from embodichain.lab.sim.motion.expansion import TrajectoryPhase, TrajectoryTemplate

    arm_columns = _variant_arm_columns(robot, control_part)
    positions = compiled.trajectory.positions[0]
    intervals = compiled.trajectory.dt[0].clone()
    intervals[0] = 0
    positions, intervals, remap = _drop_skill_junctions(positions, intervals)
    spacing = intervals[1:]
    control_dt = float(spacing[0]) if spacing.numel() else 0.0
    if control_dt <= 0 or bool((spacing - control_dt).abs().max() > 1e-6):
        raise ValueError(
            "Trajectory expansion needs a reference on a fixed command clock; "
            "this action produced non-uniform arrival intervals."
        )
    phases = []
    for index, kinds in enumerate(phase_kinds):
        allowed = set(retimable[index]) if index < len(retimable) else set()
        for name, kind in kinds.items():
            segment = compiled.segment(index, name)
            start, stop = int(remap[segment.start]), int(remap[segment.stop])
            operators: tuple[str, ...] = ()
            if kind == "free":
                operators = path_operators + (
                    ("retime",) if include_retime and name in allowed else ()
                )
            phases.append(
                TrajectoryPhase(f"{index}_{name}", start, stop, kind, operators)
            )
    allowed_operators = path_operators + (("retime",) if include_retime else ())
    return (
        TrajectoryTemplate(
            source_id="atomic_skill_tutorial",
            source_revision=f"waypoints{positions.shape[0]}",
            template_id="tutorial_reference",
            joint_names=tuple(robot.joint_names),
            positions=positions,
            dt=intervals,
            phases=tuple(phases),
            allowed_operators=allowed_operators,
            controlled_joint_indices=arm_columns,
        ),
        control_dt,
    )


def expand_tutorial_trajectory_variants(
    compiled: CompiledTrajectory,
    robot: Robot,
    args: argparse.Namespace,
    *,
    phase_kinds: Sequence[Mapping[str, str]],
    retimable: Sequence[Collection[str]] = (),
    control_part: str = "arm",
) -> TrajectoryVariantSet:
    """Expand one compiled action into a distinct variant per simulation row.

    Phase boundaries come from the action's own named segments, so a tutorial
    declares only which of them may move. Contact segments stay locked, which
    is what keeps the planned waypoints exact.

    Args:
        compiled: Compiled trajectory whose segments annotate the reference.
        robot: Tutorial robot supplying joint limits and the arm solver.
        args: Validated variant arguments.
        phase_kinds: One mapping per compiled action, naming each segment
            ``free``, ``contact`` or ``hold``.
        retimable: Free segment names per compiled action that may also change
            duration. Restrict this when the tutorial triggers an event at a
            fixed step index.
        control_part: Control part whose joints the operators may move. The
            configuration's ``ik.task_rows`` selects which Jacobian rows the
            posture factor holds.

    Returns:
        The accepted variants, their factors and the rejection accounting.
    """
    from embodichain.lab.sim.motion.expansion import (
        SceneCase,
        expand_trajectory_variants,
    )

    path_operators = ("joint_residual", "via_points", "nullspace_residual")
    template, control_dt = _tutorial_trajectory_template(
        compiled,
        robot,
        phase_kinds=phase_kinds,
        path_operators=path_operators,
        retimable=retimable,
        include_retime=True,
        control_part=control_part,
    )
    arm_columns = template.controlled_joint_indices
    positions = template.positions
    cfg = create_trajectory_variant_cfg(args)
    jacobians = None
    if cfg is None or cfg.factors.ik.enabled:
        # Supply every spatial row; the configuration selects the constrained
        # ones, so the tutorial does not duplicate that decision.
        jacobians = robot.get_solver(control_part).get_jacobian(
            positions[:, list(arm_columns)]
        )
    return expand_trajectory_variants(
        template,
        cfg=cfg,
        case=SceneCase(
            scene_case_id="atomic_skill_tutorial",
            initial_state_id="tutorial_initial_state",
            scene_signature=str(robot.uid),
            task_id=control_part,
            robot_profile_id=getattr(args, "robot", "ur5"),
        ),
        count=args.trajectory_variants,
        joint_limits=robot.get_qpos_limits()[0],
        control_dt=control_dt,
        task_jacobians=jacobians,
    )


def expand_tutorial_task_space_variants(
    compiled: CompiledTrajectory,
    robot: Robot,
    args: argparse.Namespace,
    *,
    phase_kinds: Sequence[Mapping[str, str]],
    editable: Sequence[Collection[str]],
    control_part: str = "arm",
) -> "TrajectoryVariantSet":
    """Generate distinct endpoint-preserving task-space variants for replay.

    The nominal reference is row zero. Every later row samples horizontal TCP
    deformation in the selected free phases and projects all editable samples
    together through the production trajectory-IK API. Unlike the general
    row-assignment helper, this showcase route refuses to reuse rows: requesting
    nine variants either produces nine distinct trajectories or raises.

    Args:
        compiled: Compiled PickUp -> Place trajectory.
        robot: Tutorial robot supplying FK, Jacobians, and joint limits.
        args: Parsed tutorial arguments and task-space bounds.
        phase_kinds: Semantic phase kinds for each compiled action.
        editable: Free segment names that may receive task-space deformation.
        control_part: Kinematic control part to project.

    Returns:
        Exactly ``args.trajectory_variants`` distinct replay rows.
    """
    from dataclasses import replace
    from embodichain.lab.sim.motion.expansion import (
        TASK_SPACE_RESIDUAL_OPERATOR,
        SceneCase,
        TrajectoryAugmentationCfg,
        expand_trajectory_variants,
    )

    template, control_dt = _tutorial_trajectory_template(
        compiled,
        robot,
        phase_kinds=phase_kinds,
        path_operators=(),
        control_part=control_part,
    )
    selected_names = {
        f"{index}_{name}" for index, names in enumerate(editable) for name in names
    }
    known_free = {phase.phase_id for phase in template.phases if phase.kind == "free"}
    if not selected_names or not selected_names <= known_free:
        raise ValueError("editable task-space segments must name known free phases")
    template = replace(
        template,
        phases=tuple(
            (
                replace(phase, allowed_operators=(TASK_SPACE_RESIDUAL_OPERATOR,))
                if phase.phase_id in selected_names
                else phase
            )
            for phase in template.phases
        ),
        allowed_operators=(TASK_SPACE_RESIDUAL_OPERATOR,),
    )
    solver = robot.get_solver(control_part)
    if solver is None:
        raise RuntimeError(f"No kinematic solver is available for {control_part!r}.")

    def kinematics(qpos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        poses = solver.get_fk(qpos).to(qpos)
        tcp = torch.as_tensor(solver.get_tcp(), device=qpos.device, dtype=qpos.dtype)
        return poses, solver.get_jacobian(
            qpos,
            locations=tcp[:3, 3],
            jac_type="full",
        ).to(qpos)

    # Controller columns belong to the host and may use an authored command
    # range wider than raw simulated state limits. They are copied exactly.
    limits = robot.get_qpos_limits()[0].to(template.positions).clone()
    uncontrolled = sorted(
        set(range(template.positions.shape[1])) - set(template.controlled_joint_indices)
    )
    if uncontrolled:
        copied = template.positions[:, uncontrolled]
        margin = torch.finfo(copied.dtype).eps
        limits[uncontrolled, 0] = torch.minimum(
            limits[uncontrolled, 0], copied.min(0).values - margin
        )
        limits[uncontrolled, 1] = torch.maximum(
            limits[uncontrolled, 1], copied.max(0).values + margin
        )
    cfg = TrajectoryAugmentationCfg.from_mapping(
        {
            "seed": args.variant_seed or 0,
            "factors": {
                "task_space": {
                    "enabled": True,
                    "frame_id": f"{control_part}_tcp",
                    "translation_axes": [True, True, False],
                    "max_translation_m": args.task_space_translation_m,
                    "max_rotation_rad": args.task_space_rotation_rad,
                    "ik": {
                        "max_iterations": 32,
                        "damping": 0.05,
                        "step_size": 0.5,
                        "pos_eps": 1e-3,
                        "rot_eps": 1e-3,
                    },
                }
            },
            "coverage": {"joint_dedup_normalized_tol": args.dedup_tolerance or 1e-4},
        }
    )
    result = expand_trajectory_variants(
        template,
        case=SceneCase(
            "atomic_skill_tutorial",
            "tutorial_initial_state",
            str(robot.uid),
            "place",
            getattr(args, "robot", "ur5"),
        ),
        count=args.trajectory_variants,
        cfg=cfg,
        joint_limits=limits,
        control_dt=control_dt,
        kinematics=kinematics,
        max_attempts=max(16 * args.trajectory_variants, args.trajectory_variants),
    )
    if len(result.variants) != args.trajectory_variants:
        raise RuntimeError(
            f"Only {len(result.variants)} of {args.trajectory_variants} distinct task-space variants "
            f"survived {result.attempted} attempts: {result.rejected}."
        )
    return result


def log_trajectory_variant_diagnostics(
    result: TrajectoryVariantSet, requested: int
) -> None:
    """Log each accepted variant's factors and every rejected proposal.

    Args:
        result: Accepted variants and their rejection accounting.
        requested: Number of simulation rows that need a trajectory.
    """
    batch = result.candidates
    for row, variant in enumerate(result.variants):
        logger.log_info(
            f"Trajectory variant {row}: operator={_variant_operator_name(variant)}, "
            f"duration_scale={variant.duration_scale}, "
            f"profile={variant.timing_profile}, "
            f"samples={int(batch.valid_length[row])}, "
            f"family={batch.identities[row].geometry_family_id[:16]}."
        )
    if result.rejected:
        logger.log_info(
            f"Rejected {sum(result.rejected.values())} of {result.attempted} "
            f"proposals: {dict(sorted(result.rejected.items()))}."
        )
    if len(result.variants) < requested:
        logger.log_warning(
            f"Only {len(result.variants)} distinct variants survived for "
            f"{requested} rows; the remaining rows reuse earlier variants."
        )


def trajectory_variant_rows(
    result: TrajectoryVariantSet, num_envs: int
) -> TimedTrajectory:
    """Assign one accepted variant per simulation row, reusing when short.

    Arrival intervals are preserved so replay spends the planned number of
    physics steps on each waypoint instead of a fixed default.

    Args:
        result: Accepted variants padded to a common horizon.
        num_envs: Number of simulation rows to fill.

    Returns:
        A timed trajectory with one row per environment.
    """
    batch = result.candidates
    selection = [index % batch.positions.shape[0] for index in range(num_envs)]
    positions = batch.positions[selection].clone()
    return TimedTrajectory(
        positions=positions,
        velocities=None,
        accelerations=None,
        dt=batch.dt[selection].clone(),
        env_ids=torch.arange(num_envs, dtype=torch.long, device=positions.device),
    )


VARIANT_PLOT_DPI = 130


def _contact_phase_drift(result) -> float:
    """Return the largest contact-phase deviation of any variant.

    Contact phases are never retimed and never touched by an operator, so this
    should be zero. Reporting it turns the plot's visual claim into a number.

    Args:
        result: Accepted variants sharing one reference.

    Returns:
        The maximum absolute joint deviation, in radians.
    """
    batch = result.candidates
    reference = {phase.phase_id: phase for phase in batch.phases[0]}
    worst = 0.0
    for row in range(1, len(result.variants)):
        for phase in batch.phases[row]:
            source = reference.get(phase.phase_id)
            if source is None or phase.kind == "free":
                continue
            variant_window = batch.positions[row, phase.start_index : phase.stop_index]
            reference_window = batch.positions[
                0, source.start_index : source.stop_index
            ]
            if variant_window.shape != reference_window.shape:
                continue
            worst = max(worst, float((variant_window - reference_window).abs().max()))
    return worst


def _free_phase_deviation(result) -> float:
    """Return the largest free-phase deviation from the reference trajectory."""
    batch = result.candidates
    reference = {phase.phase_id: phase for phase in batch.phases[0]}
    worst = 0.0
    for row in range(1, len(result.variants)):
        for phase in batch.phases[row]:
            source = reference.get(phase.phase_id)
            if source is None or phase.kind != "free":
                continue
            variant_window = batch.positions[row, phase.start_index : phase.stop_index]
            reference_window = batch.positions[
                0, source.start_index : source.stop_index
            ]
            if variant_window.shape != reference_window.shape:
                continue
            worst = max(worst, float((variant_window - reference_window).abs().max()))
    return worst


def save_variant_joint_plot(
    result: TrajectoryVariantSet, robot: Robot, path: str | pathlib.Path
) -> None:
    """Plot every variant's controlled joints against time.

    Curves meet inside the shaded contact windows and separate between them,
    which is the claim variant expansion makes: the planned waypoints stay put
    while the free motion differs.

    Args:
        result: Accepted variants from :func:`expand_tutorial_trajectory_variants`.
        robot: Robot supplying joint names for the subplot titles.
        path: Destination ``.png`` path.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    batch = result.candidates
    joint_names = list(robot.joint_names)
    arm = [i for i, name in enumerate(joint_names) if "gripper" not in name]
    rows = (len(arm) + 2) // 3
    figure, axes = plt.subplots(rows, 3, figsize=(13, 3.1 * rows), sharex=True)
    flat = axes.flatten()
    drift = _contact_phase_drift(result)
    free_deviation = _free_phase_deviation(result)
    styles, groups = _variant_styles(result)
    for position, joint in enumerate(arm):
        axis = flat[position]
        for row in range(len(result.variants)):
            length = int(batch.valid_length[row])
            time = batch.dt[row, :length].cumsum(0).cpu()
            values = batch.positions[row, :length, joint].cpu()
            # Only the first subplot contributes to the shared legend.
            style = dict(styles[row])
            if position:
                style.pop("label", None)
            axis.plot(time, values, **style)
        # Shade every row's own contact window. Retimed rows reach theirs
        # later, so shading only the reference would misplace the bands.
        shaded = range(min(len(result.variants), VARIANT_CROWD_THRESHOLD))
        for row in shaded:
            elapsed = batch.dt[row, : int(batch.valid_length[row])].cumsum(0).cpu()
            for phase in batch.phases[row]:
                if phase.kind == "free":
                    continue
                axis.axvspan(
                    float(elapsed[phase.start_index]),
                    float(elapsed[phase.stop_index - 1]),
                    color="0.85",
                    alpha=0.45,
                    linewidth=0,
                    zorder=1,
                )
        axis.set_title(joint_names[joint], fontsize=10)
        axis.grid(alpha=0.3)
    for spare in range(len(arm), len(flat)):
        flat[spare].axis("off")
    for axis in flat[-3:]:
        axis.set_xlabel("time (s)")
    flat[0].set_ylabel("joint position (rad)")
    if groups is None:
        handles, labels = flat[0].get_legend_handles_labels()
        figure.legend(
            handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9
        )
    else:
        # Two legends, because a crowded plot encodes the geometry operator in
        # the colour and the timing signature in the dash pattern.
        for index, (title, anchor) in enumerate(
            (("path geometry", 0.27), ("timing", 0.73))
        ):
            handles, labels = _variant_legend_handles(
                groups["geometry" if index == 0 else "timing"]
            )
            figure.legend(
                handles,
                labels,
                title=title,
                loc="lower center",
                bbox_to_anchor=(anchor, 0.0),
                ncol=2,
                frameon=False,
                fontsize=9,
                title_fontsize=9,
            )
    figure.suptitle(
        f"Trajectory variants: max free-phase joint deviation {free_deviation:.2f} "
        f"rad; max shaded contact-phase deviation {drift:.2e} rad",
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0.1, 1, 0.97))
    destination = pathlib.Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=VARIANT_PLOT_DPI)
    plt.close(figure)
    logger.log_info(f"Saved variant joint plot to {destination}.")


def _variant_tool_paths(robot: Robot, result, control_part: str) -> list:
    """Return each variant's tool-centre path in the arena frame."""
    solver = robot.get_solver(control_part)
    columns = list(_variant_arm_columns(robot, control_part))
    batch = result.candidates
    paths = []
    for row in range(len(result.variants)):
        length = int(batch.valid_length[row])
        arm_qpos = batch.positions[row, :length][:, columns].to(robot.device)
        paths.append(solver.get_fk(arm_qpos)[:, :3, 3].detach().cpu())
    return paths


VARIANT_CROWD_THRESHOLD = 12
OPERATOR_COLOURS = {
    "none": "black",
    "joint_residual": "tab:blue",
    "via_points": "tab:orange",
    "nullspace_residual": "tab:green",
}
TIMING_DASHES = (
    (5, 2),
    (1, 1.4),
    (6, 2, 1, 2),
    (3, 1, 1, 1, 1, 1),
    (2, 2),
    (9, 2, 1, 2),
    (1, 3),
)
"""Dash patterns that distinguish timing variants once the legend is grouped."""


def _timing_linestyles(count: int) -> list:
    """Return ``count`` visually distinct line styles.

    Reusing a pattern would make two timing signatures look alike, which is
    what the grouped legend exists to avoid, so patterns past the table are
    stretched copies rather than repeats.

    Args:
        count: Number of distinct timing signatures to distinguish.

    Returns:
        One line style per signature, the first of them a plain line.
    """
    styles: list = ["-"]
    for index in range(max(count - 1, 0)):
        base = TIMING_DASHES[index % len(TIMING_DASHES)]
        stretch = 1.0 + 0.6 * (index // len(TIMING_DASHES))
        styles.append((0, tuple(round(value * stretch, 2) for value in base)))
    return styles[:count]


def _timing_key(variant) -> str:
    """Return a variant's timing signature, used as a legend entry."""
    return f"{variant.timing_profile} x{variant.duration_scale:g}"


def _variant_operator_name(variant: TrajectoryVariant) -> str:
    """Keep tool-path and combined factors visible in plot/log provenance."""
    operator = variant.spatial_operator
    if variant.task_space:
        return (
            "task_space_residual"
            if operator == "none"
            else f"task_space_residual+{operator}"
        )
    return operator


def _variant_styles(result) -> tuple[list, dict | None]:
    """Return per-variant plot keywords, grouping the legend when crowded.

    Naming a hundred variants individually produces an unreadable legend, so
    past a threshold the curves carry their provenance in two channels
    instead: colour names the spatial operator and the dash pattern names the
    timing signature. Every accepted variant therefore stays identifiable even
    when two of them share a geometry and differ only in their timing.

    Args:
        result: Accepted variants.

    Returns:
        One keyword mapping per variant, and the legend groups to draw when
        grouping was applied, or ``None`` when every variant is named directly.
    """
    from embodichain.lab.sim.motion.expansion import NOMINAL_OPERATOR

    if len(result.variants) <= VARIANT_CROWD_THRESHOLD:
        styles = [
            {
                "color": "black" if variant.is_nominal else None,
                "linewidth": 2.4 if variant.is_nominal else 1.3,
                "linestyle": "--" if variant.is_nominal else "-",
                "zorder": 3 if variant.is_nominal else 2,
                "label": (
                    "reference"
                    if variant.is_nominal
                    else f"{_variant_operator_name(variant)} {_timing_key(variant)}"
                ),
            }
            for variant in result.variants
        ]
        return styles, None

    timings = sorted({_timing_key(variant) for variant in result.variants})
    dashes = dict(zip(timings, _timing_linestyles(len(timings))))
    operators = sorted({_variant_operator_name(variant) for variant in result.variants})
    styles = []
    for variant in result.variants:
        nominal = variant.is_nominal
        styles.append(
            {
                "color": OPERATOR_COLOURS.get(_variant_operator_name(variant)),
                "linewidth": 2.6 if nominal else 0.9,
                "linestyle": "-" if nominal else dashes[_timing_key(variant)],
                "alpha": 1.0 if nominal else 0.35,
                "zorder": 3 if nominal else 2,
            }
        )
    groups = {
        "geometry": [
            ("reference", {"color": "black", "linewidth": 2.6}),
            *(
                (name, {"color": OPERATOR_COLOURS.get(name), "linewidth": 1.8})
                for name in operators
                if name != NOMINAL_OPERATOR
            ),
        ],
        "timing": [
            (key, {"color": "0.35", "linewidth": 1.4, "linestyle": dashes[key]})
            for key in timings
        ],
    }
    return styles, groups


def _variant_legend_handles(entries: list) -> tuple[list, list]:
    """Build proxy lines for one grouped legend column."""
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], **style) for _, style in entries]
    return handles, [label for label, _ in entries]


def _waypoint_tool_positions(result, paths: list) -> torch.Tensor:
    """Return each variant's tool position at every annotated phase boundary.

    Phase endpoints are the waypoints the operators must leave alone, so
    stacking them across variants turns "the waypoints did not move" into
    something measurable.

    Args:
        result: Accepted variants sharing one phase structure.
        paths: Per-variant tool paths in the arena frame.

    Returns:
        Positions with shape ``(rows, boundaries, 3)``.
    """
    batch = result.candidates
    stacked = []
    for row in range(len(result.variants)):
        indices: list[int] = []
        for phase in batch.phases[row]:
            indices.extend((phase.start_index, phase.stop_index - 1))
        stacked.append(paths[row][indices])
    return torch.stack(stacked)


def _robot_link_points(robot: Robot, control_part: str) -> torch.Tensor:
    """Return the arm's link origins at the robot's current configuration.

    The chain continues past the control part into the tool so the drawing
    reaches the point the paths start from. Fingers branch off it and would
    fold the polyline back on itself, so they are left out.
    """
    part = list(robot.get_link_names(control_part) or [])
    tail = [
        name
        for name in (robot.link_names or [])
        if name not in part and "finger" not in name
    ]
    names = part + tail
    points: list[torch.Tensor] = []
    for name in names:
        try:
            pose = robot.get_link_pose(name, to_matrix=True)
        except Exception:  # A control part may name a frame without a body.
            continue
        points.append(pose[0, :3, 3].detach().cpu())
    return torch.stack(points)


def _draw_ground_box(axis, centre: torch.Tensor, size: Sequence[float]) -> None:
    """Draw a solid box centred on ``centre`` with full extents ``size``."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    half = [0.5 * float(value) for value in size]
    lower = [float(centre[index]) - half[index] for index in range(3)]
    upper = [float(centre[index]) + half[index] for index in range(3)]
    x0, y0, z0 = lower
    x1, y1, z1 = upper
    faces = [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]
    axis.add_collection3d(
        Poly3DCollection(
            faces, facecolor="0.55", edgecolor="0.25", alpha=0.75, linewidths=0.6
        )
    )


def save_tool_path_view(
    robot: Robot,
    result: TrajectoryVariantSet,
    path: str | pathlib.Path,
    *,
    target_object: RigidObject | None = None,
    object_size: Sequence[float] = (0.05, 0.05, 0.05),
    control_part: str = "arm",
) -> None:
    """Draw every variant's tool path beside the arm's starting configuration.

    Stars mark the annotated waypoints, and every variant draws its own, so a
    waypoint an operator had moved would show up as a scattered cluster rather
    than a single star.

    Args:
        robot: Robot whose arm solver supplies forward kinematics. Its current
            configuration is drawn, so call this before replaying anything.
        result: Accepted variants from :func:`expand_tutorial_trajectory_variants`.
        path: Destination ``.png`` path.
        target_object: Optional manipulated object, drawn at its current pose.
        object_size: Full extents of that object, in metres.
        control_part: Control part whose tool path is drawn.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = _variant_tool_paths(robot, result, control_part)
    batch = result.candidates
    lowest = min(float(tool[:, 2].min()) for tool in paths)
    waypoints = _waypoint_tool_positions(result, paths)
    spread = float(
        (waypoints.max(dim=0).values - waypoints.min(dim=0).values).abs().max()
    )
    links = _robot_link_points(robot, control_part)
    centre = (
        None
        if target_object is None
        else target_object.get_local_pose(to_matrix=True)[0, :3, 3].detach().cpu()
    )

    figure = plt.figure(figsize=(9.5, 7.4))
    space = figure.add_subplot(1, 1, 1, projection="3d")

    space.plot(
        links[:, 0],
        links[:, 1],
        links[:, 2],
        color="0.25",
        linewidth=4.0,
        marker="o",
        markersize=6,
        markerfacecolor="0.85",
        solid_capstyle="round",
        label="arm at its starting configuration",
        zorder=1,
    )
    if centre is not None:
        _draw_ground_box(space, centre, object_size)

    styles, groups = _variant_styles(result)
    for row, variant in enumerate(result.variants):
        tool = paths[row]
        space.plot(tool[:, 0], tool[:, 1], tool[:, 2], **styles[row])
        marks = waypoints[row]
        space.plot(
            marks[:, 0],
            marks[:, 1],
            marks[:, 2],
            color="0.15",
            marker="*",
            markersize=14,
            markerfacecolor="gold",
            markeredgecolor="0.15",
            markeredgewidth=0.7,
            linestyle="none",
            zorder=6,
            label="waypoints" if row == 0 else None,
        )

    stacked = torch.cat(paths + [links])
    bounds = torch.stack((stacked.min(dim=0).values, stacked.max(dim=0).values))
    if centre is not None:
        extent = torch.tensor(object_size, dtype=bounds.dtype) * 0.5
        bounds[0] = torch.minimum(bounds[0], centre - extent)
        bounds[1] = torch.maximum(bounds[1], centre + extent)
    margin = 0.06
    space.set_xlim(float(bounds[0, 0]) - margin, float(bounds[1, 0]) + margin)
    space.set_ylim(float(bounds[0, 1]) - margin, float(bounds[1, 1]) + margin)
    space.set_zlim(0.0, float(bounds[1, 2]) + margin)
    # Keep the three axes to scale so the arm and the paths are comparable.
    space.set_box_aspect(
        tuple(
            max(float(bounds[1, index] - bounds[0, index]), 0.15) for index in range(3)
        )
    )
    space.locator_params(nbins=5)
    space.view_init(elev=24, azim=-70)
    space.set_xlabel("x (m)")
    space.set_ylabel("y (m)")
    space.set_zlabel("z (m)")
    handles, labels = space.get_legend_handles_labels()
    if groups is not None:
        for entries in (groups["geometry"], groups["timing"]):
            extra, names = _variant_legend_handles(entries)
            handles.extend(extra)
            labels.extend(names)
    space.legend(handles, labels, loc="upper left", fontsize=8, framealpha=0.85)
    space.set_title(
        "Tool paths of every trajectory variant\n"
        f"stars are the annotated waypoints and spread by {spread:.1e} m; "
        f"the lowest tool centre stays {lowest * 100:.1f} cm above the ground",
        fontsize=10,
    )
    figure.tight_layout()
    destination = pathlib.Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=VARIANT_PLOT_DPI)
    plt.close(figure)
    logger.log_info(f"Saved tool-path view to {destination}.")


def _tutorial_physics_cfg(
    backend: Literal["default", "newton"],
    *,
    gripper: str | None = None,
) -> PhysicsBackendCfg:
    """Build the shared physics configuration for atomic-skill tutorials.

    DexUni retains MuJoCo articulation drives. Revo1 uses the same two-way
    contact response for hand validation and mounted execution.
    """
    physics_cfg = physics_cfg_for_backend(backend)
    if isinstance(physics_cfg, NewtonPhysicsCfg):
        # Keep 0.5 ms internal solver steps for stable robot contacts. Newton's
        # tuning guide recommends reducing the solver interval for stiff
        # contacts and fast-changing manipulator loads. DexSim sizes
        # contact/constraint buffers from the finalized scene, including the
        # contact dimensions authored on gripper and object surfaces.
        # Retain the existing MuJoCo articulation tuning. Free-body contacts
        # remain VBD-owned and do not inherit these MuJoCo contact options.
        physics_cfg.num_substeps = 20
        physics_cfg.collision_cfg = None
        physics_cfg.solver_cfg = {
            "solver_type": "dexuni",
            "mujoco_options": {
                "solver": "newton",
                "integrator": "implicitfast",
                "iterations": 20,
                "ls_iterations": 100,
                "cone": "elliptic",
                "impratio": 1_000.0,
                "enable_multiccd": True,
            },
        }
        if gripper == "revo1":
            # Carry tangential contact history across steps during a held grasp.
            physics_cfg.solver_cfg.update(
                coupling="two_way",
                vbd_options={
                    "rigid_contact_history": True,
                    "rigid_avbd_contact_alpha": 0.5,
                    "friction_epsilon": 1e-4,
                },
                collision_options={"contact_matching": "latest"},
            )
    return physics_cfg


def create_tutorial_simulation(
    args: argparse.Namespace,
    *,
    arena_space: float = 2.5,
    sun_direction: Sequence[float] = DEFAULT_TUTORIAL_SUN_DIRECTION,
    default_num_substeps: int | None = None,
    newton_solver_options: Mapping[str, object] | None = None,
) -> SimulationManager:
    """Create the shared simulation setup used by atomic-skill tutorials.

    Args:
        args: Parsed launcher arguments containing environment count, device,
            and renderer selections.
        arena_space: Spacing between parallel simulation arenas in meters.
        sun_direction: Direction of the single global sun light. The vector
            points from the light toward the scene.
        default_num_substeps: Native contact steps per manager step on the
            Default backend. Omit to retain the backend's configuration.
        newton_solver_options: Scene-specific Newton solver options, applied
            before model construction.

    Returns:
        A simulation manager with the tutorial key light configured.
    """
    if (
        getattr(args, "run", None) is None
        and getattr(args, "auto_play", False)
        and args.renderer == "no-render"
    ):
        raise ValueError(
            "--auto_play records video and requires a renderer. "
            "Use --headless without --auto_play for playback with --renderer no-render."
        )
    physics_cfg = _tutorial_physics_cfg(
        getattr(args, "physics", "default"), gripper=getattr(args, "gripper", None)
    )
    if isinstance(physics_cfg, DefaultPhysicsCfg) and default_num_substeps is not None:
        physics_cfg.num_substeps = default_num_substeps
    elif getattr(args, "gripper", None) == "so101":
        # Keep replay and grasp validation on the same integration interval.
        physics_cfg.num_substeps = (
            16 if isinstance(physics_cfg, NewtonPhysicsCfg) else 4
        )
    if newton_solver_options is not None:
        if not isinstance(physics_cfg, NewtonPhysicsCfg):
            raise ValueError("Newton solver options require the Newton backend.")
        physics_cfg.solver_cfg = {**physics_cfg.solver_cfg, **newton_solver_options}
    if (
        getattr(args, "arena_space", None) is not None
        and getattr(args, "run", None) is not None
    ):
        arena_space = args.arena_space
    sim = SimulationManager(
        SimulationManagerCfg(
            width=VIEWER_WIDTH,
            height=VIEWER_HEIGHT,
            headless=True,
            num_envs=args.num_envs,
            **_demo_device_kwargs(args),
            physics_cfg=physics_cfg,
            render_cfg=RenderCfg(renderer=args.renderer),
            physics_dt=1.0 / 100.0,
            arena_space=arena_space,
            visualization=visualization_cfg_from_args(args),
        )
    )
    if sim.has_native_renderer:
        sim.add_light(
            cfg=LightCfg(
                uid="main_light",
                light_type="sun",
                color=(0.6, 0.6, 0.6),
                intensity=DEFAULT_TUTORIAL_SUN_INTENSITY,
                direction=tuple(sun_direction),
            )
        )
    return sim


def run_tutorial(main: Callable[[], None]) -> None:
    """Run a tutorial entry point and release its simulation at top level.

    ``SimulationManager.destroy`` defers native cleanup because action and
    planner locals may still retain wrapped C++ objects. Calling it only after
    ``main`` has unwound makes the cleanup deterministic and avoids native
    teardown during Python interpreter finalization.

    Args:
        main: Zero-argument tutorial entry point.
    """
    interrupted = False
    try:
        try:
            main()
        except KeyboardInterrupt:
            # Handle Ctrl+C before native cleanup.  An active traceback keeps
            # main() locals (including borrowed C++ material wrappers) alive;
            # destroying World first would make their later destructors unsafe.
            interrupted = True
            logger.log_info("Tutorial interrupted; shutting down cleanly.")
    finally:
        if SimulationManager.is_instantiated():
            sim = SimulationManager.get_instance()
            if not getattr(sim, "_is_constructed", False):
                SimulationManager.reset(getattr(sim, "instance_id", 0))
            else:
                if sim.is_window_recording():
                    sim.stop_window_record()
                sim.wait_window_record_saves()
                sim.destroy(exit_process=False)
                SimulationManager.flush_cleanup_queue()

    if interrupted:
        raise SystemExit(130)


def add_ur5_gripper_robot(
    sim: SimulationManager,
    init_pos: Sequence[float] = (0.0, 0.0, 0.0),
    init_qpos: Sequence[float] | None = None,
    tcp_z: float | None = None,
    *,
    tcp_point: ToolPoint = "default",
) -> Robot:
    """Add the standard UR5 plus PGI gripper tutorial robot.

    Args:
        sim: Simulation manager that owns the robot.
        init_pos: Root position of the robot in its arena.
        tcp_z: Explicit Python calibration override; omission uses the fixture preset.
        tcp_point: Named tool point in the UR5/PGI fixture preset.

    Returns:
        The added robot instance.
    """
    robot_cfg = create_ur5_gripper_robot_cfg(
        init_pos=init_pos,
        init_qpos=init_qpos,
        tcp_z=tcp_z,
        tcp_point=tcp_point,
    )
    configure_newton_gripper_contacts(sim, robot_cfg)
    return sim.add_robot(cfg=robot_cfg)


def add_ur5_handle_robot(
    sim: SimulationManager, *, arm_stiffness: float | None = None
) -> Robot:
    """Add the UR5/PGI fixture for pulling an articulated handle under load.

    Args:
        sim: Simulation that owns the handle scene.
        arm_stiffness: Optional arm drive stiffness for tracking a constrained handle.

    Returns:
        The mounted robot shared by Slide and OpenDoor.
    """
    robot_cfg = create_ur5_gripper_robot_cfg(
        init_qpos=[0.0, -1.57, 1.57, -3.14, -1.57, 0.0, 0.0, 0.0],
        tcp_point="grasp",
    )
    if arm_stiffness is not None:
        robot_cfg.joint_drive_props.stiffness["arm"] = arm_stiffness
    # Retain pad pressure under load at the width-specific closing target.
    robot_cfg.joint_drive_props.stiffness[GRIPPER_HAND_JOINT_PATTERN] = 5e3
    robot_cfg.joint_drive_props.damping[GRIPPER_HAND_JOINT_PATTERN] = 5e2
    if not sim.is_newton_backend:
        # Match the rigid finger coupling used by the default validation rig.
        robot_cfg.mimic_compliance = {
            GRIPPER_HAND_JOINT_PATTERN: MimicComplianceCfg(
                natural_frequency=0.0, damping_ratio=0.0
            )
        }
    configure_newton_gripper_contacts(sim, robot_cfg)
    return sim.add_robot(cfg=robot_cfg)


def add_tutorial_robot(
    sim: SimulationManager,
    robot_type: TutorialRobot,
    init_pos: Sequence[float] = (0.0, 0.0, 0.0),
    init_qpos: Sequence[float] | None = None,
    *,
    newton_gripper_friction: float | None = None,
    arm_damping: float | None = None,
    **kwargs: object,
) -> Robot:
    """Add a selected tutorial robot with the shared PGI gripper.

    Args:
        sim: Simulation manager that owns the robot.
        robot_type: Tutorial robot family to construct.
        init_pos: Root position of the robot in its arena.
        init_qpos: Optional full robot joint configuration.
        newton_gripper_friction: Optional sliding friction for gripper links.
        arm_damping: Optional arm drive damping applied before spawning.

    Returns:
        The added robot instance.

    Raises:
        ValueError: If ``robot_type`` is not supported.
    """
    robot_cfg = create_tutorial_robot_cfg(
        robot_type,
        init_pos=init_pos,
        init_qpos=init_qpos,
        **kwargs,
    )
    if arm_damping is not None:
        robot_cfg.joint_drive_props.damping["arm"] = arm_damping
    configure_newton_gripper_contacts(sim, robot_cfg, friction=newton_gripper_friction)
    return sim.add_robot(cfg=robot_cfg)


def create_tutorial_motion_generator(
    robot: Robot,
    planner: TutorialPlanner = "trapezoidal",
) -> MotionGenerator:
    """Create a selected non-neural motion generator for a tutorial robot.

    The selector intentionally mirrors the planner types that are usable from
    the atomic-skill tutorials. ``NeuralPlanner`` is omitted because it needs
    a model-specific ONNX configuration and is not a drop-in backend for these
    examples.

    Args:
        robot: Robot whose trajectories will be planned.
        planner: Planner backend to construct.

    Returns:
        The configured motion generator for ``planner``.

    Raises:
        ValueError: If ``planner`` is not one of the supported tutorial
            backends.
    """
    planner_cfg_types = {
        "toppra": ToppraPlannerCfg,
        "trapezoidal": TrapezoidalPlannerCfg,
        "curobo": CuroboPlannerCfg,
    }
    if planner not in TUTORIAL_PLANNERS:
        raise ValueError(
            f"Unsupported tutorial planner {planner!r}; "
            f"choose one of {TUTORIAL_PLANNERS}."
        )
    planner_cfg = planner_cfg_types[planner](robot_uid=robot.uid)
    return MotionGenerator(cfg=MotionGenCfg(planner_cfg=planner_cfg))


def create_toppra_motion_generator(
    robot: Robot,
    planner: TutorialPlanner = "toppra",
) -> MotionGenerator:
    """Create a tutorial motion generator, defaulting to TOPPRA.

    ``planner`` keeps this historical helper compatible while allowing a
    tutorial to opt into the shared command-line selector.

    Args:
        robot: Robot whose trajectories will be planned.
        planner: Planner backend to construct.

    Returns:
        The configured motion generator.
    """
    return create_tutorial_motion_generator(robot, planner)


def create_tutorial_rigid_body_physics(
    *,
    mass: float | None = None,
    static_friction: float | None = None,
    dynamic_friction: float | None = None,
    restitution: float | None = None,
    linear_damping: float | None = None,
    angular_damping: float | None = None,
    max_depenetration_velocity: float | None = None,
    enable_ccd: bool | None = None,
    min_position_iters: int | None = None,
    min_velocity_iters: int | None = None,
    contact_offset: float | None = None,
    rest_offset: float | None = None,
    newton_contact: bool = False,
) -> RigidBodyPhysicsCfg:
    """Create portable rigid-body physics for an atomic-skill tutorial.

    Material and mass values apply to both physics backends. The remaining
    values are retained in the Default-backend configuration group; Newton
    safely ignores those properties because it has no equivalent controls.
    Set ``newton_contact`` only for a manipulation contact surface in a Newton
    scene to use the task-scoped stiffness, damping, and torsional/rolling
    friction profile used by the drawer tutorial.

    Args:
        newton_contact: Whether to add the Newton-only contact stiffness and
            damping and torsional/rolling friction used on grasped or directly
            manipulated objects.

    Returns:
        Grouped physics configuration accepted by both tutorial backends.
    """
    rigid_values = (
        linear_damping,
        angular_damping,
        max_depenetration_velocity,
        enable_ccd,
        min_position_iters,
        min_velocity_iters,
    )
    collision_values = (contact_offset, rest_offset)
    material_values = (static_friction, dynamic_friction, restitution)
    return RigidBodyPhysicsCfg(
        mass_props=MassPropertiesCfg(mass=mass) if mass is not None else None,
        rigid_props=(
            DefaultRigidBodyPropertiesCfg(
                linear_damping=linear_damping,
                angular_damping=angular_damping,
                max_depenetration_velocity=max_depenetration_velocity,
                enable_ccd=enable_ccd,
                min_position_iters=min_position_iters,
                min_velocity_iters=min_velocity_iters,
            )
            if any(value is not None for value in rigid_values)
            else None
        ),
        collision_props=(
            (
                NewtonCollisionPropertiesCfg(
                    contact_offset=contact_offset,
                    rest_offset=rest_offset,
                    condim=NEWTON_NATIVE_CONTACT_DIMENSION,
                )
                if newton_contact
                else CollisionPropertiesCfg(
                    contact_offset=contact_offset,
                    rest_offset=rest_offset,
                )
            )
            if newton_contact or any(value is not None for value in collision_values)
            else None
        ),
        material_props=(
            (
                NewtonRigidBodyMaterialCfg(
                    static_friction=static_friction,
                    dynamic_friction=dynamic_friction,
                    restitution=restitution,
                    ke=NEWTON_GRASP_CONTACT_STIFFNESS,
                    kd=NEWTON_GRASP_CONTACT_DAMPING,
                    torsional_friction=NEWTON_GRASP_TORSIONAL_FRICTION,
                    rolling_friction=NEWTON_GRASP_ROLLING_FRICTION,
                )
                if newton_contact
                else RigidBodyMaterialCfg(
                    static_friction=static_friction,
                    dynamic_friction=dynamic_friction,
                    restitution=restitution,
                )
            )
            if newton_contact or any(value is not None for value in material_values)
            else None
        ),
    )


def configure_newton_link_contacts(
    sim: SimulationManager,
    articulation_cfg: ArticulationCfg,
    *,
    group_name: str,
    link_names_expr: list[str],
) -> None:
    """Apply the tutorial Newton contact material to selected articulation links."""
    if not sim.is_newton_backend:
        return

    articulation_cfg.link_attrs = {
        **(articulation_cfg.link_attrs or {}),
        group_name: LinkPhysicsOverrideCfg(
            link_names_expr=link_names_expr,
            attrs=RigidBodyPhysicsCfg(
                collision_props=NewtonCollisionPropertiesCfg(
                    condim=NEWTON_NATIVE_CONTACT_DIMENSION,
                ),
                material_props=NewtonRigidBodyMaterialCfg(
                    ke=NEWTON_GRASP_CONTACT_STIFFNESS,
                    kd=NEWTON_GRASP_CONTACT_DAMPING,
                    torsional_friction=NEWTON_GRASP_TORSIONAL_FRICTION,
                    rolling_friction=NEWTON_GRASP_ROLLING_FRICTION,
                ),
            ),
        ),
    }


def configure_newton_gripper_contacts(
    sim: SimulationManager,
    robot_cfg: RobotCfg,
    *,
    friction: float | None = None,
) -> None:
    """Configure Newton gripper contacts and recompute their source inertia.

    Args:
        sim: Simulation manager that owns the robot.
        robot_cfg: Robot configuration to update before spawning.
        friction: Optional static and dynamic sliding-friction coefficient.
    """
    if not sim.is_newton_backend:
        if friction is not None:
            raise ValueError("Newton gripper friction requires the Newton backend.")
        return

    configure_newton_link_contacts(
        sim,
        robot_cfg,
        group_name="newton_gripper_contacts",
        link_names_expr=[_GRIPPER_CONTACT_LINK_PATTERN],
    )
    attrs = robot_cfg.link_attrs["newton_gripper_contacts"].attrs
    attrs.mass_props = MassPropertiesCfg(recompute_inertia=True)
    if friction is not None:
        attrs.material_props.static_friction = friction
        attrs.material_props.dynamic_friction = friction


def create_trapezoidal_motion_generator(
    robot: Robot,
    planner: TutorialPlanner = "trapezoidal",
) -> MotionGenerator:
    """Create a tutorial motion generator, defaulting to trapezoidal timing.

    Args:
        robot: Robot whose trajectories will be planned.
        planner: Planner backend to construct.

    Returns:
        The configured motion generator.
    """
    return create_tutorial_motion_generator(robot, planner)


def create_curobo_motion_generator(
    robot: Robot,
    planner: TutorialPlanner = "curobo",
    *,
    use_cuda_graph: bool = True,
) -> MotionGenerator:
    """Create a cuRobo-backed motion generator for a tutorial robot.

    Args:
        robot: Robot whose trajectories will be planned.
        planner: Planner backend to construct. The default preserves the
            historical cuRobo helper behavior.
        use_cuda_graph: Whether cuRobo may capture CUDA graphs. Disable this
            when the tutorial uses Newton physics, which owns CUDA graph
            capture on the same device.

    Returns:
        The configured motion generator.
    """
    if planner != "curobo":
        return create_tutorial_motion_generator(robot, planner)
    return MotionGenerator(
        cfg=MotionGenCfg(
            planner_cfg=CuroboPlannerCfg(
                robot_uid=robot.uid,
                use_cuda_graph=use_cuda_graph,
            )
        )
    )


def get_hand_open_close_qpos(
    robot: Robot,
    *,
    hand_control_part: str = "eef",
    close_qpos: float | Sequence[float] = DEFAULT_GRIPPER_CLOSE_QPOS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return open and closed positions for a tutorial parallel gripper.

    PGI and PGC hands use their lower position limit as the open command. A Robotiq
    2F-140 hand is recognized from its six expanded finger/knuckle joint names;
    its open command is zero and a scalar close magnitude is negated for the
    three knuckle joints according to the URDF mimic directions. Supplying a
    sequence always uses those explicit signed per-joint positions.

    Args:
        robot: Robot containing the gripper control part.
        hand_control_part: Name of the gripper control part.
        close_qpos: Desired scalar close magnitude or explicit per-joint closed
            positions, clamped to joint limits.

    Returns:
        Open and closed joint-position tensors on the robot device.
    """
    hand_limits = robot.get_qpos_limits(name=hand_control_part)[0].to(
        device=robot.device, dtype=torch.float32
    )
    hand_joint_names = tuple(robot.cfg.control_parts.get(hand_control_part, ()))
    is_robotiq_2f_140 = len(hand_joint_names) == 6 and all(
        re.fullmatch(ROBOTIQ_HAND_JOINT_PATTERN, joint_name)
        for joint_name in hand_joint_names
    )
    if isinstance(close_qpos, Sequence) and not isinstance(close_qpos, (str, bytes)):
        hand_close = torch.as_tensor(
            close_qpos,
            device=robot.device,
            dtype=torch.float32,
        )
        if hand_close.shape != (hand_limits.shape[0],):
            raise ValueError(
                "close_qpos must contain one value per hand joint; expected "
                f"{hand_limits.shape[0]}, got {tuple(hand_close.shape)}."
            )
    else:
        hand_close = torch.full_like(hand_limits[:, 1], float(close_qpos))
        if is_robotiq_2f_140:
            directions = torch.tensor(
                [
                    -1.0 if "knuckle_joint" in joint_name else 1.0
                    for joint_name in hand_joint_names
                ],
                device=robot.device,
                dtype=torch.float32,
            )
            hand_close = hand_close * directions
    hand_open = (
        torch.zeros_like(hand_limits[:, 0]) if is_robotiq_2f_140 else hand_limits[:, 0]
    )
    return hand_open, torch.clamp(
        hand_close,
        min=hand_limits[:, 0],
        max=hand_limits[:, 1],
    )


def handle_validation_attrs(articulation: Articulation, link_name: str) -> dict:
    """Collect physical properties for validating a handle in isolation.

    Args:
        articulation: Spawned drawer or microwave.
        link_name: Link whose mesh is used for grasp sampling.

    Returns:
        Body properties with the link contact overrides and measured mass.
    """
    cfg = articulation.cfg
    attrs = cfg.attrs.to_dict()
    if cfg.link_attrs:
        from embodichain.lab.sim.utility.sim_utils import _resolve_link_physics_groups

        groups = _resolve_link_physics_groups(articulation.link_names, cfg.link_attrs)
        if override := groups.get(link_name):
            for group, fields in override.attrs.to_dict().items():
                if fields is not None:
                    attrs[group] = (attrs.get(group) or {}) | {
                        k: v for k, v in fields.items() if v is not None
                    }
    attrs["mass_props"] = {"mass": articulation.get_mass(link_name, env_ids=[0]).item()}
    return attrs


def create_antipodal_semantics(
    obj: RigidObject,
    *,
    label: str,
) -> ObjectSemantics:
    """Describe a rigid object using target-local antipodal geometry.

    Args:
        obj: Rigid object that will be grasped.
        label: Human-readable object category.
    Returns:
        Object semantics with mesh data stored only on its affordance.
    """
    vertices = obj.get_vertices(env_ids=[0], scale=True)[0]
    triangles = obj.get_triangles(env_ids=[0])[0]
    attrs = obj.cfg.attrs.to_dict()
    shape = obj.cfg.shape
    if isinstance(shape, MeshCfg) and shape.collision is not None:
        attrs["collision"] = shape.collision.to_dict()
    return ObjectSemantics(
        label=label,
        geometry={},
        affordance=AntipodalAffordance(
            mesh_vertices=vertices,
            mesh_triangles=triangles,
            validation_attrs=attrs,
        ),
        entity_id=obj.uid,
    )


def create_parallel_jaw_grasp_pose_generator(
    *,
    n_sample: int,
    force_refresh: bool,
    robot: Robot,
    arm_control_part: str = "arm",
    collision_geometry: FixedGripperCollisionGeometry | None = None,
    gripper_data: dict[str, object] | None = None,
    hand_commands: tuple[Sequence[float], Sequence[float]] | None = None,
    tcp_symmetry: str = "z_roll_180",
    approach_direction_samples: int = 4,
    validation_support_up_axis: tuple[float, float, float] | None = None,
    validation_approach_directions: (
        tuple[tuple[float, float, float], ...] | None
    ) = None,
) -> AntipodalGraspPoseGenerator:
    """Create a standalone generator for the sample's mounted gripper.

    Args:
        n_sample: Number of antipodal contact-pair samples.
        force_refresh: Whether to regenerate cached object annotations.
        robot: Actual mounted robot supplying the runtime TCP calibration.
        arm_control_part: Arm whose mounted tool is sampled.
        collision_geometry: Explicit geometry for custom/native embodiments.
        gripper_data: Explicit contact aperture; omission uses the mounted tool.
        hand_commands: Mounted open and grasp positions in native control-part order.
        tcp_symmetry: Planning policy for independently validated jaw rolls.
        approach_direction_samples: Candidate approach draws; the fixed-scene
            CLI uses one to isolate geometric and trajectory factors.
        validation_support_up_axis: When set, use this target-local axis to sample
            stable placements and validate top-down grasps in the isolated scene.
        validation_approach_directions: Directions to qualify on the settled
            target in the labeling scene when the example uses a fixed approach.

    Returns:
        A generator with an independently owned gripper model.
    """
    if collision_geometry is None:
        from .gripper_geometry import mounted_gripper_geometry

        mounted_model, collision_geometry = mounted_gripper_geometry(
            robot.cfg, arm_control_part=arm_control_part
        )
        if (
            gripper_data is not None
            and gripper_data["model_id"] != mounted_model["model_id"]
        ):
            raise ValueError(
                "The requested gripper model does not match the mounted URDF."
            )
        gripper_data = mounted_model | (gripper_data or {})
    if gripper_data is None:
        raise ValueError("Explicit collision geometry also requires a gripper model.")
    from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache

    from embodichain.lab.sim.utility.gripper_binding import (
        _mounted_hand_physics,
        _validation_backend,
    )
    from .gripper_geometry import _example_hand_binding

    binding = _example_hand_binding(robot.cfg, arm_control_part, collision_geometry)
    hand = dict(gripper_data) | _mounted_hand_physics(robot, binding)
    native_by_mounted = {
        mounted: native for native, mounted in binding["joint_names"].items()
    }
    endpoint = (
        binding.get("declaration", {}).get("control_part")
        or arm_control_part.removesuffix("arm") + "eef"
    )
    names = [
        native_by_mounted[robot.joint_names[i]]
        for i in robot.get_joint_ids(name=endpoint)
    ]
    hand.setdefault("control_parts", {"eef": names})
    hand["binding"] = {**hand.get("binding", {}), "control_joint_names": names}
    if "joint_commands" not in hand and hand_commands is not None:
        hand["joint_commands"] = {
            command: dict(
                zip(
                    names,
                    torch.as_tensor(values, dtype=torch.float64).tolist(),
                    strict=True,
                )
            )
            for command, values in zip(("open", "grasp"), hand_commands, strict=True)
        }
    if not hand.get("pad_links") or not hand.get("joint_commands"):
        raise ValueError(
            "Antipodal atomic skills require pad_links and open/grasp joint commands for GraspValidator."
        )
    algorithm = dict(
        sample_count=n_sample, approach_direction_samples=approach_direction_samples
    )
    collision = ParallelJawGraspCollisionCfg(filter_ground_collision=False)
    cache = ValidatedGraspCache.from_geometry(
        hand,
        algorithm,
        collision,
        collision_geometry,
        force_refresh=force_refresh,
        physics=_validation_backend(robot),
        tcp_symmetry=tcp_symmetry,
    )
    if validation_support_up_axis is not None:
        cache.validation_support_up_axis = validation_support_up_axis
        cache.validation_approach_directions = ((0.0, 0.0, -1.0),)
    if hand_commands is not None:
        cache = cache.with_commands(
            torch.stack([torch.as_tensor(row) for row in hand_commands]).detach().cpu()
        )
    if validation_approach_directions is not None:
        cache.validation_approach_directions = validation_approach_directions
    return AntipodalGraspPoseGenerator(
        **grasp_generator_parameters(hand),
        collision_geometry=cache.geometry,
        validated_labels=cache,
        algorithm_cfg=AntipodalGraspPoseGeneratorCfg(**algorithm),
        collision_cfg=collision,
        annotation_cfg=GraspAnnotationCfg(
            selection_mode="whole_mesh",
            viser_port=11801,
            force_refresh=force_refresh,
        ),
    )


def make_top_down_eef_pose(position: torch.Tensor) -> torch.Tensor:
    """Build the standard downward-facing TCP pose at ``position``.

    Args:
        position: Three-dimensional position for the tool center point.

    Returns:
        A homogeneous end-effector pose.
    """
    pose = torch.eye(4, dtype=torch.float32, device=position.device)
    pose[:3, :3] = torch.tensor(
        TOP_DOWN_EEF_ROTATION,
        dtype=torch.float32,
        device=position.device,
    )
    pose[:3, 3] = position
    # Restore orthonormality lost by the authored four-decimal rotation.
    u, _, vh = torch.linalg.svd(pose[:3, :3])
    pose[:3, :3] = u @ vh
    return pose


def format_tensor(tensor: torch.Tensor) -> str:
    """Format a tensor compactly for tutorial log messages.

    Args:
        tensor: Tensor to render for a human-readable log message.

    Returns:
        A rounded Python-list representation.
    """
    rounded = (tensor.detach().cpu() * 10000.0).round() / 10000.0
    return str(rounded.tolist())


def make_eef_pose_at(robot: Robot, position: torch.Tensor) -> torch.Tensor:
    """Reuse the current TCP orientation at a requested position.

    Args:
        robot: Robot whose current arm pose supplies the orientation.
        position: Position tensor with shape ``(3,)`` or ``(num_envs, 3)``.

    Returns:
        A single or batched homogeneous pose matching ``position``.
    """
    pose = robot.compute_fk(
        qpos=robot.get_qpos(name="arm"), name="arm", to_matrix=True
    ).clone()
    if position.dim() == 1:
        pose = pose[0]
    pose[..., :3, 3] = position
    return pose


def initialize_pre_pick_robot_pose(
    robot: Robot,
    obj: RigidObject,
    hand_open: torch.Tensor,
    *,
    height: float = 0.36,
    clear_dynamics: bool = True,
) -> None:
    """Set a tutorial robot at a deterministic open-gripper pose above an object.

    Args:
        robot: Robot to initialize.
        obj: Object below the pre-pick TCP pose.
        hand_open: Open gripper joint positions.
        height: World-Z coordinate for the pre-pick TCP pose.
        clear_dynamics: Clear robot dynamics after initialization. Disable only
            after the host has cleared the complete Newton articulation world.

    Raises:
        RuntimeError: If the pre-pick pose is unreachable.
    """
    position = obj.get_local_pose(to_matrix=True)[:, :3, 3].clone()
    position[:, 2] = height
    ik_success, arm_qpos = robot.compute_ik(
        pose=make_eef_pose_at(robot, position),
        joint_seed=robot.get_qpos(name="arm"),
        name="arm",
    )
    if not torch.all(ik_success):
        raise RuntimeError("Failed to initialize the robot at the pre-pick pose.")

    hand_qpos = hand_open.unsqueeze(0).repeat(robot.get_qpos().shape[0], 1)
    for target in (False, True):
        robot.set_qpos(arm_qpos, name="arm", target=target)
        robot.set_qpos(hand_qpos, name="eef", target=target)
    if clear_dynamics:
        robot.clear_dynamics()


def prepare_tutorial_scene(
    sim: SimulationManager,
    args: argparse.Namespace,
    prompt: str,
) -> bool:
    """Open an interactive scene and optionally wait before planning.

    Args:
        sim: Simulation manager used by the tutorial.
        args: Parsed tutorial arguments.
        prompt: Prompt displayed for interactive runs.

    Returns:
        Whether the caller should retain later interactive pauses.
    """
    wait_for_user = should_wait_for_tutorial_input(args)
    if should_open_tutorial_window(args):
        sim.open_viewer()
    if wait_for_user:
        sim.wait_for_input(prompt)
    return wait_for_user


def publish_tutorial_scene(sim: SimulationManager, args: argparse.Namespace) -> None:
    """Immediately push the current scene to the Viser browser.

    Tutorials build their scene and then run slow grasp annotation and motion
    planning before the next :meth:`SimulationManager.update`. Without this call
    the browser stays empty during that gap. It is a no-op unless ``--viser`` is
    set, so callers can always invoke it right after assembling the scene.

    Args:
        sim: Simulation manager whose scene should be published.
        args: Parsed tutorial arguments.
    """
    if getattr(args, "viser", False) or getattr(args, "web", False):
        sim.capture_visualization_safely(force=True)


def serve_tutorial_scene(
    sim: SimulationManager,
    args: argparse.Namespace,
    *,
    message: str = "Viser browser preview open. Press Ctrl+C to exit.",
) -> bool:
    """Keep stepping the simulation so the Viser browser stays live.

    After a tutorial replays its trajectory the process would otherwise exit and
    tear the browser scene down. When ``--viser`` is set this blocks with a
    physics-stepping loop until the user interrupts (``Ctrl+C``); otherwise it is
    a no-op, so callers can always invoke it just before cleanup.

    Args:
        sim: Simulation manager to keep stepping.
        args: Parsed tutorial arguments.
        message: Informational message logged before the keep-alive loop.

    Returns:
        Whether a keep-alive loop was run.
    """
    if getattr(args, "run", None) is not None:
        return False
    if not (getattr(args, "viser", False) or getattr(args, "web", False)):
        return False
    logger.log_info(message, color="green")
    try:
        while True:
            sim.update(step=1)
    except KeyboardInterrupt:
        pass
    return True


def _compile_demo(
    engine: AtomicSkillEngine,
    args: argparse.Namespace,
    invocations: Iterable[SkillInvocation],
    context: PlanningContext,
) -> CompiledTrajectory:
    """Compile a sample through its explicit host, or the standalone engine."""
    from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache
    from embodichain.lab.sim.atomic_skills import prepare_grasp_request

    generators = engine.grasp_pose_generators
    caches = [
        g.validated_labels
        for g in generators.values()
        if isinstance(getattr(g, "validated_labels", None), ValidatedGraspCache)
    ]
    if caches:
        for cache in caches:
            cache.closing_mode = getattr(args, "closing_mode", cache.closing_mode)
            cache.preload_ratio = getattr(args, "preload_ratio", cache.preload_ratio)
            if directory := getattr(args, "grasp_export_dir", None):
                cache.export_dir = pathlib.Path(directory)

        def prepare(invocation: SkillInvocation) -> ResolvedSkillRequest:
            request = engine.resolve(invocation)
            prepare_grasp_request(request, generators, context)
            return request

        invocations = map(prepare, invocations)
    run = getattr(args, "run", None)
    return (
        engine.compile(invocations, context)
        if run is None
        else run.compile(engine, invocations, context)
    )


def replay_trajectory(
    sim: SimulationManager,
    robot: Robot,
    trajectory: TimedTrajectory | torch.Tensor,
    args: argparse.Namespace,
    *,
    video_prefix: str,
    hold_steps: int,
    trajectory_sim_steps: int | None = None,
    hold_sim_steps: int = 2,
    joint_ids: list[int] | None = None,
    on_trajectory_step: Callable[[int, int], None] | None = None,
    look_at: tuple[Sequence[float], Sequence[float], Sequence[float]] | None = None,
    record: bool = True,
    record_fps: int = AUTO_PLAY_RECORD_FPS,
    compiled: CompiledTrajectory | None = None,
) -> None:
    """Replay a trajectory, optionally record it, and hold its final pose.

    Args:
        sim: Simulation manager to step and record.
        robot: Robot receiving full-DOF trajectory positions.
        trajectory: Timed full-robot trajectory, or a legacy position tensor
            with shape ``(num_envs, n_steps, dof)``.
        args: Parsed tutorial arguments controlling auto-play recording.
        video_prefix: Output video filename prefix.
        hold_steps: Number of final-pose simulation updates after the trajectory.
        trajectory_sim_steps: Physics steps per legacy position-tensor sample,
            defaulting to four. Timed trajectories always use their own arrival
            intervals. Native Newton contact settling is recorded explicitly.
        hold_sim_steps: Physics steps for each final-pose update.
        joint_ids: Optional joint IDs when controlling a robot subset.
        on_trajectory_step: Optional callback run after each trajectory update.
        look_at: Optional recorder camera pose for auto-play videos.
        record: Whether to start auto-play recording for this replay.
        record_fps: Requested video cadence, capped by the recorder memory budget.
        compiled: Already transformed Atomic compilation owned by the sample
            host. Standalone example calls may omit it.
    """
    from embodichain.lab.sim.motion.execution import (
        JointTrajectoryPlaybackCfg,
        play_joint_trajectory,
    )

    run = getattr(args, "run", None)
    replay_record = None
    if run is not None:
        if compiled is None:
            raise ValueError("Atomic sample replay requires its compiled plan")
        trajectory = compiled.trajectory
        replay_record = run.begin_replay(compiled, video_prefix)
        record = run.cfg.save_video
        args.auto_play_video_path = replay_record["video_path"]
        if run.cfg.hold_steps is not None:
            hold_steps = run.cfg.hold_steps
    physics_dt = float(sim.sim_config.physics_dt)
    timed = trajectory if isinstance(trajectory, TimedTrajectory) else None
    positions = timed.positions if timed is not None else trajectory
    if (
        not isinstance(positions, torch.Tensor)
        or positions.dim() != 3
        or positions.shape[1] == 0
    ):
        raise ValueError("trajectory positions must have shape (B, N, D) with N > 0")
    if trajectory_sim_steps is not None and trajectory_sim_steps <= 0:
        raise ValueError("trajectory_sim_steps must be positive")
    # Timed plans own their arrival intervals. The legacy fixed-step option
    # only applies to position tensors, never to a TimedTrajectory.
    if timed is None:
        dt = positions.new_full(
            positions.shape[:2], physics_dt * (trajectory_sim_steps or 4)
        )
        dt[:, 0] = 0
    else:
        dt = timed.dt
        if run is None:
            # Preserve arbitrary standalone source samples and their callback
            # indices while rounding each interval up to executable substeps.
            ratios = dt / physics_dt
            counts = torch.where(
                torch.isclose(ratios, ratios.round(), rtol=1e-6, atol=1e-8),
                ratios.round(),
                ratios.ceil(),
            )
            dt = counts * physics_dt
    holds = {
        index: math.ceil(NEWTON_NATIVE_CONTACT_SETTLE_DURATION / physics_dt)
        * physics_dt
        for index in _newton_native_contact_settle_steps(
            sim,
            robot,
            positions,
            joint_ids=(
                None if replay_record is None else replay_record["grasp_joint_indices"]
            ),
        )
    }
    if hold_steps:
        last = positions.shape[1] - 1
        holds[last] = holds.get(last, 0.0) + hold_steps * hold_sim_steps * physics_dt
    duration = float(dt.max(dim=0).values.sum()) + sum(holds.values())
    record_size = getattr(args, "record_size", DEFAULT_RECORD_SIZE)
    video_fps = (
        _recording_fps(duration, record_fps, record_size)
        if record and getattr(args, "auto_play", False)
        else AUTO_PLAY_RECORD_FPS
    )
    if replay_record is not None and record:
        replay_record["video_fps"] = video_fps
        run.write_replay(replay_record)
    recording_started = False

    def on_step(index: int, count: int) -> None:
        if on_trajectory_step is not None:
            on_trajectory_step(index, count)
        if getattr(args, "real_time", False):
            following = float(dt[:, index + 1].max()) if index + 1 < count else 0.0
            sim.sleep(following + holds.get(index, 0.0))

    try:
        if record:
            recording_started = start_auto_play_recording(
                sim,
                args,
                video_prefix=video_prefix,
                fps=video_fps,
                size=record_size,
                look_at=DEFAULT_AUTO_PLAY_LOOK_AT if look_at is None else look_at,
            )
        executed = play_joint_trajectory(
            sim,
            robot,
            positions=positions,
            dt=dt,
            joint_ids=(
                list(range(positions.shape[-1])) if joint_ids is None else joint_ids
            ),
            cfg=JointTrajectoryPlaybackCfg(
                control_dt=physics_dt, preserve_source_grid=True
            ),
            on_step=on_step,
            hold_durations=holds,
        )
        if replay_record is not None:
            run.finish_replay(replay_record, executed, holds)
    except BaseException as exc:
        if replay_record is not None:
            replay_record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            run.write_replay(replay_record)
        raise
    finally:
        stop_auto_play_recording(sim, recording_started)


def _newton_native_contact_settle_steps(
    sim: SimulationManager,
    robot: Robot,
    positions: torch.Tensor,
    *,
    joint_ids: Sequence[int] | None = None,
) -> frozenset[int]:
    """Return endpoints for contiguous native-MuJoCo hand-motion intervals.

    MuJoCo-Warp creates contacts internally, rather than retaining the
    external Newton pipeline's contact set. Each hand transition needs a brief
    integration hold before subsequent object motion. This also covers the
    receiving-hand close in the HandOver tutorial. Detect every contiguous
    hand-motion interval generically from tutorial control parts so arm-only
    trajectories retain their authored timing.
    """
    if getattr(sim, "is_newton_backend", False) is not True:
        return frozenset()
    hand_joint_ids = set() if joint_ids is None else set(joint_ids)
    if joint_ids is None:
        control_parts = getattr(robot, "control_parts", None)
        if not isinstance(control_parts, Mapping):
            return frozenset()

        for part_name in control_parts:
            if not any(
                marker in part_name.lower() for marker in ("eef", "hand", "gripper")
            ):
                continue
            joint_ids = robot.get_joint_ids(name=part_name)
            hand_joint_ids.update(
                joint_id
                for joint_id in joint_ids
                if isinstance(joint_id, int) and 0 <= joint_id < positions.shape[2]
            )
    if not hand_joint_ids:
        return frozenset()

    hand_positions = positions[:, :, sorted(hand_joint_ids)]
    changed_from_previous = ~torch.isclose(
        hand_positions[:, 1:, :],
        hand_positions[:, :-1, :],
        rtol=0.0,
        atol=1.0e-6,
    )
    changed_intervals = torch.nonzero(
        changed_from_previous.any(dim=2).any(dim=0),
        as_tuple=False,
    ).flatten()
    if changed_intervals.numel() == 0:
        return frozenset()

    # A changed interval i is the command transition from waypoint i to i + 1.
    # Hold at each contiguous interval's endpoint, where its hand has reached
    # the requested qpos. Separate hand phases arise in multi-arm handovers.
    settle_steps: set[int] = set()
    previous_interval: int | None = None
    for interval_value in changed_intervals.tolist():
        interval = int(interval_value)
        if previous_interval is not None and interval != previous_interval + 1:
            settle_step = previous_interval + 1
            if settle_step < positions.shape[1]:
                settle_steps.add(settle_step)
        previous_interval = interval
    if previous_interval is not None:
        settle_step = previous_interval + 1
        if settle_step < positions.shape[1]:
            settle_steps.add(settle_step)
    return frozenset(settle_steps)


_NONINTERACTIVE_DISPLAY_FLAGS = (
    "headless",
    "viser",
    "diagnose_plan",
    "headless_play",
)


def _uses_noninteractive_display(args: argparse.Namespace) -> bool:
    return any(getattr(args, flag, False) for flag in _NONINTERACTIVE_DISPLAY_FLAGS)


def should_open_tutorial_window(args: argparse.Namespace) -> bool:
    """Return whether an interactive viewer window should be opened."""
    return not _uses_noninteractive_display(args)


def should_wait_for_tutorial_input(args: argparse.Namespace) -> bool:
    """Return whether the tutorial should pause for terminal input."""
    return not (getattr(args, "auto_play", False) or _uses_noninteractive_display(args))


def _recording_fps(
    duration: float,
    requested: int = AUTO_PLAY_RECORD_FPS,
    size: tuple[int, int] = DEFAULT_RECORD_SIZE,
) -> int:
    """Fit the complete known-duration replay in the existing RGB frame budget."""
    if type(requested) is not int or requested < 1:
        raise ValueError("record_fps must be a positive integer")
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("recording duration must be finite and nonnegative")
    width, height = size
    frame_capacity = (
        AUTO_PLAY_RECORD_MAX_MEMORY * 1024 * 1024 // (width * height * 3) - 2
    )
    fps = min(requested, int(frame_capacity / max(duration, 1.0)))
    if fps < 1:
        raise ValueError(
            "replay exceeds the recording memory budget even at one frame per second"
        )
    return fps


def start_auto_play_recording(
    sim: SimulationManager,
    args: argparse.Namespace,
    video_prefix: str,
    look_at: tuple[
        Sequence[float],
        Sequence[float],
        Sequence[float],
    ] = DEFAULT_AUTO_PLAY_LOOK_AT,
    *,
    fps: int = AUTO_PLAY_RECORD_FPS,
    size: tuple[int, int] = DEFAULT_RECORD_SIZE,
) -> bool:
    """Start recording for ``--auto_play`` tutorial runs.

    Args:
        sim: Simulation whose viewer camera supplies RGB frames.
        args: Sample viewer and output options.
        video_prefix: Default output filename prefix.
        look_at: Eye, target and up vectors for the recording camera.
        fps: Positive output cadence chosen to fit the complete replay.
        size: Recording camera width and height in pixels.

    Returns:
        Whether a recorder was started.
    """
    if not getattr(args, "auto_play", False):
        return False

    # Frame all requested variants rather than recording only reference row 0.
    if args.num_envs > 1:
        offsets = sim.arena_offsets.detach().cpu()
        center = (offsets.max(dim=0).values + offsets.min(dim=0).values) * 0.5
        eye, target, up = (
            torch.as_tensor(value, dtype=torch.float32) for value in look_at
        )
        extent = float(
            torch.linalg.vector_norm(
                offsets.max(dim=0).values - offsets.min(dim=0).values
            )
        )
        distance = float(torch.linalg.vector_norm(eye - target))
        scale = 1.0 + extent / max(0.9 * distance, 1e-6)
        look_at = (
            (target + center + (eye - target) * scale).tolist(),
            (target + center).tolist(),
            up.tolist(),
        )
    original_width = sim.sim_config.width
    original_height = sim.sim_config.height
    try:
        sim.sim_config.width, sim.sim_config.height = size
        if not sim.start_window_record(
            save_path=getattr(args, "auto_play_video_path", None),
            fps=fps,
            max_memory=AUTO_PLAY_RECORD_MAX_MEMORY,
            video_prefix=video_prefix,
            look_at=look_at,
            use_sim_time=True,
        ):
            raise RuntimeError("Failed to start auto_play recording.")
    finally:
        sim.sim_config.width = original_width
        sim.sim_config.height = original_height
    return True


def stop_auto_play_recording(
    sim: SimulationManager,
    recording_started: bool,
) -> None:
    """Stop recording and wait until the mp4 has been written."""
    if not recording_started:
        return

    if sim.is_window_recording():
        sim.stop_window_record()
    sim.wait_window_record_saves()


def draw_axis_marker(
    sim: SimulationManager,
    name: str,
    xpos: torch.Tensor,
    axis_len: float = DEFAULT_AXIS_LEN,
    axis_size: float = DEFAULT_AXIS_SIZE,
    arena_index: int = -1,
) -> None:
    """Draw a named coordinate-frame marker for a semantic tutorial target."""
    arena_offsets = sim.arena_offsets
    num_envs = arena_offsets.shape[0]

    # Normalize a single (4, 4) pose to (1, 4, 4) so it is not mistaken for a
    # per-environment batch when num_envs happens to equal 4.
    if xpos.dim() == 2:
        xpos = xpos.unsqueeze(0)

    if num_envs == xpos.shape[0]:
        # add arena offsets to xpos
        draw_xpos = xpos.clone()
        draw_xpos[:, :3, 3] += arena_offsets
    else:
        draw_xpos = xpos
    sim.draw_marker(
        cfg=MarkerCfg(
            name=name,
            marker_type="axis",
            axis_xpos=draw_xpos,
            axis_size=axis_size,
            axis_len=axis_len,
            arena_index=arena_index,
        )
    )


def broadcast_pose_batch(pose: torch.Tensor, num_envs: int) -> torch.Tensor:
    """Expand a single pose to ``(num_envs, 4, 4)`` when needed."""
    if pose.dim() == 2 and pose.shape == (4, 4):
        return pose.unsqueeze(0).repeat(num_envs, 1, 1)
    if pose.dim() == 3 and pose.shape[1:] == (4, 4):
        if pose.shape[0] == num_envs:
            return pose
        if pose.shape[0] == 1:
            return pose.repeat(num_envs, 1, 1)
    raise ValueError(
        "Expected a pose with shape "
        f"(4, 4), (1, 4, 4), or ({num_envs}, 4, 4) for num_envs={num_envs}, "
        f"got {tuple(pose.shape)}."
    )


def broadcast_waypoint_pose_batch(pose: torch.Tensor, num_envs: int) -> torch.Tensor:
    """Expand waypoint poses to ``(num_envs, n_waypoint, 4, 4)`` when needed."""
    if pose.dim() == 3 and pose.shape[1:] == (4, 4):
        return pose.unsqueeze(0).repeat(num_envs, 1, 1, 1)
    if pose.dim() == 4 and pose.shape[2:] == (4, 4):
        if pose.shape[0] == num_envs:
            return pose
        if pose.shape[0] == 1:
            return pose.repeat(num_envs, 1, 1, 1)
    raise ValueError(
        "Expected waypoint poses with shape "
        f"(n_waypoint, 4, 4), (1, n_waypoint, 4, 4), or ({num_envs}, n_waypoint, 4, 4) "
        f"for num_envs={num_envs}, got {tuple(pose.shape)}."
    )


def clone_local_pose_from_first_env(entity: RigidObject) -> torch.Tensor:
    """Copy the first environment's local pose onto every environment.

    Args:
        entity: Batched rigid object whose local pose should be shared.

    Returns:
        The shared local-pose batch written back to ``entity``.

    Raises:
        ValueError: If the entity does not return a batched matrix pose.
    """
    pose = entity.get_local_pose(to_matrix=True)
    if pose.dim() != 3 or pose.shape[1:] != (4, 4):
        raise ValueError(
            f"Expected entity local pose with shape (num_envs, 4, 4), got {tuple(pose.shape)}."
        )
    shared_pose = pose[:1].clone().repeat(pose.shape[0], 1, 1)
    entity.set_local_pose(shared_pose)
    return shared_pose


def create_ur5_gripper_robot_cfg(
    init_pos: Sequence[float] = (0.0, 0.0, 0.0),
    init_qpos: Sequence[float] | None = None,
    tcp_z: float | None = None,
    *,
    tcp_point: ToolPoint = "default",
    **kwargs: object,
) -> RobotCfg:
    """Build a UR5 arm + DH_PGI_140_80 gripper robot configuration.

    The arm is taken from :class:`~embodichain.extensions.robots.universal_robots.ur_robot.URRobotCfg`
    so the URDF, joint names and drive defaults match the canonical UR family
    config. The gripper and tool-center-point offset are added on top to match
    the existing atomic-skill tutorial setups.

    .. attention::
        :class:`~embodichain.lab.sim.cfg.URDFCfg` defaults to upper-casing joint
        names during multi-component assembly. The override dict passed to
        :meth:`URRobotCfg.from_dict` sets
        ``urdf_cfg.name_case = {"joint": "lower", "link": "lower"}`` so the
        assembled robot keeps the source URDF's lowercase joint names
        (``joint1``..``joint6`` and ``gripper_finger1_joint_1``), matching the
        control parts produced by
        :class:`~embodichain.extensions.robots.universal_robots.ur_robot.URRobotCfg`.

    Args:
        init_pos: Initial root position of the robot in the arena.
        tcp_z: Explicit local-Z override; omission uses the UR5/PGI preset.
        tcp_point: Named sample tool point in the fixture preset.

    Returns:
        A fully populated :class:`~embodichain.lab.sim.cfg.RobotCfg`.
    """
    qpos = (
        [0.0, -1.57, 1.57, -1.57, -1.57, 0.0, 0.0, 0.0]
        if init_qpos is None
        else list(init_qpos)
    )
    return URRobotCfg.from_dict(
        {
            "robot_type": "ur5",
            "uid": "UR5",
            "urdf_cfg": {
                "components": [
                    {
                        "component_type": "hand",
                        "urdf_path": GRIPPER_URDF_PATH,
                    }
                ],
            },
            "control_parts": {
                "eef": [GRIPPER_HAND_JOINT_PATTERN],
            },
            "joint_drive_props": {
                "stiffness": {
                    "arm": 5e4,
                    GRIPPER_HAND_JOINT_PATTERN: 1e3,
                },
                "damping": {
                    "arm": 5e3,
                    GRIPPER_HAND_JOINT_PATTERN: 1e2,
                },
                "max_effort": {
                    "arm": 1e6,
                    GRIPPER_HAND_JOINT_PATTERN: 1e4,
                },
            },
            "solver_cfg": {
                "arm": {
                    "tcp": sample_tool_tcp("ur5", point=tcp_point, tcp_z=tcp_z),
                    "user_qpos_limits": _UR_TUTORIAL_QPOS_LIMITS,
                }
            },
            "init_qpos": qpos,
            "init_pos": init_pos,
        }
    )


_FRANKA_URDF_DIR: dict[str, str] = {
    "panda": "Panda",
}

# Default init_qpos: arm in a neutral ready pose, fingers open.
# Derived from the Isaac Lab Franka Emika Panda reference configuration.
_FRANKA_DEFAULT_INIT_QPOS = [
    0.0,  # Joint1
    -0.569,  # Joint2
    0.0,  # Joint3
    -2.810,  # Joint4
    0.0,  # Joint5
    3.037,  # Joint6
    0.741,  # Joint7
    0.04,  # finger_joint1
    0.04,  # finger_joint2 (mimic of finger_joint1)
]

_FRANKA_ARM_JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]

# DH Robotics PGI-140-80 parallel gripper mounted on the arm-only Panda flange.
_PGI_URDF_PATH = "DH_PGI_140_80/DH_PGI_140_80.urdf"
_PGI_JOINT = "gripper_finger1_joint_1"
_PGI_FINGER_LINKS = ["gripper_finger1_link_1", "gripper_finger2_link_1"]
_PGI_TCP = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.17],
    [0.0, 0.0, 0.0, 1.0],
]


def _newton_gripper_contacts(link_names_expr: list[str]) -> LinkPhysicsOverrideCfg:
    """Return the Newton fingertip contact group for the given finger links."""
    return LinkPhysicsOverrideCfg(
        link_names_expr=list(link_names_expr),
        attrs=RigidBodyPhysicsCfg(
            collision_props=NewtonCollisionPropertiesCfg(condim=4),
            material_props=NewtonRigidBodyMaterialCfg(
                ke=40000.0,
                kd=400.0,
                torsional_friction=0.1,
                rolling_friction=0.01,
            ),
        ),
    )


def _resolve_robot_type(init_dict: dict, default: str) -> str:
    """Return the requested Franka variant, rejecting unknown ones."""
    robot_type = init_dict.get("robot_type", default)
    if robot_type not in _FRANKA_URDF_DIR:
        raise ValueError(
            f"Unknown Franka robot_type: {robot_type!r}. "
            f"Expected one of {sorted(_FRANKA_URDF_DIR)}."
        )
    return robot_type


@configclass
class _FrankaPgiCfg(RobotCfg):
    """Scene-local Panda and PGI assembly, outside the official robot catalog.

    The arm-only Panda URDF is assembled with the ``DH_PGI_140_80`` parallel
    gripper on the ``fr3_link8`` flange. The configuration owns the whole
    assembly: the ``arm`` and ``eef`` control parts, the PGI finger drive and
    open initial state, the PGI tool center point, and the Newton fingertip
    contacts on the PGI finger links. End-effector settings are owned by this
    explicit assembly rather than the bare Franka arm preset.

    The arm solver and the FK/IK serial chain both end at ``fr3_link8`` on the
    arm URDF used by the assembly. The solver's ``tcp`` gives the PGI tool
    center point in that frame; :meth:`build_pk_serial_chain` returns the
    flange pose without it.

    Example:

        cfg = _FrankaPgiCfg.from_dict({"init_pos": [0.5, 0.0, 0.0]})
        robot = sim.add_robot(cfg=cfg)
    """

    robot_type: str = "panda"

    @classmethod
    def from_dict(cls, init_dict: dict[str, Any]) -> _FrankaPgiCfg:
        """Initialize ``_FrankaPgiCfg`` from a dictionary.

        Args:
            init_dict: Dictionary of configuration parameters. ``robot_type``
                selects the Franka arm variant (currently ``"panda"``). All
                other keys are merged on top of the defaults via
                :func:`merge_robot_cfg`.

        Returns:
            A ``_FrankaPgiCfg`` instance.
        """
        cfg = cls()
        cfg._build_defaults(init_dict)
        return merge_robot_cfg(cfg, init_dict)

    def _build_defaults(self, init_dict: dict | None = None) -> None:
        """Populate the arm-only Panda and PGI assembly defaults.

        Args:
            init_dict: The raw override dict passed to ``from_dict``.
                ``robot_type`` is read from here (falling back to the class
                default).
        """
        init_dict = init_dict or {}
        self.robot_type = _resolve_robot_type(init_dict, self.robot_type)
        self.uid = "FrankaPandaPgi"

        self.urdf_cfg = URDFCfg(
            components=[
                {
                    "component_type": "arm",
                    "urdf_path": self._pk_urdf_path,
                    "transform": np.eye(4),
                },
                {
                    "component_type": "hand",
                    "urdf_path": get_data_path(_PGI_URDF_PATH),
                    "transform": np.eye(4),
                },
            ]
        )

        self.control_parts = {
            "arm": list(_FRANKA_ARM_JOINTS),
            "eef": [_PGI_JOINT],
        }

        self.solver_cfg = {
            "arm": FEPSolverCfg(
                end_link_name="fr3_link8",
                root_link_name="base",
                tcp=[list(row) for row in _PGI_TCP],
                redundancy_search=True,
            ),
        }

        self.joint_drive_props = JointDrivePropertiesCfg(
            drive_type="force",
            stiffness={"fr3_joint[1-7]": 1e4, _PGI_JOINT: 1e3},
            damping={"fr3_joint[1-7]": 1e3, _PGI_JOINT: 1e2},
            max_effort={"fr3_joint[1-7]": 1e5, _PGI_JOINT: 1e4},
        )
        self.link_attrs = {
            "newton_gripper_contacts": _newton_gripper_contacts(_PGI_FINGER_LINKS)
        }

        # Arm in the stock ready pose; both PGI finger joints open.
        self.init_qpos = [*_FRANKA_DEFAULT_INIT_QPOS[:7], 0.0, 0.0]

    @property
    def _pk_urdf_path(self) -> str:
        """Arm-only URDF used by both the assembly and the FK/IK chain."""
        urdf_dir = _FRANKA_URDF_DIR[self.robot_type]
        return get_data_path(f"Franka/{urdf_dir}/{urdf_dir}.urdf")

    def build_pk_serial_chain(
        self, device: torch.device = torch.device("cpu"), **kwargs: Any
    ) -> dict[str, pk.SerialChain]:
        """Build the pytorch-kinematics serial chain for the arm.

        The chain uses the arm solver's root and end links, so its end pose is
        the ``fr3_link8`` flange; compose it with the solver ``tcp`` to obtain
        the PGI tool center point.

        Args:
            device: The device to which the chain will be moved. Defaults to CPU.
            **kwargs: Additional arguments for building the serial chain.

        Returns:
            A ``{"arm": pk.SerialChain}`` mapping.
        """
        from embodichain.lab.sim.utility.solver_utils import create_pk_serial_chain

        solver = self.solver_cfg["arm"]
        chain = create_pk_serial_chain(
            urdf_path=self._pk_urdf_path,
            device=device,
            end_link_name=solver.end_link_name,
            root_link_name=solver.root_link_name,
        )
        return {"arm": chain}


def create_franka_panda_robot_cfg(
    init_pos: Sequence[float] = (0.0, 0.0, 0.0),
    init_qpos: Sequence[float] | None = None,
    *,
    tcp_z: float | None = None,
    tcp_point: ToolPoint = "default",
    **kwargs: object,
) -> RobotCfg:
    """Build the Franka arm + PGI gripper configuration for the tutorials.

    The local assembly configuration owns the assembly,
    control parts, drives, gripper contacts, and flange kinematic chain. The
    sample owns its placement, initial pose, and TCP calibration in
    ``tcp_presets.py``. The shared scenes place manipulation targets on the
    robot's negative-X side, so the base is rotated 180 degrees.

    Args:
        init_pos: Initial root position of the robot in the arena.
        init_qpos: Optional full robot joint configuration.
        tcp_z: Explicit local-Z override; omission uses the Franka/PGI preset.
        tcp_point: Named sample tool point in the fixture preset.

    Returns:
        A fully populated :class:`~embodichain.lab.sim.cfg.RobotCfg`.
    """
    overrides = {
        "uid": "FrankaPanda",
        "init_pos": init_pos,
        "init_rot": _FRANKA_TUTORIAL_BASE_ROTATION,
        "solver_cfg": {
            "arm": {
                "tcp": sample_tool_tcp("franka", point=tcp_point, tcp_z=tcp_z),
            }
        },
    }
    if init_qpos is not None:
        overrides["init_qpos"] = list(init_qpos)
    return _FrankaPgiCfg.from_dict(overrides)


def create_ur10_robotiq_robot_cfg(
    init_pos: Sequence[float] = (0.0, 0.0, 0.0),
    init_qpos: Sequence[float] | None = None,
    *,
    tcp_point: ToolPoint = "default",
    **kwargs: object,
) -> RobotCfg:
    """Build a UR10 arm with a six-DOF Robotiq 2F-140 gripper.

    The hand control part is intentionally expressed as one regular expression.
    Robot materialization expands it over the six active finger/knuckle joints
    while excluding the gripper's fixed joints. The solver TCP includes the
    Robotiq mounting rotation and its 0.21 m tool offset. Legacy PGI ``tcp_z``
    arguments do not replace this fixture's full mounting transform.

    Args:
        init_pos: Initial root position of the robot in the arena.
        init_qpos: Optional full 12-DOF arm-plus-hand configuration.
        tcp_point: Named sample tool point; Robotiq uses one calibrated pose.

    Returns:
        A UR10/Robotiq configuration exposing ``arm`` and six-joint ``eef``
        control parts.
    """
    qpos = (
        [0.0, -1.57, 1.57, -1.57, -1.57, 0.0] + [0.0] * 6
        if init_qpos is None
        else list(init_qpos)
    )
    if len(qpos) != 12:
        raise ValueError(
            "UR10/Robotiq init_qpos must contain 12 values: six arm and six "
            f"gripper joints, got {len(qpos)}."
        )
    return URRobotCfg.from_dict(
        {
            "robot_type": "ur10",
            "uid": "UR10Robotiq2F140",
            "urdf_cfg": {
                "components": [
                    {
                        "component_type": "hand",
                        "urdf_path": get_data_path(ROBOTIQ_2F_140_URDF_PATH),
                    }
                ],
            },
            "control_parts": {
                "eef": [ROBOTIQ_HAND_JOINT_PATTERN],
            },
            "joint_drive_props": {
                "stiffness": {ROBOTIQ_HAND_JOINT_PATTERN: 1e3},
                "damping": {ROBOTIQ_HAND_JOINT_PATTERN: 1e2},
                "max_effort": {ROBOTIQ_HAND_JOINT_PATTERN: 1e3},
            },
            "solver_cfg": {
                "arm": {
                    "tcp": sample_tool_tcp("ur10", point=tcp_point),
                    "user_qpos_limits": _UR_TUTORIAL_QPOS_LIMITS,
                }
            },
            "init_qpos": qpos,
            "init_pos": init_pos,
        }
    )


def create_tutorial_robot_cfg(
    robot_type: TutorialRobot,
    init_pos: Sequence[float] = (0.0, 0.0, 0.0),
    init_qpos: Sequence[float] | None = None,
    **kwargs: object,
) -> RobotCfg:
    """Build a selected tutorial arm with the common PGI gripper contract.

    Args:
        robot_type: Tutorial robot family to construct.
        init_pos: Initial root position of the robot in its arena.
        init_qpos: Optional full robot joint configuration.

    Returns:
        A UR5, Franka, or UR10/Robotiq robot configuration exposing ``arm``
        and ``eef``.

    Raises:
        ValueError: If ``robot_type`` is not supported.
    """
    if robot_type == "ur5":
        return create_ur5_gripper_robot_cfg(
            init_pos=init_pos,
            init_qpos=init_qpos,
            **kwargs,
        )
    if robot_type == "franka":
        return create_franka_panda_robot_cfg(
            init_pos=init_pos,
            init_qpos=init_qpos,
            **kwargs,
        )
    if robot_type == "ur10":
        return create_ur10_robotiq_robot_cfg(
            init_pos=init_pos,
            init_qpos=init_qpos,
            **kwargs,
        )
    raise ValueError(
        f"Unsupported tutorial robot {robot_type!r}; expected one of {TUTORIAL_ROBOTS}."
    )


__all__ = [
    "save_tool_path_view",
    "save_variant_joint_plot",
    "trajectory_variant_rows",
    "log_trajectory_variant_diagnostics",
    "expand_tutorial_task_space_variants",
    "expand_tutorial_trajectory_variants",
    "create_trajectory_variant_cfg",
    "parse_trajectory_variant_arguments",
    "DEFAULT_AUTO_PLAY_LOOK_AT",
    "DEFAULT_AXIS_LEN",
    "DEFAULT_AXIS_SIZE",
    "DEFAULT_GRIPPER_CLOSE_QPOS",
    "DEXUNI_CUBE_CLOSE_QPOS",
    "DEFAULT_TUTORIAL_SUN_DIRECTION",
    "DEFAULT_TUTORIAL_SUN_INTENSITY",
    "GRIPPER_HAND_JOINT_PATTERN",
    "GRIPPER_URDF_PATH",
    "ROBOTIQ_2F_140_TCP",
    "ROBOTIQ_2F_140_URDF_PATH",
    "ROBOTIQ_HAND_JOINT_PATTERN",
    "NEWTON_GRASP_CONTACT_DAMPING",
    "NEWTON_GRASP_CONTACT_STIFFNESS",
    "NEWTON_GRASP_ROLLING_FRICTION",
    "NEWTON_GRASP_TORSIONAL_FRICTION",
    "NEWTON_NATIVE_CONTACT_DIMENSION",
    "NEWTON_NATIVE_CONTACT_SETTLE_DURATION",
    "TOP_DOWN_EEF_ROTATION",
    "TutorialCliFeature",
    "TutorialPlanner",
    "TutorialRobot",
    "TUTORIAL_PLANNERS",
    "TUTORIAL_ROBOTS",
    "add_tutorial_robot",
    "add_ur5_gripper_robot",
    "add_ur5_handle_robot",
    "broadcast_pose_batch",
    "broadcast_waypoint_pose_batch",
    "clone_local_pose_from_first_env",
    "configure_newton_gripper_contacts",
    "configure_newton_link_contacts",
    "create_antipodal_semantics",
    "handle_validation_attrs",
    "create_affordance_sampling_context",
    "create_parallel_jaw_grasp_pose_generator",
    "create_curobo_motion_generator",
    "create_franka_panda_robot_cfg",
    "create_trapezoidal_motion_generator",
    "create_toppra_motion_generator",
    "create_tutorial_argument_parser",
    "create_tutorial_motion_generator",
    "create_tutorial_robot_cfg",
    "create_tutorial_simulation",
    "create_ur10_robotiq_robot_cfg",
    "create_ur5_gripper_robot_cfg",
    "format_tensor",
    "get_hand_open_close_qpos",
    "initialize_pre_pick_robot_pose",
    "log_affordance_branch_diagnostics",
    "make_eef_pose_at",
    "make_top_down_eef_pose",
    "prepare_tutorial_scene",
    "parse_affordance_sampling_arguments",
    "publish_tutorial_scene",
    "replay_trajectory",
    "run_tutorial",
    "serve_tutorial_scene",
    "should_open_tutorial_window",
    "should_wait_for_tutorial_input",
    "start_auto_play_recording",
    "stop_auto_play_recording",
    "draw_axis_marker",
]


def initialize_benchmark_simulation(args) -> "SimulationManager":
    """Create the tutorial simulation from a benchmark-style namespace.

    Benchmark argument namespaces carry only ``device``/``renderer``; fill the
    remaining launcher fields with tutorial defaults so
    :func:`create_tutorial_simulation` accepts them unchanged.

    Args:
        args: Namespace with optional ``num_envs``/``device``/``renderer``.

    Returns:
        The shared tutorial simulation.
    """
    namespace = argparse.Namespace(
        num_envs=getattr(args, "num_envs", 1),
        device=getattr(args, "device", "cpu"),
        renderer=getattr(args, "renderer", "auto"),
        headless=True,
    )
    return create_tutorial_simulation(namespace)


def compute_pick_close_end_step(compiled=None, invocation_index: int = 0) -> int:
    """Trajectory step where PickUp's hand-close segment ends (lift start).

    Args:
        compiled: Optional compiled engine result; when given, the exact
            ``lift`` segment start of the selected invocation is returned.
        invocation_index: Invocation to inspect within ``compiled``.

    Returns:
        Step index separating the grasp phase from the lift phase. Without a
        compiled result this uses the tutorial defaults
        (``sample_count=120`` + ``hand_interp_steps=12`` + ``settle=0``).
    """
    if compiled is not None:
        return int(compiled.segment(invocation_index, "lift").start)
    return 120 + 12
