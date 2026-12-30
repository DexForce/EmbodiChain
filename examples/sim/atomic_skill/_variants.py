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

"""Construct and inspect trajectory variants."""

from __future__ import annotations

import argparse
import math
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING

import torch

from embodichain.lab.sim.atomic_skills import (
    CompiledTrajectory,
    TimedTrajectory,
)
from embodichain.lab.sim.objects import Robot
from embodichain.utils import logger

if TYPE_CHECKING:
    from embodichain.lab.sim.motion.expansion import (
        TrajectoryAugmentationCfg,
        TrajectoryTemplate,
        TrajectoryVariant,
        TrajectoryVariantSet,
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
