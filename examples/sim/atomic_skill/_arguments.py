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

"""Command-line options for standalone skill scenes."""

from __future__ import annotations

import argparse
from collections.abc import Collection
from typing import Literal

from embodichain.cli.sim import add_sim_args_to_parser
from embodichain.lab.sim.atomic_skills import (
    AffordanceSamplingContext,
    SkillPlan,
)
from embodichain.utils import logger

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
    defaults = {"physics": "newton"}
    if default_device is not None:
        defaults["device"] = default_device
    if default_renderer is not None:
        defaults["renderer"] = default_renderer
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
