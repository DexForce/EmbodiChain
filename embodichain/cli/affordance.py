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

"""Prepare object interaction data for simulation skills."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from pathlib import Path

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> None:
    """Dispatch grasp labeling, cache preparation or video recording.

    Args:
        argv: Command-line arguments, or None for the process arguments.
    """
    parser = argparse.ArgumentParser(prog="embodichain affordance", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "label-grasps",
        add_help=False,
        help="Label grasps for a standalone hand and mesh or a mounted deployment.",
    )
    commands.add_parser(
        "precompute-grasp-cache",
        add_help=False,
        help="Prepare the grasps used by a Task Program deployment.",
    )
    commands.add_parser(
        "visualize-grasps",
        add_help=False,
        help="Record an 8 x 8 video of cached grasp poses for each deployment pair.",
    )
    command, remaining = parser.parse_known_args(argv)
    if command.command == "label-grasps":
        from embodichain.lab.scripts.label_grasps import cli

        cli(remaining)
    elif command.command == "visualize-grasps":
        _visualize(remaining)
    else:
        _precompute(remaining)


def _visualize(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="embodichain affordance visualize-grasps",
        description="Record up to 64 cached grasps matching the deployment's approach "
        "directions and angular limits in one 8 x 8 video per gripper and target.",
    )
    parser.add_argument(
        "--gym-config", required=True, help="Task Program deployment YAML"
    )
    parser.add_argument(
        "--grasp-labels",
        action="extend",
        nargs="+",
        type=Path,
        metavar="PATH",
        help="Directories or <cache-key>.pt files from label-grasps. "
        "Omit to use the built-in validated cache.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/grasp-labeling/videos"),
        help="Directory for the MP4 files (default: %(default)s).",
    )
    _add_physics_option(parser)
    args = parser.parse_args(argv)

    from embodichain.lab.sim.affordance.grasp.visualization import (
        visualize_grasp_labels,
    )

    _print_videos(
        parser,
        visualize_grasp_labels(
            args.gym_config,
            args.grasp_labels or (),
            args.output_dir,
            physics=args.physics,
        ),
    )


def _print_videos(
    parser: argparse.ArgumentParser, videos: Iterable[tuple[str, str, Path]]
) -> None:
    found = False
    try:
        for hand, target, path in videos:
            print(f"{hand} / {target}: {path}", flush=True)
            found = True
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    if not found:
        print("No grasp videos were recorded.")


def _precompute(argv: Sequence[str]) -> None:
    """Prepare labels for the deployment's sampled-grasp invocations."""
    parser = argparse.ArgumentParser(
        prog="embodichain affordance precompute-grasp-cache",
        description="Discover the sampled grasps in a Task Program deployment and prepare their physical labels.",
    )
    parser.add_argument(
        "--gym-config", required=True, help="Task Program deployment YAML"
    )
    _add_physics_option(parser)
    args = parser.parse_args(argv)
    _prepare_deployment(args)


def _add_physics_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--physics", choices=("default", "newton"), help="Select the deployment backend"
    )


def _prepare_deployment(
    args: argparse.Namespace, *, output_dir: Path | None = None
) -> None:
    from embodichain.lab.gym.envs.task_program._grasp_preparation import (
        prepare_deployment_grasps,
    )

    found = False
    for hand, target, path in prepare_deployment_grasps(
        args.gym_config, args.physics, output_dir=output_dir
    ):
        found = True
        print(f"{hand} / {target}: {path}", flush=True)
    if not found:
        print("This deployment uses no sampled grasp labels.")
