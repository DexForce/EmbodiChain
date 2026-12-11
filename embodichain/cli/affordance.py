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
    """Dispatch grasp labeling or deployment cache preparation.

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
    command, remaining = parser.parse_known_args(argv)
    if command.command == "label-grasps":
        from embodichain.lab.scripts.label_grasps import cli

        cli(remaining)
    else:
        _precompute(remaining)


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

    _print_paths(
        prepare_deployment_grasps(args.gym_config, args.physics, output_dir=output_dir),
        "This deployment uses no sampled grasp labels.",
    )


def _print_paths(paths: Iterable[tuple[str, str, Path]], empty_message: str) -> None:
    found = False
    for hand, target, path in paths:
        found = True
        print(f"{hand} / {target}: {path}", flush=True)
    if not found:
        print(empty_message)
