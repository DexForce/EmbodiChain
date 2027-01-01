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

"""Dispatcher for unified EmbodiChain CLI commands."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from embodichain import __version__


@dataclass(frozen=True)
class Command:
    """Description of one lazily imported CLI command."""

    name: str
    target: str
    help: str


COMMANDS = (
    Command(
        name="calibration",
        target="embodichain.cli.calibration:main",
        help="Fit, import, select poses or check drift for multi-arm profiles.",
    ),
    Command(
        name="doctor",
        target="embodichain.cli.doctor:main",
        help="Check SDK and official extension versions and import paths.",
    ),
    Command(
        name="mcp",
        target="embodichain.cli.mcp:main",
        help="Serve the catalog or read-only DexSim Session state over stdio.",
    ),
    Command(
        name="gensim",
        target="embodichain.cli.gensim:main",
        help="Prepare assets, generate scenes, plan tasks and run GenSim workflows.",
    ),
    Command(
        name="expansion",
        target="embodichain.cli.expansion:main",
        help="Collect expert demonstrations in simulation and manage collection jobs.",
    ),
    Command(
        name="train-sl",
        target="embodichain.learning.sl.workflow:cli",
        help="Train a supervised policy or dynamics recipe from YAML or JSON.",
    ),
    Command(
        name="data",
        target="embodichain.data.download:main",
        help="List and download EmbodiChain data assets.",
    ),
    Command(
        name="asset-engine",
        target="embodichain.gen_sim.asset_engine.cli.start:main",
        help="Ingest existing assets or generate one rigid mesh or articulated asset.",
    ),
    Command(
        name="task-engine",
        target="embodichain.gen_sim.task_engine.cli:main",
        help="Generate an image-grounded semantic task graph without simulation.",
    ),
    Command(
        name="scene-engine",
        target="embodichain.gen_sim.scene_engine.cli.start:main",
        help="Generate a scene export from an input image using gen_sim/.env.",
    ),
    Command(
        name="search-scene-feasibility",
        target="embodichain.lab.task_program.integrations.feasibility:cli",
        help="Search task-conditioned scene layouts and robot installations.",
    ),
    Command(
        name="scene-randomization",
        target="embodichain.gen_sim.scene_engine.cli.randomization:main",
        help="Generate and save grouped scene layouts from an existing output root.",
    ),
    Command(
        name="preview-scene",
        target="embodichain.lab.scripts.preview_scene:main",
        help="Preview a standard USD scene without advancing physics by default.",
    ),
    Command(
        name="preview-asset",
        target="embodichain.lab.scripts.preview_asset:cli",
        help="Preview a USD, URDF, or mesh asset in simulation.",
    ),
    Command(
        name="preview-robot",
        target="embodichain.lab.scripts.preview_robot:cli",
        help="Preview a robot with control-part Gizmos and Viser joint controls.",
    ),
    Command(
        name="preview-material",
        target="embodichain.lab.scripts.preview_material:cli",
        help="Preview default materials or export rendered images and galleries.",
    ),
    Command(
        name="run-task",
        target="embodichain.lab.scripts.run_task:cli",
        help="Run, preview, or replay a task and collect configured expansions.",
    ),
    Command(
        name="task-program",
        target="embodichain.cli.task_program:main",
        help="Inspect and preflight configured Task Program deployments.",
    ),
    Command(
        name="run-example",
        target="embodichain.cli.run_example:main",
        help="List and run Python scripts from the examples directory.",
    ),
    Command(
        name="run-atomic-skill",
        target="embodichain.cli.run_example:atomic_skill_cli",
        help="Alias for run-example sim/atomic_skill.",
    ),
    Command(
        name="list-task",
        target="embodichain.cli.list_task:main",
        help="List tasks by category, deployment, and capability.",
    ),
    Command(
        name="list-robot",
        target="embodichain.cli.list_robot:main",
        help="List robot families, variants, independent control DOFs, and mimic joints.",
    ),
    Command(
        name="list-policy",
        target="embodichain.cli.playground:list_main",
        help="List registered runnable policies (alias for 'playground list').",
    ),
    Command(
        name="list-scene",
        target="embodichain.cli.playground:list_scenes_main",
        help="List registered reusable scenes (alias for 'playground scene list').",
    ),
    Command(
        name="playground",
        target="embodichain.cli.playground:main",
        help="Discover, inspect, prepare, and run scenes, demos, and robot policies in the Playground.",
    ),
    Command(
        name="show-task",
        target="embodichain.cli.show_task:main",
        help="Inspect a logical task and its deployments.",
    ),
    Command(
        name="dataset",
        target="embodichain.cli.dataset:main",
        help="Validate, split, and recover recorded expert datasets.",
    ),
    Command(
        name="real2sim",
        target="embodichain.data_pipeline.real2sim.cli:main",
        help="Prepare and validate annotated real-to-simulation motion prototypes.",
    ),
    Command(
        name="preview_lerobot_data",
        target="embodichain.lab.scripts.preview_lerobot_data:cli",
        help="Print and validate a recorded LeRobot dataset episode.",
    ),
    Command(
        name="train-rl",
        target="embodichain.learning.rl.train:cli",
        help="Train an RL agent from a JSON or YAML config.",
    ),
    Command(
        name="eval-policy",
        target="embodichain.learning.rl.policy_evaluation.cli:cli",
        help="Evaluate a trained policy in headless or viewer mode.",
    ),
    Command(
        name="annotate-grasp",
        target="embodichain.lab.scripts.annotate_grasp:cli",
        help="Interactively annotate a grasp region on a mesh.",
    ),
    Command(
        name="affordance",
        target="embodichain.cli.affordance:main",
        help="Label grasps and prepare deployment grasp caches.",
    ),
    Command(
        name="label-grasps",
        target="embodichain.lab.scripts.label_grasps:cli",
        help="Alias for affordance label-grasps.",
    ),
    Command(
        name="decompose-urdf",
        target="embodichain.toolkits.acd.cli:main",
        help="Generate convex collision meshes for a URDF.",
    ),
    Command(
        name="benchmark",
        target="embodichain.cli.benchmark:main",
        help="Run EmbodiChain performance benchmarks.",
    ),
    Command(
        name="workspace-cache",
        target="embodichain.cli.workspace_cache:main",
        help="Inspect and clean workspace analyzer caches.",
    ),
    Command(
        name="analyze-workspace",
        target="embodichain.lab.scripts.analyze_workspace:cli",
        help="Analyze a robot's reachable workspace from a URDF/USD asset.",
    ),
)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser.

    Returns:
        The parser used for top-level help and command validation.
    """
    parser = argparse.ArgumentParser(
        prog="embodichain",
        description="EmbodiChain command-line interface.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(
        dest="command",
        metavar="COMMAND",
        title="commands",
    )
    for command in COMMANDS:
        # The command module owns its parser. Disabling help here lets
        # ``embodichain <command> --help`` reach that complete parser.
        subparsers.add_parser(
            command.name,
            add_help=False,
            help=command.help,
            description=command.help,
        )
    return parser


def _load_handler(target: str) -> Callable[[Sequence[str] | None], None]:
    """Load a command handler from a ``module:attribute`` target."""
    module_name, attribute = target.split(":", maxsplit=1)
    module = importlib.import_module(module_name)
    return getattr(module, attribute)


def main(argv: Sequence[str] | None = None) -> None:
    """Dispatch a command through the unified CLI.

    Args:
        argv: Arguments excluding the executable name. Uses ``sys.argv`` when
            omitted.
    """
    parser = build_parser()
    arguments = list(sys.argv[1:] if argv is None else argv)

    if not arguments:
        parser.print_help()
        return

    if arguments[0] in {"-h", "--help"}:
        parser.parse_args(arguments)
        return

    if arguments[0] == "--version":
        parser.parse_args(arguments)
        return

    command_by_name = {command.name: command for command in COMMANDS}
    command = command_by_name.get(arguments[0])
    if command is None:
        parser.error(
            f"argument COMMAND: invalid choice: {arguments[0]!r} "
            f"(choose from {', '.join(command_by_name)})"
        )

    try:
        handler = _load_handler(command.target)
        handler(arguments[1:])
    except ModuleNotFoundError as error:
        if error.name in {"lerobot", "torchcodec", "tensorboard", "wandb"}:
            parser.error(
                f"Missing {error.name}. Run pip install 'embodichain[learning]'."
            )
        if error.name == "embodichain.extensions":
            parser.error(
                "Install official providers with "
                "'python -m pip install -e . -e ./extensions' from the repository root."
            )
        raise


if __name__ == "__main__":
    main()


__all__: list[str] = []
