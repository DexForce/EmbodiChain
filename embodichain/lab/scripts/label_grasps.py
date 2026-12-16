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

"""Write physically validated object-local TCPs for a hand and mesh or a deployment."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import yaml

from embodichain.cli.affordance import (
    _add_physics_option,
    _prepare_deployment,
    _print_paths,
)
from embodichain.data import get_data_path
from embodichain.robot_registry import resolve_robot_cfg
from embodichain.lab.sim.affordance.grasp.config import (
    DEFAULT_NUM_ENVS,
    DEFAULT_PRELOAD_RATIO,
    GraspSamplingCfg,
    _closing_policy,
)
from embodichain.lab.sim.affordance.grasp.labeling import label_grasps

__all__ = ["cli"]


def _asset(value: str | None, root: Path) -> Path:
    if not value:
        raise ValueError("Provide an asset path in the YAML or on the CLI")
    raw = Path(value).expanduser()
    local = root / raw
    path = local if raw.is_absolute() or local.exists() else Path(get_data_path(value))
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def cli(argv: Sequence[str] | None = None) -> None:
    """Save physically validated object-local grasp poses.

    Args:
        argv: Command-line arguments, or None to read the process arguments.
            Use ``--config`` for the mesh, gripper and sampling settings and
            ``--output`` for the destination PyTorch file. Add ``--save-evidence``
            to include object placements and trial measurements. Both output
            formats contain the width and tested hand command for each label.
            Use ``--gym-config`` and ``--output-dir`` to discover the deployment's
            sampled grasps and save their labels under the planning cache keys.
            Add ``--record-video`` to replay those labels in a fresh FastRT process.
    """
    parser = argparse.ArgumentParser(
        prog="embodichain affordance label-grasps",
        description=__doc__,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--config", type=Path, help="Standalone hand and mesh configuration."
    )
    source.add_argument("--gym-config", help="Task Program deployment YAML.")
    parser.add_argument(
        "--record-video",
        action="store_true",
        help="After --gym-config labeling, record one 8 x 8 MP4 per hand and "
        "target under <output-dir>/videos.",
    )
    _add_physics_option(parser)
    parser.add_argument("--mesh", help="Override the target mesh path in the YAML.")
    parser.add_argument(
        "--gripper-urdf", help="Override the standalone hand URDF in the YAML."
    )
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument(
        "--output",
        type=Path,
        help="Destination .pt for a standalone configuration.",
    )
    destination.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for <cache-key>.pt pose files from a deployment.",
    )
    parser.add_argument(
        "--save-evidence",
        action="store_true",
        help="Also save object placements and validation evidence.",
    )
    parser.add_argument(
        "--closing-mode",
        choices=("open_length", "fixed"),
        help="Use each sampled width (default) or the configured fixed grasp command.",
    )
    parser.add_argument(
        "--preload-ratio",
        type=float,
        help="Fraction of the measured open gap to subtract per grasp (default 0.1).",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        help=f"Override the YAML candidate arena count (default {DEFAULT_NUM_ENVS}).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue the checkpoint next to the output.",
    )
    budgets = (
        "stable_poses",
        "max_drops",
        "directions",
        "candidates_per_direction",
        "sample_count",
        "seed",
    )
    for name in budgets:
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    args = parser.parse_args(argv)
    if args.gym_config is not None:
        if args.output_dir is None:
            parser.error("--gym-config requires --output-dir")
        overrides = (
            "mesh",
            "gripper_urdf",
            "num_envs",
            "closing_mode",
            "preload_ratio",
            *budgets,
        )
        if (
            any(getattr(args, key) is not None for key in overrides)
            or args.resume
            or args.save_evidence
        ):
            parser.error(
                "Hand, mesh and sampling overrides, --resume and --save-evidence require --config"
            )
        if args.record_video:
            from embodichain.lab.sim.affordance.grasp.visualization import (
                _label_and_record_grasps,
            )

            try:
                _print_paths(
                    _label_and_record_grasps(
                        args.gym_config, args.output_dir, physics=args.physics
                    ),
                    "No grasp videos were recorded.",
                )
            except (FileNotFoundError, ValueError) as error:
                parser.exit(1, f"{parser.prog}: {error}\n")
        else:
            _prepare_deployment(args, output_dir=args.output_dir)
        return
    if args.record_video:
        parser.error("--record-video requires --gym-config")
    if args.output is None or args.physics:
        parser.error(
            "--config requires --output. Use --gym-config for deployment options."
        )
    if args.output.suffix != ".pt":
        parser.error("Use a .pt output path")
    config = yaml.safe_load(args.config.read_text())
    if not isinstance(config, dict) or not isinstance(config.get("gripper"), dict):
        parser.error("The YAML must contain a gripper settings mapping")
    configured_envs = config.pop("num_envs", DEFAULT_NUM_ENVS)
    num_envs = configured_envs if args.num_envs is None else args.num_envs
    if type(num_envs) is not int or num_envs < 1:
        parser.error("num_envs must be a positive integer")
    unknown = config.keys() - {
        "physics",
        "mesh",
        "gripper_urdf",
        "gripper",
        "rigid",
        "sampling",
        "close_wait_steps",
        "enable_disturbance",
        "collision_threshold",
        "validation_approach_directions",
        "validation_physics_config",
        "closing_mode",
        "preload_ratio",
    }
    if unknown:
        parser.error(f"Unknown configuration fields: {sorted(unknown)}")
    for key in ("closing_mode", "preload_ratio"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    try:
        config.update(
            _closing_policy(
                config.get("closing_mode", "open_length"),
                config.get("preload_ratio", DEFAULT_PRELOAD_RATIO),
            )
        )
    except ValueError as error:
        parser.error(str(error))
    params = dict(config.get("sampling", {}))
    for key in budgets:
        if getattr(args, key) is not None:
            params[key] = getattr(args, key)
    sampling = GraspSamplingCfg(**params)
    base = args.config.resolve().parent
    mesh = _asset(args.mesh or config.get("mesh"), Path.cwd() if args.mesh else base)
    urdf = args.gripper_urdf or config.get("gripper_urdf")
    if urdf:
        hand = _asset(urdf, Path.cwd() if args.gripper_urdf else base)
    elif model := config["gripper"].get("model"):
        preset = resolve_robot_cfg(model, variant=config["gripper"].get("variant"))
        hand = Path(preset.fpath or preset.urdf_cfg.assemble_urdf()).resolve(
            strict=True
        )
    else:
        parser.error(
            "A custom gripper description requires --gripper-urdf or gripper_urdf in YAML"
        )
    checkpoints = args.output.with_suffix(".checkpoints")
    label_grasps(
        config,
        sampling,
        mesh,
        hand,
        args.output,
        checkpoints,
        num_envs,
        args.resume,
        save_evidence=args.save_evidence,
    )
