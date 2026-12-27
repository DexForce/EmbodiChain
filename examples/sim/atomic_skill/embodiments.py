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

"""Select a calibrated embodiment and measure the executed task."""

from __future__ import annotations

import argparse

from embodichain.extensions.robots._manipulation.embodiments import (
    EmbodimentCfg,
    create_embodiment as _create_embodiment,
    create_scene as create_scene,
    MeasuredTaskCheck as MeasuredTaskCheck,
)
from .support import create_tutorial_argument_parser


def create_embodiment(args: argparse.Namespace) -> EmbodimentCfg:
    """Resolve the selected, validated robot and tool pairing."""
    return _create_embodiment(args.robot, args.gripper, args.task)


def parse_arguments() -> argparse.Namespace:
    """Validate the supported task/robot/tool matrix before creating simulation."""
    parser = create_tutorial_argument_parser(
        "Reuse Atomic Skills across robot and gripper configurations.",
        features=("grasp_sampling",),
        default_device="cpu",
        default_renderer="hybrid",
        robot_choices=("ur5", "franka", "arx5", "cobotmagic", "tianji", "w1_030"),
        default_robot=None,
    )
    parser.add_argument(
        "--task", choices=("pick_place", "handover"), default="pick_place"
    )
    parser.add_argument(
        "--gripper", choices=("auto", "pika", "dh_ag95"), default="auto"
    )
    args = parser.parse_args()
    if args.robot is None:
        args.robot = "ur5" if args.task == "pick_place" else "w1_030"
    robots = (
        ("ur5", "franka", "arx5")
        if args.task == "pick_place"
        else ("cobotmagic", "tianji", "w1_030")
    )
    if args.robot not in robots:
        parser.error(f"{args.task} supports robots {', '.join(robots)}")
    mounted = args.robot in ("ur5", "w1_030")
    if args.gripper != "auto" and not mounted:
        parser.error("--gripper pika/dh_ag95 is supported on ur5 and w1_030")
    if args.gripper == "auto":
        args.gripper = "pika" if mounted else "native"
    if args.num_envs != 1:
        parser.error("This walkthrough uses exactly one environment")
    return args


__all__ = [
    "EmbodimentCfg",
    "MeasuredTaskCheck",
    "create_embodiment",
    "create_scene",
    "parse_arguments",
]
