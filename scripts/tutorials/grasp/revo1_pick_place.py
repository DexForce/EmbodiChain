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

"""Run a UR10 or UR5 and a Revo1 right hand on a supported mesh.

Use --window --skill pickup to watch the arm lift the upright cylinder.
Use --window --seed 19 to try the full pick and place.
The hand-only validation runs headlessly before the arm window opens.
See examples/sim/atomic_skill/revo1.py for the Atomic Skill invocations.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from examples.sim.atomic_skill.__main__ import cli
from examples.sim.atomic_skill.defaults import (
    REVO1_ARMS,
    _add_revo1_args,
    _revo1_sampling_args,
)

__all__ = ["main"]


def main() -> None:
    """Run the chosen skill with the same grasp selection in either display mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skill",
        choices=("pickup", "place"),
        default="place",
        help="Lift and hold, or continue through transport and release (default: place)",
    )
    parser.add_argument(
        "--window",
        action="store_true",
        help="Show the arm motion in the native viewer with real-time pacing",
    )
    parser.add_argument("--robot", choices=REVO1_ARMS, help="Arm model (default: ur10)")
    _add_revo1_args(parser)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", default="outputs/dexterous_grasps/revo1_pick_place")
    args = parser.parse_args()
    command = [
        "--skill",
        args.skill,
        "--gripper",
        "revo1",
        "--output-dir",
        args.out,
        *_revo1_sampling_args(args),
    ]
    if args.window:
        command.append("--real-time")
    else:
        command.extend(["--headless", "--renderer", "no-render"])
    if args.grasp_object:
        command.extend(["--object", args.grasp_object])
    for key in ("robot", "grasps", "mesh", "grasp_count", "seed", "candidate_id"):
        value = getattr(args, key)
        if value is not None:
            command.extend(["--" + key.replace("_", "-"), str(value)])
    cli(command)


if __name__ == "__main__":
    main()
