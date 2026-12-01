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

"""Run one of the Task Program fault-injection scenarios."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from importlib import import_module
import sys

__all__ = ["main"]

_CASES = {
    "hand-over": ("_hand_over", "Dual-UR5 source-grip loss and workflow recovery."),
    "pick-place": (
        "_pick_place",
        "Franka target, grasp, release, and settling disturbances.",
    ),
    "dynamic-obstacle": (
        "_dynamic_obstacle",
        "Replan a Cartesian motion when an obstacle moves.",
    ),
    "motion-feedback": (
        "_motion_feedback",
        "Tracking divergence, feedback loss, and parallel isolation.",
    ),
    "press": ("_press", "Try a declared wrist-roll alternative before dispatch."),
    "pour": ("_pour", "Stop before pouring when measured bottle lift fails."),
    "drawer": (
        "_drawer_rail",
        "Recover drawer storage after the rail moves unexpectedly.",
    ),
    "push": ("_push", "Replan a planar push after the cube shifts."),
    "stack": ("_stack", "Reacquire a dropped block and finish stacking."),
}


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch example arguments to the selected fault-injection scenario.

    Args:
        argv: Arguments following the recovery example path.

    Returns:
        Exit code from the selected scenario.
    """
    parser = argparse.ArgumentParser(
        prog="embodichain run-example sim/task_program/recovery", description=__doc__
    )
    parser.add_argument("case", choices=_CASES, metavar="CASE")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, metavar="ARG")
    parser.epilog = "\n".join(
        f"  {case:<18}{description}" for case, (_, description) in _CASES.items()
    )
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    arguments = sys.argv[1:] if argv is None else list(argv)
    if not arguments:
        parser.print_help()
        return 0
    args = parser.parse_args(arguments)
    module, _ = _CASES[args.case]
    return import_module(f".{module}", __package__).main(args.arguments)


if __name__ == "__main__":
    raise SystemExit(main())
