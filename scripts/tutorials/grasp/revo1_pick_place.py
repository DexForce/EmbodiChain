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

"""Shortcut to the Revo1 PickUp + Place example.

See examples/sim/atomic_skill/revo1.py for the two Atomic Skill invocations.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from examples.sim.atomic_skill.__main__ import cli

__all__ = ["main"]


def main() -> None:
    """Keep the original validation archive and output arguments available."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--grasps", help="Optional Revo1 validated.npz with its validation records"
    )
    source.add_argument("--mesh", help="Object mesh in metres, Z up")
    source.add_argument("--object", choices=("cube", "box", "cylinder"))
    parser.add_argument("--grasp-count", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--candidate-id", type=int)
    parser.add_argument("--out", default="outputs/dexterous_grasps/revo1_pick_place")
    args = parser.parse_args()
    command = [
        "--skill",
        "place",
        "--gripper",
        "revo1",
        "--headless",
        "--renderer",
        "no-render",
        "--output-dir",
        args.out,
    ]
    for key in ("grasps", "mesh", "object", "grasp_count", "seed", "candidate_id"):
        value = getattr(args, key)
        if value is not None:
            command.extend(["--" + key.replace("_", "-"), str(value)])
    cli(command)


if __name__ == "__main__":
    main()
