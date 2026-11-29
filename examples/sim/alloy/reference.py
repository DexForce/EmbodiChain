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

"""Run a pinned upstream example and retain its native output for video comparison."""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

SCRIPTS = {
    "01_drop_box": "api/01_drop_box.py",
    "02_gripper_lift": "api/02_gripper_lift.py",
    "04_cloth_on_ball": "api/04_cloth_on_ball.py",
    "10_cloth_and_rigid": "basics/10_cloth_and_rigid.py",
    "soft_fluid_cup": "soft/soft_fluid_cup.py",
    "06_tilt_pour": "api/06_tilt_pour.py",
}


def main() -> None:
    """Run one example with the upstream checkout first on the import path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("case", choices=SCRIPTS)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--sample-dt",
        type=float,
        help="Retain a snapshot every N seconds of simulation time",
    )
    args = parser.parse_args()
    if args.sample_dt is not None and args.sample_dt <= 0:
        parser.error("--sample-dt must be positive")
    checkout = args.checkout.resolve()
    sys.path.insert(0, str(checkout))
    script = checkout / "examples" / SCRIPTS[args.case]
    out = args.out.resolve() / args.case
    out.mkdir(parents=True, exist_ok=True)
    sys.argv = [str(script), str(out)]
    if args.case != "soft_fluid_cup" and args.sample_dt is None:
        runpy.run_path(str(script), run_name="__main__")
        return
    # This upstream script accepts a duration and prints metrics. Retain the
    # trajectory returned by its own run without changing its stepping.
    from alloy.api.sim import Sim

    run = Sim.run

    def record(sim, *run_args, **kwargs):
        if args.sample_dt is not None:
            kwargs["every"] = max(1, round(args.sample_dt / sim.dt))
        traj = run(sim, *run_args, **kwargs)
        if args.case == "soft_fluid_cup":
            traj.world(0).save(out / "traj.npz")
        return traj

    if args.case == "soft_fluid_cup":
        sys.argv = [str(script), "0.5"]
    with patch.object(Sim, "run", record):
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
