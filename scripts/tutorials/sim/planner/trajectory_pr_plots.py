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
"""Plot trajectory geometry and timing features without starting simulation."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/embodichain-matplotlib")

import matplotlib.pyplot as plt

from embodichain.lab.scripts._trajectory_plots import PLOTS


def main() -> None:
    """Generate and optionally display one diagnostic plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=PLOTS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    output = args.output or Path("outputs/trajectory_plots") / f"{args.scenario}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure = PLOTS[args.scenario]()
    figure.savefig(output, dpi=160, bbox_inches="tight")
    print(f"{args.scenario}: {len(figure.axes)} axes saved to {output}")
    for axis in figure.axes:
        print(axis.get_ylabel(), "range", axis.get_ylim())
    if args.show:
        plt.show()
    plt.close(figure)


if __name__ == "__main__":
    main()
