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

"""Record a 16 × 16 DexTrove grasp grid using the physical grasp benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

__all__: list[str] = []


def main() -> None:
    """Run the highest-ranked grasp once per compatible object and gripper."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dextrove-root",
        type=Path,
        required=True,
        help="Downloaded DexTrove directory containing categories/.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/benchmarks/grasp-dextrove-grid256-video-example"),
    )
    parser.add_argument(
        "--grid-pages",
        type=int,
        metavar="N",
        help="Limit the recording to the first N batches of 256 pairs.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse complete recorded pages in the output directory.",
    )
    args = parser.parse_args()

    from embodichain.extensions.benchmarks.grasp_pose_generator.cli import (
        main as benchmark,
    )

    command = [
        "run",
        "--dextrove-root",
        str(args.dextrove_root),
        "--grid",
        "256",
        "--headless",
        "--record-grid",
        "--output",
        str(args.output),
    ]
    if args.grid_pages is not None:
        command.extend(["--grid-pages", str(args.grid_pages)])
    if args.resume:
        command.append("--resume")
    benchmark(command)


if __name__ == "__main__":
    main()
