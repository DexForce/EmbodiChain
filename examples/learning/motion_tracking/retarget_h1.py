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

"""Retarget prepared 50 Hz G1 clips to the floating-base DexForce H1."""

from __future__ import annotations

import argparse
from pathlib import Path
from functools import partial

from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT
from embodichain.data_pipeline.datasets._motion_retarget import retarget_batches
from embodichain.extensions.robots.dexforce.h1.retargeting import retarget_g1_library

__all__: list[str] = []


def main() -> None:
    """Convert clips in source order and publish a validated local motion library."""
    root = Path(EMBODICHAIN_DEFAULT_DATA_ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=root / "LAFAN1G1",
        help="Prepared G1 archive and robot directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "LAFAN1H1",
        help="New or empty output directory",
    )
    parser.add_argument(
        "--h1-urdf",
        type=Path,
        help="Optional prepared H1 URDF next to its glb directory",
    )
    parser.add_argument(
        "--clips", nargs="+", help="Only convert the specified clips, in source order"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of CPU processes for independent clips",
    )
    parser.add_argument(
        "--batch-frames",
        type=int,
        help="Convert whole clips in bounded batches and publish only the tracking archive and recording groups",
    )
    args = parser.parse_args()
    try:
        convert = partial(
            retarget_g1_library,
            h1_urdf=args.h1_urdf,
            workers=args.workers,
            progress=partial(print, flush=True),
        )
        if args.batch_frames is None:
            convert(args.source, args.output, clips=args.clips)
        elif args.clips is not None:
            parser.error("Use --batch-frames with the complete source")
        else:
            print(
                retarget_batches(args.source, args.output, convert, args.batch_frames)
            )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
