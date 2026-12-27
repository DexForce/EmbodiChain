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

"""Prepare a robot-specific archive or corpus without changing its selection."""

from __future__ import annotations

import argparse
from pathlib import Path

from embodichain.data_pipeline.retargeting import retarget
from embodichain.extensions.robots._motion import load_retarget_rig

__all__: list[str] = []


def main() -> None:
    """Convert one source to the target profile's training layout."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-profile", help="Source robot vendor/model")
    source.add_argument(
        "--bvh-map", type=Path, help="BVH axes, units and semantic names"
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--source-urdf",
        type=Path,
        help="Use this robot model instead of the prepared or profile asset",
    )
    parser.add_argument(
        "--target-urdf", type=Path, help="Override the destination profile asset"
    )
    parser.add_argument("--target-profile", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--batch-frames", type=int, default=1024, help="Maximum concurrent IK frames"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent clip solvers on the same device",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--cache", type=Path, help="Reuse completed clips across interrupted builds"
    )
    args = parser.parse_args()
    if args.bvh_map and args.source_urdf:
        parser.error("--source-urdf requires --source-profile")
    retarget(
        args.source,
        args.output,
        source_profile=args.bvh_map
        or load_retarget_rig(
            args.source_profile, source=args.source, asset=args.source_urdf
        ),
        target_profile=load_retarget_rig(args.target_profile, asset=args.target_urdf),
        device=args.device,
        batch_frames=args.batch_frames,
        workers=args.workers,
        cache=args.cache,
        progress=print,
    )


if __name__ == "__main__":
    main()
