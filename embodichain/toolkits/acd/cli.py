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

"""Command-line interface for URDF collision optimization."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> None:
    """Generate collision geometry and print a conversion summary.

    Args:
        argv: Arguments after the command name. Defaults to the process arguments.
    """
    parser = argparse.ArgumentParser(
        prog="embodichain decompose-urdf",
        description="Generate convex or oriented box collision geometry for a URDF.",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--urdf_path", required=True, help="Source URDF.")
    parser.add_argument(
        "--output_urdf_name",
        default="articulation_acd.urdf",
        help="Filename of the new URDF.",
    )
    parser.add_argument(
        "--output_dir", help="Output directory (default: source directory)."
    )
    parser.add_argument(
        "--mode",
        choices=("coacd", "single_hull", "obb"),
        help="Collision generation mode (default: coacd).",
    )
    parser.add_argument(
        "--max_convex_hull_num",
        type=int,
        default=8,
        help="Maximum number of CoACD hulls per mesh (default: 8).",
    )
    parser.add_argument(
        "--max_hull_vertices",
        type=int,
        help="Vertex budget per single hull (default: 64).",
    )
    parser.add_argument(
        "--include_links",
        action="append",
        help="Select matching links (regex, repeatable).",
    )
    parser.add_argument(
        "--exclude_links",
        action="append",
        help="Keep matching links (regex, repeatable).",
    )
    parser.add_argument(
        "--strip_collision_links",
        action="append",
        help="Remove collisions from matching selected links (regex, repeatable).",
    )
    parser.add_argument(
        "--recompute_inertia",
        action="store_true",
        help="Recompute unit-density inertia on converted links.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="Scale meshes and origins before selecting links.",
    )
    args = vars(parser.parse_args(argv))

    from embodichain.toolkits.acd.urdf_modifider import (
        URDFCollisionOptimizeCfg,
        generate_urdf_collision_convexes,
    )

    source = args.pop("urdf_path")
    output = args.pop("output_urdf_name")
    cfg = URDFCollisionOptimizeCfg(**args)
    result = generate_urdf_collision_convexes(source, output, cfg=cfg)
    print(f"{result.output_path} ({cfg.mode})")
    print(
        f"Converted {len(result.processed_links)} links, removed collisions from {len(result.stripped_links)} links"
    )
    if cfg.mode == "obb":
        print(
            f"{result.original_faces} mesh triangles -> {len(result.processed_links)} boxes"
        )
    else:
        print(
            f"{result.original_faces} -> {result.optimized_faces} mesh triangles, {result.hull_count} hulls"
        )
    if result.max_error_mm is not None:
        print(f"Maximum outside error: {result.max_error_mm:.4g} mm")


if __name__ == "__main__":
    main()
