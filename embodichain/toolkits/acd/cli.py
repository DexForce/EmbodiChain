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

"""Command-line interface for URDF convex decomposition."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``embodichain decompose-urdf``."""
    parser = argparse.ArgumentParser(
        prog="embodichain decompose-urdf",
        description="Generate convex or OBB collision geometry for a URDF.",
    )
    parser.add_argument(
        "--urdf_path",
        type=str,
        required=True,
        help="Path to the source URDF.",
    )
    parser.add_argument(
        "--output_urdf_name",
        type=str,
        default="articulation_acd.urdf",
        help="Name of the generated URDF.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help=(
            "Optional output directory. Leaves the source URDF directory unmodified "
            "and stages unchanged meshes via short relative symlinks under vis/."
        ),
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("coacd", "single_hull", "obb"),
        default="coacd",
        help=(
            "Collision generation mode: 'coacd' (multi-hull CoACD), "
            "'single_hull' (compact watertight <=max_hull_vertices convex hull), "
            "or 'obb' (analytical oriented bounding box primitives)."
        ),
    )
    parser.add_argument(
        "--max_convex_hull_num",
        type=int,
        default=8,
        help="Maximum number of convex hulls for each mesh when --mode coacd.",
    )
    parser.add_argument(
        "--max_hull_vertices",
        type=int,
        default=64,
        help="Maximum vertices per hull when --mode single_hull.",
    )
    parser.add_argument(
        "--hull_tolerance_m",
        type=float,
        default=1.5e-4,
        help="Hull outside-violation stopping tolerance in metres when --mode single_hull.",
    )
    parser.add_argument(
        "--include_links",
        type=str,
        action="append",
        default=None,
        help="Regex selecting links to process (repeatable; defaults to all links).",
    )
    parser.add_argument(
        "--exclude_links",
        type=str,
        action="append",
        default=[],
        help="Regex for links whose original collisions are kept (repeatable).",
    )
    parser.add_argument(
        "--strip_collision_links",
        type=str,
        action="append",
        default=[],
        help="Regex for links whose <collision> tags are removed (repeatable).",
    )
    parser.add_argument(
        "--min_link_mass_kg",
        type=float,
        default=None,
        help="Optional minimum link mass clamp (kg) for processed links.",
    )
    parser.add_argument(
        "--recompute_inertia",
        action="store_true",
        help="Recompute inertia after collision generation.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Scale the URDF by three per-axis factors.",
    )
    parser.add_argument(
        "--strip_gazebo_and_transmission",
        action="store_true",
        help="Strip top-level <gazebo> and <transmission> tags from the output URDF.",
    )
    parser.add_argument(
        "--audit_json",
        type=str,
        default=None,
        help="Optional JSON filename (in output directory) to save the collision audit report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Generate optimized collision meshes and an updated URDF.

    Args:
        argv: Arguments excluding the command name. Uses ``sys.argv`` when
            omitted.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    from embodichain.toolkits.acd.urdf_modifider import (
        generate_urdf_collision_convexes,
    )

    generate_urdf_collision_convexes(
        args.urdf_path,
        args.output_urdf_name,
        max_convex_hull_num=args.max_convex_hull_num,
        recompute_inertia=args.recompute_inertia,
        scale=args.scale,
        mode=args.mode,
        output_dir=args.output_dir,
        max_hull_vertices=args.max_hull_vertices,
        hull_tolerance_m=args.hull_tolerance_m,
        include_links=args.include_links,
        exclude_links=args.exclude_links,
        strip_collision_links=args.strip_collision_links,
        min_link_mass_kg=args.min_link_mass_kg,
        strip_gazebo_and_transmission=args.strip_gazebo_and_transmission,
        audit_json_name=args.audit_json,
    )


__all__ = ["main"]
