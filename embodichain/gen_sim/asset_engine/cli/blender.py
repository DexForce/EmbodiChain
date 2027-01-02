# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Convert a Blender scene or a named selection into one physical USD asset."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

__all__: list[str] = []


def main(argv: Sequence[str] | None = None, *, prog: str) -> None:
    """Inspect or convert a Blender asset without starting any model services.

    Args:
        argv: Command arguments after the operation name.
        prog: Fully qualified CLI command.
    """
    parser = argparse.ArgumentParser(
        prog=prog,
        description=__doc__,
        epilog="Select Blender with EMBODICHAIN_BLENDER_EXECUTABLE or EMBODICHAIN_BLENDER_PYTHON.",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Blender project (.blend) or self-contained .glb.",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--list-objects",
        action="store_true",
        help="List selectable names as JSON and exit.",
    )
    action.add_argument(
        "--output",
        type=Path,
        help="New directory for USD, local GLB and audit records.",
    )
    parser.add_argument(
        "--object",
        dest="names",
        action="append",
        default=[],
        help="Exact object name. Repeat to group parts. Defaults to all visible geometry.",
    )
    parser.add_argument(
        "--origin",
        choices=("center", "world"),
        default="center",
        help="Use the selection bounds center (default) or the source world origin.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Additional uniform scale after conversion to meters.",
    )
    parser.add_argument("--body", choices=("static", "dynamic"), default="static")
    parser.add_argument(
        "--mass-kg", type=float, help="Positive mass, required only for a dynamic body."
    )
    parser.add_argument(
        "--collision",
        choices=("triangle_mesh", "convex_hull"),
        help="One collider per mesh. Defaults to triangles for static, hulls for dynamic.",
    )
    parser.add_argument(
        "--friction",
        type=float,
        default=0.5,
        help="Static and dynamic friction coefficient.",
    )
    parser.add_argument("--restitution", type=float, default=0.0)
    parser.add_argument(
        "--package",
        action="store_true",
        help="Also validate and write asset_package.zip.",
    )
    args = parser.parse_args(argv)

    from ..pipeline._blender import _convert, _list_objects

    try:
        if args.list_objects:
            print(json.dumps(_list_objects(args.input), ensure_ascii=False, indent=2))
            return
        path = _convert(
            args.input,
            args.output,
            names=args.names,
            origin=args.origin,
            scale=args.scale,
            body=args.body,
            mass_kg=args.mass_kg,
            collision=args.collision,
            friction=args.friction,
            restitution=args.restitution,
            package=args.package,
        )
    except FileExistsError as exc:
        parser.error(f"Output already exists: {exc}")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"SimReady USD written to {path}")
    print(f"Conversion manifest written to {args.output / 'manifest.json'}")
