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

"""Command-line interface for Asset Engine ingest and generation."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from embodichain.gen_sim.services.runtime import GenSimServices, service_entry

if TYPE_CHECKING:
    from embodichain.gen_sim.asset_engine.pipeline._generation import GenerationResult


@service_entry
def cli_ingest_single(
    input_dir: str,
    output_dir: str,
    category: str,
    *,
    services: GenSimServices | None = None,
) -> None:
    """Ingest one asset directory.

    Args:
        input_dir: Directory containing the source asset.
        output_dir: Root directory for generated assets.
        category: Semantic category assigned to the asset.

    Raises:
        FileNotFoundError: If the input directory does not exist.
    """
    os.environ["PYOPENGL_PLATFORM"] = "egl"

    from embodichain.gen_sim.asset_engine.io.json_store import JsonStore
    from embodichain.gen_sim.asset_engine.parser.base import ParserManager
    from embodichain.gen_sim.asset_engine.pipeline.ingest import ingest_one_asset

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_path}")

    output_path.mkdir(parents=True, exist_ok=True)
    store = JsonStore(output_path)
    manager = ParserManager(services=services)

    print(f"Processing Single Asset: {input_path.name} (Category: {category})")

    try:
        asset = ingest_one_asset(
            asset_dir=input_path,
            category=category,
            output_root=output_path,
            store=store,
            manager=manager,
            services=services,
        )

    finally:
        services.write_records(output_path / "service_calls.json")
    if asset:
        print("Successfully processed")
    else:
        print("No asset returned (might be direct_copy mode)")


def _ingest_main(
    argv: Sequence[str] | None = None, *, prog: str, epilog: str | None = None
) -> None:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Convert a raw asset directory into a SimReady asset.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--input",
        "--input-dir",
        "--input_dir",
        dest="input_dir",
        type=str,
        required=True,
        help="Path to the single asset directory.",
    )
    parser.add_argument(
        "--output",
        "--output-root",
        "--output_root",
        dest="output_root",
        type=str,
        required=True,
        help="Root directory for generated assets.",
    )
    parser.add_argument(
        "--category",
        type=str,
        required=True,
        help="Specify the category for this asset (e.g., 'cup', 'chair')",
    )
    args = parser.parse_args(argv)

    cli_ingest_single(args.input_dir, args.output_root, args.category)


def _add_generation_output_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="New directory for the USD and run records.",
    )
    parser.add_argument(
        "--package",
        action="store_true",
        help="Also write an AssetRevision ZIP for DexTrove ingestion.",
    )


def _generate_mesh_main(argv: Sequence[str], *, prog: str) -> None:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Generate one USD mesh from an image and a binary object mask.",
    )
    parser.add_argument("--image", type=Path, required=True, help="Source image.")
    parser.add_argument(
        "--mask", type=Path, required=True, help="Binary mask aligned with the image."
    )
    _add_generation_output_options(parser)
    args = parser.parse_args(argv)

    from embodichain.gen_sim.asset_engine.pipeline._generation import generate_mesh

    try:
        result = generate_mesh(
            args.image, args.mask, args.output_root, package=args.package
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{prog}: {error}\n")

    _print_generation_result(result, artifact_label="USD mesh")


def _generate_articulation_main(argv: Sequence[str], *, prog: str) -> None:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Generate one articulated USDC from a text description and optional reference image.",
    )
    parser.add_argument(
        "--prompt", required=True, help="Describe the articulated asset."
    )
    parser.add_argument("--image", type=Path, help="Optional reference image.")
    _add_generation_output_options(parser)
    args = parser.parse_args(argv)

    from embodichain.gen_sim.asset_engine.pipeline._generation import (
        generate_articulation,
    )

    try:
        result = generate_articulation(
            args.prompt, args.output_root, image_path=args.image, package=args.package
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{prog}: {error}\n")

    _print_generation_result(result, artifact_label="Articulated USDC")


def _print_generation_result(result: GenerationResult, *, artifact_label: str) -> None:
    print(f"{artifact_label} written to {result.artifact_path}")
    print(f"Run manifest written to {result.manifest_path}")
    print(f"Service calls written to {result.service_calls_path}")
    if result.evidence_path is not None:
        print(f"Request evidence written to {result.evidence_path}")
    if result.package_path is not None:
        print(f"AssetRevision package written to {result.package_path}")


def main(
    argv: Sequence[str] | None = None, *, prog: str = "embodichain asset-engine"
) -> None:
    """Run the Asset Engine CLI.

    Args:
        argv: Arguments excluding the command name. Uses ``sys.argv`` when
            omitted.
        prog: Display name used in help and errors.
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["generate-mesh"]:
        _generate_mesh_main(arguments[1:], prog=f"{prog} generate-mesh")
        return
    if arguments[:1] == ["generate-articulation"]:
        _generate_articulation_main(arguments[1:], prog=f"{prog} generate-articulation")
        return

    _ingest_main(
        arguments,
        prog=prog,
        epilog=(
            "Generation commands\n"
            f"  {prog} generate-mesh --help\n"
            f"  {prog} generate-articulation --help"
        ),
    )


if __name__ == "__main__":
    main()


__all__ = ["cli_ingest_single", "main"]
