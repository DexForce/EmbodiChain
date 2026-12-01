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

"""Serve the EmbodiChain catalog or read an existing DexSim Session over stdio."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> None:
    """Start the local EmbodiChain MCP server."""
    parser = argparse.ArgumentParser(prog="embodichain mcp", description=__doc__)
    parser.add_argument("--session", help="Existing DexSim Runtime session ID")
    parser.add_argument(
        "--catalog", action="store_true", help="Expose discovery and catalog resources"
    )
    parser.add_argument(
        "--session-directory", help="Optional DexSim discovery directory"
    )
    parser.add_argument(
        "--experiment-output",
        type=Path,
        help="Store bounded GenSim authoring runs in this directory",
    )
    parser.add_argument(
        "--experiment-agent",
        help="Restrict the experiment server to one agent session and one run",
    )
    args = parser.parse_args(argv)
    if args.experiment_agent is not None and args.experiment_output is None:
        parser.error("--experiment-agent requires --experiment-output")
    if args.experiment_output is not None and (
        args.session or args.session_directory or args.catalog
    ):
        parser.error("--experiment-output requires a separate authoring server")
    if not (args.session or args.catalog or args.experiment_output is not None):
        parser.error("Supply --session, --catalog or --experiment-output")
    if args.session_directory is not None and not args.session:
        parser.error("--session-directory requires --session")
    try:
        if args.experiment_output is not None:
            from embodichain.mcp._experiments import serve as serve_experiments

            serve_experiments(args.experiment_output, args.experiment_agent)
            return
        from embodichain.mcp.server import serve
    except ModuleNotFoundError as exc:
        if exc.name != "mcp" and not (exc.name or "").startswith("mcp."):
            raise
        parser.exit(
            2, f"Install the MCP extra with pip install 'embodichain[mcp]': {exc}\n"
        )
    serve(args.session, directory=args.session_directory, catalog=args.catalog)
