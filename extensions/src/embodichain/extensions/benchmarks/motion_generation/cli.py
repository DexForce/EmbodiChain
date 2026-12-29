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

"""Command-line entrypoint for Motion Generation Benchmark."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import json
from pathlib import Path

import torch

from .config import SuiteSpec, available_builtin_suites, load_suite
from .contracts import BenchmarkReport, ExecutionMode
from .reporting import compare_reports, format_markdown_report
from .runner import DEFAULT_CORPUS_ROOT, run_benchmark

__all__ = [
    "add_parser_arguments",
    "build_parser",
    "main",
    "run_from_args",
]


def add_parser_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach Motion Generation Benchmark flags to ``parser``."""
    parser.add_argument(
        "--suite",
        "-s",
        nargs="+",
        default=["franka_smoke"],
        help=(
            "One or more builtin suite names (e.g. franka_smoke, franka_standard, "
            "franka_full, all_robots_smoke) or YAML paths."
        ),
    )
    parser.add_argument(
        "--list-suites",
        action="store_true",
        help="List all installed builtin suites and exit.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Execution device (cpu, cuda, cuda:0, ...).",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "offline", "online"),
        default="all",
        help="Select Offline Planning, Online Reactive, or both branches.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Optional subset of method IDs (e.g. nmg_offline nmg_online toppra curobo dls_servo).",
    )
    parser.add_argument(
        "--tracks",
        nargs="+",
        default=None,
        help="Optional subset of track IDs (reaching, multi_waypoint, tight_limits, hold_stability, dynamic_switch, unreachable).",
    )
    parser.add_argument(
        "--nmg-bundle-path",
        type=Path,
        default=None,
        help="Optional exported NMG ModelBundle directory overriding pretrained weights.",
    )
    parser.add_argument(
        "--nmg-format",
        choices=("onnx", "pt2", "weights"),
        default=None,
        help="Explicit NMG execution format.",
    )
    parser.add_argument(
        "--corpus-root",
        type=Path,
        default=DEFAULT_CORPUS_ROOT,
        help="Directory storing immutable static .safetensors corpora.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output directory for summary.json, outcomes.jsonl, and report.md.",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Optional reference summary.json to compute paired deltas against.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable TorchInductor compilation for kinematics and compilable NMG models (warmed up before timed trials).",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Generate and freeze static .safetensors corpora without running methods.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="embodichain benchmark motion-generation",
        description="Evaluate Offline Planners and Online Reactive Controllers on static Tier-1/2 suites.",
    )
    add_parser_arguments(parser)
    return parser


def run_from_args(args: argparse.Namespace) -> BenchmarkReport | None:
    """Execute benchmark CLI action from parsed ``args``."""
    if getattr(args, "list_suites", False):
        for name in available_builtin_suites():
            print(name)
        return None

    suites: list[SuiteSpec] = []
    for item in args.suite:
        suites.extend(load_suite(item))

    modes: tuple[ExecutionMode, ...] = (
        ("offline", "online") if args.mode == "all" else (args.mode,)
    )
    output = args.output
    if output is None and not args.prepare_only:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output = Path("outputs") / "benchmarks" / "motion_generation" / stamp

    report = run_benchmark(
        suites,
        device=args.device,
        corpus_root=args.corpus_root,
        output_dir=output,
        methods=args.methods,
        modes=modes,
        tracks=args.tracks,
        nmg_bundle_path=args.nmg_bundle_path,
        nmg_format=args.nmg_format,
        compile=bool(getattr(args, "compile", False)),
        prepare_only=args.prepare_only,
    )
    if args.prepare_only:
        print(
            json.dumps(
                {"corpus_digests": report.corpus_digests}, indent=2, sort_keys=True
            )
        )
        return report

    print(format_markdown_report(report))
    if output is not None:
        print(f"Artifacts written to: {output}")
    if args.compare is not None:
        ref = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        diff = compare_reports(report.to_summary_dict(), ref)
        if output is not None:
            (output / "comparison.json").write_text(
                json.dumps(diff, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(json.dumps(diff, indent=2, sort_keys=True))
    return report


def main(argv: Sequence[str] | None = None) -> BenchmarkReport | None:
    parser = build_parser()
    return run_from_args(parser.parse_args(argv))
