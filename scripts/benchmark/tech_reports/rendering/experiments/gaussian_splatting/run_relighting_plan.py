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
"""Run the saved low-resolution batch and unmeasured HD quality workloads."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shlex
import subprocess

from ._gaussian_compare_common import asset_fingerprint
from ._paths import ASSETS_DIR, EXPERIMENT_DIR
from .gaussian_compare_html import generate_html_document
from ._gaussian_comparison_modes import (
    RELIGHTING_ENGINES,
    canonical_engine,
    relighting_case_profile,
)

__all__ = ["planned_commands", "combine_reports", "main"]


def planned_commands(plan: dict, output: Path) -> list[list[str]]:
    """Keep quality renders separate from the single batch efficiency matrix."""
    if plan["samples_per_pixel"] != 1:
        raise ValueError("the current comparison contract requires 1 SPP")
    if plan["quality"]["cameras"] != [1] or not plan["quality"]["capture_only"]:
        raise ValueError("quality must use one unmeasured camera")
    commands = []
    for purpose in ("batch", "quality"):
        settings = plan[purpose]
        width, height = settings["resolution"]
        command = [
            "bash",
            str(EXPERIMENT_DIR / "run_benchmark.sh"),
            "--comparison",
            "relighting",
            "--engines",
            ",".join(plan.get("engines", RELIGHTING_ENGINES)),
            "--max-bounces",
            str(plan["max_bounces"]),
            "--repeats",
            str(plan["repeats"]),
            "--cameras",
            ",".join(map(str, settings["cameras"])),
            "--width",
            str(width),
            "--height",
            str(height),
            "--output-dir",
            str(output / purpose),
        ]
        command.extend(
            (
                "--warmup",
                str(plan.get("warmup", 64)),
                "--measure",
                str(plan.get("measure", 120)),
            )
        )
        command.extend(plan.get("benchmark_args", []))
        if purpose == "batch" and plan.get("isaac_cameras") is not None:
            for count in settings["cameras"]:
                if count not in plan["isaac_cameras"] and "isaacsim" in plan.get(
                    "engines", RELIGHTING_ENGINES
                ):
                    command.extend(("--skip", f"isaacsim:{count}"))
        if purpose == "quality":
            command.append("--capture-only")
        commands.append(command)
    return commands


def combine_reports(batch: dict, quality: dict, plan: dict) -> dict:
    """Use only batch rows for timing and only HD rows for illustration."""
    left, right = batch["configuration"], quality["configuration"]
    if (
        left.get("max_bounces") != plan["max_bounces"]
        or left.get("samples_per_pixel") != plan["samples_per_pixel"]
    ):
        raise ValueError("saved reports do not match the planned path budget")
    if (
        left.get("resolution") != plan["batch"]["resolution"]
        or right.get("resolution") != plan["quality"]["resolution"]
    ):
        raise ValueError("saved reports do not match the planned resolutions")
    for field in (
        "max_bounces",
        "samples_per_pixel",
        "output_srgb",
        "isaac_lighting_profile",
        "engines",
        "case_profiles",
        "tone_mapping",
        "relighting_lights_by_engine",
    ):
        if left.get(field) != right.get(field):
            raise ValueError(f"quality/batch contract differs: {field}")
    if plan.get("engines"):
        expected_profiles = {
            engine: relighting_case_profile(engine, plan["max_bounces"])
            for engine in plan["engines"]
        }
        if left.get("case_profiles") != expected_profiles:
            raise ValueError("saved reports do not match the planned per-case profiles")
    for field in ("relighting_rig", "camera_file"):
        left_value, right_value = left.get(field), right.get(field)
        left_signature = (
            left_value.get("sha256") if isinstance(left_value, dict) else left_value
        )
        right_signature = (
            right_value.get("sha256") if isinstance(right_value, dict) else right_value
        )
        if left_signature != right_signature:
            raise ValueError(f"quality/batch inputs differ: {field}")
        recorded = [
            {
                (row.get(field) or {}).get("sha256")
                for row in report["results"]
                if row.get("status") == "ok"
            }
            for report in (batch, quality)
        ]
        if recorded[0] and recorded[1] and recorded[0] != recorded[1]:
            raise ValueError(f"quality/batch recorded fingerprints differ: {field}")
    assets = [
        {
            (row.get("asset") or {}).get("sha256")
            for row in report["results"]
            if row.get("status") == "ok"
        }
        for report in (batch, quality)
    ]
    if assets[0] and assets[1] and assets[0] != assets[1]:
        raise ValueError("quality/batch Gaussian assets differ")
    if not right.get("capture_only") or any(
        row.get("frame_times_ms") for row in quality["results"]
    ):
        raise ValueError("quality captures must not contain efficiency samples")
    combined = copy.deepcopy(batch)
    combined["image_results"] = copy.deepcopy(quality["results"])
    combined["configuration"].update(
        quality_resolution=right["resolution"],
        quality_capture_only=True,
        single_camera_efficiency_sheet=plan["single_camera_efficiency_sheet"],
    )
    combined.setdefault("provenance", {})["quality_configuration"] = right
    return combined


def _camera_counts(raw: str, *, allow_empty: bool = False) -> list[int]:
    counts = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if (
        (not counts and not allow_empty)
        or any(item <= 0 for item in counts)
        or len(counts) != len(set(counts))
    ):
        raise ValueError("camera counts must be unique positive integers")
    return counts


def main() -> int:
    """Execute each planned configuration once, or print the commands only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, default=ASSETS_DIR / "relighting_run_plan.json"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    for flag in (
        "ply",
        "camera-file",
        "relighting-rig",
        "isaac-experience",
        "isaac-relighting-mdl",
        "asset-root",
        "asset-manifest",
    ):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--engines", help="Active relighting case IDs, comma-separated")
    parser.add_argument(
        "--batch-cameras", help="Efficiency camera counts, comma-separated"
    )
    parser.add_argument(
        "--isaac-cameras", help="Isaac efficiency subset; quality still uses one camera"
    )
    for flag in (
        "warmup",
        "measure",
        "repeats",
        "max-bounces",
        "gpu-id",
        "min-free-vram-mib",
    ):
        parser.add_argument("--" + flag, type=int)
    parser.add_argument("--allow-unsafe-isaac-batch", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if args.engines is not None:
        plan["engines"] = [
            canonical_engine(item.strip())
            for item in args.engines.split(",")
            if item.strip()
        ]
        if not plan["engines"] or any(
            engine not in RELIGHTING_ENGINES for engine in plan["engines"]
        ):
            parser.error("--engines requires supported relighting cases")
    if args.batch_cameras is not None:
        plan["batch"]["cameras"] = _camera_counts(args.batch_cameras)
    if args.isaac_cameras is not None:
        plan["isaac_cameras"] = _camera_counts(args.isaac_cameras, allow_empty=True)
        if not plan["isaac_cameras"]:
            plan["engines"] = [
                engine
                for engine in plan.get("engines", RELIGHTING_ENGINES)
                if engine != "isaacsim"
            ]
    for field in ("warmup", "measure", "repeats", "max_bounces"):
        value = getattr(args, field)
        if value is not None:
            if value < (0 if field == "warmup" else 1):
                parser.error(f"invalid --{field.replace('_', '-')}")
            plan[field] = value
    common = []
    for flag in (
        "ply",
        "camera-file",
        "relighting-rig",
        "isaac-experience",
        "isaac-relighting-mdl",
        "asset-root",
        "asset-manifest",
    ):
        value = getattr(args, flag.replace("-", "_"))
        if value is not None:
            common.extend(("--" + flag, str(value.expanduser().absolute())))
    for flag in ("gpu-id", "min-free-vram-mib"):
        value = getattr(args, flag.replace("-", "_"))
        if value is not None:
            if value < 0:
                parser.error(f"--{flag} must be nonnegative")
            common.extend(("--" + flag, str(value)))
    if args.allow_unsafe_isaac_batch:
        common.append("--allow-unsafe-isaac-batch")
    plan["benchmark_args"] = common
    plan["case_profiles"] = {
        engine: relighting_case_profile(engine, plan["max_bounces"])
        for engine in plan.get("engines", RELIGHTING_ENGINES)
    }
    output = args.output_dir.expanduser().resolve()
    commands = planned_commands(plan, output)
    for command in commands:
        print(shlex.join(command), flush=True)
    if args.dry_run:
        return 0
    if output.exists():
        raise SystemExit("use a new output directory; existing runs are not repeated")
    output.mkdir(parents=True)
    (output / "run_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    statuses = []
    for command in commands:
        result = subprocess.run(command)
        statuses.append(result.returncode)
        if result.returncode not in (0, 1):
            return result.returncode
    batch_path = output / "batch/comparison.json"
    quality_path = output / "quality/comparison.json"
    combined = combine_reports(
        json.loads(batch_path.read_text()), json.loads(quality_path.read_text()), plan
    )
    combined["provenance"].update(
        batch_report=asset_fingerprint(batch_path),
        quality_report=asset_fingerprint(quality_path),
    )
    destination = output / "comparison.json"
    destination.write_text(json.dumps(combined, indent=2) + "\n")
    (output / "comparison.html").write_text(
        generate_html_document(
            combined, source_label=str(destination), artifact_root=output
        )
    )
    return 0 if all(status == 0 for status in statuses) else 1


if __name__ == "__main__":
    raise SystemExit(main())
