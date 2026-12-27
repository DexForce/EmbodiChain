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

"""Offline calibration commands. Do not start a simulator or control hardware."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

__all__ = ["main"]


def _encode(data: dict[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _execute(args: argparse.Namespace) -> dict[str, Any]:
    from embodichain.lab.calibration.fit import (
        fit_calibration,
        select_calibration_poses,
        verify_calibration,
    )
    from embodichain.lab.calibration.profile import CalibrationProfile
    from embodichain.lab.calibration.versions import save_version

    if args.command == "import-roboras":
        from embodichain.lab.calibration.roboras import load_roboras_package

        profile = load_roboras_package(
            args.package, _read(args.binding), group=args.group
        )
        report = {
            "schema": "embodichain.import-report/1",
            "profile_digest": profile.digest,
            "source": profile.to_dict()["source"],
            "status": "imported",
        }
    else:
        raw = _read(args.capture)
        root = args.capture.parent
        if args.command == "select":
            return {"frame_ids": select_calibration_poses(raw, args.count, root=root)}
        if args.command == "verify":
            return verify_calibration(
                CalibrationProfile.load(args.profile), raw, root=root
            )
        if args.command == "corners":
            from embodichain.lab.calibration.corners import extract_corners

            measured = extract_corners(raw, root=root)
            for chain in measured["chains"].values():
                chain["urdf"] = str((root / chain["urdf"]).resolve(strict=True))
            encoded = _encode(measured)
            with args.output.open("x", encoding="utf-8") as output:
                output.write(encoded)
            return {"capture": str(args.output.resolve())}
        profile, report = fit_calibration(raw, root=root)
    location = save_version(args.output, profile, report)
    return {
        "directory": str(location),
        **(
            {"binding": profile.default_binding.to_dict()}
            if profile.default_binding
            else {}
        ),
        **{
            k: report[k]
            for k in ("profile_digest", "status", "passed", "violations", "metrics")
            if k in report
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Dispatch a calibration command. Exit with status 1 for failed qualification.

    Args:
        argv: Command arguments excluding the executable and subcommand.
    """
    parser = argparse.ArgumentParser(
        prog="embodichain calibration", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("fit", "Fit and qualify a new version from synchronized measurements"),
        ("verify", "Check fresh measurements against a qualified version"),
        ("select", "Select eligible poses covering the workspace"),
        ("corners", "Extract rectified ChArUco corners from recorded images"),
        ("import-roboras", "Import a layered Piper package and a main5 distribution"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        if name == "verify":
            cmd.add_argument("profile", type=Path)
        if name == "import-roboras":
            cmd.add_argument("package", type=Path)
            cmd.add_argument("binding", type=Path)
            cmd.add_argument(
                "--group", choices=["G1", "G2", "G3", "G4", "G5"], default="G5"
            )
        else:
            cmd.add_argument("capture", type=Path)
        if name == "select":
            cmd.add_argument("--count", type=int, required=True)
        if name in ("corners", "fit", "import-roboras"):
            cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = _execute(args)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(_encode(result), end="")
    if result.get("passed") is False:
        raise SystemExit(1)
