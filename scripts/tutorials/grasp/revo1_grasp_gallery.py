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

"""Record UR10 + Revo1 pickups and play them in a portable offline gallery.

Run from the project root for CoffeeCup/cup.obj at its original scale, or supply
--objects cylinder cube box or --grasps PATH/validated.npz ... to compare objects.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import webbrowser

import numpy as np

__all__ = ["main"]

_ROOT = Path(__file__).resolve().parents[3]
_OBJECTS = ("cylinder", "cube", "box")


def _run(directory: Path, module: str, *args: str) -> int:
    # Each physics world owns its own simulator and renderer.
    directory.mkdir(parents=True)
    with (directory / "run.log").open("w") as log:
        return subprocess.run(
            [sys.executable, "-m", module, *args],
            cwd=_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
        ).returncode


def _validate(source: list[str], directory: Path, args: argparse.Namespace) -> Path:
    print(f"Validating {' '.join(source)} ...", flush=True)
    status = _run(
        directory,
        "scripts.tutorials.grasp.dexterous_grasp_generator",
        "--headless",
        "--physics",
        args.physics,
        *source,
        "--seed",
        str(args.seed),
        "--out",
        str(directory),
    )
    if status:
        raise RuntimeError(f"Validation failed. See {directory / 'run.log'}")
    return directory / "validated.npz"


def _record(archive: Path, directory: Path, cid: int, args: argparse.Namespace) -> dict:
    print(f"Recording {archive.parent.name} #{cid} ...", flush=True)
    status = _run(
        directory,
        "examples.sim.atomic_skill",
        "--skill",
        "pickup",
        "--robot",
        "ur10",
        "--gripper",
        "revo1",
        "--physics",
        args.physics,
        "--grasps",
        str(archive),
        "--candidate-id",
        str(cid),
        "--seed",
        str(args.seed),
        "--headless",
        "--renderer",
        "hybrid",
        "--save-video",
        "--record-size",
        *map(str, args.record_size),
        "--output-dir",
        str(directory),
    )
    report = directory / "result.json"
    result = json.loads(report.read_text()) if report.exists() else {}
    video = directory / "00_revo1_pickup.mp4"
    success = status == 0 and result.get("success", False)
    reason = result.get("reason", "")
    if not success or not video.exists():
        print(f"Check {directory / 'run.log'}", file=sys.stderr)
    return dict(
        id=cid,
        success=success,
        reason=reason,
        lift=result.get("lift_mm"),
        video=(
            base64.b64encode(video.read_bytes()).decode("ascii")
            if video.exists()
            else ""
        ),
    )


def _gallery(archives: list[Path], out: Path, args: argparse.Namespace) -> Path:
    objects = []
    for index, archive in enumerate(archives):
        with np.load(archive) as rows:
            if "measured_object_from_tcp" not in rows:
                raise ValueError(f"Expected a validated hand archive, got {archive}")
            ids = rows["candidate_ids"]
            palms, targets = rows["object_from_palm"], rows["target_qpos"]
            clips = []
            for i, cid in enumerate(ids[: args.poses]):
                clip = _record(archive, out / f"{index:02d}" / str(cid), int(cid), args)
                clip["palm"] = palms[i].tolist()
                clip["qpos"] = targets[i].tolist()
                clips.append(clip)
            objects.append(
                dict(
                    name=archive.parent.name,
                    total=len(ids),
                    joints=rows["joint_names"].tolist(),
                    clips=clips,
                )
            )
    if not any(c["video"] for obj in objects for c in obj["clips"]):
        raise RuntimeError(
            f"No playable pickups. Check validated candidate counts and logs in {out}"
        )
    template = (
        Path(__file__).with_name("_revo1_gallery.html").read_text(encoding="utf-8")
    )
    # Mesh and directory names must stay data, even inside a script element.
    data = json.dumps(objects, allow_nan=False).replace("<", r"\u003c")
    page = out / "index.html"
    page.write_text(template.replace("/* GALLERY_DATA */", data), encoding="utf-8")
    return page


def main() -> None:
    """Validate (if needed), record, then open the gallery in the default browser."""
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--objects", nargs="+", choices=_OBJECTS)
    sources.add_argument(
        "--mesh",
        type=Path,
        default=Path("CoffeeCup/cup.obj"),
        help="Local mesh or registered asset (default: CoffeeCup/cup.obj)",
    )
    parser.add_argument(
        "--record-size",
        type=int,
        nargs=2,
        default=(2560, 1440),
        metavar=("WIDTH", "HEIGHT"),
        help="Recording resolution (default: 2560 1440)",
    )
    sources.add_argument(
        "--grasps", nargs="+", type=Path, help="One validated.npz per object"
    )
    parser.add_argument(
        "--poses", type=int, default=3, help="Maximum verified poses per object"
    )
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument(
        "--physics",
        choices=("newton", "default"),
        default="newton",
        help="Validate and record with Newton/DexUni (default) or Default/PhysX.",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/dexterous_grasps/gallery")
    )
    parser.add_argument(
        "--no-open", action="store_true", help="Record without launching a browser"
    )
    args = parser.parse_args()
    if args.poses < 1:
        parser.error("--poses must be positive")
    if any(n <= 0 or n % 2 for n in args.record_size):
        parser.error("--record-size requires positive even dimensions")
    base = args.out.expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    print(f"Recording in {out}", flush=True)
    if args.grasps:
        archives = [p.expanduser().resolve(strict=True) for p in args.grasps]
    elif args.objects:
        archives = [
            _validate(
                ["--object", name, "--num-envs", "32"],
                out / "sources" / name,
                args,
            )
            for name in dict.fromkeys(args.objects)
        ]
    else:
        # Search thin, off-centre surfaces as well as full-width grasps.
        # This search is shared by all meshes, without rescaling the object.
        mesh = args.mesh.expanduser()
        source = [
            "--mesh",
            str(mesh.resolve() if mesh.exists() else mesh),
            "--surface-samples",
            "4096",
            "--count",
            "768",
            "--min-span",
            "0.005",
            "--allow-off-center",
            "--approach-samples",
            "12",
            "--approach-angle-deg",
            "180",
            "--max-candidates",
            "128",
            "--num-envs",
            "64",
        ]
        archives = [_validate(source, out / "sources" / mesh.stem, args)]
    page = _gallery(archives, out, args)
    print(page.as_uri())
    if not args.no_open:
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()
