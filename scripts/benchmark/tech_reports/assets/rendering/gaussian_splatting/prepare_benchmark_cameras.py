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
"""Prepare reproducible near/mid/far camera files for HLOD evaluation."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from ....rendering.experiments.gaussian_splatting._gaussian_compare_common import (
    load_camera_viewports,
)

__all__ = ["build_parser", "prepare"]
OFFSETS_METRES = {"near": 0.8, "mid": 0.0, "far": -0.8}


def prepare(source: Path, output_dir: Path, *, overwrite: bool = False) -> list[Path]:
    """Translate cameras and their targets along local -Z, retaining calibration."""
    source = source.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    original_bytes = source.read_bytes()
    original = json.loads(original_bytes)
    viewports = load_camera_viewports(source, len(original["cameras"]))
    paths = [output_dir / f"cameras_{name}.json" for name in OFFSETS_METRES]
    if source in paths:
        raise ValueError("output would replace the source camera file")
    if not overwrite:
        existing = next((path for path in paths if path.exists()), None)
        if existing is not None:
            raise FileExistsError(f"preserving existing camera file: {existing}")

    documents = []
    for name, offset in OFFSETS_METRES.items():
        document = copy.deepcopy(original)
        document["benchmark_camera_recipe"] = {
            "schema": "dexsim.benchmark_camera_offsets/v1",
            "source_camera_file": str(source),
            "source_camera_sha256": hashlib.sha256(original_bytes).hexdigest(),
            "variant": name,
            "offset_metres": offset,
            "direction": "camera local -Z in raw asset coordinates",
            "look_at_translation": "same displacement as camera position",
        }
        document["note"] = (
            original.get("note", "").rstrip()
            + f" Benchmark {name}: {offset:+g} m along each camera's local -Z."
        ).strip()
        for entry, viewport in zip(document["cameras"], viewports):
            displacement = -viewport["pose"][:3, 2].astype(np.float64) * offset
            position = np.asarray(entry["position"], dtype=np.float64) + displacement
            entry["position"] = position.tolist()
            if "look_at" in entry:
                entry["look_at"] = (
                    np.asarray(entry["look_at"], dtype=np.float64) + displacement
                ).tolist()
            pose = viewport["pose"].astype(np.float64)
            pose[:3, 3] = position
            # The exported view matrix uses Blender camera axes, unlike the
            # OpenCV matrix returned by viewport_camera_matrices().
            entry["view_matrix"] = np.linalg.inv(pose).tolist()
            if "height_above_floor_m" in entry and "floor_z_m" in entry:
                entry["height_above_floor_m"] = float(position[2] - entry["floor_z_m"])
            evidence = {
                key: entry.pop(key)
                for key in ("image", "render_mean_std", "check_quat_matrix_max_err")
                if key in entry
            }
            if evidence:
                entry["source_view_evidence"] = evidence
        documents.append(document)

    output_dir.mkdir(parents=True, exist_ok=True)
    for path, document in zip(paths, documents):
        # Exclusive creation also protects against a concurrent new output.
        with path.open("w" if overwrite else "x", encoding="utf-8") as stream:
            stream.write(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    return paths


def build_parser() -> argparse.ArgumentParser:
    """Build the CPU-only camera preparation command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        paths = prepare(args.source, args.output_dir, overwrite=args.overwrite)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Camera preparation failed: {error}")
        return 1
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
