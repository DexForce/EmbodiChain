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

"""Compare the measured physical observables against independent upstream runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def verify(results: Path, reference: Path) -> dict:
    """Return observable differences in SI units (fractions are dimensionless)."""
    rows = {}

    def compare(label, ec, upstream, tolerance):
        rows[label] = dict(
            embodichain=float(ec),
            reference=float(upstream),
            absolute_difference=float(abs(ec - upstream)),
            tolerance=tolerance,
            passed=bool(np.isfinite(ec) and abs(ec - upstream) <= tolerance),
        )

    pairs = (
        ("01_drop_box", "01_drop_box", "box.pos", "box.pos"),
        ("02_gripper_lift", "02_gripper_lift", "cube", "cube.pos"),
        ("cloth_on_ball", "04_cloth_on_ball", "cloth.points", "cloth.points"),
        ("cloth_and_rigid", "10_cloth_and_rigid", "sheet.points", "sheet.points"),
        ("soft_fluid_cup", "soft_fluid_cup", "water.points", "water.points"),
        ("tilt_pour", "06_tilt_pour", "water.points", "water.points"),
    )
    for name, src, key, rkey in pairs:
        with (
            np.load(results / name / "traj.npz") as host,
            np.load(next((reference / src).glob("*.npz"))) as baseline,
        ):
            a = host[key][..., :3].reshape(len(host["t"]), -1, 3)
            b = baseline[rkey][..., :3].reshape(len(baseline["t"]), -1, 3)
            if a.shape[1:] != b.shape[1:] or not np.isfinite(a).all():
                raise ValueError(f"{name}: particle or body state mismatch")
            times = host["t"] - host["t"][0]
            ref_t = baseline["t"] - baseline["t"][0]
            indices = np.abs(times[:, None] - ref_t).argmin(axis=0)
            common = np.isclose(times[indices], ref_t, atol=1e-6)
            if not common[0] or not common[-1]:
                raise ValueError(f"{name}: start/end time mismatch")
            if name == "01_drop_box":
                compare("rest_height_m", a[-1, 0, 2], b[-1, 0, 2], 0.005)
            elif name == "02_gripper_lift":
                compare(
                    "lift_m", a[-1, 0, 2] - a[0, 0, 2], b[-1, 0, 2] - b[0, 0, 2], 0.005
                )
                compare(
                    "hold_min_height_m",
                    a[-200:, 0, 2].min(),
                    b[-200:, 0, 2].min(),
                    0.005,
                )
            elif name == "cloth_on_ball":
                compare("cloth_top_m", a[-1, :, 2].max(), b[-1, :, 2].max(), 0.005)
                compare(
                    "cloth_below_equator",
                    np.mean(a[-1, :, 2] < 0.4),
                    np.mean(b[-1, :, 2] < 0.4),
                    0.03,
                )

                def gap(x):
                    return (np.linalg.norm(x[-1] - [0, 0, 0.4], axis=1) - 0.2).min()

                compare("cloth_min_ball_gap_m", gap(a), gap(b), 0.003)
            elif name == "cloth_and_rigid":
                compare(
                    "coupled_ball_height_m",
                    host["ball.pos"][-1].ravel()[2],
                    baseline["ball.pos"][-1].ravel()[2],
                    0.005,
                )
                compare(
                    "sheet_lowest_vertex_m", a[-1, :, 2].min(), b[-1, :, 2].min(), 0.01
                )
            else:

                def fraction(points):
                    if name == "tilt_pour":
                        return np.mean(
                            (np.hypot(points[:, 0] - 0.009, points[:, 1]) < 0.035)
                            & (points[:, 2] < 0.064)
                        )
                    return np.mean(
                        (np.hypot(points[:, 0], points[:, 1]) < 0.0388)
                        & (points[:, 2] > 0.0015)
                    )

                compare(name + "_in_cup", fraction(a[-1]), fraction(b[-1]), 0.02)
                if name == "soft_fluid_cup":
                    compare(
                        "water_level_m",
                        np.percentile(a[-1, :, 2], 95),
                        np.percentile(b[-1, :, 2], 95),
                        0.002,
                    )
            distances = np.linalg.norm(a[indices[common]] - b[common], axis=-1)
            rows[name + "_trajectory"] = dict(
                common_frames=int(common.sum()),
                mean_point_distance_m=float(distances.mean()),
                max_point_distance_m=float(distances.max()),
            )
            if key.endswith(".points"):
                metrics = json.loads((results / name / "metrics.json").read_text())
                rows[name + "_health"] = {"passed": metrics["health_ok"]}
    with np.load(results / "03_many_worlds" / "traj.npz") as batch:
        poses = batch["poses"]
        starts = 0.002 * (np.arange(poses.shape[1]) % 21 - 10)
        compare(
            "batch_initial_x_max_error_m",
            abs(poses[0, :, 0] - starts).max(),
            0.0,
            0.0001,
        )
        compare(
            "batch_max_rest_height_error_m",
            abs(poses[-1, :, 2] - 0.025).max(),
            0.0,
            0.005,
        )
    with (
        np.load(results / "bare_table" / "traj.npz") as bare,
        np.load(results / "cloth_and_rigid" / "traj.npz") as mixed,
    ):
        rows["bare_table_control"] = {
            "max_z_difference_m": float(
                abs(
                    np.interp(mixed["t"], bare["t"], bare["ball.pos"][:, 2])
                    - mixed["ball.pos"][:, 2]
                ).max()
            ),
            "bare_final_z_m": float(bare["ball.pos"][-1, 2]),
        }
    buoy = json.loads((results / "floating_box" / "metrics.json").read_text())
    compare(
        "floating_box_draft_m",
        buoy["mean_draft_m"],
        buoy["expected_draft_m"],
        0.15 * buoy["expected_draft_m"],
    )
    rows["floating_box_health"] = {"passed": buoy["health_ok"]}
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    rows = verify(args.results, args.reference)
    print(json.dumps(rows, indent=2, allow_nan=False))
    raise SystemExit(int(any(row.get("passed") is False for row in rows.values())))
