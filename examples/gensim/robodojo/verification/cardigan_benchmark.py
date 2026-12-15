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

"""Pure benchmark measurements for the downloaded cardigan."""

from __future__ import annotations

import numpy as np


def evaluate(samples: list[dict], names: list[str]) -> dict:
    """Verify actual lift, fold order, four landing points, and parked arms."""
    assert samples
    cloth = np.asarray([sample["landmarks"] for sample in samples])
    points = {name: cloth[:, index] for index, name in enumerate(names)}
    lifted = {}
    for name in ("left_sleeve", "right_sleeve", "left_hem", "right_hem"):
        delta = points[name][:, 2] - points[name][0, 2]
        hits = np.flatnonzero(delta > 0.036)
        lifted[name] = {
            "step": int(hits[0]) if len(hits) else None,
            "max_lift_m": float(delta.max()),
        }
    order = [
        lifted[name]["step"]
        for name in ("left_sleeve", "right_sleeve", "left_hem", "right_hem")
    ]
    ordered = all((step is not None for step in order))
    ordered = bool(
        ordered
        and 0 < order[0] < order[1] < min(order[2:])
        and (abs(order[2] - order[3]) <= 24)
    )
    bounds = np.asarray([row["cloth_xy_extent"] for row in samples])
    _span = np.linalg.norm(bounds[-1]) / np.linalg.norm(bounds[0])
    distinct = bool(_span < 0.72)
    distances = {}
    for tracked, anchor in (
        ("left_sleeve", "right_chest"),
        ("right_sleeve", "left_chest"),
        ("left_hem", "left_shoulder"),
        ("right_hem", "right_shoulder"),
    ):
        distances[tracked] = float(
            np.linalg.norm(points[tracked][-1, :2] - points[anchor][-1, :2])
        )
    parks = {}
    for side in ("left_arm", "right_arm"):
        first, last = (
            np.asarray(row["flanges"][side]) for row in (samples[0], samples[-1])
        )
        rotation = np.rad2deg(
            np.arccos(np.clip(((first[:3, :3] * last[:3, :3]).sum() - 1) / 2, -1, 1))
        )
        parks[side] = {
            "error_xyz_m": np.abs(last[:3, 3] - first[:3, 3]).tolist(),
            "rotation_error_deg": float(rotation),
        }
    home = all(
        (
            max(arm["error_xyz_m"]) < 0.008 and arm["rotation_error_deg"] < 5
            for arm in parks.values()
        )
    )
    still_on_table = (
        max((p[-1, 2] for p in points.values())) < 0.815
        and min((p[-1, 2] for p in points.values())) > 0.757
    )
    passed = bool(
        ordered
        and distinct
        and home
        and still_on_table
        and (max(distances["left_sleeve"], distances["right_sleeve"]) < 0.151)
        and (max(distances["left_hem"], distances["right_hem"]) < 0.109)
    )
    hem_axis = points["right_hem"][-1, :2] - points["left_hem"][-1, :2]
    shoulder_axis = points["right_shoulder"][-1, :2] - points["left_shoulder"][-1, :2]
    cosine = abs(float(np.dot(hem_axis, shoulder_axis))) / max(
        1e-12, float(np.linalg.norm(hem_axis) * np.linalg.norm(shoulder_axis))
    )
    hem_alignment = float(np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0))))
    passed = passed and hem_alignment < 45.0
    return {
        "physical_reference_pass": passed,
        "terminal_hem_shoulder_alignment_deg": hem_alignment,
        "original_benchmark_achieved_before_cap": passed and len(samples) <= 501,
        "source_benchmark_step_limit": 500,
        "terminal_arm_reset": parks,
        "ordered_physical_lifts": lifted,
        "terminal_landmark_distances_m": distances,
        "both_hem_corners_lifted_together": ordered,
        "terminal_extent_ratio": float(_span),
        "terminal_cloth_on_table": bool(still_on_table),
    }


def assess(samples: list[dict], names: list[str], episode) -> dict:
    """Apply the original sleeve, mesh, wrist and release acceptance conditions."""
    goals = evaluate(samples, names)
    right = np.asarray([sample["flanges"]["right_arm"] for sample in samples])[
        :, :3, :3
    ]
    from_home = np.degrees(
        np.arccos(np.clip(((right * right[0]).sum((1, 2)) - 1) / 2, -1, 1))
    )
    increments = np.degrees(
        np.arccos(np.clip(((right[1:] * right[:-1]).sum((1, 2)) - 1) / 2, -1, 1))
    )
    goals["right_wrist_motion"] = {
        "max_from_home_deg": float(from_home.max()),
        "max_frame_delta_deg": float(increments.max(initial=0.0)),
        "passes": bool(from_home.max() < 100.0 and increments.max(initial=0.0) < 12.0),
    }
    mesh_stats = np.asarray([sample["mesh_stats"] for sample in samples])
    goals["cloth_mesh_quality"] = {
        "terminal_fraction_of_nodes_more_than_5mm_below_table": float(
            mesh_stats[-1, 2]
        ),
        "peak_fraction_of_edges_over_30_percent_stretch": float(mesh_stats[:, 1].max()),
        "peak_max_depth_below_table_m": float(mesh_stats[:, 3].max()),
        "passes": bool(
            mesh_stats[-1, 2] < 0.01
            and mesh_stats[:, 1].max() < 0.03
            and mesh_stats[:, 3].max() < 0.0005
        ),
    }
    speed = float(np.mean([sample["particle_speed_p95"] for sample in samples[-25:]]))
    goals["terminal_cloth_motion"] = {
        "last_25_step_mean_p95_node_speed_m_s": speed,
        "passes": len(samples) >= 25 and speed < 0.005,
    }

    def cuffs(sample):
        points = {
            name: np.asarray(value)[:2]
            for name, value in zip(names, sample["landmarks"], strict=True)
        }
        axis = points["right_shoulder"] - points["left_shoulder"]
        axis /= np.linalg.norm(axis)
        center = (points["left_chest"] + points["right_chest"]) / 2
        return {
            side: {
                "crossing_m": float((points[f"{side}_sleeve"] - center) @ axis) * sign,
                "distance_to_other_chest_m": float(
                    np.linalg.norm(points[f"{side}_sleeve"] - points[f"{other}_chest"])
                ),
            }
            for side, other, sign in (("left", "right", 1), ("right", "left", -1))
        }

    def positioned(metrics):
        return (
            metrics["crossing_m"] >= 0.012
            and metrics["distance_to_other_chest_m"] <= 0.070
        )

    after_clearance = {}
    cuff_checkpoints = {}
    release_step = None
    for segment in episode.segments:
        calls = segment.metadata.get("runtime", {}).get("calls", [])
        if not calls or not segment.success:
            continue
        args = calls[0].get("call", {}).get("arguments", {}).get("arguments", {})
        name = args.get("target")
        # Clearance may be declared as a Cartesian target or as a named
        # arm-only endpoint. Measure both at the end of the actual motion.
        endpoints = calls[0].get("resolved_core_policy", {}).get("endpoints", [])
        endpoint_ids = {endpoint.get("target_id", "") for endpoint in endpoints}
        for side in ("left", "right"):
            clearance_motion = f"{side}_clears_the_folded_sleeve"
            configured_targets = any(
                endpoint.startswith(f"{clearance_motion}_joint_target_")
                for endpoint in endpoint_ids
            )
            if (
                name == clearance_motion
                or configured_targets
                or f"{side}_lifts_off_the_released_cuff" in endpoint_ids
            ):
                after_clearance[side] = cuffs(samples[segment.end_step])[side]
        if name == "both_release_the_folded_hem" or any(
            endpoint.startswith("both_release_the_folded_hem")
            for endpoint in endpoint_ids
        ):
            release_step = segment.end_step
        sample = samples[segment.end_step]
        cuff_checkpoints[segment.name] = {
            "step": segment.end_step,
            "cuffs": cuffs(sample),
            "landmarks_m": dict(zip(names, sample["landmarks"], strict=True)),
        }

    terminal = cuffs(samples[-1])
    sleeves = len(after_clearance) == 2 and all(
        positioned(terminal[side]) and positioned(after_clearance[side])
        for side in terminal
    )
    goals["sleeve_placement"] = {
        "terminal": terminal,
        "after_clearance": after_clearance,
        "passes": sleeves,
    }
    goals["cuff_checkpoints"] = cuff_checkpoints
    goals["terminal_folded_width_m"] = samples[-1]["cloth_xy_extent"][0]
    goals["folded_width_passes"] = goals["terminal_folded_width_m"] <= 0.358
    goals["terminal_cloth_thickness_p95_p05_m"] = samples[-1]["thickness_m"]
    rebounded = {}
    if release_step is not None:
        for side in ("left", "right"):
            index = names.index(f"{side}_hem")
            heights = [
                sample["landmarks"][index][2] for sample in samples[release_step:]
            ]
            rebounded[side] = float(max(heights) - heights[0])
    goals["hem_clearance"] = {
        "peak_rebound_m": rebounded,
        "passes": len(rebounded) == 2 and max(rebounded.values()) <= 0.015,
    }
    goals["physical_reference_pass"] &= bool(
        goals["right_wrist_motion"]["passes"]
        and goals["cloth_mesh_quality"]["passes"]
        and goals["terminal_cloth_motion"]["passes"]
        and sleeves
        and goals["folded_width_passes"]
        and goals["hem_clearance"]["passes"]
    )
    goals["original_benchmark_achieved_before_cap"] &= goals["physical_reference_pass"]
    return goals
