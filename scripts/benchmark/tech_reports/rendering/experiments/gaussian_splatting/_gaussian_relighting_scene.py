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
"""Shared deterministic Garden mesh motion, independent of either renderer."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from ._gaussian_comparison_modes import relighting_gaussian_pose

__all__ = ["mesh_states", "animation_metadata"]


def mesh_states(rig: Mapping[str, Any], frame_index: int) -> list[dict[str, Any]]:
    """Evaluate the reference Garden props in the Gaussian's world frame.

    Args:
        rig: Shared Gaussian pose, material definitions and animation settings.
        frame_index: Ordered benchmark frame, starting at zero.

    Returns:
        Mesh descriptions with column-vector world poses and animation time.
    """
    animation = rig.get("mesh_animation") or {}
    if not animation.get("enabled", False):
        return []
    seconds = float(animation.get("start_seconds", 0.0)) + frame_index / float(
        animation["fps"]
    )
    author = relighting_gaussian_pose(
        {
            "gaussian_rotation_deg": animation.get(
                "authored_rotation_deg", [-90.0, 0.0, 0.0]
            )
        }
    )
    display_to_world = np.asarray(
        relighting_gaussian_pose(rig), dtype=np.float64
    ) @ np.linalg.inv(np.asarray(author, dtype=np.float64))
    states = []
    for prop in rig.get("mesh_props", []):
        phase = float(prop["phase"])
        orbit = float(animation["orbit_speed"]) * seconds + phase
        dy = float(animation["y_amplitude"]) * math.cos(orbit)
        x, y, z = prop["center"]
        center = [
            x + float(animation["x_amplitude"]) * math.sin(orbit),
            y + dy,
            z
            + float(animation["lawn_slope"]) * dy
            + float(animation["z_amplitude"])
            * math.sin(float(animation["z_orbit_scale"]) * orbit),
        ]
        yaw = (
            float(animation["yaw_speed"]) * seconds
            + float(animation["yaw_phase_scale"]) * phase
        )
        c, s = math.cos(yaw), math.sin(yaw)
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = ((c, -s, 0), (s, c, 0), (0, 0, 1))
        pose[:3, 3] = center
        states.append(
            {
                **prop,
                "pose": (display_to_world @ pose).tolist(),
                "yaw_deg": math.degrees(yaw),
                "animation_time_s": seconds,
            }
        )
    return states


def animation_metadata(
    rig: Mapping[str, Any],
    final_frame: int,
    initial_poses: Sequence[Any],
    final_poses: Sequence[Any],
    *,
    initial_frame: int = 0,
) -> dict[str, Any]:
    """Record native pose readback and verify the requested final mesh motion.

    Args:
        rig: Shared scene description.
        final_frame: Last rendered benchmark frame.
        initial_poses: Native column-vector poses after the first rendered frame.
        final_poses: Native column-vector poses after the last measured frame.
        initial_frame: Last warmup frame used for the initial evidence capture.

    Returns:
        Material, timing and rotation evidence suitable for the saved report.
    """
    initial = mesh_states(rig, initial_frame)
    final = mesh_states(rig, final_frame)
    if not initial:
        return {"enabled": False, "props_per_scene": 0, "motion_verified": False}
    before, after = np.asarray(initial_poses), np.asarray(final_poses)
    expected = np.asarray([state["pose"] for state in final])
    if before.shape != expected.shape or after.shape != expected.shape:
        raise RuntimeError(
            "native mesh pose count or shape differs from the shared animation"
        )
    expected_initial = np.asarray([state["pose"] for state in initial])
    error = max(
        float(np.max(np.abs(after - expected))),
        float(np.max(np.abs(before - expected_initial))),
    )
    rotation_delta = float(np.max(np.abs(after[:, :3, :3] - before[:, :3, :3])))
    if error > 1e-4 or rotation_delta <= 1e-6:
        raise RuntimeError(
            f"mesh animation did not reach the requested rotation: error={error}, delta={rotation_delta}"
        )
    return {
        "enabled": True,
        "props_per_scene": len(initial),
        "fps": (rig.get("mesh_animation") or {}).get("fps"),
        "initial_frame": initial_frame,
        "final_frame": final_frame,
        "initial_time_s": initial[0]["animation_time_s"],
        "final_time_s": final[0]["animation_time_s"],
        "initial_poses": before.tolist(),
        "final_poses": after.tolist(),
        "initial_yaw_deg": [state["yaw_deg"] for state in initial],
        "final_yaw_deg": [state["yaw_deg"] for state in final],
        "maximum_pose_error": error,
        "maximum_rotation_delta": rotation_delta,
        "motion_verified": True,
        "props": [
            {key: state[key] for key in ("name", "shape", "size", "material")}
            for state in initial
        ],
    }
