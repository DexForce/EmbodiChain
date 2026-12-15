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

"""Check sphere enclosure, cup placement and arm reset from live records."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
import yaml

from button_native_goal import _home


def _sphere_enclosed(mesh, center, origin, radius, mouth_z):
    # The generated vase widens below its mouth. Identify the actual first
    # wall at the center's height, and verify clearance to the whole shell.
    if center[2] + radius >= mouth_z or center[2] < radius - 0.002:
        return False
    direction = center[:2] - origin
    length = float(np.linalg.norm(direction))
    if length <= 1.0e-8:
        direction = np.asarray([1.0, 0.0])
    else:
        direction /= length
    cut = trimesh.intersections.mesh_plane(mesh, [0.0, 0.0, 1.0], [0.0, 0.0, center[2]])
    if not len(cut):
        return False
    a = cut[:, 0, :2] - origin
    span = cut[:, 1, :2] - cut[:, 0, :2]
    denominator = direction[0] * span[:, 1] - direction[1] * span[:, 0]
    nonparallel = abs(denominator) > 1.0e-10
    t = np.divide(
        a[:, 0] * span[:, 1] - a[:, 1] * span[:, 0],
        denominator,
        where=nonparallel,
        out=np.zeros_like(denominator),
    )
    u = np.divide(
        a[:, 0] * direction[1] - a[:, 1] * direction[0],
        denominator,
        where=nonparallel,
        out=np.zeros_like(denominator),
    )
    hits = nonparallel & (t > 1.0e-7) & (u >= -1.0e-7) & (u <= 1.0 + 1.0e-7)
    if not hits.any() or length >= t[hits].min():
        return False
    _, gap, _ = trimesh.proximity.closest_point_naive(mesh, center[None])
    return bool(gap[0] >= radius - 0.001)


def task_goal(rows: list[dict], spec: dict) -> dict:
    shapes = np.asarray(
        [[row["objects"][uid][0] for uid in spec["roles"]] for row in rows]
    )
    cup, vase = shapes[:, 0], shapes[:, 1]
    balls = shapes[:, 2:, :3, 3]
    local = np.einsum("tji,tbj->tbi", vase[:, :3, :3], balls - vase[:, None, :3, 3])
    origin = np.asarray(spec["receiver_mouth"])
    radius = float(spec["ball_radius"])
    deployment = Path(__file__).resolve().parents[1] / "deployment"
    scene = yaml.safe_load((deployment / "task.yaml").read_text())
    receiver = next(
        o
        for o in scene["background"] + scene["rigid_object"]
        if o["uid"] == spec["roles"][1]
    )
    vase_mesh = trimesh.load(
        deployment / receiver["shape"]["fpath"], force="mesh", process=False
    )
    lower, upper = vase_mesh.bounds
    separation = np.linalg.norm(
        cup[:, :2, 3] - np.asarray(spec["cup_return_xy"]), axis=1
    )
    upright = cup[:, 2, 2] >= np.cos(np.deg2rad(13))
    home, terminal_home = _home(rows)
    inside_bounds = ((local > lower) & (local < upper)).all(-1)
    ready = upright & (separation <= 0.025) & home & inside_bounds.all(1)

    def contained_at(index: int) -> list[bool]:
        return [
            bool(in_bounds)
            and _sphere_enclosed(vase_mesh, c, origin[:2], radius, origin[2])
            for in_bounds, c in zip(inside_bounds[index], local[index], strict=True)
        ]

    terminal = contained_at(len(rows) - 1)
    first = next(
        (
            int(i)
            for i in np.flatnonzero(ready)
            if 0 < i <= spec["control_step_limit"] and all(contained_at(i))
        ),
        None,
    )
    qualifies = bool(first is not None and ready[-1] and all(terminal))
    return {
        "physical_reference_pass": qualifies,
        "original_benchmark_achieved_before_cap": (
            qualifies and first <= spec["source_benchmark_step_limit"]
        ),
        "control_step_limit": spec["control_step_limit"],
        "source_benchmark_step_limit": spec["source_benchmark_step_limit"],
        "source_first_success_step": first,
        "terminal_contained_ball_count": sum(terminal),
        "terminal_ball_radial_distances_m": np.linalg.norm(
            local[-1, :, :2] - origin[:2], axis=1
        ).tolist(),
        "terminal_ball_centers_in_generated_vase_m": local[-1].tolist(),
        "terminal_cup_return_error_m": float(separation[-1]),
        "terminal_cup_upright_cosine": float(cup[-1, 2, 2]),
        "terminal_arm_reset": terminal_home,
    }
