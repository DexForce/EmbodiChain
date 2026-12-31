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

"""Primitive descriptions for joint-space grippers without grasp calibration."""

from __future__ import annotations

from copy import deepcopy


def _native_gripper_defaults(
    variant: str | None,
    *,
    catalog_id: str,
    model_id: str,
    asset_path: str,
    root_link: str,
    joint_limits: dict[str, list[float]],
    open_positions: dict[str, float],
    close_positions: dict[str, float],
    effort: float,
    velocity: float,
    stiffness: float = 100.0,
    damping: float = 10.0,
    armature: float | None = None,
    extract_subtree: bool = False,
    mesh_paths: dict[str, str] | None = None,
    reference_link: str | None = None,
) -> dict[str, object]:
    if variant not in (None, "default"):
        raise ValueError(f"{catalog_id} has no variant {variant!r}.")
    identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    values = {
        "uid": catalog_id,
        "catalog_id": catalog_id,
        "model_id": model_id,
        "fpath": asset_path,
        "root_link": root_link,
        "control_parts": {"eef": list(joint_limits)},
        "qpos_limits": joint_limits,
        "joint_commands": {"open": open_positions, "grasp": close_positions},
        "joint_drive_props": {
            "drive_type": "force",
            "stiffness": stiffness,
            "damping": damping,
            "max_effort": effort,
            "max_velocity": velocity,
            **({"armature": armature} if armature is not None else {}),
        },
        "default_root_from_tcp": identity,
        "collision_links": [],
        "root_from_contact_frame": None,
        "min_opening_width": None,
        "max_opening_width": None,
        "grasp_generators": [],
    }
    if extract_subtree:
        values.update(
            extract_subtree=True,
            mesh_paths=mesh_paths or {},
            reference_link=reference_link,
            root_from_reference=identity,
        )
    return deepcopy(values)
