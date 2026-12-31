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

"""Grasp calibration for the integrated SO101 follower jaw."""

from __future__ import annotations

from math import cos, sin

from . import _URDF_PATH

__all__ = ["get_gripper_defaults"]


def get_gripper_defaults(variant: str | None = None) -> dict[str, object]:
    """Return the pinned hand geometry, frames and native joint commands.

    Args:
        variant: Native variant selector. Use ``None`` for the SO101 jaw.

    Returns:
        An independent, serializable description of the integrated jaw.

    Raises:
        ValueError: An explicit gripper variant was supplied.
    """
    if variant is not None:
        raise ValueError("SO101Follower has no gripper variants.")

    # Use the authored gripper_frame_joint rather than moving the solver TCP.
    c, s = cos(3.14159), sin(3.14159)
    root_from_tcp = [
        [c, 0.0, s, -0.0079],
        [0.0, 1.0, 0.0, -0.000218121],
        [-s, 0.0, c, -0.0981274],
        [0.0, 0.0, 0.0, 1.0],
    ]
    # At the distal contact region a 25 mm block sits toward the moving jaw.
    # Express its center in the TCP frame, then map it to the native hand root.
    contact_in_tcp = (-0.024, 0.0, 0.006)
    root_from_contact_frame = [
        [*row[:3], row[3] + sum(a * b for a, b in zip(row[:3], contact_in_tcp))]
        for row in root_from_tcp
    ]
    links = ["gripper_link", "moving_jaw_so101_v1_link"]
    return {
        "catalog_id": "SO101Follower",
        "model_id": "so101_follower_jaw",
        "fpath": _URDF_PATH,
        "source_sha256": "347a81c578c0d3bf5605e0796d79cdfcf76cc5cbc4324149a19e5309e27a0125",
        "extract_subtree": True,
        "root_link": "gripper_link",
        "reference_link": "gripper_frame_link",
        "root_from_reference": [row.copy() for row in root_from_tcp],
        "default_root_from_tcp": root_from_tcp,
        "root_from_contact_frame": root_from_contact_frame,
        "collision_links": links,
        "pad_links": links.copy(),
        # With a single mesh contact per jaw, the block can pivot even
        # while both pads carry a normal force. Keep this Newton-only.
        "link_attrs": {
            "jaw_contacts": {
                "link_names_expr": links.copy(),
                "attrs": {
                    "collision_props": {
                        "backend": "newton",
                        "priority": 1,
                        "condim": 6,
                    },
                    "material_props": {
                        "backend": "newton",
                        "solref": [0.005, 1.0],
                        "solimp": [0.995, 0.9999, 0.001, 0.5, 2.0],
                        "torsional_friction": 0.02,
                        "rolling_friction": 0.005,
                    },
                },
            },
        },
        "min_opening_width": 0.020,
        "max_opening_width": 0.032,
        "control_parts": {"eef": ["gripper"]},
        "qpos_limits": {"gripper": [-0.174533, 1.74533]},
        "joint_commands": {"open": {"gripper": 0.65}, "grasp": {"gripper": 0.0}},
        "joint_drive_props": {
            "drive_type": "force",
            "stiffness": 17.8,
            "damping": 0.60,
            "friction": 0.052,
            "armature": 0.028,
            "max_effort": 3.35,
            "max_velocity": 10.0,
        },
        "grasp_generators": ["antipodal_parallel_jaw"],
    }
