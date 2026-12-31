# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Tabletop grasp calibration for the Aloha Mini right jaw."""

from __future__ import annotations

__all__ = ["get_gripper_defaults"]


def get_gripper_defaults(variant: str | None = None) -> dict[str, object]:
    """Return the independent right-hand calibration without loading the arm."""
    if variant is not None:
        raise ValueError("AlohaMini exposes only the right gripper.")

    # The pads extend to Z = 104 mm. Move the tabletop TCP 25 mm from
    # the pad midpoint toward the tips, with its contact frame coincident.
    root_from_tcp = [
        [1.0, 0.0, 0.0, 0.0025],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.097],
        [0.0, 0.0, 0.0, 1.0],
    ]
    pads = ["right_Fixed_Jaw", "right_Moving_Jaw"]
    return {
        "catalog_id": "AlohaMini",
        "model_id": "aloha_mini_right",
        "fpath": "AlohaMini/alohamini2pro.urdf",
        "source_sha256": "61d0b86d6bf242809bebc2ec9aeed9d120899176325cce5585c48b835b5b124d",
        "extract_subtree": True,
        "root_link": "right_Fixed_Jaw",
        "reference_link": "right_tcp",
        "root_from_reference": [
            [0.0, 1.0, 0.0, -0.004],
            [0.0, 0.0, 1.0, 0.00126],
            [1.0, 0.0, 0.0, 0.09999],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "default_root_from_tcp": root_from_tcp,
        "root_from_contact_frame": [row.copy() for row in root_from_tcp],
        "collision_links": [*pads, "right_camera"],
        "pad_links": pads,
        "min_opening_width": 0.020,
        "max_opening_width": 0.032,
        "control_parts": {"eef": ["right_gripper"]},
        "qpos_limits": {"right_gripper": [-1.8030294104, 0.32]},
        "joint_commands": {
            "open": {"right_gripper": -0.65},
            "grasp": {"right_gripper": 0.03},
        },
        "joint_drive_props": {
            "drive_type": "force",
            "stiffness": 17.8,
            "damping": 0.60,
            "friction": 0.052,
            "armature": 0.028,
            "max_effort": 1.57,
            "max_velocity": 4.2,
        },
        "grasp_generators": ["antipodal_parallel_jaw"],
    }
