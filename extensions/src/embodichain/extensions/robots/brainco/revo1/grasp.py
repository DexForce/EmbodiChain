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

"""Side-grasp calibration for the standalone BrainCo Revo1 right hand."""

from __future__ import annotations

from embodichain.toolkits.graspkit.dex_grasp.config import (
    DexterousFingerCfg,
    DexterousHandCfg,
    DexterousPreshapeCfg,
)

from ._specs import get_side_spec

__all__ = ["revo1_right_hand_cfg"]


def revo1_right_hand_cfg() -> DexterousHandCfg:
    """Build a right-hand power preshape for upright, narrow objects.

    Returns:
        A fresh hand configuration. The TCP coincides with the fixed palm.
        Thumb opposition varies per proposal and stays fixed during closure.
        Finger region limits are calibrated against the supplied collision OBJs.
    """
    spec = get_side_spec("right")
    joints = spec.joint_names
    fingers = []
    # With 10% preload, add about 0.12, 0.105 and 0.03 rad at the
    # thumb, index and middle finger. The other fingers stay at contact.
    for name, joint, minimum, preload in zip(
        ("thumb", "index", "middle", "ring", "pinky"),
        (joints[0], *joints[2:]),
        (0.074, 0.0385, 0.0385, 0.0312, 0.02765),
        (1.2 / 0.73, 1.05 / 1.005, 0.30 / 1.005, 0.0, 0.0),
        strict=True,
    ):
        distal = f"right_{name}_dist"
        fingers.append(
            DexterousFingerCfg(
                joints=(joint,),
                links=(f"right_{name}_prox", distal),
                tip=distal,
                min_projection_m=minimum,
                preload_scale=preload,
                pad_normal=(-1.0, 0.0, 0.0) if name == "thumb" else (0.0, 0.0, 1.0),
            )
        )
    template = DexterousPreshapeCfg(
        pregrasp_qpos=dict(
            zip(joints, (0.04, 1.0875, 0.025, 0.025, 0.025, 0.025), strict=True)
        ),
        closing_direction=dict(
            zip(joints, (0.73, 0.0, 1.005, 1.005, 1.005, 1.005), strict=True)
        ),
        jitter={joints[1]: 0.0275},
    )
    # Four authored housing hull pairs overlap at the thumb pivot. Never
    # suppress their contacts with the target, the ground or another finger.
    ignored = tuple(
        (spec.base_link_name, i, "right_thumb_dist", j)
        for i in (9, 27)
        for j in (7, 20)
    )
    return DexterousHandCfg(
        palm_link=spec.base_link_name,
        joint_names=joints,
        fingers=tuple(fingers),
        preshapes=(template,),
        palm_from_contact_frame=(
            (0.0, -1.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.131),
            (0.0, 0.0, 1.0, 0.0585),
            (0.0, 0.0, 0.0, 1.0),
        ),
        min_span_m=0.03,
        max_span_m=0.055,
        offset_jitter_m=(0.0, 0.003, 0.0025),
        rotation_min_rad=(0.18, 0.14, -0.25),
        rotation_max_rad=(0.27, 0.25, -0.16),
        ignored_pairs=ignored,
        contact_groups=(
            fingers[0].links,
            tuple(link for f in fingers[1:] for link in f.links),
        ),
    )
