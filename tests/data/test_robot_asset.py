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

"""XML assembly and fixed mimic derivatives retain source geometry."""

from __future__ import annotations

import hashlib
from xml.etree import ElementTree as ET

import pytest

from embodichain.data.robot_asset import (
    FixedAttachment,
    freeze_robot_asset,
    load_robot_asset,
)

ARM = """<robot name="arm"><link name="base"/><link name="tip"/>
<joint name="hinge" type="revolute"><parent link="base"/><child link="tip"/>
<axis xyz="0 0 1"/><limit lower="-2" upper="2"/></joint></robot>"""
HAND = """<robot name="hand"><link name="hand"/><link name="finger"/>
<link name="follower"><visual><geometry><mesh filename="missing.obj"/></geometry></visual></link>
<joint name="grip" type="revolute"><parent link="hand"/><child link="finger"/>
<axis xyz="0 0 1"/><limit lower="-1" upper="1"/></joint>
<joint name="coupled" type="revolute"><parent link="hand"/><child link="follower"/>
<origin xyz="0 1 0"/><axis xyz="0 0 1"/><limit lower="-1" upper="1"/>
<mimic joint="grip" multiplier="-2" offset="0.1"/></joint></robot>"""


def test_attachment_and_frozen_mimic_retain_tree_geometry_and_provenance(tmp_path):
    arm, hand = tmp_path / "arm.urdf", tmp_path / "hand.urdf"
    arm.write_text(ARM)
    hand.write_text(HAND)
    source = load_robot_asset(
        arm,
        attachments=(
            FixedAttachment(str(hand), "tip", "mount", position_m=(0.0, 0.0, 0.2)),
        ),
    )
    assert "mimic" in source.urdf_xml
    asset = freeze_robot_asset(source, {"grip": 0.2})
    xml = ET.fromstring(asset.urdf_xml)
    assert asset.link_names == ("base", "tip", "hand", "finger", "follower")
    assert asset.movable_joint_names == ("hinge",)
    assert dict(asset.fixed_joint_positions) == pytest.approx(
        {"grip": 0.2, "coupled": -0.3}
    )
    follower = xml.find("./joint[@name='coupled']")
    assert follower.get("type") == "fixed" and follower.find("mimic") is None
    assert tuple(
        map(float, follower.find("origin").get("rpy").split())
    ) == pytest.approx((0.0, 0.0, -0.3))
    assert tuple(map(float, follower.find("origin").get("xyz").split())) == (
        0.0,
        1.0,
        0.0,
    )
    assert xml.find(".//mesh").get("filename") == str(tmp_path / "missing.obj")
    assert asset.resource_references == (
        (str(hand), "missing.obj", str(tmp_path / "missing.obj")),
    )
    assert (str(hand), "coupled", "coupled") in asset.source_joint_names
    assert (
        dict(asset.source_sha256)[str(arm)]
        == hashlib.sha256(arm.read_bytes()).hexdigest()
    )
    assert arm.read_text() == ARM and hand.read_text() == HAND


def test_frozen_mimic_requires_fixed_dependency_and_consistent_value(tmp_path):
    path = tmp_path / "hand.urdf"
    path.write_text(HAND)
    asset = load_robot_asset(path)
    with pytest.raises(ValueError, match="explicitly fixed"):
        freeze_robot_asset(asset, {"coupled": 0.0})
    with pytest.raises(ValueError, match="disagrees"):
        freeze_robot_asset(asset, {"grip": 0.2, "coupled": 0.3})
    with pytest.raises(ValueError, match="exceeds limits"):
        freeze_robot_asset(asset, {"grip": 0.8})


def test_prismatic_freeze_uses_rotated_axis(tmp_path):
    path = tmp_path / "slide.urdf"
    path.write_text("""<robot name="slide"><link name="root"/><link name="tip"/>
<joint name="slide" type="prismatic"><parent link="root"/><child link="tip"/>
<origin xyz="1 0 0" rpy="0 0 1.5707963267948966"/><axis xyz="1 0 0"/>
<limit lower="0" upper="1"/></joint></robot>""")
    asset = load_robot_asset(path, fixed_joint_positions={"slide": 0.4})
    origin = ET.fromstring(asset.urdf_xml).find("joint/origin")
    assert tuple(map(float, origin.get("xyz").split())) == pytest.approx(
        (1.0, 0.4, 0.0)
    )
    assert not asset.movable_joint_names


def test_material_formatting_differences_and_double_freeze_contracts(tmp_path):
    """Formatting-only material differences succeed while double-freeze validates angles."""
    import torch
    from embodichain.compute.kinematics import (
        BatchedPoseFK,
        FrameSelection,
        KinematicModel,
    )

    arm, hand, conflict_hand = (
        tmp_path / "arm_mat.urdf",
        tmp_path / "hand_mat.urdf",
        tmp_path / "hand_conflict.urdf",
    )
    arm.write_text("""<robot name="arm">
  <material name="matte">
    <color rgba="0.1 0.2 0.3 1.0"/>
  </material>
  <link name="base"/><link name="tip"/>
  <joint name="tilt" type="revolute"><parent link="base"/><child link="tip"/>
  <origin xyz="0.1 -0.2 0.3" rpy="0.3 -0.4 0.5"/>
  <axis xyz="1 2 2"/><limit lower="-2" upper="2"/></joint>
</robot>
""")
    hand.write_text(
        '<robot name="hand"><material name="matte"><color rgba="0.10 0.20 0.30 1"/></material>'
        '<link name="hand"/><link name="finger"/>'
        '<joint name="grip" type="revolute"><parent link="hand"/><child link="finger"/>'
        '<axis xyz="0 0 1"/><limit lower="-1" upper="1"/></joint></robot>'
    )
    conflict_hand.write_text(
        '<robot name="hand"><material name="matte"><color rgba="0.9 0.2 0.3 1"/></material>'
        '<link name="hand"/></robot>'
    )

    assembled = load_robot_asset(
        arm, attachments=(FixedAttachment(str(hand), "tip", "mount"),)
    )
    with pytest.raises(ValueError, match="material names must not conflict"):
        load_robot_asset(
            arm, attachments=(FixedAttachment(str(conflict_hand), "tip", "mount"),)
        )

    frozen_once = freeze_robot_asset(assembled, {"grip": 0.25})
    assert dict(frozen_once.fixed_joint_positions) == pytest.approx({"grip": 0.25})
    with pytest.raises(ValueError, match="already frozen"):
        freeze_robot_asset(frozen_once, {"grip": 0.0})
    frozen_twice = freeze_robot_asset(frozen_once, {"grip": 0.25})
    assert frozen_twice.urdf_xml == frozen_once.urdf_xml
    assert dict(frozen_twice.fixed_joint_positions) == pytest.approx({"grip": 0.25})

    angle = 0.65
    live_model = KinematicModel.from_urdf(assembled.urdf_xml, ("tilt", "grip"))
    live_fk = BatchedPoseFK(live_model, FrameSelection(("tip",)), device="cpu")
    expected_pose = live_fk(torch.tensor([[angle, 0.25]], dtype=torch.float32))

    fully_frozen = freeze_robot_asset(frozen_once, {"tilt": angle})
    frozen_model = KinematicModel.from_urdf(fully_frozen.urdf_xml, ())
    frozen_fk = BatchedPoseFK(frozen_model, FrameSelection(("tip",)), device="cpu")
    actual_pose = frozen_fk(torch.zeros((1, 0), dtype=torch.float32))
    torch.testing.assert_close(actual_pose, expected_pose, atol=1e-5, rtol=0)
