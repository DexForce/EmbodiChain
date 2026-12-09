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
