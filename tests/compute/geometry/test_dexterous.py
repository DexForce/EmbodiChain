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

"""Exercise independent closure, raw mesh rechecks and contact rejection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from embodichain.compute.geometry.dexterous import (
    DexterousHand,
    GraspFinger,
    GraspRejected,
    GraspTarget,
)

pytest.importorskip("coal")


def _box(x: float = 0.0, y: float = 0.0) -> str:
    return f"""<collision><origin xyz="{x} {y} 0"/>
        <geometry><box size="0.002 0.002 0.002"/></geometry></collision>"""


def _sliders(
    tmp_path: Path,
    *,
    palm: str = "",
    proximal: bool = False,
    crossing: bool = False,
) -> DexterousHand:
    # Both tips move on +X joint axes. The right actuator closes in reverse.
    path = tmp_path / "sliders.urdf"
    left = _box() + (_box(0.008, 0.05) if crossing else "")
    right = _box() + (_box(-0.008, 0.05) if crossing else "")
    guard = (
        f"""<link name="guard">{_box(.012)}</link>
        <joint name="mount" type="fixed"><parent link="l"/><child link="guard"/></joint>"""
        if proximal
        else ""
    )
    path.write_text(f"""<robot name="sliders">
      <link name="palm">{palm}</link><link name="l">{left}</link><link name="r">{right}</link>
      <joint name="a" type="prismatic"><parent link="palm"/><child link="l"/>
      <origin xyz="-0.04 0 0"/><limit lower="0" upper=".1"/></joint>
      <joint name="b" type="prismatic"><parent link="palm"/><child link="r"/>
      <origin xyz="0.03 0 0"/><limit lower="-.1" upper="0"/></joint>
      {guard}</robot>""")
    return DexterousHand(
        path,
        (
            GraspFinger(("a",), ("l", "guard") if proximal else ("l",), "l"),
            GraspFinger(("b",), ("r",), "r"),
        ),
    )


@pytest.fixture
def sheet() -> GraspTarget:
    # At either endpoint of each actuator the tip misses this thin sheet.
    return GraspTarget(trimesh.creation.box(extents=[0.0002, 0.025, 0.025]))


def test_first_contact_on_thin_sheet_and_approach_checks(
    tmp_path: Path, sheet: GraspTarget
) -> None:
    hand = _sliders(tmp_path)
    args = (sheet, np.eye(4), [0, 0], [0.09, -0.09])
    q, hits = hand.solve(*args, support_plane=[0, 0, 1, 0.002], approach=[0, 0.05, 0])
    assert [h.link for h in hits] == ["l", "r"]
    assert all(0 < h.gap <= 1e-6 for h in hits)
    # Tip half-width 1 mm and sheet half-width .1 mm.
    np.testing.assert_allclose(q, [0.0389, -0.0289], atol=1e-6)
    np.testing.assert_allclose(
        [h.inward for h in hits], [[1, 0, 0], [-1, 0, 0]], atol=1e-8
    )
    for h in hits:
        np.testing.assert_allclose(
            h.object_point - h.hand_point, h.inward * h.gap, atol=1e-12
        )
        assert abs(h.object_point[0]) == pytest.approx(0.0001)
    with pytest.raises(GraspRejected, match="support"):
        hand.solve(*args, support_plane=[0, 0, 1, 0.0009])
    with pytest.raises(GraspRejected):
        # A right fingertip crosses the sheet on the way to the pregrasp.
        hand.solve(*args, approach=[0.08, 0, 0])
    with pytest.raises(GraspRejected, match="unreachable"):
        hand.solve(sheet, np.eye(4), [0, 0], [0.01, -0.09])


def test_static_contact_must_be_explicit_and_cannot_penetrate(
    tmp_path: Path, sheet: GraspTarget
) -> None:
    args = (sheet, np.eye(4), [0, 0], [0.09, -0.09])
    hand = _sliders(tmp_path, palm=_box(-0.0011005, 0.008))
    with pytest.raises(GraspRejected, match="palm_precontact"):
        hand.solve(*args)
    _, hits = hand.solve(*args, additional_contacts=("palm",))
    assert [h.link for h in hits] == ["l", "r", "palm"]
    assert hits[-1].gap == pytest.approx(0.5e-6)
    overlapping = _sliders(tmp_path, palm=_box(-0.001, 0.008))
    with pytest.raises(GraspRejected, match="overlap"):
        overlapping.solve(*args, additional_contacts=("palm",))


def test_proximal_contact_and_midpath_self_overlap_block_closure(
    tmp_path: Path, sheet: GraspTarget
) -> None:
    args = (sheet, np.eye(4), [0, 0], [0.09, -0.09])
    with pytest.raises(GraspRejected, match="blocked:guard"):
        _sliders(tmp_path, proximal=True).solve(*args)
    hand = _sliders(tmp_path, crossing=True)
    postures = np.array([[0.0, 0.0], [0.027, -0.027], [0.04, -0.04]])
    np.testing.assert_array_equal(
        hand.self_collision_mask(postures), [False, True, False]
    )
    with pytest.raises(GraspRejected, match="self:"):
        hand.solve(*args)


def test_concave_target_pregrasp_containment(
    tmp_path: Path, sheet: GraspTarget
) -> None:
    # A separated second solid contains the entire left tip; a triangle-only
    # distance from its surface would be strictly positive.
    block = trimesh.creation.box(extents=[0.01, 0.01, 0.01]).apply_translation(
        [-0.04, 0, 0]
    )
    target = GraspTarget(trimesh.util.concatenate((sheet.mesh, block)))
    with pytest.raises(GraspRejected, match="contained_pregrasp"):
        _sliders(tmp_path).solve(target, np.eye(4), [0, 0], [0.09, -0.09])


def test_clearance_applies_to_the_open_hand_and_sweep_only(
    tmp_path: Path, sheet: GraspTarget
) -> None:
    hand = _sliders(tmp_path)
    close = [0.09, -0.09]
    # A positive 0.9 mm gap at the open right tip allows ordinary closure.
    hand.solve(sheet, np.eye(4), [0, -0.028], close)
    with pytest.raises(GraspRejected, match="pregrasp_clearance:r"):
        hand.solve(sheet, np.eye(4), [0, -0.028], close, pregrasp_clearance_m=0.002)

    # Both endpoints are clear, but the right tip passes 0.5 mm from this block.
    block = trimesh.creation.box(extents=[0.01] * 3)
    block.apply_translation([0.0365, -0.025, 0])
    target = GraspTarget(trimesh.util.concatenate((sheet.mesh, block)))
    args = (target, np.eye(4), [0, 0], close)
    hand.solve(*args, approach=[0, 0.05, 0])
    with pytest.raises(GraspRejected, match="approach_clearance:r"):
        hand.solve(*args, approach=[0, 0.05, 0], pregrasp_clearance_m=0.002)
    _, hits = hand.solve(*args, approach=[0, -0.05, 0], pregrasp_clearance_m=0.002)
    assert all(0 < hit.gap <= 1e-6 for hit in hits)


def test_approach_direction_can_start_the_open_hand_inside_the_target(
    tmp_path: Path, sheet: GraspTarget
) -> None:
    # The sheet is graspable at y=0. A second solid encloses both open
    # fingertips at y=-50 mm without intersecting their boundary surfaces.
    block = trimesh.creation.box(extents=[0.1, 0.01, 0.01]).apply_translation(
        [0, -0.05, 0]
    )
    target = GraspTarget(trimesh.util.concatenate((sheet.mesh, block)))
    hand = _sliders(tmp_path)
    args = (target, np.eye(4), [0, 0], [0.09, -0.09])
    _, hits = hand.solve(*args, approach=[0, -0.05, 0])
    assert [hit.link for hit in hits] == ["l", "r"]
    with pytest.raises(GraspRejected):
        hand.solve(*args, approach=[0, 0.05, 0])


def test_hand_mesh_preserves_convex_parts_and_decomposes_only_concavities(
    tmp_path: Path,
) -> None:
    pytest.importorskip("coacd")
    first = trimesh.creation.box(extents=[1, 1, 1])
    second = first.copy().apply_translation([2, 0, 0])
    trimesh.util.concatenate([first, second]).export(tmp_path / "pair.obj")
    coords = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], float) * 0.01
    triangles = np.array([[0, 1, 3], [1, 2, 3], [0, 3, 5], [3, 4, 5]])
    trimesh.creation.extrude_triangulation(coords, triangles, height=0.01).export(
        tmp_path / "elbow.obj"
    )
    path = tmp_path / "shapes.urdf"
    path.write_text("""<robot name="shapes">
      <link name="palm"><collision><origin xyz=".1 0 0" rpy="0 0 1.5707963267948966"/>
      <geometry><mesh filename="pair.obj" scale=".01 .02 .03"/></geometry></collision></link>
      <link name="tip"><collision><geometry><mesh filename="elbow.obj"/></geometry></collision></link>
      <joint name="slide" type="prismatic"><parent link="palm"/><child link="tip"/>
      <limit lower="0" upper=".1"/></joint></robot>""")
    hand = DexterousHand(path, (GraspFinger(("slide",), ("tip",), "tip"),))
    assert len(hand.parts["palm"]) == 2
    assert len(hand.parts["tip"]) == 4
    np.testing.assert_allclose(
        hand.meshes["palm"].bounds, [[0.09, -0.005, -0.015], [0.11, 0.025, 0.015]]
    )
    np.testing.assert_allclose(hand.meshes["tip"].volume, 3e-6)

    # A single convex proxy bridges the empty corner. A solver checking only
    # that proxy would report contact several millimetres before the real tip.
    coarse = DexterousHand(path, hand.fingers, max_hulls=1)
    block = trimesh.creation.box(extents=[0.002] * 3)
    block.apply_translation([0.05, 0.016, 0.005])
    with pytest.raises(GraspRejected, match="surface_gap:tip"):
        coarse.solve(GraspTarget(block), np.eye(4), [0], [0.08])
