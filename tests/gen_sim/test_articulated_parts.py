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

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import trimesh

pytest.importorskip("pxr")


def _write_drawer_cabinet(path: Path) -> None:
    """Write a Z-up cabinet whose drawer slides out along +X up to 25 cm."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/cabinet").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)

    def body(name: str, translation: list[float], parts: list) -> None:
        xform = UsdGeom.Xform.Define(stage, f"/cabinet/{name}")
        xform.AddTranslateOp().Set(Gf.Vec3d(*translation))
        UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
        shape = trimesh.util.concatenate(parts)
        mesh = UsdGeom.Mesh.Define(stage, f"/cabinet/{name}/collision")
        mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in shape.vertices])
        mesh.CreateFaceVertexCountsAttr([3] * len(shape.faces))
        mesh.CreateFaceVertexIndicesAttr([int(i) for i in shape.faces.flatten()])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)

    def box(extents: list[float], centre: list[float]):
        return trimesh.creation.box(
            extents, trimesh.transformations.translation_matrix(centre)
        )

    # A solid 40 x 30 cm body above the drawer.
    body("body", [0.0, 0.0, 0.0], [box([0.4, 0.3, 0.2], [0.0, 0.0, 0.25])])
    # The drawer: a 30 x 20 cm, 1 cm floor with 8 cm walls, its front at +X.
    body(
        "drawer",
        [0.0, 0.0, 0.05],
        [
            box([0.3, 0.2, 0.01], [0.0, 0.0, 0.005]),
            box([0.01, 0.2, 0.08], [0.145, 0.0, 0.04]),
            box([0.01, 0.2, 0.08], [-0.145, 0.0, 0.04]),
            box([0.3, 0.01, 0.08], [0.0, 0.095, 0.04]),
            box([0.3, 0.01, 0.08], [0.0, -0.095, 0.04]),
        ],
    )
    joint = UsdPhysics.PrismaticJoint.Define(stage, "/cabinet/slide")
    joint.CreateBody0Rel().SetTargets(["/cabinet/body"])
    joint.CreateBody1Rel().SetTargets(["/cabinet/drawer"])
    joint.CreateAxisAttr("X")
    joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.05))
    joint.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateLowerLimitAttr(0.0)
    joint.CreateUpperLimitAttr(0.25)
    stage.GetRootLayer().Save()


def test_placement_inside_a_drawer_follows_the_drawer_link(tmp_path: Path) -> None:
    from embodichain.gen_sim._articulated_parts import _link_placement

    _write_drawer_cabinet(tmp_path / "cabinet.usda")
    trimesh.creation.box(extents=[0.06, 0.06, 0.06]).export(tmp_path / "cube.glb")
    cube = {"shape": {"fpath": "cube.glb"}, "init_pos": [0.3, 0.3, 0.78]}
    # The cabinet stands yawed 90 degrees, so the drawer opens toward world +Y.
    cabinet = {
        "fpath": "cabinet.usda",
        "init_pos": [0.0, 0.0, 0.75],
        "init_rot": [0.0, 0.0, 90.0],
    }

    pose, check = _link_placement(cube, cabinet, tmp_path, "drawer", [])

    target = np.asarray(pose).reshape(4, 4)
    # In the drawer frame the cube rests on the 1 cm floor as near the front as
    # the landing allows: 15 cm floor half length less its 2 cm margin and the
    # 3 cm half cube.
    assert target[:3, 3] == pytest.approx([0.10, 0.0, 0.01 + 0.03], abs=2e-3)
    # The cube keeps its world orientation: the drawer frame is yawed 90 degrees.
    np.testing.assert_allclose(
        target[:3, :3], [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], atol=1e-9
    )
    # Inside the drawer, in its own axes: the centre stays over the 30 x 20 cm
    # drawer by the 3 cm half cube, and within its 8 cm walls. The target
    # itself passes.
    assert check["position_offset"] == pytest.approx([0.0, 0.0, 0.04], abs=2e-3)
    assert check["position_tolerance"] == pytest.approx([0.12, 0.07, 0.08], abs=1e-3)
    assert all(
        abs(value - offset) < tolerance
        for value, offset, tolerance in zip(
            target[:3, 3], check["position_offset"], check["position_tolerance"]
        )
    )


def test_slide_axis_points_into_the_asset_in_the_link_frame(tmp_path: Path) -> None:
    from embodichain.gen_sim._articulated_parts import _slide_axis

    _write_drawer_cabinet(tmp_path / "cabinet.usda")
    cabinet = {"fpath": "cabinet.usda", "init_pos": [0.0, 0.0, 0.75]}
    # The drawer opens toward +X; pulling moves it against the axis.
    assert _slide_axis(cabinet, tmp_path, "drawer") == pytest.approx([-1.0, 0, 0])
    assert _slide_axis(cabinet, tmp_path, "body") is None


def _write_press_device(path: Path, kind: str, lower: float, upper: float) -> None:
    """Write a 10 cm base with a 2 cm part on top and a press joint.

    The asset root is authored 5 cm along +X, as a bottom-centre
    canonicalisation leaves it; the runtime frame is the base body. The part
    is a button sliding along Z, or a lid hinged about Y at the base's +X edge.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/device")
    root.AddTranslateOp().Set(Gf.Vec3d(0.05, 0.0, 0.0))
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

    def body(name: str, translation: list[float], extents: list[float], centre):
        xform = UsdGeom.Xform.Define(stage, f"/device/{name}")
        xform.AddTranslateOp().Set(Gf.Vec3d(*translation))
        UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
        shape = trimesh.creation.box(
            extents, trimesh.transformations.translation_matrix(centre)
        )
        mesh = UsdGeom.Mesh.Define(stage, f"/device/{name}/collision")
        mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in shape.vertices])
        mesh.CreateFaceVertexCountsAttr([3] * len(shape.faces))
        mesh.CreateFaceVertexIndicesAttr([int(i) for i in shape.faces.flatten()])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)

    body("base", [0.0, 0.0, 0.0], [0.1, 0.1, 0.04], [0.0, 0.0, 0.02])
    body("part", [0.0, 0.0, 0.04], [0.02, 0.02, 0.01], [0.0, 0.0, 0.005])
    if kind == "prismatic":
        joint = UsdPhysics.PrismaticJoint.Define(stage, "/device/press")
        joint.CreateAxisAttr("Z")
        origin = Gf.Vec3f(0.0, 0.0, 0.04)
    else:
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/device/press")
        joint.CreateAxisAttr("Y")
        origin = Gf.Vec3f(0.05, 0.0, 0.04)
    joint.CreateBody0Rel().SetTargets(["/device/base"])
    joint.CreateBody1Rel().SetTargets(["/device/part"])
    joint.CreateLocalPos0Attr(origin)
    joint.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateLocalPos1Attr(origin - Gf.Vec3f(0.0, 0.0, 0.04))
    joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateLowerLimitAttr(lower)
    joint.CreateUpperLimitAttr(upper)
    stage.GetRootLayer().Save()


def test_press_point_and_travel_follow_the_runtime_body_frame(tmp_path: Path) -> None:
    from embodichain.gen_sim._articulated_parts import (
        _articulation_link_mesh,
        _press_travel,
        _top_press_point,
    )

    entry = {"fpath": "button.usda", "init_pos": [0.2, 0.0, 0.75]}
    _write_press_device(tmp_path / "button.usda", "prismatic", -0.004, 0.0)
    mesh, _, _ = _articulation_link_mesh(entry, tmp_path, "part")
    pose = np.eye(4)
    pose[:3, 3] = entry["init_pos"]
    position, axis = _top_press_point(mesh.vertices + pose[:3, 3], pose)
    # The top of the button in the base body frame, not 5 cm off with the root.
    assert position == pytest.approx([0.0, 0.0, 0.05], abs=1e-6)
    assert axis == pytest.approx([0.0, 0.0, -1.0])
    assert _press_travel(entry, tmp_path, "part", position, axis) == pytest.approx(
        0.004
    )
    assert _press_travel(entry, tmp_path, "base", position, axis) is None

    # A lid hinged at x = 5 cm: the top centre, 5 cm before the hinge and 1 cm
    # above it, drops 5 sin(30 deg) + 1 (1 - cos 30 deg) cm when it turns
    # downward, and cannot be pressed when its range only lifts it.
    lid = {"fpath": "lid.usda", "init_pos": [0.2, 0.0, 0.75]}
    _write_press_device(tmp_path / "lid.usda", "revolute", -30.0, 0.0)
    down = 0.05 * math.sin(math.radians(30.0)) + 0.01 * (
        1.0 - math.cos(math.radians(30.0))
    )
    assert _press_travel(lid, tmp_path, "part", position, axis) == pytest.approx(down)
    _write_press_device(tmp_path / "lid.usda", "revolute", 0.0, 30.0)
    assert _press_travel(lid, tmp_path, "part", position, axis) == 0.0
    # A button resting on its lower stop only rises: pressed down it moves no
    # distance, although its stroke is 4 mm.
    _write_press_device(tmp_path / "button.usda", "prismatic", 0.0, 0.004)
    assert _press_travel(entry, tmp_path, "part", position, axis) == 0.0


def test_press_pushes_a_part_toward_its_mount_where_it_gives_way(
    tmp_path: Path,
) -> None:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from embodichain.gen_sim._articulated_parts import _press_from_side, _press_travel

    # A top button is pressed down at its centre, as before.
    _write_press_device(tmp_path / "button.usda", "prismatic", -0.004, 0.0)
    button = {"fpath": "button.usda", "init_pos": [0.2, 0.0, 0.75]}
    position, axis = _press_from_side(button, tmp_path, "part")
    assert position == pytest.approx([0.0, 0.0, 0.05], abs=1e-6)
    assert axis == pytest.approx([0.0, 0.0, -1.0])

    # A 6 cm rocker on the front (-Y) face of an upright panel, hinged across
    # its middle about X, tilts 8 degrees either way.
    stage = Usd.Stage.CreateNew(str(tmp_path / "switch.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/switch")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    for name, translation, extents, centre in (
        ("panel", [0, 0, 0], [0.1, 0.02, 0.1], [0, 0.01, 0.05]),
        ("rocker", [0, 0, 0.05], [0.04, 0.02, 0.06], [0, -0.01, 0]),
    ):
        xform = UsdGeom.Xform.Define(stage, f"/switch/{name}")
        xform.AddTranslateOp().Set(Gf.Vec3d(*translation))
        UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
        shape = trimesh.creation.box(
            extents, trimesh.transformations.translation_matrix(centre)
        )
        mesh = UsdGeom.Mesh.Define(stage, f"/switch/{name}/collision")
        mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in shape.vertices])
        mesh.CreateFaceVertexCountsAttr([3] * len(shape.faces))
        mesh.CreateFaceVertexIndicesAttr([int(i) for i in shape.faces.flatten()])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/switch/hinge")
    hinge.CreateAxisAttr("X")
    hinge.CreateBody0Rel().SetTargets(["/switch/panel"])
    hinge.CreateBody1Rel().SetTargets(["/switch/rocker"])
    hinge.CreateLocalPos0Attr(Gf.Vec3f(0.0, -0.01, 0.05))
    hinge.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    hinge.CreateLocalPos1Attr(Gf.Vec3f(0.0, -0.01, 0.0))
    hinge.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    hinge.CreateLowerLimitAttr(-8.0)
    hinge.CreateUpperLimitAttr(8.0)
    stage.GetRootLayer().Save()
    switch = {"fpath": "switch.usda", "init_pos": [0.0, 0.0, 0.75]}

    position, axis = _press_from_side(switch, tmp_path, "rocker")

    # Pressing the top centre would sit 1 cm from the hinge line. The rocker
    # is pushed into the panel on its front face, on one half of it, where the
    # face moves 2.25 cm x sin(8 deg) at its centre.
    assert axis == pytest.approx([0.0, 1.0, 0.0])
    assert position[1] == pytest.approx(-0.02)
    assert abs(position[2] - 0.05) == pytest.approx(0.0225, abs=2e-3)
    travel = _press_travel(switch, tmp_path, "rocker", position, axis)
    assert travel == pytest.approx(0.0225 * math.sin(math.radians(8.0)), rel=0.1)


def test_top_press_point_is_expressed_in_the_entity_frame() -> None:
    from embodichain.gen_sim._articulated_parts import _top_press_point

    # A 4 cm cube whose entity frame sits at its base, yawed 90 degrees.
    points = np.array(
        [[x, y, z] for x in (0.48, 0.52) for y in (0.18, 0.22) for z in (0.74, 0.78)]
    )
    pose = np.eye(4)
    pose[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    pose[:3, 3] = [0.5, 0.2, 0.74]

    position, axis = _top_press_point(points, pose)

    assert position == pytest.approx([0.0, 0.0, 0.04], abs=1e-9)
    assert axis == pytest.approx([0.0, 0.0, -1.0], abs=1e-9)


def test_operated_joint_takes_the_only_joint_of_its_mechanism() -> None:
    from embodichain.gen_sim._articulated_parts import _operated_joint

    joints = [
        {"name": "key_0", "type": "prismatic", "parent": "base", "child": "key"},
        {"name": "lid_hinge", "type": "revolute", "parent": "base", "child": "lid"},
    ]

    assert _operated_joint(joints, "hinge", "lid", "the lid", None)["child"] == "lid"
    # A press operates either kind: a lone lever is taken as is, while a key
    # beside a hinged lid needs the task model to tell them apart.
    assert _operated_joint(joints[1:], "press", "lid", "a lever", None)["child"] == (
        "lid"
    )
    with pytest.raises(ValueError, match="GenSimServices"):
        _operated_joint(joints, "press", "key", "a key", None)
    assert _operated_joint([], "slide", "drawer", "a drawer", None) is None
    with pytest.raises(ValueError, match="GenSimServices"):
        _operated_joint(joints + [joints[1] | {"name": "b"}], "hinge", "lid", "", None)


def test_operated_joint_asks_again_when_a_reply_names_no_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from embodichain.gen_sim import _articulated_parts
    from embodichain.gen_sim.services import compat

    joints = [
        {"name": "door_hinge", "type": "revolute", "parent": "base", "child": "door"},
        {"name": "lid_hinge", "type": "revolute", "parent": "base", "child": "lid"},
    ]
    replies = iter([{}, {"link": "lid"}])
    monkeypatch.setattr(compat, "structured_call", lambda **_: next(replies))
    services = object()
    assert (
        _articulated_parts._operated_joint(joints, "hinge", "lid", "the lid", services)[
            "name"
        ]
        == "lid_hinge"
    )
    monkeypatch.setattr(compat, "structured_call", lambda **_: {"link": "handle"})
    with pytest.raises(ValueError, match="no candidate link"):
        _articulated_parts._operated_joint(joints, "hinge", "lid", "the lid", services)


def test_a_press_aimed_at_a_hinged_part_is_matched_among_both_joint_kinds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A press aimed at a lid hinged beside a key presses the lid, not the key."""
    from embodichain.gen_sim import _articulated_parts
    from embodichain.gen_sim.services import compat

    joints = [
        {"name": "key_0", "type": "prismatic", "parent": "base", "child": "key"},
        {"name": "lid_hinge", "type": "revolute", "parent": "base", "child": "lid"},
    ]
    offered: list[list[str]] = []

    def reply(**call: object) -> dict[str, str]:
        offered.append(
            [joint["name"] for joint in json.loads(call["prompt"])["joints"]]
        )
        return {"link": "lid"}

    monkeypatch.setattr(compat, "structured_call", reply)
    joint = _articulated_parts._operated_joint(
        joints, "press", "lid", "the lid", object()
    )
    assert joint["name"] == "lid_hinge"
    assert offered == [["key_0", "lid_hinge"]]


def test_press_along_a_stated_direction_ignores_pushes_across_it(
    tmp_path: Path,
) -> None:
    from embodichain.gen_sim._articulated_parts import _press_from_side

    down = np.array([0.0, 0.0, -1.0])
    # A button that sinks 4 mm is pressed down when down is stated, and gives
    # way to no push across it.
    _write_press_device(tmp_path / "button.usda", "prismatic", -0.004, 0.0)
    button = {"fpath": "button.usda", "init_pos": [0.2, 0.0, 0.75]}
    assert _press_from_side(button, tmp_path, "part", down)[1] == pytest.approx(
        [0.0, 0.0, -1.0]
    )
    assert _press_from_side(button, tmp_path, "part", np.array([1.0, 0, 0])) is None
    # A lid resting on its stop that only lifts gives way to no downward push.
    _write_press_device(tmp_path / "lid.usda", "revolute", 0.0, 30.0)
    lid = {"fpath": "lid.usda", "init_pos": [0.2, 0.0, 0.75]}
    assert _press_from_side(lid, tmp_path, "part", down) is None


def _write_two_key_pad(path: Path, right_travel: float = 0.004) -> None:
    """Write a 10 cm base with two 2 cm keys that sink along Z.

    The left key sinks 4 mm and the right key ``right_travel``.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/pad")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    for name, translation, extents, centre in (
        ("base", [0.0, 0.0, 0.0], [0.1, 0.1, 0.04], [0.0, 0.0, 0.02]),
        ("left_key", [-0.025, 0.0, 0.04], [0.02, 0.02, 0.01], [0.0, 0.0, 0.005]),
        ("right_key", [0.025, 0.0, 0.04], [0.02, 0.02, 0.01], [0.0, 0.0, 0.005]),
    ):
        xform = UsdGeom.Xform.Define(stage, f"/pad/{name}")
        xform.AddTranslateOp().Set(Gf.Vec3d(*translation))
        UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
        shape = trimesh.creation.box(
            extents, trimesh.transformations.translation_matrix(centre)
        )
        mesh = UsdGeom.Mesh.Define(stage, f"/pad/{name}/collision")
        mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in shape.vertices])
        mesh.CreateFaceVertexCountsAttr([3] * len(shape.faces))
        mesh.CreateFaceVertexIndicesAttr([int(i) for i in shape.faces.flatten()])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
        if name == "base":
            continue
        joint = UsdPhysics.PrismaticJoint.Define(stage, f"/pad/{name}_joint")
        joint.CreateAxisAttr("Z")
        joint.CreateBody0Rel().SetTargets(["/pad/base"])
        joint.CreateBody1Rel().SetTargets([f"/pad/{name}"])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*translation))
        joint.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateLowerLimitAttr(-0.004 if name == "left_key" else -right_travel)
        joint.CreateUpperLimitAttr(0.0)
    stage.GetRootLayer().Save()
