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

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from embodichain.lab.sim.cfg import RigidObjectCfg
from embodichain.lab.sim.spawn.usd import rigid_desc_from_usd


def test_hand_mass_overrides_preserve_com_and_scale_full_source_inertia() -> None:
    from dexsim.spawn import (
        ArticulationDesc,
        CollisionDesc,
        LinkDesc,
        RigidBodyPhysicsDesc,
    )
    from embodichain.extensions.benchmarks.grasp_pose_generator._dexuni_collision import (
        prepare_dexuni_hand_collision,
    )

    # Include products of inertia and a nonzero COM to catch diagonal-only replacements.
    inertia = np.array([[3.0, 0.2, 0.1], [0.2, 4.0, -0.3], [0.1, -0.3, 5.0]]) * 1e-6
    com = np.array([0.01, 0.02, 0.03])
    source = RigidBodyPhysicsDesc.dynamic(mass=0.01, inertia=inertia, com_position=com)
    shape = CollisionDesc.cube((0.01, 0.02, 0.03))
    disabled = CollisionDesc.cube((0.01, 0.02, 0.03))
    disabled.enable_collision = False
    hand = ArticulationDesc(
        name="hand",
        links=[
            LinkDesc(
                name=name,
                parent_name=None,
                pose=np.eye(4),
                rigid_body=source,
                collisions=shapes,
            )
            for name, shapes in (
                ("stage", []),
                ("palm", [shape]),
                ("jaw", [shape]),
                ("inactive", [disabled]),
            )
        ],
    )
    derived = RigidBodyPhysicsDesc.dynamic(density=600.0)
    hand.links.append(
        LinkDesc(
            name="other_jaw",
            parent_name="palm",
            pose=np.eye(4),
            rigid_body=derived,
            collisions=[shape],
        )
    )

    prepare_dexuni_hand_collision(
        hand,
        pad_links=["jaw", "other_jaw"],
        finger_mass_kg=0.04,
        recompute_finger_inertia=False,
        collision_link_mass_scale=1000,
        link_masses_kg={"jaw": 0.06},
    )
    for name, factor in (("palm", 1000), ("jaw", 6), ("inactive", 1), ("stage", 1)):
        body = hand.get_link_desc(name).rigid_body
        assert body.mass == pytest.approx(0.01 * factor)
        np.testing.assert_allclose(body.inertia, inertia * factor, rtol=1e-7, atol=0)
        np.testing.assert_array_equal(body.com_position, com)
    body = hand.get_link_desc("other_jaw").rigid_body
    assert body.mass == 0.04 and body.inertia is None and body.density is None
    with pytest.raises(KeyError, match="unknown_jaw"):
        prepare_dexuni_hand_collision(hand, link_masses_kg={"unknown_jaw": 0.01})
    with pytest.raises(ValueError, match="inactive"):
        prepare_dexuni_hand_collision(hand, ["inactive"], finger_mass_kg=0.02)


def test_dexuni_rejects_a_preserved_kinematic_target(tmp_path: Path) -> None:
    from embodichain.extensions.benchmarks.grasp_pose_generator._dexuni_collision import (
        dexuni_collision_mesh,
    )

    path = tmp_path / "kinematic.usda"
    stage = Usd.Stage.CreateNew(str(path))
    body = UsdGeom.Cube.Define(stage, "/Target").GetPrim()
    stage.SetDefaultPrim(body)
    UsdPhysics.RigidBodyAPI.Apply(body).CreateKinematicEnabledAttr(True)
    UsdPhysics.CollisionAPI.Apply(body)
    stage.GetRootLayer().Save()
    cfg = RigidObjectCfg.from_dict(
        {
            "uid": "target",
            "source": {"file_path": str(path)},
            "asset_physics_mode": "preserve",
        }
    )
    desc, _ = rigid_desc_from_usd(cfg, newton_solver_type="dexuni")
    with pytest.raises(ValueError, match="dynamic rigid body"):
        dexuni_collision_mesh(desc, cfg)


@pytest.mark.parametrize("part_count", [16, 17])
def test_dexuni_cooks_the_scaled_visual_mesh_once_per_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, part_count: int
) -> None:
    from dexsim.kit.meshproc import convex_cache
    from embodichain.extensions.benchmarks.grasp_pose_generator import _dexuni_collision

    path = tmp_path / "object.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    body = UsdGeom.Xform.Define(stage, "/Object")
    body.AddTranslateOp().Set((5, 0, 0))
    stage.SetDefaultPrim(body.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    for i in range(19):
        mesh = UsdGeom.Mesh.Define(stage, f"/Object/Part{i}")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
        mesh.CreateFaceVertexCountsAttr([3] * 4)
        mesh.CreateFaceVertexIndicesAttr([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])
        if i < 2:
            mesh.AddTranslateOp().Set((1 + 2 * i, 0, 0))
            mesh.AddScaleOp().Set((1, 2, 1))
        else:
            mesh.AddTranslateOp().Set((30 + i, 0, 0))
            mesh.CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(
                "convexHull"
            )
    stage.GetRootLayer().Save()
    cfg = RigidObjectCfg.from_dict(
        {
            "uid": "target",
            "source": {"file_path": str(path)},
            "asset_physics_mode": "overlay",
            "body_scale": [2, 3, 4],
            "attrs": {"mass_props": {"mass": 0.1}},
        }
    )
    desc, _ = rigid_desc_from_usd(cfg, newton_solver_type="dexuni")
    assert len(desc.collisions) == 17

    def cook(vertices, triangles, *, algorithm, max_convex_hulls, cache_dir, **_):
        assert algorithm == "visacd"
        # World placement and hidden USD hulls must not enter the pooled mesh.
        expected = [(x, 0, 0) for x in (2, 4, 6, 8)] + [
            (x, y, z) for x in (2, 6) for y, z in ((6, 0), (0, 4))
        ]
        assert set(map(tuple, vertices)) == set(expected)
        assert np.asarray(triangles).shape == (8, 3)
        parts = Path(cache_dir) / "parts.obj"
        content = "v 0 0 0\nv 2 0 0\nv 0 3 0\nv 0 0 4\n" + "".join(
            f"o hull{i}\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
            for i in range(max_convex_hulls)
        )
        if max_convex_hulls == 16 and part_count > 16:
            # A detached tip at x=8 must survive the cap and body scale.
            content += "v 8 0 0\no tip\nf 1 3 5\nf 1 5 4\nf 1 4 3\nf 5 3 4\n"
        parts.write_text(content)
        return str(parts)

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cooker = Mock(side_effect=cook)
    monkeypatch.setattr(convex_cache, "convex_decomposition_to_obj", cooker)
    # Seed the previous 32-hull cache for this same scaled mesh.
    with monkeypatch.context() as legacy:
        legacy.setattr(_dexuni_collision, "MAX_HULLS", 32)
        old_desc, _ = rigid_desc_from_usd(cfg, newton_solver_type="dexuni")
        _dexuni_collision.prepare_dexuni_collision(old_desc, cfg)
        assert len(old_desc.collisions) == 32
    _dexuni_collision.prepare_dexuni_collision(desc, cfg)
    names = [f"visacd_{index}" for index in range(16)]
    assert [hull.segment_name for hull in desc.collisions] == names
    for collision in desc.collisions:
        assert collision.approximation.name == "CONVEX_HULL"
    vertices = np.concatenate([c.vertices for c in desc.collisions])
    expected = {(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)}
    if part_count > 16:
        expected.add((4, 0, 0))
    assert set(map(tuple, vertices)) == expected
    assert len(desc.renders) == 2 and desc.physics.mass == pytest.approx(0.1)
    np.testing.assert_allclose(desc.pose[:3, 3], (5, 0, 0))
    np.testing.assert_allclose(desc.body_scale, (2, 3, 4))
    # A second case uses the same hulls for another hand or placement.
    another, _ = rigid_desc_from_usd(cfg, newton_solver_type="dexuni")
    _dexuni_collision.prepare_dexuni_collision(another, cfg)
    assert [hull.segment_name for hull in another.collisions] == names
    assert [call.kwargs["max_convex_hulls"] for call in cooker.call_args_list] == [
        32,
        16,
    ]


@pytest.mark.parametrize(
    ("gripper", "self_collision", "torsional"),
    [
        ("FrankaPandaHand", False, True),
        ("DHPGI14080", False, True),
        ("PikaGripper", False, True),
        ("TianjiMarvinGripper", False, True),
        ("TianjiMarvinGripper", True, True),
        ("RobotiqArg2F85", False, False),
        ("RobotiqArg2F140", False, False),
        ("CobotMagicV100Gripper", False, False),
    ],
)
def test_dexuni_hand_override_applies_only_to_active_pads(
    monkeypatch: pytest.MonkeyPatch,
    gripper: str,
    self_collision: bool,
    torsional: bool,
) -> None:
    from dexsim.spawn import (
        ArticulationDesc,
        CollisionDesc,
        LinkDesc,
        NewtonCollisionDesc,
        RigidBodyPhysicsDesc,
    )
    from embodichain.extensions.benchmarks.grasp_pose_generator import cli
    from embodichain.lab.sim.affordance.grasp import grasp_validation

    pad = CollisionDesc.cube((0.01, 0.03, 0.04))
    pad.newton = NewtonCollisionDesc(
        mu=0.73, gap=0.003, solref=(0.02, 1.0), condim=3, mu_torsional=0.002
    )
    palm = CollisionDesc.cube((0.03, 0.04, 0.04))
    palm.newton = NewtonCollisionDesc(mu=0.56, solref=(0.03, 0.9))
    disabled = CollisionDesc.cube((0.02, 0.02, 0.02))
    disabled.newton = NewtonCollisionDesc(collision_group=0, solref=(0.07, 0.8))
    untouched = [
        (shape, shape.newton.condim, shape.newton.mu_torsional)
        for shape in (palm, disabled)
    ]
    pad_body = RigidBodyPhysicsDesc.dynamic(
        mass=0.01,
        inertia=np.diag([1e-5, 2e-5, 2e-5]),
        com_position=np.array([0.01, 0, 0]),
    )
    hand = ArticulationDesc(
        name="hand",
        links=[
            LinkDesc(name="base", parent_name=None, pose=np.eye(4), collisions=[palm]),
            LinkDesc(
                name="jaw",
                parent_name="base",
                pose=np.eye(4),
                collisions=[pad, disabled],
                rigid_body=pad_body,
            ),
        ],
        enable_self_collision=self_collision,
    )
    validator = Mock()
    monkeypatch.setattr(grasp_validation, "GraspValidator", validator)
    cli._make_validator(
        dict(physics="newton", gripper=gripper), num_envs=1, pair_capacity=None
    )
    options = validator.call_args.kwargs
    suite, _, _ = cli._load_suite(Path(cli.__file__).with_name("suite.yaml"))
    configured = suite["grippers"][gripper].get("dexuni", {})
    assert options["physics_config"]["num_substeps"] == configured.get(
        "solver_substeps", 32
    )
    options["prepare_hand_collision"](hand, ["jaw"])

    assert hand.enable_self_collision is True
    assert (
        pad.newton.collision_group
        == palm.newton.collision_group
        == (1 if self_collision else -1)
    )
    assert tuple(pad.newton.solref) == tuple(configured.get("pad_solref", (0.02, 1.0)))
    assert (pad.newton.mu, pad.newton.gap) == (0.73, 0.003)
    assert (pad.newton.condim, pad.newton.mu_torsional) == (
        (4, 0.01) if torsional else (3, 0.002)
    )
    for other, condim, torsion in untouched:
        assert (other.newton.condim, other.newton.mu_torsional) == (condim, torsion)
    assert tuple(palm.newton.solref) == (0.03, 0.9) and palm.newton.mu == 0.56
    assert disabled.newton.collision_group == 0
    assert tuple(disabled.newton.solref) == (0.07, 0.8)
    # With only mass authored, Newton derives both COM and tensor from the pad.
    body = hand.get_link_desc("jaw").rigid_body
    assert body.mass == pytest.approx(0.1)
    assert body.density is None and body.inertia is None and body.com_position is None
    assert hand.get_link_desc("base").rigid_body is None
