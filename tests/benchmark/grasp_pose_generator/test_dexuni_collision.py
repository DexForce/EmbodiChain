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
        parts.write_text(
            "v 0 0 0\nv 2 0 0\nv 0 3 0\nv 0 0 4\n"
            + "".join(
                f"o hull{i}\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
                for i in range(32 if max_convex_hulls == 32 else part_count)
            )
        )
        return str(parts)

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cooker = Mock(side_effect=cook)
    monkeypatch.setattr(convex_cache, "convex_decomposition_to_obj", cooker)
    if part_count > 16:
        with pytest.raises((ValueError, RuntimeError), match="16"):
            _dexuni_collision.prepare_dexuni_collision(desc, cfg)
        return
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
        np.testing.assert_allclose(
            collision.vertices, [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        )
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
