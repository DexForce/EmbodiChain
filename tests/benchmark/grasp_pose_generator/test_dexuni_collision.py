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


@pytest.mark.parametrize("part_count", [1, 33])
def test_dexuni_cooks_the_scaled_visual_mesh_once_per_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, part_count: int
) -> None:
    from dexsim.kit.meshproc import convex_cache
    from embodichain.extensions.benchmarks.grasp_pose_generator._dexuni_collision import (
        prepare_dexuni_collision,
    )

    path = tmp_path / "object.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    body = UsdGeom.Xform.Define(stage, "/Object")
    body.AddTranslateOp().Set((5, 0, 0))
    stage.SetDefaultPrim(body.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    for i in range(35):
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
    assert len(desc.collisions) == 33

    def cook(vertices, triangles, *, algorithm, max_convex_hulls, cache_dir, **_):
        assert (algorithm, max_convex_hulls) == ("visacd", 32)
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
                for i in range(part_count)
            )
        )
        return str(parts)

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cooker = Mock(side_effect=cook)
    monkeypatch.setattr(convex_cache, "convex_decomposition_to_obj", cooker)
    if part_count > 32:
        with pytest.raises((ValueError, RuntimeError), match="32"):
            prepare_dexuni_collision(desc, cfg)
        return
    prepare_dexuni_collision(desc, cfg)
    (collision,) = desc.collisions
    assert collision.approximation.name == "CONVEX_HULL"
    np.testing.assert_allclose(
        collision.vertices, [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    )
    assert len(desc.renders) == 2 and desc.physics.mass == pytest.approx(0.1)
    np.testing.assert_allclose(desc.pose[:3, 3], (5, 0, 0))
    np.testing.assert_allclose(desc.body_scale, (2, 3, 4))
    # A second case uses the same hulls for another hand or placement.
    another, _ = rigid_desc_from_usd(cfg, newton_solver_type="dexuni")
    prepare_dexuni_collision(another, cfg)
    cooker.assert_called_once()
