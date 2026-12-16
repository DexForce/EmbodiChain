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
"""Composite USD relationship admission and CUDA runtime behavior."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from dexsim import spawn

from embodichain.lab.sim.cfg import NewtonPhysicsCfg, UsdImportCfg, UsdSourceCfg
from embodichain.lab.sim.spawn._usd_scene import _inspect_usd_scene

pytestmark = pytest.mark.skipif(
    not hasattr(spawn, "DeformableCollisionFilterDesc"),
    reason="Requires DexSim composite USD relationships.",
)

_PANEL_VERTICES = [[0, 0], [0.06, 0], [0, 0.06]]
_PANEL_MATERIAL = {
    "panel_vertices": _PANEL_VERTICES * 2,
    "panel_triangles": [[0, 1, 2], [3, 4, 5]],
    "stretch": [500, 500, 200],
    "bending": [0.01, 0.01, 0.01],
}


def _stage(path: Path) -> Usd.Stage:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Assembly").GetPrim()
    stage.SetDefaultPrim(root)
    return stage


def _box(stage, name, position, size, *, kinematic=False):
    path = f"/Assembly/{name}"
    body = UsdGeom.Xform.Define(stage, path)
    body.AddTranslateOp().Set(Gf.Vec3d(*position))
    rigid = UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    rigid.CreateKinematicEnabledAttr(kinematic)
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(0.25)
    mesh = UsdGeom.Cube.Define(stage, f"{path}/Collider")
    mesh.CreateSizeAttr(1.0)
    mesh.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    return mesh.GetPath()


def _cloth(stage, name, origins):
    path = f"/Assembly/{name}"
    body = UsdGeom.Xform.Define(stage, path).GetPrim()
    body.AddAppliedSchema("OmniPhysicsDeformableBodyAPI")
    body.AddAppliedSchema("OmniPhysicsBodyAPI")
    body.CreateAttribute("omniphysics:mass", Sdf.ValueTypeNames.Float).Set(0.03)
    mesh = UsdGeom.Mesh.Define(stage, f"{path}/Simulation")
    mesh.CreatePointsAttr(
        [Gf.Vec3f(x + u, y + v, z) for x, y, z in origins for u, v in _PANEL_VERTICES]
    )
    mesh.CreateFaceVertexCountsAttr([3] * len(origins))
    mesh.CreateFaceVertexIndicesAttr(list(range(3 * len(origins))))
    mesh.GetPrim().AddAppliedSchema("OmniPhysicsSurfaceDeformableSimAPI")
    mesh.GetPrim().CreateAttribute(
        "omniphysics:restBendAnglesDefault", Sdf.ValueTypeNames.Token
    ).Set("restShape")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    material = UsdShade.Material.Define(stage, f"{path}/Material")
    material.GetPrim().AddAppliedSchema("OmniPhysicsDeformableMaterialAPI")
    material.GetPrim().CreateAttribute(
        "omniphysics:surfaceThickness", Sdf.ValueTypeNames.Float
    ).Set(0.004)
    UsdShade.MaterialBindingAPI.Apply(body).Bind(material, materialPurpose="physics")
    return mesh.GetPath()


def _connect(stage, name, schema, source, target, **attributes):
    prim = stage.DefinePrim(f"/Assembly/{name}", schema)
    prefix = "omniphysics" if schema.startswith("OmniPhysics") else "physics"
    for key, endpoint in (("src0", source), ("src1", target)):
        prim.CreateRelationship(f"{prefix}:{key}").SetTargets([endpoint])
    for field, (value_type, value) in attributes.items():
        prim.CreateAttribute(f"{prefix}:{field}", value_type).Set(value)
    return prim


def _write_composed(path: Path) -> UsdImportCfg:
    stage = _stage(path)
    plate = _box(stage, "Plate", (0, 0, 0), (1.4, 0.4, 0.1), kinematic=True)
    _box(stage, "Rail", (0.95, 0, 0.3), (0.04, 0.04, 0.04), kinematic=True)
    filtered = _cloth(stage, "Filtered", [(-0.33, -0.03, 0.18)])
    _cloth(stage, "Reference", [(0.25, -0.03, 0.18)])
    mounted = _cloth(stage, "Mounted", [(0.85, 0, 0.3), (1.0, 0, 0.3)])
    _connect(stage, "Filter", "OmniPhysicsElementCollisionFilter", filtered, plate)
    _connect(
        stage,
        "Mount",
        "OmniPhysicsVtxXformAttachment",
        mounted,
        "/Assembly/Rail",
        vtxIndicesSrc0=(Sdf.ValueTypeNames.IntArray, [1, 0]),
        stiffness=(Sdf.ValueTypeNames.Float, 1500.0),
        damping=(Sdf.ValueTypeNames.Float, 4.0),
    )
    _connect(
        stage,
        "Seam",
        "OmniPhysicsVtxVtxAttachment",
        mounted,
        mounted,
        vtxIndicesSrc0=(Sdf.ValueTypeNames.IntArray, [1]),
        vtxIndicesSrc1=(Sdf.ValueTypeNames.IntArray, [3]),
        stiffness=(Sdf.ValueTypeNames.Float, 600.0),
    )
    stage.GetRootLayer().Save()
    return UsdImportCfg(
        name="composite",
        source=UsdSourceCfg(file_path=str(path)),
        namespace="cell",
        asset_cfgs={
            "/Assembly/Plate": {"uid": "platform"},
            "/Assembly/Rail": {"uid": "holder"},
            "/Assembly/Filtered": {"uid": "falling"},
            "/Assembly/Mounted": {"uid": "fabric"},
        },
    )


@pytest.mark.no_sim
def test_composite_preflight_and_declaration_preserve_relationships(tmp_path):
    from embodichain.lab.sim.spawn.usd_import import _compile_usd_import

    path = tmp_path / "composed.usda"
    recipe = _write_composed(path)
    inventory = _inspect_usd_scene(recipe, physics_backend="newton")
    plan = _compile_usd_import(
        None, recipe, physics_backend="newton", device_type="cuda"
    )
    assert inventory["resource_uids"] == plan.resource_uids
    assert inventory["resource_types"] == plan.resource_types
    assert plan.resource_types["cell::Filter"] == "deformable_collision_filter"
    assert plan.resource_source_paths["cell::Filter"] == "cell::Filter"
    assert plan.resource_uids["/Assembly/Filtered"] == "falling"
    (collision_filter,) = plan.source.deformable_collision_filters
    assert (collision_filter.deformable, collision_filter.target) == (
        "falling",
        "platform",
    )
    assert collision_filter.collider_index == 0
    mount, seam = plan.source.attachments
    assert (mount.source, mount.target) == ("fabric", "holder")
    np.testing.assert_array_equal(mount.particles, [1, 0])
    assert (seam.source, seam.target, seam.rest_length) == ("fabric", "fabric", 0)
    wrong_solver = NewtonPhysicsCfg(
        solver_cfg={
            "solver_type": "dexuni",
            "collision_options": {
                "enable_rigid_soft_full_surface_contact": True,
            },
        }
    )
    with pytest.raises(NotImplementedError, match="point contacts"):
        _inspect_usd_scene(recipe, physics_backend="newton", physics_cfg=wrong_solver)
    with pytest.raises(ValueError, match="Filter.*already in use"):
        _inspect_usd_scene(
            recipe, physics_backend="newton", reserved_uids=("cell::Filter",)
        )
    stage = Usd.Stage.Open(str(path))
    stage.GetPrimAtPath("/Assembly/Filter").GetRelationship(
        "omniphysics:src1"
    ).SetTargets(["/Assembly/Missing"])
    stage.GetRootLayer().Save()
    with pytest.raises((ValueError, NotImplementedError), match="Filter"):
        _inspect_usd_scene(recipe, physics_backend="newton")


@pytest.mark.no_sim
def test_usd_relationships_keep_qualified_links_after_uid_override(tmp_path):
    """Both jaws have a pad. Keep the selected pad's articulation-relative path."""
    from embodichain.lab.sim.spawn.usd_import import _compile_usd_import

    path = tmp_path / "gripper.usda"
    stage = _stage(path)
    root = "/Assembly/Gripper"
    UsdPhysics.ArticulationRootAPI.Apply(UsdGeom.Xform.Define(stage, root).GetPrim())
    _box(stage, "Gripper/base", (0, 0, 0), (0.04,) * 3)
    anchor = UsdPhysics.FixedJoint.Define(stage, f"{root}/anchor")
    anchor.CreateBody1Rel().SetTargets([f"{root}/base"])
    for side, x in (("left", -0.1), ("right", 0.1)):
        for child, parent, z in ((side, "base", 0), (f"{side}/pad", side, 0.1)):
            _box(stage, f"Gripper/{child}", (x, 0, z), (0.04,) * 3)
            joint = UsdPhysics.PrismaticJoint.Define(stage, f"{root}/{child}/joint")
            joint.CreateBody0Rel().SetTargets([f"{root}/{parent}"])
            joint.CreateBody1Rel().SetTargets([f"{root}/{child}"])
            joint.CreateAxisAttr("X")
            joint.CreateLowerLimitAttr(-0.01)
            joint.CreateUpperLimitAttr(0.01)
    fabric = _cloth(stage, "Fabric", [(0, 0, 0.18)])
    _connect(
        stage,
        "Mount",
        "OmniPhysicsVtxXformAttachment",
        fabric,
        f"{root}/left/pad",
        vtxIndicesSrc0=(Sdf.ValueTypeNames.IntArray, [1]),
        stiffness=(Sdf.ValueTypeNames.Float, 1000.0),
    )
    _connect(
        stage,
        "Filter",
        "OmniPhysicsElementCollisionFilter",
        fabric,
        f"{root}/right/pad/Collider",
    )
    stage.GetRootLayer().Save()
    recipe = UsdImportCfg(
        name="cell",
        source=UsdSourceCfg(file_path=str(path)),
        asset_cfgs={root: {"uid": "tool"}},
    )
    scene = _compile_usd_import(
        None, recipe, physics_backend="newton", device_type="cuda"
    ).source
    (mount,) = scene.attachments
    (collision_filter,) = scene.deformable_collision_filters
    assert (mount.target, mount.link_name) == ("tool", "./base/left/pad")
    assert (collision_filter.target, collision_filter.link_name) == (
        "tool",
        "./base/right/pad",
    )


def _run_composed(tmp_path):
    import torch
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import RenderCfg

    recipe = _write_composed(tmp_path / "composed.usda")
    cfg = NewtonPhysicsCfg(
        physics_dt=0.005,
        num_substeps=2,
        use_cuda_graph=False,
        solver_cfg={"solver_type": "dexuni", "coupling": "two_way"},
    )
    before = _inspect_usd_scene(recipe, physics_backend="newton", physics_cfg=cfg)
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=2,
            enable_ground_plane=False,
            render_cfg=RenderCfg(renderer="no-render"),
            physics_cfg=cfg,
        )
    )
    try:
        imported = sim.add_usd(recipe)
        for field in ("resource_uids", "resource_types", "resource_source_paths"):
            assert dict(getattr(imported, field)) == before[field]
        sim.prepare()
        falling = imported["/Assembly/Filtered"]
        reference = imported["/Assembly/Reference"]
        mounted = imported["/Assembly/Mounted"]
        initial = falling.data.nodal_pos_w.clone()
        hold_initial = mounted.data.nodal_pos_w[:, :2, 2].clone()
        sim.update(step=56)
        assert bool((falling.data.nodal_pos_w[:, :, 2] < 0.03).all())
        assert bool((reference.data.nodal_pos_w[:, :, 2] > 0.04).all())
        torch.testing.assert_close(
            mounted.data.nodal_pos_w[:, :2, 2], hold_initial, atol=0.02, rtol=0
        )
        moved = falling.data.nodal_pos_w.clone()
        sim.reset_objects_state(env_ids=[0])
        torch.testing.assert_close(falling.data.nodal_pos_w[0], initial[0])
        torch.testing.assert_close(falling.data.nodal_pos_w[1], moved[1])
    finally:
        sim.destroy(exit_process=False)


def _in_subprocess(case: str, tmp_path: Path, *, timeout: int = 240) -> None:
    # Let pytest capture the child's output, including stack snapshots if
    # subprocess.run kills the worker before it can return a result.
    watchdog = Path(__file__).resolve().parents[3] / "scripts/ci/subprocess_watchdog.py"
    subprocess.run(
        [sys.executable, "-u", str(watchdog), __file__, case, str(tmp_path)],
        env=dict(os.environ, EMBODICHAIN_SIM_EXIT_PROCESS="0"),
        check=True,
        timeout=timeout,
    )


def _run_cable_weld(tmp_path):
    import torch
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import RenderCfg

    path = tmp_path / "weld.usda"
    stage = _stage(path)
    _box(stage, "Plug", (0, 0, 0.3), (0.04, 0.04, 0.04), kinematic=True)
    wire = UsdGeom.BasisCurves.Define(stage, "/Assembly/Wire")
    wire.CreateTypeAttr("linear")
    wire.CreateWrapAttr("nonperiodic")
    wire.CreateCurveVertexCountsAttr([4])
    wire.CreatePointsAttr([Gf.Vec3f(x, 0, 0.3) for x in (0.02, 0.10, 0.19, 0.28)])
    wire.GetPrim().AddAppliedSchema("PhysicsCurvesDeformableSimAPI")
    wire.GetPrim().CreateAttribute(
        "physics:thicknesses", Sdf.ValueTypeNames.FloatArray
    ).Set([0.008])
    wire.GetPrim().CreateAttribute(
        "physics:thicknesses:elementType", Sdf.ValueTypeNames.Token
    ).Set("constant")
    weld = _connect(
        stage,
        "Weld",
        "PhysicsAttachment",
        wire.GetPath(),
        "/Assembly/Plug",
        type0=(Sdf.ValueTypeNames.Token, "point"),
        type1=(Sdf.ValueTypeNames.Token, "xform"),
        indices0=(Sdf.ValueTypeNames.IntArray, [0]),
        stiffness=(Sdf.ValueTypeNames.Float, float("inf")),
        damping=(Sdf.ValueTypeNames.Float, 0.0),
    )
    weld.AddAppliedSchema("DexsimAttachmentAPI")
    weld.CreateAttribute(
        "dexsim:attachment:constraintKind", Sdf.ValueTypeNames.Token
    ).Set("weld")
    stage.GetRootLayer().Save()
    recipe = UsdImportCfg(
        name="weld",
        source=UsdSourceCfg(file_path=str(path)),
        namespace="connector",
        asset_cfgs={
            "/Assembly/Plug": {"uid": "rail"},
            "/Assembly/Wire": {"uid": "lead"},
        },
        pose=np.array([[0, -1, 0, 0.2], [1, 0, 0, 0.1], [0, 0, 1, 0.1], [0, 0, 0, 1]]),
    )
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            enable_ground_plane=False,
            render_cfg=RenderCfg(renderer="no-render"),
            physics_cfg=NewtonPhysicsCfg(
                physics_dt=0.005,
                num_substeps=2,
                use_cuda_graph=False,
            ),
        )
    )
    try:
        cable = sim.add_usd(recipe)["/Assembly/Wire"]
        assert cable.cfg.start_attachment.target == "rail"
        np.testing.assert_allclose(cable.cfg.start_attachment.position, [0.02, 0, 0])
        sim.prepare()
        initial = cable.data.segment_pose_w.clone()
        sim.update(step=30)
        moved = cable.data.segment_pose_w
        torch.testing.assert_close(moved[:, 0], initial[:, 0], atol=0.005, rtol=0)
        assert moved[0, -1, 2] < initial[0, -1, 2] - 0.01
    finally:
        sim.destroy(exit_process=False)


@pytest.mark.gpu
@pytest.mark.subprocess_sim
@pytest.mark.parametrize("case", ["_run_composed", "_run_cable_weld"])
def test_composed_usd_relationships_on_cuda(tmp_path, case):
    _in_subprocess(case, tmp_path)


def _write_cha(path: Path) -> UsdImportCfg:
    stage = _stage(path)
    _box(stage, "Plate", (0, 0, 0), (1.4, 0.4, 0.1), kinematic=True)
    fabric = _cloth(stage, "Fabric", [(-0.22, 0, 0.15), (0.07, 0, 0.15)])
    _connect(
        stage,
        "Seam",
        "OmniPhysicsVtxVtxAttachment",
        fabric,
        fabric,
        vtxIndicesSrc0=(Sdf.ValueTypeNames.IntArray, [1]),
        vtxIndicesSrc1=(Sdf.ValueTypeNames.IntArray, [3]),
        stiffness=(Sdf.ValueTypeNames.Float, 30.0),
    )
    gel = UsdGeom.Xform.Define(stage, "/Assembly/Gel").GetPrim()
    gel.AddAppliedSchema("OmniPhysicsDeformableBodyAPI")
    gel.AddAppliedSchema("OmniPhysicsBodyAPI")
    gel.CreateAttribute("omniphysics:mass", Sdf.ValueTypeNames.Float).Set(0.05)
    tet = UsdGeom.TetMesh.Define(stage, "/Assembly/Gel/Simulation")
    tet.GetPrim().AddAppliedSchema("OmniPhysicsVolumeDeformableSimAPI")
    UsdPhysics.CollisionAPI.Apply(tet.GetPrim())
    tet.CreatePointsAttr(
        [
            Gf.Vec3f(0.4, 0, 0.14),
            Gf.Vec3f(0.44, 0, 0.14),
            Gf.Vec3f(0.4, 0.04, 0.14),
            Gf.Vec3f(0.4, 0, 0.18),
        ]
    )
    tet.CreateTetVertexIndicesAttr([Gf.Vec4i(0, 1, 2, 3)])
    material = UsdShade.Material.Define(stage, "/Assembly/Gel/Material")
    material.GetPrim().AddAppliedSchema("OmniPhysicsDeformableMaterialAPI")
    material.GetPrim().CreateAttribute(
        "omniphysics:youngsModulus", Sdf.ValueTypeNames.Float
    ).Set(20000)
    UsdShade.MaterialBindingAPI.Apply(gel).Bind(material, materialPurpose="physics")
    stage.GetRootLayer().Save()
    return UsdImportCfg(
        name="cha",
        source=UsdSourceCfg(file_path=str(path)),
        namespace="cha",
        attachment_rest_lengths={"cha::Seam": 0.08},
        asset_cfgs={
            "/Assembly/Fabric": {
                "uid": "fabric",
                "attrs": {"newton_cha": _PANEL_MATERIAL},
            },
            "/Assembly/Gel": {"uid": "gel", "particle_radius": 0.004},
        },
    )


def _cha_config() -> dict:
    return {"solver_type": "dexuni", "kernel": "cha"}


@pytest.mark.no_sim
def test_cha_preflight_validates_panel_material_and_relationship_solver(tmp_path):
    from dexsim.engine import newton_physics
    from embodichain.lab.sim.spawn.usd_import import _compile_usd_import

    if not hasattr(newton_physics, "DexUniCHASolverCfg"):
        pytest.skip("Requires DexUniCHA.")
    cfg = NewtonPhysicsCfg(solver_cfg=_cha_config())
    recipe = _write_cha(tmp_path / "cha.usda")
    plan = _compile_usd_import(
        None, recipe, physics_backend="newton", device_type="cuda", physics_cfg=cfg
    )
    cloth = plan.source.cloth_objects[0]
    assert cloth.physics.tri_ke is None
    assert cloth.physics.edge_ke is None
    assert cloth.physics.surface_density > 0
    np.testing.assert_array_equal(
        cloth.physics.newton_cha.panel_triangles, [[0, 1, 2], [3, 4, 5]]
    )
    assert plan.source.attachments[0].rest_length == 0.08
    recipe.attachment_rest_lengths.clear()
    with pytest.raises(ValueError, match="positive rest length"):
        _inspect_usd_scene(recipe, physics_backend="newton", physics_cfg=cfg)
    recipe.attachment_rest_lengths["cha::Seam"] = 0.08
    recipe.asset_cfgs["/Assembly/Fabric"]["attrs"] = {
        "newton_cha": _PANEL_MATERIAL,
        "density": 1.0,
    }
    with pytest.raises(ValueError, match="only attrs.newton_cha"):
        _inspect_usd_scene(recipe, physics_backend="newton", physics_cfg=cfg)
    recipe.asset_cfgs["/Assembly/Fabric"]["attrs"] = {
        "newton_cha": {**_PANEL_MATERIAL, "panel_triangles": [[0, 1, 2]]}
    }
    with pytest.raises(ValueError, match="one developed panel triangle"):
        _inspect_usd_scene(recipe, physics_backend="newton", physics_cfg=cfg)
    with pytest.raises(NotImplementedError, match="paired particles and damping=0"):
        _inspect_usd_scene(
            _write_composed(tmp_path / "composed.usda"),
            physics_backend="newton",
            physics_cfg=cfg,
        )


def _write_slider(tmp_path: Path) -> Path:
    urdf = tmp_path / "slider.urdf"
    urdf.write_text(
        """<robot name="slider">
        <link name="base"/>
        <link name="slider">
          <inertial><mass value="0.2"/>
            <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
          </inertial>
        </link>
        <joint name="travel" type="prismatic">
          <parent link="base"/><child link="slider"/>
          <axis xyz="1 0 0"/>
          <limit lower="-0.2" upper="0.2" effort="20" velocity="1"/>
        </joint>
        </robot>""",
        encoding="utf-8",
    )
    return urdf


def _run_cha_gym(tmp_path):
    import torch
    from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg

    urdf = _write_slider(tmp_path)
    recipe = _write_cha(tmp_path / "cha.usda")
    cfg = config_to_cfg(
        {
            "id": "test-cha-v0",
            "physics": "newton",
            "physics_config": {
                "solver_cfg": _cha_config(),
                "physics_dt": 0.005,
                "num_substeps": 2,
                "use_cuda_graph": False,
                "collision_cfg": {
                    "enable_rigid_soft_full_surface_contact": True,
                    "soft_contact_max": 4096,
                },
            },
            "enable_sensor": False,
            "enable_ground_plane": False,
            "headless": True,
            "render_cfg": {"renderer": "no-render"},
            "robot": {
                "uid": "slider",
                "fpath": str(urdf),
                "init_qpos": [0.04],
                "init_pos": [-1.0, 0, 0.5],
            },
            "usd_scene": recipe.to_dict(),
            "env": {"sim_steps_per_control": 2},
        }
    )
    env = EmbodiedEnv(cfg)
    try:
        env.reset(seed=5)
        sim = env.sim
        assert sim.spawn_result.get_solver_diagnostics()["kernel"] == "cha"
        robot = sim.get_robot("slider")
        fabric = env.usd_scene_import["/Assembly/Fabric"]
        gel = env.usd_scene_import["/Assembly/Gel"]
        initial_cloth = fabric.data.nodal_pos_w.clone()
        initial_gel = gel.data.nodal_pos_w.clone()
        initial_qpos = robot.get_qpos().clone()
        torch.testing.assert_close(initial_qpos, torch.full_like(initial_qpos, 0.04))
        initial_distance = torch.linalg.vector_norm(
            initial_cloth[0, 1] - initial_cloth[0, 3]
        )
        action = torch.full((1, 1), 0.1, device=env.device)
        closest = initial_distance
        gel_heights = []
        for _ in range(24):
            env.step(action)
            points = fabric.data.nodal_pos_w[0]
            closest = torch.minimum(
                closest, torch.linalg.vector_norm(points[1] - points[3])
            )
            gel_heights.append(float(gel.data.nodal_pos_w[0, :, 2].min()))
        assert closest < 0.85 * initial_distance
        assert 0.03 < gel_heights[-1] < 0.13, gel_heights
        assert not torch.allclose(robot.get_qpos(), initial_qpos)
        steps = sim.physics_step_index
        env.reset()
        assert sim.physics_step_index == steps
        torch.testing.assert_close(fabric.data.nodal_pos_w, initial_cloth)
        torch.testing.assert_close(gel.data.nodal_pos_w, initial_gel)
        torch.testing.assert_close(robot.get_qpos(), initial_qpos)
        torch.testing.assert_close(robot.get_qpos(target=True), initial_qpos)
    finally:
        env.close()


def _run_cha_selected_reset(tmp_path):
    import torch
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import ArticulationCfg, RenderCfg, RigidObjectCfg
    from embodichain.lab.sim.shapes import CubeCfg

    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=2,
            enable_ground_plane=False,
            render_cfg=RenderCfg(renderer="no-render"),
            physics_cfg=NewtonPhysicsCfg(num_substeps=2, solver_cfg=_cha_config()),
        )
    )
    try:
        box = sim.add_rigid_object(
            RigidObjectCfg(
                uid="box", shape=CubeCfg(size=[0.1] * 3), init_pos=(0, 0, 0.5)
            )
        )
        slider = sim.add_articulation(
            ArticulationCfg(
                uid="slider", fpath=str(_write_slider(tmp_path)), init_qpos=[0.04]
            )
        )
        sim.prepare()
        initial = box.get_local_pose().clone()
        sim.update(step=3)
        moved = box.get_local_pose().clone()
        assert bool((moved[:, 2] < initial[:, 2]).all())
        command = torch.tensor([[0.1], [0.15]], device=sim.device)
        slider.set_state(
            qpos=command,
            qvel=command,
            target_qpos=command,
            target_qvel=command,
            qf=command,
        )
        steps = sim.physics_step_index
        sim.reset_objects_state(env_ids=[0])
        assert sim.physics_step_index == steps
        torch.testing.assert_close(box.get_local_pose()[0], initial[0])
        torch.testing.assert_close(box.get_local_pose()[1], moved[1], rtol=0, atol=0)
        for state, expected in (
            (slider.get_qpos(), 0.04),
            (slider.get_qvel(), 0.0),
            (slider.get_qpos(target=True), 0.04),
            (slider.get_qvel(target=True), 0.0),
            (slider.get_qf(), 0.0),
        ):
            torch.testing.assert_close(state[0], torch.full_like(command[0], expected))
            torch.testing.assert_close(state[1], command[1])
        sim.update(step=1)
        assert sim.physics_step_index == steps + 1
    finally:
        sim.destroy(exit_process=False)


@pytest.mark.gpu
@pytest.mark.subprocess_sim
@pytest.mark.parametrize("case", ["_run_cha_gym", "_run_cha_selected_reset"])
def test_cha_usd_gym_and_selected_reset_on_cuda(tmp_path, case):
    from dexsim.engine import newton_physics

    if not hasattr(newton_physics, "DexUniCHASolverCfg"):
        pytest.skip("Requires DexUniCHA.")
    # A cold worker compiles and loads CHA contact and articulation kernels
    # on its first step. Keep the shorter limit for the composed cases.
    _in_subprocess(case, tmp_path, timeout=600)


if __name__ == "__main__":
    from embodichain.lab.sim import SimulationManager

    cases = {
        "_run_composed": _run_composed,
        "_run_cable_weld": _run_cable_weld,
        "_run_cha_gym": _run_cha_gym,
        "_run_cha_selected_reset": _run_cha_selected_reset,
    }
    try:
        cases[sys.argv[1]](Path(sys.argv[2]))
    finally:
        SimulationManager.flush_cleanup_queue()
