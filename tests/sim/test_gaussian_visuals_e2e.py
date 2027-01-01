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

import faulthandler
import math
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch
from dexsim.scene import Scene
from dexsim.scene.objects import SpawnedRigidBody

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    DefaultPhysicsCfg,
    DenoisingCfg,
    GaussianRenderCfg,
    GaussianSplatCfg,
    LightCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    RigidObjectCfg,
    UsdSourceCfg,
    UsdImportCfg,
    VisualElementCfg,
    VisualObjectCfg,
)
from embodichain.lab.sim.sensors import CameraCfg
from embodichain.lab.sim.shapes import CubeCfg
from embodichain.lab.sim.scene import SceneView, apply_group_transform

pytestmark = [
    pytest.mark.requires_sim,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not hasattr(Scene, "clear_visual_meshes"),
        reason="requires qualified DexSim visual-composition build",
    ),
]


def _write_splat(path: Path) -> None:
    fields = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
    values = (0, 0, 0, 1.4, -1.4, -1.4, 4, *([math.log(0.15)] * 3), 1, 0, 0, 0)
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\n"
        + "".join(f"property float {name}\n" for name in fields)
        + "end_header\n"
        + " ".join(map(str, values))
        + "\n"
    )


def _write_usd_splat(path: Path, *, with_mesh: bool = False) -> Path:
    """Author a native PLY reference with independent USD mass and collision."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    _write_splat(path / "visual.ply")
    stage = Usd.Stage.CreateNew(str(path / "asset.usda"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    body = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    stage.SetDefaultPrim(body)
    UsdGeom.Xformable(body).AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.8))
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdPhysics.MassAPI.Apply(body).CreateMassAttr(0.3)
    visual = UsdGeom.Xform.Define(stage, "/Asset/Visual").GetPrim()
    visual.GetReferences().AddReference("./visual.ply")
    UsdGeom.Xformable(visual).AddTranslateOp().Set(Gf.Vec3d(0.01, 0, 0.01))
    collider = UsdGeom.Cube.Define(stage, "/Asset/Collision")
    collider.CreateSizeAttr(0.1)
    collider.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    if with_mesh:
        mesh = UsdGeom.Cube.Define(stage, "/Asset/Mesh")
        mesh.CreateSizeAttr(0.1)
        mesh.AddTranslateOp().Set(Gf.Vec3d(0.5, 0, 0))
    stage.GetRootLayer().Save()
    return path / "asset.usda"


def _write_arm(path: Path) -> None:
    path.write_text("""<robot name="arm">
<link name="base"><inertial><mass value="1"/><inertia ixx="0.1" iyy="0.1" izz="0.1" ixy="0" ixz="0" iyz="0"/></inertial><visual><geometry><box size="0.2 0.2 0.3"/></geometry></visual><collision><geometry><box size="0.2 0.2 0.3"/></geometry></collision></link>
<link name="tool"><inertial><mass value="0.2"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial><visual><geometry><box size="0.1 0.1 0.4"/></geometry></visual><collision><geometry><box size="0.1 0.1 0.4"/></geometry></collision></link>
<joint name="hinge" type="revolute"><parent link="base"/><child link="tool"/><origin xyz="0 0 0.3"/><axis xyz="0 1 0"/><limit lower="-1.5" upper="1.5" effort="20" velocity="2"/></joint>
</robot>""")


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_gaussian_four_environment_rigid_link_capture_reset_and_removal(
    tmp_path, device
):
    splat = tmp_path / "scan.ply"
    _write_splat(splat)
    urdf = tmp_path / "arm.urdf"
    _write_arm(urdf)
    element = VisualElementCfg(
        id="scan", representation=GaussianSplatCfg(file_path=str(splat))
    )
    offset = np.eye(4, dtype=np.float32)
    offset[:3, 3] = (0.1, 0.2, 0.3)
    link = VisualElementCfg(
        id="tool_scan", representation=element.representation, local_pose=offset
    )
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=4,
            device=device,
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg(
                renderer="fast-rt",
                gaussian=GaussianRenderCfg(enabled=True),
                denoising=DenoisingCfg(window="off", offscreen="off"),
            ),
        )
    )
    visual = rigid = arm = camera = None
    try:
        visual = sim.add_visual_object(
            VisualObjectCfg(uid="room", init_pos=(0, 0, 1), visuals=[element])
        )
        rigid = sim.add_rigid_object(
            RigidObjectCfg(
                uid="body",
                init_pos=(1, 0, 1),
                shape=CubeCfg(size=(0.2, 0.3, 0.4)),
                visuals=[element],
            )
        )
        arm = sim.add_articulation(
            ArticulationCfg(
                uid="arm",
                fpath=str(urdf),
                build_pk_chain=False,
                init_pos=(-1, 0, 0.4),
                link_visuals={
                    "tool": [
                        link,
                        VisualElementCfg(
                            id="mesh", representation=CubeCfg(size=(0.1, 0.1, 0.1))
                        ),
                    ]
                },
            )
        )
        camera = sim.add_sensor(
            CameraCfg(
                uid="camera",
                width=160,
                height=120,
                intrinsics=(100, 100, 80, 60),
                extrinsics=CameraCfg.ExtrinsicsCfg(eye=(0, -3, 2), target=(0, 0, 1)),
                enable_depth=True,
            )
        )
        sim.prepare()
        mass = rigid.get_mass().clone()
        inertia = rigid.get_inertia().clone()
        assert len(set(visual.get_visual_elements()[0]["resource_ids"])) == 1
        assert len(set(arm.get_visual_elements()[0]["resource_ids"])) == 1
        semantic_vertices, semantic_faces = rigid.get_semantic_mesh()
        torch.testing.assert_close(
            semantic_vertices.amax(1) - semantic_vertices.amin(1),
            torch.tensor([[0.2, 0.3, 0.4]] * 4, device=semantic_vertices.device),
        )
        assert semantic_faces.shape[0] == 4
        with pytest.raises(ValueError, match="no triangle mesh"):
            rigid.get_vertices()
        arm.set_qpos(
            torch.tensor([[0.2], [0.4], [0.6], [0.8]], device=device), target=False
        )
        sim.sync_render_state()
        binding = arm._visual_binding
        for env, handle in enumerate(binding.handles[0]):
            root = sim.get_env(env).get_root_node().get_world_pose()
            theta = 0.2 * (env + 1)
            owner_pose = np.array(
                [
                    [math.cos(theta), 0, math.sin(theta), -1],
                    [0, 1, 0, 0],
                    [-math.sin(theta), 0, math.cos(theta), 0.7],
                    [0, 0, 0, 1],
                ],
                dtype=np.float32,
            )
            expected = root @ owner_pose @ offset
            np.testing.assert_allclose(handle.get_world_pose(), expected, atol=1e-5)
        sim.render_camera_group([camera.group_id])
        camera.set_intrinsics(torch.tensor([110.0, 100.0, 80.0, 60.0]))
        camera.update(fetch_only=True)
        assert camera.capture_metadata["intrinsics"][0, 0, 0] == 100
        camera.set_intrinsics(torch.tensor([100.0, 100.0, 80.0, 60.0]))
        before = camera.get_data()["color"].clone()
        assert before.shape == (4, 120, 160, 4) and before.dtype == torch.uint8
        assert int(before[..., :3].max()) > int(before[..., :3].min())
        assert camera.capture_metadata["status"]["camera_count"] == 4
        assert camera.capture_metadata["output_contract"]["depth"]["is_view_z"]
        # Path-traced mesh shading varies even without state changes. Test
        # isolation on the deterministic Gaussian-dominated central patch.
        visual.set_visible(False, [1])
        sim.render_camera_group([camera.group_id])
        camera.update(fetch_only=True)
        after = camera.get_data()["color"].clone()
        before_patch = before[:, 55:65, 75:85, :3].float().mean((1, 2))
        after_patch = after[:, 55:65, 75:85, :3].float().mean((1, 2))
        assert before_patch[1, 0] - after_patch[1, 0] > 50
        torch.testing.assert_close(
            before_patch[[0, 2, 3]], after_patch[[0, 2, 3]], atol=2, rtol=0
        )
        visual.reset([1])
        sim.sync_render_state()
        assert visual._visual_binding.visibility.tolist() == [True] * 4
        torch.testing.assert_close(rigid.get_mass(), mass)
        torch.testing.assert_close(rigid.get_inertia(), inertia)
        # A new topology revision must retain source semantics and current state.
        rigid.set_visible(False, [2])
        sim.add_visual_object(
            VisualObjectCfg(uid="extra", shape=CubeCfg(size=(0.05, 0.05, 0.05)))
        )
        assert not rigid._visual_binding.visibility[2]
        torch.testing.assert_close(rigid.get_semantic_mesh()[0], semantic_vertices)
        assert sim.remove_asset("room")
        sim.render_camera_group([camera.group_id])
        camera.update(fetch_only=True)
        assert camera.capture_metadata["valid"]
        assert sim.remove_asset("body")
        assert sim.remove_asset("arm")
        sim.render_camera_group([camera.group_id])
        camera.update(fetch_only=True)
        assert camera.capture_metadata == {}
    finally:
        visual = rigid = arm = camera = None
        sim.close()


def test_gaussian_workspace_failure_cannot_publish_a_valid_capture(tmp_path):
    path = tmp_path / "scan.ply"
    _write_splat(path)
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            device="cpu",
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg(
                renderer="fast-rt",
                denoising=DenoisingCfg(window="off", offscreen="off"),
                gaussian=GaussianRenderCfg(enabled=True, workspace_memory_budget_mb=1),
            ),
        )
    )
    camera = None
    try:
        sim.add_visual_object(
            VisualObjectCfg(
                uid="scan",
                visuals=[
                    VisualElementCfg(
                        representation=GaussianSplatCfg(file_path=str(path))
                    )
                ],
            )
        )
        camera = sim.add_sensor(
            CameraCfg(
                uid="camera",
                width=640,
                height=480,
                intrinsics=(400, 400, 320, 240),
                extrinsics=CameraCfg.ExtrinsicsCfg(eye=(0, -3, 1), target=(0, 0, 0)),
            )
        )
        sim.prepare()
        with pytest.raises(RuntimeError, match="Gaussian capture failed"):
            sim.render_camera_group([camera.group_id])
        with pytest.raises(RuntimeError, match="No completed Gaussian capture"):
            camera.update(fetch_only=True)
        assert camera.capture_metadata["valid"] is False
    finally:
        camera = None
        sim.close()


@pytest.mark.parametrize(
    ("renderer", "dexuni"),
    [("fast-rt", False), ("hybrid", False), ("hybrid", True)],
    ids=["fast-rt", "hybrid", "hybrid-dexuni"],
)
def test_gaussian_randomization_parallel_cameras_isolation_and_reset(
    tmp_path, renderer, dexuni
):
    path = tmp_path / "scan.ply"
    _write_splat(path)
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=4,
            device="cuda:0" if dexuni else "cpu",
            physics_cfg=(
                NewtonPhysicsCfg(solver_cfg={"solver_type": "dexuni"})
                if dexuni
                else DefaultPhysicsCfg()
            ),
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg(
                renderer=renderer,
                gaussian=GaussianRenderCfg(enabled=True),
                denoising=DenoisingCfg(window="off", offscreen="off"),
            ),
        )
    )
    visual = None
    cameras = []
    try:
        visual = sim.add_visual_object(
            VisualObjectCfg(
                uid="scan",
                init_pos=(0, 0, 1),
                visuals=[
                    VisualElementCfg(
                        id="main", representation=GaussianSplatCfg(file_path=str(path))
                    ),
                    VisualElementCfg(
                        id="variant",
                        representation=GaussianSplatCfg(
                            file_path=str(path),
                            point_opacities=np.array([0.9], np.float32),
                            sh_coefficients=np.array([[[-1.4, 1.4, -1.4]]], np.float32),
                        ),
                        visible=False,
                    ),
                ],
            )
        )
        for index, width in enumerate([80, 96]):
            cameras.append(
                sim.add_sensor(
                    CameraCfg(
                        uid=f"camera_{index}",
                        width=width,
                        height=64,
                        intrinsics=(60, 60, width / 2, 32),
                        enable_depth=True,
                        extrinsics=CameraCfg.ExtrinsicsCfg(
                            eye=(0, -2, 1), target=(0, 0, 1)
                        ),
                    )
                )
            )
        sim.prepare()
        assert cameras[0].group_id != cameras[1].group_id
        resource_ids = visual.get_visual_elements()[0]["resource_ids"]
        assert len(set(resource_ids)) == 1
        variant_ids = visual.get_visual_elements()[1]["resource_ids"]
        assert len(set(variant_ids)) == 1 and variant_ids[0] != resource_ids[0]
        source_data = visual._visual_binding.handles[0][0].get_data(
            fields=["sh", "leaf_opacity"]
        )
        variant_data = visual._visual_binding.handles[1][0].get_data(
            fields=["sh", "leaf_opacity"]
        )
        assert source_data["sh"][0, 0, 0] > 0 and variant_data["sh"][0, 0, 0] < 0
        np.testing.assert_allclose(variant_data["leaf_opacity"], [0.9])

        def capture():
            sim.render_camera_group([cam.group_id for cam in cameras])
            result = []
            for cam in cameras:
                cam.update(fetch_only=True)
                assert cam.capture_metadata["valid"]
                assert cam.capture_metadata["status"]["group_id"] == cam.group_id
                result.append(cam.get_data()["color"].clone())
            return result

        before = capture()
        # Change only one environment. Shared payload IDs must remain stable.
        visual.set_gaussian_visual_state("main", [1], color_gain=(0, 0, 0))
        after = capture()
        assert visual.get_visual_elements()[0]["resource_ids"] == resource_ids
        for old, new in zip(before, after):
            torch.testing.assert_close(old[[0, 2, 3]], new[[0, 2, 3]], atol=2, rtol=0)
            assert (old[1].float() - new[1].float()).abs().sum() > 500
        visual.set_gaussian_visual_state("main", [2], opacity_gain=0.0)
        transparent = capture()
        for old, new in zip(after, transparent):
            torch.testing.assert_close(old[[0, 1, 3]], new[[0, 1, 3]], atol=2, rtol=0)
            assert (old[2].float() - new[2].float()).abs().sum() > 500
        visual.set_gaussian_visual_state("main", [1], scale=1.8)
        after = capture()
        np.testing.assert_allclose(
            np.linalg.norm(
                visual._visual_binding.handles[0][1].get_world_pose()[:3, :3], axis=0
            ),
            1.8,
            atol=1e-5,
        )
        # Select another preloaded appearance in a different arena.
        visual.set_gaussian_visual_state("main", [3], visible=False)
        visual.set_gaussian_visual_state("variant", [3], visible=True)
        selected = capture()
        for previous, new in zip(after, selected):
            torch.testing.assert_close(previous[:3], new[:3], atol=2, rtol=0)
            assert (previous[3].float() - new[3].float()).abs().sum() > 500
        # Topology rebuild keeps live randomization; reset uses the independent baseline.
        sim.add_visual_object(
            VisualObjectCfg(
                uid="extra", shape=CubeCfg(size=(0.01, 0.01, 0.01)), init_pos=(0, 0, -5)
            )
        )
        rebuilt = capture()
        for old, new in zip(selected, rebuilt):
            torch.testing.assert_close(old, new, atol=2, rtol=0)
        visual.reset([1])
        restored = capture()
        for initial, selected_frame, new in zip(before, selected, restored):
            torch.testing.assert_close(initial[1], new[1], atol=2, rtol=0)
            torch.testing.assert_close(selected_frame[3], new[3], atol=2, rtol=0)
        with pytest.raises(ValueError):
            visual.set_gaussian_visual_state(
                "main", [0, 2], color_gain=[[1, 1, 1], [-1, 1, 1]]
            )
        unchanged = capture()
        for old, new in zip(restored, unchanged):
            torch.testing.assert_close(old, new, atol=2, rtol=0)
        if dexuni:
            render_paths = {
                handle.path
                for group in visual._visual_binding.handles
                for handle in group
            }
            assert sim.remove_asset("scan")
            assert render_paths.isdisjoint(sim.spawn_result.handles)
    finally:
        cameras.clear()
        visual = None
        sim.close()


def test_native_usd_static_visual_collision_group_moves_together(tmp_path):
    """A Library-shaped import keeps both facade types and native collision geometry."""
    from pxr import Usd, UsdPhysics

    usd = _write_usd_splat(tmp_path)
    stage = Usd.Stage.Open(str(usd))
    root = stage.GetPrimAtPath("/Asset")
    root.RemoveAPI(UsdPhysics.RigidBodyAPI)
    root.RemoveAPI(UsdPhysics.MassAPI)
    stage.GetRootLayer().Save()
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=1,
            device="cpu",
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg.for_gaussian(renderer="hybrid", spp=1),
        )
    )
    try:
        assets = sim.add_usd("library", str(usd))
        visual, collider = assets["/Asset/Visual"], assets["/Asset/Collision"]
        from embodichain.lab.sim.objects import VisualObject, RigidObject

        assert isinstance(visual, VisualObject) and isinstance(collider, RigidObject)
        assert collider.body_type == "static"
        camera = sim.add_sensor(
            CameraCfg(
                uid="group_view",
                width=64,
                height=64,
                intrinsics=(64, 64, 32, 32),
                ground_plane_visible=False,
                enable_depth=True,
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=(0, -1.5, 0.8), target=(0, 0, 0.8)
                ),
            )
        )
        sim.prepare()
        sim.enable_physics(False)
        view = SceneView(sim, entity_uids=(visual.uid, collider.uid))
        before = {uid: view.pose(uid) for uid in view.entity_uids}
        collisions = collider.get_collision_shapes()
        assert len(collisions) == 1
        sim.render_camera_group([camera.group_id])
        camera.update(fetch_only=True)
        rgb = camera.get_data()["color"].clone().float()
        capture_id = camera.capture_metadata["frame_id"]
        delta = np.eye(4)
        delta[:2, :2] = [[0, -1], [1, 0]]
        delta[:2, 3] = [0.25, 0.1]
        result = apply_group_transform(view, delta, movable_uids=view.entity_uids)
        assert result.changed_uids == view.entity_uids
        for uid in view.entity_uids:
            torch.testing.assert_close(
                view.pose(uid), torch.tensor(delta, dtype=torch.float32) @ before[uid]
            )
        assert collider.get_collision_shapes()[0].shape_type == collisions[0].shape_type
        torch.testing.assert_close(
            collider.get_collision_shapes()[0].half_extents, collisions[0].half_extents
        )
        assert (
            collider.body_type == "static"
            and visual.uid in sim.get_visual_object_uid_list()
        )
        sim.render_camera_group([camera.group_id])
        camera.update(fetch_only=True)
        assert camera.capture_metadata["valid"]
        assert camera.capture_metadata["frame_id"] != capture_id
        assert float((camera.get_data()["color"].float() - rgb).abs().mean()) > 0.1
        assert torch.isfinite(camera.get_data()["depth"]).any()
        relative = torch.linalg.inv(view.pose(collider.uid)) @ view.pose(visual.uid)
        torch.testing.assert_close(
            relative, torch.linalg.inv(before[collider.uid]) @ before[visual.uid]
        )
    finally:
        sim.close()


@pytest.mark.parametrize("entry", ["scene", "recipe", "rigid", "visual"])
def test_native_usd_gaussian_import_keeps_physics_and_capture(tmp_path, entry):
    """DexSim's USD PLY reference renders through each supported facade entry."""
    usd = _write_usd_splat(tmp_path)
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=1,
            device="cpu",
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg(
                renderer="hybrid",
                gaussian=GaussianRenderCfg(enabled=True),
                denoising=DenoisingCfg(window="off", offscreen="off"),
            ),
        )
    )
    try:
        source = UsdSourceCfg(file_path=str(usd), source_prim_path="/Asset")
        if entry == "scene":
            asset = sim.add_usd("sample", str(usd))["/Asset"]
        elif entry == "recipe":
            imported = sim.add_usd(
                UsdImportCfg(name="sample", source=UsdSourceCfg(file_path=str(usd)))
            )
            asset = imported["/Asset"]
            assert imported.resource_source_paths["/Asset"] == "/Asset"
        elif entry == "rigid":
            asset = sim.add_rigid_object(
                RigidObjectCfg(uid="body", source=source, init_pos=(0, 0, 0.8))
            )
        else:
            asset = sim.add_visual_object(
                VisualObjectCfg(uid="visual", source=source, init_pos=(0, 0, 0.8))
            )
        camera = sim.add_sensor(
            CameraCfg(
                uid="view",
                width=64,
                height=64,
                intrinsics=(64, 64, 32, 32),
                enable_depth=True,
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=(0, -1.5, 0.8), target=(0, 0, 0.8)
                ),
            )
        )
        sim.prepare()
        sim.enable_physics(False)
        elements = asset.get_visual_elements()
        assert len(elements) == 1
        assert elements[0]["representation"] == "gaussian_splat"
        assert elements[0]["source_prim_path"] == "/Asset/Visual"
        assert elements[0]["file_path"] == str(tmp_path / "visual.ply")
        np.testing.assert_allclose(elements[0]["local_pose"][:3, 3], [0.01, 0, 0.01])
        elements[0]["local_pose"][0, 3] = 99
        assert asset.get_visual_elements()[0]["local_pose"][0, 3] == pytest.approx(0.01)

        sim.render_camera_group([camera.group_id])
        camera.update(fetch_only=True)
        color = camera.get_data()["color"][0].cpu().numpy().astype(np.int16)
        red = color[..., 0] > np.maximum(color[..., 1], color[..., 2]) + 25
        assert red.sum() >= 4
        depth = camera.get_data()["depth"][0, 32, 32].item()
        assert depth == pytest.approx(1.5, abs=0.3)
        capture = camera.capture_metadata
        assert capture["valid"] is True
        assert capture["frame_id"] == capture["status"]["frame_index"]
        assert capture["output_contract"]["depth"]["is_view_z"]
        assert capture["gaussian_instances"][asset.uid][0]["source_prim_path"] == (
            "/Asset/Visual"
        )
        assert camera.get_capture_metadata()["frame_id"] == capture["frame_id"]

        if entry != "visual":
            assert asset.get_mass().item() == pytest.approx(0.3)
            assert len(asset.get_collision_shapes()) == 1
            with pytest.raises(ValueError, match="semantic_shape"):
                asset.get_semantic_mesh()
        if entry == "rigid":
            sim.add_visual_object(
                VisualObjectCfg(
                    uid="rebuild_trigger",
                    shape=CubeCfg(size=(0.05, 0.05, 0.05)),
                    init_pos=(3, 0, 0.8),
                )
            )
            sim.render_camera_group([camera.group_id])
            camera.update(fetch_only=True)
            assert camera.capture_metadata["valid"]
            rebuilt = camera.get_data()["color"][0].cpu().numpy().astype(np.int16)
            assert (
                rebuilt[..., 0] > np.maximum(rebuilt[..., 1], rebuilt[..., 2]) + 25
            ).sum() >= 4
            assert asset.get_visual_elements()[0]["source_prim_path"] == "/Asset/Visual"
        if entry in ("scene", "recipe"):
            sim.enable_physics(True)
            sim.update(step=30, render_final_step=False)
            assert asset.get_local_pose()[0, 2].item() < 0.7
            sim.render_camera_group([camera.group_id])
            camera.update(fetch_only=True)
            moved = camera.get_data()["color"][0].cpu().numpy().astype(np.int16)
            assert np.abs(moved - color).mean() > 0.1
            assert camera.capture_metadata["valid"]
            assert sim.remove_asset(asset.uid)
            sim.render_camera_group([camera.group_id])
            camera.update(fetch_only=True)
            assert camera.capture_metadata == {}
    finally:
        sim.close()


def test_native_usd_gaussian_requires_replication_capability_before_declaration(
    tmp_path, monkeypatch
):
    """Old SDKs reject replication before changing the Spawn declaration."""
    from dexsim.scene.objects import SpawnedRigidBody

    monkeypatch.setattr(
        SpawnedRigidBody, "get_gaussian_resource_ids", None, raising=False
    )
    usd = _write_usd_splat(tmp_path)
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=4,
            device="cpu",
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg(
                renderer="hybrid",
                gaussian=GaussianRenderCfg(enabled=True),
            ),
        )
    )
    try:
        with pytest.raises(NotImplementedError, match="qualified DexSim"):
            sim.add_usd("sample", str(usd))
        with pytest.raises(NotImplementedError, match="qualified DexSim"):
            sim.add_rigid_object(
                RigidObjectCfg(
                    uid="body",
                    source=UsdSourceCfg(file_path=str(usd)),
                )
            )
        assert all(
            desc.name not in {"Asset", "body"}
            for desc in sim._spawn_scene.builder.mesh_objects
        )
    finally:
        sim.close()


@pytest.mark.parametrize("entry", ["scene", "rigid", "visual"])
@pytest.mark.skipif(
    not callable(getattr(SpawnedRigidBody, "get_gaussian_resource_ids", None)),
    reason="requires qualified native USD Gaussian companion replication",
)
def test_native_usd_gaussian_four_arena_capture_visibility_reset_and_removal(
    tmp_path, entry
):
    """USD owners replicate through the SDK with shared resources and isolated RGB."""
    usd = _write_usd_splat(tmp_path)
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=4,
            device="cpu",
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg.for_gaussian(renderer="hybrid", spp=1),
        )
    )
    asset = camera = None
    try:
        source = UsdSourceCfg(file_path=str(usd), source_prim_path="/Asset")
        if entry == "scene":
            asset = sim.add_usd("sample", str(usd))["/Asset"]
        elif entry == "rigid":
            asset = sim.add_rigid_object(RigidObjectCfg(uid="body", source=source))
        else:
            asset = sim.add_visual_object(VisualObjectCfg(uid="visual", source=source))
        camera = sim.add_sensor(
            CameraCfg(
                uid="view",
                width=64,
                height=64,
                intrinsics=(64, 64, 32, 32),
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=(0, -1.5, 0.8), target=(0, 0, 0.8)
                ),
            )
        )
        sim.prepare()
        sim.enable_physics(False)
        assert getattr(asset, "_visual_binding", None) is None
        element = asset.get_visual_elements()[0]
        assert element["source_prim_path"] == "/Asset/Visual"
        assert (
            len(element["resource_ids"]) == 4 and len(set(element["resource_ids"])) == 1
        )

        def capture(gaussian=True):
            sim.render_camera_group([camera.group_id])
            camera.update(fetch_only=True)
            if gaussian:
                assert camera.capture_metadata["status"]["camera_count"] == 4
                assert tuple(camera.capture_metadata["env_ids"]) == (0, 1, 2, 3)
            else:
                assert camera.capture_metadata == {}
            return camera.get_data()["color"].clone()

        initial = capture()
        assert initial.shape == (4, 64, 64, 4)
        asset.set_visible(False, [1])
        hidden = capture()
        difference = (
            (initial[..., :3].float() - hidden[..., :3].float()).abs().mean((1, 2, 3))
        )
        assert difference[1] > 1
        assert torch.all(difference[[0, 2, 3]] < 2)
        asset.reset([1])
        restored = capture()
        torch.testing.assert_close(initial, restored, atol=2, rtol=0)
        assert sim.remove_asset(asset.uid)
        removed = capture(gaussian=False)
        assert torch.all(
            (initial[..., :3].float() - removed[..., :3].float()).abs().mean((1, 2, 3))
            > 1
        )
    finally:
        asset = camera = None
        sim.close()


def test_native_usd_gaussian_rejects_unapplied_visual_replacement(tmp_path):
    """A source Gaussian must not remain visible behind an explicit override."""
    usd = _write_usd_splat(tmp_path)
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=1,
            device="cpu",
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg(
                renderer="hybrid",
                gaussian=GaussianRenderCfg(enabled=True),
            ),
        )
    )
    try:
        source = UsdSourceCfg(file_path=str(usd))
        with pytest.raises(NotImplementedError, match="cannot be replaced"):
            sim.add_rigid_object(RigidObjectCfg(uid="body", source=source, visuals=[]))
        with pytest.raises(NotImplementedError, match="cannot be replaced"):
            sim.add_visual_object(
                VisualObjectCfg(uid="visual", source=source, visuals=[])
            )
        assert all(
            desc.name not in {"body", "visual"}
            for desc in sim._spawn_scene.builder.mesh_objects
        )
    finally:
        sim.close()


def test_native_usd_gaussian_with_mesh_keeps_semantic_surface(tmp_path):
    """A mixed USD exposes its Mesh geometry without triangulating Gaussians."""
    usd = _write_usd_splat(tmp_path, with_mesh=True)
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=1,
            device="cpu",
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg(
                renderer="hybrid",
                gaussian=GaussianRenderCfg(enabled=True),
            ),
        )
    )
    try:
        body = sim.add_usd("sample", str(usd))["/Asset"]
        sim.prepare()
        assert {item["representation"] for item in body.get_visual_elements()} == {
            "gaussian_splat",
            "mesh",
        }
        vertices, faces = body.get_semantic_mesh()
        assert vertices.shape[1] > 0
        assert faces.shape[1] > 0
        assert len(body.get_collision_shapes()) == 1
    finally:
        sim.close()


@pytest.mark.subprocess_sim
def test_native_usd_gaussian_no_render_keeps_replicated_physics(tmp_path):
    """NoRender skips the Gaussian loader while retaining USD body and shapes."""
    usd = _write_usd_splat(tmp_path)
    code = """
import sys
import torch
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import RenderCfg

sim = SimulationManager(SimulationManagerCfg(
    headless=True, num_envs=4, device="cpu", enable_entity_gizmo=False,
    startup_summary="off", render_cfg=RenderCfg(renderer="no-render")))
try:
    body = sim.add_usd("sample", sys.argv[1])["/Asset"]
    sim.prepare()
    assert body.num_instances == 4
    torch.testing.assert_close(body.get_mass(), torch.full((4,), 0.3))
    assert len(body.get_collision_shapes(0)) == 1
    assert len(body.get_collision_shapes(3)) == 1
    assert not sim._spawn_scene.has_gaussians
    assert body.cfg.source.file_path == sys.argv[1]
    assert body.get_visual_elements()[0]["representation"] == "gaussian_splat"
    try:
        body.get_semantic_mesh()
    except ValueError as error:
        assert "semantic_shape" in str(error)
    else:
        raise AssertionError("Gaussian-only USD needs a semantic proxy")
finally:
    sim.close()
"""
    completed = subprocess.run(
        [sys.executable, "-c", code, str(usd)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _write_splat_with_normal(
    path: Path, normal: tuple[float, float, float] = (0.0, -1.0, 0.0)
) -> None:
    fields = (
        "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 "
        "rot_0 rot_1 rot_2 rot_3 nx ny nz"
    ).split()
    values = (
        0,
        0,
        0,
        1.4,
        -1.2,
        -1.2,
        4.0,
        *([math.log(0.2)] * 3),
        1,
        0,
        0,
        0,
        *normal,
    )
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\n"
        + "".join(f"property float {name}\n" for name in fields)
        + "end_header\n"
        + " ".join(map(str, values))
        + "\n"
    )


def test_gaussian_070_geometry_outputs_sort_mode_and_differentiable_capture(tmp_path):
    """Verify DexSim 0.7.0 normal/mask AOVs, sort modes, and differentiable capture."""
    import dexsim

    if not hasattr(dexsim, "GaussianSortMode"):
        pytest.skip("requires DexSim 0.7.0+")
    from embodichain.lab.sim.diff import GaussianCameras

    splat = tmp_path / "normal_splat.ply"
    _write_splat_with_normal(splat, (0.0, -1.0, 0.0))
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=1,
            device="cpu",
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg(
                renderer="fast-rt",
                denoising=DenoisingCfg(window="off", offscreen="off"),
                gaussian=GaussianRenderCfg(
                    enabled=True,
                    approach="splatting",
                    depth_opacity_threshold=0.45,
                ),
            ),
        )
    )
    visual = camera = None
    try:
        visual = sim.add_visual_object(
            VisualObjectCfg(
                uid="splat_obj",
                init_pos=(0.0, 0.0, 1.0),
                visuals=GaussianSplatCfg(file_path=str(splat)),
            )
        )
        camera = sim.add_sensor(
            CameraCfg(
                uid="cam",
                width=64,
                height=64,
                intrinsics=(64.0, 64.0, 32.0, 32.0),
                enable_color=True,
                enable_depth=True,
                enable_normal=True,
                enable_mask=True,
                gaussian_sort_mode="depth",
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=(0.0, -1.5, 1.0), target=(0.0, 0.0, 1.0)
                ),
            )
        )
        sim.prepare()
        sim.render_camera_group([camera.group_id])
        camera.update(fetch_only=True)
        data = camera.get_data()
        center_mask = int(data["mask"][0, 32, 32].item()) & 0xFFFFFFFF
        assert center_mask in visual.get_render_ids()[0].tolist()
        np.testing.assert_allclose(
            data["normal"][0, 32, 32].cpu().numpy(), [0.0, -1.0, 0.0], atol=1e-3
        )
        meta = camera.capture_metadata
        assert meta["gaussian_approach"] == "SPLATTING"
        assert meta["depth_opacity_threshold"] == pytest.approx(0.45)
        assert meta["gaussian_sort_modes"] == ("depth",)
        assert (
            "gaussian_normals"
            in camera.get_gaussian_capabilities()["supported_outputs"]
        )

        camera.set_gaussian_sort_mode("radial")
        assert camera.get_gaussian_sort_mode() == ("radial",)
        assert camera.get_gaussian_sort_mode(env_ids=[0]) == ("radial",)
        sim.render_camera_group([camera.group_id])
        camera.update(fetch_only=True)
        assert camera.capture_metadata["gaussian_sort_modes"] == ("radial",)
        camera.reset()
        assert camera.get_gaussian_sort_mode() == ("depth",)

        if torch.cuda.is_available():
            binding = sim.bind_gaussian_capture([visual])
            cameras = GaussianCameras.from_camera(camera, device="cuda")
            pose = (
                binding.initial_object_to_world(device="cuda")
                .clone()
                .requires_grad_(True)
            )
            result = binding.capture(cameras=cameras, object_to_world=pose)
            loss = result.rgb.pow(2).mean()
            loss.backward()
            assert pose.grad is not None and torch.isfinite(pose.grad).all()
            assert float(pose.grad.abs().sum().item()) > 0.0

            # Applied fitted poses must update the managed VisualObject and survive
            # subsequent render_camera_group() / sync_render_state() calls.
            pose_binding = sim.bind_gaussian_poses([visual])
            shifted = pose.detach().clone()
            shifted[0, 0, 3] += 0.15
            shifted[0, 2, 3] -= 0.08
            pose_binding.apply_object_poses(shifted)
            sim.render_camera_group([camera.group_id])
            camera.update(fetch_only=True)
            expected = shifted[0].cpu().numpy()
            np.testing.assert_allclose(
                visual.get_local_pose(to_matrix=True)[0].cpu().numpy(),
                expected,
                atol=1e-4,
            )
            np.testing.assert_allclose(
                visual._visual_binding.handles[0][0].get_world_pose(),
                expected,
                atol=1e-4,
            )
    finally:
        visual = camera = None
        sim.close()


@pytest.mark.subprocess_sim
def test_gaussian_rtx_relighting_and_fastrt_usd_capture(tmp_path: Path) -> None:
    """Verify DexSim 0.7.0 RTX RAY_TRACING relighting and FastRT USD Gaussians."""
    import dexsim

    if not hasattr(dexsim.GaussianRenderApproach, "RAY_TRACING"):
        pytest.skip("requires DexSim 0.7.0+")
    usd = _write_usd_splat(tmp_path)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1])['_run_rtx_capture'](sys.argv[2])",
            str(Path(__file__).resolve()),
            str(usd),
        ],
        capture_output=True,
        text=True,
        # Outer bound includes Python startup, imports and native library unload.
        timeout=300,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _run_rtx_capture(usd: str) -> None:
    # A fresh process owns FastRT. Cold camera group initialization alone can
    # consume most of the capture budget on a shared GPU runner.
    faulthandler.dump_traceback_later(180, exit=True)
    with SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=1,
            device="cpu",
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg.for_gaussian(
                renderer="fast-rt",
                spp=4,
                denoising=DenoisingCfg(window="off", offscreen="off"),
                gaussian=GaussianRenderCfg(
                    enabled=True,
                    approach="ray_tracing",
                    shading_mode="approximate_lambert",
                    indirect_lighting_enabled=True,
                    relighting_intensity=2.0,
                    relighting_ambient=0.15,
                ),
            ),
        )
    ) as sim:
        _check_rtx_capture(sim, usd)
    faulthandler.cancel_dump_traceback_later()


def _check_rtx_capture(sim: SimulationManager, usd: str) -> None:
    """Release borrowed USD and camera handles before the manager closes."""
    sim.add_light(
        LightCfg(
            uid="key",
            light_type="point",
            color=(1.0, 0.9, 0.8),
            intensity=80.0,
            init_pos=(0.8, -1.2, 1.5),
        )
    )
    imported = sim.add_usd(
        UsdImportCfg(name="sample", source=UsdSourceCfg(file_path=usd))
    )
    asset = imported["/Asset"]
    camera = sim.add_sensor(
        CameraCfg(
            uid="view",
            width=64,
            height=64,
            intrinsics=(64, 64, 32, 32),
            enable_depth=True,
            enable_normal=True,
            enable_mask=True,
            extrinsics=CameraCfg.ExtrinsicsCfg(eye=(0, -1.5, 0.8), target=(0, 0, 0.8)),
        )
    )
    # Restart the watchdog for preparation, capture, assertions and close.
    faulthandler.dump_traceback_later(90, exit=True)
    sim.prepare()
    sim.enable_physics(False)
    sim.render_camera_group([camera.group_id])
    camera.update(fetch_only=True)
    meta = camera.capture_metadata
    assert meta["gaussian_approach"] == "RAY_TRACING"
    assert meta["gaussian_shading_mode"] == "APPROXIMATE_LAMBERT"
    data = camera.get_data()
    assert int(data["color"][..., :3].max()) > 0
    center_mask = int(data["mask"][0, 32, 32].item()) & 0xFFFFFFFF
    assert center_mask in asset.get_render_ids()[0].tolist()


def test_gs_world_scene_frames_views_and_snapshot():
    """Managed GS-World capture preserves frame identity and camera ordering."""
    from embodichain.lab.gs_world import StateFrame, PinholeViews
    from embodichain.lab.gs_world.gaussian_types import (
        GaussianTarget,
        GaussianViews,
        GaussianRenderState,
    )
    from embodichain.lab.sim.diff import GaussianCameras, se3_exp

    fixture = (
        Path(__file__).resolve().parents[2]
        / "examples/sim/gs_world/stereo_pose/fixture.ply"
    )
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=2,
            device="cpu",
            gpu_id=0,
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg(
                renderer="fast-rt",
                gaussian=GaussianRenderCfg(enabled=True, approach="splatting"),
                denoising=DenoisingCfg(window="off", offscreen="off"),
            ),
        )
    )
    renderer = frozen = visual = None
    try:
        visual = sim.add_visual_object(
            VisualObjectCfg(
                uid="fixture",
                init_pos=(0, 0, 1),
                visuals=GaussianSplatCfg(file_path=str(fixture)),
            )
        )
        sim.prepare()
        renderer = sim.create_gaussian_renderer(
            (GaussianTarget("fixture", 0), GaussianTarget("fixture", 1))
        )
        poses = renderer.initial_object_to_world(device="cuda:0")
        centers = poses[:, :3, 3].repeat_interleave(2, dim=0)
        offsets = centers.new_tensor([[-0.06, -0.9, 0.08], [0.06, -0.9, 0.08]]).repeat(
            2, 1
        )
        native = GaussianCameras.from_look_at(
            [[80, 0, 32], [0, 80, 32], [0, 0, 1]],
            centers + offsets,
            centers,
            width=64,
            height=64,
            device="cuda:0",
        )
        views = GaussianViews(
            PinholeViews(
                native.K,
                native.world_to_optical,
                64,
                64,
                view_ids=("a-left", "a-right", "b-left", "b-right"),
            ),
            (0, 0, 1, 1),
        )
        delta = torch.zeros((2, 6), device="cuda:0", requires_grad=True)
        frame = StateFrame("test", 0, 0.0, GaussianRenderState(se3_exp(delta) @ poses))
        order = [0, 3, 1, 2, 0]
        images = renderer.render(frame, views.select(order), ["rgb", "alpha"])
        assert images.value.env_ids == (0, 1, 0, 1, 0)
        assert (images.stream, images.step, images.time_s) == ("test", 0, 0.0)
        for row, original in enumerate(order):
            isolated = renderer.render(frame, views.select([original]), ["rgb"])
            torch.testing.assert_close(
                images.value["rgb"][row], isolated.value["rgb"][0]
            )
        images.value["rgb"].square().mean().backward()
        assert torch.isfinite(delta.grad).all() and delta.grad.abs().sum() > 0
        frozen = renderer.snapshot()
        published = frame.with_value(GaussianRenderState())
        old = frozen.render(published, views, ["rgb"]).value["rgb"]
        local = visual.get_local_pose(to_matrix=True, env_ids=[0]).clone()
        local[:, 0, 3] += 0.08
        visual.set_local_pose(local, env_ids=[0])
        sim.sync_render_state()
        new_live = renderer.render(published, views, ["rgb"]).value["rgb"]
        new_frozen = frozen.render(published, views, ["rgb"]).value["rgb"]
        torch.testing.assert_close(old, new_frozen)
        torch.testing.assert_close(old[2:], new_live[2:])
        assert not torch.allclose(old[:2], new_live[:2])
        assert sim.physics_step_index == 0 and sim.simulation_time == 0
    finally:
        renderer = frozen = visual = None
        sim.close()


def test_gs_world_point_conversion_and_tensor_routing():
    """Flat-source conversion retains poses, source identity and interleaved views."""
    from embodichain.lab.gs_world import StateFrame, PinholeViews
    from embodichain.lab.gs_world.gaussian_types import (
        GaussianTarget,
        GaussianViews,
        GaussianRenderState,
    )
    from embodichain.lab.gs_world.conversion import SceneToPointConverter
    from embodichain.lab.gs_world.tensor import TensorGaussianRenderer
    from embodichain.lab.sim.diff import GaussianCameras

    fixture = (
        Path(__file__).resolve().parents[2]
        / "examples/sim/gs_world/stereo_pose/fixture.ply"
    )
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=2,
            device="cpu",
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg(
                renderer="fast-rt",
                gaussian=GaussianRenderCfg(enabled=True, approach="splatting"),
                denoising=DenoisingCfg(window="off", offscreen="off"),
            ),
        )
    )
    renderer = visual = converter = None
    try:
        visual = sim.add_visual_object(
            VisualObjectCfg(
                uid="fixture",
                init_pos=(0, 0, 1),
                visuals=GaussianSplatCfg(file_path=str(fixture)),
            )
        )
        sim.prepare()
        renderer = sim.create_gaussian_renderer(
            (GaussianTarget("fixture", 0), GaussianTarget("fixture", 1))
        )
        poses = renderer.initial_object_to_world(device="cuda:0").requires_grad_()
        centers = poses.detach()[:, :3, 3].repeat_interleave(2, dim=0)
        offsets = centers.new_tensor([[-0.06, -0.9, 0.08], [0.06, -0.9, 0.08]]).repeat(
            2, 1
        )
        native = GaussianCameras.from_look_at(
            [[80, 0, 32], [0, 80, 32], [0, 0, 1]],
            centers + offsets,
            centers,
            width=64,
            height=64,
            device="cuda:0",
        )
        views = GaussianViews(
            PinholeViews(
                native.K,
                native.world_to_optical,
                64,
                64,
                view_ids=("a-left", "a-right", "b-left", "b-right"),
            ),
            (0, 0, 1, 1),
        )
        converter = SceneToPointConverter(renderer)
        frame = StateFrame("conversion", 3, 0.1, GaussianRenderState(poses))
        points = converter.to_points(frame)
        assert [(s.env_id, s.start, s.stop) for s in points.value.sources] == [
            (0, 0, 6),
            (1, 0, 6),
        ]
        local = next(iter(converter.tables.values())).positions
        torch.testing.assert_close(
            points.value.tables[0].positions, local + poses[0, :3, 3]
        )
        torch.testing.assert_close(
            points.value.tables[1].positions, local + poses[1, :3, 3]
        )
        assert (
            converter.tables[renderer.layout.visuals[0]].sh
            is not converter.tables[renderer.layout.visuals[1]].sh
        )
        with TensorGaussianRenderer(
            sim.get_world(), budget_bytes=64 * 1024 * 1024
        ) as tensor:
            order = [0, 3, 1, 2, 0]
            images = tensor.render(
                points,
                views.select(order),
                ["rgb", "alpha", "weighted_depth", "expected_depth"],
            )
            assert images.value.env_ids == (0, 1, 0, 1, 0)
            for row, original in enumerate(order):
                isolated = tensor.render(points, views.select([original]), ["rgb"])
                torch.testing.assert_close(
                    images.value["rgb"][row], isolated.value["rgb"][0]
                )
            mask = images.value["alpha"] > 0.01
            torch.testing.assert_close(
                images.value["expected_depth"][mask],
                (
                    images.value["weighted_depth"]
                    / images.value["alpha"].clamp_min(1e-6)
                )[mask],
                atol=3e-4,
                rtol=3e-4,
            )
            loss = images.value["rgb"].square().mean()
        loss.backward()
        assert torch.isfinite(poses.grad).all() and poses.grad[:, :3, 3].abs().sum() > 0
        with pytest.raises(RuntimeError, match="closed"):
            tensor.render(points, views, ["rgb"])
    finally:
        converter = renderer = visual = None
        sim.close()


def test_gs_world_selected_root_writeback_and_partial_reconciliation(
    tmp_path, monkeypatch
):
    """Logical-root writes preserve offsets; partial writes reconcile native truth."""
    from dataclasses import replace
    from types import SimpleNamespace
    from embodichain.lab.gs_world.gaussian_types import GaussianTarget
    from embodichain.lab.gs_world.pose_fit import (
        PoseEstimate,
        apply_visual_poses,
        VisualPoseApplicationError,
    )

    fixture = (
        Path(__file__).resolve().parents[2]
        / "examples/sim/gs_world/stereo_pose/fixture.ply"
    )
    offset = np.eye(4, dtype=np.float32)
    offset[0, 3] = 0.2
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=2,
            device="cpu",
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg(
                renderer="fast-rt",
                gaussian=GaussianRenderCfg(enabled=True, approach="splatting"),
                denoising=DenoisingCfg(window="off", offscreen="off"),
            ),
        )
    )
    renderer = visual = rigid = arm = None
    try:
        visual = sim.add_visual_object(
            VisualObjectCfg(
                uid="target",
                init_pos=(0, 0, 1),
                visuals=[
                    VisualElementCfg(
                        id="first",
                        representation=GaussianSplatCfg(file_path=str(fixture)),
                    ),
                    VisualElementCfg(
                        id="second",
                        representation=GaussianSplatCfg(file_path=str(fixture)),
                        local_pose=offset,
                    ),
                ],
            )
        )
        rigid = sim.add_rigid_object(
            RigidObjectCfg(
                uid="sentinel",
                init_pos=(0.7, 0.5, 0.3),
                shape=CubeCfg(size=(0.1, 0.1, 0.1)),
            )
        )
        urdf = tmp_path / "arm.urdf"
        _write_arm(urdf)
        arm = sim.add_articulation(
            ArticulationCfg(
                uid="arm",
                fpath=str(urdf),
                build_pk_chain=False,
                init_pos=(-0.7, 0.5, 0.4),
            )
        )
        sim.prepare()
        renderer = sim.create_gaussian_renderer(
            [GaussianTarget("target", 0), GaussianTarget("target", 1)]
        )
        before = renderer.initial_object_to_world(device="cuda:0")
        # Independent world-point oracle for rotation, offset and uniform scale.
        from embodichain.compute.geometry.lie import se3_exp
        from embodichain.lab.gs_world import StateFrame
        from embodichain.lab.gs_world.gaussian_types import GaussianRenderState
        from embodichain.lab.gs_world.conversion import SceneToPointConverter

        converter = SceneToPointConverter(renderer)
        rotation = se3_exp(before.new_tensor([0, 0, 0, 0.17, -0.11, 0.2]))
        test_poses = before @ rotation
        multiplier = before.new_tensor([1.3, 0.75], requires_grad=True)
        converted = converter.to_points(
            StateFrame(
                "geometry",
                0,
                0.0,
                GaussianRenderState(test_poses, object_scale=multiplier),
            )
        )
        local_points = converter.tables[renderer.layout.visuals[0]].positions
        for env in (0, 1):
            expected = (
                local_points * multiplier[env]
                + before.new_tensor([0.2, 0, 0]) * multiplier[env]
            ) @ test_poses[env, :3, :3].T + test_poses[env, :3, 3]
            torch.testing.assert_close(
                converted.value.tables[env].positions[6:], expected
            )
        objective = sum(
            table.positions.sum() + table.scales.sum()
            for table in converted.value.tables.values()
        )
        gradient = torch.autograd.grad(objective, multiplier)[0]
        assert torch.isfinite(gradient).all() and (gradient.abs() > 0).all()
        poses = before.clone()
        poses[0, 0, 3] += 0.05
        estimate = PoseEstimate(
            poses, before, "write", 0, 0.0, renderer.layout.roots, {}, renderer
        )
        offsets = [
            visual._visual_binding.get_gaussian_local_pose(i, 0).copy()
            for i in range(2)
        ]
        b = visual.get_local_pose(to_matrix=True, env_ids=[1]).clone()
        physical = rigid.get_local_pose(to_matrix=True).clone()
        joints = arm.get_qpos().clone()
        clock = (sim.physics_step_index, sim.simulation_time)
        receipt = apply_visual_poses(
            sim, estimate, targets=[GaussianTarget("target", 0)]
        )
        assert receipt.status == "published" and receipt.managed_reconciled
        assert len(receipt.elements) == 2 and all(
            row["env_id"] == 0 for row in receipt.elements
        )
        torch.testing.assert_close(
            visual.get_local_pose(to_matrix=True)[0],
            poses[0].cpu(),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            visual.get_local_pose(to_matrix=True, env_ids=[1]), b
        )
        for i, original in enumerate(offsets):
            np.testing.assert_array_equal(
                visual._visual_binding.get_gaussian_local_pose(i, 0), original
            )
        torch.testing.assert_close(rigid.get_local_pose(to_matrix=True), physical)
        torch.testing.assert_close(arm.get_qpos(), joints)
        assert clock == (sim.physics_step_index, sim.simulation_time)
        invalid = poses.clone()
        invalid[0, 0, 0] = -1
        with pytest.raises(ValueError):
            apply_visual_poses(
                sim,
                replace(estimate, object_to_world=invalid),
                targets=[GaussianTarget("target", 0)],
            )
        with pytest.raises(ValueError, match="binding"):
            apply_visual_poses(
                sim,
                replace(estimate, _binding=None),
                targets=[GaussianTarget("target", 0)],
            )
        frozen = renderer.snapshot()
        with pytest.raises(ValueError, match="snapshot"):
            apply_visual_poses(
                sim,
                replace(estimate, _binding=frozen),
                targets=[GaussianTarget("target", 0)],
            )
        frozen = None
        old_bind = sim.bind_gaussian_poses

        def partial_bind(targets, **kwargs):
            binding = old_bind(targets, **kwargs)
            native = binding.native_binding

            def fail_after_first(world_poses):
                first = old_bind([binding._records[0].handle])
                first.native_binding.apply_object_poses(world_poses[:1])
                error = RuntimeError("injected native partial failure")
                error.receipt = SimpleNamespace(
                    paths=native.layout.paths,
                    world_poses=world_poses.detach().cpu().numpy(),
                    status="Failed",
                    accepted_paths=native.layout.paths[:1],
                    uncertain_paths=(),
                )
                raise error

            monkeypatch.setattr(native, "apply_object_poses", fail_after_first)
            return binding

        monkeypatch.setattr(sim, "bind_gaussian_poses", partial_bind)
        later = poses.clone()
        later[0, 1, 3] += 0.07
        with pytest.raises(VisualPoseApplicationError) as failure:
            apply_visual_poses(
                sim,
                replace(estimate, object_to_world=later),
                targets=[GaussianTarget("target", 0)],
            )
        assert failure.value.receipt.managed_reconciled
        assert [row["status"] for row in failure.value.receipt.elements] == [
            "accepted",
            "unapplied",
        ]
        owner = visual.get_local_pose(to_matrix=True)[0].numpy()
        for i, handles in enumerate(visual._visual_binding.handles):
            expected = owner @ visual._visual_binding.get_gaussian_local_pose(i, 0)
            np.testing.assert_allclose(handles[0].get_world_pose(), expected, atol=1e-5)
        with pytest.raises(RuntimeError, match="offset changed"):
            renderer.validate()
        torch.testing.assert_close(
            visual.get_local_pose(to_matrix=True, env_ids=[1]), b
        )
        torch.testing.assert_close(rigid.get_local_pose(to_matrix=True), physical)
        torch.testing.assert_close(arm.get_qpos(), joints)
        assert clock == (sim.physics_step_index, sim.simulation_time)
    finally:
        renderer = visual = rigid = arm = None
        sim.close()


def test_gs_world_explicit_membership_sharing_and_depth_semantics(tmp_path):
    """Known compositing weights expose depth aliases and unintended sharing."""
    from dataclasses import replace
    from embodichain.lab.gs_world import StateFrame, PinholeViews
    from embodichain.lab.gs_world.gaussian_types import (
        GaussianTarget,
        GaussianViews,
        GaussianRenderState,
        GaussianInstanceValues,
    )
    from embodichain.lab.gs_world.conversion import SceneToPointConverter
    from embodichain.lab.gs_world.tensor import (
        TensorGaussianRenderer,
        GaussianPointState,
    )

    fixture = tmp_path / "one.ply"
    _write_splat(fixture)

    def asset(rgb, opacity):
        sh = (np.asarray(rgb, dtype=np.float32) - 0.5) / 0.28209479177387814
        return GaussianSplatCfg(
            file_path=str(fixture),
            point_opacities=np.array([opacity / 0.8], dtype=np.float32),
            sh_coefficients=sh.reshape(1, 1, 3),
            color_gain=(0.5, 0.75, 0.25),
            opacity_gain=0.8,
        )

    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=2,
            device="cpu",
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg(
                renderer="fast-rt",
                gaussian=GaussianRenderCfg(enabled=True, approach="splatting"),
                denoising=DenoisingCfg(window="off", offscreen="off"),
            ),
        )
    )
    full = back = converter = shared = None
    try:
        sim.add_visual_object(
            VisualObjectCfg(
                uid="front", init_pos=(0, 0, 1), visuals=asset([1, 0, 0], 0.3)
            )
        )
        back = sim.add_visual_object(
            VisualObjectCfg(
                uid="back", init_pos=(0, 0, 3), visuals=asset([0, 1, 0], 3 / 7)
            )
        )
        sim.prepare()
        roots = [
            GaussianTarget(uid, env) for env in (0, 1) for uid in ("front", "back")
        ]
        full = sim.create_gaussian_renderer(roots)
        poses = full.initial_object_to_world(device="cuda:0")
        world_to_optical = torch.eye(4, device="cuda:0").repeat(2, 1, 1)
        world_to_optical[1, :3, 3] = -(poses[2, :3, 3] - poses.new_tensor([0, 0, 1]))
        k = poses.new_tensor([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]]).repeat(2, 1, 1)
        views = GaussianViews(
            PinholeViews(
                k, world_to_optical, 1, 1, near=0.01, far=10.0, view_ids=("a", "b")
            ),
            (0, 1),
        )
        frame = StateFrame("weights", 0, 0.0, GaussianRenderState(poses))
        scene = full.render(frame, views, ["rgb", "alpha"])
        converter = SceneToPointConverter(full)
        points = converter.to_points(frame)
        with TensorGaussianRenderer(sim.get_world()) as tensor:
            complete = tensor.render(
                points, views, ["rgb", "alpha", "weighted_depth", "expected_depth"]
            )
            torch.testing.assert_close(
                complete.value["alpha"],
                torch.full_like(complete.value["alpha"], 0.6),
                atol=2e-5,
                rtol=0,
            )
            torch.testing.assert_close(
                complete.value["weighted_depth"],
                torch.full_like(complete.value["weighted_depth"], 1.2),
                atol=2e-5,
                rtol=0,
            )
            torch.testing.assert_close(
                complete.value["expected_depth"],
                torch.full_like(complete.value["expected_depth"], 2.0),
                atol=2e-5,
                rtol=0,
            )
            assert (
                complete.value.channel_info["weighted_depth"].coordinate_frame
                == "camera_optical"
            )
            assert complete.value.validity["expected_depth"].all()
            for channel in ("rgb", "alpha"):
                torch.testing.assert_close(
                    complete.value[channel], scene.value[channel], atol=2e-5, rtol=1e-4
                )
            target_only = converter.to_points(
                frame, targets=[GaussianTarget("back", 0), GaussianTarget("back", 1)]
            )
            omitted = tensor.render(target_only, views, ["rgb", "alpha"])
            assert not torch.allclose(omitted.value["rgb"], scene.value["rgb"])
            back_keys = [
                v for v in full.layout.visuals if v.target.object_uid == "back"
            ]
            a, b = back_keys
            # Per-call gains multiply the published nonunit instance gains.
            color = poses.new_tensor([0.6, 0.5, 0.4], requires_grad=True)
            opacity = poses.new_tensor(0.5, requires_grad=True)
            gained_frame = frame.with_value(
                replace(
                    frame.value,
                    instances={
                        a: GaussianInstanceValues(
                            color_gain=color, opacity_gain=opacity
                        )
                    },
                )
            )
            gained_points = converter.to_points(gained_frame)
            torch.testing.assert_close(
                gained_points.value.tables[0].rgb[1],
                points.value.tables[0].rgb[1] * color,
            )
            torch.testing.assert_close(
                gained_points.value.tables[0].opacities[1],
                points.value.tables[0].opacities[1] * opacity,
            )
            gained_scene = full.render(gained_frame, views, ["rgb", "alpha"])
            gained_tensor = tensor.render(gained_points, views, ["rgb", "alpha"])
            for channel in ("rgb", "alpha"):
                torch.testing.assert_close(
                    gained_tensor.value[channel],
                    gained_scene.value[channel],
                    atol=2e-5,
                    rtol=1e-4,
                )
                torch.testing.assert_close(
                    gained_tensor.value[channel][1], complete.value[channel][1]
                )
            scene_gradients = torch.autograd.grad(
                gained_scene.value["rgb"].sum() + gained_scene.value["alpha"].sum(),
                (color, opacity),
            )
            tensor_gradients = torch.autograd.grad(
                gained_tensor.value["rgb"].sum() + gained_tensor.value["alpha"].sum(),
                (color, opacity),
            )
            for actual, expected in zip(tensor_gradients, scene_gradients, strict=True):
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-4)

            # Owner visibility is per environment and frozen with the converter.
            back.set_visual_visibility(False, env_ids=[0])
            sim.sync_render_state()
            hidden = SceneToPointConverter(full)
            hidden_points = hidden.to_points(frame)
            assert hidden_points.value.tables[0].opacities[1] == 0
            torch.testing.assert_close(
                hidden_points.value.tables[1].opacities,
                points.value.tables[1].opacities,
            )
            hidden_scene = hidden.renderer.render(frame, views, ["rgb", "alpha"])
            hidden_tensor = tensor.render(hidden_points, views, ["rgb", "alpha"])
            for channel in ("rgb", "alpha"):
                torch.testing.assert_close(
                    hidden_tensor.value[channel],
                    hidden_scene.value[channel],
                    atol=2e-5,
                    rtol=1e-4,
                )
            back.set_visual_visibility(True, env_ids=[0])
            sim.sync_render_state()
            assert hidden.to_points(frame).value.tables[0].opacities[1] == 0
            torch.testing.assert_close(
                hidden.renderer.render(frame, views, ["rgb"]).value["rgb"],
                hidden_scene.value["rgb"],
            )
            torch.testing.assert_close(
                full.render(frame, views, ["rgb"]).value["rgb"], scene.value["rgb"]
            )
            converter.tables[a].sh.requires_grad_()
            before_b = complete.value["rgb"][1].clone()
            with torch.no_grad():
                converter.tables[a].sh.add_(0.1)
            changed = tensor.render(converter.to_points(frame), views, ["rgb"])
            torch.testing.assert_close(changed.value["rgb"][1], before_b)
            assert not torch.allclose(changed.value["rgb"][0], complete.value["rgb"][0])
            shared = SceneToPointConverter(full, sharing={"sh": [(a, b)]})
            parameter = shared.tables[a].sh.requires_grad_()
            assert parameter is shared.tables[b].sh
            assert shared.tables[a].positions is not shared.tables[b].positions
            shared_points = shared.to_points(frame)
            both = tensor.render(shared_points, views, ["rgb"])
            ga = torch.autograd.grad(
                both.value["rgb"][0].sum(), parameter, retain_graph=True
            )[0]
            gb = torch.autograd.grad(
                both.value["rgb"][1].sum(), parameter, retain_graph=True
            )[0]
            combined = torch.autograd.grad(both.value["rgb"].sum(), parameter)[0]
            torch.testing.assert_close(combined, ga + gb, atol=1e-6, rtol=1e-4)
            before = both.value["rgb"].detach().clone()
            with torch.no_grad():
                parameter.add_(0.1)
            after = tensor.render(shared.to_points(frame), views, ["rgb"])
            assert not torch.allclose(after.value["rgb"][1], before[1])
            original = full.render(frame, views, ["rgb", "alpha"])
            torch.testing.assert_close(original.value["rgb"], scene.value["rgb"])
            # Standard derivatives away from saturation and visibility switches.
            base = points.value.tables[0]
            xyz = base.positions.detach().clone()
            xyz[0, 0] = 0.4
            variables = {
                "positions": xyz.requires_grad_(),
                "scales": base.scales.detach().clone().requires_grad_(),
                "opacities": base.opacities.detach().clone().requires_grad_(),
                "rgb": base.rgb.detach().clone().requires_grad_(),
            }

            def evaluate(values):
                state = GaussianPointState({0: replace(base, **values)})
                result = tensor.render(
                    frame.with_value(state),
                    views.select([0]),
                    ["weighted_depth", "alpha"],
                )
                return (
                    result.value["weighted_depth"].double().sum()
                    + 0.1 * result.value["alpha"].double().sum()
                )

            gradients = torch.autograd.grad(
                evaluate(variables), tuple(variables.values()), allow_unused=True
            )
            assert gradients[-1] is None
            for (field, index), actual in zip(
                (("positions", (0, 0)), ("scales", (0, 0)), ("opacities", (0,))),
                gradients[:3],
            ):
                with torch.no_grad():
                    plus, minus = variables[field].clone(), variables[field].clone()
                    plus[index] += 1e-3
                    minus[index] -= 1e-3
                    difference = (
                        evaluate({**variables, field: plus})
                        - evaluate({**variables, field: minus})
                    ) / 0.002
                assert float(actual[index]) == pytest.approx(
                    float(difference), rel=0.02, abs=1e-4
                )
            with pytest.raises(ValueError):
                tensor.require(outputs=["threshold_depth"])
            with pytest.raises(ValueError, match="RGB"):
                tensor.require(outputs=["alpha"], gradients=["sh"])
            invalid = GaussianPointState(
                {
                    0: replace(
                        points.value.tables[0],
                        positions=points.value.tables[0].positions.cpu(),
                    )
                }
            )
            with pytest.raises((ValueError, RuntimeError)):
                tensor.render(frame.with_value(invalid), views.select([0]), ["rgb"])
        with pytest.raises(RuntimeError):
            with TensorGaussianRenderer(sim.get_world(), budget_bytes=1) as tiny:
                tiny.render(points, views, ["rgb"])
        # An exhausted Session must not close its caller's World.
        with TensorGaussianRenderer(sim.get_world()) as recovered:
            recovered.render(points, views, ["rgb"])
        modified = tmp_path / "wrong_geometry.ply"
        lines = fixture.read_text().splitlines()
        row = lines[-1].split()
        row[0] = "0.5"
        modified.write_text("\n".join([*lines[:-1], " ".join(row)]) + "\n")
        with pytest.raises(ValueError, match="geometry rows"):
            SceneToPointConverter(full, assets={full.layout.visuals[0]: modified})
        row[0] = "0"
        row[10:14] = ["0"] * 4
        modified.write_text("\n".join([*lines[:-1], " ".join(row)]) + "\n")
        with pytest.raises(ValueError, match="Invalid Gaussian geometry"):
            SceneToPointConverter(full, assets={full.layout.visuals[0]: modified})
        # Changed membership and same-name replacement cannot reuse a binding.
        high_path = tmp_path / "high_order.ply"
        base_lines = fixture.read_text().splitlines()
        end = base_lines.index("end_header")
        high_path.write_text(
            "\n".join(
                base_lines[:end]
                + [f"property float f_rest_{i}" for i in range(9)]
                + ["end_header", base_lines[-1] + " 0 0 0 0 0 0 0 0 0"]
            )
            + "\n"
        )
        sim.add_visual_object(
            VisualObjectCfg(
                uid="high_order",
                init_pos=(1, 0, 1),
                visuals=GaussianSplatCfg(file_path=str(high_path)),
            )
        )
        sim.prepare()
        with pytest.raises(RuntimeError):
            full.validate()
        high = sim.create_gaussian_renderer([GaussianTarget("high_order", 0)])
        with pytest.raises(NotImplementedError, match="SH0"):
            SceneToPointConverter(high)
        sim.remove_asset("high_order")
        sim.add_visual_object(
            VisualObjectCfg(
                uid="high_order",
                init_pos=(1, 0, 1),
                visuals=GaussianSplatCfg(file_path=str(fixture)),
            )
        )
        sim.prepare()
        with pytest.raises(RuntimeError):
            high.validate()
        after_replacement = sim.create_gaussian_renderer(
            [GaussianTarget("high_order", 0)]
        )
    finally:
        converter = shared = full = back = None
        sim.close()
    with pytest.raises(RuntimeError):
        after_replacement.validate()


def test_gs_world_native_usd_scene_identity(tmp_path):
    """Native USD Scene observation retains managed root and prim identity."""
    from embodichain.lab.gs_world import StateFrame, PinholeViews
    from embodichain.lab.gs_world.gaussian_types import (
        GaussianTarget,
        GaussianViews,
        GaussianRenderState,
    )
    from embodichain.lab.sim.diff import GaussianCameras

    usd = _write_usd_splat(tmp_path)
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=1,
            device="cpu",
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg(
                renderer="fast-rt",
                gaussian=GaussianRenderCfg(enabled=True, approach="splatting"),
                denoising=DenoisingCfg(window="off", offscreen="off"),
            ),
        )
    )
    renderer = asset = None
    try:
        asset = sim.add_visual_object(
            VisualObjectCfg(
                uid="native",
                source=UsdSourceCfg(file_path=str(usd), source_prim_path="/Asset"),
                init_pos=(0, 0, 0.8),
            )
        )
        sim.prepare()
        renderer = sim.create_gaussian_renderer([GaussianTarget("native", 0)])
        assert renderer.layout.visuals[0].element_id == "/Asset/Visual"
        native = GaussianCameras.from_look_at(
            [[64, 0, 32], [0, 64, 32], [0, 0, 1]],
            [0, -1.5, 0.8],
            [0, 0, 0.8],
            width=64,
            height=64,
            device="cuda:0",
        )
        views = GaussianViews(
            PinholeViews(native.K, native.world_to_optical, 64, 64), (0,)
        )
        pose = renderer.initial_object_to_world(device="cuda:0").requires_grad_()
        image = renderer.render(
            StateFrame("usd", 0, 0.0, GaussianRenderState(pose)),
            views,
            ["rgb", "alpha"],
        )
        image.value["rgb"].square().mean().backward()
        assert (
            pose.grad is not None
            and torch.isfinite(pose.grad).all()
            and pose.grad.abs().sum() > 0
        )
    finally:
        renderer = asset = None
        sim.close()


def test_gs_world_renderer_conformance_and_gsplat_parity():
    """Run shared gs-world-core conformance suite on DexSim and optional gsplat."""
    import importlib.util
    from gs_world.conformance.rendering import run_renderer_conformance_suite
    from embodichain.lab.gs_world import (
        BatchedGaussianPointState,
        PinholeViews,
        StateFrame,
        create_point_renderer,
    )
    from embodichain.lab.gs_world.gaussian_types import GaussianViews
    from embodichain.lab.gs_world.tensor import TensorGaussianRenderer

    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=2,
            device="cpu",
            gpu_id=0,
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg(
                renderer="fast-rt",
                gaussian=GaussianRenderCfg(enabled=True, approach="splatting"),
                denoising=DenoisingCfg(window="off", offscreen="off"),
            ),
        )
    )
    try:
        sim.prepare()
        with TensorGaussianRenderer(
            sim.get_world(), budget_bytes=64 * 1024 * 1024
        ) as tensor:
            run_renderer_conformance_suite(tensor, device="cuda:0")

            # Verify BatchedGaussianPointState dispatch on TensorGaussianRenderer.
            batched = BatchedGaussianPointState(
                positions=torch.tensor(
                    [[[0.0, 0.0, 1.0]], [[0.0, 0.0, 2.0]]],
                    device="cuda:0",
                    dtype=torch.float32,
                ),
                scales=torch.full(
                    (2, 1, 3), 0.15, device="cuda:0", dtype=torch.float32
                ),
                quaternions=torch.tensor(
                    [[[1.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]]],
                    device="cuda:0",
                    dtype=torch.float32,
                ),
                opacities=torch.full((2, 1), 0.5, device="cuda:0", dtype=torch.float32),
                env_ids=(0, 1),
                rgb=torch.tensor(
                    [[[0.8, 0.2, 0.1]], [[0.1, 0.7, 0.3]]],
                    device="cuda:0",
                    dtype=torch.float32,
                ),
            )
            intrinsics = (
                torch.tensor(
                    [[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]],
                    device="cuda:0",
                    dtype=torch.float32,
                )
                .unsqueeze(0)
                .repeat(2, 1, 1)
            )
            views = GaussianViews(
                PinholeViews(
                    intrinsics,
                    torch.eye(4, device="cuda:0", dtype=torch.float32).repeat(2, 1, 1),
                    32,
                    32,
                    view_ids=("e0", "e1"),
                ),
                (0, 1),
            )
            frame = StateFrame("conformance/batched", 0, 0.0, batched)
            dexsim_out = tensor.render(
                frame, views, ("rgb", "alpha", "weighted_depth", "expected_depth")
            )
            assert dexsim_out.value["rgb"].shape == (2, 32, 32, 3)

            if importlib.util.find_spec("gsplat") is not None:
                gsplat_renderer = create_point_renderer("gsplat", device="cuda:0")
                run_renderer_conformance_suite(gsplat_renderer, device="cuda:0")
                gsplat_out = gsplat_renderer.render(
                    frame, views, ("rgb", "alpha", "weighted_depth", "expected_depth")
                )
                for ch in ("rgb", "alpha", "weighted_depth", "expected_depth"):
                    torch.testing.assert_close(
                        dexsim_out.value[ch], gsplat_out.value[ch], atol=1e-3, rtol=1e-2
                    )
    finally:
        sim.close()


def test_gs_world_load_scene_bundle_e2e(tmp_path):
    """Ingest a calibrated SceneBundle into SimulationManager and render it."""
    from gs_world.scene import (
        CollisionGeometryRef,
        GaussianLayerRef,
        SceneBundle,
        SceneCalibration,
        SceneProvenance,
        compute_file_sha256,
    )
    from embodichain.lab.gs_world import (
        PinholeViews,
        StateFrame,
        load_scene_bundle,
    )
    from embodichain.lab.gs_world.gaussian_types import (
        GaussianRenderState,
        GaussianViews,
    )
    from embodichain.lab.sim.diff import GaussianCameras

    fixture = (
        Path(__file__).resolve().parents[2]
        / "examples/sim/gs_world/stereo_pose/fixture.ply"
    )
    mesh_path = tmp_path / "floor.obj"
    mesh_path.write_text(
        "v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nf 1 2 3\nf 1 3 4\n",
        encoding="utf-8",
    )
    layer = GaussianLayerRef(
        layer_id="scene_bg",
        ply_path=fixture,
        sha256=compute_file_sha256(fixture),
        point_count=6,
        sh_degree=0,
        role="static_background",
    )
    collider = CollisionGeometryRef(
        collider_id="scene_floor",
        mesh_path=mesh_path,
        sha256=compute_file_sha256(mesh_path),
        provenance="provider_native",
    )
    provenance = SceneProvenance(
        provider="local",
        model_version="1.0",
        license="Apache-2.0",
        created_at="2026-01-01T00:00:00Z",
    )
    uncalibrated = SceneBundle(
        bundle_id="e2e_uncal",
        root_dir=tmp_path,
        provenance=provenance,
        calibration=SceneCalibration(
            source_convention="z_up_right_handed",
            target_convention="z_up_right_handed",
            scale_status="arbitrary_up_to_scale",
        ),
        layers=(layer,),
        colliders=(collider,),
    )
    calibrated = SceneBundle(
        bundle_id="e2e_cal",
        root_dir=tmp_path,
        provenance=provenance,
        calibration=SceneCalibration(
            source_convention="z_up_right_handed",
            target_convention="z_up_right_handed",
            scale_status="metric_verified",
            uniform_scale=1.0,
            translation_3=(0.0, 0.0, 1.0),
        ),
        layers=(layer,),
        colliders=(collider,),
    )

    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=1,
            device="cpu",
            gpu_id=0,
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg(
                renderer="fast-rt",
                gaussian=GaussianRenderCfg(enabled=True, approach="splatting"),
                denoising=DenoisingCfg(window="off", offscreen="off"),
            ),
        )
    )
    renderer = None
    try:
        with pytest.raises(ValueError, match="arbitrary_up_to_scale"):
            load_scene_bundle(sim, uncalibrated)
        loaded = load_scene_bundle(sim, calibrated)
        assert loaded.collider_uids == ("scene_floor",)
        sim.prepare()
        renderer = sim.create_gaussian_renderer(loaded.visual_targets)
        poses = renderer.initial_object_to_world(device="cuda:0")
        center = poses[0, :3, 3]
        native = GaussianCameras.from_look_at(
            [[80, 0, 32], [0, 80, 32], [0, 0, 1]],
            center + center.new_tensor([0.0, -0.9, 0.08]),
            center,
            width=64,
            height=64,
            device="cuda:0",
        )
        views = GaussianViews(
            PinholeViews(native.K, native.world_to_optical, 64, 64), (0,)
        )
        rendered = renderer.render(
            StateFrame("bundle/e2e", 0, 0.0, GaussianRenderState(poses)),
            views,
            ("rgb", "alpha"),
        )
        assert rendered.value["rgb"].shape == (1, 64, 64, 3)
        assert float(rendered.value["alpha"].max()) > 0.0
    finally:
        renderer = None
        sim.close()
